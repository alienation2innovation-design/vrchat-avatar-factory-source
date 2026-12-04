"""AF-RC1G REFERENCE CAMERA CALIBRATION — fitting a view, or refusing it.

A regional metric only means something if the render and the reference
view were seen from the same place. This module calibrates ONE camera
per reference view so a Blender render of `feline-head-2.0.0` can be
compared to that view like for like — and, just as importantly, says
when a painted view cannot be matched by any camera at all.

WHAT THIS ADDS OVER `factory.rc1.camera`

`factory.rc1.camera` already fits a camera to landmark correspondences
and recovers a known synthetic camera to ~1e-15. It is frozen AF-RC1
code and is imported here, not copied. Three things it does not do:

  1. it fits LANDMARKS ONLY. Landmarks pin the interior of the face;
     they leave subject scale and roll loosely constrained on a
     stylised head whose interior features are large and soft. The
     outline is the evidence that pins those, so this module fits
     against landmarks AND silhouette together.
  2. it has only ever been pointed at synthetic ground truth. Here the
     image side of every correspondence is a REFERENCE PIXEL measured
     by `rc1g-reference-landmarks` and `rc1g-reference-silhouettes`.
  3. it has no notion of a view being unfittable. A painting is not
     obliged to be physically realisable, and forcing a camera onto an
     unrealisable view converts a pose error into a shape error that
     then poisons every regional metric downstream. `CameraStatus`
     exists so that "this view cannot be matched" is a recordable
     result rather than a badly-fitted number.

WHY BOTH KINDS OF EVIDENCE, AND NOT EITHER ALONE

  * landmarks alone: scale and roll are weakly determined, because the
    interior points of a stylised feline face sit in a small central
    cluster relative to the head's own extent.
  * silhouette alone: an outline is nearly symmetric, so a MIRRORED or
    rolled fit scores almost as well as the true one. A mirrored
    camera would then flip every left/right correction downstream, and
    because most silhouette metrics are themselves symmetric, the
    mirror would never announce itself.

So the objective is the weighted sum of a landmark term and a
silhouette term, and every landmark correspondence is anchored to an
ANATOMICAL side of the mesh rather than to a side of the picture. That
is what makes the mirror expensive: a mirrored camera projects the
mesh's left-hand vertices onto the reference's right-hand landmarks.

IMAGE APPEARANCE IS NOT EVIDENCE. Nothing here reads a colour, a
shading gradient or a luminance from the sheet. The only pixel inputs
are the frozen landmark coordinates and the frozen mask layers.

THE SQUARE-NORMALISED FIT FRAME

`contracts.to_normalised` gives crop-relative (u, v) in [0, 1] with v
DOWN. The crops are not square, so one unit of u and one unit of v are
different numbers of pixels — and a camera with a single isotropic
`subject_scale` fitted directly in (u, v) would be silently
anisotropic. Everything here therefore fits in a SQUARE-NORMALISED
frame:

    x = u                  y = v * (crop_height / crop_width)

in which a step of 1/crop_width is one pixel along either axis. Camera
records carry `centre_u`/`centre_v` in THAT frame, and `frame` records
the transform, so a consumer can always get back to crop-normalised
coordinates and to sheet pixels. `to_crop_normalised()` does it.

HOW A MESH POINT IS PAIRED WITH A REFERENCE LANDMARK

Two mechanisms, and the difference matters:

  * STATIC — the landmark names a feature that is a fixed place on the
    mesh (the centroid of the eye rim, the foremost vertex of the nose
    pad). Its world point does not depend on the camera, and it
    contributes a 2-D residual.
  * PROJECTED EXTREMUM — the landmark is one of
    `contracts.SILHOUETTE_DERIVABLE`, and the reference lane obtained
    it as an extremum of the painted outline. The candidate's analogue
    is computed the same mechanical way, as an extremum of the
    PROJECTED mesh under the camera being tested, restricted to the
    anatomical region and the anatomical half the landmark names.
    Such a point is only localised ALONG the direction it is extreme
    in, so it contributes a 1-D residual along that axis and nothing
    perpendicular to it. That is not a convenience: the landmark lane
    recorded that the cranial top profile is flat to four pixels, so
    `crown.C` genuinely carries a height and not a horizontal
    position, and scoring its u would be scoring noise.

Landmarks whose mesh analogue would have to be invented are NOT
paired. They are listed in `UNPAIRED` with the reason, and they are
absent from the fit rather than present with a guessed world point.

DETERMINISM

Cyclic coordinate descent, golden-section line search, fixed sweep and
line-step counts, a fixed multi-start grid over yaw, and evidence
sorted by name before use. No randomness and no convergence-dependent
iteration count, so the same evidence gives a bit-identical camera and
`digest` is a usable freeze. The two bugs AF-RC1 already found and
fixed are preserved here and must not be re-introduced:

  * `subject_scale` (and `distance_m`) are searched MULTIPLICATIVELY.
    An additive bracket cannot reach 1.7 from a seed of 0.4 however
    many sweeps run, and the fit would converge confidently to a wrong
    camera.
  * coordinate descent is LOCAL, so yaw gets a fixed multi-start grid.
    Yaw is the parameter that wraps and the one a seed gets wrong.

RIGHTS

Beeruz is OWNED_ORIGINAL with `exact_reproduction=false`. A camera is
a measurement instrument, not a design target: nothing here rewards
resembling the reference, and the EXCLUDED_FROM_DESIGN_TARGET graffiti
image is not referenced on any code path. The only image input is the
tracked PRIMARY sheet, through the frozen landmark and mask data.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from factory.rc1.camera import (
    CameraError,
    basis,
    camera,
    project,
)
from factory.rc1.contracts import (
    Confidence,
    ThresholdState,
    ViewRole,
    algorithm,
    digest,
    file_digest,
)
from factory.rc1g import views
from factory.rc1g.contracts import (
    CAMERA_SCHEMA_VERSION,
    LANDMARKS,
    SILHOUETTE_DERIVABLE,
    VIEW_ORDER,
    CameraStatus,
    MaskKind,
    RC1GError,
    Side,
    ViewId,
    Visibility,
    landmark_side,
    to_sheet,
    usable_landmark,
)

REFCAMERA_VERSION = "rc1g-refcamera-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = (Path(__file__).resolve().parent / "data"
             / "reference_cameras.json")

#: The candidate this lane calibrates against. An unapproved WIP: no
#: camera record here is an approval of it.
CANDIDATE = "feline-head-2.0.0"


class RefCameraError(RC1GError):
    """A reference camera could not be calibrated from the evidence."""


class InsufficientEvidence(RefCameraError):
    """The evidence cannot constrain a camera, so none is returned."""


# =====================================================================
# 1. Thresholds — every one EXPERIMENTAL, and fixed before fitting
# =====================================================================
#
# These decide the headline result, so they are stated as principles
# rather than tuned until the answer looks acceptable. `evidence_needed`
# on each says what would have to be measured to promote it out of
# EXPERIMENTAL, and none of them may be moved to make a view pass.

#: Fewest usable landmark correspondences that can constrain a fit.
#: Inherited from AF-RC1's reasoning: six free parameters, two
#: equations per 2-D correspondence, so four is the algebraic minimum
#: and six leaves something to average over. Extremum correspondences
#: supply ONE equation each, so they are counted at half weight here.
MIN_CORRESPONDENCE_WEIGHT = 6.0

#: Landmarks must span at least this fraction of the fit frame, or
#: they are effectively coincident and fix nothing.
MIN_LANDMARK_SPREAD = 0.05

#: The landmark residual is an RMS in units of CROP WIDTH. On the
#: turnaround crops the head is about 0.74 of the crop width, so 0.04
#: is about 5% of head width — loose enough to survive a candidate
#: that is known to be the wrong shape, tight enough that a pose error
#: of more than a few degrees cannot hide inside it.
MAX_USABLE_LANDMARK_RMS = 0.04
MAX_LOW_CONFIDENCE_LANDMARK_RMS = 0.08

#: Silhouette agreement over the scored band. A rigid head compared to
#: a stylised painting of a different head will not reach the ~0.95 a
#: self-comparison gives; these separate "the outlines are the same
#: object seen the same way" from "these are two different pictures".
MIN_USABLE_IOU = 0.75
MIN_LOW_CONFIDENCE_IOU = 0.55

#: Relative weight of the silhouette term against the landmark term in
#: the combined objective. 0.15 makes a 0.10 loss of IoU cost the same
#: as 0.015 of crop width of landmark RMS — roughly two pixels on a
#: turnaround crop, i.e. the silhouette can move the fit but cannot
#: overrule a landmark disagreement it does not share.
SILHOUETTE_WEIGHT = 0.15

#: A perspective fit must beat the orthographic one by this relative
#: margin before it is chosen. Perspective adds a parameter, and flat
#: concept art carries no evidence of foreshortening; a marginal
#: improvement is overfitting, not a discovery about the drawing.
PERSPECTIVE_MARGIN = 0.10

#: The scored silhouette band stops this far above the reference's own
#: measured neck cut, as a fraction of the reference head's height.
#: Neither the painting's neck cut nor the candidate's neck weld is an
#: anatomical landmark, and they are not at the same height, so the
#: rows where they disagree are scored by neither.
NECK_BAND_FRACTION = 0.06

#: Working raster width for the silhouette term, in the fit frame. The
#: rasteriser is exact, so this only sets precision: 1/128 of crop
#: width is well below the landmark residual scale, and the reference
#: masks are downsampled by exact area fraction to match.
FIT_RASTER = 128

#: Vertices below this world height cannot enter the scored band under
#: any camera the search reaches; excluding them keeps the silhouette
#: term to the head and upper neck. Verified per fit, not assumed —
#: see `_verify_geometry_cut`.
GEOMETRY_Z_FLOOR = 1.20

#: Reference landmarks enter the fit weighted by how the landmark lane
#: recorded them. A MEASURED point and an ESTIMATED one are different
#: evidence and are not averaged as if they were the same.
CONFIDENCE_WEIGHT = {
    Confidence.MEASURED.value: 1.0,
    Confidence.ESTIMATED.value: 0.5,
}
VISIBILITY_WEIGHT = {
    Visibility.VISIBLE.value: 1.0,
    Visibility.PARTIAL.value: 0.5,
}

EXPERIMENTAL_PARAMETERS = {
    "min_correspondence_weight": {
        "value": MIN_CORRESPONDENCE_WEIGHT,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "residual as a function of correspondence weight on the "
            "synthetic recovery corpus; the minimum belongs where "
            "residual stops falling steeply",
    },
    "min_landmark_spread": {
        "value": MIN_LANDMARK_SPREAD,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the smallest landmark spread that still recovers a known "
            "synthetic camera within tolerance",
    },
    "max_usable_landmark_rms": {
        "value": MAX_USABLE_LANDMARK_RMS,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the residual distribution of a known-good recovery "
            "against a deliberately mismatched view; the threshold "
            "must separate the two, and no candidate-specific number "
            "may be used to set it",
    },
    "max_low_confidence_landmark_rms": {
        "value": MAX_LOW_CONFIDENCE_LANDMARK_RMS,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "as above, for the weaker band",
    },
    "min_usable_iou": {
        "value": MIN_USABLE_IOU,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "IoU of a self-comparison (the candidate rendered through "
            "its own camera) versus a deliberately mis-posed one",
    },
    "min_low_confidence_iou": {
        "value": MIN_LOW_CONFIDENCE_IOU,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed": "as above, for the weaker band",
    },
    "silhouette_weight": {
        "value": SILHOUETTE_WEIGHT,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "a sweep of the weight against recovery error on "
            "synthetic cases where the two terms disagree",
    },
    "perspective_margin": {
        "value": PERSPECTIVE_MARGIN,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the improvement a perspective model gives on synthetic "
            "ORTHOGRAPHIC evidence, which bounds what counts as noise",
    },
    "neck_band_fraction": {
        "value": NECK_BAND_FRACTION,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "sensitivity of the fitted parameters to the band, which "
            "is reported per view as `neck_band_sensitivity`",
    },
}


# =====================================================================
# 2. Deterministic optimiser primitives
# =====================================================================

#: Free parameters in the fixed order the optimiser sweeps them. Order
#: is part of the determinism contract: changing it changes the path
#: and therefore the digest.
PARAMETER_ORDER = ("yaw_deg", "pitch_deg", "roll_deg",
                   "subject_scale", "centre_u", "centre_v")
PERSPECTIVE_PARAMETER_ORDER = PARAMETER_ORDER + ("distance_m",)

#: Initial bracket per parameter, halved each sweep. `subject_scale`
#: and `distance_m` are MULTIPLICATIVE (a factor of 1 + span either
#: way); the rest are additive in their own unit.
_BRACKET = {
    "yaw_deg": 90.0, "pitch_deg": 60.0, "roll_deg": 45.0,
    "subject_scale": 4.0, "centre_u": 0.5, "centre_v": 0.5,
    "distance_m": 4.0,
}
_MULTIPLICATIVE = frozenset({"subject_scale", "distance_m"})

_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0

#: Phase A fits landmarks only and is cheap, so it can afford the full
#: sweep schedule and the multi-start grid. Phase B adds the silhouette
#: term and starts from Phase A's answer, so it is a bounded polish.
_SWEEPS_LANDMARK = 24
_LINE_STEPS_LANDMARK = 32
_SWEEPS_JOINT = 8
_LINE_STEPS_JOINT = 20

#: The production schedule. It is part of the determinism contract and
#: is recorded inside every camera's `algorithm` block, so a camera
#: fitted on a coarser schedule cannot be mistaken for a frozen one:
#: the schedule is in the payload the digest is taken over. A caller
#: may override it — tests do, to stay fast — and the record then says
#: so.
SCHEDULE = {
    "landmark_sweeps": _SWEEPS_LANDMARK,
    "landmark_line_steps": _LINE_STEPS_LANDMARK,
    "joint_sweeps": _SWEEPS_JOINT,
    "joint_line_steps": _LINE_STEPS_JOINT,
}


def _schedule(override: dict | None) -> dict:
    if not override:
        return dict(SCHEDULE)
    unknown = sorted(set(override) - set(SCHEDULE))
    if unknown:
        raise RefCameraError(f"unknown schedule keys {unknown}")
    merged = dict(SCHEDULE)
    merged.update({k: int(v) for k, v in override.items()})
    if min(merged.values()) < 1:
        raise RefCameraError("every schedule count must be at least 1")
    return merged

#: Deterministic multi-start over yaw, in degrees relative to the seed.
#: Yaw is the only parameter that wraps and the one most likely to be
#: seeded badly.
_YAW_STARTS = (0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0)


def _line_search(params, key, low, high, cost, steps):
    """Golden-section search on one parameter, FIXED step count.

    A fixed number of steps rather than a tolerance test: a
    tolerance-driven loop runs a different number of iterations on
    different inputs, and the answer stops being reproducible at the
    last bit.
    """
    a, b = low, high
    c = b - _GOLDEN * (b - a)
    d = a + _GOLDEN * (b - a)
    fc = cost({**params, key: c})
    fd = cost({**params, key: d})
    for _ in range(steps):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN * (b - a)
            fc = cost({**params, key: c})
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN * (b - a)
            fd = cost({**params, key: d})
    return (a + b) / 2.0


def _descend(params, cost, order, sweeps, steps):
    """One cyclic coordinate-descent run from a given start."""
    params = dict(params)
    bracket = {key: _BRACKET[key] for key in order}
    for _sweep in range(sweeps):
        for key in order:
            span = bracket[key]
            if key in _MULTIPLICATIVE:
                low = max(params[key] / (1.0 + span), 1e-6)
                high = params[key] * (1.0 + span)
            else:
                low, high = params[key] - span, params[key] + span
            params[key] = _line_search(params, key, low, high, cost,
                                       steps)
            bracket[key] = span * 0.5
    return params


def _normalise_angles(params: dict) -> dict:
    """Fold each angle into (-180, 180].

    `basis` is 360-periodic in each of yaw, pitch and roll separately,
    so this names the same camera. It matters because the multi-start
    grid can land on a yaw of -324.99 where 35.01 is meant, and two
    records of the SAME camera that differ by a turn would carry
    different digests and read as different cameras in a report.
    """
    out = dict(params)
    for key in ("yaw_deg", "pitch_deg", "roll_deg"):
        if key in out:
            angle = float(out[key]) % 360.0
            out[key] = angle - 360.0 if angle > 180.0 else angle
    return out


def _multistart_descend(base, cost, order, sweeps, steps):
    """Coordinate descent made global over yaw by a fixed grid.

    The seeded start runs first; the grid is only paid for when the
    seeded start does not already land the best answer. Ties break on
    grid order, which is constant, so the result is deterministic.
    """
    best = _descend(base, cost, order, sweeps, steps)
    score = cost(best)
    for offset in _YAW_STARTS:
        if offset == 0.0:
            continue
        trial = dict(base)
        trial["yaw_deg"] = base["yaw_deg"] + offset
        trial = _descend(trial, cost, order, sweeps, steps)
        value = cost(trial)
        if value < score:
            best, score = trial, value
    return best, score


# =====================================================================
# 3. An exact, vectorised silhouette rasteriser
# =====================================================================
#
# `factory.rc1.silhouette.rasterise` is the frozen definition of what a
# rasterised silhouette IS, and it is correct — but it loops over faces
# in Python, which costs about 160 ms per call on this mesh. The
# objective is evaluated thousands of times, so this is a scanline
# reformulation of exactly the same rule: a pixel is set iff its CENTRE
# lies inside at least one triangle. `test_refcamera.py` asserts the
# two agree bit for bit on the real candidate mesh, which is what makes
# it a reimplementation rather than an approximation.
#
# An earlier attempt splatted projected vertices and closed the result
# morphologically. It was rejected: it agreed with the frozen
# rasteriser only to an IoU of 0.91-0.94 and got WORSE as resolution
# rose, because it depends on vertex spacing rather than on geometry.
# A calibration frozen by digest cannot rest on that.


def triangulate(faces) -> np.ndarray:
    """Fan-triangulate polygon faces, in the frozen rasteriser's order."""
    tris = []
    for face in faces:
        index = list(face)
        for corner in range(1, len(index) - 1):
            tris.append((index[0], index[corner], index[corner + 1]))
    if not tris:
        raise RefCameraError("mesh has no triangles")
    return np.asarray(tris, dtype=np.int64)


def fill_triangles(px, py, tris, height: int, width: int) -> np.ndarray:
    """Rasterise triangles given in PIXEL coordinates (x right, y down).

    Same containment rule as `factory.rc1.silhouette.rasterise`:
    degenerate triangles are skipped, and a pixel is inside when its
    centre is inside the closed triangle.
    """
    px = np.asarray(px, dtype=np.float64)
    py = np.asarray(py, dtype=np.float64)
    corners = [(px[tris[:, i]], py[tris[:, i]]) for i in range(3)]
    (ax, ay), (bx, by), (cx, cy) = corners
    area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    keep = np.abs(area) >= 1e-12
    if not keep.any():
        return np.zeros((height, width), dtype=bool)
    xs = [c[0][keep] for c in corners]
    ys = [c[1][keep] for c in corners]
    ylo = np.minimum(np.minimum(ys[0], ys[1]), ys[2])
    yhi = np.maximum(np.maximum(ys[0], ys[1]), ys[2])
    # rows whose centre (j + 0.5) lies within the triangle's y span
    j0 = np.maximum(np.ceil(ylo - 0.5), 0.0).astype(np.int64)
    j1 = np.minimum(np.floor(yhi - 0.5), height - 1).astype(np.int64)
    count = np.maximum(j1 - j0 + 1, 0)
    total = int(count.sum())
    if total == 0:
        return np.zeros((height, width), dtype=bool)
    which = np.repeat(np.arange(len(count)), count)
    starts = np.concatenate([[0], np.cumsum(count)[:-1]])
    rows = j0[which] + (np.arange(total) - np.repeat(starts, count))
    centre_y = rows + 0.5
    left = np.full(total, np.inf)
    right = np.full(total, -np.inf)
    for p, q in ((0, 1), (1, 2), (2, 0)):
        x0, y0 = xs[p][which], ys[p][which]
        x1, y1 = xs[q][which], ys[q][which]
        span = y1 - y0
        hit = ((np.minimum(y0, y1) <= centre_y)
               & (centre_y <= np.maximum(y0, y1)) & (span != 0.0))
        ratio = np.where(hit, (centre_y - y0)
                         / np.where(span == 0.0, 1.0, span), 0.0)
        crossing = x0 + ratio * (x1 - x0)
        left = np.where(hit, np.minimum(left, crossing), left)
        right = np.where(hit, np.maximum(right, crossing), right)
    good = np.isfinite(left) & np.isfinite(right)
    rows, left, right = rows[good], left[good], right[good]
    i0 = np.maximum(np.ceil(left - 0.5), 0.0).astype(np.int64)
    i1 = np.minimum(np.floor(right - 0.5), width - 1).astype(np.int64)
    inside = i1 >= i0
    rows, i0, i1 = rows[inside], i0[inside], i1[inside]
    diff = np.zeros((height, width + 1), dtype=np.int32)
    np.add.at(diff, (rows, i0), 1)
    np.add.at(diff, (rows, i1 + 1), -1)
    return np.cumsum(diff[:, :width], axis=1) > 0


# =====================================================================
# 4. The candidate mesh, and the fit frame
# =====================================================================

_MESH_CACHE: dict = {}


def candidate_mesh() -> dict:
    """`feline-head-2.0.0` on the production body, built in pure Python.

    An unapproved work in progress. Building it here is measurement,
    not promotion.
    """
    if "mesh" in _MESH_CACHE:
        return _MESH_CACHE["mesh"]
    scripts = str(REPO_ROOT / "blender_scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from builder.v2 import beeruz_assembly, feline_head2

    avatar = beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2, with_weights=False)
    head = avatar["head"]
    verts = np.asarray(avatar["verts"], dtype=np.float64)
    head_verts = np.asarray(head["verts"], dtype=np.float64)
    body_tris = triangulate(avatar["faces"])
    # geometry that can enter the scored silhouette band
    live = verts[:, 2] >= GEOMETRY_Z_FLOOR
    keep = live[body_tris].all(axis=1)
    mesh = {
        "candidate": CANDIDATE,
        "verts": verts,
        "tris": body_tris,
        "silhouette_tris": body_tris[keep],
        "dropped_tris": body_tris[~keep],
        "head_verts": head_verts,
        "head_faces": head["faces"],
        "head_regions": np.asarray(head["regions"], dtype=object),
        "head_rows": head["grid_rows"],
        "head_row_labels": list(head["row_labels"]),
        "head_version": head.get("version"),
        "digest": _mesh_digest(verts, avatar["faces"], head_verts),
    }
    _MESH_CACHE["mesh"] = mesh
    return mesh


def _mesh_digest(verts, faces, head_verts) -> str:
    sha = hashlib.sha256()
    sha.update(np.round(np.asarray(verts, dtype=np.float64),
                        9).tobytes())
    sha.update(np.round(np.asarray(head_verts, dtype=np.float64),
                        9).tobytes())
    flat = np.asarray([i for face in faces for i in face],
                      dtype=np.int64)
    sha.update(flat.tobytes())
    sha.update(np.asarray([len(f) for f in faces],
                          dtype=np.int64).tobytes())
    return sha.hexdigest()


def view_frame(view: ViewId) -> dict:
    """The square-normalised fit frame for a view's frozen crop."""
    view = ViewId(view)
    box = views.view_crop(view)
    aspect = box["height"] / box["width"]
    grid_width = FIT_RASTER
    grid_height = int(round(FIT_RASTER * aspect))
    return {
        "view": view.value,
        "crop": {k: box[k] for k in ("x0", "y0", "x1", "y1",
                                     "width", "height")},
        "aspect": float(aspect),
        "grid": [grid_height, grid_width],
        "semantics":
            "fit coordinates are SQUARE-NORMALISED: x = u, "
            "y = v * crop_height / crop_width, both measured in units "
            "of CROP WIDTH with y running DOWN. One unit of either "
            "axis is the crop's full width, so a camera's isotropic "
            "subject_scale is isotropic in pixels too.",
    }


def to_square(frame: dict, u, v):
    """Crop-normalised (u, v) -> square-normalised fit coordinates."""
    return np.stack([np.asarray(u, dtype=np.float64),
                     np.asarray(v, dtype=np.float64) * frame["aspect"]],
                    axis=-1)


def to_crop_normalised(frame: dict, x, y):
    """Square-normalised fit coordinates -> crop-normalised (u, v)."""
    return (float(x), float(y) / frame["aspect"])


def to_sheet_pixels(frame: dict, x, y):
    """Square-normalised fit coordinates -> SHEET pixels."""
    u, v = to_crop_normalised(frame, x, y)
    box = views.view_crop(ViewId(frame["view"]))
    return to_sheet(box, u, v)


# =====================================================================
# 5. Pairing reference landmarks with the candidate mesh
# =====================================================================
#
# The rule the whole section obeys: a mesh analogue is either
# MECHANICAL — a selection rule anybody could re-run and get the same
# vertex from — or it does not exist and the landmark is refused. There
# is no third option in which a plausible-looking world point is
# invented so that a slot can be filled.

#: Landmarks deliberately NOT paired, and why. Absence from the fit is
#: the honest handling of a landmark whose mesh analogue would have to
#: be authored rather than derived.
UNPAIRED: dict = {
    "neck_junction.L": (
        "the reference lane obtains it as the DEEPEST CONCAVITY where "
        "the head outline meets the neck. That is not an extremum, so "
        "the brief's mechanical pairing rule does not reach it, and "
        "the candidate's head-to-neck transition is a monotone taper "
        "with no interior minimum for a concavity search to find. "
        "Pairing it would mean inventing an analogue."),
    "neck_junction.R": "see neck_junction.L",
    "occiput.C": (
        "never usable in any view: the landmark lane could not place "
        "it, so there is no image side to pair with"),
    "skull_side.L": (
        "never usable in any view: the ear base covers the lateral "
        "cranium in every one of them"),
    "skull_side.R": "see skull_side.L",
    "jaw_angle.L": (
        "never usable in any view; the gonial corner is not visible "
        "as a distinct feature in this character's painted jaw"),
    "jaw_angle.R": "see jaw_angle.L",
    "brow_peak.L": (
        "the candidate has no brow PEAK to pair with. Its `brow` "
        "region is exactly two grid rows of constant height (15 "
        "vertices per side at z=1.672806), so 'highest point of the "
        "brow ridge' selects a 15-way tie and the tie-break, not the "
        "anatomy, decides the answer — it silently picked different "
        "vertices on the two sides. Any rule that resolved it would "
        "be authored rather than derived, so the landmark is refused. "
        "That the candidate's brow ridge is flat is itself a finding "
        "for the region-parameter lane, not something to fit around."),
    "brow_peak.R": "see brow_peak.L",
}

#: Landmarks paired to a FIXED mesh point. Each entry is
#: (vertex-set, half, selector), where the selector is a mechanical
#: rule over that vertex set. `half` is the ANATOMICAL side: the
#: character's own left is +X, matching the project convention.
STATIC_PAIRINGS: dict = {
    "eye_centre.L": ("eye_rim", Side.LEFT, "centroid"),
    "eye_centre.R": ("eye_rim", Side.RIGHT, "centroid"),
    "canthus_inner.L": ("eye_rim", Side.LEFT, "medial"),
    "canthus_inner.R": ("eye_rim", Side.RIGHT, "medial"),
    "canthus_outer.L": ("eye_rim", Side.LEFT, "lateral"),
    "canthus_outer.R": ("eye_rim", Side.RIGHT, "lateral"),
    "eye_apex_upper.L": ("eye_rim", Side.LEFT, "highest"),
    "eye_apex_upper.R": ("eye_rim", Side.RIGHT, "highest"),
    "eye_apex_lower.L": ("eye_rim", Side.LEFT, "lowest"),
    "eye_apex_lower.R": ("eye_rim", Side.RIGHT, "lowest"),
    "brow_inner.L": ("brow", Side.LEFT, "medial"),
    "brow_inner.R": ("brow", Side.RIGHT, "medial"),
    "nose_tip.C": ("nose", Side.CENTRE, "foremost"),
    "nose_root.C": ("row:nose_root", Side.CENTRE, "foremost"),
    "nose_bridge.C": ("row:nose_tip->nose_root", Side.CENTRE,
                      "foremost"),
    "nose_side.L": ("nose", Side.LEFT, "lateral"),
    "nose_side.R": ("nose", Side.RIGHT, "lateral"),
    "muzzle_side.L": ("muzzle_mass", Side.LEFT, "lateral"),
    "muzzle_side.R": ("muzzle_mass", Side.RIGHT, "lateral"),
    "muzzle_upper.C": ("muzzle", Side.CENTRE, "highest"),
    "muzzle_lower.C": ("muzzle", Side.CENTRE, "lowest"),
    "whisker_pad_centre.L": ("whisker_pad", Side.LEFT, "centroid"),
    "whisker_pad_centre.R": ("whisker_pad", Side.RIGHT, "centroid"),
    "mouth_corner.L": ("lip", Side.LEFT, "lateral"),
    "mouth_corner.R": ("lip", Side.RIGHT, "lateral"),
    "mouth_upper.C": ("lip", Side.CENTRE, "highest"),
    "mouth_lower.C": ("lip", Side.CENTRE, "lowest"),
    "forehead_centre.C": ("row:forehead", Side.CENTRE, "foremost"),
    "ear_inner.L": ("ear_inner", Side.LEFT, "centroid"),
    "ear_inner.R": ("ear_inner", Side.RIGHT, "centroid"),
    "ear_root_front.L": ("ear_root", Side.LEFT, "foremost"),
    "ear_root_front.R": ("ear_root", Side.RIGHT, "foremost"),
    "ear_root_rear.L": ("ear_root", Side.LEFT, "rearmost"),
    "ear_root_rear.R": ("ear_root", Side.RIGHT, "rearmost"),
}

#: Landmarks paired to a PROJECTED EXTREMUM of the mesh under the
#: camera being tested, restricted to a region and an anatomical half.
#: `axis` says which fit axis the extremum is taken along, and it is
#: also the only axis along which the residual is scored — such a point
#: is not localised perpendicular to its own extremum direction.
#:
#:   "top"      minimum y in the fit frame (y runs down)
#:   "bottom"   maximum y
#:   "outer"    furthest from the projected head centre along x, within
#:              the named ANATOMICAL half. Anchoring it to the half
#:              rather than to a side of the picture is what makes a
#:              mirrored camera expensive instead of free.
#:   "facing"   furthest along x in the direction the REFERENCE lane
#:              measured the face to point. Reference evidence, not a
#:              camera-derived direction, so a mirrored camera cannot
#:              satisfy it by flipping its own definition.
EXTREMUM_PAIRINGS: dict = {
    "crown.C": ("cranial_vault", Side.CENTRE, "top"),
    "ear_tip.L": ("ear_outer", Side.LEFT, "top"),
    "ear_tip.R": ("ear_outer", Side.RIGHT, "top"),
    "ear_side.L": ("ear_outer", Side.LEFT, "outer"),
    "ear_side.R": ("ear_outer", Side.RIGHT, "outer"),
    "jaw_side.L": ("jaw_mass", Side.LEFT, "outer"),
    "jaw_side.R": ("jaw_mass", Side.RIGHT, "outer"),
    "chin_bottom.C": ("chin", Side.CENTRE, "bottom"),
    "chin_front.C": ("chin", Side.CENTRE, "facing"),
}

#: Divergences between what the reference lane measured and what the
#: mesh analogue is. Recorded rather than smoothed over, because a
#: reader comparing a per-landmark residual needs to know which of
#: them are not quite the same question on both sides.
PAIRING_CAVEATS: dict = {
    "chin_bottom.C": (
        "the landmark lane takes the LOWEST ROW OF THE ANATOMY MASK, "
        "which above a neck cut is as much jaw and neck as chin. The "
        "mesh analogue is the lowest projected point of the CHIN "
        "region, which is the contract's own definition of the "
        "landmark. On a candidate whose jaw is deeper than the "
        "painting's, the two are not the same point and this "
        "landmark's residual will overstate the disagreement."),
    "forehead_centre.C": (
        "'midline of the forehead plane' has no distinguished vertex; "
        "the analogue is the foremost midline vertex of the mesh's "
        "own named `forehead` row, which is a defensible choice but "
        "not a unique one"),
    "nose_bridge.C": (
        "the mesh's bridge is a smooth ramp with no feature at its "
        "midpoint; the analogue is the foremost midline vertex of the "
        "row the head builder names between nose_tip and nose_root"),
}

#: A midline vertex set is the narrow band about x = 0, as a fraction
#: of the set's OWN lateral span, so "at the midline" means the same
#: thing on a wide row and on a narrow one.
_MIDLINE_FRACTION = 0.15
_EAR_ROOT_BAND = 0.10


def _check_tables() -> None:
    """The pairing tables must agree with the frozen vocabulary.

    Checked at import rather than trusted: a landmark id that drifts
    out of `contracts.LANDMARKS`, or an extremum pairing for something
    the contract does not consider silhouette-derivable, is a table
    that has quietly stopped describing the same measurement.
    """
    for table, label in ((STATIC_PAIRINGS, "STATIC_PAIRINGS"),
                         (EXTREMUM_PAIRINGS, "EXTREMUM_PAIRINGS"),
                         (UNPAIRED, "UNPAIRED")):
        unknown = sorted(set(table) - set(LANDMARKS))
        if unknown:
            raise RefCameraError(
                f"{label} names {unknown}, which are not in the "
                f"AF-RC1G landmark vocabulary")
    for name in EXTREMUM_PAIRINGS:
        if name not in SILHOUETTE_DERIVABLE:
            raise RefCameraError(
                f"{name} is paired as a projected extremum but the "
                f"contract does not call it silhouette-derivable")
    for name in STATIC_PAIRINGS:
        landmark_side(name)          # rejects a malformed id
    overlap = sorted(set(STATIC_PAIRINGS) & set(EXTREMUM_PAIRINGS))
    if overlap:
        raise RefCameraError(
            f"{overlap} are paired twice; a landmark is either a fixed "
            f"mesh point or a projected extremum, never both")
    both = sorted(set(UNPAIRED) & (set(STATIC_PAIRINGS)
                                   | set(EXTREMUM_PAIRINGS)))
    if both:
        raise RefCameraError(
            f"{both} are listed as unpaired and also paired")


def _vertex_set(mesh: dict, name: str) -> np.ndarray:
    """Indices of a named vertex set on the HEAD submesh."""
    regions = mesh["head_regions"]
    if name.startswith("row:"):
        label = name[4:]
        try:
            row = mesh["head_row_labels"].index(label)
        except ValueError:
            raise RefCameraError(
                f"the head builder has no row named {label!r}; the "
                f"pairing table is out of date with the mesh"
            ) from None
        return np.asarray([i for i in mesh["head_rows"][row]
                           if isinstance(i, (int, np.integer))],
                          dtype=np.int64)
    if name == "muzzle_mass":
        return np.nonzero((regions == "muzzle")
                          | (regions == "whisker_pad"))[0]
    if name == "jaw_mass":
        return np.nonzero((regions == "jaw") | (regions == "cheek")
                          | (regions == "chin"))[0]
    if name == "cranial_vault":
        labels = mesh["head_row_labels"]
        first = labels.index("brow->forehead")
        wanted = set()
        for row in range(first, len(labels)):
            wanted.update(i for i in mesh["head_rows"][row]
                          if isinstance(i, (int, np.integer)))
        return np.asarray(sorted(wanted), dtype=np.int64)
    if name == "ear_root":
        ear = np.nonzero(regions == "ear_outer")[0]
        z = mesh["head_verts"][ear, 2]
        limit = z.min() + _EAR_ROOT_BAND * (z.max() - z.min())
        return ear[z <= limit]
    index = np.nonzero(regions == name)[0]
    if index.size == 0:
        raise RefCameraError(
            f"the candidate mesh has no region named {name!r}")
    return index


def _restrict_half(mesh: dict, index: np.ndarray, side: Side
                   ) -> np.ndarray:
    """Keep only the vertices on an ANATOMICAL side. +X is the
    character's own LEFT, matching the project convention."""
    if index.size == 0:
        return index
    x = mesh["head_verts"][index, 0]
    if side is Side.LEFT:
        return index[x > 0.0]
    if side is Side.RIGHT:
        return index[x < 0.0]
    span = float(np.abs(x).max())
    band = index[np.abs(x) <= _MIDLINE_FRACTION * span]
    # a set with no vertex exactly on the midline still has a nearest
    # one; refusing here would drop a landmark for a rounding reason
    return band if band.size else index[[int(np.argmin(np.abs(x)))]]


def _select(mesh: dict, index: np.ndarray, rule: str) -> np.ndarray:
    """Apply a mechanical selection rule to a vertex set.

    Ties break on the LOWEST VERTEX INDEX, so a symmetric mesh gives
    the same answer on every run.
    """
    pts = mesh["head_verts"][index]
    if index.size == 0:
        raise RefCameraError(f"empty vertex set for rule {rule!r}")
    if rule == "centroid":
        return pts.mean(axis=0)
    if rule == "highest":
        key = -pts[:, 2]
    elif rule == "lowest":
        key = pts[:, 2]
    elif rule == "foremost":
        key = pts[:, 1]              # -Y is the direction the face looks
    elif rule == "rearmost":
        key = -pts[:, 1]
    elif rule == "lateral":
        key = -np.abs(pts[:, 0])
    elif rule == "medial":
        key = np.abs(pts[:, 0])
    else:
        raise RefCameraError(f"unknown selection rule {rule!r}")
    return pts[int(np.lexsort((index, key))[0])]


def mesh_landmark_points(mesh: dict | None = None) -> dict:
    """Every STATIC landmark's world point on the candidate mesh."""
    mesh = candidate_mesh() if mesh is None else mesh
    out = {}
    for name, (vset, side, rule) in sorted(STATIC_PAIRINGS.items()):
        index = _restrict_half(mesh, _vertex_set(mesh, vset), side)
        if index.size == 0:
            raise RefCameraError(
                f"{name}: no candidate vertices on the {side.value} "
                f"side of {vset!r}")
        out[name] = _select(mesh, index, rule)
    return out


def extremum_vertex_sets(mesh: dict | None = None) -> dict:
    """Every EXTREMUM landmark's candidate vertex pool and axis."""
    mesh = candidate_mesh() if mesh is None else mesh
    out = {}
    for name, (vset, side, axis) in sorted(EXTREMUM_PAIRINGS.items()):
        index = _restrict_half(mesh, _vertex_set(mesh, vset), side)
        if index.size == 0:
            raise RefCameraError(
                f"{name}: no candidate vertices on the {side.value} "
                f"side of {vset!r}")
        out[name] = {"index": index, "axis": axis, "side": side,
                     "set": vset}
    return out


# =====================================================================
# 6. Reference evidence
# =====================================================================


def load_reference_landmarks() -> dict:
    from factory.rc1g import landmarks as landmarks_module
    return landmarks_module.load_landmarks()


def reference_evidence(view: ViewId, data: dict | None = None) -> dict:
    """Everything measured about ONE view that this lane consumes.

    Landmark coordinates come from the frozen annotation set and are
    converted into the square-normalised fit frame. Masks come from the
    frozen mask layers. Nothing is re-read from the sheet's pixels
    here: the sheet's own hash is verified, and then the frozen
    measurements are used as they stand.
    """
    from factory.rc1g import silhouettes

    view = ViewId(view)
    data = load_reference_landmarks() if data is None else data
    frame = view_frame(view)
    record = data["views"][view.value]

    static, extremum, skipped = {}, {}, {}
    for name, annotation in sorted(record["landmarks"].items()):
        if not usable_landmark(annotation):
            continue
        if name in UNPAIRED:
            skipped[name] = f"not paired: {UNPAIRED[name]}"
            continue
        weight = (CONFIDENCE_WEIGHT.get(annotation["confidence"], 0.0)
                  * VISIBILITY_WEIGHT.get(annotation["visibility"], 0.0))
        if weight <= 0.0:
            skipped[name] = (
                f"weight 0 for {annotation['visibility']}/"
                f"{annotation['confidence']}")
            continue
        point = to_square(frame, annotation["u"], annotation["v"])
        entry = {
            "image": [float(point[0]), float(point[1])],
            "weight": float(weight),
            "confidence": annotation["confidence"],
            "visibility": annotation["visibility"],
            "region": annotation["region"],
            "side": annotation["side"],
        }
        if name in STATIC_PAIRINGS:
            static[name] = entry
        elif name in EXTREMUM_PAIRINGS:
            extremum[name] = entry
        else:
            skipped[name] = (
                "in the vocabulary but not in either pairing table; "
                "no mechanical mesh analogue was defined for it")

    masks = silhouettes.load_masks(view)
    subject = masks["masks"][MaskKind.SUBJECT.value]
    uncertain = masks["masks"][MaskKind.UNCERTAIN.value]
    sidecar = masks["sidecar"]
    grid_h, grid_w = frame["grid"]
    band_row = _scored_band_row(sidecar, frame)

    return {
        "view": view.value,
        "frame": frame,
        "static": static,
        "extremum": extremum,
        "skipped": skipped,
        "facing_sign": int(record["facing_sign"]),
        "shows_anatomical_side": record["shows_anatomical_side"],
        "role": record["role"],
        "subject_grid": _downsample(subject, grid_h, grid_w),
        "uncertain_grid": _downsample(uncertain, grid_h, grid_w),
        "scored_rows": band_row,
        "mask_sidecar": sidecar,
        "mask_digest": silhouettes.mask_digest(view,
                                               MaskKind.SUBJECT),
        "landmarks_digest": data["digest"],
    }


def _scored_band_row(sidecar: dict, frame: dict) -> int:
    """Last grid row the silhouette term scores.

    Rows below the reference's own measured neck cut, less a band, are
    scored by neither side: the painting's neck cut and the candidate's
    neck weld are both arbitrary with respect to anatomy, and they are
    not at the same height.
    """
    measurements = sidecar["measurements"]
    cut = float(sidecar["neck_cut"]["row"])
    height = max(float(measurements["bottom_row"])
                 - float(measurements["top_row"]), 1.0)
    last = cut - NECK_BAND_FRACTION * height
    grid_h, _grid_w = frame["grid"]
    row = int(math.floor(last * grid_h / frame["crop"]["height"]))
    return max(0, min(grid_h - 1, row))


def _downsample(mask: np.ndarray, grid_h: int, grid_w: int
                ) -> np.ndarray:
    """Exact area-fraction downsample, thresholded at half coverage.

    Every source pixel belongs to exactly one target cell, so the
    fraction is a true area fraction and the result does not depend on
    traversal order.
    """
    height, width = mask.shape
    rows = (np.arange(height) * grid_h) // height
    cols = (np.arange(width) * grid_w) // width
    index = (rows[:, None] * grid_w + cols[None, :]).ravel()
    total = np.bincount(index, minlength=grid_h * grid_w)
    covered = np.bincount(index, weights=mask.ravel().astype(np.float64),
                          minlength=grid_h * grid_w)
    fraction = np.divide(covered, np.maximum(total, 1))
    return (fraction >= 0.5).reshape(grid_h, grid_w)


# =====================================================================
# 7. The objective
# =====================================================================


def _image_axis_directions(cam: dict) -> dict:
    """Where each world axis points in the fit frame.

    A projected extremum only exists along an axis the world direction
    actually reaches; when a world axis projects to nothing (the
    lateral axis in a true profile), the extremum along it is
    undefined and the landmark is dropped for that camera rather than
    resolved by a tie-break.
    """
    right, up, _forward = basis(cam["yaw_deg"], cam["pitch_deg"],
                                cam["roll_deg"])
    out = {}
    for name, axis in (("x", np.array([1.0, 0.0, 0.0])),
                       ("y", np.array([0.0, 1.0, 0.0])),
                       ("z", np.array([0.0, 0.0, 1.0]))):
        # image displacement for a world step: (du, dv) with v DOWN
        out[name] = np.array([float(axis @ right), -float(axis @ up)])
    return out


def _extremum_points(cam: dict, pools: dict, evidence: dict,
                     projected_head: np.ndarray) -> dict:
    """Each extremum landmark's projected position under `cam`.

    Ties break on the lowest vertex index, so a symmetric mesh gives
    the same point on every run.
    """
    facing = evidence["facing_sign"]
    centre_x = float(projected_head[:, 0].mean())
    lateral_reach = float(abs(_image_axis_directions(cam)["x"][0]))
    out = {}
    for name in sorted(evidence["extremum"]):
        pool = pools[name]
        pts = projected_head[pool["index"]]
        axis = pool["axis"]
        if axis == "top":
            key, component = pts[:, 1], 1
        elif axis == "bottom":
            key, component = -pts[:, 1], 1
        elif axis == "outer":
            # "outermost point of the character's LEFT half" only
            # means something while the lateral axis still reaches the
            # image. In a true profile it does not: both halves project
            # onto each other, and the outermost point of one of them
            # is a tie-break, not a measurement.
            if lateral_reach < 1e-3:
                continue
            key, component = -np.abs(pts[:, 0] - centre_x), 0
        elif axis == "facing":
            # the facing direction is an IMAGE axis the reference lane
            # measured, so this stays defined in exactly the profile
            # and three-quarter views where `outer` does not
            if facing == 0:
                continue
            key, component = -facing * pts[:, 0], 0
        else:
            raise RefCameraError(f"unknown extremum axis {axis!r}")
        pick = int(np.lexsort((pool["index"], key))[0])
        out[name] = (float(pts[pick, 0]), float(pts[pick, 1]),
                     component)
    return out


def _iou(candidate: np.ndarray, evidence: dict) -> tuple:
    """Silhouette agreement over the scored band.

    `uncertain` cells are scored by neither side: the silhouette lane
    recorded them precisely because it could not decide, and forcing a
    decision here would invent evidence it declined to give.
    """
    reference = evidence["subject_grid"]
    valid = np.zeros_like(reference)
    valid[:evidence["scored_rows"] + 1, :] = True
    valid &= ~evidence["uncertain_grid"]
    a = reference & valid
    b = candidate & valid
    union = int((a | b).sum())
    if union == 0:
        return 0.0, 0.0, 0
    intersection = int((a & b).sum())
    dice = (2.0 * intersection / (int(a.sum()) + int(b.sum()))
            if (a.sum() + b.sum()) else 0.0)
    return intersection / union, float(dice), union


def make_objective(evidence: dict, mesh: dict, template: dict,
                   static_points: dict, pools: dict, *,
                   use_silhouette: bool):
    """Build the deterministic cost function for one view.

    Returns `(cost, detail)`. `cost` takes a parameter dict and returns
    a scalar; `detail` returns the full breakdown for a final answer.
    """
    frame = evidence["frame"]
    grid_h, grid_w = frame["grid"]
    head = mesh["head_verts"]
    sil_verts = mesh["verts"]
    sil_tris = mesh["silhouette_tris"]
    names_static = sorted(evidence["static"])
    world_static = (np.array([static_points[n] for n in names_static],
                             dtype=np.float64)
                    if names_static else np.zeros((0, 3)))
    image_static = (np.array([evidence["static"][n]["image"]
                              for n in names_static], dtype=np.float64)
                    if names_static else np.zeros((0, 2)))
    weight_static = (np.array([evidence["static"][n]["weight"]
                               for n in names_static], dtype=np.float64)
                     if names_static else np.zeros(0))

    def evaluate(params: dict, full: bool = False):
        cam = dict(template)
        cam.update(params)
        if cam["subject_scale"] <= 1e-9:
            return (float("inf"), None) if full else float("inf")
        if cam["projection"] == "perspective" and \
                cam.get("distance_m", 0.0) <= 1e-6:
            return (float("inf"), None) if full else float("inf")
        try:
            projected_head = project(cam, head)
            if len(world_static):
                projected_static = project(cam, world_static)
            else:
                projected_static = np.zeros((0, 2))
        except CameraError:
            return (float("inf"), None) if full else float("inf")
        if not np.isfinite(projected_head).all():
            return (float("inf"), None) if full else float("inf")

        per_landmark = {}
        squares, weights = [], []
        for i, name in enumerate(names_static):
            delta = projected_static[i] - image_static[i]
            error = float(np.hypot(delta[0], delta[1]))
            per_landmark[name] = {
                "error": error,
                "delta": [float(delta[0]), float(delta[1])],
                "kind": "static",
                "region": evidence["static"][name]["region"]}
            squares.append(weight_static[i] * error * error)
            weights.append(weight_static[i])
        extrema = _extremum_points(cam, pools, evidence,
                                   projected_head)
        for name, (px, py, component) in sorted(extrema.items()):
            entry = evidence["extremum"][name]
            target = entry["image"]
            value = (px, py)[component]
            error = abs(value - target[component])
            delta = [0.0, 0.0]
            delta[component] = float(value - target[component])
            # an extremum supplies ONE equation, so it enters at half
            # the weight of a 2-D correspondence
            weight = 0.5 * entry["weight"]
            per_landmark[name] = {"error": float(error),
                                  "delta": delta, "kind": "extremum",
                                  "axis": ("x", "y")[component],
                                  "region": entry["region"]}
            squares.append(weight * error * error)
            weights.append(weight)
        total_weight = float(sum(weights))
        if total_weight <= 0.0:
            return (float("inf"), None) if full else float("inf")
        landmark_rms = math.sqrt(float(sum(squares)) / total_weight)

        # The silhouette is always computed for a `full` answer, even
        # when it did not drive the fit: a landmark-only fit's IoU is
        # how the silhouette term's contribution is measured.
        iou = dice = None
        if use_silhouette or full:
            projected_all = project(cam, sil_verts)
            xs = projected_all[:, 0] * grid_w
            ys = projected_all[:, 1] * grid_w
            if not np.isfinite(xs).all() or not np.isfinite(ys).all():
                return (float("inf"), None) if full else float("inf")
            candidate = fill_triangles(xs, ys, sil_tris, grid_h, grid_w)
            iou, dice, _union = _iou(candidate, evidence)
        cost = landmark_rms
        if use_silhouette:
            cost = landmark_rms + SILHOUETTE_WEIGHT * (1.0 - iou)
        if not full:
            return float(cost)
        deltas = np.array([v["delta"] for v in per_landmark.values()]
                          or [[0.0, 0.0]])
        bias = deltas.mean(axis=0)
        # Where the disagreement LIVES. A residual spread evenly over
        # the face is a pose that does not fit; one concentrated in one
        # region is a shape that does not match, and the two call for
        # completely different responses downstream.
        by_region: dict = {}
        for entry_name, entry_value in per_landmark.items():
            by_region.setdefault(entry_value["region"], []).append(
                entry_value["error"])
        per_region = {
            region: {"rms": float(np.sqrt(np.mean(
                np.square(errors)))),
                "max": float(max(errors)), "count": len(errors)}
            for region, errors in sorted(by_region.items())}
        detail = {
            "cost": float(cost),
            "landmark_rms_norm": landmark_rms,
            "landmark_max_norm": max(
                (v["error"] for v in per_landmark.values()),
                default=0.0),
            "per_landmark": {k: round(v["error"], 6)
                             for k, v in sorted(per_landmark.items())},
            "kinds": {k: v["kind"]
                      for k, v in sorted(per_landmark.items())},
            "per_region": per_region,
            "dominant_region": (max(per_region,
                                    key=lambda r: per_region[r]["rms"])
                                if per_region else None),
            "worst": (max(per_landmark, key=lambda k:
                          per_landmark[k]["error"])
                      if per_landmark else None),
            "correspondence_weight": total_weight,
            "correspondences": len(per_landmark),
            "bias_norm": float(np.hypot(bias[0], bias[1])),
            "scatter_norm": float(np.sqrt(
                ((deltas - bias) ** 2).sum(axis=1).mean())),
            "silhouette_iou": iou,
            "silhouette_dice": dice,
            "camera": cam,
            "candidate_mask": candidate,
        }
        return float(cost), detail

    return (lambda params: evaluate(params, False),
            lambda params: evaluate(params, True)[1])


# =====================================================================
# 8. Fitting one view
# =====================================================================


def _seed(evidence: dict, mesh: dict) -> dict:
    """A deterministic starting point derived from the evidence itself.

    Yaw is seeded from the landmark lane's MEASURED facing sign, not
    guessed: a subject facing the viewer's right presents its right
    side, which under this camera model is a NEGATIVE yaw. The
    multi-start grid still runs, so a wrong seed costs time rather than
    correctness.
    """
    image = []
    for group in ("static", "extremum"):
        image.extend(evidence[group][n]["image"]
                     for n in sorted(evidence[group]))
    image = np.array(image, dtype=np.float64)
    head = mesh["head_verts"]
    extent = float(np.ptp(head, axis=0).max()) or 1.0
    spread = float(np.ptp(image, axis=0).max()) if len(image) else 0.0
    role = evidence["role"]
    facing = evidence["facing_sign"]
    if role == ViewRole.PROFILE.value:
        yaw = -90.0 * facing if facing else 0.0
    elif role == ViewRole.THREE_QUARTER.value:
        yaw = -40.0 * facing if facing else 0.0
    else:
        yaw = 0.0
    return {
        "yaw_deg": float(yaw),
        "pitch_deg": 0.0,
        "roll_deg": 0.0,
        "subject_scale": float(max(spread, 1e-3) / extent),
        "centre_u": float(image[:, 0].mean()) if len(image) else 0.5,
        "centre_v": float(image[:, 1].mean()) if len(image) else 0.5,
    }


def _check_evidence(evidence: dict) -> None:
    """Refuse, rather than fit, evidence that cannot fix a camera."""
    view = evidence["view"]
    total = (sum(e["weight"] for e in evidence["static"].values())
             + 0.5 * sum(e["weight"]
                         for e in evidence["extremum"].values()))
    if total < MIN_CORRESPONDENCE_WEIGHT:
        raise InsufficientEvidence(
            f"{view}: correspondence weight {total:.2f} is below the "
            f"minimum {MIN_CORRESPONDENCE_WEIGHT}; this lane does not "
            f"fit a camera to evidence that cannot constrain it")
    image = np.array([e["image"] for e in
                      list(evidence["static"].values())
                      + list(evidence["extremum"].values())],
                     dtype=np.float64)
    spread = float(np.ptp(image, axis=0).max())
    if spread < MIN_LANDMARK_SPREAD:
        raise InsufficientEvidence(
            f"{view}: the landmarks span only {spread:.4f} of the fit "
            f"frame; they are effectively coincident and cannot fix a "
            f"camera")
    static = _static_world(evidence)
    world = np.array([static[name] for name in sorted(static)],
                     dtype=np.float64)
    if len(world) >= 3:
        centred = world - world.mean(axis=0)
        singular = np.linalg.svd(centred, compute_uv=False)
        if singular[1] < 1e-6 * max(singular[0], 1e-12):
            raise InsufficientEvidence(
                f"{view}: the paired mesh points are collinear, so a "
                f"camera fitted to them would be underdetermined in "
                f"rotation")


def _static_world(evidence: dict) -> dict:
    """The candidate world points this view's static landmarks pair to."""
    points = mesh_landmark_points()
    return {name: points[name] for name in evidence["static"]}


def _verify_geometry_cut(cam: dict, mesh: dict, evidence: dict) -> bool:
    """Confirm the z-floor really did drop only unscorable geometry.

    Checked rather than assumed: if a dropped triangle projects into
    the scored band under the fitted camera, the silhouette term was
    computed against an incomplete mesh and the fit cannot be trusted.
    """
    dropped = mesh["dropped_tris"]
    if not len(dropped):
        return True
    frame = evidence["frame"]
    grid_h, grid_w = frame["grid"]
    projected = project(cam, mesh["verts"])
    mask = fill_triangles(projected[:, 0] * grid_w,
                          projected[:, 1] * grid_w, dropped,
                          grid_h, grid_w)
    return not bool(mask[:evidence["scored_rows"] + 1, :].any())


def _uncertainty(params, cost, order, best) -> dict:
    """How far each parameter moves before the cost doubles.

    A curvature probe, not a covariance. It is what stops a report
    over-trusting an axis the evidence barely constrains — on a
    near-frontal view, roll and pitch are exactly that.
    """
    out = {}
    doubled = max(best * 2.0, 1e-9)
    for key in order:
        step = _BRACKET[key] / 64.0
        moved = None
        for multiple in range(1, 65):
            trial = dict(params)
            if key in _MULTIPLICATIVE:
                trial[key] = params[key] * (1.0 + step * multiple / 4.0)
            else:
                trial[key] = params[key] + step * multiple
            if cost(trial) > doubled:
                moved = step * multiple
                break
        out[key] = moved
    return out


def _fit_projection(evidence, mesh, static_points, pools, projection,
                    *, use_silhouette: bool, seed: dict,
                    schedule: dict) -> dict:
    """Fit one projection model to one view."""
    frame = evidence["frame"]
    head = mesh["head_verts"]
    target = head.mean(axis=0)
    order = (PERSPECTIVE_PARAMETER_ORDER if projection == "perspective"
             else PARAMETER_ORDER)
    template = camera(
        evidence["role"], yaw_deg=0.0, pitch_deg=0.0,
        subject_scale=1.0, target=target, projection=projection,
        lens_mm=50.0 if projection == "perspective" else None,
        crop=(frame["crop"]["x0"], frame["crop"]["y0"],
              frame["crop"]["x1"], frame["crop"]["y1"]))
    if projection == "perspective":
        template["distance_m"] = 1.0
    start = dict(seed)
    if projection == "perspective":
        start["distance_m"] = 1.0

    cost_lm, _detail_lm = make_objective(
        evidence, mesh, template, static_points, pools,
        use_silhouette=False)
    params, _score = _multistart_descend(
        start, cost_lm, order, schedule["landmark_sweeps"],
        schedule["landmark_line_steps"])

    if use_silhouette:
        cost, detail_of = make_objective(
            evidence, mesh, template, static_points, pools,
            use_silhouette=True)
        params = _descend(params, cost, order,
                          schedule["joint_sweeps"],
                          schedule["joint_line_steps"])
    else:
        cost, detail_of = make_objective(
            evidence, mesh, template, static_points, pools,
            use_silhouette=False)
    params = _normalise_angles(params)
    score = cost(params)
    if not math.isfinite(score):
        raise InsufficientEvidence(
            f"{evidence['view']}: the fit did not converge to a "
            f"realisable {projection} camera")
    detail = detail_of(params)
    detail["uncertainty"] = _uncertainty(params, cost, order, score)
    detail["params"] = {k: float(v) for k, v in sorted(params.items())}
    detail["projection"] = projection
    return detail


def _status_for(landmark_rms: float, iou: float) -> tuple:
    """Map a fit onto a `CameraStatus` and a `Confidence`.

    Both kinds of evidence must agree before a view is USABLE. A view
    that matches the interior but not the outline, or the other way
    round, is not a view whose pose is known — and a metric gate
    running on it would attribute the disagreement to shape.
    """
    if (landmark_rms <= MAX_USABLE_LANDMARK_RMS
            and iou >= MIN_USABLE_IOU):
        return CameraStatus.USABLE, Confidence.MEASURED
    if (landmark_rms <= MAX_LOW_CONFIDENCE_LANDMARK_RMS
            and iou >= MIN_LOW_CONFIDENCE_IOU):
        return CameraStatus.LOW_CONFIDENCE, Confidence.ESTIMATED
    return CameraStatus.EXCLUDED_FROM_METRIC_GATE, Confidence.UNKNOWN


def fit_view(view: ViewId, data: dict | None = None, *,
             evidence: dict | None = None,
             try_perspective: bool = True,
             schedule: dict | None = None) -> dict:
    """Calibrate ONE reference view, independently of every other.

    Never returns a guess: evidence that cannot constrain a camera
    raises `InsufficientEvidence`, and a fit whose residual will not
    come down is returned with `EXCLUDED_FROM_METRIC_GATE` rather than
    tuned until it looks acceptable.
    """
    view = ViewId(view)
    mesh = candidate_mesh()
    evidence = (reference_evidence(view, data) if evidence is None
                else evidence)
    _check_evidence(evidence)
    static_points = _static_world(evidence)
    pools = extremum_vertex_sets(mesh)
    seed = _seed(evidence, mesh)
    plan = _schedule(schedule)

    ortho = _fit_projection(evidence, mesh, static_points, pools,
                            "orthographic", use_silhouette=True,
                            seed=seed, schedule=plan)
    landmark_only = _fit_projection(evidence, mesh, static_points,
                                    pools, "orthographic",
                                    use_silhouette=False, seed=seed,
                                    schedule=plan)
    chosen, perspective = ortho, None
    if try_perspective:
        try:
            perspective = _fit_projection(
                evidence, mesh, static_points, pools, "perspective",
                use_silhouette=True, seed=seed, schedule=plan)
        except (InsufficientEvidence, CameraError):
            perspective = None
        if perspective is not None and perspective["cost"] < \
                ortho["cost"] * (1.0 - PERSPECTIVE_MARGIN):
            chosen = perspective

    cam = dict(chosen["camera"])
    iou = float(chosen["silhouette_iou"] or 0.0)
    status, confidence = _status_for(chosen["landmark_rms_norm"], iou)
    frame = evidence["frame"]

    for key in ("algorithm", "correspondences", "landmark_names",
                "residual", "uncertainty", "confidence"):
        cam.pop(key, None)
    if cam["projection"] == "perspective":
        # a lens the fitted geometry implies, on a 36 mm sensor: the
        # frame spans 1 crop width, so lens = sensor * distance * scale
        cam["lens_mm"] = float(36.0 * cam["distance_m"]
                               * cam["subject_scale"])

    record = {
        "schema_version": CAMERA_SCHEMA_VERSION,
        "refcamera_version": REFCAMERA_VERSION,
        "view": view.value,
        "view_role": evidence["role"],
        "candidate": CANDIDATE,
        "candidate_note":
            "an unapproved work in progress; calibrating a camera "
            "against it is measurement and is not an approval",
        "frame": frame,
        "camera": {k: cam[k] for k in sorted(cam)},
        "status": status.value,
        "confidence": confidence.value,
        "independently_calibrated": True,
        "residual": {
            "landmark_rms_norm": chosen["landmark_rms_norm"],
            "landmark_max_norm": chosen["landmark_max_norm"],
            "worst": chosen["worst"],
            "bias_norm": chosen["bias_norm"],
            "scatter_norm": chosen["scatter_norm"],
            "silhouette_iou": chosen["silhouette_iou"],
            "silhouette_dice": chosen["silhouette_dice"],
            "per_landmark": chosen["per_landmark"],
            "correspondence_kinds": chosen["kinds"],
            "per_region": chosen["per_region"],
            "dominant_region": chosen["dominant_region"],
            "units": "fractions of CROP WIDTH in the square-normalised "
                     "fit frame; IoU is over the scored band only",
        },
        "uncertainty": chosen["uncertainty"],
        "evidence": {
            "landmarks_digest": evidence["landmarks_digest"],
            "mask_digest": evidence["mask_digest"],
            "mask_content_digest":
                evidence["mask_sidecar"]["content_digest"],
            "mesh_digest": mesh["digest"],
            "sheet_sha256": views.SHEET_SHA256,
            "correspondences": chosen["correspondences"],
            "correspondence_weight": chosen["correspondence_weight"],
            "static": sorted(evidence["static"]),
            "extremum": sorted(evidence["extremum"]),
            "unpaired_present_in_view": sorted(evidence["skipped"]),
            "scored_rows": evidence["scored_rows"],
            "facing_sign": evidence["facing_sign"],
            "shows_anatomical_side": evidence["shows_anatomical_side"],
        },
        "model_selection": {
            "orthographic_cost": ortho["cost"],
            "perspective_cost": (perspective["cost"] if perspective
                                 else None),
            "chosen": chosen["projection"],
            "margin_required": PERSPECTIVE_MARGIN,
            "rationale":
                "orthographic is the honest default for flat concept "
                "art; perspective is chosen only when it beats it by "
                "more than the margin, because an unearned extra "
                "parameter buys a better number and no knowledge",
        },
        "silhouette_contribution": {
            "landmark_only_cost": landmark_only["cost"],
            "landmark_only_params": landmark_only["params"],
            "joint_params": chosen["params"],
            "landmark_only_iou": landmark_only["silhouette_iou"],
            "parameter_shift": {
                key: float(chosen["params"][key]
                           - landmark_only["params"].get(key, 0.0))
                for key in sorted(landmark_only["params"])
            },
        },
        "geometry_cut_verified": _verify_geometry_cut(
            chosen["camera"], mesh, evidence),
        "algorithm": algorithm("rc1g_fit_view", "1.0.0", {
            "schedule": plan,
            "production_schedule": plan == SCHEDULE,
            "parameter_order": list(
                PERSPECTIVE_PARAMETER_ORDER
                if chosen["projection"] == "perspective"
                else PARAMETER_ORDER),
            "yaw_starts": list(_YAW_STARTS),
            "silhouette_weight": SILHOUETTE_WEIGHT,
            "fit_raster": FIT_RASTER,
            "neck_band_fraction": NECK_BAND_FRACTION,
            "multiplicative": sorted(_MULTIPLICATIVE),
        }),
        "thresholds": EXPERIMENTAL_PARAMETERS,
        "notes": [],
    }
    if not record["geometry_cut_verified"]:
        record["notes"].append(
            "geometry below the z floor projected into the scored "
            "band; the silhouette term saw an incomplete mesh")
        record["status"] = CameraStatus.EXCLUDED_FROM_METRIC_GATE.value
        record["confidence"] = Confidence.UNKNOWN.value
    for name in sorted(set(chosen["per_landmark"])
                       & set(PAIRING_CAVEATS)):
        record["notes"].append(f"{name}: {PAIRING_CAVEATS[name]}")
    record["digest"] = camera_digest(record)
    return record


def camera_digest(record: dict) -> str:
    """SHA-256 of a camera record, EXCLUDING its own digest field."""
    return digest({k: v for k, v in record.items() if k != "digest"})


# =====================================================================
# 9. All four views, and the disagreement between them
# =====================================================================


def fit_all(*, try_perspective: bool = True,
            schedule: dict | None = None) -> dict:
    data = load_reference_landmarks()
    sheet = views.verify_sheet()
    records, failures = {}, {}
    for view in VIEW_ORDER:
        try:
            records[view.value] = fit_view(
                view, data, try_perspective=try_perspective,
                schedule=schedule)
        except InsufficientEvidence as error:
            failures[view.value] = str(error)
    return {
        "schema_version": CAMERA_SCHEMA_VERSION,
        "refcamera_version": REFCAMERA_VERSION,
        "candidate": CANDIDATE,
        "sheet": sheet,
        "landmarks_digest": data["digest"],
        "mesh_digest": candidate_mesh()["digest"],
        "views": records,
        "refused": failures,
        "cross_view": cross_view_report(records),
        "rights": {
            "subject": "Lord Beeruz",
            "mode": "OWNED_ORIGINAL",
            "exact_reproduction": False,
            "note":
                "a camera is a measurement instrument. Nothing here "
                "scores similarity to the reference, and no similarity "
                "score may override an originality constraint. The "
                "EXCLUDED_FROM_DESIGN_TARGET graffiti image is not an "
                "input on any code path in this module.",
        },
    }


def cross_view_report(records: dict) -> dict:
    """REPORT the disagreement between independently fitted views.

    Never resolve it. The sheet is AI-generated art and its four views
    are not guaranteed to share one physical camera; forcing one rig
    onto them would spread a single view's inconsistency across all of
    them and would hide the very finding this is here to surface.
    """
    usable = {name: r for name, r in sorted(records.items())
              if r["status"] != CameraStatus.EXCLUDED_FROM_METRIC_GATE
              .value}
    if len(usable) < 2:
        return {"comparable_views": len(usable),
                "note": "fewer than two calibrated views; there is "
                        "nothing to compare"}
    scales = np.array([r["camera"]["subject_scale"]
                       for r in usable.values()])
    return {
        "algorithm": algorithm("rc1g_cross_view", "1.0.0", {}),
        "views": sorted(usable),
        "subject_scale": {n: r["camera"]["subject_scale"]
                          for n, r in usable.items()},
        "subject_scale_relative_spread":
            float(np.ptp(scales) / max(float(scales.mean()), 1e-12)),
        "yaw_deg": {n: r["camera"]["yaw_deg"]
                    for n, r in usable.items()},
        "pitch_deg": {n: r["camera"]["pitch_deg"]
                      for n, r in usable.items()},
        "roll_deg": {n: r["camera"]["roll_deg"]
                     for n, r in usable.items()},
        "pitch_spread_deg": float(np.ptp(
            [r["camera"]["pitch_deg"] for r in usable.values()])),
        "roll_spread_deg": float(np.ptp(
            [r["camera"]["roll_deg"] for r in usable.values()])),
        "resolution":
            "REPORTED, NOT RESOLVED. Each view was fitted alone and no "
            "multi-view consistency was imposed. An intolerable spread "
            "is a property of the reference art and maps to "
            "StopReason.REFERENCE_CONFLICT, not to a camera to be "
            "averaged.",
    }


# =====================================================================
# 10. Rendering a camera, and freezing it
# =====================================================================


def render_params(record: dict) -> dict:
    """What a Blender driver needs to reproduce a calibrated view.

    Deliberately the same shape `factory.rc1.camera.render_params`
    produces, plus the crop and the fit-frame transform, so a renderer
    can frame exactly the reference's own rectangle.
    """
    cam = record["camera"]
    _right, _up, forward = basis(cam["yaw_deg"], cam["pitch_deg"],
                                 cam["roll_deg"])
    frame = record["frame"]
    return {
        "camera_digest": record["digest"],
        "view": record["view"],
        "view_role": record["view_role"],
        "status": record["status"],
        "direction": (-forward).tolist(),
        "target": list(cam["target"]),
        "projection": cam["projection"],
        "lens_mm": cam.get("lens_mm"),
        "distance_m": cam.get("distance_m"),
        "orthographic_scale": (None if cam["projection"] == "perspective"
                               else 1.0 / cam["subject_scale"]),
        "roll_deg": cam["roll_deg"],
        "framing": {
            "centre_u": cam["centre_u"],
            "centre_v": cam["centre_v"],
            "frame": "square-normalised; divide centre_v by "
                     f"{frame['aspect']!r} for crop-normalised v",
            "crop": frame["crop"],
            "aspect": frame["aspect"],
        },
        "usable_for_metric_gate":
            record["status"] != CameraStatus.EXCLUDED_FROM_METRIC_GATE
            .value,
    }


def candidate_mask(record: dict) -> np.ndarray:
    """The candidate's silhouette through a calibrated camera."""
    mesh = candidate_mesh()
    frame = record["frame"]
    grid_h, grid_w = frame["grid"]
    projected = project(record["camera"], mesh["verts"])
    return fill_triangles(projected[:, 0] * grid_w,
                          projected[:, 1] * grid_w,
                          mesh["silhouette_tris"], grid_h, grid_w)


def _outline(mask: np.ndarray) -> np.ndarray:
    """Pixels inside the mask that touch the outside (4-connectivity)."""
    inner = np.ones_like(mask)
    inner[1:, :] &= mask[:-1, :]
    inner[:-1, :] &= mask[1:, :]
    inner[:, 1:] &= mask[:, :-1]
    inner[:, :-1] &= mask[:, 1:]
    return mask & ~inner


def overlay_image(record: dict) -> np.ndarray:
    """The reference view with the candidate's outline drawn through
    the calibrated camera.

    A LOOKING aid for the render-review lane and for Gary, at the
    crop's own resolution. The sheet's colours are read here and
    nowhere else: image appearance is not evidence and took no part in
    the fit. Nothing in this picture is an approval of the candidate.
    """
    from factory.rc1g import silhouettes

    view = ViewId(record["view"])
    rgb = silhouettes.crop_rgb(view)          # float RGB in [0, 1]
    height, width = rgb.shape[:2]
    # dimmed, so the drawn outlines read against the painting
    canvas = np.clip(rgb * 140.0, 0, 255).astype(np.uint8)

    mesh = candidate_mesh()
    projected = project(record["camera"], mesh["verts"])
    candidate = fill_triangles(projected[:, 0] * width,
                               projected[:, 1] * width,
                               mesh["silhouette_tris"], height, width)
    masks = silhouettes.load_masks(view)
    reference = masks["masks"][MaskKind.SUBJECT.value]

    canvas[_outline(reference)] = (255, 235, 60)     # reference outline
    canvas[_outline(candidate)] = (60, 200, 255)     # candidate outline

    # the rows the silhouette term actually scored: everything below is
    # neither side's business and must not read as agreement
    frame = record["frame"]
    band = int(round((record["evidence"]["scored_rows"] + 1)
                     * height / frame["grid"][0]))
    if 0 <= band < height:
        canvas[band, ::3] = (150, 150, 150)

    # Each correspondence drawn as reference point -> where the
    # candidate actually projects, so the residual is visible as a
    # segment rather than reported as a number.
    evidence = reference_evidence(view)
    points = mesh_landmark_points(mesh)
    pools = extremum_vertex_sets(mesh)
    projected_head = project(record["camera"], mesh["head_verts"])
    extrema = _extremum_points(record["camera"], pools, evidence,
                               projected_head)

    def _pixel(x, y):
        u, v = to_crop_normalised(frame, x, y)
        return int(round(u * width)), int(round(v * height))

    for name in sorted(evidence["static"]):
        got = project(record["camera"], points[name][None, :])[0]
        _segment(canvas, _pixel(*evidence["static"][name]["image"]),
                 _pixel(float(got[0]), float(got[1])),
                 (255, 80, 200))
    for name in sorted(evidence["extremum"]):
        if name not in extrema:
            continue
        x, y, component = extrema[name]
        want = list(evidence["extremum"][name]["image"])
        # an extremum is only scored along its own axis, so the segment
        # is drawn along that axis and nowhere else
        got = list(want)
        got[component] = (x, y)[component]
        _segment(canvas, _pixel(*want), _pixel(*got), (120, 255, 120))
    return canvas


def _segment(canvas, start, end, colour) -> None:
    """A marker at `start` and a straight line to `end`."""
    height, width = canvas.shape[:2]

    def put(x, y):
        if 0 <= x < width and 0 <= y < height:
            canvas[y, x] = colour

    steps = max(abs(end[0] - start[0]), abs(end[1] - start[1]), 1)
    for step in range(steps + 1):
        put(int(round(start[0] + (end[0] - start[0]) * step / steps)),
            int(round(start[1] + (end[1] - start[1]) * step / steps)))
    for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
        put(start[0] + dx, start[1] + dy)


def write_overlay(record: dict, path) -> Path:
    from factory.rc1.pngio import write_png

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_png(path, overlay_image(record))


def write_cameras(record: dict, path: Path | None = None) -> Path:
    path = DATA_PATH if path is None else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(record, default=_jsonable))
    # newline="" so the bytes are LF on every platform. Without it
    # Windows writes CRLF, git normalises to LF in the index, and the
    # file's own SHA-256 then depends on which machine checked it out.
    # The pixel-targets lane pins this file by byte hash, so a CRLF
    # write would make that pin non-portable. Same defect Wave A fixed
    # in landmarks.write_landmarks (commit 6913778).
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(payload, indent=1, sort_keys=True,
                                ensure_ascii=False) + "\n")
    return path


def _jsonable(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"{type(value)!r} is not JSON serialisable")


def load_cameras(path: Path | None = None) -> dict:
    path = DATA_PATH if path is None else Path(path)
    if not path.exists():
        raise RefCameraError(
            f"no committed reference cameras at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for name, record in sorted(data.get("views", {}).items()):
        stored = record.get("digest")
        actual = camera_digest(record)
        if stored != actual:
            raise RefCameraError(
                f"{name}: the committed camera's digest {stored} does "
                f"not match its own content {actual}; a frozen camera "
                f"that does not hash to itself is not frozen")
    return data


def camera_for(view: ViewId, data: dict | None = None) -> dict:
    """A committed camera, or a clear refusal.

    A consumer that asks for an excluded view gets an error naming the
    status. Silently handing back an excluded camera would let a gate
    measure through a pose nobody believes.
    """
    view = ViewId(view)
    data = load_cameras() if data is None else data
    record = data.get("views", {}).get(view.value)
    if record is None:
        reason = data.get("refused", {}).get(
            view.value, "it was not calibrated")
        raise RefCameraError(f"{view.value}: no camera — {reason}")
    if record["status"] == CameraStatus.EXCLUDED_FROM_METRIC_GATE.value:
        raise RefCameraError(
            f"{view.value} is EXCLUDED_FROM_METRIC_GATE "
            f"(landmark rms "
            f"{record['residual']['landmark_rms_norm']:.4f}, IoU "
            f"{record['residual']['silhouette_iou']}). A forced camera "
            f"reports a shape error that is really a pose error.")
    return record


def usable_views(data: dict | None = None) -> list:
    """Views a metric gate may run on. Possibly empty — which is a
    result, not a failure to handle."""
    data = load_cameras() if data is None else data
    return sorted(
        name for name, record in data.get("views", {}).items()
        if record["status"] != CameraStatus.EXCLUDED_FROM_METRIC_GATE
        .value)


def verify_file_digest(path: Path | None = None) -> str:
    return file_digest(DATA_PATH if path is None else Path(path))


_check_tables()


__all__ = [
    "REFCAMERA_VERSION", "CANDIDATE", "DATA_PATH",
    "RefCameraError", "InsufficientEvidence",
    "EXPERIMENTAL_PARAMETERS", "PARAMETER_ORDER",
    "PERSPECTIVE_PARAMETER_ORDER", "SILHOUETTE_WEIGHT", "SCHEDULE",
    "STATIC_PAIRINGS", "EXTREMUM_PAIRINGS", "UNPAIRED",
    "PAIRING_CAVEATS", "triangulate", "fill_triangles",
    "candidate_mesh", "view_frame", "to_square", "to_crop_normalised",
    "to_sheet_pixels", "mesh_landmark_points", "extremum_vertex_sets",
    "reference_evidence", "make_objective", "fit_view", "fit_all",
    "cross_view_report", "camera_digest", "render_params",
    "candidate_mask", "overlay_image", "write_overlay",
    "write_cameras", "load_cameras", "camera_for",
    "usable_views", "verify_file_digest",
]
