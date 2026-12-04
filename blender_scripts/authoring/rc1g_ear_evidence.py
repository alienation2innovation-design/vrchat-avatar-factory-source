"""AF-RC1G WAVE F / LANE A — make the ear finding visible.

Wave E measured that the candidate's `ear_h_over_w` is far above the
value the concept sheet supports, and nobody has seen it. This driver
renders that finding so Gary can judge, with his own eyes, whether the
measurement is identifying the right thing.

    # the boards, in the project interpreter (numpy only)
    python blender_scripts/authoring/rc1g_ear_evidence.py

    # optional shaded renders first, under the pinned Blender
    "C:/Tools/Blender/4.5.12/blender.exe" --background --factory-startup \
        --python blender_scripts/authoring/rc1g_ear_evidence.py \
        -- --stage render

THERE IS NO CORRECTED HEAD
==========================

Wave E produced NO challenger. Nothing in this pack is a "corrected"
or "after" head, no board draws a before/after, and no artefact here
should be read as one. Every comparison is **the reference against the
current champion**, whose geometry hash is verified to be
`0023f660...f42a0` before a single board is drawn.

THE DISTINCTION THE BOARDS EXIST TO SHOW
========================================

`ear_h_over_w` does not mean what its name suggests.

    numerator     ear_tip.L      -> ear_root_front.L   (ear length)
    denominator   ear_root_front.L -> ear_root_rear.L  (the chord
                  across the ear ROOT, front to rear)

The denominator is the ear ROOT's footprint, not the ear blade's
width. In the builder those are two different authored parameters
reached by two different mechanisms:

    the root chord   `EAR.root_front_z` / `EAR.root_back_z` choose
                     which rows of the skull grid are cut away; the
                     boundary loop of that cut IS the rim, and the
                     chord is measured across it.
    the blade width  `EAR.base_width` / `EAR.mid_width` set the
                     half-width of the lofted rings, which begin
                     ABOVE the rim.

`CORRECTION_BOUNDS` wires the target name `ear_h_over_w` to the knob
`ears.ear_base_width`, which scales the second pair. Wave E's finding
is that the moved quantity and the measured quantity are not the same
quantity. **A reader must be able to see which span is which on the
pixels**, which is what `board_ear_spans` is for, and see the two
authored parameters side by side, which is what
`board_root_span_vs_blade_width` is for.

WHAT IS RE-DERIVED, AND WHAT IS RE-REPORTED
===========================================

The reference ratios are RE-DERIVED here from
`factory/rc1g/data/reference_landmarks.json` and then ASSERTED equal
to the frozen values in `factory/rc1g/data/pixel_targets.json`
(`agreement_checks`). A board that disagreed with the data it
illustrates would be a hard failure rather than a pretty lie.

The candidate ratios are RE-DERIVED the same way `posecamera.
measure_morphology` derives its residuals — static landmarks projected
through the frozen ACCEPTED camera, `ear_tip` taken as the projected
extremum — and the resulting positions are ASSERTED to reproduce the
per-landmark deltas already frozen in `pose_cameras.json`.

Wave E's single headline figure of 9.4732 is NOT reproduced by this
lane and is not printed as though it were. Wave E's artefacts are
gitignored, so the code path that produced it is not in the tree. What
IS in the tree re-derives per view, and per view is how this pack
reports it — pooling is forbidden here and a single number for a
quantity the frozen data calls NOT_CROSS_VIEW_COMPARABLE would be a
pooled number wearing a different hat.

CAMERAS
=======

Every camera is the ACCEPTED `factory/rc1g/data/pose_cameras.json` via
`posecamera.py`. `reference_cameras.json` was REJECTED by Gary's
Wave-B visual gate for geometry-driving use and is not loaded here on
any code path. `sheet_three_quarter` is RESTRICTED_DIAGNOSTIC: its yaw
is +80.000 deg AT_BOUND against a free-anchor optimum of -24.35 deg,
so the prior is holding it rather than the evidence, and every
three-quarter board carries a visible amber restriction strip.

NO VIEW IS AVERAGED WITH ANOTHER. No pooled IoU, no pooled landmark
error, no headline convergence number. UNKNOWN is drawn HATCHED grey
and stays UNKNOWN; an empty cell is not an improvement.

Colour, shared with the Wave-C pack so the two read as one system:
yellow = reference, cyan = candidate, hatched grey = UNKNOWN, amber =
held at a bound. Green appears NOWHERE — the reference's eyes, tiara
gems, necklace pendant and smoke are all saturated green and are not
separable by hue, so a green mark would sit invisibly on exactly the
pixels a reader needs to check.

DO NOT BEAUTIFY. The head is supposed to look wrong.

RIGHTS
======

Beeruz is OWNED_ORIGINAL, `exact_reproduction=false`, commercial NOT
cleared, protected-character constraint ACTIVE. `assets/` is
NEVER_OWNABLE: the sheet is read through the frozen view registry and
is never copied into the pack. The EXCLUDED_FROM_DESIGN_TARGET
graffiti image is not an input on any code path. No similarity score
here overrides an originality constraint.

THIS PACK HAS NO AESTHETIC AUTHORITY. It reports and it shows.
Publishing it approves nothing, `feline-head-2.0.0` remains an
unapproved WIP, LB-3 stays BLOCKED, and Gary is the visual gate.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts"),
              str(REPO_ROOT / "blender_scripts" / "authoring")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

import rc1g_render_review as wavec  # noqa: E402
from factory.rc1 import pngio  # noqa: E402
from factory.rc1.camera import project  # noqa: E402
from factory.rc1.contracts import file_digest  # noqa: E402
from factory.rc1g import landmarks as lm  # noqa: E402
from factory.rc1g import (  # noqa: E402
    pixel_targets, posecamera, refcamera, refmetrics, views,
)
from factory.rc1g.contracts import VIEW_ORDER, ViewId, Side  # noqa: E402

try:                                                 # pragma: no cover
    import bpy
except ImportError:
    bpy = None

EAR_EVIDENCE_VERSION = "rc1g-ear-evidence-0.1.0"

NAMESPACE_PARTS = ("builds", "_review", "rc1g-ear-evidence")
DEFAULT_OUT = REPO_ROOT.joinpath(*NAMESPACE_PARTS)

#: The champion. Verified before any board is drawn; this lane moves
#: no geometry and proves it rather than asserting it.
CHAMPION_GEOMETRY_HASH = ("0023f660397dcf29b2cdb52a0cef26b0"
                          "0c43d91bc6eb4cc0ce64a645fe2f42a0")

#: Read-only uses of another module's private names, declared rather
#: than hidden — the pattern `posecamera.BORROWED_PRIVATE_NAMES` set.
#: Borrowing the Wave-C pack's pen is deliberate: a second drawing
#: implementation would let the two packs disagree about what yellow
#: means.
BORROWED_PRIVATE_NAMES = (
    "rc1g_render_review._blank",
    "rc1g_render_review._panel",
    "rc1g_render_review._caption",
    "rc1g_render_review._hstack",
    "rc1g_render_review._vstack",
    "rc1g_render_review._zoom",
    "rc1g_render_review._fit_to",
    "rc1g_render_review._hatch",
    "rc1g_render_review._crop_u8",
    "rc1g_render_review._crop_zoom",
    "rc1g_render_review._restriction_banner",
    "rc1g_render_review._text",
    "rc1g_render_review._border",
    "refcamera._segment",
    "refcamera._outline",
    "refcamera._downsample",
    "refcamera._vertex_set",
    "refcamera._restrict_half",
    "refcamera._extremum_points",
    "landmarks._draw_marker",
)

# The Wave-C palette, by reference rather than by copy.
_BG = wavec._BG
_INK = wavec._INK
_DIM = wavec._DIM
_RULE = wavec._RULE
_UNKNOWN = wavec._UNKNOWN
_REF = wavec._REF_OUTLINE          # yellow  = reference
_CAND = wavec._CAND_OUTLINE        # cyan    = candidate
_WARN = wavec._WARN
_RESTRICT = wavec._RESTRICT        # amber   = held at a bound
_GOOD = wavec._GOOD

#: The blade's own broad axis. Magenta, taken from
#: `posecamera._ANCHOR_GOT`, because it must not read as either the
#: reference or the candidate span — it is a THIRD quantity, and its
#: being mistaken for the second is the entire finding. Not green.
_BLADE = (255, 80, 200)

RESTRICTED_VIEW = ViewId.SHEET_THREE_QUARTER

SLUG_OF = wavec.SLUG_OF

#: The two spans, in the frozen vocabulary's own landmark names.
NUMERATOR = ("ear_tip", "ear_root_front")
DENOMINATOR = ("ear_root_front", "ear_root_rear")

SPAN_LABELS = {
    "numerator": "EAR LENGTH  (EAR_TIP -> EAR_ROOT_FRONT)",
    "denominator": "ROOT CHORD  (EAR_ROOT_FRONT -> EAR_ROOT_REAR)",
}

#: target name per anatomical side, as `pixel_targets` froze them
TARGET_OF_SIDE = {"L": "ear_h_over_w", "R": "ear_h_over_w_r"}

RENDER_ZOOM = wavec.RENDER_ZOOM
RENDER_DISTANCE = wavec.RENDER_DISTANCE
MIN_RENDER_AGREEMENT = wavec.MIN_RENDER_AGREEMENT

#: agreement tolerance between a re-derivation and the frozen value
TOLERANCE = 1e-9


class EarEvidenceError(RuntimeError):
    """This lane refuses rather than drawing something it cannot back."""


def _safe(text) -> str:
    return wavec._safe(text)


# =====================================================================
# 1. Frozen inputs
# =====================================================================


class Frozen:
    """Every committed artefact this pack draws, plus its digest."""

    def __init__(self) -> None:
        self.sheet = views.verify_sheet()
        self.landmarks = lm.load_landmarks()
        self.cameras = posecamera.load_pose_cameras()
        self.targets = pixel_targets.load_pixel_targets()
        self.mesh = refcamera.candidate_mesh()
        self.geometry_hash = champion_geometry_hash()
        if self.geometry_hash != CHAMPION_GEOMETRY_HASH:
            raise EarEvidenceError(
                f"the champion geometry hash reads "
                f"{self.geometry_hash} and not "
                f"{CHAMPION_GEOMETRY_HASH}; this lane moves no "
                f"geometry, so a board drawn now would be a board of "
                f"something else")
        if self.mesh["digest"] != self.cameras["mesh_digest"]:
            raise EarEvidenceError(
                "the mesh this pack measures is not the mesh the "
                "accepted cameras were frozen against")
        self.digests = {
            "assets/reference (PRIMARY concept sheet)":
                self.sheet["sha256"],
            "factory/rc1g/data/reference_landmarks.json":
                file_digest(lm.DATA_PATH),
            "factory/rc1g/data/pose_cameras.json":
                file_digest(posecamera.DATA_PATH),
            "factory/rc1g/data/pixel_targets.json":
                file_digest(pixel_targets.DATA_PATH),
            "blender_scripts/builder/v2/data/feline/ears.json":
                file_digest(EARS_JSON),
            "candidate mesh (feline-head-2.0.0 on the production body)":
                self.mesh["digest"],
            "champion geometry hash": self.geometry_hash,
        }
        self._evidence: dict = {}
        self._reference: dict = {}

    def camera(self, view: ViewId) -> dict:
        return self.cameras["views"][ViewId(view).value]

    def evidence(self, view: ViewId) -> dict:
        view = ViewId(view)
        if view.value not in self._evidence:
            self._evidence[view.value] = refcamera.reference_evidence(view)
        return self._evidence[view.value]

    def reference_records(self, view: ViewId) -> dict:
        """Reference landmark records for one view, keyed by id."""
        view = ViewId(view)
        if view.value not in self._reference:
            entries = self.landmarks["views"][view.value]["landmarks"]
            if isinstance(entries, list):
                entries = {r["id"]: r for r in entries}
            self._reference[view.value] = entries
        return self._reference[view.value]

    def frozen_ratio(self, view: ViewId, side: str):
        """The frozen `ear_h_over_w` record for one (view, side)."""
        want = TARGET_OF_SIDE[side]
        for target in self.targets["targets"]:
            if (target.get("name") == want
                    and target.get("view_id") == ViewId(view).value):
                return target
        return None


EARS_JSON = (REPO_ROOT / "blender_scripts" / "builder" / "v2" / "data"
             / "feline" / "ears.json")


def champion_geometry_hash() -> str:
    """The assembly hash, by the same canonical-JSON method
    `qa_lb2r2_baseline.geometry_hash` and `tools/af/qa_rc1g.py` use.

    Recomputed rather than trusted, because "no geometry moved" is a
    claim this lane makes and a claim has to be checkable.
    """
    import hashlib

    from builder.v2 import beeruz_assembly, feline_head2

    avatar = beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2, with_weights=False)
    payload = json.dumps(
        {"verts": [[round(c, 9) for c in v] for v in avatar["verts"]],
         "faces": [list(f) for f in avatar["faces"]]},
        sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ear_parameters() -> dict:
    """The authored ear knobs, read from the region file this lane
    does not own and must not edit."""
    data = json.loads(EARS_JSON.read_text(encoding="utf-8"))
    return data["landmarks"]["EAR"]


# =====================================================================
# 2. The two spans, on both sides of the comparison
# =====================================================================


def _isotropic(view: ViewId, u, v) -> tuple:
    return refmetrics.to_isotropic(view, u, v)


def _length(view: ViewId, a, b):
    if a is None or b is None:
        return None
    pa, pb = _isotropic(view, *a), _isotropic(view, *b)
    return math.hypot(pa[0] - pb[0], pa[1] - pb[1])


def reference_spans(frozen: Frozen, view: ViewId, side: str) -> dict:
    """The reference's two spans in one view, RE-DERIVED.

    Coordinates are the view's own crop-normalised (u, v); lengths are
    isotropic, in units of one crop height, which is the space
    `pixel_targets` measured its ratios in.
    """
    view = ViewId(view)
    records = frozen.reference_records(view)
    points, meta = {}, {}
    for stem in ("ear_tip", "ear_root_front", "ear_root_rear"):
        name = f"{stem}.{side}"
        record = records.get(name)
        if record is None or record.get("u") is None:
            points[name] = None
            meta[name] = {
                "visibility": (record or {}).get("visibility",
                                                 "ABSENT"),
                "confidence": (record or {}).get("confidence",
                                                 "UNKNOWN"),
            }
            continue
        points[name] = (float(record["u"]), float(record["v"]))
        meta[name] = {"visibility": record.get("visibility"),
                      "confidence": record.get("confidence")}
    return _assemble("reference", view, side, points, meta)


def candidate_spans(frozen: Frozen, view: ViewId, side: str) -> dict:
    """The champion's two spans in the SAME view through the SAME
    ACCEPTED camera, RE-DERIVED exactly as `measure_morphology` does.

    `ear_root_front` / `ear_root_rear` are STATIC pairings — fixed mesh
    points — so they project wherever the camera puts them, whether or
    not the reference could see them. `ear_tip` is an EXTREMUM pairing,
    re-selected under the frozen camera, and it exists only where the
    reference lane recorded one to compare against; elsewhere it is
    left UNKNOWN rather than invented.
    """
    view = ViewId(view)
    record = frozen.camera(view)
    cam, frame = record["camera"], record["frame"]
    full = frozen.evidence(view)
    mesh = frozen.mesh
    world = refcamera.mesh_landmark_points(mesh)

    points, meta = {}, {}
    static = [f"{stem}.{side}"
              for stem in ("ear_root_front", "ear_root_rear")]
    projected = project(cam, np.array([world[n] for n in static],
                                      dtype=np.float64))
    for index, name in enumerate(static):
        u, v = refcamera.to_crop_normalised(frame, projected[index, 0],
                                            projected[index, 1])
        points[name] = (float(u), float(v))
        meta[name] = {
            "kind": "static",
            "scored_against_reference": name in full["static"],
        }

    tip = f"ear_tip.{side}"
    pools = refcamera.extremum_vertex_sets(mesh)
    head = project(cam, mesh["head_verts"])
    extrema = refcamera._extremum_points(cam, pools, full, head)
    if tip in extrema:
        px, py, _component = extrema[tip]
        u, v = refcamera.to_crop_normalised(frame, px, py)
        points[tip] = (float(u), float(v))
        meta[tip] = {"kind": "extremum",
                     "scored_against_reference": True}
    else:
        points[tip] = None
        meta[tip] = {
            "kind": "extremum",
            "scored_against_reference": False,
            "why": "the reference lane recorded no ear_tip on this "
                   "side in this view, so the extremum has nothing "
                   "to be an analogue OF and none is invented",
        }
    return _assemble("candidate", view, side, points, meta)


def _assemble(family: str, view: ViewId, side: str, points: dict,
              meta: dict) -> dict:
    tip = points.get(f"ear_tip.{side}")
    front = points.get(f"ear_root_front.{side}")
    rear = points.get(f"ear_root_rear.{side}")
    numerator = _length(view, tip, front)
    denominator = _length(view, front, rear)
    ratio = None
    unknown = []
    if numerator is None:
        unknown.append(SPAN_LABELS["numerator"])
    if denominator is None:
        unknown.append(SPAN_LABELS["denominator"])
    if numerator is not None and denominator is not None \
            and denominator > 0.0:
        ratio = numerator / denominator
    return {
        "family": family,
        "view": ViewId(view).value,
        "side": side,
        "points": points,
        "meta": meta,
        "numerator": numerator,
        "denominator": denominator,
        "ratio": ratio,
        "unknown_spans": unknown,
        "units": "isotropic image length, in units of one crop height",
    }


def per_view_table(frozen: Frozen) -> list:
    """Reference beside champion, per view and per side. No pooling.

    `ear_h_over_w` is `NOT_CROSS_VIEW_COMPARABLE` in the frozen
    cross-view record: two views measure two different projections of
    one 3-D feature, so their difference is geometry and not
    disagreement. There is therefore no consensus band to quote and
    none is manufactured here. What the two non-restricted views span
    is reported as a RANGE and named as one.
    """
    rows = []
    for view in VIEW_ORDER:
        for side in ("L", "R"):
            reference = reference_spans(frozen, view, side)
            candidate = candidate_spans(frozen, view, side)
            target = frozen.frozen_ratio(view, side)
            ratio_multiple = None
            if reference["ratio"] and candidate["ratio"]:
                ratio_multiple = candidate["ratio"] / reference["ratio"]
            rows.append({
                "view": view.value,
                "side": side,
                "target": TARGET_OF_SIDE[side],
                "authority": (target or {}).get("authority"),
                "gate_eligible": (target or {}).get("gate_eligible"),
                "restricted": view is RESTRICTED_VIEW,
                "reference_ratio": reference["ratio"],
                "reference_numerator": reference["numerator"],
                "reference_denominator": reference["denominator"],
                "frozen_reference_ratio": (target or {}).get("value"),
                "candidate_ratio": candidate["ratio"],
                "candidate_numerator": candidate["numerator"],
                "candidate_denominator": candidate["denominator"],
                "candidate_over_reference": ratio_multiple,
                "reference_unknown": reference["unknown_spans"],
                "candidate_unknown": candidate["unknown_spans"],
            })
    return rows


def non_restricted_reference_range(rows: list, side: str) -> dict:
    """The RANGE the non-restricted views span, never their midpoint."""
    values = {r["view"]: r["reference_ratio"] for r in rows
              if r["side"] == side and not r["restricted"]
              and r["reference_ratio"] is not None}
    if not values:
        return {"range": None, "per_view": values,
                "note": "no non-restricted view measures it"}
    return {
        "range": [min(values.values()), max(values.values())],
        "per_view": values,
        "note": "a RANGE spanned by the contributing views, NOT a "
                "consensus band and NOT a midpoint. The frozen "
                "cross-view record calls this quantity "
                "NOT_CROSS_VIEW_COMPARABLE.",
    }


# =====================================================================
# 3. The root chord and the blade width, as the builder makes them
# =====================================================================


def span_geometry(frozen: Frozen, side: str = "L") -> dict:
    """The two quantities in WORLD units, on the champion's own mesh.

    This is the board that decides whether the metric is measuring the
    thing the knob moves. Everything here is measured off the mesh or
    read out of `ears.json`; nothing is asserted from a name.
    """
    mesh = frozen.mesh
    head = mesh["head_verts"]
    anatomical = Side.LEFT if side == "L" else Side.RIGHT
    world = refcamera.mesh_landmark_points(mesh)

    blade = refcamera._restrict_half(
        mesh, refcamera._vertex_set(mesh, "ear_outer"), anatomical)
    points = head[blade]
    centred = points - points.mean(axis=0)
    covariance = centred.T @ centred / len(centred)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    axes = vectors[:, order]
    projected = centred @ axes
    extents = [float(np.ptp(projected[:, i])) for i in range(3)]

    root_band = refcamera._restrict_half(
        mesh, refcamera._vertex_set(mesh, "ear_root"), anatomical)
    z = head[blade][:, 2]
    band_limit = float(z.min() + 0.10 * (z.max() - z.min()))
    above = blade[head[blade][:, 2] > band_limit]

    front = np.asarray(world[f"ear_root_front.{side}"], dtype=np.float64)
    rear = np.asarray(world[f"ear_root_rear.{side}"], dtype=np.float64)
    chord = rear - front
    chord_length = float(np.linalg.norm(chord))
    direction = chord / chord_length

    def angle_to(axis) -> float:
        cosine = min(1.0, abs(float(np.dot(direction, axis))))
        return math.degrees(math.acos(cosine))

    ear = ear_parameters()
    return {
        "side": side,
        "root_chord": {
            "from": "ear_root_front", "to": "ear_root_rear",
            "world_mm": chord_length * 1000.0,
            "world_direction": [round(float(c), 6) for c in direction],
            "measured_on_vertices": int(root_band.size),
            "vertex_index_range": [int(root_band.min()),
                                   int(root_band.max())],
            "band_upper_z": band_limit,
            "highest_vertex_in_band": float(head[root_band, 2].max()),
            "lowest_ear_vertex_above_band": float(head[above, 2].min()),
            "clearance_to_first_loft_mm":
                float(head[above, 2].min()
                      - head[root_band, 2].max()) * 1000.0,
            "governed_by": ["EAR.root_front_z", "EAR.root_back_z",
                            "EAR.root_t_lo", "EAR.root_t_hi"],
            "authored_z_difference":
                float(ear["root_back_z"] - ear["root_front_z"]),
        },
        "blade": {
            "long_axis_mm": extents[0] * 1000.0,
            "broad_axis_mm": extents[1] * 1000.0,
            "thin_axis_mm": extents[2] * 1000.0,
            "broad_axis_direction": [round(float(c), 6)
                                     for c in axes[:, 1]],
            "long_axis_direction": [round(float(c), 6)
                                    for c in axes[:, 0]],
            "vertices": int(blade.size),
            "governed_by": ["EAR.base_width", "EAR.mid_width",
                            "EAR.tip_width"],
            "authored_base_width_mm": ear["base_width"] * 1000.0,
            "authored_mid_width_mm": ear["mid_width"] * 1000.0,
        },
        "angle_root_chord_to_blade_broad_axis_deg":
            angle_to(axes[:, 1]),
        "angle_root_chord_to_blade_long_axis_deg":
            angle_to(axes[:, 0]),
        "length_over_blade_broad": extents[0] / extents[1],
        "length_over_root_chord": extents[0] / chord_length,
        "authored": {key: ear[key] for key in sorted(ear)},
        "reading": (
            "the two spans are neither the same quantity nor exactly "
            "orthogonal. They are measured "
            f"{angle_to(axes[:, 1]):.2f} deg apart in 3-D."),
        "mechanism": (
            "feline_head2._insert_ear cuts the root patch with "
            "root_front_z / root_back_z / root_t_lo / root_t_hi and "
            "takes the boundary loop of that cut as the rim; "
            "base_width and mid_width are not referenced anywhere in "
            "that selection. They first enter at silhouette(s), which "
            "sets the half-width of the LOFTED RINGS, and the lowest "
            "of those rings sits clear above the rim band the root "
            "chord is measured on. The measured sensitivity of the "
            "knob is rc1g-correction-bridge's to establish, not this "
            "lane's; what this lane shows is that the two spans are "
            "different spans."),
    }


# =====================================================================
# 4. The pictures must match the numbers they show
# =====================================================================


def agreement_checks(frozen: Frozen) -> dict:
    """Re-derivations asserted against the frozen artefacts.

    Three separate ways this pack could be drawing a lie, each closed
    by a check rather than by care.
    """
    checks: dict = {}

    reference_ok, reference_detail = True, {}
    for view in VIEW_ORDER:
        for side in ("L", "R"):
            target = frozen.frozen_ratio(view, side)
            derived = reference_spans(frozen, view, side)["ratio"]
            want = (target or {}).get("value")
            key = f"{view.value}/{TARGET_OF_SIDE[side]}"
            if want is None and derived is None:
                reference_detail[key] = "UNKNOWN on both sides"
                continue
            if want is None or derived is None \
                    or abs(want - derived) > TOLERANCE:
                reference_ok = False
                reference_detail[key] = {"frozen": want,
                                         "re_derived": derived}
            else:
                reference_detail[key] = round(float(derived), 9)
    checks["reference_ratio_matches_pixel_targets"] = {
        "ok": reference_ok, "detail": reference_detail,
        "what": "every reference ear_h_over_w drawn here was "
                "re-derived from reference_landmarks.json and equals "
                "the value frozen in pixel_targets.json",
    }

    candidate_ok, candidate_detail = True, {}
    for view in VIEW_ORDER:
        residual = frozen.cameras["morphology_residual"][view.value]
        detail = residual["per_landmark_detail"]
        record = frozen.camera(view)
        frame = record["frame"]
        evidence = frozen.evidence(view)
        for side in ("L", "R"):
            spans = candidate_spans(frozen, view, side)
            for stem in ("ear_root_front", "ear_root_rear"):
                name = f"{stem}.{side}"
                if name not in detail or name not in evidence["static"]:
                    continue
                point = spans["points"][name]
                got = refcamera.to_square(frame, point[0], point[1])
                want = evidence["static"][name]["image"]
                delta = [got[0] - want[0], got[1] - want[1]]
                frozen_delta = detail[name]["delta"]
                gap = max(abs(delta[0] - frozen_delta[0]),
                          abs(delta[1] - frozen_delta[1]))
                key = f"{view.value}/{name}"
                if gap > TOLERANCE:
                    candidate_ok = False
                    candidate_detail[key] = {"re_derived": delta,
                                             "frozen": frozen_delta}
                else:
                    candidate_detail[key] = "reproduces the frozen delta"
    checks["candidate_points_reproduce_frozen_deltas"] = {
        "ok": candidate_ok, "detail": candidate_detail,
        "what": "the champion landmark positions these boards draw "
                "reproduce the per-landmark deltas already frozen in "
                "pose_cameras.json, so the picture and the recorded "
                "residual are the same measurement",
    }

    camera_ok = all(
        frozen.camera(view)["camera_digest"]
        == (frozen.frozen_ratio(view, "L") or {}).get("camera_digest")
        for view in VIEW_ORDER)
    checks["targets_name_the_accepted_camera"] = {
        "ok": camera_ok,
        "detail": {view.value: frozen.camera(view)["camera_digest"]
                   for view in VIEW_ORDER},
        "what": "every frozen ear target was measured through the "
                "same ACCEPTED pose camera these boards render",
    }

    checks["geometry_did_not_move"] = {
        "ok": frozen.geometry_hash == CHAMPION_GEOMETRY_HASH,
        "detail": frozen.geometry_hash,
        "what": "the champion assembly hash, recomputed",
    }
    return checks


# =====================================================================
# 5. Drawing
# =====================================================================


def _crop_size(view: ViewId) -> tuple:
    box = views.view_crop(ViewId(view))
    return int(box["height"]), int(box["width"])


def _pixel(view: ViewId, point, zoom: int) -> tuple:
    """Crop-normalised (u, v) -> a pixel in the zoomed crop."""
    height, width = _crop_size(view)
    return (int(round(point[0] * width * zoom)),
            int(round(point[1] * height * zoom)))


def _draw_span(canvas, view: ViewId, a, b, colour, zoom: int,
               weight: int = 1) -> None:
    """A span, drawn thick enough to survive a x4 crop magnification.

    `refcamera._segment` draws one pixel wide, which is right for a
    128-cell fit grid and invisible on a board. Offsetting the same
    segment is how it gets a weight without a second line algorithm
    that could disagree with the one the lanes use.
    """
    if a is None or b is None:
        return
    start = _pixel(view, a, zoom)
    end = _pixel(view, b, zoom)
    for dx in range(-weight, weight + 1):
        for dy in range(-weight, weight + 1):
            refcamera._segment(canvas, (start[0] + dx, start[1] + dy),
                               (end[0] + dx, end[1] + dy), colour)
            refcamera._segment(canvas, (end[0] + dx, end[1] + dy),
                               (start[0] + dx, start[1] + dy), colour)


def _inset(canvas, view: ViewId, points, zoom: int, factor: int = 3,
           pad: int = 14):
    """A magnified crop around the drawn landmarks.

    The root chord is a few pixels long at the crop's own scale. A
    board that asks a reader to judge whether the right span was
    measured has to let them actually see it.
    """
    pixels = [_pixel(view, point, zoom) for point in points
              if point is not None]
    if len(pixels) < 2:
        return None
    xs = [p[0] for p in pixels]
    ys = [p[1] for p in pixels]
    x0 = max(0, min(xs) - pad)
    x1 = min(canvas.shape[1], max(xs) + pad)
    y0 = max(0, min(ys) - pad)
    y1 = min(canvas.shape[0], max(ys) + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return wavec._zoom(np.ascontiguousarray(canvas[y0:y1, x0:x1]),
                       factor)


def _draw_spans(canvas, view: ViewId, spans: dict, colour,
                zoom: int) -> None:
    side = spans["side"]
    points = spans["points"]
    _draw_span(canvas, view, points.get(f"ear_tip.{side}"),
               points.get(f"ear_root_front.{side}"), colour, zoom)
    _draw_span(canvas, view, points.get(f"ear_root_front.{side}"),
               points.get(f"ear_root_rear.{side}"), colour, zoom,
               weight=1)
    for name, point in points.items():
        if point is None:
            continue
        x, y = _pixel(view, point, zoom)
        lm._draw_marker(canvas, x, y, colour,
                        name.startswith("ear_root_rear"))


def _unknown_strip(width: int, missing: list) -> np.ndarray:
    """Hatched grey, saying WHICH span has no value. Absence of
    evidence is drawn as absence, never as agreement."""
    lines = [("UNKNOWN - NOT MEASURABLE IN THIS VIEW:", _UNKNOWN, 2)]
    lines += [(f"  {item}", _UNKNOWN, 2) for item in missing]
    text_h, text_w = wavec._measure(lines, 2)
    canvas = wavec._blank(text_h + 16, max(width, text_w + 20))
    mask = np.ones(canvas.shape[:2], dtype=bool)
    mask[6:-6, 6:-6] = False
    wavec._hatch(canvas, mask)
    wavec._lines_block(canvas, lines, 12, 8, 2)
    return canvas


def _candidate_picture(frozen: Frozen, view: ViewId, renders: dict,
                       zoom: int, outline_colour=_CAND) -> tuple:
    """The champion in the view's own frame at the crop's own scale.

    The shaded render when one exists and agrees with the projection
    the metric used; otherwise the analytic silhouette outline, said
    so on the board rather than passed off as a render.

    `outline_colour` exists because on the contrast board BOTH drawn
    spans belong to the candidate, and a cyan span laid over a cyan
    outline is a span a reader cannot find. There the outline is
    dimmed to grey and cyan is left to mean only the measured span.
    """
    height, width = _crop_size(view)
    target = (height * zoom, width * zoom)
    entry = renders.get(ViewId(view).value)
    if entry is not None:
        image = wavec._fit_to(entry["image"], target[0], target[1])
        note = (f"SHADED RENDER; ALPHA AGREES WITH THE PROJECTION "
                f"AT IOU {entry['iou_vs_analytic']:.4f}")
        return np.ascontiguousarray(image), note
    record = frozen.camera(view)
    mask = refcamera.candidate_mask(record)
    outline = refcamera._outline(mask)
    canvas = wavec._blank(mask.shape[0], mask.shape[1])
    canvas[mask] = (44, 44, 50)
    canvas[outline] = outline_colour
    canvas = wavec._fit_to(canvas, target[0], target[1])
    return (np.ascontiguousarray(canvas),
            "ANALYTIC SILHOUETTE - NO SHADED RENDER HERE.")


def _number_lines(row: dict, spans_ref: dict, spans_cand: dict) -> list:
    def show(value, places=6):
        return "UNKNOWN" if value is None else f"{value:.{places}f}"

    side = row["side"]
    lines = [
        (f"CHARACTERS {'LEFT' if side == 'L' else 'RIGHT'} EAR  "
         f"-  TARGET {row['target'].upper()}", _INK, 2),
        (f"  AUTHORITY {row['authority']}   GATE ELIGIBLE "
         f"{row['gate_eligible']}", _DIM, 2),
        "",
        ("  REFERENCE  (YELLOW)", _REF, 2),
        (f"    EAR LENGTH   {show(spans_ref['numerator'])}", _REF, 2),
        (f"    ROOT CHORD   {show(spans_ref['denominator'])}", _REF, 2),
        (f"    RATIO        {show(spans_ref['ratio'])}", _REF, 2),
    ]
    for stem in ("ear_tip", "ear_root_front", "ear_root_rear"):
        meta = spans_ref["meta"].get(f"{stem}.{side}", {})
        colour = _UNKNOWN if meta.get("confidence") in (
            "UNKNOWN", None) else _DIM
        lines.append(
            (f"    {stem.upper():18s} {meta.get('visibility')} / "
             f"{meta.get('confidence')}", colour, 2))
    lines += [
        "",
        ("  CHAMPION  (CYAN)", _CAND, 2),
        (f"    EAR LENGTH   {show(spans_cand['numerator'])}", _CAND, 2),
        (f"    ROOT CHORD   {show(spans_cand['denominator'])}",
         _CAND, 2),
        (f"    RATIO        {show(spans_cand['ratio'])}", _CAND, 2),
    ]
    if row["candidate_over_reference"] is not None:
        length = (spans_cand["numerator"] / spans_ref["numerator"])
        chord = (spans_cand["denominator"] / spans_ref["denominator"])
        lines += [
            "",
            (f"  THE CHAMPIONS RATIO IS "
             f"{row['candidate_over_reference']:.2f} TIMES THE "
             f"REFERENCES, IN THIS VIEW.", _WARN, 2),
            (f"  AND IT IS THE DENOMINATOR THAT CARRIES IT:",
             _WARN, 2),
            (f"    EAR LENGTH  CHAMPION / REFERENCE = "
             f"{length:.2f}X", _DIM, 2),
            (f"    ROOT CHORD  CHAMPION / REFERENCE = "
             f"{chord:.2f}X", _WARN, 2),
        ]
    if spans_ref["unknown_spans"] or spans_cand["unknown_spans"]:
        lines.append("")
        lines.append(("  NO REFERENCE-VS-CHAMPION RATIO HERE. WHAT "
                      "IS MISSING, AND FROM WHICH SIDE:", _UNKNOWN, 2))
        for family, spans in (("REFERENCE", spans_ref),
                              ("CHAMPION ", spans_cand)):
            for item in spans["unknown_spans"]:
                lines.append((f"    {family} HAS NO {item}",
                              _UNKNOWN, 2))
        if spans_cand["ratio"] is not None:
            lines.append(
                ("    THE CHAMPIONS OWN RATIO IS DRAWN AND PRINTED "
                 "ABOVE. IT IS NOT SCORED:", _UNKNOWN, 2))
            lines.append(
                ("    THERE IS NO REFERENCE VALUE HERE TO SCORE IT "
                 "AGAINST, AND NONE IS INVENTED.", _UNKNOWN, 2))
    return lines


def board_ear_spans(frozen: Frozen, view: ViewId, out: Path,
                    renders: dict) -> Path:
    """One view: the reference and the champion, both spans on both."""
    view = ViewId(view)
    zoom = wavec._crop_zoom(view)
    height, width = _crop_size(view)
    rows = [r for r in per_view_table(frozen) if r["view"] == view.value]

    reference_canvas = wavec._zoom(wavec._crop_u8(view, 0.85), zoom)
    candidate_canvas, render_note = _candidate_picture(
        frozen, view, renders, zoom)

    cells, panels = [], []
    reference_points, candidate_points = [], []
    for side in ("L", "R"):
        spans_ref = reference_spans(frozen, view, side)
        spans_cand = candidate_spans(frozen, view, side)
        _draw_spans(reference_canvas, view, spans_ref, _REF, zoom)
        _draw_spans(candidate_canvas, view, spans_cand, _CAND, zoom)
        reference_points += list(spans_ref["points"].values())
        candidate_points += list(spans_cand["points"].values())
        row = next(r for r in rows if r["side"] == side)
        panels.append(wavec._panel(
            _number_lines(row, spans_ref, spans_cand), scale=2,
            width=max(reference_canvas.shape[1], 520)))

    authority = rows[0]["authority"]
    record = frozen.camera(view)
    reference_inset = _inset(reference_canvas, view, reference_points,
                             zoom)
    candidate_inset = _inset(candidate_canvas, view, candidate_points,
                             zoom)
    cells.append(wavec._caption(
        wavec._vstack([c for c in (reference_canvas, reference_inset)
                       if c is not None]), [
            (f"REFERENCE - {view.value}", _REF, 3),
            (f"CROP {width}X{height}, ZOOMED X{zoom}", _DIM, 2),
            ("YELLOW = REFERENCE.", _REF, 2),
            ("CIRCLE = VISIBLE, SQUARE = PARTIAL.", _DIM, 2),
            (f"AUTHORITY {authority}", _DIM, 2),
            ("BELOW: THE SAME SPANS, MAGNIFIED.", _DIM, 2),
        ]))
    cells.append(wavec._caption(
        wavec._vstack([c for c in (candidate_canvas, candidate_inset)
                       if c is not None]), [
            (f"CHAMPION - {view.value}", _CAND, 3),
            ("FELINE-HEAD-2.0.0, AN UNAPPROVED WIP.", _WARN, 2),
            ("NOT A CORRECTED HEAD - NONE EXISTS.", _WARN, 2),
            (f"ACCEPTED POSE CAMERA "
             f"{record['camera_digest'][:12]}", _DIM, 2),
            (_safe(render_note), _DIM, 2),
            ("CYAN = CANDIDATE. SAME FRAME, SAME SCALE.", _CAND, 2),
            ("BELOW: THE SAME SPANS, MAGNIFIED.", _DIM, 2),
        ]))

    stack = [wavec._hstack(cells)]
    if view is RESTRICTED_VIEW:
        stack.insert(0, wavec._restriction_banner(stack[0].shape[1]))
        stack.append(wavec._panel([
            ("WHY THIS BOARD IS RESTRICTED", _RESTRICT, 3),
            ("ITS YAW IS +80.000 DEG, AT THE BOUND, AGAINST A FREE "
             "ANCHOR OPTIMUM OF -24.35 DEG.", _RESTRICT, 2),
            ("THE PRIOR IS HOLDING THIS CAMERA, NOT THE EVIDENCE. "
             "REPORTED IN FULL,", _RESTRICT, 2),
            ("AUTHORITATIVE OVER NOTHING. NEVER IN A BAND, NEVER A "
             "TIE-BREAK, ZERO WEIGHT.", _RESTRICT, 2),
        ], scale=2, width=stack[0].shape[1]))
    stack.extend(panels)
    missing = sorted({item for row in rows
                      for item in row["reference_unknown"]
                      + row["candidate_unknown"]})
    if missing:
        stack.append(_unknown_strip(stack[0].shape[1], missing))
    board = wavec._vstack(stack)
    wavec._border(board)
    return pngio.write_png(
        out / f"ear_spans_{SLUG_OF[view]}.png", board)


def board_root_span_vs_blade_width(frozen: Frozen, out: Path,
                                   renders: dict) -> Path:
    """The confusion, drawn: the span the metric divides by, beside
    the span the knob scales."""
    geometry = span_geometry(frozen, "L")
    root = geometry["root_chord"]
    blade = geometry["blade"]
    mesh = frozen.mesh
    world = refcamera.mesh_landmark_points(mesh)
    head = mesh["head_verts"]
    index = refcamera._restrict_half(
        mesh, refcamera._vertex_set(mesh, "ear_outer"), Side.LEFT)
    centre = head[index].mean(axis=0)
    axis = np.asarray(blade["broad_axis_direction"], dtype=np.float64)
    half = blade["broad_axis_mm"] / 2000.0
    blade_a, blade_b = centre - axis * half, centre + axis * half

    cells = []
    for view in (ViewId.SHEET_FRONT, ViewId.SHEET_PROFILE):
        zoom = wavec._crop_zoom(view)
        canvas, note = _candidate_picture(frozen, view, renders, zoom,
                                          outline_colour=(70, 70, 78))
        record = frozen.camera(view)
        cam, frame = record["camera"], record["frame"]

        def to_uv(point):
            projected = project(cam, np.array([point],
                                              dtype=np.float64))
            u, v = refcamera.to_crop_normalised(frame, projected[0, 0],
                                                projected[0, 1])
            return (float(u), float(v))

        chord = (to_uv(world["ear_root_front.L"]),
                 to_uv(world["ear_root_rear.L"]))
        blade_uv = (to_uv(blade_a), to_uv(blade_b))
        _draw_span(canvas, view, blade_uv[0], blade_uv[1], _BLADE,
                   zoom, weight=1)
        _draw_span(canvas, view, chord[0], chord[1], _CAND, zoom,
                   weight=1)
        magnified = _inset(canvas, view,
                           list(chord) + list(blade_uv), zoom,
                           factor=4, pad=10)
        cells.append(wavec._caption(
            wavec._vstack([c for c in (canvas, magnified)
                           if c is not None]), [
                (f"CHAMPION - {view.value}", _INK, 3),
                ("CYAN    = ROOT CHORD - THE DENOMINATOR", _CAND, 2),
                ("MAGENTA = BLADE BROAD AXIS - WHAT THE KNOB SCALES",
                 _BLADE, 2),
                ("THE SILHOUETTE IS DIMMED SO THE SPANS READ.",
                 _DIM, 2),
                (_safe(note), _DIM, 2),
                ("BELOW: THE SAME TWO SPANS, MAGNIFIED X4.",
                 _DIM, 2),
            ]))

    lines = [
        ("ONE NAME, TWO SPANS", _WARN, 3),
        "",
        ("EAR_H_OVER_W DIVIDES THE EAR LENGTH BY THE ROOT CHORD.",
         _INK, 2),
        ("CORRECTION_BOUNDS WIRES THAT NAME TO EARS.EAR_BASE_WIDTH, "
         "WHICH SCALES THE BLADE.", _INK, 2),
        "",
        ("  THE ROOT CHORD - THE DENOMINATOR", _CAND, 2),
        (f"    EAR_ROOT_FRONT.L -> EAR_ROOT_REAR.L    "
         f"{root['world_mm']:.2f} MM IN WORLD", _CAND, 2),
        (f"    MEASURED ON {root['measured_on_vertices']} MESH "
         f"VERTICES, INDICES {root['vertex_index_range'][0]} TO "
         f"{root['vertex_index_range'][1]}", _CAND, 2),
        (f"    GOVERNED BY {', '.join(root['governed_by'])}", _CAND, 2),
        (f"    AUTHORED ROOT_BACK_Z - ROOT_FRONT_Z = "
         f"{root['authored_z_difference']:.6f}", _CAND, 2),
        "",
        ("  THE BLADE - WHAT THE KNOB MOVES", _BLADE, 2),
        (f"    BROAD PRINCIPAL EXTENT                  "
         f"{blade['broad_axis_mm']:.2f} MM IN WORLD", _BLADE, 2),
        (f"    AUTHORED BASE_WIDTH "
         f"{blade['authored_base_width_mm']:.1f} MM, MID_WIDTH "
         f"{blade['authored_mid_width_mm']:.1f} MM", _BLADE, 2),
        (f"    GOVERNED BY {', '.join(blade['governed_by'])}",
         _BLADE, 2),
        "",
        ("  THEY ARE NOT THE SAME SPAN, AND NOT EXACTLY "
         "PERPENDICULAR EITHER:", _WARN, 2),
        (f"    MEASURED ANGLE BETWEEN THEM        "
         f"{geometry['angle_root_chord_to_blade_broad_axis_deg']:.2f} "
         f"DEG", _WARN, 2),
        (f"    ANGLE TO THE EARS OWN LONG AXIS    "
         f"{geometry['angle_root_chord_to_blade_long_axis_deg']:.2f} "
         f"DEG", _DIM, 2),
        "",
        ("  THE SAME EAR, THE TWO QUESTIONS:", _INK, 2),
        (f"    LENGTH / BLADE BROAD AXIS   "
         f"{geometry['length_over_blade_broad']:.4f}   THE ANATOMY "
         f"PRIORS QUESTION", _DIM, 2),
        (f"    LENGTH / ROOT CHORD         "
         f"{geometry['length_over_root_chord']:.4f}   THE REFERENCE "
         f"PIXELS QUESTION", _WARN, 2),
        "",
        ("HOW THE BUILDER SEPARATES THEM", _INK, 3),
        ("_INSERT_EAR CUTS THE ROOT PATCH USING ROOT_FRONT_Z, "
         "ROOT_BACK_Z, ROOT_T_LO AND", _INK, 2),
        ("ROOT_T_HI, AND TAKES THE BOUNDARY LOOP OF THAT CUT AS THE "
         "RIM. BASE_WIDTH AND", _INK, 2),
        ("MID_WIDTH ARE NOT NAMED ANYWHERE IN THAT SELECTION. THEY "
         "FIRST APPEAR IN", _INK, 2),
        ("SILHOUETTE(S), WHICH SETS THE HALF-WIDTH OF THE LOFTED "
         "RINGS.", _INK, 2),
        (f"THE LOWEST EAR VERTEX ABOVE THE ROOT BAND SITS "
         f"{root['clearance_to_first_loft_mm']:.2f} MM CLEAR OF THE", _INK, 2),
        ("HIGHEST VERTEX THE ROOT CHORD IS MEASURED ON.", _INK, 2),
        "",
        ("THE MEASURED SENSITIVITY OF THE KNOB IS "
         "RC1G-CORRECTION-BRIDGES TO ESTABLISH,", _DIM, 2),
        ("NOT THIS LANES. WHAT THIS BOARD SHOWS IS THAT THE TWO "
         "SPANS ARE DIFFERENT SPANS.", _DIM, 2),
        "",
        ("NO CORRECTION IS PROPOSED HERE AND NO HEAD IS APPROVED "
         "HERE.", _DIM, 2),
    ]
    pictures = wavec._hstack(cells)
    board = wavec._vstack([pictures,
                           wavec._panel(lines, scale=2,
                                        width=pictures.shape[1])])
    wavec._border(board)
    return pngio.write_png(out / "root_span_vs_blade_width.png", board)


def board_per_view(frozen: Frozen, out: Path) -> Path:
    """The number, per view and per side. Nothing pooled."""
    rows = per_view_table(frozen)
    lines = [
        ("EAR_H_OVER_W - PER VIEW, PER SIDE, POOLED NOWHERE", _INK, 3),
        "",
        ("VIEW                  SIDE  AUTH        REFERENCE   "
         "CHAMPION    X REFERENCE", _DIM, 2),
    ]
    for row in rows:
        if row["reference_ratio"] is None \
                and row["candidate_ratio"] is None:
            colour = _UNKNOWN
        elif row["restricted"]:
            colour = _RESTRICT
        else:
            colour = _WARN if row["candidate_over_reference"] else _DIM

        def show(value, places=6):
            return "UNKNOWN".ljust(11) if value is None \
                else f"{value:<11.{places}f}"

        multiple = ("UNKNOWN" if row["candidate_over_reference"] is None
                    else f"{row['candidate_over_reference']:.2f}X")
        lines.append(
            (f"{row['view']:<21s} {row['side']:<5s} "
             f"{(row['authority'] or 'NONE')[:11]:<11s} "
             f"{show(row['reference_ratio'])} "
             f"{show(row['candidate_ratio'])} {multiple}", colour, 2))
    lines += [""]
    for side in ("L", "R"):
        spread = non_restricted_reference_range(rows, side)
        if spread["range"] is None:
            lines.append((f"{TARGET_OF_SIDE[side].upper()}: NO "
                          f"NON-RESTRICTED VIEW MEASURES IT",
                          _UNKNOWN, 2))
            continue
        lines.append(
            (f"{TARGET_OF_SIDE[side].upper()}: THE NON-RESTRICTED "
             f"VIEWS SPAN {spread['range'][0]:.6f} TO "
             f"{spread['range'][1]:.6f}", _REF, 2))
    lines += [
        "",
        ("THAT SPAN IS A RANGE, NOT A CONSENSUS BAND AND NOT A "
         "MIDPOINT.", _DIM, 2),
        ("THE FROZEN CROSS-VIEW RECORD CALLS EAR_H_OVER_W "
         "NOT_CROSS_VIEW_COMPARABLE: TWO", _DIM, 2),
        ("VIEWS MEASURE TWO PROJECTIONS OF ONE 3-D FEATURE, SO THEIR "
         "DIFFERENCE IS", _DIM, 2),
        ("GEOMETRY AND NOT DISAGREEMENT. PER-VIEW VALUES STAND ON "
         "THEIR OWN.", _DIM, 2),
        "",
        ("WAVE E REPORTED A SINGLE FIGURE OF 9.4732 FOR THE "
         "CHAMPION. THIS LANE DOES", _WARN, 2),
        ("NOT REPRODUCE THAT EXACT NUMBER FROM THE COMMITTED "
         "ARTEFACTS - WAVE ES OWN", _WARN, 2),
        ("ARTEFACTS ARE GITIGNORED, SO ITS CODE PATH IS NOT IN THE "
         "TREE. THE FINDING", _WARN, 2),
        ("REPRODUCES; THE DIGIT DOES NOT. SEE REVIEW.MD.", _WARN, 2),
        "",
        ("SHEET_THREE_QUARTER IS RESTRICTED_DIAGNOSTIC AND IS DRAWN "
         "AMBER. IT IS", _RESTRICT, 2),
        ("REPORTED IN FULL AND IS AUTHORITATIVE OVER NOTHING.",
         _RESTRICT, 2),
    ]
    board = wavec._panel(lines, scale=2)
    return pngio.write_png(out / "ear_h_over_w_per_view.png", board)


def board_read_me_first(frozen: Frozen, out: Path, checks: dict,
                        renders: dict) -> Path:
    rows = per_view_table(frozen)
    geometry = span_geometry(frozen, "L")
    measured = [r for r in rows
                if r["candidate_over_reference"] is not None
                and not r["restricted"]]
    lines = [
        ("AF-RC1G WAVE F / LANE A - THE EAR FINDING, MADE VISIBLE",
         _INK, 3),
        "",
        ("THERE IS NO CORRECTED HEAD IN THIS PACK.", _WARN, 3),
        ("WAVE E PRODUCED NO CHALLENGER. NOTHING HERE IS AN AFTER "
         "PICTURE AND NO BOARD", _WARN, 2),
        ("DRAWS A BEFORE/AFTER. EVERY COMPARISON IS THE REFERENCE "
         "AGAINST THE CURRENT", _WARN, 2),
        ("CHAMPION, WHOSE GEOMETRY HASH WAS RECOMPUTED AND READS",
         _WARN, 2),
        (f"  {frozen.geometry_hash}", _GOOD, 2),
        "",
        ("WHAT TO LOOK AT, IN ORDER", _INK, 3),
        ("  1  ROOT_SPAN_VS_BLADE_WIDTH.PNG", _INK, 2),
        ("       THE WHOLE FINDING. THE SPAN THE METRIC DIVIDES BY, "
         "BESIDE THE SPAN", _DIM, 2),
        ("       THE KNOB SCALES. IF THOSE LOOK LIKE ONE SPAN TO "
         "YOU, SAY SO.", _DIM, 2),
        ("  2  EAR_SPANS_CLOSEUP.PNG AND EAR_SPANS_FRONT.PNG",
         _INK, 2),
        ("       THE TWO NON-RESTRICTED VIEWS. CHECK THAT THE YELLOW "
         "MARKS SIT ON THE", _DIM, 2),
        ("       PAINTED EAR AND THE CYAN ON THE BUILT ONE.",
         _DIM, 2),
        ("  3  EAR_SPANS_PROFILE.PNG", _INK, 2),
        ("       THE ONLY VIEW THAT SEES A FORE-AFT SPAN WELL - AND "
         "THE ONE WHERE THE", _DIM, 2),
        ("       REFERENCE CANNOT SUPPLY EAR_ROOT_REAR AT ALL.",
         _DIM, 2),
        ("  4  EAR_SPANS_THREEQUARTER.PNG", _INK, 2),
        ("       RESTRICTED DIAGNOSTIC. LOOK, DO NOT WEIGH.",
         _RESTRICT, 2),
        ("  5  EAR_H_OVER_W_PER_VIEW.PNG", _INK, 2),
        ("       THE NUMBERS, PER VIEW, POOLED NOWHERE.", _DIM, 2),
        "",
        ("WHAT THE COLOURS MEAN", _INK, 3),
        ("  YELLOW        THE REFERENCE - THE PRIMARY CONCEPT SHEET",
         _REF, 2),
        ("  CYAN          THE CHAMPION - FELINE-HEAD-2.0.0, AN "
         "UNAPPROVED WIP", _CAND, 2),
        ("  MAGENTA       THE EAR BLADES OWN BROAD AXIS - A THIRD "
         "QUANTITY", _BLADE, 2),
        ("  HATCHED GREY  UNKNOWN. NOT MEASURED, NOT AGREED, NOT AN "
         "IMPROVEMENT.", _UNKNOWN, 2),
        ("  AMBER         HELD AT A BOUND, OR RESTRICTED DIAGNOSTIC",
         _RESTRICT, 2),
        ("  GREEN         USED NOWHERE. THE REFERENCES EYES, GEMS "
         "AND SMOKE ARE ALL", _DIM, 2),
        ("                SATURATED GREEN AND ARE NOT SEPARABLE BY "
         "HUE.", _DIM, 2),
        "",
        ("MARKERS: A CIRCLE IS A VISIBLE LANDMARK, A SQUARE IS A "
         "PARTIAL ONE.", _DIM, 2),
        "",
        ("THE FINDING IN ONE LINE", _INK, 3),
    ]
    for row in measured:
        lines.append(
            (f"  {row['view']} {row['side']}: THE CHAMPIONS "
             f"EAR_H_OVER_W IS "
             f"{row['candidate_over_reference']:.2f} TIMES THE "
             f"REFERENCES IN THIS VIEW", _WARN, 2))
    lines += [
        "",
        ("IT IS THE DENOMINATOR THAT CARRIES IT. THE BUILT EARS ARE "
         "SOMEWHAT LONGER", _WARN, 2),
        ("THAN THE PAINTED ONES AND PLANTED ON A FAR SMALLER "
         "FOOTPRINT.", _WARN, 2),
        "",
        (f"AND THE KNOB WIRED TO THAT TARGET SCALES A SPAN MEASURED "
         f"{geometry['angle_root_chord_to_blade_broad_axis_deg']:.2f} "
         f"DEG AWAY", _WARN, 2),
        ("FROM THE ONE THE METRIC DIVIDES BY.", _WARN, 2),
        "",
        ("THE ONE THING WORTH YOUR EYE MOST", _RESTRICT, 3),
        ("THE WHOLE REFERENCE DENOMINATOR RESTS ON TWO ESTIMATED "
         "LANDMARKS, AND", _RESTRICT, 2),
        ("EAR_ROOT_REAR IS PARTIAL IN EVERY VIEW THAT HAS IT - ITS "
         "OWN NOTE SAYS", _RESTRICT, 2),
        ("THE GOLD HOOPS CROSS THE BASE. ONLY EAR_TIP IS MEASURED.",
         _RESTRICT, 2),
        ("IF THOSE SQUARE MARKERS HAVE LANDED ON AN EARRING RATHER "
         "THAN AN EAR", _RESTRICT, 2),
        ("ROOT, THE SIZE OF THIS FINDING MOVES WITH THEM. THE "
         "MAGNIFIED CROPS ARE", _RESTRICT, 2),
        ("THERE SO YOU CAN CHECK EXACTLY THAT.", _RESTRICT, 2),
        "",
        ("CHECKS THIS PACK RAN ON ITSELF", _INK, 3),
    ]
    for name, entry in sorted(checks.items()):
        lines.append((f"  {'OK  ' if entry['ok'] else 'FAILED'} "
                      f"{name}", _GOOD if entry["ok"] else _WARN, 2))
    if not renders:
        lines += [
            "",
            ("NO SHADED RENDER IN THIS PACK - THE BOARDS FALL BACK "
             "TO THE ANALYTIC", _DIM, 2),
            ("SILHOUETTE AND SAY SO ON EACH PICTURE.", _DIM, 2),
        ]
    lines += [
        "",
        ("THIS PACK HAS NO AESTHETIC AUTHORITY. IT REPORTS AND IT "
         "SHOWS. PUBLISHING IT", _DIM, 2),
        ("APPROVES NOTHING. FELINE-HEAD-2.0.0 REMAINS AN UNAPPROVED "
         "WIP, LB-3 STAYS", _DIM, 2),
        ("BLOCKED, COMMERCIAL USE IS NOT CLEARED, AND GARY IS THE "
         "VISUAL GATE.", _DIM, 2),
    ]
    board = wavec._panel(lines, scale=2)
    return pngio.write_png(out / "read_me_first.png", board)


# =====================================================================
# 6. The render stage
# =====================================================================


def render_stage(out: Path) -> dict:      # pragma: no cover - needs bpy
    """Render the champion through each ACCEPTED pose camera.

    Transparent film and an RGBA read, because Workbench paints a
    vertical GRADIENT (0.377 luma at the top, 0.427 at the bottom)
    rather than a flat backdrop, so a luma threshold does not give a
    clean silhouette. The alpha is checked against the analytic
    projection the metric used; a render that does not reproduce it is
    reported and left out of the boards, never quietly shown.
    """
    from mathutils import Matrix, Vector

    from factory.rc1.camera import basis

    directory = out / "renders"
    directory.mkdir(parents=True, exist_ok=True)
    mesh_data = refcamera.candidate_mesh()
    cameras = posecamera.load_pose_cameras()

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.render_aa = "8"
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True

    material = bpy.data.materials.new("rc1g_ear_evidence")
    material.diffuse_color = (0.62, 0.62, 0.62, 1.0)

    mesh = bpy.data.meshes.new("rc1g_champion")
    mesh.from_pydata([tuple(v) for v in mesh_data["verts"]], [],
                     [tuple(int(i) for i in f)
                      for f in mesh_data["silhouette_tris"]])
    mesh.update()
    mesh.materials.append(material)
    obj = bpy.data.objects.new("rc1g_champion", mesh)
    bpy.context.collection.objects.link(obj)

    cam_data = bpy.data.cameras.new("rc1g_camera")
    cam_data.type = "ORTHO"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.01
    cam_data.clip_end = RENDER_DISTANCE * 4.0
    cam_obj = bpy.data.objects.new("rc1g_camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    written = {}
    for view in VIEW_ORDER:
        record = cameras["views"][view.value]
        cam = record["camera"]
        frame = record["frame"]
        grid_h, grid_w = frame["grid"]
        width, height = grid_w * RENDER_ZOOM, grid_h * RENDER_ZOOM
        aspect = height / width

        right, up, forward = basis(cam["yaw_deg"], cam["pitch_deg"],
                                   cam["roll_deg"])
        cam_data.ortho_scale = 1.0 / cam["subject_scale"]
        cam_data.shift_x = 0.5 - cam["centre_u"]
        cam_data.shift_y = cam["centre_v"] - aspect / 2.0
        rotation = Matrix(((right[0], up[0], -forward[0]),
                           (right[1], up[1], -forward[1]),
                           (right[2], up[2], -forward[2]))).to_4x4()
        location = (np.asarray(cam["target"], dtype=np.float64)
                    - forward * RENDER_DISTANCE)
        cam_obj.matrix_world = (
            Matrix.Translation(Vector(tuple(location))) @ rotation)

        scene.render.resolution_x = width
        scene.render.resolution_y = height
        path = directory / f"champion_{view.value}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)

        image = pngio.read_png(path)
        alpha = pngio.alpha_channel(image)
        rendered = refcamera._downsample(alpha >= 0.5, grid_h, grid_w)
        analytic = refcamera.candidate_mask(record)
        union = int((rendered | analytic).sum())
        iou = (int((rendered & analytic).sum()) / union) if union else 0.0
        written[view.value] = {
            "path": str(path.relative_to(out)).replace("\\", "/"),
            "digest": file_digest(path),
            "resolution": [width, height],
            "iou_vs_analytic": round(float(iou), 6),
            "camera_digest": record["camera_digest"],
        }
        print(f"{view.value}: rendered {width}x{height}, alpha agrees "
              f"with the measured projection at IoU {iou:.4f}")

    meta = {
        "ear_evidence_version": EAR_EVIDENCE_VERSION,
        "blender": bpy.app.version_string,
        "candidate": refcamera.CANDIDATE,
        "candidate_note": "the CURRENT CHAMPION and an unapproved "
                          "WIP. There is no corrected head; Wave E "
                          "produced no challenger.",
        "mesh_digest": mesh_data["digest"],
        "geometry": "the SILHOUETTE triangles only (z >= 1.20 m), so "
                    "the render shows exactly the geometry the "
                    "silhouette metric scored. The flat cut at the "
                    "bottom of every frame is that floor, not a "
                    "modelling decision.",
        "film": "film_transparent=True, RGBA. Workbench paints a "
                "vertical gradient, so alpha is the only exact "
                "silhouette source.",
        "camera_source": "factory/rc1g/data/pose_cameras.json "
                         "(ACCEPTED). reference_cameras.json was "
                         "REJECTED for geometry-driving use and is "
                         "not read on any code path.",
        "renders": written,
        "min_iou_vs_analytic": min((v["iou_vs_analytic"]
                                    for v in written.values()),
                                   default=0.0),
    }
    (directory / "render_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def load_renders(out: Path) -> dict:
    """The shaded renders, but only those that agree with the
    projection the measurement used."""
    meta_path = out / "renders" / "render_meta.json"
    if not meta_path.exists():
        return {}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    loaded = {}
    for view, entry in meta.get("renders", {}).items():
        if entry["iou_vs_analytic"] < MIN_RENDER_AGREEMENT:
            continue
        image = pngio.read_png(out / entry["path"])
        alpha = pngio.alpha_channel(image)
        rgb = image[:, :, :3].astype(np.float64)
        if alpha is not None:
            rgb = (rgb * alpha[:, :, None]
                   + 24.0 * (1.0 - alpha[:, :, None]))
        loaded[view] = {
            "image": np.clip(rgb, 0, 255).astype(np.uint8),
            "iou_vs_analytic": entry["iou_vs_analytic"],
            "digest": entry["digest"],
        }
    return loaded


# =====================================================================
# 7. REVIEW.md and result.json
# =====================================================================


def _fmt(value, places=6) -> str:
    return "UNKNOWN" if value is None else f"{value:.{places}f}"


def write_review(frozen: Frozen, out: Path, manifest: dict) -> Path:
    rows = per_view_table(frozen)
    geometry = span_geometry(frozen, "L")
    checks = manifest["agreement_checks"]
    failed = sorted(k for k, v in checks.items() if not v["ok"])
    root = geometry["root_chord"]
    blade = geometry["blade"]

    text = []
    add = text.append
    add("# AF-RC1G Wave F / Lane A — the ear finding, made visible")
    add("")
    add("**There is no corrected head in this pack.** Wave E produced "
        "no challenger.")
    add("Nothing here is an \"after\" picture, no board draws a "
        "before/after, and no")
    add("artefact should be read as one. Every comparison is **the "
        "reference against")
    add("the current champion**, whose assembly hash was recomputed "
        "before any board")
    add(f"was drawn and reads `{frozen.geometry_hash}`.")
    add("")
    if failed:
        add(f"> **{len(failed)} SELF-CHECK(S) FAILED: "
            f"{', '.join(failed)}.** Read the numbers with that in "
            f"mind.")
        add("")
    add("**This pack has no aesthetic authority.** It reports and it "
        "shows. Publishing")
    add("it approves nothing; `feline-head-2.0.0` remains an "
        "unapproved WIP, LB-3 stays")
    add("BLOCKED, `commercial_use_cleared` is false, the "
        "protected-character constraint")
    add("is ACTIVE, and Gary is the visual gate.")
    add("")
    add("## What to look at, in order")
    add("")
    add("1. **`root_span_vs_blade_width.png`** — the whole finding. "
        "The span the metric")
    add("   divides by, drawn beside the span the knob scales. If "
        "those read as one")
    add("   span to you, that is the thing to say.")
    add("2. **`ear_spans_closeup.png`** and **`ear_spans_front.png`** "
        "— the two")
    add("   non-restricted views. Check the yellow marks sit on the "
        "painted ear and")
    add("   the cyan on the built one. If an annotation has landed "
        "on an earring")
    add("   rather than an ear, every number resting on it is wrong "
        "and this is where")
    add("   it shows.")
    add("3. **`ear_spans_profile.png`** — the only view that sees a "
        "fore-aft span well,")
    add("   and the one where the reference cannot supply "
        "`ear_root_rear` at all.")
    add("4. **`ear_spans_threequarter.png`** — RESTRICTED_DIAGNOSTIC. "
        "Look, do not weigh.")
    add("5. **`ear_h_over_w_per_view.png`** — the numbers, per view, "
        "pooled nowhere.")
    add("")
    add("`read_me_first.png` carries the same list as a board, for "
        "reading beside the")
    add("others rather than in a browser.")
    add("")
    add("## What the colours mean")
    add("")
    add("| colour | meaning |")
    add("|---|---|")
    add("| **yellow** | the reference — the PRIMARY concept sheet |")
    add("| **cyan** | the champion — `feline-head-2.0.0`, an "
        "unapproved WIP |")
    add("| **magenta** | the ear blade's own broad axis — a THIRD "
        "quantity, and its being mistaken for the second is the "
        "finding |")
    add("| **hatched grey** | UNKNOWN. Not measured, not agreed, and "
        "not an improvement |")
    add("| **amber** | held at a bound, or RESTRICTED_DIAGNOSTIC |")
    add("| green | used **nowhere**. The reference's eyes, tiara "
        "gems, necklace pendant and smoke are all saturated green "
        "and are not separable by hue, so a green mark would sit "
        "invisibly on exactly the pixels you need to check |")
    add("")
    add("A circle marker is a VISIBLE landmark; a square is a "
        "PARTIAL one.")
    add("")
    add("## The distinction the boards exist to show")
    add("")
    add("`ear_h_over_w` does not mean what its name suggests.")
    add("")
    add("```")
    add("numerator     ear_tip.L        -> ear_root_front.L   "
        "the ear's LENGTH")
    add("denominator   ear_root_front.L -> ear_root_rear.L    "
        "the chord across its ROOT")
    add("```")
    add("")
    add("The denominator is the ear **root's** footprint, front to "
        "rear. It is not the")
    add("ear blade's width. In the builder the two are reached by "
        "two different")
    add("mechanisms, and this is a code fact rather than an "
        "inference:")
    add("")
    add("- `feline_head2._insert_ear` cuts the root patch using "
        "`EAR.root_front_z`,")
    add("  `EAR.root_back_z`, `EAR.root_t_lo` and `EAR.root_t_hi`, "
        "and takes the")
    add("  boundary loop of that cut as the rim. **`base_width` and "
        "`mid_width` are")
    add("  named nowhere in that selection.**")
    add("- They first appear in `silhouette(s)`, which sets the "
        "half-width of the")
    add("  LOFTED RINGS. The lowest ear vertex above the root band "
        "sits")
    add(f"  **{root['clearance_to_first_loft_mm']:.2f} mm** clear of "
        f"the highest vertex the root chord is")
    add("  measured on.")
    add("")
    add("`CORRECTION_BOUNDS` wires the target name `ear_h_over_w` to "
        "the knob")
    add("`ears.ear_base_width`, which scales `base_width` and "
        "`mid_width`. Measured on")
    add("the champion's own mesh, on the character's left:")
    add("")
    add("| | world | governed by |")
    add("|---|---|---|")
    add(f"| root chord (the denominator) | "
        f"**{root['world_mm']:.2f} mm**, across "
        f"{root['measured_on_vertices']} mesh vertices | "
        f"`{'`, `'.join(root['governed_by'])}` |")
    add(f"| blade broad extent (what the knob scales) | "
        f"**{blade['broad_axis_mm']:.2f} mm** | "
        f"`{'`, `'.join(blade['governed_by'])}` |")
    add("")
    add("### One correction to the wording, made by measurement")
    add("")
    add("The Wave-F design contract and the Wave-E freeze both "
        "describe the two")
    add("quantities as **perpendicular**. Measured on the mesh they "
        "are not")
    add("orthogonal: the root chord and the blade's broad axis lie")
    add(f"**{geometry['angle_root_chord_to_blade_broad_axis_deg']:.2f}"
        f"°** apart in 3-D, and the chord lies")
    add(f"{geometry['angle_root_chord_to_blade_long_axis_deg']:.2f}° "
        f"from the ear's own long axis. The rim is a loop on a curved")
    add("skull, so its front-to-rear chord runs diagonally rather "
        "than along the")
    add("fore-aft axis — calling the denominator a pure \"fore-aft "
        "footprint\" is itself")
    add("an approximation.")
    add("")
    add("This does not soften the finding; it sharpens it. The two "
        "spans are")
    add("different spans reached by different parameters, which is "
        "the point. But a")
    add("non-zero projection between them is exactly the shape of a "
        "knob that leaks a")
    add("little influence into a metric it does not control, and "
        "\"perpendicular\" would")
    add("predict no leakage at all. **The measured sensitivity is "
        "`rc1g-correction-bridge`'s")
    add("to establish and this lane does not touch it.**")
    add("")
    add("The same ear, asked the two questions:")
    add("")
    add(f"- length / blade broad axis = "
        f"**{geometry['length_over_blade_broad']:.4f}** — the "
        f"anatomy prior's question, and it")
    add("  lands inside the authored band `[1.7, 3.0]` in "
        "`ears.json`")
    add(f"- length / root chord = "
        f"**{geometry['length_over_root_chord']:.4f}** — the "
        f"reference pixels' question")
    add("")
    add("One ear, one name, two answers a factor of "
        f"{geometry['length_over_root_chord'] / geometry['length_over_blade_broad']:.2f} apart.")
    add("")
    add("## The number, per view")
    add("")
    add("No view is averaged with another. The frozen cross-view "
        "record calls")
    add("`ear_h_over_w` **NOT_CROSS_VIEW_COMPARABLE** — two views "
        "measure two different")
    add("projections of one 3-D feature, so their difference is "
        "geometry and not")
    add("disagreement — so there is no consensus band to quote and "
        "none is invented.")
    add("")
    add("| view | side | authority | reference | champion | "
        "champion / reference |")
    add("|---|---|---|---|---|---|")
    for row in rows:
        mark = " *(RESTRICTED)*" if row["restricted"] else ""
        multiple = ("—" if row["candidate_over_reference"] is None
                    else f"**{row['candidate_over_reference']:.2f}×**")
        add(f"| `{row['view']}`{mark} | {row['side']} | "
            f"{row['authority']} | {_fmt(row['reference_ratio'])} | "
            f"{_fmt(row['candidate_ratio'])} | {multiple} |")
    add("")
    for side in ("L", "R"):
        spread = non_restricted_reference_range(rows, side)
        if spread["range"] is None:
            add(f"- `{TARGET_OF_SIDE[side]}`: no non-restricted view "
                f"measures it.")
            continue
        add(f"- `{TARGET_OF_SIDE[side]}`: the non-restricted views "
            f"span **{spread['range'][0]:.6f}** to "
            f"**{spread['range'][1]:.6f}**. That is a RANGE, not a "
            f"consensus band and not a midpoint.")
    add("")
    add("### Which of the two spans carries the disagreement")
    add("")
    add("Both spans differ. They do not differ by remotely the same "
        "amount, and the")
    add("ratio between the two multiples is the whole finding "
        "expressed as one number.")
    add("")
    add("| view | side | ear length ref / champ | × | root chord ref "
        "/ champ | × |")
    add("|---|---|---|---|---|---|")
    for row in rows:
        if row["reference_ratio"] is None \
                and row["candidate_ratio"] is None:
            continue

        def multiple(reference, candidate):
            if reference is None or candidate is None or not reference:
                return "—"
            return f"**{candidate / reference:.2f}×**"

        add(f"| `{row['view']}` | {row['side']} | "
            f"{_fmt(row['reference_numerator'])} / "
            f"{_fmt(row['candidate_numerator'])} | "
            f"{multiple(row['reference_numerator'], row['candidate_numerator'])} | "
            f"{_fmt(row['reference_denominator'])} / "
            f"{_fmt(row['candidate_denominator'])} | "
            f"{multiple(row['reference_denominator'], row['candidate_denominator'])} |")
    add("")
    add("The ear LENGTH is in the same neighbourhood in every view "
        "that measures it —")
    add("longer than the painted ear in the two frontal views, "
        "slightly shorter in the")
    add("two turned ones. The ROOT CHORD is a fifth to a third of "
        "the reference's in")
    add("every single one. **The denominator carries the finding**, "
        "and")
    add("the denominator is the span the wired knob does not reach.")
    add("")
    add("Lengths are isotropic image lengths in units of one crop "
        "height, which is the")
    add("space `pixel_targets` measured its ratios in. They are "
        "comparable **within** a")
    add("view and not across views.")
    add("")
    add("## Wave E's 9.4732 is not reproduced here, and that is "
        "reported rather than hidden")
    add("")
    add("Wave E recorded a single champion figure of **9.4732**. "
        "Re-derived from the")
    add("committed artefacts, per view, on the character's left, "
        "this lane measures:")
    add("")
    for row in rows:
        if row["side"] != "L" or row["candidate_ratio"] is None:
            continue
        mark = " (RESTRICTED)" if row["restricted"] else ""
        add(f"- `{row['view']}`{mark}: "
            f"**{row['candidate_ratio']:.4f}**")
    add("")
    add("The finding reproduces — the champion's ratio is several "
        "times the reference's")
    add("in every view that can measure it, and the disagreement is "
        "in the root chord")
    add("rather than the ear length. The exact digit does not. Wave "
        "E's artefacts are")
    add("gitignored, so the code path that produced 9.4732 is not in "
        "the tree and this")
    add("lane cannot check it. Two things follow, and both are for "
        "the Lead:")
    add("")
    add("1. A single figure for a quantity the frozen data calls "
        "NOT_CROSS_VIEW_COMPARABLE")
    add("   is a pooled number whichever way it was obtained. This "
        "pack reports per view.")
    add("2. The \"band of 2.094005–2.346395\" quoted in the brief is "
        "the **range spanned by**")
    add("   **the two non-restricted views**, not a consensus band. "
        "The frozen record")
    add("   carries no consensus value for this quantity at all. "
        "Reported as a range here.")
    add("")
    add("## The one thing worth your eye most")
    add("")
    add("The champion side of this ratio is two fixed mesh points and "
        "a projected")
    add("extremum. The **reference** side is not that solid, and the "
        "boards say so on")
    add("every panel:")
    add("")
    add("| landmark | visibility | confidence |")
    add("|---|---|---|")
    for view in VIEW_ORDER:
        for side in ("L", "R"):
            spans = reference_spans(frozen, view, side)
            for stem in ("ear_tip", "ear_root_front", "ear_root_rear"):
                meta = spans["meta"].get(f"{stem}.{side}", {})
                add(f"| `{stem}.{side}` @ `{view.value}` | "
                    f"{meta.get('visibility')} | "
                    f"{meta.get('confidence')} |")
    add("")
    add("**Only `ear_tip` is MEASURED.** Both landmarks the "
        "denominator rests on are")
    add("ESTIMATED, and `ear_root_rear` is PARTIAL in every view that "
        "carries it at all —")
    add("its own note in the landmark record says *the hoops cross "
        "the base*. The gold")
    add("ear hoops are listed as an occluder of this exact region in "
        "every view of the")
    add("frozen registry.")
    add("")
    add("So the question to bring to the magnified crops is a "
        "specific one: **have the")
    add("square markers landed on an ear root, or on an earring?** If "
        "they have landed")
    add("on the jewellery, the size of this finding moves with them. "
        "The finding's")
    add("direction would survive — the champion's root chord is "
        "0.20× to 0.32× the")
    add("reference's, which no plausible annotation slip closes — but "
        "its magnitude is")
    add("only as good as two ESTIMATED points, and this lane will not "
        "claim otherwise.")
    add("")
    add("Re-annotating them is `rc1g-reference-landmarks`' file and "
        "not this lane's.")
    add("")
    add("## Views, authority, and what cannot be measured")
    add("")
    add("Every camera is the ACCEPTED "
        "`factory/rc1g/data/pose_cameras.json` via")
    add("`posecamera.py`. `reference_cameras.json` was REJECTED by "
        "Gary's Wave-B visual")
    add("gate for geometry-driving use and is **not loaded on any "
        "code path here** — not")
    add("even for a side-by-side.")
    add("")
    add("`sheet_three_quarter` is RESTRICTED_DIAGNOSTIC in every "
        "region: its yaw is")
    add("**+80.000° AT_BOUND** against a free-anchor optimum of "
        "**−24.35°**, so the prior")
    add("is holding it rather than the evidence. Its board carries "
        "an amber restriction")
    add("strip, it enters no band, breaks no tie, and carries zero "
        "weight.")
    add("")
    add("`sheet_profile` measures **no** `ear_h_over_w` on either "
        "side: the reference has")
    add("no `ear_root_rear` coordinate there — a stack of gold ear "
        "hoops covers the ear")
    add("and cheek. The champion's own root chord **is** drawn in "
        "that view, because the")
    add("mesh points project regardless, and it is labelled as "
        "candidate geometry with")
    add("no reference to be scored against. That is deliberate: "
        "profile is the view")
    add("where a fore-aft span reads best, and showing the span with "
        "no number beside")
    add("it is more honest than showing a number with no span.")
    add("")
    add("## Checks this pack ran on itself")
    add("")
    add("Every number drawn here is either re-derived and then "
        "asserted equal to the")
    add("frozen artefact, or recomputed outright. A board that "
        "disagreed with the data")
    add("it illustrates is a hard failure, not a pretty lie.")
    add("")
    for name, entry in sorted(checks.items()):
        add(f"- **{'PASS' if entry['ok'] else 'FAIL'}** `{name}` — "
            f"{entry['what']}")
    add("")
    add("## Digests")
    add("")
    add("| artefact | sha256 |")
    add("|---|---|")
    for name, digest in sorted(frozen.digests.items()):
        add(f"| {name} | `{digest}` |")
    add("")
    add("| board | sha256 |")
    add("|---|---|")
    for name, digest in sorted(manifest["artefacts"].items()):
        add(f"| `{name}` | `{digest}` |")
    add("")
    add("## What this pack does not do")
    add("")
    add("- It proposes **no correction** and moves **no geometry**. "
        "`canonical_write` is")
    add("  false and both canonical region sets are untouched.")
    add("- It does **not** measure the ear knob's sensitivity. That "
        "belongs to")
    add("  `rc1g-correction-bridge`, which is running concurrently, "
        "and duplicating it")
    add("  here would produce a second number to disagree with.")
    add("- It does **not** re-freeze, re-key or fix "
        "`PRIOR_LINKS[\"ear_h_over_w\"]`, which")
    add("  records COMPARABLE. That is a Lead decision resting on a "
        "frozen gate artefact.")
    add("- It records **no visual approval**. It cannot. Gary is the "
        "visual gate.")
    add("")
    path = out / "REVIEW.md"
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    return path


def _left_side_summary(rows: list) -> str:
    """The champion's left-side per-view values, as prose, generated
    rather than typed — a hand-copied number is a number that drifts."""
    parts = []
    for row in rows:
        if row["side"] != "L":
            continue
        mark = ", RESTRICTED" if row["restricted"] else ""
        value = ("UNKNOWN" if row["candidate_ratio"] is None
                 else f"{row['candidate_ratio']:.4f}")
        parts.append(f"{value} ({row['view']}{mark})")
    return "; ".join(parts)


def build_pack(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    frozen = Frozen()
    checks = agreement_checks(frozen)
    renders = load_renders(out)

    artefacts = {}
    paths = [board_read_me_first(frozen, out, checks, renders)]
    for view in VIEW_ORDER:
        paths.append(board_ear_spans(frozen, view, out, renders))
    paths.append(board_root_span_vs_blade_width(frozen, out, renders))
    paths.append(board_per_view(frozen, out))
    for path in paths:
        artefacts[path.name] = file_digest(path)

    rows = per_view_table(frozen)
    manifest = {
        "schema_version": "af-review-0.1.0",
        "ear_evidence_version": EAR_EVIDENCE_VERSION,
        "task_id": "rc1g-ear-evidence",
        "wave": "AF-RC1G Wave F, Lane A",
        "role": "render-review",
        "generated_by": f"python {platform.python_version()}",
        "candidate": refcamera.CANDIDATE,
        "candidate_note":
            "the CURRENT CHAMPION and an unapproved WIP. THERE IS NO "
            "CORRECTED HEAD: Wave E produced no challenger, so no "
            "board here is an 'after' and none draws a before/after.",
        "canonical_write": False,
        "geometry_hash": frozen.geometry_hash,
        "geometry_hash_expected": CHAMPION_GEOMETRY_HASH,
        "geometry_unchanged":
            frozen.geometry_hash == CHAMPION_GEOMETRY_HASH,
        "camera_source":
            "factory/rc1g/data/pose_cameras.json (ACCEPTED). "
            "reference_cameras.json is REJECTED for geometry-driving "
            "use and is not loaded on any code path in this lane.",
        "input_digests": frozen.digests,
        "artefacts": artefacts,
        "agreement_checks": checks,
        "all_checks_passed": all(c["ok"] for c in checks.values()),
        "per_view": rows,
        "non_restricted_reference_range": {
            side: non_restricted_reference_range(rows, side)
            for side in ("L", "R")},
        "span_geometry": span_geometry(frozen, "L"),
        "renders": (load_render_meta(out) or
                    "no shaded render in this pack; the boards fall "
                    "back to the analytic silhouette and say so"),
        "pooling":
            "NONE. No pooled IoU, no pooled landmark error, no "
            "headline convergence number. ear_h_over_w is "
            "NOT_CROSS_VIEW_COMPARABLE in the frozen cross-view "
            "record, so no consensus band exists and none is "
            "invented.",
        "restricted_views": {
            "sheet_three_quarter":
                "RESTRICTED_DIAGNOSTIC in every region. Yaw +80.000 "
                "deg AT_BOUND against a free anchor optimum of "
                "-24.35 deg. Reported in full, authoritative over "
                "nothing, zero consensus weight."},
        "rights": {
            "mode": "OWNED_ORIGINAL",
            "exact_reproduction": False,
            "commercial_use_cleared": False,
            "originality_constraint": "ACTIVE",
            "excluded_from_design_target":
                "the graffiti image 9eac8bff... is not an input on "
                "any code path in this lane",
            "note": "no similarity score here overrides an "
                    "originality constraint",
        },
        "aesthetic_authority": "NONE. Publishing this approves "
                               "nothing; Gary is the visual gate.",
        "assumptions": [
            "The candidate's ear_h_over_w is measured with the "
            "SUPPLEMENTARY definition's own method: an isotropic "
            "EUCLIDEAN span between landmark positions, in units of "
            "one crop height. The camera fit frame measures in crop "
            "WIDTH units, but both frames are isotropic and differ "
            "by a single uniform scale, so a RATIO of two spans is "
            "identical in either. Verified by reproducing every "
            "frozen reference value exactly.",
            "ear_root_front / ear_root_rear are projected for the "
            "champion in EVERY view, including views where the "
            "reference has no coordinate. Those are STATIC pairings "
            "-- fixed mesh points -- so the projection is defined "
            "regardless. Where the reference cannot supply a "
            "counterpart, the champion's span is DRAWN and PRINTED "
            "but explicitly NOT SCORED, and no reference value is "
            "invented for it.",
            "ear_tip is an EXTREMUM pairing and is taken only where "
            "the reference lane recorded one, exactly as "
            "measure_morphology does. It is left UNKNOWN elsewhere "
            "rather than re-implementing the extremum rule against "
            "no counterpart.",
            "The shaded renders are used in the boards only because "
            "each agreed with the analytic projection the metric "
            "scored at IoU >= 0.97; the worst was 0.9952. Below that "
            "threshold the boards fall back to the analytic "
            "silhouette and say so on the picture.",
        ],
        "findings_for_the_lead": [
            {
                "id": "A1",
                "severity": "REPORT",
                "summary":
                    "Wave E's headline 9.4732 is not reproducible "
                    "from the committed artefacts.",
                "detail":
                    "Re-derived per view from reference_landmarks."
                    "json, pose_cameras.json and the champion mesh, "
                    "the character's-left ear_h_over_w reads "
                    + _left_side_summary(rows) +
                    ". None is 9.4732 and no "
                    "combination of them was constructed to be. Wave "
                    "E's own artefacts are gitignored so its code "
                    "path is not in the tree and this lane cannot "
                    "check it. THE FINDING REPRODUCES AND ITS "
                    "DIRECTION AND ORDER OF MAGNITUDE ARE NOT IN "
                    "DOUBT; the exact digit is.",
            },
            {
                "id": "A2",
                "severity": "REPORT",
                "summary":
                    "The 'reference band of 2.094005-2.346395' is a "
                    "per-view RANGE, not a consensus band.",
                "detail":
                    "The frozen cross_view record classifies "
                    "ear_h_over_w as NOT_CROSS_VIEW_COMPARABLE with "
                    "value null: two views measure two projections "
                    "of one 3-D feature. The two numbers quoted in "
                    "the brief are simply sheet_closeup and "
                    "sheet_front read separately. This lane reports "
                    "them as the range they are and never as a band.",
            },
            {
                "id": "A3",
                "severity": "REPORT",
                "summary":
                    "'Perpendicular' is the right intuition and the "
                    "wrong number.",
                "detail":
                    "The design contract and the Wave-E freeze both "
                    "describe the root chord and the blade width as "
                    "perpendicular. Measured on the champion's own "
                    "mesh they lie 48.85 deg apart in 3-D (77.20 deg "
                    "from the ear's long axis). They remain "
                    "different spans reached by different authored "
                    "parameters, which is the finding; but a "
                    "non-zero projection between them is exactly the "
                    "shape of a knob that leaks influence, whereas "
                    "'perpendicular' predicts no leakage at all. The "
                    "measured sensitivity belongs to "
                    "rc1g-correction-bridge and this lane did not "
                    "touch it.",
            },
            {
                "id": "A4",
                "severity": "WATCH",
                "summary":
                    "The reference denominator rests entirely on two "
                    "ESTIMATED landmarks, one of them PARTIAL behind "
                    "the ear hoops.",
                "detail":
                    "Across every view, ear_tip is the only ear "
                    "landmark with confidence MEASURED. Both "
                    "ear_root_front and ear_root_rear are ESTIMATED, "
                    "and ear_root_rear is PARTIAL wherever it exists "
                    "at all, its own record noting that the hoops "
                    "cross the base. The magnified crops in every "
                    "per-view board exist so Gary can judge whether "
                    "those points sit on an ear root or on an "
                    "earring. The finding's DIRECTION survives "
                    "either way -- the champion's root chord is "
                    "0.20x to 0.32x the reference's -- but its "
                    "magnitude is only as good as two ESTIMATED "
                    "points. Re-annotating them belongs to "
                    "rc1g-reference-landmarks.",
            },
        ],
        "deliberately_not_done": [
            "No geometry was moved and no correction was proposed. "
            "canonical_write is false; both canonical region sets "
            "are byte-identical and the assembly hash was recomputed "
            "and verified rather than asserted.",
            "No challenger was rendered and no before/after was "
            "drawn. Wave E produced no challenger, so there is no "
            "'after' and inventing a picture of one would be the "
            "single most misleading thing this pack could do.",
            "The ear knob's sensitivity was NOT measured. That is "
            "rc1g-correction-bridge's deliverable, running "
            "concurrently; duplicating it here would produce a "
            "second number for the Lead to reconcile.",
            "PRIOR_LINKS['ear_h_over_w'] = COMPARABLE was NOT "
            "changed, re-keyed or re-frozen. pixel_targets.json is a "
            "frozen gate artefact and re-freezing it is a Lead "
            "decision.",
            "No aesthetic approval was recorded and no visual gate "
            "was marked passed. Gary is the visual gate.",
            "reference_cameras.json was not loaded on any code path, "
            "not even for the labelled side-by-side the brief "
            "permits: the rejected pose is already carried inside "
            "the accepted file's own old_vs_new block as provenance, "
            "and loading the rejected instrument to make the same "
            "point twice is a risk with no reader benefit.",
            "Nothing was pooled: no cross-view mean, no pooled IoU, "
            "no headline convergence number.",
        ],
    }
    review = write_review(frozen, out, manifest)
    manifest["artefacts"][review.name] = file_digest(review)
    return manifest


def load_render_meta(out: Path):
    path = out / "renders" / "render_meta.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    parser = argparse.ArgumentParser(
        description="AF-RC1G Wave F Lane A — the ear evidence pack")
    parser.add_argument("--stage", choices=("render", "boards"),
                        default="boards")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    out = Path(args.out).resolve()
    if args.stage == "render":
        if bpy is None:
            raise EarEvidenceError(
                "the render stage needs bpy; run it under the pinned "
                "Blender from config/factory.toml")
        meta = render_stage(out)
        print(f"renders written; worst alpha-vs-projection IoU "
              f"{meta['min_iou_vs_analytic']:.4f}")
        return
    manifest = build_pack(out)
    (out / "result.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8")
    print(f"pack written to {out}")
    print(f"geometry hash {manifest['geometry_hash']} "
          f"({'unchanged' if manifest['geometry_unchanged'] else 'MOVED'})")
    for name, entry in sorted(manifest["agreement_checks"].items()):
        print(f"  {'ok    ' if entry['ok'] else 'FAILED'} {name}")
    if not manifest["all_checks_passed"]:
        raise EarEvidenceError(
            "a self-check failed; the pack is written so the failure "
            "is visible, and it is reported rather than swallowed")


if __name__ == "__main__":
    main()
