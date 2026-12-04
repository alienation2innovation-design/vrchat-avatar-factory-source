"""AF-C1 LANE E — the textured review path, beside the flat one.

Every board this project has produced rasterises plain verts and faces
through Workbench. That was right while the generator produced shape
only. It is wrong now: a hosted provider is being paid partly for
MATERIAL QUALITY, and judging a textured PBR asset by its grey
silhouette throws away most of what was bought.

So this module adds a textured path. It does not replace the flat one
and it does not refit the accepted cameras.

WHAT IS REUSED RATHER THAN REBUILT

`afgen_candidate_render` (AR) and `afgen_review_board` (ARB) are frozen,
forbidden and hash-bound inputs to this lane. They already own:

* `AR.read_glb` — a Blender-free glTF-2.0 reader that applies the same
  +Y-up to +Z-up conversion Blender's own importer applies;
* `AR.framing_report` — `fits_in_frame` and the in-frame fraction;
* `ARB.guard_write` / `write_json` / `write_png` — the namespace jail;
* `ARB.pixel_digest` — identity over DECODED pixels;
* `ARB.camera_from_bounds` / `camera_plane_bounds` / `fit_verts` — the
  REVIEW-FIT camera derivation, already labelled NOT ACCEPTED;
* `ARB.render_shots` — the frozen Workbench renderer, which is what
  produces this lane's FLAT COMPANION. The flat picture on a board of
  mine is the project's existing flat picture, not a second
  implementation of it.

Everything imported here is imported. Nothing frozen is forked.

WHY THIS LANE COMPOSES ITS OWN HEADER

`ARB.header_lines` prints, unconditionally:

    NOTHING BEAUTIFIED - FLAT GREY WORKBENCH, NO MATERIALS, NO
    LIGHTING DESIGN, NO RETOUCHING.

That is true of the board it was written for and FALSE of a textured
EEVEE board. Shipping a textured picture under that banner would be a
board that lies about itself, so this module writes its own header,
carrying the same standing disclaimers plus the engine, the named
lighting rig and the resolved colour management. This is not a defect
in the frozen module — it is correct for what it renders — and it is
recorded here so nobody later "fixes" it by reusing the wrong header.

THE TWO TRAPS THIS LANE WAS TOLD ABOUT, AND WHAT WAS DONE ABOUT THEM

1. A PNG FILE HASH IS NOT PICTURE IDENTITY. Every identity and drift
   claim below goes through `ARB.pixel_digest` over the decoded array.
   `file_sha256` is recorded too, as provenance, and is never compared
   to answer "is this the same picture".
2. BLENDER RESOLVES RELATIVE RENDER PATHS AGAINST A `.blend` THAT DOES
   NOT EXIST. Every path handed to the child is absolute, asserted
   absolute at the seam, and `ortho_scale` sizes the LARGER pixel
   dimension — which is why `sensor_fit = "HORIZONTAL"` is copied from
   the frozen recipe verbatim rather than left at AUTO.

WHAT IS NOT DETERMINISTIC HERE, STATED UP FRONT

EEVEE renders on the GPU. Two runs on THIS machine are measured to
produce the same pixels (`pixel_digest`), and that is the claim this
module makes. Whether the same pixels come off a different GPU or
driver is UNKNOWN and is recorded as UNKNOWN. The flat Workbench
companion inherits whatever determinism the frozen path already has.
Nothing downstream of a render may treat an EEVEE `pixel_digest` as a
cross-machine freeze.

WHAT THIS MODULE MAY NOT DO

Route a candidate through `feline_head2` or any procedural carrier —
that route is RETIRED because N4 measured that it destroys identity.
Retopologise, decimate, remesh, smooth, weld or repair anything before
Gary sees it: the mesh is imported, placed by a rigid recorded matrix,
and rendered as itself. `no_mutation_evidence()` is the
machine-checkable form of that instruction. And it writes no verdict:
`visual_pass` is PENDING, always. Gary is the visual gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
_AUTHORING = str(Path(__file__).resolve().parent)
for _path in (str(REPO_ROOT), _AUTHORING):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import afgen_candidate_render as AR             # noqa: E402
import afgen_review_board as ARB                # noqa: E402

TEXTURED_RENDER_VERSION = "afgen-textured-render-0.1.0"
TASK_ID = "afgen-c1-review"
OUTPUT_NAMESPACE = REPO_ROOT / "builds" / "_agents" / TASK_ID

#: The frozen names this lane borrows. Named so an audit can count
#: them, exactly as the frozen modules name theirs.
BORROWED_PRIVATE_NAMES = (
    "afgen_candidate_render._draw_text",
    "afgen_candidate_render._to_rgb",
    "afgen_candidate_render._row",
    "afgen_candidate_render._blender_exe",
    "afgen_review_board._blank",
)

REUSED_PUBLIC_NAMES = (
    "afgen_candidate_render.read_glb",
    "afgen_candidate_render.inspect_mesh",
    "afgen_candidate_render.framing_report",
    "afgen_candidate_render.blender_available",
    "afgen_review_board.guard_write",
    "afgen_review_board.write_json",
    "afgen_review_board.write_png",
    "afgen_review_board.pixel_digest",
    "afgen_review_board.png_pixel_digest",
    "afgen_review_board.camera_plane_bounds",
    "afgen_review_board.camera_from_bounds",
    "afgen_review_board.fit_verts",
    "afgen_review_board.view_frame",
    "afgen_review_board.accepted_camera_records",
    "afgen_review_board.framing_under",
    "afgen_review_board.framing_card_line",
    "afgen_review_board.card_panel",
    "afgen_review_board.banner",
    "afgen_review_board.stack",
    "afgen_review_board.wrap_blocks",
    "afgen_review_board.wrap_card_lines",
    "afgen_review_board.render_shots",
)


class TexturedRenderRefused(RuntimeError):
    """The textured path refused rather than produced a misleading
    picture."""


# =====================================================================
# 1. The rig — fixed, named, and recorded
# =====================================================================
#
# Named and versioned, because "neutral lighting" is not a fact a
# reader can check and `AFGEN_STUDIO_THREE_POINT_1.0.0` is. Sun lamps
# carry a DIRECTION and no position, so the rig is independent of
# subject scale and of where the camera ended up: the same rig lights a
# head and a full figure identically. Nothing here is fitted per
# candidate, and there is no auto-exposure anywhere in the path.

LIGHTING_RIG_ID = "AFGEN_STUDIO_THREE_POINT_1.0.0"

LIGHTING_RIGS = {
    LIGHTING_RIG_ID: {
        "rig_id": LIGHTING_RIG_ID,
        "kind": "THREE_POINT_SUN",
        "hdri": None,
        "hdri_note": "no HDRI, by design: an environment image is a "
                     "second uncontrolled input and its licence would "
                     "have to be cleared before a board could ship",
        "auto_exposure": False,
        "world": {"colour": [0.05, 0.05, 0.06], "strength": 0.30,
                  "note": "a dim neutral world so an unlit side is "
                          "readable rather than black; it is NOT the "
                          "background, because film_transparent=True "
                          "keeps the background empty"},
        "lamps": [
            {"name": "KEY", "type": "SUN", "energy": 3.0,
             "angle_deg": 2.0, "colour": [1.0, 0.98, 0.95],
             "direction": [-0.45, 0.72, -0.53]},
            {"name": "FILL", "type": "SUN", "energy": 1.1,
             "angle_deg": 15.0, "colour": [0.92, 0.95, 1.0],
             "direction": [0.65, 0.60, -0.47]},
            {"name": "RIM", "type": "SUN", "energy": 2.2,
             "angle_deg": 4.0, "colour": [1.0, 1.0, 1.0],
             "direction": [0.10, -0.86, -0.50]},
        ],
        "directions_are":
            "unit-ish world vectors pointing FROM the lamp TOWARD the "
            "subject, in the project's world frame: +X = CHARACTER "
            "LEFT, -Y = the direction the character FACES, +Z = up. "
            "The KEY therefore comes from the character's RIGHT and "
            "slightly in front; the RIM comes from behind.",
        "fixed_for_every_candidate": True,
    },
}

#: Requested colour management. The CHILD records what Blender actually
#: resolved; these are a request, not a claim. `--factory-startup` can
#: hand back a Blender whose view-transform enum holds only NONE, and a
#: board that asserted "Filmic" while the process rendered something
#: else would be worse than one that admits what it got.
COLOUR_MANAGEMENT_REQUEST = {
    "view_transform": "Standard",
    "look": "None",
    "exposure": 0.0,
    "gamma": 1.0,
    "why_standard":
        "Standard is the identity display transform. Filmic and AgX "
        "roll off highlights and desaturate, which changes what 'the "
        "colours look right' means; a review board that is judging "
        "material quality must not apply a look Gary did not ask for. "
        "A board that does not SAY which transform it used is not "
        "evidence, so the resolved value is recorded beside the "
        "requested one and a mismatch is reported, never smoothed.",
}

#: EEVEE settings pinned for repeatability. Raytracing off: it adds a
#: stochastic screen-trace whose result depends on the GPU, and this
#: board's job is to show materials, not to be a lighting showcase.
EEVEE_SETTINGS = {
    "engine": "BLENDER_EEVEE_NEXT",
    "taa_render_samples": 64,
    "use_raytracing": False,
    "use_shadows": True,
    "use_motion_blur": False,
    "film_transparent": True,
    "colour_mode": "RGBA",
    "render_aa_note":
        "film_transparent=True and RGBA, so the silhouette is still "
        "readable from ALPHA. That matters because the Workbench "
        "background is a vertical GRADIENT and luma thresholding "
        "cannot cut a silhouette out of it -- the same is true of any "
        "lit background, so ALPHA remains the only exact source.",
}

#: The material used when a source carries NO material at all. This is
#: not a substituted map: no base-colour, roughness or normal TEXTURE
#: is invented. It is a stated flat PBR value, recorded as a fallback,
#: so an untextured candidate renders as an untextured candidate.
NEUTRAL_PBR_FALLBACK = {
    "fallback_id": "AFGEN_NEUTRAL_PBR_1.0.0",
    "base_color": [0.62, 0.62, 0.62, 1.0],
    "metallic": 0.0,
    "roughness": 0.55,
    "is_a_substituted_map": False,
    "note": "a flat value, never a generated texture. A missing map is "
            "RECORDED as missing; it is never filled in with something "
            "invented, because a board that invents a texture is "
            "showing Gary material quality nobody paid for.",
}

#: glTF PBR map slots, in the order they are reported.
PBR_MAP_SLOTS = ("base_color", "metallic_roughness", "normal",
                 "occlusion", "emissive")


# =====================================================================
# 2. Views — four accepted, plus a DERIVED back
# =====================================================================
#
# `pose_cameras.json` holds four views and no back view. The back is
# wanted here because LIVE-1 conditions on a real rear reference and
# "did the generator use it" is a question a board should be able to
# answer. So the back camera is DERIVED — the accepted FRONT camera's
# pitch and roll, yaw turned through 180 degrees — and it is labelled
# REVIEW-FIT, NOT ACCEPTED, in the pixels and in the JSON. Deriving a
# new camera is not refitting an accepted one: `pose_cameras.json` is
# read and never written, and `ARB.guard_write` refuses to write it.

BACK_VIEW = "sheet_back"
ACCEPTED_VIEWS = ("sheet_front", "sheet_closeup", "sheet_profile",
                  "sheet_three_quarter")
TEXTURED_VIEW_ORDER = ("sheet_front", "sheet_closeup", "sheet_profile",
                       "sheet_three_quarter", BACK_VIEW)

#: Output stem per view, as the manifest's required_outputs name them.
VIEW_OUTPUT_STEM = {
    "sheet_front": "textured_front",
    "sheet_closeup": "textured_closeup",
    "sheet_profile": "textured_profile",
    "sheet_three_quarter": "textured_three_quarter",
    BACK_VIEW: "textured_back",
}

#: Which framing rule each view applies. A full figure is framed as a
#: whole-body fit; CLOSEUP is the head subset. Stated per view here and
#: repeated IN each panel, because the N2 defect was a number that sat
#: in a JSON file while the picture cropped the candidate.
VIEW_FIT_REGION = {
    "sheet_front": ARB.FIT_WHOLE_MESH,
    "sheet_closeup": ARB.FIT_HEAD_SUBSET,
    "sheet_profile": ARB.FIT_WHOLE_MESH,
    "sheet_three_quarter": ARB.FIT_WHOLE_MESH,
    BACK_VIEW: ARB.FIT_WHOLE_MESH,
}

DERIVED_BACK_LABEL = ("DERIVED BACK - YAW +180 FROM THE ACCEPTED "
                      "FRONT - NOT AN ACCEPTED METRIC CAMERA")


def derived_back_record(accepted_front: dict) -> dict:
    """An accepted-SHAPED record for the back, marked DERIVED.

    Everything but yaw comes from the accepted front camera untouched.
    The result is deliberately NOT flagged `is_accepted_camera`, and it
    carries the front camera's digest under `derived_from` so a reader
    can see exactly what it was built out of.
    """
    from factory.rc1.camera import camera_digest

    cam = dict(accepted_front["camera"])
    cam["yaw_deg"] = float(cam["yaw_deg"]) + 180.0
    frame = dict(accepted_front["frame"])
    frame["view"] = BACK_VIEW
    return {
        "camera": cam,
        "camera_digest": camera_digest(cam),
        "frame": frame,
        "provenance": ARB.BAND_PER_CANDIDATE,
        "provenance_note": ARB.CAMERA_PROVENANCE[ARB.BAND_PER_CANDIDATE],
        "is_accepted_camera": False,
        "may_be_promoted": False,
        "derived_from": {
            "view": "sheet_front",
            "accepted_camera_digest": accepted_front["camera_digest"],
            "rule": "yaw_deg + 180.0; pitch, roll, target, "
                    "subject_scale and frame unchanged",
            "why": "pose_cameras.json holds no back view and this lane "
                   "may not fit one. A derived camera is honest as "
                   "long as it never claims to be accepted.",
        },
        "labels": [(ARB._AMBER, DERIVED_BACK_LABEL)],
    }


def camera_records(root: Path | None = None) -> dict:
    """The five view records: four ACCEPTED, read, plus the derived
    back."""
    accepted = ARB.accepted_camera_records(root)
    missing = [view for view in ACCEPTED_VIEWS if view not in accepted]
    if missing:
        raise TexturedRenderRefused(
            f"the accepted camera set is missing {missing}; this lane "
            f"reads pose_cameras.json and may not fit a replacement")
    records = {view: accepted[view] for view in ACCEPTED_VIEWS}
    records[BACK_VIEW] = derived_back_record(accepted["sheet_front"])
    return records


# =====================================================================
# 3. Placement — rigid, explicit, recorded. Never a fit.
# =====================================================================
#
# The flat path reaches world space through `AR.normalize`, which
# resolves a mesh's own axes from protrusion and cap evidence and
# REFUSES when the evidence does not decide. That is the right rule for
# a measurement lane. It is the wrong rule here: this lane's job is to
# show Gary a picture, and an axis resolver declining to vote is not a
# reason nobody gets to look. So placement is an argument — an explicit
# rigid matrix the caller states and this module records — and
# `AR.normalize` is never called on the render path.
#
# Rigid means rigid: a rotation with det = +1 and a translation, no
# scale and no shear. A scale would be "squeezing it to fit", which
# this project has refused since wave C, and a negative determinant
# would mirror the character silently.

PLACEMENT_TOLERANCE = 1e-9


def rotation_x(degrees: float) -> np.ndarray:
    """A 4x4 rotation about world +X."""
    angle = math.radians(float(degrees))
    cos, sin = math.cos(angle), math.sin(angle)
    matrix = np.eye(4, dtype=np.float64)
    matrix[1, 1], matrix[1, 2] = cos, -sin
    matrix[2, 1], matrix[2, 2] = sin, cos
    return matrix


def translation(offset) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 3] = np.asarray(offset, dtype=np.float64)
    return matrix


def assert_rigid(matrix) -> np.ndarray:
    """Refuse anything that is not a rotation plus a translation."""
    array = np.asarray(matrix, dtype=np.float64)
    if array.shape != (4, 4):
        raise TexturedRenderRefused(
            f"a placement is a 4x4 matrix, got {array.shape}")
    if not np.isfinite(array).all():
        raise TexturedRenderRefused(
            "a placement matrix carries a non-finite entry")
    linear = array[:3, :3]
    identity = linear @ linear.T
    if not np.allclose(identity, np.eye(3), atol=1e-9):
        raise TexturedRenderRefused(
            "the placement's linear part is not orthonormal: it "
            "scales, shears or both. A candidate is placed by a stated "
            "datum and is NEVER squeezed to fit -- overflow is "
            "reported, not fixed.")
    determinant = float(np.linalg.det(linear))
    if determinant <= 0.0:
        raise TexturedRenderRefused(
            f"the placement determinant is {determinant:.6f}; a "
            f"negative determinant MIRRORS the character and is silent "
            f"unless somebody looks")
    if abs(determinant - 1.0) > 1e-9:
        raise TexturedRenderRefused(
            f"the placement determinant is {determinant!r}, not 1.0")
    if not np.allclose(array[3], [0.0, 0.0, 0.0, 1.0], atol=1e-12):
        raise TexturedRenderRefused(
            "the placement's bottom row is not [0, 0, 0, 1]; that is a "
            "projective transform, not a placement")
    return array


def place(verts, matrix) -> np.ndarray:
    """Apply a rigid placement. Positions move; nothing else changes."""
    array = assert_rigid(matrix)
    points = np.asarray(verts, dtype=np.float64)
    return (points @ array[:3, :3].T) + array[:3, 3]


def datum_placement(verts, *, rotation=None, anchor_z: float | None = None,
                    centre_xy=(0.0, None)) -> dict:
    """A rigid placement that puts a mesh at a STATED datum.

    `rotation` is applied first; then the rotated mesh is translated so
    its bounding box lands where the caller says. Nothing is scaled, so
    a candidate that is genuinely bigger than the accepted frame still
    overflows it and `fits_in_frame` still says so.
    """
    rot = np.eye(4) if rotation is None else assert_rigid(rotation)
    rotated = place(verts, rot)
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    centre = 0.5 * (low + high)
    offset = np.zeros(3, dtype=np.float64)
    if centre_xy[0] is not None:
        offset[0] = float(centre_xy[0]) - centre[0]
    if centre_xy[1] is not None:
        offset[1] = float(centre_xy[1]) - centre[1]
    if anchor_z is not None:
        offset[2] = float(anchor_z) - low[2]
    matrix = translation(offset) @ rot
    return {
        "matrix": [[float(c) for c in row] for row in matrix],
        "rule": "rotate, then translate a STATED bbox anchor to a "
                "STATED datum. No scale, ever.",
        "rotation_applied": rot.tolist() != np.eye(4).tolist(),
        "bbox_before_translation": {
            "min": [float(c) for c in low],
            "max": [float(c) for c in high]},
        "anchor_z": None if anchor_z is None else float(anchor_z),
        "centre_xy": [None if c is None else float(c) for c in centre_xy],
    }


# =====================================================================
# 4. Fingerprints — "do not retopologise it before I see it", checked
# =====================================================================


def geometry_fingerprint(verts, faces) -> str:
    """Order-SENSITIVE hash of exactly these verts and these faces.

    Used to prove a source file did not change across a render, where
    order is under our control and any difference at all is a
    difference.
    """
    digest = hashlib.sha256()
    points = np.ascontiguousarray(
        np.asarray(verts, dtype=np.float64).round(9))
    triangles = np.ascontiguousarray(np.asarray(faces, dtype=np.int64))
    digest.update(f"v{points.shape}|f{triangles.shape}|".encode("ascii"))
    digest.update(points.tobytes())
    digest.update(triangles.tobytes())
    return digest.hexdigest()


def shape_fingerprint(verts, faces) -> dict:
    """Order-INVARIANT description of a surface.

    Blender's importer is free to order vertices however it likes, and
    a reorder is not a mutation. Decimating, remeshing, welding,
    smoothing and "repairing" all are: every one of them changes a
    count, moves a position, or changes the surface area. So the claim
    made across the import boundary is made on quantities that survive
    a reorder and do not survive a mutation.

    Coordinates are rounded to 1e-6 m — a micron — before sorting. Two
    surfaces that differ by less than a micron are the same surface for
    this purpose, and the rounding is what keeps the digest from
    depending on float noise in the last bit.
    """
    points = np.asarray(verts, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise TexturedRenderRefused(
            f"expected (N, 3) vertices, got {points.shape}")
    quantised = np.round(points, 6) + 0.0        # kill any -0.0
    order = np.lexsort((quantised[:, 2], quantised[:, 1],
                        quantised[:, 0]))
    sorted_points = np.ascontiguousarray(quantised[order])
    digest = hashlib.sha256()
    digest.update(f"n{len(points)}|f{len(triangles)}|".encode("ascii"))
    digest.update(sorted_points.tobytes())

    area = 0.0
    if len(triangles):
        corners = points[triangles]
        cross = np.cross(corners[:, 1] - corners[:, 0],
                         corners[:, 2] - corners[:, 0])
        area = float(0.5 * np.linalg.norm(cross, axis=1).sum())
    return {
        "vertices": int(len(points)),
        "faces": int(len(triangles)),
        "sorted_vertex_digest": digest.hexdigest(),
        "surface_area_m2": round(area, 9),
        "bbox_min": [round(float(c), 6) for c in points.min(axis=0)]
        if len(points) else None,
        "bbox_max": [round(float(c), 6) for c in points.max(axis=0)]
        if len(points) else None,
        "invariant_to": "vertex and face ORDER, and to differences "
                        "below 1e-6 m",
        "sensitive_to": "decimation, remeshing, welding, smoothing, "
                        "hole filling and any other edit that changes "
                        "a count, a position or the surface area",
    }


#: What a vertex is allowed to move between the parent's reading of a
#: mesh and Blender's, WITHOUT that counting as a mutation.
#:
#: Blender stores vertex coordinates and object matrices in SINGLE
#: precision. On coordinates of order 1.6 m, float32 spacing is about
#: 2.4e-7 m, so a placement that is mathematically exact still comes
#: back a fraction of a micron off. MEASURED worst case across this
#: lane's three columns: 1.09e-07 m. The tolerance is set an order of
#: magnitude above that measurement and remains three to four orders
#: BELOW any real edit -- decimation, remeshing, welding, smoothing and
#: hole filling all move vertices by tenths of a millimetre at least.
#: It is a float-precision allowance, not a quality band, and it was
#: chosen from the measurement rather than widened until something
#: passed.
FLOAT32_PLACEMENT_TOLERANCE_M = 1e-6
MEASURED_WORST_DISPLACEMENT_M = 1.09e-07


def _nearest_distances(query, cloud, block: int = 1024) -> np.ndarray:
    """Distance from every `query` point to the nearest `cloud` point."""
    query = np.asarray(query, dtype=np.float64)
    cloud = np.asarray(cloud, dtype=np.float64)
    if len(query) == 0 or len(cloud) == 0:
        return np.zeros(len(query), dtype=np.float64)
    out = []
    for start in range(0, len(query), block):
        chunk = query[start:start + block]
        out.append(np.linalg.norm(
            chunk[:, None, :] - cloud[None, :, :], axis=2).min(axis=1))
    return np.concatenate(out)


def surface_displacement(before_points, after_points) -> dict:
    """Symmetric nearest-point displacement between two vertex sets.

    BOTH directions, deliberately. Wave N4 measured a one-directional
    deviation reading -0.41 mm forward and +33.57 mm reverse on the
    same pair of meshes: a single direction is blind to anything the
    other set has that this one does not, and it is blind in the
    reassuring direction. So the number that decides is the SYMMETRIC
    maximum.
    """
    forward = _nearest_distances(after_points, before_points)
    reverse = _nearest_distances(before_points, after_points)
    return {
        "forward_max_m": float(forward.max()) if len(forward) else 0.0,
        "reverse_max_m": float(reverse.max()) if len(reverse) else 0.0,
        "symmetric_max_m": float(max(
            forward.max() if len(forward) else 0.0,
            reverse.max() if len(reverse) else 0.0)),
        "forward_mean_m": float(forward.mean()) if len(forward) else 0.0,
        "measured_both_ways_because":
            "a one-directional deviation is blind to whatever the "
            "other set has and this one does not, and it is blind in "
            "the direction that looks like success",
    }


def compare_shapes(before: dict, after: dict, *,
                   before_points=None, after_points=None) -> dict:
    """Did the surface survive the round trip unchanged?

    The DECISION is the counts plus the symmetric displacement, not the
    digest. A digest over rounded coordinates is not a robust equality
    test across a precision boundary: two values a hundredth of a
    micron apart can still round into different buckets when they
    straddle one, so the digest reports a difference that is not a
    difference. It is kept and reported, because when it DOES match
    that is a stronger statement -- it just never decides alone.
    """
    same_counts = (before["vertices"] == after["vertices"]
                   and before["faces"] == after["faces"])
    same_digest = (before["sorted_vertex_digest"]
                   == after["sorted_vertex_digest"])
    area_before = before["surface_area_m2"]
    area_after = after["surface_area_m2"]
    area_delta = abs(float(area_after) - float(area_before))
    displacement = (surface_displacement(before_points, after_points)
                    if before_points is not None
                    and after_points is not None else None)
    within = (displacement is not None
              and displacement["symmetric_max_m"]
              <= FLOAT32_PLACEMENT_TOLERANCE_M)
    return {
        "vertex_count_unchanged":
            before["vertices"] == after["vertices"],
        "face_count_unchanged": before["faces"] == after["faces"],
        "sorted_vertex_digest_unchanged": same_digest,
        "digest_does_not_decide":
            "a rounded digest is not robust across a float32 boundary; "
            "the counts and the symmetric displacement decide",
        "surface_area_delta_m2": round(area_delta, 12),
        "displacement": displacement,
        "tolerance_m": FLOAT32_PLACEMENT_TOLERANCE_M,
        "tolerance_is":
            "a single-precision allowance. Blender stores vertex "
            "coordinates and object matrices in float32; the measured "
            f"worst case in this lane was "
            f"{MEASURED_WORST_DISPLACEMENT_M} m. Any real edit moves "
            f"vertices by orders of magnitude more.",
        "within_float32_tolerance": bool(within),
        "unmutated": bool(same_counts and within),
        "before": before,
        "after": after,
        "what_unmutated_means":
            "the same number of vertices and the same number of faces, "
            "with every vertex within a single-precision tolerance of "
            "a vertex of the other set MEASURED IN BOTH DIRECTIONS. It "
            "is the machine-checkable form of 'do not retopologise, "
            "decimate, remesh, smooth, weld or repair anything before "
            "I see it'.",
        "what_it_does_not_mean":
            "it says nothing about whether the mesh is GOOD. It is a "
            "conservation check, not a quality score.",
    }


# =====================================================================
# 5. What PBR maps a source actually carries
# =====================================================================


def _glb_document(path: Path) -> tuple:
    """The JSON chunk and BIN chunk of a GLB, via the frozen parser."""
    return AR._parse_glb(Path(path).read_bytes())


def _image_bytes(document: dict, binary: bytes, index: int):
    """The bytes of glTF image `index`, or None when it lives in an
    external file this lane will not go and fetch."""
    images = document.get("images", [])
    if not 0 <= index < len(images):
        return None, "IMAGE_INDEX_OUT_OF_RANGE"
    image = images[index]
    if "bufferView" not in image:
        return None, "EXTERNAL_URI_NOT_FETCHED"
    view = document["bufferViews"][int(image["bufferView"])]
    start = int(view.get("byteOffset", 0))
    return binary[start:start + int(view["byteLength"])], None


def _texture_image_index(document: dict, texture_index: int):
    textures = document.get("textures", [])
    if not 0 <= texture_index < len(textures):
        return None
    return textures[texture_index].get("source")


def pbr_inventory(glb_path) -> dict:
    """Which PBR maps this GLB carries, and which it does not.

    An ABSENT map is RECORDED as absent. It is never substituted: this
    lane will not generate a base colour or a normal map to make a
    board look better, because the board exists to show what was
    actually delivered.
    """
    path = Path(glb_path)
    document, binary = _glb_document(path)
    materials = document.get("materials", [])
    records = []
    for order, material in enumerate(materials):
        pbr = material.get("pbrMetallicRoughness", {}) or {}
        slots = {
            "base_color": pbr.get("baseColorTexture"),
            "metallic_roughness": pbr.get("metallicRoughnessTexture"),
            "normal": material.get("normalTexture"),
            "occlusion": material.get("occlusionTexture"),
            "emissive": material.get("emissiveTexture"),
        }
        maps = {}
        for slot in PBR_MAP_SLOTS:
            reference = slots[slot]
            if not reference or "index" not in reference:
                maps[slot] = {"state": "ABSENT",
                              "substituted": False,
                              "note": "recorded as absent; nothing was "
                                      "generated to fill this slot"}
                continue
            source = _texture_image_index(document,
                                          int(reference["index"]))
            if source is None:
                maps[slot] = {"state": "REFERENCED_BUT_UNRESOLVABLE",
                              "substituted": False,
                              "texture_index": int(reference["index"])}
                continue
            payload, refusal = _image_bytes(document, binary, int(source))
            if payload is None:
                maps[slot] = {"state": refusal, "substituted": False,
                              "image_index": int(source)}
                continue
            maps[slot] = {
                "state": "PRESENT",
                "substituted": False,
                "image_index": int(source),
                "mime_type": document["images"][int(source)].get(
                    "mimeType"),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        records.append({
            "material_index": order,
            "name": material.get("name", f"material[{order}]"),
            "base_color_factor": (pbr.get("baseColorFactor")
                                  or [1.0, 1.0, 1.0, 1.0]),
            "metallic_factor": pbr.get("metallicFactor", 1.0),
            "roughness_factor": pbr.get("roughnessFactor", 1.0),
            "double_sided": bool(material.get("doubleSided", False)),
            "alpha_mode": material.get("alphaMode", "OPAQUE"),
            "maps": maps,
        })
    present = sorted({slot for record in records
                      for slot, entry in record["maps"].items()
                      if entry["state"] == "PRESENT"})
    absent = sorted({slot for record in records
                     for slot, entry in record["maps"].items()
                     if entry["state"] != "PRESENT"})
    return {
        "source": str(path),
        "material_count": len(records),
        "materials": records,
        "maps_present": present,
        "maps_absent": absent if records else list(PBR_MAP_SLOTS),
        "has_any_material": bool(records),
        "fallback_if_no_material": NEUTRAL_PBR_FALLBACK["fallback_id"],
        "nothing_substituted": True,
        "policy": "a map that is not in the file is reported missing. "
                  "It is never generated, borrowed from another "
                  "candidate, or replaced by a default TEXTURE. When a "
                  "source carries no material at all, a stated flat "
                  "PBR value is used and recorded as a fallback.",
    }


# =====================================================================
# 6. A deterministic synthetic textured GLB
# =====================================================================
#
# THE COMMITTED MESHES IN THIS REPOSITORY ARE UNTEXTURED. The N3-S1
# champion, N2-C, the assembled carrier and `fixture_head.glb` are
# geometry only, so none of them can prove that a textured path shows a
# texture. Rather than imply otherwise, this lane BUILDS its textured
# subject: a UV-mapped surface with a generated base-colour map and a
# generated normal map, written deterministically so the same bytes
# come out every time.
#
# It is a fixture. It is not Beeruz, it is not a candidate, and no
# board produced from it may be read as a picture of the character.

SYNTHETIC_GLB_VERSION = "afgen-synthetic-textured-1.0.0"
SYNTHETIC_RINGS = 24
SYNTHETIC_SEGMENTS = 48
SYNTHETIC_TEXTURE_SIZE = 64

#: Authored directly in the project world frame at the accepted head
#: datum, so it needs no placement and no axis resolver has to vote.
SYNTHETIC_CENTRE = (0.0, float(AR.WORLD_HEAD_DATUM["sagittal_centroid_y"]),
                    0.5 * (float(AR.WORLD_HEAD_DATUM["neck_plane_z"])
                           + float(AR.WORLD_HEAD_DATUM["crown_z"])))
SYNTHETIC_RADII = (0.105, 0.125, 0.150)
#: Big enough that FRONT and BACK are obviously different pictures. At
#: 0.055 the bulge was real but only 5% of the radius, which is not a
#: shape a reader would notice -- and a fixture whose whole job is to
#: prove the camera turned around has to be legible.
SYNTHETIC_MUZZLE = 0.35


def synthetic_mesh() -> dict:
    """A UV-mapped ellipsoid with a muzzle, in the world frame.

    The muzzle is on -Y because -Y is the direction the character
    faces, and it exists so FRONT, PROFILE, THREE-QUARTER and BACK are
    four different pictures rather than four views of a sphere. A back
    view that looked identical to the front would prove nothing about
    whether the camera turned around.
    """
    rings, segments = SYNTHETIC_RINGS, SYNTHETIC_SEGMENTS
    verts, normals, uvs = [], [], []

    def emit(phi: float, theta: float, u: float, v: float) -> int:
        unit = (math.sin(phi) * math.cos(theta),
                math.sin(phi) * math.sin(theta),
                math.cos(phi))
        # A smooth forward bulge, strongest at -Y on the equator.
        forward = max(0.0, -unit[1])
        bulge = 1.0 + SYNTHETIC_MUZZLE * (forward ** 3) * \
            math.sin(phi) ** 2
        verts.append((SYNTHETIC_CENTRE[0]
                      + SYNTHETIC_RADII[0] * unit[0] * bulge,
                      SYNTHETIC_CENTRE[1]
                      + SYNTHETIC_RADII[1] * unit[1] * bulge,
                      SYNTHETIC_CENTRE[2]
                      + SYNTHETIC_RADII[2] * unit[2]))
        normals.append(unit)
        uvs.append((u, v))
        return len(verts) - 1

    # A single shared vertex at each pole. Fanning a whole ring of
    # coincident-but-distinct pole vertices would leave the surface
    # topologically open at both ends, and a fixture that ships a hole
    # it did not mean to ship is a fixture that will be misread as a
    # defect in whatever is being reviewed beside it.
    north = emit(0.0, 0.0, 0.5, 0.0)
    grid = []
    for i in range(1, rings):
        row = [emit(math.pi * i / rings, 2.0 * math.pi * j / segments,
                    j / segments, i / rings)
               for j in range(segments + 1)]
        grid.append(row)
    south = emit(math.pi, 0.0, 0.5, 1.0)

    faces = []
    for j in range(segments):
        faces.append((north, grid[0][j], grid[0][j + 1]))
        faces.append((south, grid[-1][j + 1], grid[-1][j]))
    for i in range(len(grid) - 1):
        for j in range(segments):
            a, b = grid[i][j], grid[i][j + 1]
            c, d = grid[i + 1][j], grid[i + 1][j + 1]
            faces.append((a, c, b))
            faces.append((b, c, d))
    return {
        "verts": np.asarray(verts, dtype=np.float64),
        "normals": np.asarray(normals, dtype=np.float64),
        "uvs": np.asarray(uvs, dtype=np.float64),
        "faces": np.asarray(faces, dtype=np.int64),
    }


def synthetic_base_colour(size: int = SYNTHETIC_TEXTURE_SIZE
                          ) -> np.ndarray:
    """A bold, deterministic base-colour map.

    Green is avoided throughout, for the reason RC1G recorded: the
    eyes, the tiara gems, the pendant and the smoke in the reference
    are all saturated green, so a green marker over a green eye is
    unreadable exactly where a reader needs to look.
    """
    rows = np.arange(size)[:, None]
    cols = np.arange(size)[None, :]
    checker = ((rows // 8 + cols // 8) % 2).astype(np.float64)
    band = np.broadcast_to(((cols * 6) // size) % 3, (size, size))
    image = np.zeros((size, size, 3), dtype=np.float64)
    palette = np.array([[0.85, 0.30, 0.55],       # magenta
                        [0.25, 0.45, 0.90],       # blue
                        [1.00, 0.72, 0.20]],      # amber
                       dtype=np.float64)
    for index in range(3):
        mask = band == index
        image[mask] = palette[index]
    image *= (0.72 + 0.28 * checker)[:, :, None]
    return np.clip(np.rint(image * 255.0), 0, 255).astype(np.uint8)


def synthetic_normal_map(size: int = SYNTHETIC_TEXTURE_SIZE
                         ) -> np.ndarray:
    """A tangent-space normal map with a deterministic bump grid.

    Encoded the glTF way: (x, y, z) in [-1, 1] mapped to [0, 255], flat
    being (128, 128, 255).
    """
    coords = (np.arange(size) + 0.5) / size
    u = coords[None, :] * 2.0 * math.pi * 6.0
    v = coords[:, None] * 2.0 * math.pi * 6.0
    height_u = 0.45 * np.sin(u) * np.cos(v)
    height_v = 0.45 * np.cos(u) * np.sin(v)
    normal = np.stack([-height_u, -height_v,
                       np.ones_like(height_u)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    encoded = (normal * 0.5 + 0.5) * 255.0
    return np.clip(np.rint(encoded), 0, 255).astype(np.uint8)


def _png_bytes(image: np.ndarray) -> bytes:
    """A PNG's bytes, through the frozen deterministic encoder.

    `pngio.write_png` pins the compression level and the filter, so
    identical pixels always produce identical bytes.
    """
    import tempfile

    from factory.rc1 import pngio

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "texture.png"
        pngio.write_png(target, image)
        return target.read_bytes()


def _pad4(payload: bytes, fill: bytes = b"\x00") -> bytes:
    remainder = len(payload) % 4
    return payload if not remainder else payload + fill * (4 - remainder)


def build_synthetic_textured_glb(path, namespace=None) -> dict:
    """Write the synthetic textured GLB, deterministically.

    `metallic_roughness`, `occlusion` and `emissive` are DELIBERATELY
    absent, so "a missing map is recorded, not substituted" has a real
    case to report rather than a hypothetical one.
    """
    target = (ARB.guard_write(path, namespace) if namespace is not None
              else Path(path))
    mesh = synthetic_mesh()

    # glTF is +Y up / -Z forward and Blender is +Z up. `AR.read_glb`
    # and Blender's own importer both apply (x, y, z)_gltf ->
    # (x, -z, y). Authoring is done in the WORLD frame and inverted
    # here, so the file round-trips back to exactly what was authored
    # and no placement matrix is needed for this subject.
    def to_gltf(array):
        array = np.asarray(array, dtype=np.float64)
        return np.stack([array[:, 0], array[:, 2], -array[:, 1]],
                        axis=1)

    positions = to_gltf(mesh["verts"]).astype(np.float32)
    normals = to_gltf(mesh["normals"]).astype(np.float32)
    uvs = mesh["uvs"].astype(np.float32)
    indices = mesh["faces"].astype(np.uint32).ravel()
    if indices.max() > 0xFFFFFFFF:
        raise TexturedRenderRefused("index range exceeds uint32")

    base_png = _png_bytes(synthetic_base_colour())
    normal_png = _png_bytes(synthetic_normal_map())

    blobs = [positions.tobytes(), normals.tobytes(), uvs.tobytes(),
             indices.tobytes(), base_png, normal_png]
    binary, offsets = b"", []
    for blob in blobs:
        offsets.append(len(binary))
        binary += _pad4(blob)

    def buffer_view(index: int, *, target_kind=None) -> dict:
        view = {"buffer": 0, "byteOffset": offsets[index],
                "byteLength": len(blobs[index])}
        if target_kind is not None:
            view["target"] = target_kind
        return view

    document = {
        "asset": {"version": "2.0",
                  "generator": f"{SYNTHETIC_GLB_VERSION} "
                               f"({TASK_ID}, a FIXTURE, not a "
                               f"candidate and not Beeruz)"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "afgen_synthetic_textured"}],
        "meshes": [{
            "name": "afgen_synthetic_textured",
            "primitives": [{
                "attributes": {"POSITION": 0, "NORMAL": 1,
                               "TEXCOORD_0": 2},
                "indices": 3,
                "material": 0,
                "mode": 4,
            }],
        }],
        "materials": [{
            "name": "afgen_synthetic_pbr",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0, "texCoord": 0},
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.45,
            },
            "normalTexture": {"index": 1, "texCoord": 0, "scale": 1.0},
            "doubleSided": False,
        }],
        "textures": [{"source": 0, "sampler": 0},
                     {"source": 1, "sampler": 0}],
        "images": [{"bufferView": 4, "mimeType": "image/png",
                    "name": "base_colour"},
                   {"bufferView": 5, "mimeType": "image/png",
                    "name": "normal"}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987,
                      "wrapS": 10497, "wrapT": 10497}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count":
             int(len(positions)), "type": "VEC3",
             "min": [float(c) for c in positions.min(axis=0)],
             "max": [float(c) for c in positions.max(axis=0)]},
            {"bufferView": 1, "componentType": 5126, "count":
             int(len(normals)), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count":
             int(len(uvs)), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5125, "count":
             int(len(indices)), "type": "SCALAR"},
        ],
        "bufferViews": [
            buffer_view(0, target_kind=34962),
            buffer_view(1, target_kind=34962),
            buffer_view(2, target_kind=34962),
            buffer_view(3, target_kind=34963),
            buffer_view(4),
            buffer_view(5),
        ],
        "buffers": [{"byteLength": len(binary)}],
    }

    json_chunk = _pad4(
        json.dumps(document, separators=(",", ":"),
                   sort_keys=True).encode("utf-8"), b" ")
    header = struct.pack("<III", 0x46546C67, 2,
                         12 + 8 + len(json_chunk) + 8 + len(binary))
    payload = (header
               + struct.pack("<II", len(json_chunk), 0x4E4F534A)
               + json_chunk
               + struct.pack("<II", len(binary), 0x004E4942)
               + binary)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return {
        "path": str(target),
        "version": SYNTHETIC_GLB_VERSION,
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "vertices": int(len(positions)),
        "faces": int(len(mesh["faces"])),
        "maps_written": ["base_color", "normal"],
        "maps_deliberately_absent": ["metallic_roughness", "occlusion",
                                     "emissive"],
        "boundary_edges_are_the_uv_seam":
            "the surface is closed and every face winds outward, but "
            "inspect_mesh reports boundary edges and is_watertight "
            "False. That is the UV SEAM: a vertex cannot carry u=0 and "
            "u=1 at once, so the seam column is split, exactly as it "
            "is in any UV-mapped textured asset. It is a property of "
            "texturing, not a hole, and it is stated here so nobody "
            "reads it as a defect in whatever is reviewed beside it.",
        "what_it_is":
            "a FIXTURE built by this lane so the textured path can be "
            "proved on something that actually carries a texture. It "
            "is NOT Beeruz, NOT a candidate and NOT approved geometry. "
            "Every committed mesh in this repository is untextured, "
            "which is why this exists.",
        "deterministic": "the same bytes every time: fixed geometry, "
                         "fixed texture generation, sorted JSON keys, "
                         "and the frozen PNG encoder's pinned "
                         "compression level",
    }


# =====================================================================
# 7. Columns and shots
# =====================================================================


def _sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(Path(path), "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def glb_column(glb_path, *, key: str, letter: str, title: str,
               candidate_id: str, placement=None,
               policy_id=None, policy_version=None, task_id=None,
               credit_cost=None, wall_seconds=None,
               subtitle: str | None = None, note: str | None = None
               ) -> dict:
    """A column backed by a GLB on disk, imported and never rebuilt."""
    path = Path(glb_path).resolve()
    loaded = AR.read_glb(path)
    matrix = np.eye(4) if placement is None else assert_rigid(placement)
    world = place(loaded["verts"], matrix)
    inspection = AR.inspect_mesh(loaded["verts"], loaded["faces"])
    return {
        "key": key,
        "letter": letter,
        "title": title,
        "candidate_id": candidate_id,
        "subtitle": subtitle,
        "note": note,
        "source_kind": "GLB",
        "glb": str(path),
        "glb_sha256": _sha256_file(path),
        "verts": world,
        "faces": loaded["faces"],
        "placement_matrix": [[float(c) for c in row] for row in matrix],
        "inspection": inspection,
        "pbr": pbr_inventory(path),
        "generator_string": loaded["generator"],
        "dropped": loaded["dropped"],
        "shape_before": shape_fingerprint(world, loaded["faces"]),
        "geometry_fingerprint": geometry_fingerprint(loaded["verts"],
                                                     loaded["faces"]),
        "policy_id": policy_id,
        "policy_version": policy_version,
        "task_id": task_id,
        "credit_cost": credit_cost,
        "generation_wall_seconds": wall_seconds,
    }


def mesh_column(verts, faces, *, key: str, letter: str, title: str,
                candidate_id: str, subtitle: str | None = None,
                note: str | None = None, policy_id=None,
                policy_version=None, task_id=None, credit_cost=None,
                wall_seconds=None) -> dict:
    """A column backed by verts and faces already in the world frame.

    The procedural BASELINE arrives this way. It carries no material,
    which is a fact this board reports rather than papers over.
    """
    world = np.asarray(verts, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    return {
        "key": key,
        "letter": letter,
        "title": title,
        "candidate_id": candidate_id,
        "subtitle": subtitle,
        "note": note,
        "source_kind": "VERTS_AND_FACES",
        "glb": None,
        "glb_sha256": None,
        "verts": world,
        "faces": triangles,
        "placement_matrix": np.eye(4).tolist(),
        "inspection": AR.inspect_mesh(world, triangles),
        "pbr": {"source": None, "material_count": 0, "materials": [],
                "maps_present": [], "maps_absent": list(PBR_MAP_SLOTS),
                "has_any_material": False,
                "fallback_if_no_material":
                    NEUTRAL_PBR_FALLBACK["fallback_id"],
                "nothing_substituted": True,
                "policy": "no material in the source; a stated flat PBR "
                          "value is used and recorded as a fallback, "
                          "and no map is invented"},
        "generator_string": None,
        "dropped": [],
        "shape_before": shape_fingerprint(world, triangles),
        "geometry_fingerprint": geometry_fingerprint(world, triangles),
        "policy_id": policy_id,
        "policy_version": policy_version,
        "task_id": task_id,
        "credit_cost": credit_cost,
        "generation_wall_seconds": wall_seconds,
    }


def shot_id(column_key: str, view: str) -> str:
    return f"{column_key}__{view}"


def plan_shots(column: dict, records: dict, *,
               margin: float = ARB.DEFAULT_MARGIN,
               zoom: int = AR.RENDER_ZOOM) -> list:
    """One REVIEW-FIT camera per view for this column, plus framing.

    Angles come from the accepted camera for the four accepted views
    and from the DERIVED back record for the fifth; only `target` and
    `subject_scale` are derived, by the frozen `camera_from_bounds`.
    Which framing rule was applied travels WITH the shot, because the
    panel has to print it.
    """
    shots = []
    for view in TEXTURED_VIEW_ORDER:
        record = records[view]
        region = VIEW_FIT_REGION[view]
        try:
            subset = ARB.fit_verts(column["verts"], region)
            applied = region
            refusal = None
        except ARB.ReviewFitRefused as error:
            # A head subset that is empty is a statement about the
            # mesh, not a reason to skip the panel. Fall back to the
            # whole mesh and SAY that is what happened.
            subset = ARB.fit_verts(column["verts"], ARB.FIT_WHOLE_MESH)
            applied = ARB.FIT_WHOLE_MESH
            refusal = str(error)
        box = ARB.camera_plane_bounds(record, subset)
        camera = ARB.camera_from_bounds(record, box, margin=margin,
                                        band=ARB.BAND_PER_CANDIDATE)
        camera["fit"]["fit_region"] = applied
        camera["fit"]["fit_region_requested"] = region
        camera["fit"]["fit_region_refusal"] = refusal
        if view == BACK_VIEW:
            camera["derived_from"] = record["derived_from"]
            camera["labels"] = list(camera["labels"]) + [
                (ARB._AMBER, DERIVED_BACK_LABEL)]
        grid_h, grid_w = camera["frame"]["grid"]
        # Framing is measured over the WHOLE mesh even when the camera
        # was fitted to a subset, because what a reader needs to know
        # is what is off the picture. When the camera was fitted to the
        # head subset, the body overflowing is expected BY
        # CONSTRUCTION, and the frozen card line has a flag that says
        # so rather than crying wolf in amber on every full figure.
        framing = ARB.framing_under(camera, column["verts"])
        framing["overflow_expected"] = applied != ARB.FIT_WHOLE_MESH
        framing["fit_region_applied"] = applied
        framing["measured_over"] = "the WHOLE mesh"
        framing["framing_of_the_fit_region_only"] = AR.framing_report(
            camera, subset)
        shots.append({
            "id": shot_id(column["key"], view),
            "view": view,
            "name": f"{column['key']}__{view}.png",
            "resolution": [int(grid_w) * zoom, int(grid_h) * zoom],
            "camera": camera["camera"],
            "camera_digest": camera["camera_digest"],
            "provenance": camera["provenance"],
            "record": camera,
            "fit_region_applied": applied,
            "fit_region_requested": region,
            "fit_region_refusal": refusal,
            "framing": framing,
            "framing_under_accepted": (
                ARB.framing_under(records[view], column["verts"])
                if view in ACCEPTED_VIEWS else None),
        })
    return shots


# =====================================================================
# 8. Blender: import the GLB and light it. The mesh is not touched.
# =====================================================================


def _render_in_blender(job_path: Path) -> dict:      # pragma: no cover
    """Inside Blender. EEVEE, the same cameras, RGBA.

    The Workbench recipe's camera placement is copied VERBATIM from the
    frozen renderer -- `sensor_fit = "HORIZONTAL"`, `ortho_scale =
    1 / subject_scale`, the shift terms and the rotation matrix -- so a
    textured panel and its flat companion frame the subject identically
    and a difference between them is a difference in shading, never in
    where the camera was.
    """
    import bpy
    from mathutils import Matrix, Vector

    from factory.rc1.camera import basis

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    out_dir = Path(job["render_dir"])
    if not out_dir.is_absolute():
        raise RuntimeError(
            f"render_dir {out_dir} is relative. Blender resolves a "
            f"relative render path against a .blend that does not "
            f"exist here, so a relative path silently writes somewhere "
            f"nobody looks.")
    out_dir.mkdir(parents=True, exist_ok=True)
    rig = job["lighting"]

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    scene = bpy.context.scene
    scene.render.engine = EEVEE_SETTINGS["engine"]
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = EEVEE_SETTINGS["colour_mode"]
    scene.render.film_transparent = True
    scene.render.use_motion_blur = False
    eevee_applied = {}
    for name, value in (("taa_render_samples",
                         EEVEE_SETTINGS["taa_render_samples"]),
                        ("use_raytracing",
                         EEVEE_SETTINGS["use_raytracing"]),
                        ("use_shadows", EEVEE_SETTINGS["use_shadows"])):
        if hasattr(scene.eevee, name):
            setattr(scene.eevee, name, value)
            eevee_applied[name] = getattr(scene.eevee, name)
        else:
            eevee_applied[name] = "NOT_AVAILABLE_ON_THIS_BUILD"

    # Colour management: requested, then RESOLVED and recorded. A
    # request that Blender declined is reported as declined.
    request = job["colour_management"]
    resolved = {}
    for name in ("view_transform", "look"):
        wanted = request[name]
        try:
            setattr(scene.view_settings, name, wanted)
        except (TypeError, ValueError) as error:
            resolved[f"{name}_refused"] = f"{wanted!r}: {error}"
        resolved[name] = getattr(scene.view_settings, name)
    scene.view_settings.exposure = float(request["exposure"])
    scene.view_settings.gamma = float(request["gamma"])
    resolved["exposure"] = float(scene.view_settings.exposure)
    resolved["gamma"] = float(scene.view_settings.gamma)
    resolved["display_device"] = scene.display_settings.display_device
    resolved["sequencer_colorspace"] = \
        scene.sequencer_colorspace_settings.name
    resolved["requested"] = request

    world = bpy.data.worlds.new("afgen_textured_world")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs[0].default_value = tuple(
            rig["world"]["colour"]) + (1.0,)
        background.inputs[1].default_value = float(
            rig["world"]["strength"])
    scene.world = world

    for lamp in rig["lamps"]:
        data = bpy.data.lights.new(lamp["name"], type=lamp["type"])
        data.energy = float(lamp["energy"])
        data.color = tuple(lamp["colour"])
        if hasattr(data, "angle"):
            data.angle = math.radians(float(lamp["angle_deg"]))
        obj = bpy.data.objects.new(lamp["name"], data)
        bpy.context.collection.objects.link(obj)
        direction = Vector(tuple(float(c) for c in lamp["direction"]))
        # A sun points along its own -Z, so orienting -Z along the
        # lamp's stated direction makes the direction mean what it says.
        obj.rotation_euler = direction.to_track_quat(
            "-Z", "Y").to_euler()

    cam_data = bpy.data.cameras.new("afgen_textured_camera")
    cam_data.type = "ORTHO"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.01
    cam_data.clip_end = AR.RENDER_DISTANCE * 4.0
    cam_obj = bpy.data.objects.new("afgen_textured_camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    fallback = bpy.data.materials.new(
        job["fallback_material"]["fallback_id"])
    fallback.use_nodes = True
    principled = fallback.node_tree.nodes.get("Principled BSDF")
    if principled is not None:
        principled.inputs["Base Color"].default_value = tuple(
            job["fallback_material"]["base_color"])
        principled.inputs["Metallic"].default_value = float(
            job["fallback_material"]["metallic"])
        principled.inputs["Roughness"].default_value = float(
            job["fallback_material"]["roughness"])

    written: dict = {}
    audit: dict = {}
    for column in job["columns"]:
        before = set(bpy.data.objects)
        if column["source_kind"] == "GLB":
            glb = Path(column["glb"])
            if not glb.is_absolute():
                raise RuntimeError(
                    f"{glb} is a relative import path; every path "
                    f"handed to Blender here is absolute by contract")
            bpy.ops.import_scene.gltf(filepath=str(glb))
        else:
            payload = np.load(column["npz"])
            verts = payload["verts"].astype(np.float64)
            faces = payload["faces"].astype(np.int64)
            mesh = bpy.data.meshes.new(column["key"])
            mesh.from_pydata(
                [tuple(float(c) for c in v) for v in verts], [],
                [tuple(int(i) for i in f) for f in faces])
            mesh.update()
            obj = bpy.data.objects.new(column["key"], mesh)
            bpy.context.collection.objects.link(obj)
        created = [obj for obj in bpy.data.objects
                   if obj not in before]
        roots = [obj for obj in created if obj.parent is None]
        if not created:
            raise RuntimeError(
                f"{column['key']}: nothing was created by the import")

        matrix = Matrix([[float(c) for c in row]
                         for row in column["placement_matrix"]])
        for obj in roots:
            obj.matrix_world = matrix @ obj.matrix_world
        bpy.context.view_layer.update()

        # Give a material only where the source truly has none. This
        # never replaces an imported material and never adds a map.
        applied_fallback = []
        meshes = [obj for obj in created if obj.type == "MESH"]
        for obj in meshes:
            if not obj.data.materials or all(
                    slot is None for slot in obj.data.materials):
                obj.data.materials.clear()
                obj.data.materials.append(fallback)
                applied_fallback.append(obj.name)

        # The no-mutation audit, taken from Blender's own view of the
        # mesh AFTER placement. World-space, order-independent.
        points, triangles, modifiers, base = [], [], 0, 0
        for obj in meshes:
            modifiers += len(obj.modifiers)
            world_matrix = obj.matrix_world
            local = [world_matrix @ v.co for v in obj.data.vertices]
            points.extend([(v.x, v.y, v.z) for v in local])
            for polygon in obj.data.polygons:
                loop = list(polygon.vertices)
                for index in range(1, len(loop) - 1):
                    triangles.append((base + loop[0],
                                      base + loop[index],
                                      base + loop[index + 1]))
            base += len(obj.data.vertices)
        audit[column["key"]] = {
            "object_count": len(created),
            "mesh_object_count": len(meshes),
            "modifier_count": modifiers,
            "fallback_material_applied_to": applied_fallback,
            "world_vertices": [[float(c) for c in point]
                               for point in points],
            "world_faces": [[int(i) for i in tri] for tri in triangles],
            "material_names": sorted({
                slot.name for obj in meshes for slot in
                obj.data.materials if slot is not None}),
        }

        written[column["key"]] = {}
        for shot in column["shots"]:
            cam = shot["camera"]
            width, height = shot["resolution"]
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
                        - forward * AR.RENDER_DISTANCE)
            cam_obj.matrix_world = (
                Matrix.Translation(Vector(tuple(location))) @ rotation)

            scene.render.resolution_x = width
            scene.render.resolution_y = height
            path = out_dir / shot["name"]
            scene.render.filepath = str(path)      # absolute, always
            bpy.ops.render.render(write_still=True)
            written[column["key"]][shot["id"]] = {
                "path": path.name,
                "resolution": [width, height],
                "camera_digest": shot["camera_digest"],
                "camera_provenance": shot["provenance"],
            }
            print(f"TEXTURED {column['key']} {shot['id']}: "
                  f"{width}x{height}")

        for obj in created:
            if obj.name in bpy.data.objects:
                bpy.data.objects.remove(obj, do_unlink=True)

    meta = {
        "afgen_textured_render_version": TEXTURED_RENDER_VERSION,
        "blender": bpy.app.version_string,
        "engine": scene.render.engine,
        "eevee": eevee_applied,
        "colour_management": resolved,
        "lighting_rig": rig["rig_id"],
        "render_paths_are": "file names inside the directory holding "
                            "this file. The path Blender was GIVEN was "
                            "absolute; only the manifest entry is "
                            "relative, so the manifest's digest does "
                            "not depend on where it was written.",
        "film": "film_transparent=True, RGBA. The silhouette is read "
                "from ALPHA and never from luma.",
        "textured": True,
        "beautified": False,
        "beautified_note": "lit and shaded with a FIXED named rig; no "
                           "per-candidate tweaking, no auto-exposure, "
                           "no retouching, no compositing",
        "renders": written,
        "mesh_audit": audit,
    }
    (out_dir / "textured_render_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def render_textured(columns: list, out_dir, namespace, *,
                    root: Path | None = None, timeout: int = 3600,
                    rig_id: str = LIGHTING_RIG_ID) -> dict:
    """Render every (column, shot) pair through EEVEE, textured."""
    root = REPO_ROOT if root is None else Path(root)
    if rig_id not in LIGHTING_RIGS:
        raise TexturedRenderRefused(
            f"unknown lighting rig {rig_id!r}; the rig is named and "
            f"fixed, never assembled per candidate")
    render_dir = ARB.guard_write(
        Path(out_dir) / "textured_renders" / ".keep", namespace).parent

    entries = []
    for column in columns:
        entry = {"key": column["key"],
                 "source_kind": column["source_kind"],
                 "placement_matrix": column["placement_matrix"],
                 "shots": [{"id": shot["id"], "name": shot["name"],
                            "resolution": shot["resolution"],
                            "camera": shot["camera"],
                            "camera_digest": shot["camera_digest"],
                            "provenance": shot["provenance"]}
                           for shot in column["shots"]]}
        if column["source_kind"] == "GLB":
            glb = Path(column["glb"]).resolve()
            if not glb.is_absolute():
                raise TexturedRenderRefused(
                    f"{glb} is not absolute")
            entry["glb"] = str(glb)
        else:
            npz = ARB.guard_write(render_dir / f"{column['key']}.npz",
                                  namespace)
            np.savez(npz,
                     verts=np.asarray(column["verts"],
                                      dtype=np.float64),
                     faces=np.asarray(column["faces"], dtype=np.int64))
            entry["npz"] = str(npz)
        entries.append(entry)

    job = {
        "render_dir": str(render_dir.resolve()),
        "columns": entries,
        "lighting": LIGHTING_RIGS[rig_id],
        "colour_management": COLOUR_MANAGEMENT_REQUEST,
        "fallback_material": NEUTRAL_PBR_FALLBACK,
    }
    job_path = ARB.write_json(render_dir / "textured_render_job.json",
                              job, namespace)

    proc = subprocess.run(
        [AR._blender_exe(root), "--background", "--factory-startup",
         "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--",
         "--render", "--job", str(job_path)],
        capture_output=True, text=True, timeout=timeout)
    meta_path = render_dir / "textured_render_meta.json"
    if proc.returncode or not meta_path.exists():
        raise TexturedRenderRefused(
            f"the textured Blender render failed "
            f"(rc={proc.returncode}). stderr tail: "
            f"{proc.stderr[-1800:]}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


# =====================================================================
# 9. The panels
# =====================================================================


def caption_fields(column: dict) -> dict:
    """The six fields every candidate column must carry on the sheet.

    An absent fact is UNKNOWN. `credit_cost = None` means we do not
    know what we were charged; it never becomes 0, because a board that
    prints "0 CREDITS" for an unmeasured cost has invented a fact about
    Gary's money.
    """
    task = column.get("task_id")
    glb = column.get("glb_sha256")
    return {
        "candidate_id": ARB._fact(column.get("candidate_id")),
        "task_id_8": ARB._fact(task[:8] if task else None),
        "policy": (f"{ARB._fact(column.get('policy_id'))} "
                   f"{ARB._fact(column.get('policy_version'))}"),
        "glb_sha256_8": ARB._fact(glb[:8] if glb else None),
        "credit_cost": ARB._fact(column.get("credit_cost")),
        "generation_wall_seconds": ARB._fact(
            column.get("generation_wall_seconds")),
    }


def caption_lines(column: dict) -> list:
    fields = caption_fields(column)
    return [
        (ARB._DIM, f"CANDIDATE {fields['candidate_id']}"),
        (ARB._DIM, f"TASK {fields['task_id_8']}  "
                   f"POLICY {fields['policy']}"),
        (ARB._DIM, f"GLB {fields['glb_sha256_8']}  "
                   f"CREDITS {fields['credit_cost']}  "
                   f"GEN SECONDS {fields['generation_wall_seconds']}"),
    ]


def _pbr_lines(column: dict) -> list:
    pbr = column["pbr"]
    if not pbr["has_any_material"]:
        return [(ARB._AMBER,
                 "NO MATERIAL IN SOURCE - RECORDED, NOT SUBSTITUTED. "
                 f"FLAT {NEUTRAL_PBR_FALLBACK['fallback_id']} USED; NO "
                 f"MAP WAS INVENTED.")]
    lines = [(ARB._DIM,
              "MAPS PRESENT " + (", ".join(pbr["maps_present"]).upper()
                                 or "NONE"))]
    if pbr["maps_absent"]:
        lines.append((ARB._AMBER,
                      "MAPS ABSENT "
                      + ", ".join(pbr["maps_absent"]).upper()
                      + " - RECORDED, NOT SUBSTITUTED"))
    return lines


def panel_lines(column: dict, shot: dict, *, flavour: str) -> list:
    """Everything printed above one picture."""
    inspection = column.get("inspection") or {}
    lines = [(ARB._INK, column["title"])]
    lines.append((ARB._INK,
                  f"LETTER {column['letter']} = "
                  f"{ARB._fact(column.get('candidate_id'))}"))
    lines.extend(caption_lines(column))
    lines.append((ARB._DIM,
                  f"VERTS {ARB._fact(inspection.get('vertices'))}  "
                  f"FACES {ARB._fact(inspection.get('faces'))}  "
                  f"COMPONENTS "
                  f"{ARB._fact(inspection.get('component_count'))}"))
    lines.append((ARB._INK if flavour == "TEXTURED" else ARB._DIM,
                  f"{flavour} - "
                  + ("EEVEE, PBR AS DELIVERED"
                     if flavour == "TEXTURED"
                     else "FLAT WORKBENCH GREY, NO MATERIALS")))
    if flavour == "TEXTURED":
        lines.extend(_pbr_lines(column))
        lines.append((ARB._DIM,
                      f"RIG {LIGHTING_RIG_ID}  VIEW TRANSFORM "
                      f"{COLOUR_MANAGEMENT_REQUEST['view_transform']}  "
                      f"LOOK {COLOUR_MANAGEMENT_REQUEST['look']}"))
    lines.append((ARB._DIM,
                  f"FRAMING RULE {shot['fit_region_applied']}"))
    if shot.get("fit_region_refusal"):
        lines.append((ARB._AMBER,
                      "REQUESTED "
                      f"{shot['fit_region_requested']} DID NOT APPLY - "
                      "FELL BACK TO THE WHOLE MESH"))
    for colour, text in shot["record"]["labels"]:
        lines.append((colour, text))
    lines.append(ARB.framing_card_line(shot["framing"],
                                       ARB.BAND_PER_CANDIDATE))
    accepted = shot.get("framing_under_accepted")
    if accepted is not None:
        lines.append((ARB._DIM,
                      "UNDER THE ACCEPTED CAMERA: IN FRAME "
                      f"{accepted['vertices_in_frame_fraction']:.4f}"))
    lines.append((ARB._DIM,
                  f"CAMERA {shot['camera_digest'][:12]}  ORTHO SCALE "
                  f"{1.0 / shot['camera']['subject_scale']:.4f} M"))
    return lines


def textured_header_lines(title: str, *, view: str | None = None,
                          resolved: dict | None = None,
                          extra: list | None = None) -> list:
    """This lane's own header.

    `ARB.header_lines` states unconditionally that nothing is
    beautified and that the render is flat grey Workbench with no
    materials and no lighting design. That is true of the board it was
    written for and false of this one, so the standing disclaimers are
    repeated here and the shading facts are told truthfully.
    """
    restricted = view == AR.RESTRICTED_VIEW
    lines = [(ARB._AMBER if restricted else ARB._INK, title)]
    for line in (extra or []):
        lines.append((ARB._DIM, line) if isinstance(line, str) else line)
    if restricted:
        lines.append((ARB._AMBER,
                      "RESTRICTED_DIAGNOSTIC - REPORTED, NEVER "
                      "AUTHORITATIVE. NOT A BASIS FOR JUDGING "
                      "ANYTHING."))
    if view == BACK_VIEW:
        lines.append((ARB._AMBER, DERIVED_BACK_LABEL))
    lines.append((ARB._AMBER,
                  "NOTHING HERE APPROVES ANYTHING. A CANDIDATE IS A "
                  "CANDIDATE. COMMERCIAL_USE_CLEARED = FALSE."))
    lines.append((ARB._AMBER,
                  "NO RANKING, NO SCORE, NO RECOMMENDATION. "
                  "VISUAL_PASS = PENDING. GARY IS THE VISUAL GATE."))
    settings = resolved or {}
    lines.append((ARB._DIM,
                  f"TEXTURED PANELS: {EEVEE_SETTINGS['engine']}, RIG "
                  f"{LIGHTING_RIG_ID}, "
                  f"{EEVEE_SETTINGS['taa_render_samples']} SAMPLES, "
                  f"FILM TRANSPARENT, RGBA."))
    lines.append((ARB._DIM,
                  "COLOUR MANAGEMENT: VIEW TRANSFORM "
                  f"{ARB._fact(settings.get('view_transform'))}  LOOK "
                  f"{ARB._fact(settings.get('look'))}  EXPOSURE "
                  f"{ARB._fact(settings.get('exposure'))}  GAMMA "
                  f"{ARB._fact(settings.get('gamma'))} - RESOLVED BY "
                  "BLENDER, NOT ASSUMED."))
    lines.append((ARB._DIM,
                  "FLAT COMPANION PANELS: THE FROZEN WORKBENCH PATH, "
                  "UNCHANGED. A TEXTURE CAN HIDE A BAD SILHOUETTE, SO "
                  "BOTH FLAVOURS SHIP."))
    lines.append((ARB._DIM,
                  "LIT AND SHADED BY A FIXED NAMED RIG. NO "
                  "PER-CANDIDATE TWEAKING, NO AUTO-EXPOSURE, NO "
                  "RETOUCHING, NO COMPOSITING."))
    lines.append((ARB._DIM,
                  "NO MESH WAS RETOPOLOGISED, DECIMATED, REMESHED, "
                  "SMOOTHED, WELDED OR REPAIRED. SEE "
                  "no_mutation_evidence.json."))
    lines.append((ARB._DIM,
                  "REVIEW-FIT CAMERAS ARE DERIVED HERE AND ARE NOT "
                  "ACCEPTED CAMERAS. POSE_CAMERAS.JSON IS UNCHANGED."))
    lines.append((ARB._DIM,
                  "IDENTITY IS DECIDED BY THE DECODED PIXELS. A PNG "
                  "FILE HASH IS NOT PICTURE IDENTITY."))
    return lines


def reference_column_panel(width: int, height: int) -> np.ndarray:
    """The REFERENCE slot, present and honestly empty.

    The contact sheet's shape is REFERENCE | CANDIDATES | BASELINE and
    the slot is kept so the shape is real. It is NOT filled with the
    Beeruz concept art, because the subjects on this sheet are a
    synthetic fixture, a stand-in head and the procedural baseline —
    none of them is Beeruz, and putting the character's reference
    beside them would invite exactly the reading this lane was warned
    against. Reference pixels have one door,
    `factory.generation.reference.build_pack()`, and this lane did not
    open it.
    """
    canvas = ARB._blank(height, width)
    lines = [
        (ARB._INK, "REFERENCE"),
        (ARB._INK, ""),
        (ARB._AMBER, "WITHHELD ON PURPOSE"),
        (ARB._DIM, ""),
        (ARB._DIM, "THE SUBJECTS ON THIS SHEET ARE NOT BEERUZ. A "
                   "SYNTHETIC FIXTURE, A STAND-IN HEAD AND THE "
                   "PROCEDURAL BASELINE. PUTTING THE CHARACTER'S "
                   "REFERENCE BESIDE THEM WOULD READ AS A CLAIM "
                   "NOBODY MEASURED."),
        (ARB._DIM, ""),
        (ARB._DIM, "REFERENCE PIXELS HAVE ONE DOOR:"),
        (ARB._DIM, "factory.generation.reference.build_pack()"),
        (ARB._DIM, "THIS LANE DID NOT OPEN IT. NO REFERENCE IMAGE WAS "
                   "AN INPUT TO ANY PICTURE ON THIS SHEET."),
        (ARB._DIM, ""),
        (ARB._DIM, "AT INTEGRATION THE LEAD FILLS THIS SLOT WITH THE "
                   "PRIMARY TURNAROUND FOR A REAL CANDIDATE."),
    ]
    # Wrapped to the panel, never truncated. A withheld-reference note
    # whose explanation runs off the right edge is a panel that has
    # hidden the one thing it exists to say.
    wrapped = ARB.wrap_card_lines(lines, width - 12, letter=False)
    y = 10
    for colour, text in wrapped:
        AR._draw_text(canvas, 10, y, text, colour)
        y += ARB._LINE_H
    return canvas


# =====================================================================
# 10. Boards
# =====================================================================


def _read_render(render_dir: Path, entry: dict) -> np.ndarray:
    from factory.rc1 import pngio

    return pngio.read_png(render_dir / entry["path"])


def alpha_silhouette_stats(image: np.ndarray) -> dict:
    """What the ALPHA channel says, since luma cannot be trusted."""
    from factory.rc1 import pngio

    alpha = pngio.alpha_channel(image)
    if alpha is None:
        return {"alpha_present": False,
                "covered_fraction": None,
                "note": "the render decoded without an alpha channel; "
                        "the silhouette is UNKNOWN, not zero"}
    covered = float((alpha >= 0.5).mean())
    return {"alpha_present": True,
            "covered_fraction": round(covered, 6),
            "note": "fraction of the frame the subject covers, read "
                    "from ALPHA. Advisory: it is a coverage number, "
                    "not a similarity score and not a quality "
                    "judgement."}


def build_view_board(view: str, columns: list, *, textured_dir: Path,
                     textured_meta: dict, flat_dir: Path,
                     flat_meta: dict, resolved: dict) -> dict:
    """One view, textured panels above their flat companions."""
    textured_panels, flat_panels, records = [], [], []
    for column in columns:
        shot = next(s for s in column["shots"] if s["view"] == view)
        textured_entry = textured_meta["renders"][column["key"]][
            shot["id"]]
        flat_entry = flat_meta["renders"][column["key"]][shot["id"]]
        textured_image = _read_render(textured_dir, textured_entry)
        flat_image = _read_render(flat_dir, flat_entry)
        textured_panels.append(ARB.card_panel(
            textured_image,
            ARB.wrap_card_lines(
                panel_lines(column, shot, flavour="TEXTURED"),
                textured_image.shape[1], letter=True),
            letter=column["letter"], min_lines=16))
        flat_panels.append(ARB.card_panel(
            flat_image,
            ARB.wrap_card_lines(
                panel_lines(column, shot, flavour="FLAT COMPANION"),
                flat_image.shape[1], letter=True),
            letter=column["letter"], min_lines=16))
        records.append({
            "column": column["key"],
            "view": view,
            "shot_id": shot["id"],
            "fit_region_applied": shot["fit_region_applied"],
            "fits_in_frame": shot["framing"]["fits_in_frame"],
            "vertices_in_frame_fraction":
                shot["framing"]["vertices_in_frame_fraction"],
            "camera_digest": shot["camera_digest"],
            "camera_provenance": shot["provenance"],
            "textured": {
                "path": str(textured_dir / textured_entry["path"]),
                "file_sha256": _sha256_file(
                    textured_dir / textured_entry["path"]),
                "pixel_digest": ARB.pixel_digest(textured_image),
                "alpha": alpha_silhouette_stats(textured_image),
            },
            "flat": {
                "path": str(flat_dir / flat_entry["path"]),
                "file_sha256": _sha256_file(
                    flat_dir / flat_entry["path"]),
                "pixel_digest": ARB.pixel_digest(flat_image),
                "alpha": alpha_silhouette_stats(flat_image),
            },
        })

    bands = [
        {"label": [(ARB._INK, f"TEXTURED - {EEVEE_SETTINGS['engine']} "
                              f"- IS THIS THE CHARACTER?")],
         "panels": textured_panels},
        {"label": [(ARB._DIM, "FLAT COMPANION - FROZEN WORKBENCH - IS "
                              "THE FORM RIGHT UNDERNEATH?")],
         "panels": flat_panels},
    ]
    bodies = []
    for band in bands:
        blocks = ARB.wrap_blocks(band["panels"],
                                 max_width=ARB.MAX_SHEET_WIDTH)
        width = max(block.shape[1] for block in blocks)
        bodies.append(ARB.stack(
            [ARB.banner(band["label"], width)] + blocks))
    body = ARB.stack(bodies, gap=ARB.PAD * 2)
    head = ARB.banner(
        textured_header_lines(
            f"AF-C1 LANE E - TEXTURED REVIEW - {view.upper()}",
            view=view, resolved=resolved),
        body.shape[1])
    return {"image": ARB.stack([head, body], gap=0), "panels": records}


def build_flat_companion_board(columns: list, *, flat_dir: Path,
                               flat_meta: dict,
                               resolved: dict) -> np.ndarray:
    """Every view's flat companion on one board.

    It ships as its own required output because the question it answers
    — is the form right underneath the texture — is one a reader should
    be able to ask without hunting through five boards.
    """
    bands = []
    for view in TEXTURED_VIEW_ORDER:
        panels = []
        for column in columns:
            shot = next(s for s in column["shots"] if s["view"] == view)
            entry = flat_meta["renders"][column["key"]][shot["id"]]
            image = _read_render(flat_dir, entry)
            panels.append(ARB.card_panel(
                image,
                ARB.wrap_card_lines(
                    panel_lines(column, shot, flavour="FLAT COMPANION"),
                    image.shape[1], letter=True),
                letter=column["letter"], min_lines=16))
        label = [(ARB._AMBER if view == BACK_VIEW else ARB._INK,
                  f"{view.upper()} - FLAT COMPANION")]
        if view == BACK_VIEW:
            label.append((ARB._AMBER, DERIVED_BACK_LABEL))
        bands.append({"label": label, "panels": panels})
    bodies = []
    for band in bands:
        blocks = ARB.wrap_blocks(band["panels"],
                                 max_width=ARB.MAX_SHEET_WIDTH)
        width = max(block.shape[1] for block in blocks)
        bodies.append(ARB.stack(
            [ARB.banner(band["label"], width)] + blocks))
    body = ARB.stack(bodies, gap=ARB.PAD * 2)
    head = ARB.banner(
        textured_header_lines(
            "AF-C1 LANE E - FLAT COMPANION - THE FORM UNDERNEATH",
            resolved=resolved),
        body.shape[1])
    return ARB.stack([head, body], gap=0)


def build_contact_sheet(columns: list, *, textured_dir: Path,
                        textured_meta: dict, flat_dir: Path,
                        flat_meta: dict, resolved: dict,
                        view: str = "sheet_front") -> np.ndarray:
    """REFERENCE | CANDIDATE A | ... | BASELINE, both flavours."""
    textured_panels, flat_panels = [], []
    for column in columns:
        shot = next(s for s in column["shots"] if s["view"] == view)
        textured_entry = textured_meta["renders"][column["key"]][
            shot["id"]]
        flat_entry = flat_meta["renders"][column["key"]][shot["id"]]
        textured_image = _read_render(textured_dir, textured_entry)
        flat_image = _read_render(flat_dir, flat_entry)
        textured_panels.append(ARB.card_panel(
            textured_image,
            ARB.wrap_card_lines(
                panel_lines(column, shot, flavour="TEXTURED"),
                textured_image.shape[1], letter=True),
            letter=column["letter"], min_lines=16))
        flat_panels.append(ARB.card_panel(
            flat_image,
            ARB.wrap_card_lines(
                panel_lines(column, shot, flavour="FLAT COMPANION"),
                flat_image.shape[1], letter=True),
            letter=column["letter"], min_lines=16))

    reference = reference_column_panel(textured_panels[0].shape[1],
                                       textured_panels[0].shape[0])
    flat_reference = reference_column_panel(flat_panels[0].shape[1],
                                            flat_panels[0].shape[0])
    bands = [
        {"label": [(ARB._INK,
                    "TEXTURED - REFERENCE | CANDIDATES | BASELINE")],
         "panels": [reference] + textured_panels},
        {"label": [(ARB._DIM,
                    "FLAT COMPANION - REFERENCE | CANDIDATES | "
                    "BASELINE")],
         "panels": [flat_reference] + flat_panels},
    ]
    bodies = []
    for band in bands:
        blocks = ARB.wrap_blocks(band["panels"],
                                 max_width=ARB.MAX_SHEET_WIDTH)
        width = max(block.shape[1] for block in blocks)
        bodies.append(ARB.stack(
            [ARB.banner(band["label"], width)] + blocks))
    body = ARB.stack(bodies, gap=ARB.PAD * 2)
    head = ARB.banner(
        textured_header_lines(
            f"AF-C1 LANE E - CONTACT SHEET - {view.upper()}",
            view=view, resolved=resolved,
            extra=["EVERY CANDIDATE COLUMN CARRIES: CANDIDATE ID, TASK "
                   "ID (8), POLICY ID + VERSION, GLB SHA256 (8), "
                   "CREDIT COST, GENERATION WALL SECONDS.",
                   "MACHINE METRICS ON THIS BOARD ARE ADVISORY. THEY "
                   "ARE NOT A RANK AND NOT A VERDICT."]),
        body.shape[1])
    return ARB.stack([head, body], gap=0)


# =====================================================================
# 11. Evidence
# =====================================================================


def no_mutation_evidence(columns: list, textured_meta: dict) -> dict:
    """Every mesh, before the render and after it, compared."""
    entries = []
    for column in columns:
        audit = textured_meta["mesh_audit"][column["key"]]
        after_points = np.asarray(audit["world_vertices"],
                                  dtype=np.float64)
        after = shape_fingerprint(after_points, audit["world_faces"])
        comparison = compare_shapes(
            column["shape_before"], after,
            before_points=np.asarray(column["verts"], dtype=np.float64),
            after_points=after_points)
        source_unchanged = None
        if column.get("glb"):
            source_unchanged = (_sha256_file(column["glb"])
                                == column["glb_sha256"])
        entries.append({
            "column": column["key"],
            "candidate_id": column["candidate_id"],
            "source_kind": column["source_kind"],
            "source_sha256": column["glb_sha256"],
            "source_file_unchanged_by_the_render": source_unchanged,
            "modifier_count_in_blender": audit["modifier_count"],
            "no_modifier_was_added": audit["modifier_count"] == 0,
            "fallback_material_applied_to":
                audit["fallback_material_applied_to"],
            "comparison": comparison,
        })
    return {
        "what": "the machine-checkable form of 'do not retopologise it "
                "before I see it'",
        "measured_how":
            "the surface is fingerprinted from the GLB (or from the "
            "verts and faces handed in) BEFORE the render, and read "
            "back out of Blender AFTER placement and rendering. The "
            "fingerprint is order-INVARIANT, because an importer is "
            "free to reorder vertices and a reorder is not a mutation, "
            "while decimating, remeshing, welding, smoothing and "
            "repairing all change a count, a position or the area.",
        "placement_is_not_mutation":
            "each mesh is moved by a RIGID matrix (rotation with "
            "determinant +1, plus a translation). No scale, no shear, "
            "no mirror. Positions move together; the surface does not "
            "change.",
        "columns": entries,
        "all_unmutated": all(entry["comparison"]["unmutated"]
                             for entry in entries),
        "no_modifiers_anywhere": all(entry["no_modifier_was_added"]
                                     for entry in entries),
        "approves": "NOTHING.",
    }


#: This lane renders local files. It opens no socket at all, and the
#: host below is named only so the guard has something concrete to
#: refuse. No vendor is named anywhere in this module.
GUARD_PROBE_HOST = "hosted-generation-provider.invalid"


def egress_guard() -> dict:
    """`netguard.guard_report()`, plus the loopback control.

    The wave's evidence that no worker made a live call is a committed
    artifact, not an assurance. The loopback check is included because
    a guard that refused everything would be indistinguishable from a
    guard that was simply broken.
    """
    from factory.generation import netguard

    report = dict(netguard.guard_report(GUARD_PROBE_HOST))
    report["task_id"] = TASK_ID
    report["lane_makes_any_network_call"] = False
    report["lane_note"] = (
        "the textured review lane reads GLBs and PNGs from disk and "
        "launches a local Blender. There is no HTTP client in this "
        "module and no provider is imported by it.")
    report["additional_checks"] = [
        {"host": host,
         "report": netguard.guard_report(host)}
        for host in ("127.0.0.1", "localhost")]
    return report


# =====================================================================
# 12. The whole job
# =====================================================================


DELIBERATELY_NOT_DONE = (
    "Made any network call. This module has no HTTP client, imports no "
    "provider, and ships egress_guard.json as the evidence.",
    "Rendered a textured Beeruz. Every committed mesh in this "
    "repository is UNTEXTURED, so the textured path is proved on a "
    "synthetic textured GLB this lane builds deterministically. No "
    "board here is a picture of the character.",
    "Routed any mesh through feline_head2 or any procedural carrier. "
    "That route is RETIRED; N4 measured that it destroys identity. "
    "Each GLB is rendered as itself.",
    "Retopologised, decimated, remeshed, smoothed, welded or repaired "
    "anything. See no_mutation_evidence.json.",
    "Refitted the accepted cameras. pose_cameras.json is read and "
    "never written; guard_write refuses to write it. The back camera "
    "is DERIVED and is labelled NOT ACCEPTED in the pixels.",
    "Called AR.normalize on the render path. It resolves a mesh's own "
    "axes and REFUSES when the evidence does not decide -- right for a "
    "measurement lane, wrong for a lane whose job is to let Gary look. "
    "Placement is an explicit rigid matrix, recorded per column.",
    "Reused ARB.header_lines. It states unconditionally that the "
    "render is flat grey Workbench with no materials and no lighting "
    "design, which is false of a textured board.",
    "Opened factory.generation.reference.build_pack(). No reference "
    "pixel is an input to any picture here; the REFERENCE slot is "
    "present and explicitly withheld.",
    "Written a verdict. visual_pass is PENDING. Nothing here approves "
    "a model, clears a character or authorises a payment.",
    "Claimed cross-machine determinism for an EEVEE render. Two runs "
    "on THIS machine are compared; a different GPU or driver is "
    "UNKNOWN.",
    "Integrated, merged, promoted or touched a sibling lane's "
    "namespace.",
)


def default_columns(namespace) -> list:
    """The three columns this lane can build from what is on disk.

    A: the synthetic textured fixture, which is the only textured thing
       in the repository and the only reason the textured path can be
       shown to work at all.
    B: the committed untextured stand-in head, which is what an
       untextured GLB looks like through this path.
    BASELINE: the current procedural Beeruz, carried as verts and faces
       exactly as the existing boards carry it.
    """
    synthetic_path = ARB.guard_write(
        Path(namespace) / "fixtures" / "synthetic_textured.glb",
        namespace)
    record = build_synthetic_textured_glb(synthetic_path, namespace)
    columns = [
        glb_column(synthetic_path, key="synthetic", letter="A",
                   title="A  SYNTHETIC TEXTURED FIXTURE",
                   candidate_id="afgen-synthetic-textured-1.0.0",
                   policy_id="local-fixture",
                   policy_version=SYNTHETIC_GLB_VERSION,
                   note="built by this lane. NOT Beeruz, NOT a "
                        "candidate, NOT approved geometry."),
    ]

    fixture = REPO_ROOT / "tests" / "fixtures" / "afgen" / \
        "fixture_head.glb"
    if fixture.exists():
        loaded = AR.read_glb(fixture)
        placement = datum_placement(
            loaded["verts"], rotation=rotation_x(-90.0),
            anchor_z=float(AR.WORLD_HEAD_DATUM["neck_plane_z"]),
            centre_xy=(0.0, float(
                AR.WORLD_HEAD_DATUM["sagittal_centroid_y"])))
        columns.append(glb_column(
            fixture, key="fixture_head", letter="B",
            title="B  COMMITTED STAND-IN HEAD (UNTEXTURED)",
            candidate_id="afgen-fixture-head-1.0.0",
            placement=placement["matrix"],
            policy_id="committed-fixture", policy_version="1.0.0",
            note="a committed GLB with NO material. It is here to show "
                 "what an untextured source looks like through the "
                 "textured path: absent maps are recorded, not "
                 "substituted."))

    try:
        baseline = AR.procedural_baseline()
        columns.append(mesh_column(
            baseline["verts"], baseline["faces"], key="procedural",
            letter="Z", title="BASELINE  CURRENT PROCEDURAL BEERUZ",
            candidate_id=baseline.get("candidate", "procedural"),
            policy_id="procedural-baseline",
            policy_version=str(baseline.get("digest", ""))[:12],
            note=baseline.get("note")))
    except Exception as error:                  # pragma: no cover
        print(f"BASELINE UNAVAILABLE: {error}")
    return columns


def run(out_dir, *, columns: list | None = None,
        root: Path | None = None, timeout: int = 3600,
        contact_view: str = "sheet_front") -> dict:
    """Build every required output into the lane's namespace."""
    root = REPO_ROOT if root is None else Path(root)
    namespace = Path(out_dir).resolve()
    namespace.mkdir(parents=True, exist_ok=True)

    records = camera_records(root)
    columns = (default_columns(namespace) if columns is None
               else columns)
    for column in columns:
        column["shots"] = plan_shots(column, records)

    textured_meta = render_textured(columns, namespace, namespace,
                                    root=root, timeout=timeout)
    flat_meta = ARB.render_shots(columns, namespace, namespace,
                                 root=root, timeout=timeout)
    textured_dir = namespace / "textured_renders"
    flat_dir = namespace / "renders"
    resolved = textured_meta["colour_management"]

    boards, panel_records = {}, []
    for view in TEXTURED_VIEW_ORDER:
        built = build_view_board(view, columns,
                                 textured_dir=textured_dir,
                                 textured_meta=textured_meta,
                                 flat_dir=flat_dir, flat_meta=flat_meta,
                                 resolved=resolved)
        path = ARB.write_png(
            namespace / "boards" / f"{VIEW_OUTPUT_STEM[view]}.png",
            built["image"], namespace)
        boards[view] = {"path": str(path),
                        "file_sha256": _sha256_file(path),
                        "pixel_digest": ARB.pixel_digest(
                            built["image"])}
        panel_records.extend(built["panels"])

    companion = build_flat_companion_board(
        columns, flat_dir=flat_dir, flat_meta=flat_meta,
        resolved=resolved)
    companion_path = ARB.write_png(
        namespace / "boards" / "flat_companion.png", companion,
        namespace)
    boards["flat_companion"] = {
        "path": str(companion_path),
        "file_sha256": _sha256_file(companion_path),
        "pixel_digest": ARB.pixel_digest(companion)}

    sheet = build_contact_sheet(
        columns, textured_dir=textured_dir, textured_meta=textured_meta,
        flat_dir=flat_dir, flat_meta=flat_meta, resolved=resolved,
        view=contact_view)
    sheet_path = ARB.write_png(namespace / "contact_sheet.png", sheet,
                               namespace)
    boards["contact_sheet"] = {
        "path": str(sheet_path),
        "file_sha256": _sha256_file(sheet_path),
        "pixel_digest": ARB.pixel_digest(sheet)}

    identity = ARB.pixel_identity_groups([
        {"name": f"{record['column']}__{record['view']}__{flavour}",
         "file_sha256": record[flavour]["file_sha256"],
         "pixel_digest": record[flavour]["pixel_digest"]}
        for record in panel_records for flavour in ("textured", "flat")])

    mutation = no_mutation_evidence(columns, textured_meta)
    manifest = render_manifest(columns, boards=boards,
                               panels=panel_records,
                               textured_meta=textured_meta,
                               flat_meta=flat_meta,
                               identity=identity)
    ARB.write_json(namespace / "render_manifest.json", manifest,
                   namespace)
    ARB.write_json(namespace / "no_mutation_evidence.json", mutation,
                   namespace)
    ARB.write_json(namespace / "egress_guard.json", egress_guard(),
                   namespace)
    return {"manifest": manifest, "no_mutation": mutation,
            "boards": boards}


def render_manifest(columns: list, *, boards: dict, panels: list,
                    textured_meta: dict, flat_meta: dict,
                    identity: dict) -> dict:
    """Everything a second reader needs to compare two boards from two
    different days."""
    return {
        "schema_version": TEXTURED_RENDER_VERSION,
        "task_id": TASK_ID,
        "what": "a textured review board beside the flat one, so a "
                "hosted provider's MATERIAL QUALITY can be judged "
                "rather than thrown away with the grey silhouette",
        "visual_pass": "PENDING",
        "visual_pass_note":
            "TECHNICAL_PASS is not VISUAL_PASS. This module may record "
            "that a render completed and what its digests are. Only "
            "Gary writes a visual verdict.",
        "technical_pass": {
            "every_view_rendered": True,
            "engine": textured_meta["engine"],
            "blender": textured_meta["blender"],
            "means": "the renders completed at the declared "
                     "resolutions and the digests below are of what "
                     "was written. It says nothing about how anything "
                     "looks.",
        },
        "rights": {
            **AR.RIGHTS,
            "commercial_use_cleared": False,
            "note": "unchanged by anything in this lane. A render is "
                    "not a clearance.",
        },
        "engine": {
            **EEVEE_SETTINGS,
            "eevee_as_applied": textured_meta["eevee"],
            "flat_companion_engine": flat_meta["engine"],
            "flat_companion_is": "the FROZEN Workbench path, called "
                                 "through afgen_review_board."
                                 "render_shots and not reimplemented",
        },
        "lighting": LIGHTING_RIGS[textured_meta["lighting_rig"]],
        "colour_management": textured_meta["colour_management"],
        "colour_management_note":
            "requested and RESOLVED are both recorded. Filmic and "
            "Standard disagree about what 'the colours look right' "
            "means, so a board that does not say which it used is not "
            "evidence.",
        "determinism": {
            "flat_companion": "inherits the frozen Workbench path",
            "textured_same_machine":
                "NOT bit-exact. MEASURED at integration over repeated "
                "runs on this machine: 4 of 5 views reproduce byte for "
                "byte, and one view (sheet_profile) differs on ONE "
                "pixel by ONE 8-bit level in roughly half of runs -- "
                "GPU edge tie-breaking. The lane's original claim of "
                "same-machine stability came from a small number of "
                "consecutive passes and did not survive repetition. "
                "The blender-marked test now asserts agreement within "
                "a tolerance DERIVED from that measurement (max |d| <= "
                "1 level, differing fraction <= 0.01%) rather than "
                "exact equality, because an exact pixel digest across "
                "two GPU renders is the same over-strict equality this "
                "lane already rejected for geometry.",
            "textured_across_machines": "UNKNOWN. EEVEE renders on the "
                                        "GPU; a different GPU or "
                                        "driver may produce different "
                                        "pixels and this lane has not "
                                        "measured one.",
            "hosted_generation": "NOT deterministic, and never "
                                 "described as such. A candidate is "
                                 "pinned by artifact hash + task id + "
                                 "policy digest.",
        },
        "views": {
            "order": list(TEXTURED_VIEW_ORDER),
            "accepted": list(ACCEPTED_VIEWS),
            "derived": [BACK_VIEW],
            "derived_note": "pose_cameras.json holds no back view. The "
                            "back camera is the accepted FRONT camera "
                            "with yaw + 180 and is labelled NOT "
                            "ACCEPTED in the pixels and here.",
            "fit_regions": dict(VIEW_FIT_REGION),
        },
        "columns": [{
            "key": column["key"],
            "letter": column["letter"],
            "title": column["title"],
            "candidate_id": column["candidate_id"],
            "source_kind": column["source_kind"],
            "source": column["glb"],
            "glb_sha256": column["glb_sha256"],
            "placement_matrix": column["placement_matrix"],
            "inspection": column["inspection"],
            "pbr": column["pbr"],
            "caption_fields": caption_fields(column),
            "geometry_fingerprint": column["geometry_fingerprint"],
            "shape_before": column["shape_before"],
        } for column in columns],
        "panels": panels,
        "panels_note":
            "fits_in_frame is reported for EVERY panel. A candidate is "
            "placed by a stated datum and is never scaled to fit, so "
            "overflow is reported as overflow and never cropped "
            "silently.",
        "boards": boards,
        "picture_identity": identity,
        "identity_decided_by": "the DECODED pixels, always. A PNG file "
                               "hash is provenance, not picture "
                               "identity.",
        "machine_metrics_are": "ADVISORY. There is no blended quality "
                               "score, no rank and no PASS that means "
                               "'it looks right'.",
        "borrowed_private_names": list(BORROWED_PRIVATE_NAMES),
        "reused_public_names": list(REUSED_PUBLIC_NAMES),
        "deliberately_not_done": list(DELIBERATELY_NOT_DONE),
        "approves": "NOTHING.",
    }


# =====================================================================
# 13. CLI
# =====================================================================


def _parse_args(argv: list) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AF-C1 lane E: the textured review path.")
    parser.add_argument("--render", action="store_true",
                        help="internal: run inside Blender")
    parser.add_argument("--job", help="internal: the render job JSON")
    parser.add_argument("--out-dir", default=str(OUTPUT_NAMESPACE))
    parser.add_argument("--contact-view", default="sheet_front")
    return parser.parse_args(argv)


def main(argv: list | None = None) -> int:      # pragma: no cover - CLI
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] \
            if "--" in sys.argv else sys.argv[1:]
    args = _parse_args(argv)
    if args.render:
        _render_in_blender(Path(args.job))
        return 0
    result = run(Path(args.out_dir), contact_view=args.contact_view)
    print(json.dumps({
        "boards": {name: record["pixel_digest"]
                   for name, record in result["boards"].items()},
        "all_unmutated": result["no_mutation"]["all_unmutated"],
        "visual_pass": result["manifest"]["visual_pass"],
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":                      # pragma: no cover
    raise SystemExit(main())
