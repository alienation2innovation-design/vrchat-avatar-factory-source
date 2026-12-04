"""AF-NEURAL TIER-2 ADVISORY SILHOUETTE SCORING.

    .glb  ->  operator-stated orientation  ->  the FROZEN AF-RC1G
          pose cameras  ->  candidate coverage mask
          ->  IoU against the COMMITTED `subject` silhouettes
          ->  a number that is always printed with its blind spots

N2 deferred a scorer to N3 by name. Until now every candidate
comparison in this project has been an eyeball plus a defect count.
This module is the instrument that puts a number beside the picture.

WHAT THIS IS NOT, BEFORE ANYTHING ELSE

  * It is not a gate. Nothing here promotes, ranks, picks a champion,
    or produces an eligibility verdict. There is no `best()`, no
    `sort()`, and no PASS.
  * It detects no landmark. The concept sheet has no annotated
    landmarks, so every landmark family is UNKNOWN at this tier, and
    AF-RC1G's landmark machinery is built for the procedural head and
    is a FROZEN INPUT here.
  * It fits no camera. The cameras come out of the committed
    `factory/rc1g/data/pose_cameras.json` by value. Fitting a
    placement to raise a score would be refitting a camera by another
    name.
  * A higher score NEVER overrides an originality constraint. Beeruz
    is OWNED_ORIGINAL, `exact_reproduction=false`, and the
    protected-character constraint is ACTIVE. If the two ever point in
    different directions, originality wins and the number here is
    irrelevant.

WHY THE CANDIDATE MASK IS RASTERISED AND NOT RENDERED

The lane brief asks for the candidate's rendered ALPHA. The mask this
module scores is obtained instead from the FROZEN AF-RC1G rasteriser
(`refcamera.fill_triangles` over `rc1.camera.project`) — the same call
pair `refcamera.candidate_mask` uses to produce the number AF-RC1G
itself committed.

That is a deliberate substitution, and the reason is calibration, not
convenience:

  * `test_reproduces_committed_rc1g_iou` asserts that this module
    reproduces the `silhouette_iou` already committed in
    `pose_cameras.json`, for all four views, to the last bit. A
    Blender render cannot make that claim: it would be a SECOND
    instrument, differently calibrated, whose agreement with the
    frozen camera nobody has measured.
  * The mask lands pixel-aligned to the committed masks by
    construction, at the crop's own resolution and at the fit grid's,
    with no resampling step to argue about.
  * It needs no GPU, no Blender and no weights, so lane D cannot block
    on lane A.

The Workbench alpha trap therefore does not arise here rather than
being solved here: there is no render, no background, and no gradient
to threshold. If a later wave does want a rendered alpha, the trap is
still real — render `film_transparent=True` + RGBA and read the ALPHA
channel; the Workbench background is a vertical GRADIENT (0.377 luma
top, 0.427 bottom) and luma thresholding cannot extract a silhouette
from it.

THE CROPPING PROBLEM, WHICH IS NOT A DETAIL

The accepted cameras were calibrated to frame the PROCEDURAL head.
They crop these candidates. A silhouette IoU computed on a cropped
render is scoring a cropped shape, so this module measures the
overflow and REFUSES MECHANICALLY to present a clipped subject's score
as if it were whole: when any of the candidate's silhouette inside the
scored band falls outside the frame, the per-view record carries
`subject_integrity: "CLIPPED"`, the number appears under
`iou_of_clipped_subject`, and the plain `iou` key is ABSENT. A
consumer that reads `record["iou"]` gets nothing for a clipped
candidate, which is the point.

Lane B is building the review-fit camera that fixes this. This module
does not build a second one and does not refit the accepted one.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT),
           str(REPO_ROOT / "blender_scripts" / "authoring")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import afgen_candidate_render as acr  # noqa: E402

from factory.rc1.camera import project  # noqa: E402
from factory.rc1.contracts import file_digest  # noqa: E402
from factory.rc1.pngio import write_png  # noqa: E402
from factory.rc1g import landmarks as rc1g_landmarks  # noqa: E402
from factory.rc1g import posecamera, refcamera, silhouettes, views  # noqa: E402
from factory.rc1g.contracts import MaskKind, RC1GError, ViewId  # noqa: E402
from factory.generation import meshclean  # noqa: E402

SILHOUETTE_SCORE_VERSION = "afgen-silhouette-score-0.1.0"

TIER = ("TIER-2 ADVISORY. Tier 1 is a picture and remains a picture. "
        "This tier adds a number that informs Gary's look; it does "
        "not pre-empt it.")

APPROVES = ("NOTHING. A silhouette score is a MEASUREMENT, not an "
            "approval, not an eligibility verdict, not a ranking and "
            "not a promotion. Gary is the visual gate and the "
            "champion selector.")

REFUSES = (
    "no ranking",
    "no champion pick",
    "no PASS",
    "no eligibility verdict",
    "no promotion or merge",
    "no visual approval",
    "no landmark detection",
    "no camera fitted, refitted or written back to pose_cameras.json",
    "no geometry changed",
    "no unnamed aggregate score",
)

#: Printed BESIDE every number, in every artifact, never in a
#: footnote. A number offered without its blind spots is worse than no
#: number.
BLIND_SPOTS = (
    "A silhouette IoU is blind to EVERYTHING INSIDE THE OUTLINE. It "
    "cannot see the muzzle break, the ear-root tearing, the "
    "choppiness or the hollow wall -- the four defects Gary actually "
    "named. Two meshes with identical outlines and opposite interiors "
    "score identically here.",
    "It is blind to WALL THICKNESS. A 2.7 mm hollow membrane and a "
    "38.5 mm solid with the same outline are the same number to this "
    "instrument. Solidity is lane C's measurement, not this one.",
    "It is blind to DETACHED COMPONENTS that lie inside the outline, "
    "and it silently REWARDS detached components that lie outside it "
    "when they happen to fall on reference anatomy.",
    "It is blind to TOPOLOGY, triangle count, normals, self-"
    "intersection, and anything a retopology pass would care about.",
    "A frontal-ratio descriptor is additionally blind to PROPORTIONAL "
    "SCALING and to the PROFILE: a head twice the size with the same "
    "proportions is the same ratio, and a correct front view says "
    "nothing about chin projection or skull depth.",
    "The reference is a PAINTED ILLUSTRATION, not an orthographic "
    "photograph. Some of the residual is the painting's own "
    "perspective and stylisation and can never be driven to zero by "
    "any mesh.",
    "Every camera used here is committed at status LOW_CONFIDENCE. "
    "AF-RC1G's own note applies unchanged: a low value on a candidate "
    "known to have wrong morphology is the measurement working, not "
    "the camera failing.",
)

#: Declared exactly the way `posecamera` declares its own borrowings.
#: These are FROZEN AF-RC1G internals, read and never written. They are
#: named here so that a future change to `refcamera` breaks loudly
#: rather than silently changing what this lane's numbers mean.
BORROWED_PRIVATE_NAMES = (
    "refcamera._downsample",
    "refcamera._scored_band_row",
    "refcamera._iou",
    "refcamera._outline",
    "landmarks._draw_text",
)

RIGHTS = {
    "reference_ownership": "OWNED_ORIGINAL",
    "exact_reproduction": False,
    "commercial_use_cleared": False,
    "usable_as_training_data": False,
    "protected_character_constraint": "ACTIVE",
    "note": ("A higher similarity score NEVER overrides an "
             "originality constraint. Authorisation to measure our "
             "own source art says nothing about whether the produced "
             "character may be sold."),
}

#: The one image classified EXCLUDED_FROM_DESIGN_TARGET. No code path
#: here can reach it; `image_input_proof` proves that by hash.
EXCLUDED_IMAGE_SHA256 = ("9eac8bfff422355f8a9bb8c599680ac5e9b60a18"
                         "632679d4142985cf732cdf2c")

#: Colours mirror AF-RC1G's, and avoid GREEN throughout for the same
#: reason: the reference's eyes, tiara gems, pendant and smoke are all
#: saturated green, so a green marker is unreadable exactly where a
#: reader most needs to check the work.
_BG = (16, 16, 20)
_INK = (235, 235, 235)
_DIM = (150, 150, 150)
_REF_OUTLINE = (255, 235, 60)     # yellow  -- the committed reference
_CAND_OUTLINE = (60, 200, 255)    # cyan    -- the candidate
_CLIPPED = (255, 120, 40)         # amber   -- a clipped subject
_BAND = (120, 120, 130)

#: How far past the frame the overflow raster reaches, as a multiple of
#: the frame's own size on each side. Capped so a wildly misplaced mesh
#: cannot allocate an unbounded raster; when the cap binds, the record
#: says so instead of quietly under-reporting the overflow.
OVERFLOW_MARGIN_CAP = 3.0


class SilhouetteScoreError(RC1GError):
    """This module refused to produce a number."""


# =====================================================================
# 1. The reference side -- committed evidence, never re-extracted
# =====================================================================


def reference_evidence(view: ViewId, *, mask_root: Path | None = None,
                       camera: dict | None = None) -> dict:
    """The committed reference silhouette, on the frozen fit grid.

    Uses the same downsample, the same scored-row band and the same
    uncertain-cell exclusion AF-RC1G uses for its own committed
    `silhouette_iou`, so the two instruments are the same instrument.
    `uncertain` cells are scored by NEITHER side: the silhouette lane
    recorded them precisely because it could not decide.
    """
    view = ViewId(view)
    record = camera if camera is not None else pose_camera(view)
    frame = record["frame"]
    grid_h, grid_w = frame["grid"]
    masks = silhouettes.load_masks(view, root=mask_root)
    subject = masks["masks"][MaskKind.SUBJECT.value]
    uncertain = masks["masks"][MaskKind.UNCERTAIN.value]
    band_row = refcamera._scored_band_row(masks["sidecar"], frame)
    return {
        "view": view.value,
        "frame": frame,
        "grid": [int(grid_h), int(grid_w)],
        "crop": dict(frame["crop"]),
        "subject_grid": refcamera._downsample(subject, grid_h, grid_w),
        "uncertain_grid": refcamera._downsample(uncertain, grid_h,
                                                grid_w),
        "subject_crop": subject,
        "uncertain_crop": uncertain,
        "scored_rows": int(band_row),
        "neck_cut": dict(masks["sidecar"]["neck_cut"]),
        "mask_digest": silhouettes.mask_digest(view, MaskKind.SUBJECT,
                                               root=mask_root),
        "mask_content_digest": masks["sidecar"]["content_digest"],
        "band_note":
            "rows below the reference's own MEASURED neck cut, less a "
            "band, are scored by neither side: the painting's neck cut "
            "and a candidate's neck weld are both arbitrary with "
            "respect to anatomy and are not at the same height",
    }


def pose_camera(view: ViewId, data: dict | None = None) -> dict:
    """A committed pose camera, by value, unmodified.

    Every camera in the committed file is LOW_CONFIDENCE. That is not
    a defect and it is not hidden: it travels into every record this
    module writes.
    """
    return posecamera.pose_camera_for(ViewId(view), data)


# =====================================================================
# 2. The candidate side -- placed by a STATED rule, never by a fit
# =====================================================================


def load_mesh(glb_path, *, label: str,
              axis_convention: str = "BLENDER",
              stated_front: str | None = None,
              stated_up: str | None = None) -> dict:
    """A candidate `.glb`, carried into the factory world frame.

    Placement is delegated ENTIRELY to `meshclean.place_in_head_frame`,
    which delegates to the importer's own `normalize`. Nothing is
    fitted here: `normalize`'s transform family is the 24 proper axis
    permutations plus a stated uniform scale and datum translation, and
    a continuous residual pose is deliberately NOT fitted.

    On real neural output `normalize` refuses without operator-stated
    axes, so a caller passes `stated_front="-Y"`, `stated_up="+Z"`. The
    axes are then `STATED_BY_OPERATOR` and the frame confidence is
    whatever `normalize` reports -- in practice ESTIMATED. Every record
    says so; none of it is upgraded to MEASURED anywhere downstream.
    """
    glb_path = Path(glb_path)
    if not glb_path.exists():
        raise SilhouetteScoreError(f"no candidate mesh at {glb_path}")
    loaded = acr.load_candidate(glb_path,
                               axis_convention=axis_convention)
    placed = meshclean.place_in_head_frame(
        loaded["verts"], loaded["faces"],
        labels=loaded.get("component_labels"),
        stated_front=stated_front, stated_up=stated_up)
    if placed["world"] is None:
        raise SilhouetteScoreError(
            f"{label}: the candidate could not be placed in the head "
            f"frame -- {placed['refused']}. Absence of evidence is not "
            f"success: no score is produced for an unplaced mesh.")
    placement = placed["placement"]
    world = np.asarray(placed["world"], dtype=np.float64)
    tris = np.asarray(loaded["faces"], dtype=np.int64).reshape(-1, 3)
    return {
        "label": label,
        "kind": "NEURAL_CANDIDATE",
        "source": str(glb_path),
        "source_sha256": file_digest(glb_path),
        "source_bytes": glb_path.stat().st_size,
        "verts": world,
        "tris": tris,
        "vertex_count": int(len(world)),
        "triangle_count": int(len(tris)),
        "geometry_digest": geometry_digest(world, tris),
        "axis_convention": axis_convention,
        "axes_origin": ("STATED_BY_OPERATOR"
                        if (stated_front or stated_up)
                        else "MEASURED_BY_NORMALIZE"),
        "stated_front": stated_front,
        "stated_up": stated_up,
        "frame_confidence":
            placement.get("normalization_confidence"),
        "scale_basis": placement.get("scale_basis"),
        "placement_scale": placement.get("scale"),
        "placement_translation": placement.get("translation"),
        "subject_kind": placement.get("subject_kind"),
        "subject_kind_measured": placement.get("subject_kind_measured"),
        "world_bounds": [world.min(axis=0).tolist(),
                         world.max(axis=0).tolist()],
        "placement_note":
            "orientation and placement come from the importer's own "
            "normalize(); NOTHING here was fitted to raise a score",
    }


def procedural_baseline() -> dict:
    """`feline-head-2.0.0` on the production body, as a REFERENCE POINT.

    This is the geometry the accepted cameras were calibrated against,
    so its score is the calibration anchor: this module reproduces
    AF-RC1G's own committed `silhouette_iou` for it exactly. Building
    it here is measurement, not promotion, and it is an unapproved work
    in progress exactly as AF-RC1G says it is.
    """
    mesh = refcamera.candidate_mesh()
    world = np.asarray(mesh["verts"], dtype=np.float64)
    tris = np.asarray(mesh["silhouette_tris"], dtype=np.int64)
    return {
        "label": "PROCEDURAL",
        "kind": "PROCEDURAL_BASELINE",
        "source": "factory.rc1g.refcamera.candidate_mesh()",
        "source_sha256": None,
        "source_bytes": None,
        "verts": world,
        "tris": tris,
        "vertex_count": int(len(world)),
        "triangle_count": int(len(tris)),
        "geometry_digest": geometry_digest(world, tris),
        "candidate": mesh["candidate"],
        "mesh_digest": mesh["digest"],
        "axis_convention": "FACTORY_WORLD",
        "axes_origin": "AUTHORED",
        "stated_front": None,
        "stated_up": None,
        "frame_confidence": "AUTHORED",
        "scale_basis": "none -- this mesh IS the factory world frame",
        "placement_scale": 1.0,
        "placement_translation": [0.0, 0.0, 0.0],
        "subject_kind": "FULL_FIGURE",
        "subject_kind_measured": "FULL_FIGURE",
        "world_bounds": [world.min(axis=0).tolist(),
                         world.max(axis=0).tolist()],
        "placement_note":
            "the calibration anchor. AF-RC1G's committed "
            "silhouette_iou was measured on THIS geometry through "
            "THESE cameras, so reproducing it is what proves this "
            "instrument is the same instrument.",
        "candidate_note":
            "an unapproved work in progress; no number here approves "
            "feline-head-2.0.0",
    }


def geometry_digest(verts: np.ndarray, tris: np.ndarray) -> str:
    """SHA-256 of the PLACED geometry itself.

    A picture's file hash is not picture identity and a `.glb`'s file
    hash is not geometry identity; this is the thing a reader actually
    wants when asking whether two rows measured the same shape.
    """
    sha = hashlib.sha256()
    sha.update(np.round(np.asarray(verts, dtype=np.float64),
                        9).tobytes())
    sha.update(np.asarray(tris, dtype=np.int64).tobytes())
    return sha.hexdigest()


# =====================================================================
# 3. Rasterisation, and the overflow the accepted cameras cause
# =====================================================================


def candidate_grid(camera: dict, verts: np.ndarray, tris: np.ndarray,
                   *, height: int | None = None,
                   width: int | None = None) -> np.ndarray:
    """The candidate's coverage mask through a committed camera.

    The same `project` + `fill_triangles` pair `refcamera.candidate_
    mask` uses. `fill_triangles` CLAMPS to the raster, so this mask is
    a CLIPPED view of the candidate whenever the camera does not
    contain it -- which is precisely why `frame_overflow` exists and
    why nothing here reports an IoU without it.
    """
    frame = camera["frame"]
    grid_h, grid_w = frame["grid"]
    height = grid_h if height is None else int(height)
    width = grid_w if width is None else int(width)
    projected = project(camera["camera"], verts)
    return refcamera.fill_triangles(projected[:, 0] * width,
                                    projected[:, 1] * width,
                                    tris, height, width)


def _band_box(band: np.ndarray, margin_x: int, margin_y: int,
              grid_w: int) -> dict:
    """The UNCLIPPED bounding box of a silhouette inside the band.

    Measured on the expanded raster, so a candidate the accepted
    camera cuts off still reports its true width, and reported in
    FRAME WIDTHS so it is comparable across views of different crops.
    This is a DESCRIPTOR of the outline's extent, not a landmark:
    nothing here is named as anatomy and nothing is detected.
    """
    rows = np.flatnonzero(band.any(axis=1))
    cols = np.flatnonzero(band.any(axis=0))
    if not rows.size or not cols.size:
        return {"width_frames": None, "height_frames": None,
                "width_over_height": None,
                "note": "the silhouette is empty inside the band"}
    width = (cols[-1] - cols[0] + 1) / grid_w
    height = (rows[-1] - rows[0] + 1) / grid_w
    return {
        "u_min_frames": float((cols[0] - margin_x) / grid_w),
        "u_max_frames": float((cols[-1] + 1 - margin_x) / grid_w),
        "v_min_frames": float((rows[0] - margin_y) / grid_w),
        "v_max_frames": float((rows[-1] + 1 - margin_y) / grid_w),
        "width_frames": float(width),
        "height_frames": float(height),
        "width_over_height": float(width / height) if height else None,
        "note": "measured on the EXPANDED raster so clipping does not "
                "shrink it, in units of the frame's own width, and "
                "cut off at the bottom by the SCORED BAND -- which "
                "applies identically to the reference, so the two are "
                "comparable to each other and to nothing else. It "
                "does NOT apply the uncertain mask: an extent is a "
                "reach, and a cell nobody could decide about is still "
                "somewhere the outline got to. The IoU above does "
                "exclude those cells.",
    }


def frame_overflow(camera: dict, verts: np.ndarray, tris: np.ndarray,
                   *, scored_rows: int) -> dict:
    """How much of the candidate the accepted camera cuts off.

    Two independent readings, because one of them alone would be
    arguable:

      1. `vertices_in_frame_fraction` -- the vertex count reading, kept
         because it is the number N2 already published (0.880-0.901 on
         the front frame) and continuity is worth more than novelty.
      2. `scored_band_area_outside_fraction` -- the AREA reading, taken
         on an EXPANDED raster, restricted to the rows the score
         actually looks at. This is the one that decides
         `subject_integrity`, because geometry below the scored band is
         excluded by the band (correctly) rather than cut off by the
         camera (a defect), and the two must not be confused.

    When the expanded raster's own cap binds, `expansion_sufficient`
    is False and the area fraction is a LOWER BOUND, said out loud
    rather than quietly under-reported.
    """
    frame = camera["frame"]
    grid_h, grid_w = frame["grid"]
    aspect = float(frame["aspect"])
    projected = project(camera["camera"], verts)
    u, v = projected[:, 0], projected[:, 1]
    inside = ((u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < aspect))

    # how far out the geometry actually goes, in frames, per side
    reach = {
        "left": float(max(0.0, -u.min())),
        "right": float(max(0.0, u.max() - 1.0)),
        "top": float(max(0.0, -v.min() / aspect)),
        "bottom": float(max(0.0, (v.max() - aspect) / aspect)),
    }
    # BOTTOM reach is deliberately excluded from the expansion and from
    # the integrity decision. Geometry below the scored band is
    # EXCLUDED BY THE BAND, which is correct, and confusing that with
    # geometry CUT OFF BY THE CAMERA, which is a defect, would mark the
    # procedural avatar clipped for having a body.
    binding = max(reach["left"], reach["right"], reach["top"])
    want = min(OVERFLOW_MARGIN_CAP, binding + 0.05) if binding > 0 \
        else 0.0
    margin_x = int(np.ceil(want * grid_w))
    margin_y = int(np.ceil(want * grid_h))
    mask = refcamera.fill_triangles(u * grid_w + margin_x,
                                    v * grid_w + margin_y,
                                    tris, margin_y + grid_h,
                                    grid_w + 2 * margin_x)

    # the band the score can see: everything at or above the scored
    # band's last row, INCLUDING whatever is cut off above the crown
    band_last = margin_y + int(scored_rows)
    band = mask[:band_last + 1, :]
    in_frame = np.zeros_like(band)
    in_frame[margin_y:, margin_x:margin_x + grid_w] = True
    band_total = int(band.sum())
    band_in = int((band & in_frame).sum())
    outside = 0.0 if band_total == 0 else 1.0 - band_in / band_total

    box = _band_box(band, margin_x, margin_y, grid_w)
    band_edges = []
    if band[:, :margin_x].any():
        band_edges.append("left")
    if band[:, margin_x + grid_w:].any():
        band_edges.append("right")
    if band[:margin_y, :].any():
        band_edges.append("top")
    sufficient = bool(binding <= OVERFLOW_MARGIN_CAP)
    return {
        "vertices_in_frame_fraction": float(inside.mean()),
        "vertices_outside_frame": int((~inside).sum()),
        "scored_band_area_cells": band_total,
        "scored_band_area_in_frame_cells": band_in,
        "scored_band_area_outside_fraction": float(outside),
        "band_extent": box,
        "band_edges_crossed": band_edges,
        "frame_edges_crossed": sorted(
            k for k, value in reach.items() if value > 0.0),
        "reach_beyond_frame_in_frame_widths": reach,
        "expansion_margin_frames": float(want),
        "expansion_sufficient": sufficient,
        "expansion_note":
            ("the expanded raster contains the whole silhouette above "
             "the scored band"
             if sufficient else
             f"the candidate reaches further sideways or upward than "
             f"the {OVERFLOW_MARGIN_CAP} frame-width cap, so the area "
             f"fraction is a LOWER BOUND"),
        "bottom_note":
            "geometry below the scored band is excluded BY THE BAND, "
            "not cut off by the camera, and takes no part in "
            "subject_integrity",
        "measures": "the ACCEPTED camera's framing of this candidate, "
                    "not the candidate's quality",
    }


# =====================================================================
# 4. The score, and the mechanical refusal that guards it
# =====================================================================

INTEGRITY_WHOLE = "WHOLE"
INTEGRITY_CLIPPED = "CLIPPED"


def _band_row_in_crop(evidence: dict) -> int:
    """The scored band's last row, mapped from the fit grid to crop
    rows the way `refcamera.overlay_image` maps it."""
    grid_h = evidence["grid"][0]
    crop_h = evidence["crop"]["height"]
    row = int(round((evidence["scored_rows"] + 1) * crop_h / grid_h))
    return max(0, min(crop_h - 1, row - 1))


def score_view(view: ViewId, mesh: dict, *,
               evidence: dict | None = None,
               camera: dict | None = None,
               mask_root: Path | None = None) -> dict:
    """One mesh, one view, one number -- with its integrity attached.

    When the subject is CLIPPED the plain `iou` key is ABSENT and the
    number lives under `iou_of_clipped_subject`. That is the refusal
    the brief asks for, made mechanical: a consumer that reads `iou`
    cannot accidentally read a cropped shape's score as a whole one.
    """
    view = ViewId(view)
    camera = camera if camera is not None else pose_camera(view)
    evidence = (evidence if evidence is not None
                else reference_evidence(view, mask_root=mask_root,
                                        camera=camera))
    grid_h, grid_w = evidence["grid"]
    candidate = candidate_grid(camera, mesh["verts"], mesh["tris"])
    iou, dice, union = refcamera._iou(candidate, evidence)

    valid = np.zeros((grid_h, grid_w), dtype=bool)
    valid[:evidence["scored_rows"] + 1, :] = True
    valid &= ~evidence["uncertain_grid"]
    ref_cells = int((evidence["subject_grid"] & valid).sum())
    cand_cells = int((candidate & valid).sum())
    intersection = int((evidence["subject_grid"] & candidate
                        & valid).sum())

    overflow = frame_overflow(camera, mesh["verts"], mesh["tris"],
                              scored_rows=evidence["scored_rows"])
    clipped = overflow["scored_band_area_outside_fraction"] > 0.0
    integrity = INTEGRITY_CLIPPED if clipped else INTEGRITY_WHOLE

    # the same descriptor for the reference, measured the same way in
    # the same band, so the candidate's extent has something to be
    # read against. This is what tells a reader WHY an IoU is low; the
    # IoU alone cannot say "too wide" from "too narrow".
    ref_band = evidence["subject_grid"][:evidence["scored_rows"] + 1, :]
    ref_box = _band_box(ref_band, 0, 0, grid_w)

    # the same comparison at the crop's own resolution, so a reader can
    # see whether the number is an artefact of a 128-wide fit grid
    crop_h = evidence["crop"]["height"]
    crop_w = evidence["crop"]["width"]
    cand_crop = candidate_grid(camera, mesh["verts"], mesh["tris"],
                               height=crop_h, width=crop_w)
    # the SAME band, expressed in crop rows -- so this number differs
    # from the primary one by RESOLUTION ALONE. Using the raw neck-cut
    # row here instead would change the band as well, and the
    # "sensitivity check" would be measuring two things at once.
    band_crop = _band_row_in_crop(evidence)
    valid_crop = np.zeros((crop_h, crop_w), dtype=bool)
    valid_crop[:band_crop + 1, :] = True
    valid_crop &= ~evidence["uncertain_crop"]
    a_crop = evidence["subject_crop"] & valid_crop
    b_crop = cand_crop & valid_crop
    union_crop = int((a_crop | b_crop).sum())
    iou_crop = (int((a_crop & b_crop).sum()) / union_crop
                if union_crop else 0.0)

    record = {
        "view": view.value,
        "mesh": mesh["label"],
        "tier": TIER,
        "subject_integrity": integrity,
        "areas": {
            "reference_cells": ref_cells,
            "candidate_cells": cand_cells,
            "intersection_cells": intersection,
            "union_cells": int(union),
            "candidate_over_reference": (
                cand_cells / ref_cells if ref_cells else None),
        },
        "pixels": {
            "grid": [int(grid_h), int(grid_w)],
            "grid_cells_total": int(grid_h * grid_w),
            "scored_rows": int(evidence["scored_rows"]),
            "uncertain_cells_excluded":
                int(evidence["uncertain_grid"].sum()),
            "crop": [int(crop_h), int(crop_w)],
        },
        "dice": float(dice),
        "iou_at_crop_resolution": float(iou_crop),
        "resolution_note":
            "the fit-grid number is PRIMARY because it is the one "
            "AF-RC1G committed; the crop-resolution number uses the "
            "SAME band and the SAME uncertain exclusion, so it "
            "differs by resolution alone. It is a sensitivity check "
            "on the 128-wide grid, not a second opinion to average in",
        "framing": overflow,
        "extent_descriptors": {
            "reference": ref_box,
            "candidate": overflow["band_extent"],
            "candidate_over_reference_width": (
                overflow["band_extent"]["width_frames"]
                / ref_box["width_frames"]
                if ref_box.get("width_frames") else None),
            "candidate_over_reference_height": (
                overflow["band_extent"]["height_frames"]
                / ref_box["height_frames"]
                if ref_box.get("height_frames") else None),
            "what_this_is":
                "a bounding-box DESCRIPTOR of the two outlines in the "
                "scored band. NOT a landmark, NOT anatomy, and NOT a "
                "score: it exists so a low IoU can be read as 'too "
                "wide' or 'too narrow' instead of just 'low'.",
            "what_it_cannot_do":
                "a width/height ratio is blind to proportional "
                "scaling and to the profile; two very different "
                "shapes share a bounding box",
        },
        "camera": {
            "digest": camera["digest"],
            "camera_digest": camera["camera_digest"],
            "status": camera["status"],
            "view_role": camera["view_role"],
            "status_note":
                "every committed pose camera is LOW_CONFIDENCE; the "
                "score inherits that and is not upgraded anywhere",
        },
        "reference": {
            "mask_digest": evidence["mask_digest"],
            "mask_content_digest": evidence["mask_content_digest"],
            "neck_cut_row": int(evidence["neck_cut"]["row"]),
            "neck_cut_confidence": evidence["neck_cut"]["confidence"],
            "band_note": evidence["band_note"],
        },
        "blind_spots": list(BLIND_SPOTS),
    }
    if clipped:
        record["iou_of_clipped_subject"] = float(iou)
        record["why_no_iou"] = (
            f"{overflow['scored_band_area_outside_fraction']:.4f} of "
            f"this candidate's silhouette inside the scored band falls "
            f"OUTSIDE the accepted camera's frame "
            f"({', '.join(overflow['band_edges_crossed']) or 'no edge'}"
            f"). A silhouette IoU computed on a cropped render is "
            f"scoring a cropped shape, so the plain `iou` key is "
            f"withheld rather than offered as if the subject were "
            f"whole.")
    else:
        record["iou"] = float(iou)
    return record


def score_mesh(mesh: dict, *, view_ids=None,
               camera_data: dict | None = None,
               mask_root: Path | None = None,
               evidence_cache: dict | None = None) -> dict:
    """Every view for one mesh. No aggregate: see `combine`."""
    view_ids = list(ViewId) if view_ids is None else [
        ViewId(v) for v in view_ids]
    camera_data = (posecamera.load_pose_cameras()
                   if camera_data is None else camera_data)
    per_view: dict = {}
    for view in view_ids:
        camera = pose_camera(view, camera_data)
        if evidence_cache is not None and view.value in evidence_cache:
            evidence = evidence_cache[view.value]
        else:
            evidence = reference_evidence(view, mask_root=mask_root,
                                          camera=camera)
            if evidence_cache is not None:
                evidence_cache[view.value] = evidence
        per_view[view.value] = score_view(view, mesh,
                                          evidence=evidence,
                                          camera=camera)
    return {
        "mesh": mesh["label"],
        "kind": mesh["kind"],
        "source": mesh["source"],
        "source_sha256": mesh["source_sha256"],
        "geometry_digest": mesh["geometry_digest"],
        "vertex_count": mesh["vertex_count"],
        "triangle_count": mesh["triangle_count"],
        "placement": {
            "axis_convention": mesh["axis_convention"],
            "axes_origin": mesh["axes_origin"],
            "stated_front": mesh["stated_front"],
            "stated_up": mesh["stated_up"],
            "frame_confidence": mesh["frame_confidence"],
            "scale_basis": mesh["scale_basis"],
            "scale": mesh["placement_scale"],
            "translation": mesh["placement_translation"],
            "subject_kind": mesh["subject_kind"],
            "subject_kind_measured": mesh["subject_kind_measured"],
            "world_bounds": mesh["world_bounds"],
            "note": mesh["placement_note"],
        },
        "views": per_view,
        "approves": APPROVES,
    }


# =====================================================================
# 5. Aggregation -- only ever under a weighting the caller OWNS
# =====================================================================


def combine(per_view: dict, *, weighting_name: str, owner: str,
            weights: dict) -> dict:
    """A combined number, and only under a NAMED weighting.

    There is no default weighting and there is no hidden blended
    score. A caller that wants one number states which views it is
    combining, with what weights, and puts its own name on the result.
    Refusals are loud: an unnamed weighting, an unowned one, a weight
    set that does not exactly cover the given views, or a non-positive
    weight all raise rather than quietly normalising.

    When ANY contributing view is CLIPPED the combined value inherits
    that: it lands under `value_of_clipped_subjects` and the plain
    `value` key is absent, exactly as at the per-view level.
    """
    if not weighting_name or not str(weighting_name).strip():
        raise SilhouetteScoreError(
            "a combined number needs a NAMED weighting; there is no "
            "default and there is no hidden blended score")
    if not owner or not str(owner).strip():
        raise SilhouetteScoreError(
            "a combined number needs an OWNER: the caller that chose "
            "the weighting is accountable for it")
    if set(weights) != set(per_view):
        missing = sorted(set(per_view) - set(weights))
        extra = sorted(set(weights) - set(per_view))
        raise SilhouetteScoreError(
            f"the weighting must cover exactly the views given; "
            f"missing {missing}, unknown {extra}")
    total = 0.0
    for name, weight in sorted(weights.items()):
        value = float(weight)
        if not np.isfinite(value) or value <= 0.0:
            raise SilhouetteScoreError(
                f"weight for {name} must be positive and finite, got "
                f"{weight!r}")
        total += value

    accumulated = 0.0
    clipped: list = []
    for name, record in sorted(per_view.items()):
        value = record.get("iou", record.get("iou_of_clipped_subject"))
        if value is None:
            raise SilhouetteScoreError(
                f"{name} carries no silhouette value to combine")
        if record["subject_integrity"] == INTEGRITY_CLIPPED:
            clipped.append(name)
        accumulated += float(weights[name]) * float(value)
    combined = accumulated / total

    out = {
        "weighting_name": str(weighting_name),
        "owner": str(owner),
        "weights": {k: float(v) for k, v in sorted(weights.items())},
        "weight_total": float(total),
        "views_combined": sorted(per_view),
        "subject_integrity": (INTEGRITY_CLIPPED if clipped
                              else INTEGRITY_WHOLE),
        "clipped_views": sorted(clipped),
        "is_not": ("a rank, a gate, an eligibility verdict or a "
                   "champion pick. It is one caller's stated summary "
                   "of numbers that are each already published above."),
        "blind_spots": list(BLIND_SPOTS),
    }
    if clipped:
        out["value_of_clipped_subjects"] = float(combined)
        out["why_no_value"] = (
            f"views {sorted(clipped)} are CLIPPED by the accepted "
            f"camera, so no combination of them describes a whole "
            f"subject")
    else:
        out["value"] = float(combined)
    return out


# =====================================================================
# 6. Pictures -- so a number is never read without its shape
# =====================================================================


def _outline(mask: np.ndarray) -> np.ndarray:
    return refcamera._outline(np.asarray(mask, dtype=bool))


_CROP_CACHE: dict = {}


def _crop_rgb(view: ViewId) -> np.ndarray:
    """A view's crop of the PRIMARY sheet, decoded once.

    `silhouettes.crop_rgb` re-reads and re-decodes the whole 1448x1086
    sheet on every call, which is 3 seconds per overlay. The sheet's
    digest is verified the first time this cache is filled, so the
    cached path is strictly better evidence than the uncached one: a
    campaign that starts against one image and finishes against
    another has measured nothing.
    """
    view = ViewId(view)
    if not _CROP_CACHE:
        views.verify_sheet()
    if view.value not in _CROP_CACHE:
        _CROP_CACHE[view.value] = silhouettes.crop_rgb(view)
    return _CROP_CACHE[view.value]


def overlay(view: ViewId, mesh: dict, *, camera: dict | None = None,
            evidence: dict | None = None, zoom: int = 2,
            mask_root: Path | None = None) -> dict:
    """Candidate coverage against the committed reference silhouette.

    A LOOKING aid, at the crop's own resolution and then integer-
    magnified so no interpolation invents a boundary. The sheet's
    colours are read here and nowhere else: image appearance is not
    evidence and took no part in any number above. Nothing in this
    picture is an approval of anything.
    """
    view = ViewId(view)
    camera = camera if camera is not None else pose_camera(view)
    evidence = (evidence if evidence is not None
                else reference_evidence(view, mask_root=mask_root,
                                        camera=camera))
    rgb = _crop_rgb(view)
    height, width = rgb.shape[:2]
    canvas = np.clip(rgb * 140.0, 0, 255).astype(np.uint8)

    candidate = candidate_grid(camera, mesh["verts"], mesh["tris"],
                               height=height, width=width)
    reference = evidence["subject_crop"]
    overflow = frame_overflow(camera, mesh["verts"], mesh["tris"],
                              scored_rows=evidence["scored_rows"])
    clipped = overflow["scored_band_area_outside_fraction"] > 0.0

    canvas[_outline(reference)] = _REF_OUTLINE
    canvas[_outline(candidate)] = _CAND_OUTLINE
    if clipped:
        # mark the edges the candidate runs off, so the reader sees the
        # cropping in the picture and not only in the JSON
        for edge in overflow["band_edges_crossed"]:
            if edge == "left":
                canvas[::2, 0] = _CLIPPED
            elif edge == "right":
                canvas[::2, width - 1] = _CLIPPED
            elif edge == "top":
                canvas[0, ::2] = _CLIPPED
            elif edge == "bottom":
                canvas[height - 1, ::2] = _CLIPPED
    # the last row the SCORE looked at -- not the neck cut itself.
    # Everything below is neither side's business and must not read as
    # agreement or as disagreement.
    band = _band_row_in_crop(evidence)
    if 0 <= band < height:
        canvas[band, ::3] = _BAND

    zoom = max(1, int(zoom))
    image = np.repeat(np.repeat(canvas, zoom, axis=0), zoom, axis=1)
    return {
        "image": image,
        "legend": {
            "yellow": "the COMMITTED AF-RC1G subject silhouette",
            "cyan": "this candidate through the accepted camera",
            "amber_edge": "a frame edge the candidate runs off",
            "grey_dashes": "the last row the score looked at; below "
                           "it neither side is scored",
        },
        "clipped": bool(clipped),
        "approves": APPROVES,
    }


def _text(canvas, x, y, message, colour=_INK, scale=1):
    return rc1g_landmarks._draw_text(canvas, x, y, message, colour,
                                     scale)


_CELL = (380, 320)          # (height, width) of one picture cell
_HEADER = 40                # header strip above each picture cell
_LABEL_W = 200


def _fit(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Fit a picture into a cell without losing a one-pixel outline.

    Upscaling replicates whole pixels, so nothing is interpolated and
    no boundary is invented. DOWNSCALING TAKES A BLOCK MAXIMUM rather
    than sampling every n-th pixel: the outlines drawn here are one
    pixel wide, and `image[::2, ::2]` deletes half of them, which is
    how a reader ends up looking at a dashed silhouette and believing
    the mesh has holes in it. Block-max keeps them, at the cost of
    lightening the dimmed painting underneath -- a trade made in
    favour of the thing the picture is FOR.
    """
    src_h, src_w = image.shape[:2]
    factor = min(height / src_h, width / src_w)
    if factor >= 1.0:
        step = max(1, int(factor))
        small = np.repeat(np.repeat(image, step, axis=0), step, axis=1)
    else:
        step = int(np.ceil(1.0 / factor))
        pad_h = (-src_h) % step
        pad_w = (-src_w) % step
        padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)))
        small = padded.reshape(padded.shape[0] // step, step,
                               padded.shape[1] // step, step,
                               3).max(axis=(1, 3))
    out = np.zeros((height, width, 3), dtype=np.uint8)
    out[:, :] = _BG
    h = min(height, small.shape[0])
    w = min(width, small.shape[1])
    top = (height - h) // 2
    left = (width - w) // 2
    out[top:top + h, left:left + w] = small[:h, :w]
    return out


def score_strip(rows: list, *, title: str = "") -> np.ndarray:
    """The scores beside the shapes that earned them.

    One row per mesh, one column per view, in the order the caller
    gave them. It is NOT sorted by score: sorting by score is ranking,
    and this lane does not rank.
    """
    if not rows:
        raise SilhouetteScoreError("no rows to draw")
    view_ids = [v.value for v in ViewId]
    cell_h, cell_w = _CELL
    row_h = cell_h + _HEADER
    top_bar = 56
    blind_h = 26 * (len(BLIND_SPOTS) + 3)
    height = top_bar + row_h * len(rows) + blind_h
    width = _LABEL_W + cell_w * len(view_ids)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = _BG

    _text(canvas, 8, 8, "AFGEN N3 LANE D  TIER-2 ADVISORY SILHOUETTE "
                        "SCORE  NOT A GATE  NOT A RANKING", _INK, 2)
    _text(canvas, 8, 28, (title or "IOU VS COMMITTED AF-RC1G SUBJECT "
                          "MASKS THROUGH THE ACCEPTED (LOW-CONFIDENCE) "
                          "CAMERAS"), _DIM, 1)

    y = top_bar
    for row in rows:
        _text(canvas, 8, y + 8, row["label"], _INK, 2)
        _text(canvas, 8, y + 26, row.get("kind", ""), _DIM, 1)
        _text(canvas, 8, y + 38, row.get("note", ""), _DIM, 1)
        _text(canvas, 8, y + 50, row.get("frame", ""), _DIM, 1)
        for column, view in enumerate(view_ids):
            x = _LABEL_W + column * cell_w
            cell = row["cells"].get(view)
            if cell is None:
                _text(canvas, x + 6, y + 8, "NO DATA", _DIM, 1)
                y_pic = y + _HEADER
                canvas[y_pic:y_pic + cell_h, x:x + cell_w] = _BG
                continue
            clipped = cell["clipped"]
            colour = _CLIPPED if clipped else _INK
            _text(canvas, x + 6, y + 4, view.replace("sheet_", ""),
                  _DIM, 1)
            _text(canvas, x + 6, y + 16,
                  ("IOU(CLIPPED) %.4f" % cell["iou"]) if clipped
                  else ("IOU %.4f" % cell["iou"]), colour, 2)
            _text(canvas, x + 6, y + 32,
                  "OFF-FRAME %.1f%%  VERTS IN %.1f%%"
                  % (100.0 * cell["outside"], 100.0 * cell["inframe"]),
                  colour, 1)
            y_pic = y + _HEADER
            canvas[y_pic:y_pic + cell_h, x:x + cell_w] = _fit(
                cell["image"], cell_h, cell_w)
        y += row_h

    y += 6
    _text(canvas, 8, y, "WHAT THIS NUMBER CANNOT DO:", _CLIPPED, 2)
    y += 22
    for line in BLIND_SPOTS:
        for chunk in _wrap(line, (width - 16) // 6):
            _text(canvas, 8, y, chunk, _DIM, 1)
            y += 12
        y += 4
    _text(canvas, 8, y + 4, APPROVES.split(".")[0].upper() + ".",
          _CLIPPED, 2)
    return canvas


def _wrap(text: str, limit: int) -> list:
    words = str(text).split()
    lines: list = []
    current = ""
    for word in words:
        candidate = (current + " " + word).strip()
        if len(candidate) > limit and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


# =====================================================================
# 7. Provenance -- the exclusion proved by hash, not asserted in prose
# =====================================================================


def image_input_proof() -> dict:
    """Every image byte this module can reach, named and hashed.

    The lane reads exactly one photograph-like input: the tracked
    PRIMARY concept sheet, through `views.verify_sheet()`, and only for
    the overlay pictures. The EXCLUDED graffiti image is not reachable
    on any code path here, and this proves it by hash rather than
    claiming it in prose.
    """
    sheet = views.verify_sheet()
    inputs = [{
        "role": "PRIMARY concept sheet",
        "path": sheet["path"],
        "sha256": sheet["sha256"],
        "used_for": "overlay pictures only; no number above reads a "
                    "sheet pixel",
    }]
    for view in ViewId:
        for kind in (MaskKind.SUBJECT, MaskKind.UNCERTAIN):
            path = silhouettes.mask_path(view, kind.value)
            inputs.append({
                "role": f"committed {kind.value} mask",
                "path": str(path.relative_to(REPO_ROOT)).replace(
                    "\\", "/"),
                "sha256": file_digest(path),
                "used_for": "the score",
            })
    hashes = {entry["sha256"] for entry in inputs}
    if EXCLUDED_IMAGE_SHA256 in hashes:
        raise SilhouetteScoreError(
            "the EXCLUDED_FROM_DESIGN_TARGET image reached this lane; "
            "that is a hard stop, not a warning")
    return {
        "inputs": inputs,
        "excluded_image_sha256": EXCLUDED_IMAGE_SHA256,
        "excluded_image_was_an_input": False,
        "proof": "every image input is listed above with its own "
                 "SHA-256; none of them is the excluded hash",
        "secondary_authorisation_spent": False,
        "secondary_note":
            "Gary's one-candidate authorisation on the SECONDARY "
            "image is untouched by this lane; it reads the PRIMARY "
            "sheet only, and only for pictures",
    }


def instrument_calibration(camera_data: dict | None = None) -> dict:
    """Does this module reproduce the number AF-RC1G already committed?

    The procedural head is the geometry the accepted cameras were
    calibrated against, and `pose_cameras.json` carries its
    `silhouette_iou` for all four views. If this module cannot
    reproduce those numbers, nothing else it produces means anything,
    so the check is run and RECORDED rather than assumed.
    """
    camera_data = (posecamera.load_pose_cameras()
                   if camera_data is None else camera_data)
    published = camera_data["morphology_residual"]
    mesh = procedural_baseline()
    out: dict = {}
    for view in ViewId:
        camera = pose_camera(view, camera_data)
        evidence = reference_evidence(view, camera=camera)
        candidate = candidate_grid(camera, mesh["verts"], mesh["tris"])
        iou, dice, union = refcamera._iou(candidate, evidence)
        want = published[view.value]
        out[view.value] = {
            "measured_iou": float(iou),
            "committed_iou": float(want["silhouette_iou"]),
            "delta": float(abs(iou - want["silhouette_iou"])),
            "measured_dice": float(dice),
            "committed_dice": float(want["silhouette_dice"]),
            "measured_cells": int(union),
            "committed_cells": int(want["silhouette_scored_cells"]),
            "exact": bool(iou == want["silhouette_iou"]
                          and union == want["silhouette_scored_cells"]),
        }
    return {
        "anchor": "feline-head-2.0.0 through the committed pose "
                  "cameras, against the committed subject masks",
        "mesh_digest": mesh["mesh_digest"],
        "committed_mesh_digest": camera_data.get("mesh_digest"),
        "mesh_digest_matches":
            mesh["mesh_digest"] == camera_data.get("mesh_digest"),
        "per_view": out,
        "all_exact": all(v["exact"] for v in out.values()),
        "why": "an instrument that cannot reproduce the number its own "
               "frozen input already published is not calibrated, and "
               "every candidate number it produces would be "
               "unfalsifiable",
    }


# =====================================================================
# 8. CLI -- candidate paths are ARGUMENTS, never baked into this file
# =====================================================================
#
# The Lead re-runs this over lane A's output at integration, and lane
# A's candidates do not exist while this lane runs. So no candidate
# location appears anywhere in this module, and `--mesh LABEL=PATH` is
# the only way a candidate gets in.


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="silhouette_score",
        description="TIER-2 ADVISORY silhouette scoring. Approves "
                    "nothing, ranks nothing, promotes nothing.")
    parser.add_argument("--mesh", action="append", default=[],
                        metavar="LABEL=PATH",
                        help="a candidate .glb to score; repeatable, "
                             "scored in the order given")
    parser.add_argument("--procedural", action="store_true",
                        help="include the procedural baseline column "
                             "(the calibration anchor)")
    parser.add_argument("--axis-convention", default="BLENDER",
                        choices=("BLENDER", "RAW"),
                        help="GLB axis handling; neural provider "
                             "output is Y-up and needs BLENDER")
    parser.add_argument("--assume-front", default=None,
                        help="operator-stated front axis, e.g. -Y "
                             "(use the = form; a space-separated "
                             "value starting with a hyphen parses as "
                             "a flag)")
    parser.add_argument("--assume-up", default=None,
                        help="operator-stated up axis, e.g. +Z")
    parser.add_argument("--out", required=True,
                        help="output directory (a lane's own "
                             "namespace)")
    parser.add_argument("--overlay-zoom", type=int, default=2)
    parser.add_argument("--no-pictures", action="store_true",
                        help="skip overlays and the strip; the "
                             "pictures are required outputs, so this "
                             "is for tests only")
    return parser


def main(argv: list | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.mesh and not args.procedural:
        _parser().error("nothing to score: pass --mesh and/or "
                        "--procedural")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "overlays").mkdir(parents=True, exist_ok=True)

    camera_data = posecamera.load_pose_cameras()
    evidence_cache: dict = {}
    meshes: list = []
    if args.procedural:
        meshes.append(procedural_baseline())
    for item in args.mesh:
        if "=" not in item:
            _parser().error(f"--mesh wants LABEL=PATH, got {item!r}")
        label, _, path = item.partition("=")
        label = label.strip()
        if not label:
            _parser().error(f"--mesh {item!r} has an empty label")
        meshes.append(load_mesh(path, label=label,
                                axis_convention=args.axis_convention,
                                stated_front=args.assume_front,
                                stated_up=args.assume_up))

    scored: list = []
    rows: list = []
    overlay_files: dict = {}
    for mesh in meshes:
        record = score_mesh(mesh, camera_data=camera_data,
                            evidence_cache=evidence_cache)
        record["combined"] = combine(
            record["views"],
            weighting_name="EQUAL_WEIGHT_FOUR_VIEWS",
            owner="afgen-n3-silhouette-score (lane D)",
            weights={v.value: 1.0 for v in ViewId})
        scored.append(record)
        if args.no_pictures:
            continue
        cells: dict = {}
        for view in ViewId:
            camera = pose_camera(view, camera_data)
            picture = overlay(view, mesh, camera=camera,
                              evidence=evidence_cache[view.value],
                              zoom=args.overlay_zoom)
            name = f"{mesh['label']}_{view.value}.png"
            path = out_root / "overlays" / name
            write_png(path, picture["image"])
            overlay_files[name] = {
                "sha256": file_digest(path),
                "pixel_digest": hashlib.sha256(
                    np.ascontiguousarray(
                        picture["image"]).tobytes()).hexdigest(),
                "size": list(picture["image"].shape[:2]),
                "clipped": picture["clipped"],
            }
            view_record = record["views"][view.value]
            cells[view.value] = {
                "image": picture["image"],
                "clipped": picture["clipped"],
                "iou": view_record.get(
                    "iou", view_record.get("iou_of_clipped_subject")),
                "outside": view_record["framing"][
                    "scored_band_area_outside_fraction"],
                "inframe": view_record["framing"][
                    "vertices_in_frame_fraction"],
            }
        rows.append({
            "label": mesh["label"],
            "kind": mesh["kind"],
            "note": f"{mesh['triangle_count']} TRIS",
            "frame": f"FRAME {mesh['frame_confidence']}",
            "cells": cells,
        })

    payload = {
        "schema_version": SILHOUETTE_SCORE_VERSION,
        "tier": TIER,
        "approves": APPROVES,
        "refuses": list(REFUSES),
        "blind_spots": list(BLIND_SPOTS),
        "rights": dict(RIGHTS),
        "borrowed_private_names": list(BORROWED_PRIVATE_NAMES),
        "image_inputs": image_input_proof(),
        "calibration": instrument_calibration(camera_data),
        "cameras": {
            v.value: {
                "digest": pose_camera(v, camera_data)["digest"],
                "status": pose_camera(v, camera_data)["status"],
            } for v in ViewId},
        "pose_cameras_file_sha256": posecamera.verify_file_digest(),
        "order_note":
            "meshes appear in the order the caller passed them. This "
            "list is NOT sorted by score: sorting by score is "
            "ranking, and this lane does not rank.",
        "meshes": scored,
    }
    if not args.no_pictures:
        payload["overlays"] = overlay_files
        strip = score_strip(rows)
        strip_path = out_root / "score_strip.png"
        write_png(strip_path, strip)
        payload["score_strip"] = {
            "path": "score_strip.png",
            "sha256": file_digest(strip_path),
            "pixel_digest": hashlib.sha256(
                np.ascontiguousarray(strip).tobytes()).hexdigest(),
            "size": list(strip.shape[:2]),
        }

    scores_path = out_root / "silhouette_scores.json"
    scores_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "wrote": str(scores_path),
        "meshes": [m["mesh"] for m in scored],
        "calibration_exact": payload["calibration"]["all_exact"],
    }, indent=2))
    return 0


if __name__ == "__main__":       # pragma: no cover
    raise SystemExit(main())
