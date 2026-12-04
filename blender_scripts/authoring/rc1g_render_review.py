"""AF-RC1G render review — the human evidence pack (WAVE C).

Gary is the visual gate and his time is the scarcest resource in this
project. This driver's whole mission is to make the machine's AF-RC1G
claims **checkable by a human in under a minute**: whether the
annotations landed on the right anatomy, whether the silhouettes
excluded the earrings, whether the accepted pose cameras really
reproduce the reference viewpoints, and where the current head
actually differs from the concept.

    # the pack, in the project interpreter (numpy only)
    python blender_scripts/authoring/rc1g_render_review.py

    # optional shaded renders first, under the pinned Blender
    "C:/Tools/Blender/4.5.12/blender.exe" --background --factory-startup \
        --python blender_scripts/authoring/rc1g_render_review.py \
        -- --stage render

THIS PACK HAS NO AESTHETIC AUTHORITY. It reports and it shows. It does
not say any head is good, publishing it approves nothing, and
`feline-head-2.0.0` remains an unapproved WIP with LB-3 BLOCKED.

WHAT IT IS BUILT FROM, AND WHY IT DOES NOT RECOMPUTE

Every number on every board is re-reported from a frozen, committed
artefact — `factory/rc1g/data/pixel_targets.json`,
`factory/rc1g/data/pose_cameras.json`,
`factory/rc1g/data/reference_landmarks.json` and
`factory/rc1g/data/reference_masks/`. The pack rasterises pictures of
those numbers; it does not re-derive them. Where a picture and a
number could drift apart, the driver ASSERTS they agree
(`_agreement_checks`) and records the check in `result.json`, so a
board that disagrees with the data it illustrates is a hard failure
rather than a pretty lie.

THE CAMERA CORRECTION (docs/rc1g/WAVE-C-DESIGN.md)

Every camera rendered through here comes from the ACCEPTED
`factory/rc1g/data/pose_cameras.json` via `posecamera.py`.
`reference_cameras.json` was REJECTED by Gary's Wave-B visual gate for
geometry-driving use and is not loaded anywhere in this module — not
even for a side-by-side, because the rejected pose is already recorded
inside the accepted file's own `old_vs_new` block, which is provenance
rather than a second instrument.

`sheet_three_quarter` is `RESTRICTED_DIAGNOSTIC` for EVERY region. Its
yaw is +80.000 deg AT_BOUND against a free-anchor optimum of -24.35
deg: the prior is holding it, not the evidence. Every three-quarter
board carries a visible restriction strip.

NO VIEW IS AVERAGED WITH ANOTHER. There is no pooled IoU, no pooled
landmark error and no single headline convergence number anywhere in
this pack. A cross-view conflict is drawn as a conflict with both
values, never as a midpoint.

UNKNOWN IS NOT SUCCESS. 131 of 256 frozen targets are UNKNOWN. Every
unmeasured cell in this pack is drawn as HATCHED grey — the AF-RC1
"UNKNOWN grey", given a stripe so it can never be mistaken at a glance
for the flat agreement grey — and the counts are printed per region
and per view.

BORROWED PRIVATE NAMES

Drawing helpers are borrowed from the modules that own them, so the
pack draws with the same pen as the lanes it illustrates rather than a
second, subtly different one. `posecamera.BORROWED_PRIVATE_NAMES`
establishes this pattern; ours are declared in `BORROWED_PRIVATE_NAMES`
below and are read-only uses.

RIGHTS

Beeruz is OWNED_ORIGINAL, exact_reproduction=false, commercial NOT
cleared, protected-character constraint ACTIVE. `assets/` is
NEVER_OWNABLE: the concept sheet is read through the frozen view
registry and is never copied into the pack as a file. The
EXCLUDED_FROM_DESIGN_TARGET graffiti image is never loaded, never
referenced as a target, and appears on no code path here.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

from factory.rc1 import pngio  # noqa: E402
from factory.rc1.contracts import Region, file_digest  # noqa: E402
from factory.rc1g import landmarks as lm  # noqa: E402
from factory.rc1g import posecamera, refcamera, silhouettes, views  # noqa: E402
from factory.rc1g.contracts import (  # noqa: E402
    VIEW_ORDER, MaskKind, ViewId,
)

try:                                                 # pragma: no cover
    import bpy
except ImportError:
    bpy = None

RENDER_REVIEW_VERSION = "rc1g-render-review-0.1.0"

NAMESPACE_PARTS = ("builds", "_review", "rc1g-reference-grounding")
DEFAULT_OUT = REPO_ROOT.joinpath(*NAMESPACE_PARTS)

#: Read-only uses of another module's private helpers, declared rather
#: than hidden. The alternative is a second drawing implementation that
#: can silently disagree with the one the lanes used.
BORROWED_PRIVATE_NAMES = (
    "landmarks._draw_text",
    "landmarks._draw_marker",
    "refcamera._outline",
    "refcamera._segment",
    "refcamera._iou",
    "refcamera._downsample",
    "refcamera._extremum_points",
)

#: short name -> ViewId, matching the artefact filenames in the brief
VIEW_SLUG = {
    "front": ViewId.SHEET_FRONT,
    "threequarter": ViewId.SHEET_THREE_QUARTER,
    "profile": ViewId.SHEET_PROFILE,
    "closeup": ViewId.SHEET_CLOSEUP,
}
SLUG_OF = {view: slug for slug, view in VIEW_SLUG.items()}

#: The one view whose every region is RESTRICTED_DIAGNOSTIC.
RESTRICTED_VIEW = ViewId.SHEET_THREE_QUARTER
RESTRICTION_STRIP = (
    "RESTRICTED DIAGNOSTIC - EVERY REGION",
    "SHOWN BECAUSE HIDING EVIDENCE IS WORSE.",
    "NEVER JUDGE CONVERGENCE BY THIS BOARD.",
)

# ---------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------

_BG = (16, 16, 20)
_INK = (235, 235, 235)
_DIM = (150, 150, 150)
_RULE = (90, 90, 100)

#: AF-RC1's overlay legend, kept identical on purpose
_AGREE = (150, 150, 155)          # both silhouettes agree
_REF_ONLY = (60, 110, 220)        # reference only: candidate missing mass
_CAND_ONLY = (220, 70, 60)        # candidate only: candidate extra mass

#: UNKNOWN keeps AF-RC1's grey but is HATCHED. Flat grey next to
#: agreement grey is exactly the confusion the brief forbids.
_UNKNOWN = (90, 90, 96)
_UNKNOWN_STRIPE = (55, 55, 60)

_REF_OUTLINE = (255, 235, 60)     # yellow
_CAND_OUTLINE = (80, 210, 255)    # cyan
_WARN = (255, 90, 90)
_RESTRICT = (255, 150, 40)        # amber
_GOOD = (170, 210, 170)

#: Region colours. Green is avoided throughout: the reference's eyes,
#: tiara gems, necklace pendant and smoke are all saturated green and
#: are not separable by hue, so a green marker sits invisibly on top of
#: the pixels a reader most needs to check.
_REGION_COLOUR = {
    "cranium": (255, 180, 60),
    "brow": (200, 200, 120),
    "eyes": (140, 200, 255),
    "nose": (255, 230, 120),
    "muzzle": (255, 120, 220),
    "whisker_pads": (190, 150, 255),
    "mouth": (255, 140, 140),
    "jaw": (200, 120, 255),
    "chin": (120, 180, 255),
    "ears": (255, 60, 60),
    "neck": (140, 140, 160),
}
REGION_ORDER = tuple(r.value for r in Region)

#: The 5x7 font carries no other glyphs, so text is folded into it
#: deliberately rather than degrading into a wall of '?' boxes.
_SAFE = {
    "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
    "\u201c": "'", "\u201d": "'", "\u00d7": "X", "\u00b0": " DEG",
    "\u2265": "=+", "\u2264": "=-", "[": "(", "]": ")", "{": "(",
    "}": ")", "<": "-", ">": "-", "|": "/", "*": "+", "#": "N",
    "!": ".", '"': "'", "&": "+", ";": ",", "@": "AT", "$": "S",
    "~": "-", "^": "-", "\\": "/",
}


def _safe(text) -> str:
    """Fold a string into the glyph set `landmarks._draw_text` owns."""
    out = []
    for char in str(text).upper():
        out.append(_SAFE.get(char, char))
    text = "".join(out)
    return "".join(c if c in lm._GLYPHS else "?" for c in text)


# ---------------------------------------------------------------------
# Canvas primitives
# ---------------------------------------------------------------------


def _blank(height: int, width: int, colour=_BG) -> np.ndarray:
    canvas = np.zeros((int(height), int(width), 3), dtype=np.uint8)
    canvas[:, :] = colour
    return canvas


def _text(canvas, x, y, string, colour, scale=1) -> int:
    return lm._draw_text(canvas, int(x), int(y), _safe(string), colour,
                         int(scale))


def _text_width(string, scale) -> int:
    return len(_safe(string)) * 6 * int(scale)


def _lines_block(canvas, lines, x=8, y=8, scale=2, colour=_INK,
                 leading=3) -> int:
    """Draw (text, colour) pairs or plain strings down the canvas."""
    for line in lines:
        if isinstance(line, tuple):
            body, ink = line[0], line[1]
            size = line[2] if len(line) > 2 else scale
        else:
            body, ink, size = line, colour, scale
        if body:
            _text(canvas, x, y, body, ink, size)
        y += 8 * int(size) + leading
    return y


def _measure(lines, scale=2, leading=3) -> tuple:
    height = 0
    width = 0
    for line in lines:
        if isinstance(line, tuple):
            body = line[0]
            size = line[2] if len(line) > 2 else scale
        else:
            body, size = line, scale
        height += 8 * int(size) + leading
        width = max(width, _text_width(body, size))
    return height, width


def _panel(lines, *, scale=2, height=None, width=None,
           pad=10) -> np.ndarray:
    """A text-only cell, sized to its content unless told otherwise."""
    text_h, text_w = _measure(lines, scale)
    canvas = _blank(max(height or 0, text_h + 2 * pad),
                    max(width or 0, text_w + 2 * pad))
    _lines_block(canvas, lines, pad, pad, scale)
    _border(canvas)
    return canvas


def _border(canvas, colour=_RULE) -> None:
    canvas[:2, :] = colour
    canvas[-2:, :] = colour
    canvas[:, :2] = colour
    canvas[:, -2:] = colour


def _caption(image, lines, *, scale=2, pad=10) -> np.ndarray:
    """A picture with its caption in a strip ABOVE it, never over it.

    Text drawn on top of the reference painting obscures the one thing
    the reader came to look at, and sizing type in final pixels means a
    170-pixel crop and a 425-pixel crop caption at the same legibility.
    """
    image_h, image_w = (0, 0) if image is None else image.shape[:2]
    text_h, text_w = _measure(lines, scale)
    width = max(image_w, text_w + 2 * pad) + 2 * pad
    height = text_h + image_h + 3 * pad
    canvas = _blank(height, width)
    _lines_block(canvas, lines, pad, pad, scale)
    if image is not None:
        top = text_h + 2 * pad
        left = (width - image_w) // 2
        canvas[top:top + image_h, left:left + image_w] = image
    _border(canvas)
    return canvas


def _hstack(images, gap=10) -> np.ndarray:
    images = [i for i in images if i is not None]
    height = max(i.shape[0] for i in images)
    width = sum(i.shape[1] for i in images) + gap * (len(images) - 1)
    canvas = _blank(height, width)
    x = 0
    for image in images:
        canvas[:image.shape[0], x:x + image.shape[1]] = image
        x += image.shape[1] + gap
    return canvas


def _vstack(images, gap=10) -> np.ndarray:
    images = [i for i in images if i is not None]
    width = max(i.shape[1] for i in images)
    height = sum(i.shape[0] for i in images) + gap * (len(images) - 1)
    canvas = _blank(height, width)
    y = 0
    for image in images:
        canvas[y:y + image.shape[0], :image.shape[1]] = image
        y += image.shape[0] + gap
    return canvas


def _zoom(image, factor: int) -> np.ndarray:
    factor = max(1, int(factor))
    return np.repeat(np.repeat(image, factor, axis=0), factor, axis=1)


def _fit_to(image, height: int, width: int) -> np.ndarray:
    """Nearest-neighbour resample to an exact size.

    The shaded render's frame covers the reference crop rectangle
    exactly, so resampling it to the crop's own displayed size puts the
    two pictures in the SAME frame at the SAME scale. A reviewer
    comparing a big render against a small crop is comparing two
    magnifications, which is how a shape difference gets mistaken for a
    size difference.
    """
    source_h, source_w = image.shape[:2]
    rows = (np.arange(int(height)) * source_h) // int(height)
    cols = (np.arange(int(width)) * source_w) // int(width)
    return image[rows[:, None], cols[None, :]]


def _hatch(canvas, mask, base=_UNKNOWN, stripe=_UNKNOWN_STRIPE,
           period=8) -> None:
    """Paint `mask` as diagonally striped UNKNOWN grey."""
    if not mask.any():
        return
    rows, cols = np.mgrid[0:canvas.shape[0], 0:canvas.shape[1]]
    band = ((rows + cols) % period) < (period // 2)
    canvas[mask & band] = stripe
    canvas[mask & ~band] = base


def _ramp(value: float) -> tuple:
    """AF-RC1's deterministic cool-to-hot ramp, unchanged."""
    value = max(0.0, min(1.0, float(value)))
    if value < 0.5:
        t = value / 0.5
        return (int(40 + 60 * t), int(90 + 130 * t), int(200 - 60 * t))
    t = (value - 0.5) / 0.5
    return (int(100 + 155 * t), int(220 - 190 * t), int(140 - 120 * t))


def _restriction_banner(width: int) -> np.ndarray:
    lines = [(line, _RESTRICT, 2) for line in RESTRICTION_STRIP]
    text_h, text_w = _measure(lines, 2)
    canvas = _blank(text_h + 16, max(width, text_w + 20), (60, 30, 10))
    _lines_block(canvas, lines, 10, 8, 2)
    canvas[:3, :] = _RESTRICT
    canvas[-3:, :] = _RESTRICT
    return canvas


# ---------------------------------------------------------------------
# Frozen inputs — loaded once, never rebuilt
# ---------------------------------------------------------------------


class Frozen:
    """Every committed artefact the pack draws, plus its digest."""

    def __init__(self) -> None:
        self.sheet = views.verify_sheet()
        self.landmarks = lm.load_landmarks()
        self.cameras = posecamera.load_pose_cameras()
        self.targets = _load_targets()
        self.mesh = refcamera.candidate_mesh()
        self.digests = {
            "assets/reference (PRIMARY concept sheet)":
                self.sheet["sha256"],
            "factory/rc1g/data/reference_landmarks.json":
                file_digest(lm.DATA_PATH),
            "factory/rc1g/data/pose_cameras.json":
                file_digest(posecamera.DATA_PATH),
            "factory/rc1g/data/pixel_targets.json":
                file_digest(_TARGETS_PATH),
            "candidate mesh (feline-head-2.0.0 on the production body)":
                self.mesh["digest"],
        }
        for view in VIEW_ORDER:
            self.digests[f"reference_masks/{view.value}_subject.png"] = \
                file_digest(silhouettes.mask_path(view,
                                                  MaskKind.SUBJECT.value))
        self._evidence: dict = {}
        self._masks: dict = {}

    def camera(self, view: ViewId) -> dict:
        return self.cameras["views"][ViewId(view).value]

    def morphology(self, view: ViewId) -> dict:
        return self.cameras["morphology_residual"][ViewId(view).value]

    def residual(self, view: ViewId) -> dict:
        return self.targets["silhouette_residuals"][ViewId(view).value]

    def evidence(self, view: ViewId) -> dict:
        view = ViewId(view)
        if view.value not in self._evidence:
            self._evidence[view.value] = refcamera.reference_evidence(view)
        return self._evidence[view.value]

    def masks(self, view: ViewId) -> dict:
        view = ViewId(view)
        if view.value not in self._masks:
            self._masks[view.value] = silhouettes.load_masks(view)
        return self._masks[view.value]


_TARGETS_PATH = (REPO_ROOT / "factory" / "rc1g" / "data"
                 / "pixel_targets.json")


def _load_targets() -> dict:
    return json.loads(_TARGETS_PATH.read_text(encoding="utf-8"))


def _crop_u8(view: ViewId, dim: float = 1.0) -> np.ndarray:
    rgb = silhouettes.crop_rgb(ViewId(view))
    return np.clip(rgb * 255.0 * dim, 0, 255).astype(np.uint8)


def _crop_zoom(view: ViewId) -> int:
    """Enough magnification that a 170-pixel crop is readable."""
    return {"sheet_front": 4, "sheet_three_quarter": 4,
            "sheet_profile": 4, "sheet_closeup": 2}[ViewId(view).value]


def _candidate_crop_mask(frozen: Frozen, view: ViewId) -> np.ndarray:
    """The candidate silhouette through the ACCEPTED pose camera, drawn
    at the crop's own resolution.

    The scored measurement lives on the 128-wide fit grid; this is the
    same projection sampled finer, purely so the outline reads.
    """
    from factory.rc1.camera import project

    record = frozen.camera(view)
    crop = record["frame"]["crop"]
    height, width = crop["height"], crop["width"]
    projected = project(record["camera"], frozen.mesh["verts"])
    return refcamera.fill_triangles(projected[:, 0] * width,
                                   projected[:, 1] * width,
                                   frozen.mesh["silhouette_tris"],
                                   height, width)


# ---------------------------------------------------------------------
# Agreement checks — the pictures must match the numbers they show
# ---------------------------------------------------------------------


def _agreement_checks(frozen: Frozen) -> dict:
    """Verify that what this pack draws reproduces the frozen data.

    A board is only evidence if it is the same measurement. Each check
    is recorded in `result.json`; any failure is reported, never
    smoothed over.
    """
    checks = []
    for view in VIEW_ORDER:
        record = frozen.camera(view)
        evidence = frozen.evidence(view)
        mask = refcamera.candidate_mask(record)
        iou, dice, cells = refcamera._iou(mask, evidence)
        frozen_block = frozen.residual(view)
        checks.append({
            "check": "silhouette_iou_redrawn_equals_frozen",
            "view": view.value,
            "redrawn": round(float(iou), 9),
            "frozen": frozen_block["silhouette_iou"],
            "agrees": abs(round(float(iou), 9)
                          - frozen_block["silhouette_iou"]) < 1e-9,
        })
        checks.append({
            "check": "scored_cells_redrawn_equals_frozen",
            "view": view.value,
            "redrawn": int(cells),
            "frozen": frozen_block["scored_cells"],
            "agrees": int(cells) == frozen_block["scored_cells"],
        })
        checks.append({
            "check": "dice_redrawn_equals_frozen",
            "view": view.value,
            "redrawn": round(float(dice), 9),
            "frozen": frozen_block["silhouette_dice"],
            "agrees": abs(round(float(dice), 9)
                          - frozen_block["silhouette_dice"]) < 1e-9,
        })
        checks.append({
            "check": "camera_digest_matches_pixel_targets",
            "view": view.value,
            "redrawn": record["camera_digest"],
            "frozen": frozen.targets["views"][view.value]["camera_digest"],
            "agrees": (record["camera_digest"]
                       == frozen.targets["views"][view.value]
                       ["camera_digest"]),
        })
        # every landmark residual segment this pack draws must end where
        # the frozen delta says it ends
        worst = 0.0
        for name, entry in _residual_segments(frozen, view).items():
            recorded = frozen.morphology(view)["per_landmark_detail"][
                name]["delta"]
            drawn = entry["delta"]
            worst = max(worst, abs(drawn[0] - recorded[0]),
                        abs(drawn[1] - recorded[1]))
        checks.append({
            "check": "landmark_residual_segments_match_frozen_delta",
            "view": view.value,
            "worst_absolute_difference": round(float(worst), 12),
            "agrees": worst < 1e-9,
        })
    checks.append({
        "check": "no_pooled_number_is_produced",
        "frozen": frozen.targets["silhouette_residuals"]["pooled"],
        "agrees": frozen.targets["silhouette_residuals"]["pooled"] is None,
        "note": "silhouette_residuals.pooled is null in the frozen data "
                "and this pack computes no pooled quantity of any kind",
    })
    checks.append({
        "check": "rejected_reference_cameras_never_loaded",
        "agrees": "factory.rc1g.data.reference_cameras" not in sys.modules
                  and not any("reference_cameras" in name
                              for name in sys.modules),
        "note": "reference_cameras.json was REJECTED for geometry-driving "
                "use by the Wave-B visual gate and is not read here",
    })
    checks.append({
        "check": "f1_defect_path_not_reached",
        "agrees": "factory.rc1.targets" not in sys.modules,
        "note": "F1 (HIGH, unfixed): factory/rc1/targets.py::"
                "convert_image_to_world multiplies by subject_scale "
                "where rc1.camera.project requires dividing. This pack "
                "does not import that module. factory/rc1/ is forbidden "
                "to this lane and the defect is the Lead's to schedule.",
    })
    return {
        "all_agree": all(c["agrees"] for c in checks),
        "checks": checks,
    }


def _residual_segments(frozen: Frozen, view: ViewId) -> dict:
    """Reference point -> candidate point, per morphology landmark.

    Both ends are recomputed from the mesh and the frozen camera so the
    picture is the residual rather than a picture near it; the recorded
    delta is then used to verify the drawing.
    """
    from factory.rc1.camera import project

    view = ViewId(view)
    record = frozen.camera(view)
    cam = record["camera"]
    evidence = refcamera.reference_evidence(view)
    detail = frozen.morphology(view)["per_landmark_detail"]
    points = refcamera.mesh_landmark_points(frozen.mesh)
    pools = refcamera.extremum_vertex_sets(frozen.mesh)
    projected_head = project(cam, frozen.mesh["head_verts"])
    extrema = refcamera._extremum_points(cam, pools, evidence,
                                         projected_head)
    out: dict = {}
    for name, entry in sorted(detail.items()):
        if entry["kind"] == "static":
            if name not in evidence["static"] or name not in points:
                continue
            want = list(evidence["static"][name]["image"])
            got = project(cam, points[name][None, :])[0]
            got = [float(got[0]), float(got[1])]
            delta = [got[0] - want[0], got[1] - want[1]]
        else:
            if name not in extrema or name not in evidence["extremum"]:
                continue
            x, y, component = extrema[name]
            want = list(evidence["extremum"][name]["image"])
            got = list(want)
            got[component] = float((x, y)[component])
            delta = [got[0] - want[0], got[1] - want[1]]
        out[name] = {
            "reference": want,
            "candidate": got,
            "delta": delta,
            "region": entry["region"],
            "error": entry["error"],
            "kind": entry["kind"],
            "visibility": entry["visibility"],
            "confidence": entry["confidence"],
        }
    return out


# ---------------------------------------------------------------------
# Board 1 — the annotated concept views
# ---------------------------------------------------------------------


def board_concept_landmarks(frozen: Frozen, view: ViewId,
                            out: Path) -> Path:
    view = ViewId(view)
    slug = SLUG_OF[view]
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    raw = lm.render_overlay(view, parts / f"landmarks_{view.value}.png",
                            frozen.landmarks)
    image = pngio.read_png(raw)[:, :, :3]

    block = frozen.landmarks["views"][view.value]
    usable = sum(1 for r in block["landmarks"].values()
                 if lm.usable_landmark(r))
    absent = len(block["landmarks"]) - usable
    view_targets = frozen.targets["views"][view.value]
    authority = view_targets["authority_by_region"]
    primary = sorted(k for k, v in authority.items() if v == "PRIMARY")

    lines = [
        (f"CONCEPT LANDMARKS  {view.value}", _INK, 3),
        (f"{usable} POSITIONED / {absent} RECORDED ABSENT. "
         f"ABSENCE IS NOT AGREEMENT.", _DIM, 2),
        (f"TARGETS FROM THIS VIEW: {view_targets['targets_with_a_value']} "
         f"WITH A VALUE, {view_targets['targets_unknown']} UNKNOWN, "
         f"{view_targets['targets_gate_eligible']} GATE ELIGIBLE",
         _DIM, 2),
    ]
    if view == RESTRICTED_VIEW:
        lines.append(("AUTHORITY: RESTRICTED DIAGNOSTIC FOR EVERY "
                      "REGION", _RESTRICT, 2))
    else:
        lines.append((f"PRIMARY FOR: {', '.join(primary) or 'NO REGION'}",
                      _GOOD, 2))
        lines.append(("SUPPORTING FOR EVERY OTHER REGION", _DIM, 2))
    lines.append((f"SIDES ARE ANATOMICAL. THIS VIEW SHOWS "
                  f"{block['shows_anatomical_side']}.", _DIM, 2))
    lines.append(("MARKER COLOUR IS CONFIDENCE, NOT CORRECTNESS. "
                  "GREY = UNKNOWN.", _DIM, 2))

    board = _caption(image, lines, scale=2)
    if view == RESTRICTED_VIEW:
        board = _vstack([_restriction_banner(board.shape[1]),
                         board], gap=0)
    path = out / f"concept_landmarks_{slug}.png"
    return pngio.write_png(path, board)


# ---------------------------------------------------------------------
# Board 2 — the reference silhouettes
# ---------------------------------------------------------------------


def board_reference_silhouette(frozen: Frozen, view: ViewId,
                               out: Path) -> Path:
    view = ViewId(view)
    slug = SLUG_OF[view]
    record = frozen.masks(view)
    masks = record["masks"]
    subject = masks[MaskKind.SUBJECT.value]
    excluded = masks[MaskKind.EXCLUDED.value]
    uncertain = masks[MaskKind.UNCERTAIN.value]
    zoom = _crop_zoom(view)

    raw = _crop_u8(view, 1.0)
    tint = _crop_u8(view, 0.45)
    tint[subject] = (tint[subject] * 0.55
                     + np.array(_REF_ONLY) * 0.45).astype(np.uint8)
    tint[excluded] = (tint[excluded] * 0.35
                      + np.array(_CAND_ONLY) * 0.65).astype(np.uint8)
    _hatch(tint, uncertain)
    tint[refcamera._outline(subject)] = _REF_OUTLINE

    contour = _blank(*subject.shape)
    contour[subject] = (40, 40, 46)
    contour[refcamera._outline(subject)] = _REF_OUTLINE

    sidecar = record["sidecar"]
    cut = sidecar.get("neck_cut", {})
    total = float(subject.size)
    cells = [
        _caption(_zoom(raw, zoom),
                 [("REFERENCE (RAW)", _INK, 3),
                  (view.value, _DIM, 2),
                  ("YOUR CONTROL. NOTHING DRAWN ON IT.", _DIM, 2)]),
        _caption(_zoom(tint, zoom),
                 [("WHAT WAS MEASURED", _INK, 3),
                  ("BLUE = SUBJECT (THE HEAD)", _REF_ONLY, 2),
                  ("RED = EXCLUDED (HOOPS, TIARA, COLLAR,",
                   _CAND_ONLY, 2),
                  ("      JOINT, SMOKE)", _CAND_ONLY, 2),
                  ("HATCHED GREY = UNCERTAIN, SCORED BY", _UNKNOWN, 2),
                  ("      NEITHER SIDE", _UNKNOWN, 2),
                  ("YELLOW = THE EXTRACTED CONTOUR", _REF_OUTLINE, 2)]),
        _caption(_zoom(contour, zoom),
                 [("THE CONTOUR ALONE", _INK, 3),
                  ("EXCLUDING THE EARRINGS IS THE", _DIM, 2),
                  ("DIFFERENCE BETWEEN MEASURING AN EAR", _DIM, 2),
                  ("AND MEASURING AN EARRING.", _DIM, 2)]),
        _panel([("MASK CENSUS", _INK, 3),
                (view.value, _DIM, 2),
                ("", _DIM, 2),
                (f"SUBJECT   {100.0 * subject.sum() / total:6.2f}% "
                 f"({int(subject.sum())} PX)", _REF_ONLY, 2),
                (f"EXCLUDED  {100.0 * excluded.sum() / total:6.2f}% "
                 f"({int(excluded.sum())} PX)", _CAND_ONLY, 2),
                (f"UNCERTAIN {100.0 * uncertain.sum() / total:6.2f}% "
                 f"({int(uncertain.sum())} PX)", _UNKNOWN, 2),
                ("", _DIM, 2),
                (f"NECK CUT ROW {cut.get('row', 'NONE')}", _INK, 2),
                (f"METHOD {str(cut.get('method', 'NONE'))[:22]}",
                 _DIM, 2),
                ("", _DIM, 2),
                ("THE CROPS ARE OPEN AT THE BOTTOM ON", _DIM, 2),
                ("PURPOSE: WHERE THE HEAD ENDS IS A", _DIM, 2),
                ("MEASUREMENT, NOT A CHOSEN CROP.", _DIM, 2),
                ("", _DIM, 2),
                (f"MASK DIGEST {silhouettes.mask_digest(view)[:16]}",
                 _DIM, 2)],
               scale=2),
    ]
    board = _hstack(cells)
    path = out / f"reference_silhouette_{slug}.png"
    return pngio.write_png(path, board)


# ---------------------------------------------------------------------
# Board 3 — does the accepted camera reproduce the viewpoint?
# ---------------------------------------------------------------------


def _camera_lines(frozen: Frozen, view: ViewId) -> list:
    record = frozen.camera(view)
    cam = record["camera"]
    fit = record["pose_fit"]
    band = fit["yaw_band_deg"]
    free = fit["free_fit_no_prior"]["yaw_deg"]
    compliance = fit["view_prior_compliance"]
    colour = _RESTRICT if compliance == "AT_BOUND" else _GOOD
    lines = [
        ("ACCEPTED POSE CAMERA", _INK, 3),
        (view.value, _DIM, 2),
        ("SOURCE: POSE_CAMERAS.JSON (ACCEPTED)", _GOOD, 2),
        ("REFERENCE_CAMERAS.JSON WAS REJECTED FOR", _WARN, 2),
        ("GEOMETRY DRIVING AND IS NOT USED HERE.", _WARN, 2),
        ("", _DIM, 2),
        (f"YAW    {cam['yaw_deg']:9.3f}", _INK, 2),
        (f"PITCH  {cam['pitch_deg']:9.3f}", _INK, 2),
        (f"ROLL   {cam['roll_deg']:9.3f}", _INK, 2),
        (f"SCALE  {cam['subject_scale']:9.4f}", _INK, 2),
        (f"CENTRE {cam['centre_u']:.4f} / {cam['centre_v']:.4f}",
         _INK, 2),
        (f"PROJECTION {cam['projection']}", _DIM, 2),
        ("", _DIM, 2),
        (f"YAW BAND {band[0]:.0f} TO {band[1]:.0f}", _DIM, 2),
        (f"PRIOR COMPLIANCE {compliance}", colour, 2),
        (f"YAW DETERMINED BY {fit['yaw_determined_by']}", colour, 2),
        (f"FREE FIT WITHOUT PRIOR {free:.2f}", colour, 2),
    ]
    if compliance == "AT_BOUND":
        lines.append(("THE PRIOR IS HOLDING THIS YAW,", _RESTRICT, 2))
        lines.append(("NOT THE EVIDENCE.", _RESTRICT, 2))
    lines += [
        "",
        (f"POSE ANCHOR RMS {fit['pose_anchor_rms']:.5f}", _INK, 2),
        (f"N={fit['pose_anchor_count']} "
         f"W={fit['pose_anchor_weight']:.2f}", _DIM, 2),
        (f"CAMERA STATUS {record['status']}", _DIM, 2),
        (f"DIGEST {record['camera_digest'][:24]}", _DIM, 2),
        "",
        ("THE CAMERA IS SCORED ON POSE ANCHORS ONLY.", _DIM, 2),
        ("EARS CRANIUM MUZZLE JAW AND CHIN TOOK NO", _DIM, 2),
        ("PART IN THE FIT, SO THE GAP YOU SEE IS", _DIM, 2),
        ("THE MEASUREMENT AND NOT A FIT FAILURE.", _DIM, 2),
    ]
    return lines


def board_camera_match(frozen: Frozen, view: ViewId, out: Path,
                       renders: dict) -> Path:
    view = ViewId(view)
    slug = SLUG_OF[view]
    zoom = _crop_zoom(view)
    subject = frozen.masks(view)["masks"][MaskKind.SUBJECT.value]
    candidate = _candidate_crop_mask(frozen, view)

    raw = _crop_u8(view, 1.0)

    solid = _blank(*candidate.shape)
    solid[candidate] = (105, 105, 112)
    solid[refcamera._outline(candidate)] = _CAND_OUTLINE

    superimposed = _crop_u8(view, 0.5)
    superimposed[refcamera._outline(subject)] = _REF_OUTLINE
    superimposed[refcamera._outline(candidate)] = _CAND_OUTLINE

    cells = [
        _caption(_zoom(raw, zoom),
                 [("REFERENCE (RAW)", _INK, 3), (view.value, _DIM, 2)]),
    ]
    shaded = renders.get(view.value)
    if shaded is not None:
        cells.append(_caption(
            _fit_to(shaded["image"], *_zoom(raw, zoom).shape[:2]),
            [("CANDIDATE, SHADED", _INK, 3),
             ("RENDERED THROUGH THIS EXACT CAMERA", _DIM, 2),
             ("TRANSPARENT FILM, ALPHA READ FOR THE", _DIM, 2),
             ("SILHOUETTE (WORKBENCH PAINTS A", _DIM, 2),
             ("GRADIENT, SO LUMA CANNOT BE USED)", _DIM, 2),
             (f"AGREES WITH THE MEASURED SILHOUETTE", _GOOD, 2),
             (f"AT IOU {shaded['iou_vs_analytic']:.4f}", _GOOD, 2),
             ("CUT AT Z=1.20M: THE SCORED BAND ONLY", _DIM, 2)]))
    cells.append(_caption(
        _zoom(solid, zoom),
        [("CANDIDATE SILHOUETTE", _INK, 3),
         ("THE MESH THROUGH THE ACCEPTED CAMERA", _DIM, 2),
         ("THIS IS THE SHAPE THAT WAS MEASURED", _DIM, 2)]))
    cells.append(_caption(
        _zoom(superimposed, zoom),
        [("SUPERIMPOSED", _INK, 3),
         ("YELLOW = REFERENCE", _REF_OUTLINE, 2),
         ("CYAN   = CANDIDATE", _CAND_OUTLINE, 2),
         ("THE POSE ANCHORS - BROW EYES NOSE MOUTH", _DIM, 2),
         ("AND WHISKER PADS - ARE WHAT FITTED THIS", _DIM, 2),
         ("CAMERA. THE EARS CRANIUM MUZZLE JAW AND", _DIM, 2),
         ("CHIN DID NOT, SO THE GAP AT THE EARS IS", _DIM, 2),
         ("A SHAPE DIFFERENCE AND NOT A MISFRAMING.", _DIM, 2)]))
    cells.append(_panel(_camera_lines(frozen, view), scale=2))

    board = _hstack(cells)
    if view == RESTRICTED_VIEW:
        board = _vstack([_restriction_banner(board.shape[1]), board],
                        gap=0)
    path = out / f"camera_match_{slug}.png"
    return pngio.write_png(path, board)


# ---------------------------------------------------------------------
# Board 4 — the reference against the current candidate
# ---------------------------------------------------------------------


def board_reference_vs_candidate(frozen: Frozen, view: ViewId,
                                 out: Path, renders: dict) -> Path:
    view = ViewId(view)
    slug = SLUG_OF[view]
    zoom = _crop_zoom(view)
    morphology = frozen.morphology(view)
    residual = frozen.residual(view)

    raw = _crop_u8(view, 1.0)
    shaded = renders.get(view.value)
    candidate_cell = None
    if shaded is not None:
        candidate_cell = _caption(
            _fit_to(shaded["image"], *_zoom(raw, zoom).shape[:2]),
            [("FELINE-HEAD-2.0.0", _INK, 3),
             ("UNAPPROVED WIP", _WARN, 2),
             ("SAME VIEWPOINT, SAME FRAME, SAME SCALE AS THE",
              _DIM, 2),
             ("CONCEPT BESIDE IT. SHADED, AND CUT AT Z=1.20M", _DIM, 2),
             ("WHERE THE SCORED BAND ENDS.", _DIM, 2)])
    else:
        mask = _candidate_crop_mask(frozen, view)
        solid = _blank(*mask.shape)
        solid[mask] = (105, 105, 112)
        solid[refcamera._outline(mask)] = _CAND_OUTLINE
        candidate_cell = _caption(
            _zoom(solid, zoom),
            [("FELINE-HEAD-2.0.0", _INK, 3),
             ("UNAPPROVED WIP", _WARN, 2),
             ("SAME VIEWPOINT, SILHOUETTE ONLY", _DIM, 2)])

    deltas = morphology["signed_extent_delta"]
    lines = [
        ("WHERE THE BUILT HEAD DIFFERS", _INK, 3),
        (view.value, _DIM, 2),
        (f"AUTHORITY {residual['authority']}",
         _RESTRICT if residual["authority"] != "PRIMARY" else _GOOD, 2),
        "",
        ("SIGNED EXTENT DELTA, IN FRACTIONS OF CROP", _DIM, 2),
        ("WIDTH. POSITIVE = THE CANDIDATE IS BIGGER.", _DIM, 2),
        "",
    ]
    for region in sorted(deltas):
        entry = deltas[region]
        colour = _REGION_COLOUR.get(region, _INK)
        width_delta = entry.get("width_delta")
        height_delta = entry.get("height_delta")
        if width_delta is None or height_delta is None:
            lines.append((f"{region.upper():9s} ONE LANDMARK ONLY; "
                          f"EXTENT UNDEFINED", _UNKNOWN, 2))
            continue
        lines.append((f"{region.upper():9s} WIDE {width_delta:+.4f}  "
                      f"TALL {height_delta:+.4f}", colour, 2))
    lines += [
        "",
        (f"DOMINANT REGION {residual['dominant_region'].upper()}",
         _REGION_COLOUR.get(residual["dominant_region"], _INK), 2),
        (f"WORST LANDMARK {morphology['worst']}", _INK, 2),
        "",
        (f"SILHOUETTE IOU {residual['silhouette_iou']:.4f}  "
         f"DICE {residual['silhouette_dice']:.4f}", _DIM, 2),
        (f"SCORED CELLS {residual['scored_cells']}", _DIM, 2),
        ("IOU IS REPORTING ONLY AND DECIDES NOTHING", _DIM, 2),
        ("ABOUT THE CAMERA. IT IS NOT POOLED WITH", _DIM, 2),
        ("ANY OTHER VIEW.", _DIM, 2),
    ]
    unmeasured = morphology.get("unmeasured") or {}
    if unmeasured:
        lines.append("")
        lines.append((f"UNMEASURED HERE: {len(unmeasured)}", _UNKNOWN, 2))
        for name in sorted(unmeasured):
            lines.append((f"  {name}  NO EVIDENCE", _UNKNOWN, 2))

    board = _hstack([
        _caption(_zoom(raw, zoom),
                 [("THE CONCEPT", _INK, 3), (view.value, _DIM, 2),
                  ("PRIMARY SHEET, READ THROUGH THE FROZEN", _DIM, 2),
                  ("VIEW REGISTRY. NEVER COPIED INTO THE PACK.",
                   _DIM, 2)]),
        candidate_cell,
        _panel(lines, scale=2),
    ])
    if view == RESTRICTED_VIEW:
        board = _vstack([_restriction_banner(board.shape[1]), board],
                        gap=0)
    path = out / f"reference_vs_lb2r2_{slug}.png"
    return pngio.write_png(path, board)


# ---------------------------------------------------------------------
# Board 5 — the silhouette overlay, on the grid that was scored
# ---------------------------------------------------------------------


def board_silhouette_overlay(frozen: Frozen, view: ViewId,
                             out: Path) -> Path:
    view = ViewId(view)
    slug = SLUG_OF[view]
    evidence = frozen.evidence(view)
    record = frozen.camera(view)
    reference = evidence["subject_grid"]
    candidate = refcamera.candidate_mask(record)
    uncertain = evidence["uncertain_grid"]
    grid_h, grid_w = reference.shape

    scored = np.zeros_like(reference)
    scored[:evidence["scored_rows"] + 1, :] = True
    scored &= ~uncertain

    image = _blank(grid_h, grid_w, (24, 24, 28))
    image[scored & reference & candidate] = _AGREE
    image[scored & reference & ~candidate] = _REF_ONLY
    image[scored & candidate & ~reference] = _CAND_ONLY
    _hatch(image, uncertain & (reference | candidate))
    below = np.zeros_like(reference)
    below[evidence["scored_rows"] + 1:, :] = True
    _hatch(image, below & (reference | candidate), (70, 70, 76),
           (40, 40, 46), period=6)

    iou, dice, cells = refcamera._iou(candidate, evidence)
    residual = frozen.residual(view)

    legend = _panel([
        ("HOW TO READ THIS", _INK, 3),
        (view.value, _DIM, 2),
        "",
        ("GREY    BOTH AGREE", _AGREE, 2),
        ("BLUE    REFERENCE ONLY - THE CANDIDATE", _REF_ONLY, 2),
        ("        IS MISSING MASS HERE", _REF_ONLY, 2),
        ("RED     CANDIDATE ONLY - THE CANDIDATE", _CAND_ONLY, 2),
        ("        HAS EXTRA MASS HERE", _CAND_ONLY, 2),
        ("HATCHED UNKNOWN - NOT MEASURED.", _UNKNOWN, 2),
        ("        NOT THE SAME AS PASSING.", _UNKNOWN, 2),
        ("        THE SILHOUETTE LANE DECLINED TO", _UNKNOWN, 2),
        ("        DECIDE THESE CELLS.", _UNKNOWN, 2),
        ("DARK    BELOW THE SCORED BAND. THE NECK", (100, 100, 106), 2),
        ("HATCH   CUT AND THE MESH WELD ARE NOT AT", (100, 100, 106), 2),
        ("        THE SAME HEIGHT, SO NEITHER SIDE", (100, 100, 106), 2),
        ("        SCORES BELOW ROW "
         f"{evidence['scored_rows']}.", (100, 100, 106), 2),
        "",
        (f"IOU  {iou:.9f}", _INK, 2),
        (f"DICE {dice:.9f}", _INK, 2),
        (f"SCORED CELLS {cells}", _INK, 2),
        (f"FROZEN IOU {residual['silhouette_iou']:.9f}", _DIM, 2),
        ("REDRAWN HERE AND EQUAL TO THE FROZEN", _GOOD, 2),
        ("VALUE, SO THIS PICTURE IS THE MEASUREMENT.", _GOOD, 2),
        "",
        ("IOU IS REPORTING ONLY. THE POOR OVERLAP IS", _DIM, 2),
        ("THE GEOMETRY RESIDUAL, NOT A CAMERA", _DIM, 2),
        ("FAILURE, AND IT IS NEVER POOLED ACROSS", _DIM, 2),
        ("VIEWS.", _DIM, 2),
    ], scale=2)

    board = _hstack([
        _caption(_zoom(image, 5),
                 [("SILHOUETTE OVERLAY", _INK, 3),
                  (f"{view.value}  ON THE {grid_w}-WIDE FIT GRID "
                   f"THAT WAS SCORED", _DIM, 2)]),
        legend,
    ])
    path = out / f"silhouette_overlay_{slug}.png"
    return pngio.write_png(path, board)


# ---------------------------------------------------------------------
# Board 6 — per-landmark residuals
# ---------------------------------------------------------------------


def board_landmark_error(frozen: Frozen, view: ViewId,
                         out: Path) -> Path:
    view = ViewId(view)
    slug = SLUG_OF[view]
    zoom = _crop_zoom(view)
    record = frozen.camera(view)
    frame = record["frame"]
    canvas = _zoom(_crop_u8(view, 0.45), zoom)
    height, width = canvas.shape[:2]
    segments = _residual_segments(frozen, view)

    def pixel(x, y):
        u, v = refcamera.to_crop_normalised(frame, x, y)
        return int(round(u * width)), int(round(v * height))

    for name, entry in sorted(segments.items()):
        colour = _REGION_COLOUR.get(entry["region"], (255, 255, 255))
        start = pixel(*entry["reference"])
        end = pixel(*entry["candidate"])
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                refcamera._segment(canvas,
                                   (start[0] + dx, start[1] + dy),
                                   (end[0] + dx, end[1] + dy), colour)
        lm._draw_marker(canvas, start[0], start[1], _REF_OUTLINE,
                        entry["visibility"] != "VISIBLE")

    morphology = frozen.morphology(view)
    per_region = morphology["per_region"]
    lines = [
        ("LANDMARK RESIDUAL", _INK, 3),
        (view.value, _DIM, 2),
        "",
        ("EACH SEGMENT RUNS FROM THE REFERENCE", _DIM, 2),
        ("ANNOTATION TO WHERE THE CANDIDATE", _DIM, 2),
        ("ACTUALLY PROJECTS. COLOUR IS THE REGION.", _DIM, 2),
        ("CIRCLE = VISIBLE, SQUARE = PARTIAL.", _DIM, 2),
        ("UNITS ARE FRACTIONS OF CROP WIDTH.", _DIM, 2),
        "",
        ("PER REGION RMS, WORST FIRST", _INK, 2),
    ]
    for region, stats in sorted(per_region.items(),
                                key=lambda kv: -kv[1]["rms"]):
        lines.append((f"{region.upper():10s} RMS {stats['rms']:.5f}  "
                      f"MAX {stats['max']:.5f}  N={stats['count']}",
                      _REGION_COLOUR.get(region, _INK), 2))
    lines += [
        "",
        (f"WORST LANDMARK {morphology['worst']}", _WARN, 2),
        (f"DOMINANT REGION "
         f"{str(morphology['dominant_region']).upper()}", _WARN, 2),
        "",
        ("NO POOLED NUMBER IS GIVEN. THE RMS OF ONE", _DIM, 2),
        ("VIEW IS NOT COMBINED WITH ANOTHER.", _DIM, 2),
    ]
    unmeasured = morphology.get("unmeasured") or {}
    if unmeasured:
        lines.append("")
        lines.append(("UNMEASURED, NO NUMBER INVENTED", _UNKNOWN, 2))
        for name in sorted(unmeasured):
            lines.append((f"  {name}", _UNKNOWN, 2))

    board = _hstack([
        _caption(canvas, [("LANDMARK ERROR", _INK, 3),
                          (view.value, _DIM, 2)]),
        _panel(lines, scale=2),
    ])
    if view == RESTRICTED_VIEW:
        board = _vstack([_restriction_banner(board.shape[1]), board],
                        gap=0)
    path = out / f"landmark_error_{slug}.png"
    return pngio.write_png(path, board)


# ---------------------------------------------------------------------
# Board 7 — the regional error map
# ---------------------------------------------------------------------

_CELL_W = 270
_CELL_H = 64
_ROW_LABEL_W = 210


def board_regional_error_map(frozen: Frozen, out: Path) -> Path:
    """Which region is blamed, in which view, and by how much.

    Deliberately a per-(region, view) matrix and NOT a single map: the
    views are never averaged, so there is no one image in which a
    region has one error.
    """
    rms = {view.value: frozen.residual(view)["per_region_landmark_rms"]
           for view in VIEW_ORDER}
    values = [v for view in rms.values() for v in view.values()]
    peak = max(values) if values else 1.0

    width = _ROW_LABEL_W + _CELL_W * len(VIEW_ORDER)
    height = _CELL_H * (len(REGION_ORDER) + 2)
    grid = _blank(height, width)

    _text(grid, 8, 20, "REGION", _INK, 2)
    for column, view in enumerate(VIEW_ORDER):
        x = _ROW_LABEL_W + column * _CELL_W + 8
        restricted = view == RESTRICTED_VIEW
        _text(grid, x, 12, view.value,
              _RESTRICT if restricted else _INK, 2)
        _text(grid, x, 30, "RESTRICTED DIAGNOSTIC" if restricted
              else frozen.residual(view)["authority"],
              _RESTRICT if restricted else _GOOD, 1)
        _text(grid, x, 42,
              f"IOU {frozen.residual(view)['silhouette_iou']:.4f} "
              f"(REPORTING ONLY)", _DIM, 1)

    for row, region in enumerate(REGION_ORDER, start=1):
        y = row * _CELL_H
        _text(grid, 8, y + 18, region, _REGION_COLOUR.get(region, _INK),
              2)
        for column, view in enumerate(VIEW_ORDER):
            x = _ROW_LABEL_W + column * _CELL_W
            box = (slice(y + 4, y + _CELL_H - 6),
                   slice(x + 4, x + _CELL_W - 8))
            value = rms[view.value].get(region)
            if value is None:
                patch = np.zeros((box[0].stop - box[0].start,
                                  box[1].stop - box[1].start, 3),
                                 dtype=np.uint8)
                _hatch(patch, np.ones(patch.shape[:2], dtype=bool))
                grid[box] = patch
                _text(grid, x + 12, y + 20, "UNKNOWN", (220, 220, 220), 2)
                _text(grid, x + 12, y + 40, "NO LANDMARK PAIR",
                      (200, 200, 200), 1)
                continue
            grid[box] = _ramp(value / peak if peak else 0.0)
            _text(grid, x + 12, y + 18, f"{value:.5f}", (16, 16, 20), 2)
            _text(grid, x + 12, y + 40,
                  "RMS OF CROP WIDTH", (40, 40, 44), 1)

    # a spatial companion: the crops with each landmark dot in its
    # region's colour, so the table has somewhere to point
    strips = []
    for view in VIEW_ORDER:
        zoom = _crop_zoom(view)
        canvas = _zoom(_crop_u8(view, 0.45), zoom)
        h, w = canvas.shape[:2]
        frame = frozen.camera(view)["frame"]
        for name, entry in sorted(_residual_segments(frozen,
                                                     view).items()):
            u, v = refcamera.to_crop_normalised(frame,
                                                *entry["reference"])
            lm._draw_marker(canvas, int(round(u * w)), int(round(v * h)),
                            _REGION_COLOUR.get(entry["region"], _INK),
                            entry["visibility"] != "VISIBLE")
        lines = [(view.value, _INK, 2)]
        if view == RESTRICTED_VIEW:
            lines.append(("RESTRICTED DIAGNOSTIC", _RESTRICT, 2))
        strips.append(_caption(canvas, lines))

    legend = _panel([
        ("REGIONAL ERROR MAP", _INK, 3),
        "",
        ("COOL TO HOT IS THE PER REGION LANDMARK RMS,", _DIM, 2),
        ("SCALED BY THE WORST CELL IN THE WHOLE TABLE", _DIM, 2),
        (f"(PEAK {peak:.5f}).", _DIM, 2),
        "",
        ("HATCHED GREY IS UNKNOWN - NO REFERENCE TO", _UNKNOWN, 2),
        ("CANDIDATE LANDMARK PAIR EXISTS FOR THAT", _UNKNOWN, 2),
        ("REGION IN THAT VIEW. IT IS NOT A PASS, AND", _UNKNOWN, 2),
        (f"{len(regions_without_any_rms(frozen))} OF THE 11 REGIONS "
         f"ARE UNKNOWN IN EVERY VIEW.", _UNKNOWN, 2),
        "",
        ("EACH COLUMN STANDS ALONE. NOTHING IN THIS", _DIM, 2),
        ("TABLE IS AVERAGED ACROSS VIEWS, AND THERE", _DIM, 2),
        ("IS NO POOLED CONVERGENCE NUMBER ANYWHERE", _DIM, 2),
        ("IN THIS PACK.", _DIM, 2),
        "",
        ("READ IT ROW BY ROW: EARS ARE THE HOTTEST", _WARN, 2),
        ("CELL IN THREE OF THE FOUR COLUMNS.", _WARN, 2),
    ], scale=2)

    board = _vstack([
        _hstack([grid, legend]),
        _hstack(strips),
    ])
    return pngio.write_png(out / "regional_error_map.png", board)


# ---------------------------------------------------------------------
# Board 8 — the per-region evidence census
# ---------------------------------------------------------------------


def regions_without_any_rms(frozen: Frozen) -> list:
    """Regions with reference targets but no paired candidate landmark
    in ANY view — counted, never asserted from memory."""
    return [region for region in REGION_ORDER
            if all(frozen.residual(view)["per_region_landmark_rms"]
                   .get(region) is None for view in VIEW_ORDER)]


def region_census(frozen: Frozen) -> dict:
    """Targets emitted / measured / UNKNOWN / gate-eligible per region.

    Counted off the frozen target list. Counting is re-reporting; no
    target value is recomputed anywhere in this module.
    """
    census: dict = {}
    for region in REGION_ORDER:
        census[region] = {view.value: {"emitted": 0, "measured": 0,
                                       "unknown": 0, "gate_eligible": 0}
                          for view in VIEW_ORDER}
        census[region]["total"] = {"emitted": 0, "measured": 0,
                                   "unknown": 0, "gate_eligible": 0}
    for target in frozen.targets["targets"]:
        region = target["region"]
        if region not in census:
            continue
        for key in (target["view_id"], "total"):
            bucket = census[region][key]
            bucket["emitted"] += 1
            if target["confidence"] == "UNKNOWN":
                bucket["unknown"] += 1
            else:
                bucket["measured"] += 1
            if target.get("gate_eligible"):
                bucket["gate_eligible"] += 1
    return census


def board_region_evidence(frozen: Frozen, out: Path) -> Path:
    census = region_census(frozen)
    rms = {view.value: frozen.residual(view)["per_region_landmark_rms"]
           for view in VIEW_ORDER}

    header = [
        ("PER REGION EVIDENCE BOARD", _INK, 3),
        ("WHAT EXISTS FOR EACH OF THE ELEVEN REGIONS, BEFORE ANY "
         "JUDGEMENT IS MADE ABOUT IT", _DIM, 2),
        ("E = TARGETS EMITTED   M = MEASURED   U = UNKNOWN   "
         "G = GATE ELIGIBLE", _DIM, 2),
        ("RMS = CANDIDATE VS REFERENCE LANDMARK RMS FOR THAT REGION "
         "IN THAT VIEW", _DIM, 2),
        ("A REGION WITH TARGETS BUT NO RMS HAS REFERENCE EVIDENCE AND "
         "NO PAIRED CANDIDATE LANDMARK.", _DIM, 2),
        ("NOTHING BELOW IS AVERAGED ACROSS VIEWS.", _DIM, 2),
    ]

    # The two header rows use the SAME field widths as the data rows
    # and the same text scale, so the columns actually line up. A
    # header that does not sit over its own column is a table the
    # reader has to decode instead of read.
    lines = list(header)
    lines.append("")
    lines.append((f"{'':13s} {'TOTAL':<15s}"
                  + "".join(f" {v.value[6:].upper():<21s}"
                            for v in VIEW_ORDER), _INK, 2))
    lines.append((f"{'REGION':13s} {'E':<3s} {'M':<3s} {'U':<3s} "
                  f"{'G':<3s}"
                  + "".join(f" {'E':<2s} {'M':<2s} {'U':<2s} {'G':<2s} "
                            f"{'RMS':<9s}" for _ in VIEW_ORDER),
                  _DIM, 2))
    for region in REGION_ORDER:
        total = census[region]["total"]
        row = (f"{region.upper():13s} {total['emitted']:<3d} "
               f"{total['measured']:<3d} {total['unknown']:<3d} "
               f"{total['gate_eligible']:<3d}")
        for view in VIEW_ORDER:
            cell = census[region][view.value]
            value = rms[view.value].get(region)
            shown = f"{value:.4f}" if value is not None else "UNKNOWN"
            row += (f" {cell['emitted']:<2d} {cell['measured']:<2d} "
                    f"{cell['unknown']:<2d} {cell['gate_eligible']:<2d} "
                    f"{shown:<9s}")
        lines.append((row, _REGION_COLOUR.get(region, _INK), 2))

    grand = {key: sum(census[r]["total"][key] for r in REGION_ORDER)
             for key in ("emitted", "measured", "unknown",
                         "gate_eligible")}
    lines += [
        "",
        (f"ALL REGIONS  {grand['emitted']} EMITTED, "
         f"{grand['measured']} MEASURED, {grand['unknown']} UNKNOWN, "
         f"{grand['gate_eligible']} GATE ELIGIBLE", _INK, 2),
        (f"{grand['unknown']} OF {grand['emitted']} TARGETS CARRY NO "
         f"VALUE. THAT IS NOT A PASS RATE.", _WARN, 2),
        "",
        ("SKULL_WIDTH IS UNKNOWN IN ALL FOUR VIEWS, SO NO SKULL WIDTH "
         "COMPARISON IS DRAWN ANYWHERE IN THIS PACK.", _WARN, 2),
        ("THE MEASURABLE FRONTAL SPAN IS "
         "ENVELOPE_WIDTH_INCL_EARS_OVER_HEAD_HEIGHT, WHICH INCLUDES "
         "THE EARS", _WARN, 2),
        ("AND IS NOT A CRANIUM WIDTH. IT IS LABELLED BY THAT NAME "
         "WHEREVER IT APPEARS.", _WARN, 2),
        "",
        ("SHEET_THREE_QUARTER IS RESTRICTED DIAGNOSTIC FOR EVERY "
         "REGION AND CONTRIBUTES NO GATE ELIGIBLE TARGET.",
         _RESTRICT, 2),
    ]
    board = _panel(lines, scale=2)
    return pngio.write_png(out / "region_evidence_board.png", board)


# ---------------------------------------------------------------------
# Board 9 — the rear_front_ratio verdict C
# ---------------------------------------------------------------------


def _profile_front_sign(frozen: Frozen) -> int:
    """+1 if the character faces increasing u in the profile crop.

    Derived from the annotation rather than assumed: the view
    registry's PROSE about which side the profile shows disagrees with
    the data (`shows_anatomical_side` is R), and that disagreement is
    already an open item for the human gate. The nose is not ambiguous.
    """
    block = frozen.landmarks["views"][ViewId.SHEET_PROFILE.value]
    records = block["landmarks"]
    nose = records.get("nose_tip.C")
    ear = records.get("ear_tip.R") or records.get("ear_tip.L")
    if not (nose and lm.usable_landmark(nose)
            and ear and lm.usable_landmark(ear)):
        raise SystemExit(
            "cannot derive the profile's facing direction from the "
            "annotation; refusing to guess it")
    return 1 if nose["u"] > ear["u"] else -1


def board_rear_front_ratio(frozen: Frozen, out: Path) -> Path:
    view = ViewId.SHEET_PROFILE
    verdict = frozen.targets["rear_front_ratio_verdict"]
    zoom = _crop_zoom(view)
    subject = frozen.masks(view)["masks"][MaskKind.SUBJECT.value]
    excluded = frozen.masks(view)["masks"][MaskKind.EXCLUDED.value]
    sign = _profile_front_sign(frozen)

    canvas = _zoom(_crop_u8(view, 0.55), zoom)
    height, width = canvas.shape[:2]
    canvas[_zoom(refcamera._outline(subject), zoom)] = _REF_OUTLINE
    canvas[_zoom(refcamera._outline(excluded), zoom)] = _CAND_ONLY

    # The rearmost SUBJECT column: the number the ratio would have used
    # if it had been willing to report an occluder boundary as anatomy.
    columns = np.where(subject.any(axis=0))[0]
    rear_col = int(columns.min() if sign > 0 else columns.max())
    rows = np.where(subject[:, rear_col])[0]
    rear_row = int(rows.mean()) if rows.size else subject.shape[0] // 2
    cx, cy = rear_col * zoom + zoom // 2, rear_row * zoom + zoom // 2
    for offset in range(-14, 15):
        for dx, dy in ((offset, offset), (offset, -offset)):
            x, y = cx + dx, cy + dy
            if 0 <= x < width and 0 <= y < height:
                canvas[y, x] = _WARN
    canvas[:, max(0, cx - 1):cx + 2] = np.where(
        (np.arange(height) % 8 < 4)[:, None, None],
        np.array(_WARN, dtype=np.uint8),
        canvas[:, max(0, cx - 1):cx + 2])
    # only a tag on the picture, in the backdrop beside the marker.
    # The explanation belongs in the caption: prose laid over the one
    # crop the reader came to look at hides the evidence.
    tag = "OCCIPUT.C?"
    tag_x = cx - _text_width(tag, 2) - 12
    if tag_x < 4:
        tag_x = min(cx + 24, width - _text_width(tag, 2) - 4)
    _text(canvas, tag_x, max(4, cy - 24), tag, _WARN, 2)

    lines = [
        ("REAR_FRONT_RATIO  VERDICT C", _WARN, 3),
        ("THE ONE ARCHITECTURE QUESTION THE REFERENCE", _INK, 2),
        ("COULD NOT ANSWER. GARY IS BEING ASKED TO", _INK, 2),
        ("DECIDE IT.", _INK, 2),
        "",
        (f"RESTS ON VIEW  {verdict['rests_on_view']}", _DIM, 2),
        (f"PRIOR BAND     {verdict['prior_band'][0]} TO "
         f"{verdict['prior_band'][1]}", _DIM, 2),
        (f"CONFIDENCE     {verdict['confidence']}", _DIM, 2),
        "",
        ("WHY NO NUMBER EXISTS", _INK, 2),
    ]
    for reason in verdict["why"]:
        for chunk in _wrap(reason, 46):
            lines.append((f"  {chunk}", _DIM, 2))
        lines.append("")
    lines += [
        ("WHAT WAS REFUSED", _INK, 2),
    ]
    for chunk in _wrap(verdict["what_was_refused"], 46):
        lines.append((f"  {chunk}", _WARN, 2))
    lines += ["", ("THE CONSEQUENCE", _INK, 2)]
    for chunk in _wrap(verdict["consequence"], 46):
        lines.append((f"  {chunk}", _WARN, 2))
    lines += ["", ("WHAT WOULD SETTLE IT", _INK, 2)]
    for chunk in _wrap(verdict["what_would_settle_it"], 46):
        lines.append((f"  {chunk}", _GOOD, 2))
    lines += [
        "",
        ("PRODUCING NO EVIDENCE FOR EITHER ANSWER IS", _INK, 2),
        ("THE RESULT, NOT A FAILURE TO PRODUCE ONE.", _INK, 2),
    ]

    board = _hstack([
        _caption(canvas,
                 [("SHEET_PROFILE, THE ONLY DEPTH VIEW", _INK, 3),
                  ("YELLOW = SUBJECT CONTOUR", _REF_OUTLINE, 2),
                  ("RED    = EXCLUDED (HOOPS AND COLLAR)",
                   _CAND_ONLY, 2),
                  (f"THE DOTTED LINE AND THE X MARK THE REARMOST "
                   f"SUBJECT COLUMN, {rear_col} OF "
                   f"{subject.shape[1]}.", _WARN, 2),
                  ("THAT COLUMN IS THE EAR AND ITS HOOP STACK, NOT "
                   "THE BRAINCASE. IT IS THE NUMBER", _WARN, 2),
                  ("REAR_FRONT_RATIO WOULD HAVE USED, AND IT WAS "
                   "REFUSED RATHER THAN REPORTED.", _WARN, 2),
                  ("CROWN.C IS ALSO OCCLUDED HERE, SO THE VIEW "
                   "CANNOT EVEN SUPPLY A HEIGHT TO", _WARN, 2),
                  ("NORMALISE A DEPTH BY.", _WARN, 2)]),
        _panel(lines, scale=2),
    ])
    return pngio.write_png(out / "rear_front_ratio_board.png", board)


def _wrap(text: str, width: int) -> list:
    words = _safe(text).split()
    lines, current = [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


# ---------------------------------------------------------------------
# Board 10 — the ear finding, stated plainly
# ---------------------------------------------------------------------


def ear_finding(frozen: Frozen) -> dict:
    """The ear result as data, so the board and REVIEW.md cannot drift."""
    dominant = {view.value: frozen.residual(view)["dominant_region"]
                for view in VIEW_ORDER}
    ear_rms = {view.value:
               frozen.residual(view)["per_region_landmark_rms"].get("ears")
               for view in VIEW_ORDER}
    compared = frozen.targets["compare_origins"]["by_region"]["ears"][
        "compared"]
    ratios = [c for c in compared if not c["pixel_quantity"].endswith("_mm")]
    absolutes = [c for c in compared if c["pixel_quantity"].endswith("_mm")]
    return {
        "dominant_region_by_view": dominant,
        "views_where_ears_dominate": sorted(
            v for v, r in dominant.items() if r == "ears"),
        "ear_landmark_rms_by_view": ear_rms,
        "ratio_comparisons": [
            {"view": c["view"], "quantity": c["pixel_quantity"],
             "value": c["pixel_value"], "band": c["prior_band"],
             "verdict": c["verdict"]} for c in ratios],
        "absolute_mm_comparisons": [
            {"view": c["view"], "quantity": c["pixel_quantity"],
             "value": c["pixel_value"], "band": c["prior_band"],
             "verdict": c["verdict"]} for c in absolutes],
        "ratios_outside_band": sorted(
            {c["pixel_quantity"] for c in ratios
             if c["verdict"] not in ("WITHIN_PRIOR_BAND",
                                     "PIXEL_UNKNOWN")}),
        "absolutes_outside_band": sorted(
            {f"{c['pixel_quantity']}@{c['view']}" for c in absolutes
             if c["verdict"] not in ("WITHIN_PRIOR_BAND",
                                     "PIXEL_UNKNOWN")}),
    }


def board_ear_finding(frozen: Frozen, out: Path) -> Path:
    finding = ear_finding(frozen)
    lines = [
        ("THE EAR RESULT, STATED PLAINLY", _WARN, 3),
        "",
        ("EARS ARE THE LARGEST CANDIDATE VS REFERENCE LANDMARK "
         "RESIDUAL IN", _INK, 2),
        (f"{len(finding['views_where_ears_dominate'])} OF THE 4 VIEWS:",
         _INK, 2),
    ]
    for view in VIEW_ORDER:
        value = finding["ear_landmark_rms_by_view"][view.value]
        dominant = finding["dominant_region_by_view"][view.value]
        mark = "  DOMINANT" if dominant == "ears" else ""
        shown = f"{value:.5f}" if value is not None else "UNKNOWN"
        lines.append((f"  {view.value:22s} EAR RMS {shown:<10s}"
                      f"DOMINANT REGION IS {dominant.upper()}{mark}",
                      _WARN if dominant == "ears" else _DIM, 2))
    lines += [
        "",
        ("AND YET EVERY PRIOR COMPARABLE EAR *RATIO* SITS INSIDE ITS "
         "AUTHORED BAND:", _INK, 2),
    ]
    for entry in finding["ratio_comparisons"]:
        value = entry["value"]
        shown = f"{value:.6f}" if value is not None else "UNKNOWN"
        colour = _UNKNOWN if entry["verdict"] == "PIXEL_UNKNOWN" \
            else (_GOOD if entry["verdict"] == "WITHIN_PRIOR_BAND"
                  else _WARN)
        lines.append((f"  {entry['view']:22s} {entry['quantity']:26s} "
                      f"{shown:<12s} BAND {entry['band'][0]} TO "
                      f"{entry['band'][1]}  {entry['verdict']}",
                      colour, 2))
    lines += [
        "",
        ("THE ABSOLUTE MILLIMETRE QUANTITIES ARE NOT ALL INSIDE, AND "
         "THE DIFFERENCE MATTERS:", _INK, 2),
    ]
    for entry in finding["absolute_mm_comparisons"]:
        value = entry["value"]
        shown = f"{value:.4f}" if value is not None else "UNKNOWN"
        colour = _UNKNOWN if entry["verdict"] == "PIXEL_UNKNOWN" \
            else (_GOOD if entry["verdict"] == "WITHIN_PRIOR_BAND"
                  else _WARN)
        lines.append((f"  {entry['view']:22s} {entry['quantity']:26s} "
                      f"{shown:<12s} BAND {entry['band'][0]} TO "
                      f"{entry['band'][1]}  {entry['verdict']}",
                      colour, 2))
    lines += [
        "",
        ("WHAT THAT MEANS", _INK, 3),
        ("THE REFERENCES OWN EAR PROPORTIONS ARE ORDINARY. EVERY "
         "RATIO READ OFF THE", _INK, 2),
        ("CONCEPT SHEET LANDS INSIDE THE BAND THE ANATOMY CONTRACT "
         "ALREADY AUTHORED,", _INK, 2),
        ("SO THE BAND IS NOT THE THING THAT IS WRONG. THE BUILT HEAD "
         "IS.", _WARN, 2),
        "",
        ("A CORRECTION THAT WIDENS THE BAND WOULD BE CORRECTING THE "
         "WRONG OBJECT.", _WARN, 2),
        "",
        ("THE THREE BELOW BAND READINGS ARE ABSOLUTE SIZES, NOT "
         "SHAPES: THE PAINTED EARS", _DIM, 2),
        ("ARE SHORTER AND NARROWER THAN THE PRIOR EXPECTS WHILE "
         "KEEPING ITS PROPORTIONS.", _DIM, 2),
        ("THEY REST ON AN IMAGE TO WORLD CONVERSION AND ON A CAMERA "
         "SCALE, SO THEY ARE", _DIM, 2),
        ("WEAKER EVIDENCE THAN THE RATIOS AND ARE REPORTED BESIDE "
         "THEM, NEVER INSTEAD.", _DIM, 2),
        "",
        ("NO EAR CORRECTION IS PROPOSED HERE. THIS PACK REPORTS; IT "
         "DOES NOT DIRECT.", _DIM, 2),
    ]
    board = _panel(lines, scale=2)
    return pngio.write_png(out / "ear_finding_board.png", board)


# ---------------------------------------------------------------------
# Board 0 — start here
# ---------------------------------------------------------------------


def board_start_here(frozen: Frozen, out: Path, renders: dict) -> Path:
    census = region_census(frozen)
    grand = {key: sum(census[r]["total"][key] for r in REGION_ORDER)
             for key in ("emitted", "measured", "unknown",
                         "gate_eligible")}
    finding = ear_finding(frozen)
    strips = []
    for view in VIEW_ORDER:
        zoom = _crop_zoom(view)
        subject = frozen.masks(view)["masks"][MaskKind.SUBJECT.value]
        candidate = _candidate_crop_mask(frozen, view)
        canvas = _crop_u8(view, 0.5)
        canvas[refcamera._outline(subject)] = _REF_OUTLINE
        canvas[refcamera._outline(candidate)] = _CAND_OUTLINE
        lines = [(view.value, _INK, 2),
                 (f"IOU {frozen.residual(view)['silhouette_iou']:.4f} "
                  f"(REPORTING ONLY)", _DIM, 2)]
        if view == RESTRICTED_VIEW:
            lines.append(("RESTRICTED DIAGNOSTIC", _RESTRICT, 2))
        else:
            lines.append((frozen.residual(view)["authority"], _GOOD, 2))
        strips.append(_caption(_zoom(canvas, zoom), lines))

    lines = [
        ("AF-RC1G REFERENCE GROUNDING - START HERE", _INK, 3),
        "",
        ("THIS PACK APPROVES NOTHING. FELINE-HEAD-2.0.0 IS AN "
         "UNAPPROVED WIP,", _WARN, 2),
        ("LB-3 IS BLOCKED, AND GARY IS THE VISUAL GATE.", _WARN, 2),
        "",
        ("IN ORDER:", _INK, 2),
        ("  1  CONCEPT_LANDMARKS_*      DID THE ANNOTATIONS LAND ON "
         "THE RIGHT ANATOMY?", _DIM, 2),
        ("  2  REFERENCE_SILHOUETTE_*   DID THE MASKS EXCLUDE THE "
         "EARRINGS?", _DIM, 2),
        ("  3  CAMERA_MATCH_*           DOES THE ACCEPTED CAMERA "
         "REPRODUCE THE VIEWPOINT?", _DIM, 2),
        ("  4  REFERENCE_VS_LB2R2_*     WHERE DOES THE BUILT HEAD "
         "DIFFER FROM THE CONCEPT?", _DIM, 2),
        ("  5  SILHOUETTE_OVERLAY_*     WHERE IS MASS MISSING, AND "
         "WHERE IS IT EXTRA?", _DIM, 2),
        ("  6  LANDMARK_ERROR_*         WHICH LANDMARKS MOVED, AND "
         "WHICH WAY?", _DIM, 2),
        ("  7  REGIONAL_ERROR_MAP       WHICH REGION IS BLAMED, IN "
         "WHICH VIEW?", _DIM, 2),
        ("  8  REGION_EVIDENCE_BOARD    WHAT EVIDENCE EXISTS AT ALL?",
         _DIM, 2),
        ("  9  EAR_FINDING_BOARD        THE ONE RESULT WORTH READING "
         "TWICE.", _DIM, 2),
        (" 10  REAR_FRONT_RATIO_BOARD   THE ONE DECISION BEING ASKED "
         "OF YOU.", _DIM, 2),
        "",
        ("THE THREE THINGS THIS PACK SAYS", _INK, 3),
        (f"  A  {grand['unknown']} OF {grand['emitted']} TARGETS ARE "
         f"UNKNOWN. UNKNOWN IS DRAWN HATCHED EVERYWHERE AND", _WARN, 2),
        ("     IS NEVER THE SAME AS PASSING.", _WARN, 2),
        (f"  B  EARS ARE THE WORST REGION IN "
         f"{len(finding['views_where_ears_dominate'])} OF 4 VIEWS "
         f"WHILE EVERY EAR RATIO READ OFF THE", _WARN, 2),
        ("     CONCEPT SITS INSIDE ITS BAND. THE BUILT HEAD IS WRONG, "
         "NOT THE BAND.", _WARN, 2),
        ("  C  REAR_FRONT_RATIO IS VERDICT C. THE REFERENCE CANNOT "
         "RESOLVE IT, THE 25% BOUND", _WARN, 2),
        ("     IS KEPT, AND THE QUESTION ESCALATES TO YOU.", _WARN, 2),
        "",
        ("YELLOW OUTLINE = THE REFERENCE. CYAN OUTLINE = THE "
         "CANDIDATE THROUGH THE ACCEPTED", _DIM, 2),
        ("POSE CAMERA. NO VIEW IS AVERAGED WITH ANY OTHER AND THERE "
         "IS NO HEADLINE NUMBER.", _DIM, 2),
    ]
    if not renders:
        lines += [
            "",
            ("NO SHADED RENDER IN THIS PACK: THE BLENDER STAGE WAS "
             "NOT RUN, SO EVERY CANDIDATE", _UNKNOWN, 2),
            ("PICTURE IS THE PROJECTED SILHOUETTE. SAID HERE RATHER "
             "THAN LEFT TO BE NOTICED.", _UNKNOWN, 2),
        ]
    board = _vstack([_panel(lines, scale=3), _hstack(strips)])
    return pngio.write_png(out / "00_start_here.png", board)


# ---------------------------------------------------------------------
# The Blender stage — optional shaded renders through the same cameras
# ---------------------------------------------------------------------

RENDER_ZOOM = 4
RENDER_DISTANCE = 5.0


def render_stage(out: Path) -> dict:      # pragma: no cover - needs bpy
    """Render the candidate through each ACCEPTED pose camera.

    Transparent film and an RGBA read, because Blender's Workbench
    paints a vertical GRADIENT rather than a flat backdrop (0.377 luma
    at the top of the frame, 0.427 at the bottom), so a luma threshold
    does not give a clean silhouette. Learned the hard way in
    `qa_lb2r2_baseline.py`.

    The rendered alpha is checked against the analytic projection the
    metrics actually used; a render that does not reproduce it is
    reported, not shipped.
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

    material = bpy.data.materials.new("rc1g_review")
    material.diffuse_color = (0.62, 0.62, 0.62, 1.0)

    mesh = bpy.data.meshes.new("rc1g_candidate")
    mesh.from_pydata([tuple(v) for v in mesh_data["verts"]], [],
                     [tuple(int(i) for i in f)
                      for f in mesh_data["silhouette_tris"]])
    mesh.update()
    mesh.materials.append(material)
    obj = bpy.data.objects.new("rc1g_candidate", mesh)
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
        path = directory / f"candidate_{view.value}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)

        image = pngio.read_png(path)
        alpha = pngio.alpha_channel(image)
        rendered = refcamera._downsample(alpha >= 0.5, grid_h, grid_w)
        analytic = refcamera.candidate_mask(record)
        union = int((rendered | analytic).sum())
        iou = (int((rendered & analytic).sum()) / union) if union else 0.0
        written[view.value] = {
            "path": str(path.relative_to(out)),
            "digest": file_digest(path),
            "resolution": [width, height],
            "iou_vs_analytic": round(float(iou), 6),
            "camera_digest": record["camera_digest"],
        }
        print(f"{view.value}: rendered {width}x{height}, "
              f"alpha agrees with the measured projection at "
              f"IoU {iou:.4f}")

    meta = {
        "render_review_version": RENDER_REVIEW_VERSION,
        "blender": bpy.app.version_string,
        "candidate": refcamera.CANDIDATE,
        "candidate_note": "an unapproved WIP; rendering it is "
                          "measurement, not promotion",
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
                         "not read.",
        "renders": written,
        "min_iou_vs_analytic": min((v["iou_vs_analytic"]
                                    for v in written.values()),
                                   default=0.0),
    }
    (directory / "render_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


#: below this the shaded render is not the same picture as the
#: measurement and is left out of the boards rather than shown
MIN_RENDER_AGREEMENT = 0.97


def load_renders(out: Path) -> dict:
    """The shaded renders, but only the ones that agree with the
    measured projection."""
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
            rgb = rgb * alpha[:, :, None] + 24.0 * (1.0 - alpha[:, :, None])
        loaded[view] = {
            "image": np.clip(rgb, 0, 255).astype(np.uint8),
            "iou_vs_analytic": entry["iou_vs_analytic"],
            "digest": entry["digest"],
        }
    return {"meta": meta, **loaded} if loaded else {}


# ---------------------------------------------------------------------
# REVIEW.md
# ---------------------------------------------------------------------


def _failed_suffix(checks: dict) -> str:
    """Say so loudly in the prose when a check did not hold."""
    if checks["all_agree"]:
        return ""
    failed = [c["check"] for c in checks["checks"] if not c["agrees"]]
    return (" — **ONE OR MORE FAILED: "
            + ", ".join(sorted(set(failed)))
            + ". See `result.json`.**")


def write_review(frozen: Frozen, out: Path, manifest: dict) -> Path:
    census = region_census(frozen)
    grand = {key: sum(census[r]["total"][key] for r in REGION_ORDER)
             for key in ("emitted", "measured", "unknown",
                         "gate_eligible")}
    finding = manifest["ear_finding"]
    verdict = frozen.targets["rear_front_ratio_verdict"]
    checks = manifest["agreement_checks"]
    blind = regions_without_any_rms(frozen)

    lines = [
        "# AF-RC1G reference-grounding review pack",
        "",
        "## This pack approves nothing",
        "",
        "`feline-head-2.0.0` is an **unapproved WIP**. **LB-3 stays "
        "BLOCKED.** Nothing in this pack — no board, no number, no "
        "cool-coloured cell — constitutes approval of any head, any "
        "camera or any correction. It reports measurements and shows "
        "the "
        "geometry and the pixels they were taken from. **Gary is the "
        "visual gate.**",
        "",
        "No correction wave has begun and none may begin before the "
        "reference-grounding gate runs.",
        "",
        "## Look at these ten things, in this order",
        "",
        "| # | board | the question it answers |",
        "| --- | --- | --- |",
        "| 0 | `00_start_here.png` | everything below, on one sheet |",
        "| 1 | `concept_landmarks_*.png` | did the annotations land on "
        "the right anatomy? |",
        "| 2 | `reference_silhouette_*.png` | did the masks exclude "
        "the earrings? |",
        "| 3 | `camera_match_*.png` | does the accepted camera "
        "reproduce the reference viewpoint? |",
        "| 4 | `reference_vs_lb2r2_*.png` | where does the built head "
        "differ from the concept? |",
        "| 5 | `silhouette_overlay_*.png` | where is mass missing, and "
        "where is it extra? |",
        "| 6 | `landmark_error_*.png` | which landmarks moved, and "
        "which way? |",
        "| 7 | `regional_error_map.png` | which region is blamed, in "
        "which view, by how much? |",
        "| 8 | `region_evidence_board.png` | what evidence exists at "
        "all, per region? |",
        "| 9 | `ear_finding_board.png` | the one result worth reading "
        "twice |",
        "| 10 | `rear_front_ratio_board.png` | the one decision being "
        "asked of you |",
        "",
        "## What every colour means",
        "",
        "| colour | meaning |",
        "| --- | --- |",
        "| grey | both silhouettes agree |",
        "| blue | reference only — the candidate is **missing mass** "
        "here |",
        "| red | candidate only — the candidate has **extra mass** "
        "here |",
        "| **hatched grey** | **UNKNOWN. Not measured. This is not the "
        "same as passing.** |",
        "| dark hatch | below the scored band — neither side scores "
        "there |",
        "| yellow outline | the reference contour |",
        "| cyan outline | the candidate through the **accepted** pose "
        "camera |",
        "| amber | a value held at a bound by its prior rather than "
        "by the evidence |",
        "",
        "The unmeasured grey is the AF-RC1 UNKNOWN grey with a stripe "
        "added. Flat grey sitting next to agreement grey is exactly "
        "the confusion the brief forbids, so absence of evidence is "
        "given a texture no passing cell has.",
        "",
        "Green appears nowhere as a marker colour. The reference's "
        "eyes, tiara gems, necklace pendant and smoke are all "
        "saturated green and are not separable by hue, so a green "
        "marker would vanish exactly where a reader most needs to "
        "check the work.",
        "",
        "## Three things this pack says",
        "",
        f"**A. {grand['unknown']} of {grand['emitted']} frozen targets "
        f"are UNKNOWN** — {grand['measured']} carry a value and "
        f"{grand['gate_eligible']} are gate-eligible. That is not a "
        f"pass rate and must not be read as one. `skull_width` is "
        f"UNKNOWN in all four views, so **no skull-width comparison is "
        f"drawn anywhere in this pack**; the measurable frontal span "
        f"is `envelope_width_incl_ears_over_head_height`, which "
        f"**includes the ears** and is not a cranium width. It is "
        f"labelled by that name wherever it appears.",
        "",
        f"**B. Ears are the largest candidate-vs-reference landmark "
        f"residual in "
        f"{len(finding['views_where_ears_dominate'])} of the 4 views** "
        f"({', '.join(finding['views_where_ears_dominate'])}) — and "
        f"**every prior-comparable ear *ratio* read off the concept "
        f"sheet sits inside its authored band**. The band is not the "
        f"thing that disagrees. The built head is. A correction that "
        f"widened the band would be correcting the wrong object.",
        "",
        "  Stated precisely, because the distinction matters: the "
        "*ratios* (`ear_h_over_w`, `ear_height_over_skull`) are "
        "WITHIN_PRIOR_BAND wherever they are measurable. Three "
        "*absolute millimetre* readings are BELOW_PRIOR_BAND "
        f"({', '.join(finding['absolutes_outside_band']) or 'none'}), "
        "meaning the painted ears are shorter and narrower than the "
        "prior expects while keeping its proportions. Those rest on an "
        "image-to-world conversion and a camera scale, so they are "
        "weaker evidence than the ratios and are reported beside them, "
        "never instead of them.",
        "",
        f"**C. `rear_front_ratio` is verdict {verdict['verdict']}.** "
        f"`occiput.C` is OCCLUDED in all four views; the rearmost "
        f"pixel of the `sheet_profile` subject mask is the **ear and "
        f"its hoop stack**, not the braincase, and reporting it would "
        f"have been a region boundary defined by an occluder reported "
        f"as the region. It was refused. `crown.C` is occluded there "
        f"too, so the view cannot even supply a height to normalise a "
        f"depth by. The AF-RC1 finding stands unsettled — roughly +37% "
        f"rear depth wanted against a 25% architecture bound — the "
        f"**bound is KEPT** and the question **escalates to Gary**. "
        f"Producing no evidence for either answer is the result, not a "
        f"failure to produce one.",
        "",
        "## Per-region evidence",
        "",
        "Targets emitted / measured / UNKNOWN / gate-eligible, and the "
        "candidate-vs-reference landmark RMS per view. Re-reported "
        "from `pixel_targets.json` and the frozen "
        "`silhouette_residuals` block; nothing here is recomputed.",
        "",
        "| region | E | M | U | G | "
        + " | ".join(f"RMS {v.value}" for v in VIEW_ORDER) + " |",
        "| --- | --- | --- | --- | --- | "
        + " | ".join("---" for _ in VIEW_ORDER) + " |",
    ]
    for region in REGION_ORDER:
        total = census[region]["total"]
        cells = []
        for view in VIEW_ORDER:
            value = frozen.residual(view)["per_region_landmark_rms"].get(
                region)
            cells.append(f"{value:.5f}" if value is not None
                         else "**UNKNOWN**")
        lines.append(
            f"| `{region}` | {total['emitted']} | {total['measured']} "
            f"| {total['unknown']} | {total['gate_eligible']} | "
            + " | ".join(cells) + " |")
    lines += [
        f"| **all** | **{grand['emitted']}** | "
        f"**{grand['measured']}** | **{grand['unknown']}** | "
        f"**{grand['gate_eligible']}** | | | | |",
        "",
        f"{len(blind)} of the eleven regions — "
        + ", ".join(f"`{r}`" for r in blind)
        + " — have reference targets but **no paired candidate "
        "landmark in any view**, so their RMS is UNKNOWN rather than "
        "zero. `nose` and `jaw` are additionally UNKNOWN in "
        "`sheet_profile` alone. An empty cell is not a passing cell.",
        "",
        "## Per-view silhouette residual — never pooled",
        "",
        "| view | authority | IoU | Dice | scored cells | dominant "
        "region |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for view in VIEW_ORDER:
        residual = frozen.residual(view)
        lines.append(
            f"| `{view.value}` | {residual['authority']} | "
            f"{residual['silhouette_iou']:.6f} | "
            f"{residual['silhouette_dice']:.6f} | "
            f"{residual['scored_cells']} | "
            f"`{residual['dominant_region']}` |")
    lines += [
        "",
        "`silhouette_residuals.pooled` is `null` in the frozen data "
        "and **stays conceptually null here**: this pack computes no "
        "pooled IoU, no pooled landmark error and no single headline "
        "convergence number. IoU is **reporting only** — it decides "
        "nothing about any camera, and a low value on a candidate "
        "with known-wrong morphology is the measurement working, not "
        "the camera failing.",
        "",
        "## The cameras this pack renders through",
        "",
        "**Every camera here is from `factory/rc1g/data/"
        "pose_cameras.json` (ACCEPTED).** "
        "`factory/rc1g/data/reference_cameras.json` was **REJECTED** "
        "for geometry-driving use at Gary's Wave-B visual gate and is "
        "not loaded on any code path in this driver — the rejected "
        "pose survives only inside the accepted file's own "
        "`old_vs_new` provenance block.",
        "",
        "| view | yaw | pitch | roll | prior compliance | yaw "
        "determined by | free fit without prior |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for view in VIEW_ORDER:
        record = frozen.camera(view)
        cam = record["camera"]
        fit = record["pose_fit"]
        lines.append(
            f"| `{view.value}` | {cam['yaw_deg']:.3f} | "
            f"{cam['pitch_deg']:.3f} | {cam['roll_deg']:.3f} | "
            f"{fit['view_prior_compliance']} | "
            f"{fit['yaw_determined_by']} | "
            f"{fit['free_fit_no_prior']['yaw_deg']:.2f} |")
    lines += [
        "",
        "Two views sit **AT_BOUND**: their yaw is held by the prior, "
        "not by the evidence. Every board built from one says so on "
        "its face.",
        "",
        "## `sheet_three_quarter` is RESTRICTED_DIAGNOSTIC",
        "",
        "For **every** region, not merely for some. Its yaw is "
        "`+80.000°` **AT_BOUND** against a free-anchor optimum of "
        "`−24.35°` — the prior is holding it, the evidence is not. "
        "Every three-quarter board in this pack "
        "(`concept_landmarks_threequarter.png`, "
        "`camera_match_threequarter.png`, "
        "`reference_vs_lb2r2_threequarter.png`, "
        "`landmark_error_threequarter.png`) carries a visible amber "
        "restriction strip. It is shown because hiding evidence is "
        "worse than showing it. **It is never something to judge "
        "convergence by**, and it contributes no gate-eligible target.",
        "",
        "## Sides are anatomical",
        "",
        "`.L` / `.R` are the **character's** own left and right, "
        "matching `+X = character left`. In a frontal view the "
        "character's left appears on the **viewer's right**. A "
        "mirrored correction still improves a symmetric metric, so it "
        "would not announce itself — check this on "
        "`concept_landmarks_front.png` before trusting anything "
        "downstream.",
        "",
        "One live disagreement, already open for the human gate: "
        "`factory/rc1g/views.py` describes `sheet_profile` in prose as "
        "*\"the character's LEFT profile\"*, while the annotation data "
        "records `shows_anatomical_side: R`. **The data is what every "
        "lane consumes**, and this pack derives the profile's facing "
        "direction from the annotation (`nose_tip.C` against "
        "`ear_tip.R`) rather than from the prose. The prose is a "
        "frozen-interface file this lane may not edit; it is reported "
        "here, not worked around.",
        "",
        "## Why there are no challenger boards",
        "",
        "The mission is that Gary receives the initial reference "
        "comparison, meaningful champion milestones, the final "
        "convergence candidate and unresolved architecture limits — "
        "**not dozens of failed challengers**. No correction wave has "
        "run, so there are no challengers to summarise. The "
        "historically rejected heads are recorded as a table and are "
        "deliberately **not re-rendered** here:",
        "",
        "| head | status | where it was rejected |",
        "| --- | --- | --- |",
        "| `feline-head-1.0.0` (LB-2) | REJECTED | bulbous rear "
        "capsule, face pasted on the front, tall skinny rabbit ears |",
        "| `feline-head-1.1.0` family (LB-2R1) | REJECTED | blunt "
        "pig/bat creature, no chin, slit eyes, blocky ears |",
        "| `feline-head-2.0.0` (LB-2R2) | **unapproved WIP** | last "
        "human read: *\"still too flat / box-like\"* |",
        "",
        "Their renders live in the AF-RC1 pack "
        "(`builds/_review/reference-convergence/`) and are not copied "
        "forward. One board per rejected head would be the flooding "
        "the brief forbids.",
        "",
        "## The pictures are the measurements",
        "",
        "Every board that shows a number redraws it from the frozen "
        "artefact and is checked against it. "
        f"**{sum(1 for c in checks['checks'] if c['agrees'])} of "
        f"{len(checks['checks'])} agreement checks pass"
        f"{_failed_suffix(checks)}.** The silhouette overlays "
        "reproduce the "
        "frozen IoU, Dice and scored-cell count to the last recorded "
        "digit; the landmark-error segments end exactly where the "
        "frozen per-landmark delta says they end. A board that "
        "disagreed with its data would be a hard failure of this lane, "
        "not a cosmetic issue.",
        "",
        "## Inputs, by digest",
        "",
        "| artefact | sha256 |",
        "| --- | --- |",
    ]
    for name, digest in sorted(frozen.digests.items()):
        lines.append(f"| `{name}` | `{digest}` |")
    lines += [
        "",
        "`assets/` is NEVER_OWNABLE. The PRIMARY concept sheet is read "
        "through the frozen view registry and **is never copied into "
        "this pack**; only crops of it appear, drawn at render time. "
        "The `EXCLUDED_FROM_DESIGN_TARGET` graffiti image is never "
        "loaded and appears on no code path here. Beeruz is "
        "`OWNED_ORIGINAL`, `exact_reproduction=false`, commercial "
        "**not** cleared, protected-character constraint **active**; "
        "no similarity score in this pack overrides that, and none is "
        "presented as though it could.",
        "",
        "## Known defects this pack carries rather than hides",
        "",
        "- **F1 (HIGH, unfixed)** — "
        "`factory/rc1/targets.py::convert_image_to_world` multiplies "
        "by `subject_scale` where `rc1.camera.project` requires "
        "dividing (error factor `subject_scale²`, 6.51× on "
        "`sheet_front`). `factory/rc1/` is a forbidden path for this "
        "lane and a pinned input; this driver **does not import that "
        "module**, and an agreement check asserts it was never "
        "reached. It remains the Lead's to schedule.",
        "- **F4 (MEDIUM)** — `sheet_closeup` reads systematically "
        "narrower than `sheet_front` (four independently annotated "
        "lateral spans clustering at −11.7% to −13.3%; the verticals "
        "agree to 2.2%). That is why the frontal conflicts exist. This "
        "pack shows both views' values side by side and **never "
        "averages them**.",
        "- The frozen `pixel_targets.json` prose contains "
        "mojibake — em dashes stored as `â€”` — from a "
        "double-encoded write. It is cosmetic, it is in a file this "
        "lane may not edit, and text quoted from it is folded to ASCII "
        "before being drawn. Reported so it is fixed deliberately "
        "rather than discovered.",
        "",
        "## What this pack deliberately does not do",
        "",
        "- It does not approve, promote, integrate or merge anything.",
        "- It does not propose a correction, name a parameter to "
        "change, or rank candidates.",
        "- It does not compute any pooled or headline number.",
        "- It does not recompute a single frozen target value; it "
        "redraws them and checks the redrawing.",
        "- It does not fill an UNKNOWN from an anatomy prior, and it "
        "does not conflate `REFERENCE_PIXEL` with `ANATOMY_PRIOR` "
        "evidence anywhere.",
        "",
        f"Built by `{RENDER_REVIEW_VERSION}`.",
    ]
    path = out / "REVIEW.md"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------


def parse_args():
    argv = sys.argv
    extra = argv[argv.index("--") + 1:] if "--" in argv else (
        argv[1:] if bpy is None else [])
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--stage", choices=("pack", "render", "all"),
                        default="all")
    args = parser.parse_args(extra)
    out = args.out.resolve()
    # The namespace jail is keyed on the namespace NAME, not on which
    # checkout it sits in. This lane runs from a worktree while the
    # broker resolves `required_outputs` against the MAIN repo, so the
    # pack has to be buildable into either copy of
    # `builds/_review/rc1g-reference-grounding/` — and into nothing
    # else, in either.
    if out.parts[-len(NAMESPACE_PARTS):] != NAMESPACE_PARTS:
        raise SystemExit(
            f"refusing to write outside this lane's output namespace "
            f"{'/'.join(NAMESPACE_PARTS)}; got {out}")
    return args, out


def build_pack(out: Path) -> dict:
    frozen = Frozen()
    renders = load_renders(out)
    render_meta = renders.pop("meta", None) if renders else None

    written = []
    for view in VIEW_ORDER:
        written.append(board_concept_landmarks(frozen, view, out))
    for view in (ViewId.SHEET_FRONT, ViewId.SHEET_PROFILE):
        written.append(board_reference_silhouette(frozen, view, out))
        written.append(board_silhouette_overlay(frozen, view, out))
    for view in (ViewId.SHEET_FRONT, ViewId.SHEET_THREE_QUARTER,
                 ViewId.SHEET_PROFILE):
        written.append(board_camera_match(frozen, view, out, renders))
        written.append(board_reference_vs_candidate(frozen, view, out,
                                                    renders))
    for view in (ViewId.SHEET_FRONT, ViewId.SHEET_THREE_QUARTER):
        written.append(board_landmark_error(frozen, view, out))
    written.append(board_regional_error_map(frozen, out))
    written.append(board_region_evidence(frozen, out))
    written.append(board_ear_finding(frozen, out))
    written.append(board_rear_front_ratio(frozen, out))
    written.append(board_start_here(frozen, out, renders))

    checks = _agreement_checks(frozen)
    manifest = {
        "pack": "af-rc1g reference-grounding review",
        "render_review_version": RENDER_REVIEW_VERSION,
        "authority": "NONE. This pack reports measurements and shows "
                     "the pixels and geometry they came from. It does "
                     "not say any head is good, approves nothing and "
                     "promotes nothing. Gary is the visual gate.",
        "candidate": refcamera.CANDIDATE,
        "candidate_status": "UNAPPROVED WIP. LB-3 is BLOCKED.",
        "camera_source": "factory/rc1g/data/pose_cameras.json "
                         "(ACCEPTED at the Wave B-R1 gate). "
                         "reference_cameras.json was REJECTED for "
                         "geometry-driving use and is not read here.",
        "restricted_views": {
            RESTRICTED_VIEW.value:
                "RESTRICTED_DIAGNOSTIC for every region; yaw is "
                "AT_BOUND at +80.000 deg against a free-anchor optimum "
                "of -24.35 deg, so the prior holds it rather than the "
                "evidence. Every board built from it is labelled.",
        },
        "no_aggregate": "no pooled IoU, no pooled landmark error and "
                        "no headline convergence number is produced. "
                        "silhouette_residuals.pooled is null in the "
                        "frozen data and stays null in spirit here.",
        "legend": {
            "grey": "both silhouettes agree",
            "blue": "reference only; the candidate is missing mass",
            "red": "candidate only; the candidate has extra mass",
            "hatched grey": "UNKNOWN - not measured, which is NOT the "
                            "same as passing",
            "dark hatch": "below the scored band; neither side scores "
                          "there",
            "yellow outline": "the reference contour",
            "cyan outline": "the candidate through the accepted pose "
                            "camera",
            "amber": "a value held at a bound by its prior rather "
                     "than by the evidence",
        },
        "inputs": frozen.digests,
        "region_census": region_census(frozen),
        "ear_finding": ear_finding(frozen),
        "rear_front_ratio_verdict":
            frozen.targets["rear_front_ratio_verdict"],
        "agreement_checks": checks,
        "shaded_renders": render_meta,
        "artefacts": {},
    }
    review = write_review(frozen, out, manifest)
    written.append(review)
    for path in written:
        manifest["artefacts"][str(Path(path).relative_to(out))] = \
            file_digest(path)
    with open(out / "manifest.json", "w", encoding="utf-8",
              newline="") as handle:
        handle.write(json.dumps(manifest, indent=2, sort_keys=True)
                     + "\n")
    return manifest


def main() -> None:
    args, out = parse_args()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("render", "all") and bpy is not None:
        meta = render_stage(out)
        print(json.dumps({"stage": "render",
                          "min_iou_vs_analytic":
                              meta["min_iou_vs_analytic"]}, indent=1))
        if args.stage == "render":
            return
    if args.stage == "render":
        raise SystemExit(
            "the render stage needs bpy; run this file under the "
            "pinned Blender from config/factory.toml")
    manifest = build_pack(out)
    print(json.dumps({
        "out": str(out),
        "artefacts": len(manifest["artefacts"]),
        "agreement_checks_pass": manifest["agreement_checks"]["all_agree"],
        "shaded_renders": bool(manifest["shaded_renders"]),
        "python": platform.python_version(),
    }, indent=1))


if __name__ == "__main__":
    main()
