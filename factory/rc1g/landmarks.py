"""AF-RC1G REFERENCE LANDMARKS — the first image-space annotation set.

Every point here is read off the tracked PRIMARY concept sheet. Nothing
here consults `feline_anatomy.py`: an anatomy prior would make the whole
pixel-grounding wave circular, because the engine would then "discover"
numbers somebody already typed in. The one thing this module is allowed
to know about the desired head is *where its features are in the
picture*.

TWO KINDS OF POINT, KEPT APART

  MECHANICAL   derived by an operation on the reference pixels — a
               silhouette extremum, a blob centroid, a blob's extreme
               point along its own principal axis. Reproducible from
               the sheet bytes alone: re-running `build_landmarks()`
               on the same file gives the same number.
  READ         placed by a human/agent reading a magnified crop. These
               are the genuinely low-contrast interior points, and they
               are recorded at `Confidence.ESTIMATED`, never MEASURED.
               Saying "I judged this" is worth more than a false
               MEASURED.

`derived_by` on every record says which it was, and `method` says
exactly how. A reader who wants only reproducible evidence can filter
on it.

WHAT THIS MODULE DOES NOT DO

  * It does not own a canonical silhouette mask. `factory/rc1g/
    silhouettes.py` (a different lane) does. The mask built here is
    LANE-LOCAL: the smallest thing that will place a landmark, built
    independently so that the two lanes' numbers can be compared rather
    than shared. Where they disagree, that disagreement is evidence.
  * It does not fit a camera, convert to world units, or compare a
    render. A landmark here is a coordinate in a named view's crop and
    nothing more.

THE SIDE CONVENTION, AND A MEASURED DISAGREEMENT WITH THE VIEW PROSE

`contracts.viewer_side_of` is the authority: in a FRONT view the
character's LEFT appears on the VIEWER's RIGHT. This module never
hard-codes which anatomical side is which; it derives it, per view,
from `_facing_sign()` — see that function for the derivation and for
the three places where the measured answer is the mirror of the prose
in `views.VIEWS[...]` and `views.RECON`. The prose is descriptive text,
not a consumed value; the frozen *code* is correct and is used as-is.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.rc1.contracts import Confidence, Region, digest
from factory.rc1.pngio import read_png, write_png
from factory.rc1g import views as _views
from factory.rc1g.contracts import (
    BILATERAL_VIEWS,
    LANDMARK_SCHEMA_VERSION,
    LANDMARKS,
    SILHOUETTE_DERIVABLE,
    VIEW_ORDER,
    AnnotationError,
    Side,
    ViewId,
    Visibility,
    landmark,
    landmark_region,
    landmark_side,
    mirror_of,
    to_normalised,
    usable_landmark,
)

LANDMARKS_VERSION = "rc1g-reference-landmarks-0.1.0"

DATA_PATH = (Path(__file__).resolve().parent / "data"
             / "reference_landmarks.json")


class LandmarkDataError(AnnotationError):
    """The stored annotation set is inconsistent with the contract."""


# =====================================================================
# 1. The lane-local anatomy mask
# =====================================================================

#: Channel-max above which a pixel is subject rather than backdrop.
#: `views.RECON` proposes 0.12; re-derived here rather than trusted.
#: Sweeping 0.10 / 0.12 / 0.14 over all four views reproduces the
#: recorded head extents exactly at 0.12, and 0.14 is a cliff — the
#: close-up's largest component sheds the shoulders there. 0.12 sits in
#: the flat part of the histogram between a backdrop mode at 0.07 and
#: the subject.
BACKDROP_THRESHOLD = 0.12

#: The character's skin is purple: blue above green everywhere,
#: including in shadow. Gold (jewelry, the tiara), the cream joint and
#: every saturated green (eyes, gems, smoke, garment) all fail it. This
#: is what separates "the head" from "the head wearing earrings", and
#: it is a MATERIAL test, not a hue threshold on green — see the green
#: trap in the worker protocol.
def _is_flesh(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 2] > rgb[..., 1]


#: The dark mouth crease drops below BACKDROP_THRESHOLD for two to
#: three rows and splits the chin off as its own component; without
#: bridging, the close-up's "head" stops at the mouth. One dilation
#: step re-joins gaps of up to two pixels. Two steps still agree on the
#: close-up and the three-quarter, but leak into the neck on the front
#: and profile, so the radius is pinned at the smallest value that
#: fixes the observed defect.
BRIDGE_RADIUS = 1

#: How far the outline may wobble back outward before the neck search
#: decides it has reached the shoulder. Two pixels absorbs the painted
#: edge's own jitter without letting a real flare through.
REVERSAL_TOLERANCE = 2

_SHEET_CACHE: dict = {}


def _sheet_rgb() -> np.ndarray:
    if "rgb" not in _SHEET_CACHE:
        _views.verify_sheet()
        image = read_png(_views.sheet_path())
        _SHEET_CACHE["rgb"] = image[:, :, :3].astype(np.float64) / 255.0
    return _SHEET_CACHE["rgb"]


def view_rgb(view: ViewId) -> np.ndarray:
    """The view's own crop of the sheet as float RGB in [0, 1]."""
    box = _views.view_crop(view)
    sheet = _sheet_rgb()
    return sheet[box["y0"]:box["y1"], box["x0"]:box["x1"], :]


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    out = mask
    for _ in range(radius):
        grown = out.copy()
        grown[1:, :] |= out[:-1, :]
        grown[:-1, :] |= out[1:, :]
        grown[:, 1:] |= out[:, :-1]
        grown[:, :-1] |= out[:, 1:]
        out = grown
    return out


def _label(mask: np.ndarray) -> tuple:
    """4-connected labelling. Two-pass union-find; deterministic."""
    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    parent = [0]

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nxt = 1
    for y in range(height):
        row = mask[y]
        prev = labels[y - 1] if y else None
        for x in range(width):
            if not row[x]:
                continue
            up = int(prev[x]) if prev is not None else 0
            left = int(labels[y, x - 1]) if x else 0
            if up and left:
                labels[y, x] = min(up, left)
                union(up, left)
            elif up or left:
                labels[y, x] = up or left
            else:
                parent.append(nxt)
                labels[y, x] = nxt
                nxt += 1
    roots = sorted({find(i) for i in range(1, nxt)})
    compact = {root: index + 1 for index, root in enumerate(roots)}
    lut = np.zeros(nxt, dtype=np.int32)
    for i in range(1, nxt):
        lut[i] = compact[find(i)]
    return lut[labels], len(roots)


def _largest(mask: np.ndarray) -> np.ndarray:
    labels, count = _label(mask)
    if count == 0:
        return np.zeros_like(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(sizes.argmax())


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Anything the backdrop cannot reach from the border is interior.

    This is what puts the EYES back inside the head: they are green, so
    `_is_flesh` rejects them, but they are enclosed by flesh and are
    therefore holes. Filling them is what later lets the eye search be
    "green INSIDE the head" rather than "green".
    """
    height, width = mask.shape
    labels, _ = _label(~mask)
    outside = set()
    outside.update(int(v) for v in labels[0, :])
    outside.update(int(v) for v in labels[height - 1, :])
    outside.update(int(v) for v in labels[:, 0])
    outside.update(int(v) for v in labels[:, width - 1])
    outside.discard(0)
    if not outside:
        return np.ones_like(mask)
    return ~np.isin(labels, sorted(outside))


_MASK_CACHE: dict = {}


def anatomy_mask(view: ViewId) -> np.ndarray:
    """The head's own pixels in this view: flesh, no jewelry, no smoke.

    NOT a head mask in the strict sense at the bottom edge — in the two
    frontal views its lower boundary is the shading break between the
    lit chin and the shadowed underjaw, not a silhouette against the
    backdrop. Landmarks that depend on that edge say so and are
    ESTIMATED.
    """
    view = ViewId(view)
    if view not in _MASK_CACHE:
        rgb = view_rgb(view)
        flesh = (rgb.max(axis=2) > BACKDROP_THRESHOLD) & _is_flesh(rgb)
        joined = _largest(_dilate(flesh, BRIDGE_RADIUS)) & flesh
        _MASK_CACHE[view] = _fill_holes(joined)
    return _MASK_CACHE[view]


def _erode(mask: np.ndarray, radius: int) -> np.ndarray:
    return ~_dilate(~mask, radius)


def subject_mask(view: ViewId) -> np.ndarray:
    """Everything that is not backdrop: head, jewelry, garment, smoke.

    Used only for the two things the anatomy mask cannot give:

      * the CRANIAL TOP PROFILE. The tiara's central gold spike sits
        exactly on the skull's top centre and is not flesh, so the
        anatomy mask has a four-column notch there that plunges 60 px —
        reading a crown off it would put the crown inside the forehead.
        The tiara is worn ON the skull, so for the top profile alone the
        subject outline is the better evidence.
      * EAR TIPS, whose last two to four rows are gold rim light on the
        ear's own edge, dropped by the flesh test.

    It is NOT used for anything lateral: the hoops, the joint and the
    smoke all sit on the subject outline there.
    """
    rgb = view_rgb(view)
    return _fill_holes(_largest(rgb.max(axis=2) > BACKDROP_THRESHOLD))


_INTERIOR_CACHE: dict = {}


def head_interior(view: ViewId) -> np.ndarray:
    """The anatomy mask with its shading leaks sealed.

    The eye apertures are green, so the flesh test rejects them; they
    come back as filled holes — but only where the surrounding ring of
    flesh is unbroken. On the far side of the close-up's turn the
    shadowed cheek breaks that ring, the "hole" drains to the outside,
    and one eye of the pair disappears. A morphological closing seals
    breaks of up to six pixels before the fill, which recovers the eye
    without moving the outline.
    """
    view = ViewId(view)
    if view not in _INTERIOR_CACHE:
        anat = anatomy_mask(view)
        _INTERIOR_CACHE[view] = _erode(_fill_holes(_dilate(anat, 3)), 3)
    return _INTERIOR_CACHE[view]


# ---------------------------------------------------------------------
# Silhouette profiles
# ---------------------------------------------------------------------


def outward_neighbour(view: ViewId, point, direction, reach=5) -> bool:
    """Is something DRAWN just outside the anatomy boundary here?

    A silhouette extremum is only a measurement of the anatomy if what
    lies immediately beyond it is backdrop. If instead there is more
    paint there — a gold hoop, the lit joint, the smoke — then the
    outline at that point is where the anatomy disappears BEHIND an
    object, and the extremum is a lower bound, not a measurement.

    Two subject pixels in a row are required, starting one pixel out,
    so the anti-aliased fringe of the anatomy's own edge (which fails
    the flesh test but is still the head) does not raise a false
    occlusion.
    """
    subject = subject_mask(view)
    height, width = subject.shape
    dx, dy = direction
    hits = 0
    for step in range(1, reach + 1):
        x = int(round(point[0] + dx * step))
        y = int(round(point[1] + dy * step))
        if not (0 <= x < width and 0 <= y < height):
            return False
        if subject[y, x]:
            hits += 1
            if hits >= 2:
                return True
        else:
            hits = 0
    return False


def _row_extents(mask: np.ndarray) -> dict:
    out = {}
    for y in range(mask.shape[0]):
        xs = np.nonzero(mask[y])[0]
        if xs.size:
            out[y] = (int(xs.min()), int(xs.max()))
    return out


def _col_top(mask: np.ndarray) -> dict:
    out = {}
    for x in range(mask.shape[1]):
        ys = np.nonzero(mask[:, x])[0]
        if ys.size:
            out[x] = int(ys.min())
    return out


def _centroid_of_extreme(values: dict, pick) -> tuple:
    """(key-centroid, extreme value) over the keys attaining `pick`.

    A flat run — an ear edge that is vertical for twenty rows — has no
    single extreme pixel. Taking the centroid of the tied run is
    deterministic where "the first one found" is an artefact of scan
    order.
    """
    best = pick(values.values())
    keys = [k for k, v in values.items() if v == best]
    return float(sum(keys)) / len(keys), float(best)


# =====================================================================
# 2. Which anatomical side is which, in this view
# =====================================================================


def _facing_sign(view: ViewId) -> int:
    """+1 if the character faces the viewer's right, -1 if left, 0 frontal.

    Derived, not asserted: the near eye (the larger of the green blobs
    inside the head) sits toward the front of the skull, so its offset
    from the head's own horizontal centre gives the direction the face
    points.

    WHY THIS MATTERS, AND WHERE IT DISAGREES WITH THE VIEW PROSE

    A subject facing the viewer's right presents their RIGHT side. That
    is forced by the frozen convention itself: `viewer_side_of` puts the
    character's left on the viewer's right in a frontal view, so yawing
    the head toward its own left swings the nose to the viewer's right
    AND swings the character's left side away from the camera. Facing
    viewer-right therefore shows the character's RIGHT.

    Measured here:
      SHEET_PROFILE        near eye at x=115, head centre x=97  -> +1
                           => the character's RIGHT side is shown.
      SHEET_THREE_QUARTER  near eye at x=88, head centre x=100  -> -1
                           => the character's LEFT side is shown, and
                              the near ear and the clear eye are LEFT.

    `views.VIEWS[SHEET_PROFILE]["what"]` calls it "the character's LEFT
    profile, facing the viewer's right", and
    `views.VIEWS[SHEET_THREE_QUARTER]["what"]` says "only the
    character's RIGHT eye reads clearly". Both are the mirror of the
    measurement, and the profile string is self-contradictory under the
    frozen convention. This is prose in a frozen file, not a consumed
    value, so this lane derives the side from pixels and reports the
    discrepancy rather than editing a shared base.
    """
    if view in BILATERAL_VIEWS:
        return 0
    blobs = _green_blobs(view)
    if not blobs:
        raise LandmarkDataError(
            f"{view.value}: no interior green blob, so the facing "
            f"direction cannot be measured")
    near = max(blobs, key=lambda blob: blob["area"])
    mask = anatomy_mask(view)
    xs = np.nonzero(mask.any(axis=0))[0]
    centre = (float(xs.min()) + float(xs.max())) / 2.0
    return 1 if near["cx"] > centre else -1


def _side_at_viewer_left(view: ViewId) -> Side:
    """The anatomical side that appears on the VIEWER's left.

    Only meaningful in a bilateral view. A profile or three-quarter
    projects both sides onto the same region, so asking which side is
    "on the left" there invites exactly the mirror error rule 2 warns
    about; it raises instead of answering.
    """
    if view not in BILATERAL_VIEWS:
        raise LandmarkDataError(
            f"{ViewId(view).value} is not bilateral; there is no "
            f"anatomical side 'on the viewer's left' in it")
    # frontal: the character faces us, so its left is our right
    return Side.RIGHT


def near_side(view: ViewId) -> Side | None:
    """The anatomical side a one-sided view actually shows."""
    if view in BILATERAL_VIEWS:
        return None
    return Side.RIGHT if _facing_sign(view) > 0 else Side.LEFT


# =====================================================================
# 3. Green blobs, and the eyes among them
# =====================================================================


def _green_blobs(view: ViewId) -> list:
    """Saturated-green components lying INSIDE the head.

    Colour alone cannot do this: the eyes, the tiara gems, the necklace
    pendant and the smoke are all saturated green, with the gems and the
    smoke MORE green than the eyes. What separates them is that the
    smoke, the pendant and the garment are not inside the head at all
    (the anatomy mask excludes them), and the gems are near the midline
    rather than a distant symmetric pair (rejected in `_eye_pair`).
    """
    rgb = view_rgb(view)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    inside = head_interior(view)
    green_mask = inside & (green >= red) & (green >= blue) & \
        (rgb.max(axis=2) > BACKDROP_THRESHOLD)
    labels, count = _label(green_mask)
    blobs = []
    for index in range(1, count + 1):
        ys, xs = np.nonzero(labels == index)
        if ys.size < 8:
            continue
        blobs.append({
            "area": int(ys.size),
            "cx": float(xs.mean()),
            "cy": float(ys.mean()),
            "xs": xs,
            "ys": ys,
        })
    blobs.sort(key=lambda blob: -blob["area"])
    return blobs


def _eye_pair(view: ViewId) -> tuple | None:
    """The largest mirror-symmetric pair of interior green blobs.

    Returns (viewer_left_blob, viewer_right_blob) or None.

    The three constraints are what reject the tiara: the gems sit on the
    midline (they fail the separation test), are stacked vertically
    (they fail the same-height test) and are unequal (they fail the
    similar-area test). No hue threshold is involved.
    """
    blobs = _green_blobs(view)
    mask = anatomy_mask(view)
    ys, xs = np.nonzero(mask)
    width = float(xs.max() - xs.min())
    height = float(ys.max() - ys.min())
    best = None
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            a, b = blobs[i], blobs[j]
            if abs(a["cy"] - b["cy"]) > 0.03 * height:
                continue
            if abs(a["cx"] - b["cx"]) < 0.15 * width:
                continue
            smaller = min(a["area"], b["area"])
            larger = max(a["area"], b["area"])
            if smaller < 0.4 * larger:
                continue
            score = a["area"] + b["area"]
            if best is None or score > best[0]:
                best = (score, a, b)
    if best is None:
        return None
    _, a, b = best
    return (a, b) if a["cx"] < b["cx"] else (b, a)


def _blob_axis_points(blob: dict) -> dict:
    """Extreme points of a blob along its own principal axis.

    The eye is an almond lying at a slant; its corners are the extremes
    along the LONG axis, not the extremes in x. Taking them in x would
    bias every canthus toward the horizontal and would do so
    asymmetrically for a slanted pair.
    """
    xs = blob["xs"].astype(np.float64)
    ys = blob["ys"].astype(np.float64)
    cx, cy = xs.mean(), ys.mean()
    dx, dy = xs - cx, ys - cy
    cov = np.array([[float((dx * dx).mean()), float((dx * dy).mean())],
                    [float((dx * dy).mean()), float((dy * dy).mean())]])
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    axis = eigenvectors[:, int(np.argmax(eigenvalues))]
    if axis[0] < 0:                       # point it toward +x, always
        axis = -axis
    projection = dx * axis[0] + dy * axis[1]
    lo = int(np.argmin(projection))
    hi = int(np.argmax(projection))
    top = ys.min()
    bottom = ys.max()
    return {
        "centre": (float(cx), float(cy)),
        "end_low_x": (float(xs[lo]), float(ys[lo])),
        "end_high_x": (float(xs[hi]), float(ys[hi])),
        "apex_upper": (float(xs[ys == top].mean()), float(top)),
        "apex_lower": (float(xs[ys == bottom].mean()), float(bottom)),
    }


# =====================================================================
# 4. Mechanical silhouette derivation
# =====================================================================


def silhouette_features(view: ViewId) -> dict:
    """Every landmark this view can give up from its outline alone.

    Values are (x, y) in the view's own crop pixels.
    """
    view = ViewId(view)
    mask = anatomy_mask(view)
    rows = _row_extents(mask)
    ys = sorted(rows)
    out: dict = {}

    # The TOP profile comes from the subject outline, not the anatomy
    # mask — see `subject_mask` for why (the tiara spike and the ears'
    # gold rim light are both worn/lit anatomy, not separate objects).
    # Restricted to the anatomy mask's own column range so the smoke
    # and the shoulders cannot contribute a "tip".
    subj_tops = _col_top(subject_mask(view))
    anat_cols = np.nonzero(mask.any(axis=0))[0]
    x_lo, x_hi = int(anat_cols.min()), int(anat_cols.max())
    tops = {x: t for x, t in subj_tops.items() if x_lo <= x <= x_hi}
    head_height = ys[-1] - ys[0]

    # --- ear tips: the two highest points, one each side of centre ---
    centre = (x_lo + x_hi) / 2.0
    left_cols = {x: t for x, t in tops.items() if x < centre}
    right_cols = {x: t for x, t in tops.items() if x > centre}
    tips = {}
    for key, cols in (("viewer_left", left_cols),
                      ("viewer_right", right_cols)):
        if cols:
            tx, ty = _centroid_of_extreme(cols, min)
            tips[key] = (tx, ty)

    # --- the cranial span between the ears ---------------------------
    # There is no V-shaped notch in this character: the ears rise from
    # the sides of a cranial vault whose top profile is FLAT to about
    # two pixels across the span between them. So the crown is taken as
    # that span's own centre rather than as an apex that does not
    # exist, and the flatness is recorded on the record.
    if len(tips) == 2:
        xl, xr = tips["viewer_left"][0], tips["viewer_right"][0]
        between = {x: t for x, t in tops.items() if xl < x < xr}
        if between:
            valley_y = max(between.values())
            deep_enough = all(
                valley_y - tips[k][1] > 0.12 * head_height
                for k in tips)
            seed = max(between, key=lambda x: (between[x], -abs(x - centre)))
            run = [seed]
            x = seed - 1
            while x in between and between[x] >= valley_y - 4:
                run.append(x)
                x -= 1
            x = seed + 1
            while x in between and between[x] >= valley_y - 4:
                run.append(x)
                x += 1
            run.sort()
            if deep_enough and len(run) >= 5:
                mid = (run[0] + run[-1]) / 2.0
                span_top = min(between[x] for x in run)
                at_mid = min(run, key=lambda x: (abs(x - mid), x))
                out["crown"] = (mid, float(between[at_mid]))
                out["crown_span"] = (run[0], run[-1], span_top,
                                     valley_y)
                for key, point in tips.items():
                    out[f"ear_tip@{key}"] = point

                # outermost ear point: rows at or above the crown row
                limit = out["crown"][1]
                upper = {y: rows[y] for y in ys if y <= limit}
                if upper:
                    lefts = {y: v[0] for y, v in upper.items()}
                    rights = {y: v[1] for y, v in upper.items()}
                    ey, ex = _centroid_of_extreme(lefts, min)
                    out["ear_side@viewer_left"] = (ex, ey)
                    ey, ex = _centroid_of_extreme(rights, max)
                    out["ear_side@viewer_right"] = (ex, ey)

    if "crown" not in out:
        # one-sided view, or the ears overlap the cranial top: keep the
        # single highest point as the near ear's tip and nothing else.
        tx, ty = _centroid_of_extreme(tops, min)
        out["ear_tip@near"] = (tx, ty)
        limit = ys[0] + 0.55 * head_height
        upper = {y: rows[y] for y in ys if y <= limit}
        lefts = {y: v[0] for y, v in upper.items()}
        rights = {y: v[1] for y, v in upper.items()}
        ey, ex = _centroid_of_extreme(lefts, min)
        out["ear_side@viewer_left"] = (ex, ey)
        ey, ex = _centroid_of_extreme(rights, max)
        out["ear_side@viewer_right"] = (ex, ey)

    # --- lowest point of the mask ------------------------------------
    bottom_y = ys[-1]
    bx = [x for x in range(mask.shape[1]) if mask[bottom_y, x]]
    out["chin_bottom"] = (float(sum(bx)) / len(bx), float(bottom_y))

    # --- foremost point, for the one-sided views ---------------------
    if view not in BILATERAL_VIEWS:
        sign = _facing_sign(view)
        picker = (lambda v: max(v)) if sign > 0 else (lambda v: min(v))
        edge = {y: rows[y][1 if sign > 0 else 0] for y in ys}
        fy, fx = _centroid_of_extreme(edge, picker)
        out["front_extreme"] = (fx, fy)
    out["rows"] = rows
    out["tops"] = tops
    return out


def lateral_extremes_in_band(view: ViewId, y0: float, y1: float,
                             rim_lit=False) -> tuple:
    """Outermost silhouette point on each side within a row band.

    With `rim_lit`, the SUBJECT outline is preferred where it reaches
    further out and still lies inside the head's own column range.
    That case is real and it costs a lot of width if ignored: on the
    character's right cheek the close-up paints a deep shadow that
    falls below the backdrop threshold, with a thin rim-lit sliver
    beyond it. The flesh mask sees only the lit sliver's inner edge and
    under-reports the jaw by seventeen pixels, about 6% of the head
    width, in the direction that would make a candidate head look too
    wide. Anything reaching beyond the head's column range is smoke or
    the joint, and the flesh answer is kept instead.
    """
    anat_rows = _row_extents(anatomy_mask(view))
    band = {y: v for y, v in anat_rows.items() if y0 <= y <= y1}
    if not band:
        return None, None
    lefts = {y: v[0] for y, v in band.items()}
    rights = {y: v[1] for y, v in band.items()}
    ly, lx = _centroid_of_extreme(lefts, min)
    ry, rx = _centroid_of_extreme(rights, max)
    left, right = (lx, ly), (rx, ry)
    if rim_lit:
        cols = np.nonzero(anatomy_mask(view).any(axis=0))[0]
        x_lo, x_hi = int(cols.min()), int(cols.max())
        subj = _row_extents(subject_mask(view))
        sband = {y: v for y, v in subj.items() if y0 <= y <= y1}
        if sband:
            sy, sx = _centroid_of_extreme(
                {y: v[0] for y, v in sband.items()}, min)
            if x_lo <= sx < left[0]:
                left = (sx, sy)
            sy, sx = _centroid_of_extreme(
                {y: v[1] for y, v in sband.items()}, max)
            if right[0] < sx <= x_hi:
                right = (sx, sy)
    return left, right


def neck_junctions(view: ViewId) -> dict:
    """Where the head silhouette meets the neck: the deepest concavity.

    Below the eyes the outline moves inward all the way down the jaw,
    reaches its most inward point at the neck, and then turns back out
    for the shoulder. That most-inward point IS the junction, and it is
    a far steadier thing to find than a "corner": a flatness test fires
    early on any locally straight stretch of cheek, and the narrowest
    point of the neck is lower than the junction.

    Read off the SUBJECT outline, because the anatomy mask stops at the
    chin and a flesh mask wide enough to keep the neck tapers to a
    point at the bottom, which would win the inwardness test for the
    wrong reason.

    A result is REJECTED if it lands outside the head's own column
    range: that means the outline there is not the neck at all but
    something in front of it — in `SHEET_CLOSEUP` the smoke plume,
    which hides the character's left neck junction completely.
    """
    mask = subject_mask(view)
    rows = _row_extents(mask)
    anat_cols = np.nonzero(anatomy_mask(view).any(axis=0))[0]
    x_lo, x_hi = int(anat_cols.min()) - 2, int(anat_cols.max()) + 2
    eyes = _eye_pair(view) or (_green_blobs(view) or [None])[:1]
    eye_rows = [b["cy"] for b in eyes if b]
    if not eye_rows:
        return {}
    start = max(eye_rows)
    ordered = [y for y in sorted(rows) if y > start]
    if not ordered:
        return {}
    out: dict = {}
    for name, index, inward in (("viewer_left", 0, 1),
                                ("viewer_right", 1, -1)):
        best_value = None
        best_row = None
        for y in ordered:
            value = rows[y][index] * inward
            if best_value is None or value > best_value:
                best_value, best_row = value, y
            elif best_value - value > REVERSAL_TOLERANCE:
                break          # the outline has turned back out: the
                               # shoulder. Everything below is not neck.
        if best_value is None:
            continue
        edge_x = float(best_value * inward)
        if not (x_lo <= edge_x <= x_hi):
            continue
        out[name] = (edge_x, float(best_row))
    return out


# =====================================================================
# 5. The READ points — placed by eye on magnified crops
# =====================================================================

#: view -> id -> (x, y, visibility, note)
#: Crop pixels, read at 5x-14x magnification with a 10-pixel grid.
#: These are the interior, low-contrast points the brief says need
#: judgement. All are ESTIMATED. A value of None means "looked for it,
#: could not place it" and is paired with a visibility that forbids a
#: coordinate.
_V, _P, _O = Visibility.VISIBLE, Visibility.PARTIAL, Visibility.OCCLUDED

READ_POINTS: dict = {
    ViewId.SHEET_CLOSEUP: {
        "forehead_centre.C": (221.5, 150.0, _P,
                              "the tiara covers the lower forehead; "
                              "taken on the bare band between the "
                              "inter-ear notch and the tiara's upper "
                              "edge, so it is high on the plane"),
        "brow_peak.L": (265.5, 180.0, _V, None),
        "brow_peak.R": (176.0, 178.5, _V, None),
        "brow_inner.L": (252.5, 181.5, _V, None),
        "brow_inner.R": (200.5, 180.5, _V, None),
        "nose_root.C": (225.0, 215.0, _V, None),
        "nose_bridge.C": (229.0, 236.0, _V, None),
        "nose_tip.C": (232.5, 273.0, _V,
                       "lowest point of the dark nose pad, where the "
                       "philtrum groove begins; the pad/philtrum "
                       "boundary is soft"),
        "nose_side.L": (247.0, 259.5, _V, None),
        "nose_side.R": (217.5, 259.5, _V, None),
        "muzzle_upper.C": (231.0, 244.0, _V, None),
        "muzzle_lower.C": (229.5, 300.0, _V, None),
        "muzzle_side.L": (264.0, 271.0, _V,
                          "the muzzle mass does NOT reach the head's "
                          "outline: its lateral edge is the "
                          "whisker-pad crease, an interior shading "
                          "break about 30 px inside the cheek, so it "
                          "cannot be taken from a silhouette"),
        "muzzle_side.R": (186.0, 273.0, _V,
                          "whisker-pad crease, an interior shading "
                          "break well inside the cheek outline"),
        "whisker_pad_centre.L": (240.0, 275.5, _V, None),
        "whisker_pad_centre.R": (204.5, 278.5, _V, None),
        "mouth_upper.C": (229.5, 292.0, _V, None),
        "mouth_lower.C": (229.5, 299.0, _V, None),
        "mouth_corner.R": (197.0, 293.5, _V, None),
        "mouth_corner.L": (249.0, 293.0, _P,
                           "the lit joint is held in this corner and "
                           "its near end lands on the point; placed "
                           "from the lip line running under it"),
        "ear_root_front.L": (243.0, 133.0, _V, None),
        "ear_root_front.R": (153.0, 128.0, _V, None),
        "ear_root_rear.L": (300.0, 176.0, _P,
                            "the hoop stack crosses the rear base"),
        "ear_root_rear.R": (97.0, 180.0, _P,
                            "the hoop stack crosses the rear base"),
        "ear_inner.L": (293.0, 120.0, _V,
                        "deepest readable point of the concha; this "
                        "ear is the far side of the turn and its "
                        "cavity is foreshortened"),
        "ear_inner.R": (110.0, 118.0, _V, None),
        "jaw_angle.L": (None, None, _O,
                        "the mandibular angle is not separable from "
                        "the cheek mass in this reference"),
        "jaw_angle.R": (None, None, _O,
                        "the mandibular angle is not separable from "
                        "the cheek mass in this reference"),
        "skull_side.L": (None, None, _O,
                         "the ear base covers the lateral cranium"),
        "skull_side.R": (None, None, _O,
                         "the ear base covers the lateral cranium"),
        "occiput.C": (None, None, _O, "not shown in a frontal view"),
        "chin_front.C": (None, None, _O, "not shown in a frontal view"),
    },
    ViewId.SHEET_FRONT: {
        "forehead_centre.C": (91.0, 72.0, _P,
                              "tiara covers the lower forehead"),
        "brow_peak.L": (115.0, 93.5, _V, None),
        "brow_peak.R": (68.5, 93.5, _V, None),
        "brow_inner.L": (101.5, 95.5, _V, None),
        "brow_inner.R": (81.5, 95.5, _V, None),
        "nose_root.C": (92.0, 104.0, _V, None),
        "nose_tip.C": (92.0, 120.5, _V, None),
        "nose_side.L": (97.0, 117.5, _V, None),
        "nose_side.R": (87.0, 117.5, _V, None),
        "muzzle_upper.C": (92.0, 111.0, _V, None),
        "muzzle_lower.C": (92.0, 137.0, _V, None),
        "muzzle_side.L": (112.5, 124.5, _V,
                          "whisker-pad crease, not the head outline"),
        "muzzle_side.R": (69.5, 125.5, _V,
                          "whisker-pad crease, not the head outline"),
        "whisker_pad_centre.L": (100.0, 126.0, _V, None),
        "whisker_pad_centre.R": (83.0, 126.0, _V, None),
        "mouth_upper.C": (92.0, 132.0, _V, None),
        "mouth_lower.C": (92.0, 135.5, _V, None),
        "mouth_corner.L": (103.5, 132.0, _V, None),
        "mouth_corner.R": (80.5, 132.5, _V, None),
        "nose_bridge.C": (None, None, _O,
                          "the bridge has no readable shading break "
                          "at this scale (head ~139 px wide)"),
        "ear_root_front.L": (108.0, 66.0, _V, None),
        "ear_root_front.R": (72.0, 66.0, _V, None),
        "ear_root_rear.L": (131.0, 84.0, _P, "hoops cross the base"),
        "ear_root_rear.R": (46.0, 84.0, _P, "hoops cross the base"),
        "ear_inner.L": (127.0, 55.0, _V, None),
        "ear_inner.R": (50.0, 55.0, _V, None),
        "jaw_angle.L": (None, None, _O,
                        "not separable from the cheek mass"),
        "jaw_angle.R": (None, None, _O,
                        "not separable from the cheek mass"),
        "skull_side.L": (None, None, _O,
                         "the ear base covers the lateral cranium"),
        "skull_side.R": (None, None, _O,
                         "the ear base covers the lateral cranium"),
        "occiput.C": (None, None, _O, "not shown in a frontal view"),
        "chin_front.C": (None, None, _O, "not shown in a frontal view"),
    },
    ViewId.SHEET_PROFILE: {
        "nose_root.C": (128.0, 116.0, _V, None),
        "nose_bridge.C": (137.0, 121.0, _V, None),
        "nose_tip.C": (145.5, 127.0, _V, None),
        "muzzle_upper.C": (133.0, 119.0, _V, None),
        "muzzle_lower.C": (134.0, 140.0, _V, None),
        "mouth_upper.C": (139.0, 135.0, _V, None),
        "mouth_lower.C": (137.5, 139.5, _V, None),
        "mouth_corner.R": (113.5, 134.5, _V, None),
        "forehead_centre.C": (110.0, 92.0, _P,
                              "gold browband crosses the forehead"),
        "brow_peak.R": (112.0, 101.0, _V, None),
        "brow_inner.R": (124.0, 106.0, _V, None),
        "whisker_pad_centre.R": (133.0, 132.0, _V, None),
        "ear_inner.R": (92.0, 60.0, _V, None),
        "occiput.C": (None, None, _O,
                      "the near ear covers the entire rear cranium in "
                      "this view; the sheet carries no occiput pixel"),
        "skull_side.R": (None, None, _O,
                         "a profile shows no lateral extent"),
        "jaw_angle.R": (None, None, _O,
                        "the hoop stack and the cheek mass cover it"),
        "ear_root_front.R": (110.0, 84.0, _P,
                             "browband and hoops cross the front base"),
        "ear_root_rear.R": (None, None, _O,
                            "the hoop stack covers the rear base"),
    },
    ViewId.SHEET_THREE_QUARTER: {
        "nose_root.C": (68.0, 120.0, _V, None),
        "nose_bridge.C": (61.0, 126.0, _V, None),
        "nose_tip.C": (55.0, 131.0, _V, None),
        "nose_side.L": (61.0, 133.0, _V,
                        "only the near wing of the pad reads"),
        "muzzle_upper.C": (65.0, 124.0, _V, None),
        "muzzle_lower.C": (62.0, 147.0, _V, None),
        "muzzle_side.L": (88.0, 145.0, _V,
                          "the near whisker pad's rear crease; heavily "
                          "foreshortened by the turn, so this reads "
                          "much shorter than the frontal views"),
        "mouth_upper.C": (60.0, 142.0, _V, None),
        "mouth_lower.C": (61.0, 145.5, _V, None),
        "mouth_corner.L": (76.5, 142.0, _V, None),
        "forehead_centre.C": (66.0, 100.0, _P,
                              "tiara covers the lower forehead"),
        "brow_peak.L": (86.0, 104.0, _V, None),
        "brow_inner.L": (72.0, 110.0, _V, None),
        "whisker_pad_centre.L": (72.0, 137.0, _V, None),
        "ear_inner.L": (122.0, 60.0, _V, None),
        "ear_root_front.L": (98.0, 92.0, _V, None),
        "ear_root_rear.L": (129.0, 110.0, _P, "hoops cross the base"),
        "occiput.C": (None, None, _O,
                      "the near ear covers the rear cranium"),
        "skull_side.L": (None, None, _O,
                         "the ear base covers the lateral cranium"),
        "jaw_angle.L": (None, None, _O,
                        "not separable from the cheek mass"),
    },
}


# =====================================================================
# 6. Assembly
# =====================================================================

#: Landmarks whose band is defined by a READ anchor rather than by the
#: outline alone, so they inherit ESTIMATED confidence.
_BAND_DERIVED = ("muzzle_side", "jaw_side")


def _record(landmark_id, view, point, *, visibility, confidence,
            method, derived_by, note=None) -> dict:
    box = _views.view_crop(view)
    if point is None or point[0] is None:
        record = landmark(landmark_id, view, visibility=visibility,
                          confidence=confidence, method=method,
                          note=note)
    else:
        # Everything in this module works in CROP pixels — the masks
        # are crops. `to_normalised` takes SHEET pixels, so the crop
        # origin goes back on before the frozen helper is used, rather
        # than the normalisation being reimplemented here.
        u, v = to_normalised(box, box["x0"] + point[0],
                             box["y0"] + point[1])
        record = landmark(landmark_id, view, u=u, v=v,
                          visibility=visibility, confidence=confidence,
                          method=method, note=note)
        record["crop_px"] = [round(float(point[0]), 2),
                             round(float(point[1]), 2)]
    record["derived_by"] = derived_by
    return record


def _sided(stem: str, side: Side) -> str:
    return f"{stem}.{side.value}"


def _other(side: Side) -> Side:
    return Side.RIGHT if side is Side.LEFT else Side.LEFT


def build_landmarks() -> dict:
    """Re-derive the whole annotation set from the sheet."""
    sheet = _views.verify_sheet()
    views_out: dict = {}
    for view in VIEW_ORDER:
        views_out[view.value] = _build_view(view)
    payload = {
        "schema_version": LANDMARK_SCHEMA_VERSION,
        "landmarks_version": LANDMARKS_VERSION,
        "view_registry_version": _views.VIEW_REGISTRY_VERSION,
        "sheet": sheet,
        "derivation": {
            "backdrop_threshold": BACKDROP_THRESHOLD,
            "bridge_radius": BRIDGE_RADIUS,
            "flesh_test": "blue > green (the skin is purple; gold, "
                          "the cream joint and every saturated green "
                          "fail it)",
            "eyes": "largest mirror-symmetric pair of green blobs "
                    "INSIDE the anatomy mask; never hue alone",
            "sides": "derived per view by _facing_sign(); see the "
                     "module docstring",
            "rights": "OWNED_ORIGINAL, exact_reproduction=false. These "
                      "are measurements of the authorised PRIMARY "
                      "sheet only. The EXCLUDED_FROM_DESIGN_TARGET "
                      "graffiti image is not read on any path here.",
        },
        "views": views_out,
    }
    payload["digest"] = digest(_digest_payload(payload))
    return payload


#: Landmarks that name a LATERAL extent — how far the anatomy reaches
#: to the character's own side. A profile view projects both sides on
#: top of each other and shows depth instead, so it carries no lateral
#: evidence at all and these are recorded as unobservable there rather
#: than being read off a contour that means something else.
LATERAL_LANDMARK_STEMS = frozenset({
    "ear_side", "skull_side", "jaw_side", "muzzle_side", "nose_side",
    "neck_junction",
})

_PROFILE_LATERAL_REASON = (
    "a profile projects the character's two sides onto each other and "
    "measures depth, not width; the outline here is the anterior and "
    "posterior contour, so no lateral extent can be read from it")


def _build_view(view: ViewId) -> dict:
    view = ViewId(view)
    box = _views.view_crop(view)
    bilateral = view in BILATERAL_VIEWS
    shown = None if bilateral else near_side(view)
    profile = _views.view_role(view) is _views.ViewRole.PROFILE
    if bilateral:
        left_side = _side_at_viewer_left(view)
        right_side = _other(left_side)
        #: which viewer side each anatomical side's own edge is on
        edge_key = {left_side: "viewer_left", right_side: "viewer_right"}
    else:
        left_side = right_side = shown
        # The near ear, and the near side's own lateral edge, are on the
        # side AWAY from the direction the face points.
        edge_key = {shown: ("viewer_left" if _facing_sign(view) > 0
                            else "viewer_right")}
    records: dict = {}

    def emit(landmark_id, point, **kwargs):
        if landmark_id not in LANDMARKS:
            raise LandmarkDataError(f"{landmark_id!r} is not a landmark")
        if landmark_id in records:
            raise LandmarkDataError(f"{landmark_id!r} emitted twice")
        stem = landmark_id.rsplit(".", 1)[0]
        if profile and stem in LATERAL_LANDMARK_STEMS \
                and point is not None and point[0] is not None:
            raise LandmarkDataError(
                f"{landmark_id!r}: {_PROFILE_LATERAL_REASON}")
        records[landmark_id] = _record(landmark_id, view, point,
                                       **kwargs)

    def against_object(point, direction, confidence):
        """Downgrade a silhouette point that abuts paint, not backdrop."""
        if point is not None and outward_neighbour(view, point, direction):
            return (Visibility.PARTIAL,
                    Confidence.ESTIMATED,
                    "the outline here abuts another painted object "
                    "rather than the backdrop, so it is a lower bound "
                    "on the anatomy and not its own edge")
        return Visibility.VISIBLE, confidence, None

    def emit_lateral_refusal(stem, side):
        emit(_sided(stem, side), None, visibility=Visibility.OCCLUDED,
             confidence=Confidence.UNKNOWN,
             method=_PROFILE_LATERAL_REASON,
             derived_by="NOT_OBSERVABLE_IN_THIS_ROLE")

    features = silhouette_features(view)

    # --- crown -------------------------------------------------------
    if "crown" in features:
        run0, run1, span_top, valley = features["crown_span"]
        emit("crown.C", features["crown"],
             visibility=Visibility.VISIBLE,
             confidence=Confidence.MEASURED,
             method=f"subject-outline top profile between the two ear "
                    f"tips: the cranial span runs from column {run0} "
                    f"to {run1} and the crown is taken at its centre",
             derived_by="MECHANICAL",
             note=f"the cranial top profile is FLAT to "
                  f"{int(valley - span_top)} px across that span, so "
                  f"the height is well determined but there is no "
                  f"distinguishable apex to pick an x from")
    else:
        emit("crown.C", None, visibility=Visibility.OCCLUDED,
             confidence=Confidence.UNKNOWN,
             method="no cranial span exists between two ear tips in "
                    "this view's outline; the near ear covers the top "
                    "of the skull",
             derived_by="MECHANICAL")

    # --- ear tips ----------------------------------------------------
    for side in (Side.LEFT, Side.RIGHT):
        if not bilateral and side is not shown:
            continue
        key = edge_key.get(side)
        tip = features.get(f"ear_tip@{key}") or features.get("ear_tip@near")
        if tip is None:
            continue
        vis, conf, note = against_object(tip, (0, -1), Confidence.MEASURED)
        emit(_sided("ear_tip", side), tip,
             visibility=vis, confidence=conf, note=note,
             method="subject-outline column-top minimum for this ear "
                    "(centroid of the tied run). Read off the subject "
                    "outline, not the flesh mask: the last two to four "
                    "rows of the tip are gold rim light on the ear's "
                    "own edge",
             derived_by="MECHANICAL")

    # --- ear sides (a lateral extent) --------------------------------
    for side in (Side.LEFT, Side.RIGHT):
        if not bilateral and side is not shown:
            continue
        if profile:
            emit_lateral_refusal("ear_side", side)
            continue
        key = edge_key.get(side)
        point = features.get(f"ear_side@{key}")
        if point is None:
            continue
        outward = (-1, 0) if key == "viewer_left" else (1, 0)
        vis, conf, note = against_object(
            point, outward,
            Confidence.MEASURED if bilateral else Confidence.ESTIMATED)
        if note is None and not bilateral:
            note = ("foreshortened: this view turns the ear away from "
                    "the camera, so the lateral extent reads short")
        emit(_sided("ear_side", side), point,
             visibility=vis, confidence=conf, note=note,
             method="anatomy-mask row extreme on this ear's own side, "
                    "restricted to rows at or above the crown. The "
                    "gold hoops fail the flesh test, so this is the "
                    "ear and not the earring",
             derived_by="MECHANICAL")

    # --- chin --------------------------------------------------------
    chin_note = None
    chin_conf = Confidence.MEASURED
    chin_method = ("lowest row of the anatomy mask (centroid of that "
                   "row's columns)")
    if bilateral:
        chin_conf = Confidence.ESTIMATED
        chin_method += ("; in a frontal view this edge is the shading "
                        "break between the lit chin and the shadowed "
                        "underjaw, not a silhouette against the "
                        "backdrop")
        chin_note = ("frontal chin bottom is a shading boundary; "
                     "treat as a soft lower bound")
    chin_vis, chin_conf, obstruction = against_object(
        features["chin_bottom"], (0, 1), chin_conf)
    emit("chin_bottom.C", features["chin_bottom"],
         visibility=chin_vis, confidence=chin_conf,
         method=chin_method, derived_by="MECHANICAL",
         note=obstruction or chin_note)

    # --- neck junctions (a lateral extent) ---------------------------
    junctions = neck_junctions(view)
    for side in (Side.LEFT, Side.RIGHT):
        if not bilateral and side is not shown:
            continue
        if profile:
            emit_lateral_refusal("neck_junction", side)
            continue
        point = junctions.get(edge_key.get(side))
        if point is None:
            emit(_sided("neck_junction", side), None,
                 visibility=Visibility.OCCLUDED,
                 confidence=Confidence.UNKNOWN,
                 method="the most inward point of the outline below "
                        "the eyes lies outside the head's own column "
                        "range, so what is drawn there is in front of "
                        "the neck rather than being the neck",
                 derived_by="MECHANICAL",
                 note="in SHEET_CLOSEUP this is the smoke plume")
        else:
            emit(_sided("neck_junction", side), point,
                 visibility=Visibility.VISIBLE,
                 confidence=Confidence.ESTIMATED,
                 method="deepest concavity of the subject outline "
                        "below the eyes: the most inward column on "
                        "this side, first row attaining it. The "
                        "subject outline is used because the anatomy "
                        "mask ends at the chin",
                 derived_by="MECHANICAL")

    # --- eyes --------------------------------------------------------
    _emit_eyes(view, emit, left_side, right_side, shown, bilateral)

    # --- READ interior points ----------------------------------------
    read_table = READ_POINTS.get(view, {})
    for landmark_id, entry in read_table.items():
        x, y, visibility, note = entry
        side = landmark_side(landmark_id)
        if not bilateral and side is not Side.CENTRE and side is not shown:
            continue
        if x is None:
            emit(landmark_id, None, visibility=visibility,
                 confidence=Confidence.UNKNOWN,
                 method="looked for on a magnified crop and not "
                        "placeable: " + (note or "no readable feature"),
                 derived_by="READ", note=note)
        else:
            emit(landmark_id, (x, y), visibility=visibility,
                 confidence=Confidence.ESTIMATED,
                 method="placed by eye on a magnified crop with a "
                        "10-pixel grid (5x-14x); interior low-contrast "
                        "point, not a silhouette extremum",
                 derived_by="READ", note=note)

    # --- band-derived lateral extremes -------------------------------
    _emit_band_points(view, records, emit, emit_lateral_refusal,
                      against_object, edge_key, shown, bilateral,
                      profile)

    # --- anything still unrecorded -----------------------------------
    for landmark_id in LANDMARKS:
        if landmark_id in records:
            continue
        side = landmark_side(landmark_id)
        stem = landmark_id.rsplit(".", 1)[0]
        if side is not Side.CENTRE and not bilateral and side is not shown:
            emit(landmark_id, None,
                 visibility=Visibility.OCCLUDED,
                 confidence=Confidence.UNKNOWN,
                 method=f"this view shows only the character's "
                        f"{shown.value} side; a one-sided view is not "
                        f"asked for a mirrored pair",
                 derived_by="FAR_SIDE_NOT_SHOWN")
        elif profile and stem in LATERAL_LANDMARK_STEMS:
            emit(landmark_id, None, visibility=Visibility.OCCLUDED,
                 confidence=Confidence.UNKNOWN,
                 method=_PROFILE_LATERAL_REASON,
                 derived_by="NOT_OBSERVABLE_IN_THIS_ROLE")
        else:
            emit(landmark_id, None, visibility=Visibility.OCCLUDED,
                 confidence=Confidence.UNKNOWN,
                 method="looked for and not found: no readable feature "
                        "for this point in this view",
                 derived_by="NOT_FOUND")

    return {
        "crop": box,
        "role": _views.view_role(view).value,
        "shows_both_sides": bilateral,
        "shows_anatomical_side": shown.value if shown else "both",
        "facing_sign": _facing_sign(view),
        "occluders": list(_views.VIEWS[view]["occluders"]),
        "landmarks": {k: records[k] for k in sorted(records)},
    }


def _emit_eyes(view, emit, left_side, right_side, shown, bilateral):
    pair = _eye_pair(view)
    blobs = _green_blobs(view)
    method_base = ("largest mirror-symmetric pair of saturated-green "
                   "components lying inside the anatomy mask; the "
                   "tiara gems are rejected as near-midline and "
                   "vertically stacked, the smoke and pendant are "
                   "outside the mask. Colour is never used on its own")
    chosen: dict = {}
    if bilateral and pair is not None:
        chosen[left_side] = pair[0]
        chosen[right_side] = pair[1]
        confidence = Confidence.MEASURED
        method = method_base
    elif blobs and not bilateral:
        chosen[shown] = max(blobs, key=lambda b: b["area"])
        confidence = Confidence.ESTIMATED
        method = ("largest saturated-green component inside the "
                  "anatomy mask; this view is one-sided so there is no "
                  "symmetric pair to confirm it")
    else:
        confidence = None
        method = None

    for side in (Side.LEFT, Side.RIGHT):
        stem_ids = ("eye_centre", "canthus_inner", "canthus_outer",
                    "eye_apex_upper", "eye_apex_lower")
        if not bilateral and side is not shown:
            continue
        blob = chosen.get(side)
        if blob is None:
            for stem in stem_ids:
                emit(_sided(stem, side), None,
                     visibility=Visibility.OCCLUDED,
                     confidence=Confidence.UNKNOWN,
                     method="no interior green component could be "
                            "attributed to this eye",
                     derived_by="MECHANICAL")
            continue
        points = _blob_axis_points(blob)
        centre_x = blob["cx"]
        if bilateral:
            others = [b["cx"] for s, b in chosen.items() if s is not side]
            midline = (centre_x + others[0]) / 2.0 if others else centre_x
        else:
            mask = anatomy_mask(view)
            xs = np.nonzero(mask.any(axis=0))[0]
            midline = (float(xs.min()) + float(xs.max())) / 2.0
        low, high = points["end_low_x"], points["end_high_x"]
        if abs(low[0] - midline) < abs(high[0] - midline):
            inner, outer = low, high
        else:
            inner, outer = high, low
        area_note = None
        if blob["area"] < 60:
            area_note = (f"the aperture is only {blob['area']} px in "
                         f"this view; corner positions are coarse")
        conf = confidence
        if blob["area"] < 60 and conf is Confidence.MEASURED:
            conf = Confidence.ESTIMATED
        emit(_sided("eye_centre", side), points["centre"],
             visibility=Visibility.VISIBLE, confidence=conf,
             method=method + " — centroid of the component",
             derived_by="MECHANICAL", note=area_note)
        emit(_sided("canthus_inner", side), inner,
             visibility=Visibility.VISIBLE, confidence=conf,
             method=method + " — extreme point along the component's "
                             "own principal axis, on the side nearer "
                             "the midline",
             derived_by="MECHANICAL", note=area_note)
        emit(_sided("canthus_outer", side), outer,
             visibility=Visibility.VISIBLE, confidence=conf,
             method=method + " — extreme point along the component's "
                             "own principal axis, on the side further "
                             "from the midline",
             derived_by="MECHANICAL", note=area_note)
        emit(_sided("eye_apex_upper", side), points["apex_upper"],
             visibility=Visibility.VISIBLE, confidence=conf,
             method=method + " — topmost row of the component",
             derived_by="MECHANICAL", note=area_note)
        emit(_sided("eye_apex_lower", side), points["apex_lower"],
             visibility=Visibility.VISIBLE, confidence=conf,
             method=method + " — bottom row of the component",
             derived_by="MECHANICAL", note=area_note)


def _emit_band_points(view, records, emit, emit_lateral_refusal,
                      against_object, edge_key, shown, bilateral,
                      profile):
    """jaw_side and chin_front: silhouette points whose BAND is fixed by
    a READ anchor, so they inherit ESTIMATED confidence."""
    def anchor(landmark_id):
        rec = records.get(landmark_id)
        if rec is None or rec.get("crop_px") is None:
            return None
        return rec["crop_px"][1]

    def sides():
        return [shown] if not bilateral else list(edge_key)

    if profile:
        for side in sides():
            emit_lateral_refusal("jaw_side", side)

    # --- jaw: the outline has no width maximum, so fix the row -------
    mouth_rows = [anchor("mouth_corner.L"), anchor("mouth_corner.R")]
    mouth_rows = [r for r in mouth_rows if r is not None]
    if not profile and mouth_rows:
        row = sum(mouth_rows) / len(mouth_rows)
        left, right = lateral_extremes_in_band(view, row - 1.0, row + 1.0,
                                               rim_lit=True)
        chosen = {"viewer_left": left, "viewer_right": right}
        for side in sides():
            key = edge_key.get(side)
            point = chosen.get(key)
            if point is None:
                continue
            outward = (-1, 0) if key == "viewer_left" else (1, 0)
            vis, conf, obstruction = against_object(
                point, outward, Confidence.ESTIMATED)
            emit(_sided("jaw_side", side), point,
                 visibility=vis, confidence=conf,
                 method="anatomy-mask lateral extreme AT the "
                        "mouth-corner row. The jaw has no width "
                        "maximum in this reference — the outline "
                        "narrows monotonically from the cheek to the "
                        "chin — so a fixed anatomical row is used "
                        "instead of an extremum, and the number is a "
                        "width at a stated height, not a corner",
                 derived_by="MECHANICAL_ON_READ_BAND",
                 note=obstruction or
                 "no jaw-width extremum exists in this view")

    # --- chin_front, one-sided views only ----------------------------
    if bilateral:
        return
    if "chin_front.C" in records:
        return
    lip = anchor("mouth_lower.C")
    if lip is None:
        return
    rows = _row_extents(anatomy_mask(view))
    sign = _facing_sign(view)
    band = {y: v for y, v in rows.items() if y >= lip}
    if not band:
        return
    if sign > 0:
        y = min(band)
        point = (float(band[y][1]), float(y))
    else:
        y = min(band)
        point = (float(band[y][0]), float(y))
    emit("chin_front.C", point,
         visibility=Visibility.VISIBLE,
         confidence=Confidence.ESTIMATED,
         method="anatomy-mask front edge at the first row below the "
                "lower lip. The chin does NOT project past the muzzle "
                "here: the profile silhouette recedes monotonically "
                "from the nose tip to the chin bottom, so there is no "
                "forward extremum and the anterior-most mandible point "
                "is the top of the chin band",
         derived_by="MECHANICAL_ON_READ_BAND",
         note="chin projection is negative relative to the muzzle in "
              "this reference")


# =====================================================================
# 7. Load, validate, digest, coverage
# =====================================================================


def _digest_payload(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k != "digest"}


def landmarks_digest(data: dict) -> str:
    """Canonical digest of an annotation set, excluding the stored one."""
    return digest(_digest_payload(data))


def load_landmarks(path=None) -> dict:
    """Read the stored annotation set and re-validate every record.

    Revalidation is not ceremony: `contracts.landmark()` is what
    forbids an occluded point from carrying a coordinate and a visible
    one from carrying none, so running the stored data back through it
    means a hand-edited file cannot introduce a state the builder could
    not have produced.
    """
    path = Path(path) if path is not None else DATA_PATH
    if not path.exists():
        raise LandmarkDataError(f"no landmark data at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != LANDMARK_SCHEMA_VERSION:
        raise LandmarkDataError(
            f"schema_version {data.get('schema_version')!r}, expected "
            f"{LANDMARK_SCHEMA_VERSION!r}")
    seen_views = set()
    for view_name, block in data.get("views", {}).items():
        view = ViewId(view_name)
        seen_views.add(view)
        box = _views.view_crop(view)
        if block.get("crop") != box:
            raise LandmarkDataError(
                f"{view_name}: stored crop does not match the frozen "
                f"view registry; every coordinate here is relative to "
                f"that crop, so the file is not readable against this "
                f"registry")
        for landmark_id, record in block.get("landmarks", {}).items():
            if record.get("id") != landmark_id:
                raise LandmarkDataError(
                    f"{view_name}: key {landmark_id!r} does not match "
                    f"record id {record.get('id')!r}")
            if record.get("view") != view_name:
                raise LandmarkDataError(
                    f"{landmark_id}: record view {record.get('view')!r} "
                    f"is not {view_name!r}")
            rebuilt = landmark(
                landmark_id, view,
                u=record.get("u"), v=record.get("v"),
                visibility=Visibility(record["visibility"]),
                confidence=Confidence(record["confidence"]),
                method=record.get("method", ""),
                note=record.get("note"))
            for field in ("region", "side", "u", "v", "visibility",
                          "confidence", "silhouette_derivable"):
                if record.get(field) != rebuilt.get(field):
                    raise LandmarkDataError(
                        f"{view_name}/{landmark_id}: stored {field!r} "
                        f"is {record.get(field)!r}, the contract "
                        f"derives {rebuilt.get(field)!r}")
            if not record.get("derived_by"):
                raise LandmarkDataError(
                    f"{view_name}/{landmark_id}: no derived_by, so a "
                    f"reader cannot tell a measured point from a "
                    f"judged one")
    missing = [v.value for v in VIEW_ORDER if v not in seen_views]
    if missing:
        raise LandmarkDataError(f"views absent from the file: {missing}")
    stored = data.get("digest")
    actual = landmarks_digest(data)
    if stored != actual:
        raise LandmarkDataError(
            f"digest mismatch: file says {stored!r}, content hashes to "
            f"{actual!r}")
    return data


def landmarks_for_view(view: ViewId, data: dict | None = None) -> dict:
    """id -> record, for one view."""
    data = data if data is not None else load_landmarks()
    return data["views"][ViewId(view).value]["landmarks"]


def coverage(data: dict | None = None) -> dict:
    """Per-view and per-region: what was found, occluded, or absent.

    Deliberately counts USABLE points — a record that exists but
    carries no coordinate is not coverage, it is a recorded absence.
    """
    data = data if data is not None else load_landmarks()
    per_view: dict = {}
    region_any: dict = {r.value: [] for r in Region
                        if r.value in {LANDMARKS[k][0].value
                                       for k in LANDMARKS}}
    for view in VIEW_ORDER:
        block = data["views"][view.value]
        records = block["landmarks"]
        found, occluded, unusable = [], [], []
        regions: dict = {}
        confidences = {c.value: 0 for c in Confidence}
        derived = {}
        for landmark_id, record in sorted(records.items()):
            region = record["region"]
            slot = regions.setdefault(
                region, {"found": [], "occluded": []})
            confidences[record["confidence"]] += 1
            key = record.get("derived_by", "UNKNOWN")
            derived[key] = derived.get(key, 0) + 1
            if usable_landmark(record):
                found.append(landmark_id)
                slot["found"].append(landmark_id)
                region_any.setdefault(region, []).append(
                    f"{view.value}:{landmark_id}")
            else:
                occluded.append(landmark_id)
                slot["occluded"].append(landmark_id)
                if record["visibility"] not in (
                        Visibility.OCCLUDED.value,
                        Visibility.OUT_OF_FRAME.value):
                    unusable.append(landmark_id)
        per_view[view.value] = {
            "vocabulary": len(LANDMARKS),
            "usable": len(found),
            "recorded_absent": len(occluded),
            "usable_ids": found,
            "absent_ids": occluded,
            "positionable_but_unplaced": unusable,
            "by_region": regions,
            "by_confidence": confidences,
            "by_derivation": derived,
        }
    regions_out = {}
    for region in {LANDMARKS[k][0].value for k in LANDMARKS}:
        hits = region_any.get(region, [])
        regions_out[region] = {
            "covered": bool(hits),
            "count": len(hits),
            "examples": hits[:4],
        }
    return {
        "landmarks_version": LANDMARKS_VERSION,
        "digest": data.get("digest"),
        "per_view": per_view,
        "per_region_any_view": regions_out,
        "uncovered_regions": sorted(
            r for r, v in regions_out.items() if not v["covered"]),
    }


# =====================================================================
# 8. Overlays — the artefact that makes this checkable by eye
# =====================================================================

#: 5x7 bitmap glyphs, one string of five bits per row. Enough for a
#: legend: a landmark id, a confidence and a number. A font is carried
#: here rather than imported because the project's dependency set is
#: numpy and trimesh only, and `factory.rc1.pngio` exists for exactly
#: this reason — an overlay must be reproducible byte-for-byte.
_GLYPHS = {
    " ": "00000 00000 00000 00000 00000 00000 00000",
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 11110 10001 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 11110 10000 10000 10000 11111",
    "F": "11111 10000 11110 10000 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 11001 10101 10011 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 11011 10001",
    "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00110 01000 10000 11111",
    "3": "11111 00010 00100 00010 00001 10001 01110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00010 01100",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    "_": "00000 00000 00000 00000 00000 00000 11111",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    ":": "00000 01100 01100 00000 01100 01100 00000",
    "/": "00001 00010 00010 00100 01000 01000 10000",
    "(": "00010 00100 01000 01000 01000 00100 00010",
    ")": "01000 00100 00010 00010 00010 00100 01000",
    "=": "00000 00000 11111 00000 11111 00000 00000",
    "+": "00000 00100 00100 11111 00100 00100 00000",
    "?": "01110 10001 00001 00110 00100 00000 00100",
    "%": "11001 11010 00010 00100 01000 01011 10011",
    ",": "00000 00000 00000 00000 01100 00100 01000",
    "'": "00100 00100 00000 00000 00000 00000 00000",
}

#: marker colour by confidence — deliberately NOT green. Green is the
#: reference's own trap colour (eyes, gems, smoke); a green marker over
#: a green eye would be unreadable exactly where the reader most needs
#: to check the work.
_CONF_COLOUR = {
    Confidence.MEASURED.value: (80, 210, 255),      # cyan
    Confidence.ESTIMATED.value: (255, 165, 40),     # amber
    Confidence.UNKNOWN.value: (150, 150, 150),      # grey
}
_LEGEND_WIDTH = 350
_OVERLAY_ZOOM = {"sheet_front": 5, "sheet_closeup": 3,
                 "sheet_three_quarter": 5, "sheet_profile": 5}


def _draw_text(canvas, x, y, text, colour, scale=1):
    for char in str(text).upper():
        bits = _GLYPHS.get(char, _GLYPHS["?"]).split()
        for row, pattern in enumerate(bits):
            for col, bit in enumerate(pattern):
                if bit != "1":
                    continue
                y0 = y + row * scale
                x0 = x + col * scale
                if 0 <= y0 < canvas.shape[0] - scale and \
                        0 <= x0 < canvas.shape[1] - scale:
                    canvas[y0:y0 + scale, x0:x0 + scale] = colour
        x += 6 * scale
    return x


def _draw_marker(canvas, cx, cy, colour, partial):
    height, width = canvas.shape[:2]
    radius = 6

    def put(x, y, value):
        if 0 <= y < height and 0 <= x < width:
            canvas[y, x] = value

    if partial:
        for d in range(-radius, radius + 1):
            for x, y in ((cx + d, cy - radius), (cx + d, cy + radius),
                         (cx - radius, cy + d), (cx + radius, cy + d)):
                put(x, y, colour)
    else:
        for angle in range(0, 360, 6):
            rad = angle * 3.14159265 / 180.0
            put(int(round(cx + radius * np.cos(rad))),
                int(round(cy + radius * np.sin(rad))), colour)
    for d in range(-2, 3):
        put(cx + d, cy, colour)
        put(cx, cy + d, colour)
    put(cx, cy, (255, 255, 255))


def render_overlay(view: ViewId, path, data: dict | None = None) -> Path:
    """Draw one view's annotation over its own crop, with a legend.

    Every usable point gets a numbered marker; the legend names the
    landmark, its confidence and how it was obtained. Without this a
    reader can only take the numbers on trust, which is the opposite of
    what this lane is for.
    """
    view = ViewId(view)
    data = data if data is not None else load_landmarks()
    block = data["views"][view.value]
    records = block["landmarks"]
    zoom = _OVERLAY_ZOOM[view.value]
    rgb = view_rgb(view)
    base = np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    image = np.repeat(np.repeat(base, zoom, axis=0), zoom, axis=1)
    height, width = image.shape[:2]
    canvas = np.zeros((height, width + _LEGEND_WIDTH, 3), dtype=np.uint8)
    canvas[:, :width] = image
    canvas[:, width:] = (18, 18, 22)
    canvas[:, width:width + 2] = (90, 90, 100)

    usable = [(lid, rec) for lid, rec in sorted(records.items())
              if usable_landmark(rec)]
    for index, (landmark_id, record) in enumerate(usable, start=1):
        cx = int(round(record["u"] * rgb.shape[1] * zoom))
        cy = int(round(record["v"] * rgb.shape[0] * zoom))
        colour = _CONF_COLOUR[record["confidence"]]
        partial = record["visibility"] == Visibility.PARTIAL.value
        _draw_marker(canvas, cx, cy, colour, partial)
        _draw_text(canvas, cx + 8, cy - 3, f"{index:02d}", colour, 1)

    text_y = 10
    text_y = _draw_pane_line(canvas, width, text_y,
                             "AF-RC1G REFERENCE LANDMARKS",
                             (235, 235, 235), 2)
    text_y = _draw_pane_line(canvas, width, text_y, view.value.upper(),
                             (200, 200, 210), 2)
    shown = block["shows_anatomical_side"]
    text_y = _draw_pane_line(canvas, width, text_y,
                             f"SHOWS SIDE: {shown}", (200, 200, 210), 1)
    text_y = _draw_pane_line(
        canvas, width, text_y,
        "L/R ARE THE CHARACTERS OWN SIDES", (200, 200, 210), 1)
    if block["shows_both_sides"]:
        text_y = _draw_pane_line(
            canvas, width, text_y,
            "CHARACTER LEFT = VIEWERS RIGHT", (200, 200, 210), 1)
    text_y += 6
    for label, key in (("CIRCLE = VISIBLE", None),
                       ("SQUARE = PARTIAL", None)):
        text_y = _draw_pane_line(canvas, width, text_y, label,
                                 (170, 170, 180), 1)
    for conf in (Confidence.MEASURED, Confidence.ESTIMATED):
        text_y = _draw_pane_line(canvas, width, text_y,
                                 f"{conf.value} = THIS COLOUR",
                                 _CONF_COLOUR[conf.value], 1)
    text_y += 6
    for index, (landmark_id, record) in enumerate(usable, start=1):
        colour = _CONF_COLOUR[record["confidence"]]
        tag = {"MECHANICAL": "M", "READ": "R",
               "MECHANICAL_ON_READ_BAND": "B"}.get(
                   record.get("derived_by", ""), "?")
        text_y = _draw_pane_line(
            canvas, width, text_y,
            f"{index:02d} {landmark_id} {tag}", colour, 1)
    text_y += 6
    text_y = _draw_pane_line(canvas, width, text_y,
                             "M=MECHANICAL R=READ BY EYE",
                             (150, 150, 160), 1)
    text_y = _draw_pane_line(canvas, width, text_y,
                             "B=BAND FROM A READ ANCHOR",
                             (150, 150, 160), 1)
    absent = [lid for lid, rec in sorted(records.items())
              if not usable_landmark(rec)]
    text_y += 6
    text_y = _draw_pane_line(canvas, width, text_y,
                             f"RECORDED ABSENT: {len(absent)}",
                             (150, 150, 160), 1)
    return write_png(path, canvas)


def _draw_pane_line(canvas, pane_x, y, text, colour, scale):
    _draw_text(canvas, pane_x + 10, y, text, colour, scale)
    return y + 8 * scale + 2


def write_overlays(directory) -> list:
    """One overlay per view, into a directory."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = load_landmarks()
    out = []
    for view in VIEW_ORDER:
        out.append(render_overlay(
            view, directory / f"overlay_{view.value}.png", data))
    return out


def write_landmarks(path=None) -> Path:
    """Rebuild from the sheet and write the JSON. Author-side only."""
    path = Path(path) if path is not None else DATA_PATH
    payload = build_landmarks()
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="" so the bytes are LF on every platform. Without it
    # Windows writes CRLF, git normalises to LF in the index, and the
    # file's own SHA-256 then depends on which machine checked it out —
    # which would make the digest this lane reports unverifiable.
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


if __name__ == "__main__":       # pragma: no cover - author-side tool
    written = write_landmarks()
    print(f"wrote {written}")
    print(f"digest {load_landmarks()['digest']}")
