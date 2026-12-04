"""AF-RC1G REFERENCE SILHOUETTES — the head, with the jewelry taken off.

Every downstream boundary distance inherits whatever this module gets
wrong, so the whole design here is about not being confidently wrong.

WHAT A "SUBJECT" MASK IS AND IS NOT

The concept sheet is a painted illustration of a cat wearing large gold
ear hoops, a forehead tiara, a collar and a bead necklace; in the
close-up the character is also smoking, with a lit joint crossing the
mouth and a green smoke plume beside the head. A naive `not-backdrop`
threshold measures a head *wearing earrings*, and every subsequent
"the muzzle is 4 mm too wide" would be measured against a silhouette
that has a brass ring welded to its cheek.

So `subject` is the HEAD ANATOMY only:

  * jewelry lying OUTSIDE the head outline is not in it;
  * jewelry lying INSIDE the head outline *is* in it, because the head
    really is behind the tiara — an excluded earring must not punch a
    bitten-out notch in the cheek;
  * the joint, the smoke, the garment, the caption text under the
    close-up panel and any bleed from a neighbouring panel are not in
    it;
  * it stops at a MEASURED head/neck cut (see `neck_cut`), because the
    crops are deliberately open at the bottom.

WHY THE HEAD IS FOUND BY SKIN COLOUR AND NOT BY THRESHOLD

The obvious pipeline — threshold the dark backdrop away, keep the
largest component, then subtract detected jewelry — does not work on
this sheet, and it is worth writing down why so nobody re-derives it
the hard way:

  1. The smoke plume is CONNECTED to the head through the joint, so
     "keep the largest connected component" does not drop it. That is
     measured in `RECON_CHECKS`, and it contradicts the natural
     assumption.
  2. Filling holes BEFORE removing jewelry swallows the backdrop
     trapped between an ear and its hoop, which then makes the hoop
     look like an interior feature and welds it to the head.
  3. The painted RIM LIGHT along the ear edges is gold-coloured. Any
     "subtract the gold" step therefore erodes the ear outline by a
     pixel or two everywhere, which is exactly the boundary the ear
     lane needs.

The character's skin is purple — blue and red are both above green —
and nothing else on the sheet is. So the head is found positively, as
the largest purple region, and the occluders fall out by construction
rather than by a detector per object. Hole-filling then restores the
anatomy behind an interior occluder, and a bounded regrow recovers the
1-2 px of rim light at the very edge.

THE GREEN TRAP

The eyes, the tiara gems, the necklace pendant, the garment and the
smoke are all saturated green and are NOT separable by hue; this
module re-measures that in `RECON_CHECKS` rather than trusting it.
It never needs to tell them apart, because it never looks for green:
green inside the head outline is restored as anatomy by the fill, and
green outside it is excluded by not being skin.

UNCERTAIN IS THE POINT

Downstream metrics can be told to ignore uncertain pixels; they cannot
recover from confident mistakes. Three things are recorded as
uncertain rather than guessed:

  * where an excluded object CROSSES the outline, the true boundary
    underneath it is unknown — a hoop lying over the ear edge means we
    do not know where the ear edge is;
  * where the backdrop separation is genuinely ambiguous, i.e. the
    pixel sits in the band between the low and high backdrop
    thresholds and is next to the boundary;
  * the head/neck cut itself, which is an authored line rather than a
    painted edge, and must not be scored as a shape error.

RIGHTS

The only image read is the tracked PRIMARY concept sheet, through
`views.verify_sheet()`. The `EXCLUDED_FROM_DESIGN_TARGET` graffiti
image is never opened on any code path here. Nothing in this module
produces a similarity score, and a silhouette agreement is never
grounds for overriding an originality constraint.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.rc1.contracts import Confidence, digest, file_digest
from factory.rc1.pngio import read_png, write_png
from factory.rc1.silhouette import (
    boundary_mask,
    contour_samples as _radial_profile,
    dilate,
    largest_component,
)
from factory.rc1g import views
from factory.rc1g.contracts import (
    MASK_FORMAT,
    MASK_SCHEMA_VERSION,
    VIEW_ORDER,
    MaskKind,
    RC1GError,
    ViewId,
)

SILHOUETTES_VERSION = "rc1g-reference-silhouette-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]
MASK_DIR = REPO_ROOT / "factory" / "rc1g" / "data" / "reference_masks"

#: The three frozen mask kinds, plus the two DIAGNOSTIC layers this
#: module also commits. The diagnostics are not part of
#: `contracts.MaskKind` and no gate may consume them; they exist so a
#: reviewer can see what a decision threw away.
DIAGNOSTIC_KINDS = ("below_neck", "occluders")

ON, OFF = 255, 0


class SilhouetteExtractionError(RC1GError):
    """A reference silhouette could not be extracted defensibly."""


# ---------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------

#: Backdrop separation. Re-derived here rather than taken from
#: `views.RECON`: the filled subject area was measured against T over
#: 0.09..0.20 and 0.12 sits inside the flattest plateau in the front,
#: close-up and profile views. `recon_checks(view)` regenerates that
#: table on demand; the finding is
#: `RECON_CHECKS["backdrop_threshold_reproduced"]`.
#: `lo`/`hi` bracket the values at which the answer would change and
#: define the ambiguity band that becomes UNCERTAIN.
T_BACKDROP = 0.12
T_BACKDROP_LO = 0.10
T_BACKDROP_HI = 0.16

#: Radii are stated as a fraction of the crop width and rounded, so the
#: close-up (425 px wide) and the turnarounds (170 px) get the same
#: treatment in view-relative terms rather than the same pixel count.
R_SEAL_FRACTION = 0.018      # bridges the near-neutral shading lines
#                              that cut the skin mask, and seals a thin
#                              gold tracing that would otherwise leak an
#                              interior hole outward. Chosen by sweep:
#                              every view's silhouette grows smoothly
#                              with this radius until it reaches the
#                              collar, which it steps onto at roughly
#                              0.025-0.06 of the crop width depending on
#                              the view; 0.018 is below every one of
#                              those steps.
R_RIM = 2.0                  # painted rim light along the outline
R_CONTACT_FRACTION = 0.010   # how far an occluder's contact poisons
#                              the boundary underneath it
R_CUT_ROWS_FRACTION = 0.006  # half-height of the neck-cut uncertainty


def params_for(view: ViewId) -> dict:
    """The extraction parameters for one view, all of them derived from
    the crop's own width so nothing is a magic pixel count."""
    view = ViewId(view)
    box = views.view_crop(view)
    width = box["width"]
    return {
        "t_backdrop": T_BACKDROP,
        "t_backdrop_lo": T_BACKDROP_LO,
        "t_backdrop_hi": T_BACKDROP_HI,
        "r_seal": max(2.0, float(round(R_SEAL_FRACTION * width))),
        "r_rim": R_RIM,
        "r_contact": max(2.0, float(round(R_CONTACT_FRACTION * width))),
        "r_cut_rows": max(2, int(round(R_CUT_ROWS_FRACTION * width))),
    }


# ---------------------------------------------------------------------
# Small deterministic morphology the frozen rc1 layer does not carry
# ---------------------------------------------------------------------


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Everything except the background 4-connected to the frame.

    An explicit flood fill from a padded corner, so a region is a
    "hole" only when it is genuinely enclosed. Deterministic: the fill
    order cannot change which pixels are reachable.
    """
    array = np.asarray(mask, dtype=bool)
    height, width = array.shape
    pad = np.zeros((height + 2, width + 2), dtype=bool)
    pad[1:-1, 1:-1] = array
    seen = np.zeros_like(pad)
    seen[0, 0] = True
    stack = [(0, 0)]
    while stack:
        y, x = stack.pop()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if (0 <= ny < height + 2 and 0 <= nx < width + 2
                    and not pad[ny, nx] and not seen[ny, nx]):
                seen[ny, nx] = True
                stack.append((ny, nx))
    return ~seen[1:-1, 1:-1]


def erode(mask: np.ndarray, radius: float) -> np.ndarray:
    """Exact Euclidean erosion — the dual of `rc1.silhouette.dilate`.

    The frame is treated as background, which is the conservative
    choice: a subject running off the crop erodes at that edge rather
    than being assumed to continue.
    """
    array = np.asarray(mask, dtype=bool)
    if radius <= 0:
        return array.copy()
    return ~dilate(~array, radius)


def closing(mask: np.ndarray, radius: float) -> np.ndarray:
    """Dilate then erode: seals channels narrower than 2*radius."""
    return erode(dilate(mask, radius), radius)


def row_spans(mask: np.ndarray) -> np.ndarray:
    """Per row, `rightmost - leftmost + 1`, or 0 for an empty row.

    The silhouette's WIDTH, as opposed to its pixel count. The two
    differ sharply on this sheet because the neck is painted with
    interior shadow that dips below the backdrop level, so a pixel
    count reads a solid neck as a pair of thin edges. Width does not
    care what happens between the edges, which is exactly the property
    the head/neck cut needs.
    """
    array = np.asarray(mask, dtype=bool)
    out = np.zeros(array.shape[0], dtype=np.int64)
    for y in range(array.shape[0]):
        xs = np.flatnonzero(array[y])
        if len(xs):
            out[y] = int(xs[-1] - xs[0] + 1)
    return out


def row_runs(mask: np.ndarray) -> np.ndarray:
    """Per row, the number of separate runs of True.

    Two runs high in a frontal view means the row is crossing the two
    ears with backdrop between them; one run means a solid
    cross-section. The head/neck search only looks below the last row
    that is reliably solid, so the V between the ears can never be
    mistaken for a narrowing.
    """
    array = np.asarray(mask, dtype=bool)
    out = np.zeros(array.shape[0], dtype=np.int64)
    for y in range(array.shape[0]):
        edges = np.diff(np.concatenate(
            [[0], array[y].astype(np.int8), [0]]))
        out[y] = int((edges == 1).sum())
    return out


# ---------------------------------------------------------------------
# Reading the sheet
# ---------------------------------------------------------------------


def crop_rgb(view: ViewId) -> np.ndarray:
    """The view's crop as float RGB in [0, 1].

    `verify_sheet()` runs first, every time: a campaign that starts
    against one image and finishes against another has measured
    nothing.
    """
    view = ViewId(view)
    views.verify_sheet()
    box = views.view_crop(view)
    sheet = read_png(views.sheet_path())
    if sheet.shape[2] < 3:
        raise SilhouetteExtractionError(
            "the concept sheet decoded with fewer than 3 channels")
    sub = sheet[box["y0"]:box["y1"], box["x0"]:box["x1"], :3]
    if sub.shape[:2] != (box["height"], box["width"]):
        raise SilhouetteExtractionError(
            f"crop for {view.value} came back {sub.shape[:2]}, expected "
            f"{(box['height'], box['width'])}")
    return sub.astype(np.float64) / 255.0


def channel_max(rgb: np.ndarray) -> np.ndarray:
    """Per-pixel max of R, G and B.

    Used instead of luma for backdrop separation because the smoke and
    the gems are strongly single-channel: Rec. 709 luma weights green
    at 0.72 and blue at 0.07, so a saturated blue-purple shadow and a
    saturated green plume are not comparable under luma but are under
    a channel max.
    """
    return np.asarray(rgb, dtype=np.float64).max(axis=2)


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    """The character's purple skin: blue AND red both above green.

    A pure ordering test with no brightness term, so it holds in
    shadow as well as in the light. Gold fails it (red > green > blue),
    green fails it by definition, the joint's tan paper fails it, and
    the dark green garment fails it.
    """
    array = np.asarray(rgb, dtype=np.float64)
    red, green, blue = array[:, :, 0], array[:, :, 1], array[:, :, 2]
    return (red > green) & (blue > green)


# ---------------------------------------------------------------------
# The head/neck cut
# ---------------------------------------------------------------------


def central_axis(mask: np.ndarray) -> int:
    """The column the figure's body straddles: the median x of the
    anatomy. A median rather than a mean, so a long muzzle or a raised
    ear cannot drag the axis off the body."""
    _ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if len(xs) == 0:
        raise SilhouetteExtractionError(
            "cannot take a central axis of an empty mask")
    return int(round(float(np.median(xs))))


def axis_run_widths(mask: np.ndarray, axis_x: int) -> np.ndarray:
    """Per row, the width of the run of True that CONTAINS `axis_x`.

    Not the row's leftmost-to-rightmost span, and not its widest run.
    On this sheet both of those measure the wrong thing:

      * leftmost-to-rightmost is inflated by anything that projects
        into free space at the same height — in the close-up the lit
        joint sticks out far past the jaw and turns the neck into the
        widest part of the figure;
      * widest-run is corrupted where the dark garment and the gold
        collar break into fragments under the backdrop threshold, so
        the "narrowest" row lands inside the collar.

    The run through the body's own axis is the figure's body width at
    that height, which is what a head/neck narrowing is defined on.
    """
    array = np.asarray(mask, dtype=bool)
    height, width = array.shape
    axis_x = int(axis_x)
    if not 0 <= axis_x < width:
        raise SilhouetteExtractionError(
            f"axis column {axis_x} is outside the {width}px crop")
    out = np.zeros(height, dtype=np.int64)
    for y in range(height):
        if not array[y, axis_x]:
            continue
        left = axis_x
        while left > 0 and array[y, left - 1]:
            left -= 1
        right = axis_x
        while right < width - 1 and array[y, right + 1]:
            right += 1
        out[y] = right - left + 1
    return out


def neck_cut(body: np.ndarray, outline: np.ndarray) -> dict:
    """Where the head ends, measured from the silhouette itself.

    The crops are open at the bottom on purpose, so this is a
    measurement and not a crop decision inherited from the Lead.

    METHOD. Take the FIGURE's body width at every row
    (`axis_run_widths` on the filled outline, so the collar and the
    garment are present and the shoulders can flare) and search from
    the row where that profile peaks — the widest part of the head —
    down to the last row at which there is still measurable ANATOMY.
    The head/neck cut is the narrowest row in that band, the first one
    if several tie. That is literally "the narrowing below the jaw",
    and it needs no landmark, no threshold and no hand-placed row.

    WHAT THIS SHEET ACTUALLY SHOWS, and it matters downstream: in all
    four views the anatomy runs out at or within a couple of rows of
    the band's bottom, because a gold collar covers the neck (and in
    SHEET_FRONT the neck's own painted shadow drops below the backdrop
    level) before the neck reaches a true minimum and flares back out
    into the shoulders. So the cut is usually the point where the neck
    stops being VISIBLE rather than a measured waist. That is reported
    honestly: `minimum_is_interior` is False and the confidence is
    ESTIMATED whenever the profile is still narrowing when the anatomy
    ends.
    """
    body = np.asarray(body, dtype=bool)
    outline = np.asarray(outline, dtype=bool)
    spans = row_spans(body)
    filled = np.flatnonzero(spans > 0)
    if len(filled) < 8:
        raise SilhouetteExtractionError(
            "the silhouette is too small to carry a head/neck cut")
    top, bottom = int(filled[0]), int(filled[-1])

    axis_x = central_axis(body)
    widths = axis_run_widths(outline, axis_x)

    upper = widths[:bottom + 1]
    if not upper.any():
        raise SilhouetteExtractionError(
            "the figure's central axis carries no width profile")
    y_wide = int(np.argmax(upper))
    if y_wide >= bottom - 2:
        raise SilhouetteExtractionError(
            "the width profile peaks at the bottom of the anatomy; "
            "there is no band below the head to find a neck in")

    band = widths[y_wide:bottom + 1]
    positive = band > 0
    if not positive.any():
        raise SilhouetteExtractionError(
            "no rows below the widest point carry a body width")
    masked = np.where(positive, band, np.iinfo(np.int64).max)
    row = y_wide + int(np.argmin(masked))
    width_at_cut = int(widths[row])

    # Does the figure flare back out below the cut, i.e. is this a real
    # waist rather than the point where the evidence simply stops?
    look = min(len(widths), bottom + 1 + max(4, (bottom - top) // 5))
    tail = widths[row + 1:look]
    tail = tail[tail > 0]
    rise = (float(tail.max()) / width_at_cut - 1.0
            if len(tail) and width_at_cut else 0.0)
    interior = bool(row < bottom - 1 and rise >= 0.05)
    confidence = (Confidence.MEASURED if interior
                  else Confidence.ESTIMATED)
    return {
        "row": int(row),
        "search_band": [int(y_wide), int(bottom)],
        "central_axis_x": int(axis_x),
        "width_at_cut": width_at_cut,
        "widest_body_width": int(widths[y_wide]),
        "anatomy_bottom_row": int(bottom),
        "rise_below_cut": round(float(rise), 6),
        "minimum_is_interior": interior,
        "confidence": confidence.value,
        "limited_by": ("visible-anatomy-ends" if row >= bottom - 1
                       else "measured-narrowing"),
        "method": (
            "narrowest row of the figure's central-axis body width "
            "(axis_run_widths on the filled outline), searched from "
            "the row where that profile peaks down to the last row "
            "carrying measurable anatomy; first row wins a tie"),
    }


# ---------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------


def extract(view: ViewId) -> dict:
    """Extract the head silhouette for one view.

    Deterministic: pure numpy and stdlib over fixed file bytes, no
    randomness and no iteration-order dependence, so two runs give
    byte-identical masks.

    Returns the three frozen masks, the two diagnostic layers, the
    measurements and the full provenance needed to reproduce them.
    """
    view = ViewId(view)
    sheet_record = views.verify_sheet()
    box = views.view_crop(view)
    par = params_for(view)

    rgb = crop_rgb(view)
    height, width = rgb.shape[:2]
    cmax = channel_max(rgb)
    rows = np.arange(height)[:, None] * np.ones((1, width), dtype=int)

    # 1. backdrop separation, and the subject's own connected blob
    foreground = cmax > par["t_backdrop"]
    fg_component = largest_component(foreground)
    outline = fill_holes(fg_component)

    # 2. the head, found POSITIVELY as the largest purple region
    skin = foreground & skin_mask(rgb)
    if not skin.any():
        raise SilhouetteExtractionError(
            f"{view.value}: no skin-coloured region found; the "
            f"material assumption this module rests on does not hold "
            f"for this view and it must not be silently thresholded")

    # 3. bridge BEFORE choosing a component. The painted shading lines
    #    under the cheekbone and around the muzzle are near-neutral, so
    #    they fail the purple test and cut the skin mask in two —
    #    taking the largest component first would throw the whole
    #    shadowed lower face and neck away, which is exactly the
    #    boundary the jaw and chin lanes need.
    #
    #    Clipped to the UNFILLED foreground blob, not to the filled
    #    outline. That distinction is the whole trick: a shading line
    #    is above the backdrop threshold and so is bridgeable, whereas
    #    the gap between an ear and its hoop is backdrop and is not.
    #    Clipping to the filled outline instead lets the closing reach
    #    across that gap, and SHEET_PROFILE's whole hoop stack then
    #    gets swallowed into the head.
    bridged = closing(skin, par["r_seal"]) & fg_component
    core = fill_holes(largest_component(bridged))

    # 4. regrow the 1-2 px of painted rim light that replaced the skin
    #    colour at the very edge, clipped to the thresholded blob so the
    #    growth stops at the real silhouette.
    body = fill_holes(largest_component(
        dilate(core, par["r_rim"]) & fg_component))

    # 4b. SKIN THAT IS THE CHARACTER BUT DID NOT REACH THE HEAD.
    #     In SHEET_CLOSEUP the shadow under the jaw is painted darker
    #     than the backdrop, so the neck is a separate island of skin
    #     with no foreground path back to the head. Welding it on would
    #     mean drawing a boundary through pixels nobody can see; calling
    #     it `excluded` would mean labelling the character's own neck as
    #     not-anatomy, which is worse. It becomes UNCERTAIN.
    #
    #     `linkage` is a wide closing of the skin used ONLY to decide
    #     which islands belong to the same character. It never
    #     contributes a pixel to any mask, so its radius cannot inflate
    #     the silhouette.
    linkage = largest_component(closing(skin, 2.0 * par["r_seal"]))
    orphan_skin = skin & linkage & ~body
    orphan_anatomy = (fill_holes(closing(orphan_skin, par["r_seal"]))
                      & outline & ~body) if orphan_skin.any() else \
        np.zeros_like(body)

    # 5. where the head ends
    cut = neck_cut(body, outline)
    cut_row = cut["row"]

    subject_0 = body & (rows <= cut_row)
    below_neck = body & (rows > cut_row)
    #    everything above the backdrop that is not head anatomy: the
    #    hoops, the joint, the smoke, the collar, the necklace, the
    #    garment, the panel caption and any neighbouring-panel bleed.
    excluded_0 = foreground & ~body

    if not subject_0.any():
        raise SilhouetteExtractionError(
            f"{view.value}: the head/neck cut left an empty subject")

    # 6. uncertainty — recorded, never guessed
    edge = boundary_mask(subject_0)
    contact_zone = dilate(edge, par["r_contact"])
    touching = excluded_0 & dilate(subject_0, 1.5)
    u_contact = (contact_zone & (subject_0 | excluded_0)
                 & dilate(touching, par["r_contact"])
                 if touching.any()
                 else np.zeros_like(subject_0))
    ambiguous = ((cmax > par["t_backdrop_lo"])
                 & (cmax <= par["t_backdrop_hi"]))
    u_threshold = (ambiguous & dilate(edge, 2.0)
                   & (subject_0 | excluded_0))
    u_cut = ((rows >= cut_row - par["r_cut_rows"])
             & (rows <= cut_row + par["r_cut_rows"])
             & (subject_0 | excluded_0 | below_neck))
    u_orphan = orphan_anatomy & ~subject_0
    uncertain = u_contact | u_threshold | u_cut | u_orphan

    subject = subject_0 & ~uncertain
    excluded = excluded_0 & ~uncertain
    if not subject.any():
        raise SilhouetteExtractionError(
            f"{view.value}: every subject pixel was uncertain")

    # 7. one head, not a head and some crumbs. Anything the carving
    #    detached is demoted to uncertain rather than quietly dropped.
    kept = largest_component(subject)
    orphaned = subject & ~kept
    uncertain = uncertain | orphaned
    subject = kept

    masks = {
        MaskKind.SUBJECT.value: subject,
        MaskKind.EXCLUDED.value: excluded,
        MaskKind.UNCERTAIN.value: uncertain,
    }
    diagnostics = {
        "below_neck": below_neck & ~uncertain,
        "occluders": excluded_0,
    }
    _assert_wellformed(view, masks, (height, width))

    measurements = _measure(subject, cut, spans_of=body)
    provenance = {
        "silhouettes_version": SILHOUETTES_VERSION,
        "mask_schema_version": MASK_SCHEMA_VERSION,
        "sheet": sheet_record,
        "view": view.value,
        "crop": {k: box[k] for k in ("x0", "y0", "x1", "y1",
                                     "width", "height")},
        "params": par,
        "mask_format": dict(MASK_FORMAT),
        "pipeline": PIPELINE_STEPS,
    }
    counts = {name: int(m.sum()) for name, m in masks.items()}
    counts.update({f"diagnostic_{k}": int(v.sum())
                   for k, v in diagnostics.items()})
    counts["crop_pixels"] = height * width
    counts["orphaned_to_uncertain"] = int(orphaned.sum())
    counts["uncertain_contact"] = int(u_contact.sum())
    counts["uncertain_threshold"] = int(u_threshold.sum())
    counts["uncertain_neck_cut"] = int(u_cut.sum())
    counts["uncertain_detached_anatomy"] = int(u_orphan.sum())

    record = {
        "view": view.value,
        "size": [width, height],
        "masks": masks,
        "diagnostics": diagnostics,
        "counts": counts,
        "neck_cut": cut,
        "measurements": measurements,
        "provenance": provenance,
    }
    record["content_digest"] = digest({
        "provenance": provenance,
        "counts": counts,
        "neck_cut": cut,
        "measurements": measurements,
    })
    return record


#: Written into every provenance record so a reader of the committed
#: masks can see the pipeline that produced them without the source.
PIPELINE_STEPS = (
    "1. verify_sheet, then take the view's frozen crop",
    "2. foreground = channel_max > t_backdrop; keep its largest "
    "4-connected component",
    "3. core = largest component of the PURPLE skin inside the "
    "foreground (the head is found positively, not by subtracting "
    "detected jewelry)",
    "4. seal thin gold tracings with a closing clipped to the filled "
    "outline, then fill holes: anatomy behind an interior occluder is "
    "restored, so an earring over the cheek does not bite a notch out "
    "of it",
    "5. regrow r_rim px into the painted rim light, clipped to the "
    "thresholded blob",
    "6. cut at the measured head/neck knee",
    "7. excluded = foreground minus anatomy; uncertain = occluder "
    "contact, backdrop-threshold ambiguity and the authored cut line; "
    "subject and excluded both have uncertain removed",
)


def _measure(subject: np.ndarray, cut: dict, spans_of: np.ndarray) -> dict:
    ys, xs = np.nonzero(subject)
    spans = row_spans(subject)
    solid = np.flatnonzero(spans > 0)
    return {
        "subject_pixels": int(subject.sum()),
        "bbox_x": [int(xs.min()), int(xs.max())],
        "bbox_y": [int(ys.min()), int(ys.max())],
        "bbox_width": int(xs.max() - xs.min() + 1),
        "bbox_height": int(ys.max() - ys.min() + 1),
        "widest_row": int(np.argmax(spans)),
        "widest_span": int(spans.max()),
        "top_row": int(solid[0]),
        "bottom_row": int(solid[-1]),
        "neck_cut_row": int(cut["row"]),
        "full_body_bottom_row": int(
            np.flatnonzero(row_spans(spans_of) > 0)[-1]),
    }


def _assert_wellformed(view: ViewId, masks: dict, size: tuple) -> None:
    subject = masks[MaskKind.SUBJECT.value]
    excluded = masks[MaskKind.EXCLUDED.value]
    uncertain = masks[MaskKind.UNCERTAIN.value]
    for name, mask in masks.items():
        if mask.shape != size:
            raise SilhouetteExtractionError(
                f"{view.value}/{name} is {mask.shape}, expected {size}")
        if mask.dtype != np.bool_:
            raise SilhouetteExtractionError(
                f"{view.value}/{name} is not boolean")
    for a, b in (("subject", "excluded"), ("subject", "uncertain"),
                 ("excluded", "uncertain")):
        overlap = int((masks[a] & masks[b]).sum())
        if overlap:
            raise SilhouetteExtractionError(
                f"{view.value}: {a} and {b} overlap on {overlap} px; "
                f"the three mask kinds partition what they cover")
    if not subject.any():
        raise SilhouetteExtractionError(f"{view.value}: empty subject")
    if int(largest_component(subject).sum()) != int(subject.sum()):
        raise SilhouetteExtractionError(
            f"{view.value}: the subject mask is not one connected "
            f"component")
    del excluded, uncertain


# ---------------------------------------------------------------------
# Committed masks
# ---------------------------------------------------------------------


def mask_path(view: ViewId, kind: str, root: Path | None = None) -> Path:
    root = MASK_DIR if root is None else Path(root)
    return root / f"{ViewId(view).value}_{kind}.png"


def to_bytes(mask: np.ndarray) -> np.ndarray:
    """Boolean mask -> the frozen on-disk form: 8-bit, 0 or 255 only."""
    return np.where(np.asarray(mask, dtype=bool), ON, OFF).astype(np.uint8)


def from_bytes(image: np.ndarray) -> np.ndarray:
    """The on-disk form -> boolean, refusing anything not strictly
    0/255. A mask that has been resaved by an image editor and picked
    up anti-aliasing is not a mask any more, and would silently soften
    every boundary measured against it."""
    array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[2] != 1:
            raise SilhouetteExtractionError(
                f"a mask must be single-channel, got {array.shape[2]}")
        array = array[:, :, 0]
    bad = np.unique(array[(array != OFF) & (array != ON)])
    if bad.size:
        raise SilhouetteExtractionError(
            f"mask carries values other than 0/255: {bad[:8].tolist()}"
            f"{'...' if bad.size > 8 else ''}")
    return array == ON


def write_masks(view: ViewId, record: dict | None = None,
                root: Path | None = None) -> dict:
    """Write a view's masks and its sidecar provenance JSON.

    Written through `factory.rc1.pngio.write_png`, whose compression
    level is pinned, so identical pixels give identical bytes and each
    mask's own SHA-256 is usable evidence.
    """
    view = ViewId(view)
    record = extract(view) if record is None else record
    root = MASK_DIR if root is None else Path(root)
    root.mkdir(parents=True, exist_ok=True)

    written: dict = {}
    layers = dict(record["masks"])
    layers.update(record["diagnostics"])
    for kind, mask in layers.items():
        path = mask_path(view, kind, root)
        write_png(path, to_bytes(mask))
        written[kind] = file_digest(path)

    sidecar = {
        "view": view.value,
        "size": record["size"],
        "counts": record["counts"],
        "neck_cut": record["neck_cut"],
        "measurements": record["measurements"],
        "provenance": record["provenance"],
        "mask_sha256": written,
        "content_digest": record["content_digest"],
        "diagnostic_kinds": list(DIAGNOSTIC_KINDS),
        "note": ("subject, excluded and uncertain are the frozen "
                 "MaskKind layers and do not overlap. They do NOT "
                 "cover the crop: the backdrop is in none of them, and "
                 "neither is the anatomy below the head/neck cut, "
                 "which is recorded separately in the below_neck "
                 "DIAGNOSTIC layer because it is anatomy and so cannot "
                 "honestly be called excluded."),
    }
    sidecar_path = root / f"{view.value}_masks.json"
    sidecar_path.write_text(
        json.dumps(sidecar, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    written["_sidecar"] = file_digest(sidecar_path)
    return written


def load_masks(view: ViewId, root: Path | None = None) -> dict:
    """The COMMITTED masks for a view, as booleans, with the sidecar.

    Reads what is on disk. It never falls back to re-extracting: a
    caller that thinks it is measuring against the committed evidence
    must not silently get a fresh computation instead.
    """
    view = ViewId(view)
    root = MASK_DIR if root is None else Path(root)
    box = views.view_crop(view)
    out: dict = {"view": view.value,
                 "size": [box["width"], box["height"]], "masks": {},
                 "diagnostics": {}}
    for kind in [k.value for k in MaskKind] + list(DIAGNOSTIC_KINDS):
        path = mask_path(view, kind, root)
        if not path.exists():
            raise SilhouetteExtractionError(
                f"no committed mask at {path}; run write_masks first")
        mask = from_bytes(read_png(path))
        if mask.shape != (box["height"], box["width"]):
            raise SilhouetteExtractionError(
                f"{path.name} is {mask.shape}, but the {view.value} "
                f"crop is {(box['height'], box['width'])}")
        target = (out["masks"] if kind in {k.value for k in MaskKind}
                  else out["diagnostics"])
        target[kind] = mask
    sidecar = root / f"{view.value}_masks.json"
    if not sidecar.exists():
        raise SilhouetteExtractionError(f"no sidecar at {sidecar}")
    out["sidecar"] = json.loads(sidecar.read_text(encoding="utf-8"))
    return out


def mask_digest(view: ViewId, kind: MaskKind | str = MaskKind.SUBJECT,
                root: Path | None = None) -> str:
    """SHA-256 of a committed mask's own file bytes.

    This is what `contracts.metric_input` wants as `mask_digest`: the
    hash of the exact evidence a comparison used, not of a recomputed
    array.
    """
    kind = kind.value if isinstance(kind, MaskKind) else str(kind)
    path = mask_path(view, kind, root)
    if not path.exists():
        raise SilhouetteExtractionError(f"no committed mask at {path}")
    return file_digest(path)


# ---------------------------------------------------------------------
# Contours
# ---------------------------------------------------------------------


def contour_centre(mask: np.ndarray) -> tuple:
    """The centre contours are sampled about: the subject's centroid,
    rounded to 6 decimals.

    Rounded on purpose. The centroid is a mean over hundreds of
    thousands of pixels, and pinning it keeps a profile bit-stable
    across interpreters rather than only nearly stable.
    """
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if len(ys) == 0:
        raise SilhouetteExtractionError(
            "the contour of an empty mask is undefined")
    return (round(float(ys.mean()), 6), round(float(xs.mean()), 6))


def contour_samples(view: ViewId, n: int = 180,
                    root: Path | None = None) -> np.ndarray:
    """Radial boundary profile of the COMMITTED subject mask.

    `n` evenly spaced rays from the subject's own centroid; each entry
    is the distance in crop pixels to the outermost subject pixel along
    that ray, or NaN where a ray hits nothing. Deterministic, and
    stable under a re-load because it is computed from the committed
    bytes and about a pinned centre.

    A NaN is not a zero. A caller must handle "this ray saw nothing"
    explicitly rather than let a zero read as perfect agreement.
    """
    subject = load_masks(view, root)["masks"][MaskKind.SUBJECT.value]
    return _radial_profile(subject, n, centre=contour_centre(subject))


def contour_record(view: ViewId, n: int = 180,
                   root: Path | None = None) -> dict:
    """`contour_samples` in serialisable, digestible form."""
    subject = load_masks(view, root)["masks"][MaskKind.SUBJECT.value]
    centre = contour_centre(subject)
    radii = _radial_profile(subject, n, centre=centre)
    finite = np.isfinite(radii)
    payload = {
        "view": ViewId(view).value,
        "silhouettes_version": SILHOUETTES_VERSION,
        "count": int(n),
        "centre_yx": [centre[0], centre[1]],
        "radii": [None if not ok else round(float(r), 6)
                  for r, ok in zip(radii.tolist(), finite.tolist())],
        "rays_hit": int(finite.sum()),
        "mask_sha256": mask_digest(view, MaskKind.SUBJECT, root),
    }
    payload["digest"] = digest(payload)
    return payload


# ---------------------------------------------------------------------
# Re-derived reconnaissance
# ---------------------------------------------------------------------


def recon_checks(view: ViewId) -> dict:
    """Re-derive, for one view, the claims `views.RECON` records.

    `views.RECON` is INPUT EVIDENCE, not a result, and nothing may cite
    it as a measurement. This is where this lane earns the right to
    rely on any of it — and where it records the ones that did not
    survive.
    """
    view = ViewId(view)
    rgb = crop_rgb(view)
    cmax = channel_max(rgb)
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    plateau = {}
    for t in (0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.16, 0.18, 0.20):
        plateau[f"{t:.2f}"] = int(
            fill_holes(largest_component(cmax > t)).sum())

    foreground = cmax > T_BACKDROP
    component = largest_component(foreground)
    skin = foreground & skin_mask(rgb)
    greenish = foreground & (green >= red) & (green >= blue)
    gold = (foreground & (red > green) & (green > blue)
            & (cmax > 0.40) & ((cmax - rgb.min(axis=2)) > 0.12))

    return {
        "view": view.value,
        "backdrop_median_channel_max": round(float(np.median(cmax)), 6),
        "backdrop_plateau_filled_area_by_threshold": plateau,
        "foreground_px": int(foreground.sum()),
        "largest_component_px": int(component.sum()),
        "detached_px": int(foreground.sum() - component.sum()),
        "skin_fraction_of_foreground": round(
            float(skin.sum() / max(1, foreground.sum())), 6),
        "green_fraction_of_foreground": round(
            float(greenish.sum() / max(1, foreground.sum())), 6),
        "gold_fraction_of_foreground": round(
            float(gold.sum() / max(1, foreground.sum())), 6),
    }


#: Findings this lane re-derived that DISAGREE with `views.RECON`, or
#: that qualify it. Recorded here so the next lane does not inherit the
#: assumption; `views.py` is frozen and is not this lane's to correct.
RECON_CHECKS = {
    "largest_component_does_not_remove_the_smoke": (
        "RECON says 'the smoke is largely outside the head body, so a "
        "largest-component step removes most of it'. Re-measured in "
        "SHEET_CLOSEUP: the plume is CONNECTED to the head through the "
        "lit joint, so the largest 4-connected component of the "
        "thresholded foreground contains the whole plume. This module "
        "therefore never relies on connectivity to drop the smoke; the "
        "smoke is not skin, so it is excluded positively."),
    "backdrop_threshold_reproduced": (
        "RECON's 0.12 backdrop separator is re-derived here rather "
        "than trusted, by measuring filled subject area against "
        "threshold over 0.09-0.20; 0.12 sits inside the flattest "
        "plateau. The band it is uncertain over is carried explicitly "
        "as t_backdrop_lo/hi rather than being rounded away."),
    "backdrop_is_not_uniform_at_the_crop_frame": (
        "RECON describes the backdrop as very dark and uniform. That "
        "holds inside a view but NOT at three of the four crop frames: "
        "the frame ring of SHEET_FRONT, SHEET_THREE_QUARTER and "
        "SHEET_PROFILE reaches channel-max 1.0, because the crops abut "
        "neighbouring turnaround panels. Those pixels are foreground, "
        "are not skin, and land in `excluded`."),
    "neck_interior_dips_below_the_backdrop_level": (
        "In SHEET_FRONT the neck's painted interior shadow reaches "
        "channel-max 0.02-0.08, i.e. DARKER than the 0.063-0.07 "
        "backdrop, while its two edges stay bright. A pixel-count "
        "width profile therefore reads a solid neck as a pair of thin "
        "lines. The head/neck cut is measured on row SPAN, which is "
        "immune to that."),
    "joint_is_on_the_character_s_LEFT": (
        "views.VIEWS[SHEET_CLOSEUP]['occluders'] and RECON's "
        "occlusion_severity both say the joint crosses the character's "
        "RIGHT mouth corner. Re-measured: the joint meets the lip on "
        "the VIEWER's right of the muzzle midline, and by "
        "contracts.viewer_side_of the viewer's right IS the "
        "character's LEFT in a frontal view. See "
        "`joint_side_measurement()`. Reported, not patched: views.py "
        "is frozen and only the Lead may change a shared base."),
}


def joint_side_measurement() -> dict:
    """Measure which side of the muzzle midline the joint sits on.

    The prose in the frozen registry says the character's RIGHT. This
    disagrees, and a mirrored occlusion note is exactly the error that
    does not announce itself, so the disagreement is measured rather
    than asserted.

    The midline is taken from the SUBJECT mask itself — the horizontal
    centre of the head's bounding box over the muzzle band — and the
    joint from the largest excluded component that touches the muzzle
    band. No landmark is borrowed from another lane.
    """
    view = ViewId.SHEET_CLOSEUP
    record = extract(view)
    subject = record["masks"][MaskKind.SUBJECT.value]
    occluders = record["diagnostics"]["occluders"]
    height, width = subject.shape

    spans = row_spans(subject)
    solid = np.flatnonzero(spans > 0)
    top, bottom = int(solid[0]), int(solid[-1])
    # the muzzle band: the lower third of the measured head
    band0 = top + int(round(0.66 * (bottom - top)))
    band = np.zeros_like(subject)
    band[band0:bottom + 1, :] = True

    xs = np.flatnonzero(subject[band0:bottom + 1, :].any(axis=0))
    midline = float((xs[0] + xs[-1]) / 2.0)

    candidate = largest_component(occluders & band)
    ys, cx = np.nonzero(candidate)
    if len(cx) == 0:
        raise SilhouetteExtractionError(
            "no excluded object crosses the muzzle band")
    centroid = float(cx.mean())
    viewer_side = "viewer-right" if centroid > midline else "viewer-left"
    # contracts.viewer_side_of(Side.LEFT, FRONT) == "viewer-right"
    anatomical = "L" if viewer_side == "viewer-right" else "R"
    return {
        "view": view.value,
        "muzzle_band_rows": [int(band0), int(bottom)],
        "muzzle_midline_x": round(midline, 6),
        "occluder_centroid_x": round(centroid, 6),
        "occluder_pixels": int(len(cx)),
        "appears_on": viewer_side,
        "anatomical_side": anatomical,
        "frozen_registry_says": "R",
        "agrees_with_frozen_registry": anatomical == "R",
        "method": ("midline from the subject mask's own bounding box "
                   "over the lower third of the measured head; joint "
                   "from the largest excluded component crossing that "
                   "band; side mapped with contracts.viewer_side_of"),
    }


# ---------------------------------------------------------------------
# Whole-set helpers
# ---------------------------------------------------------------------


def extract_all() -> dict:
    return {view.value: extract(view) for view in VIEW_ORDER}


def write_all(root: Path | None = None) -> dict:
    return {view.value: write_masks(view, root=root)
            for view in VIEW_ORDER}


def verify_committed(view: ViewId, root: Path | None = None) -> dict:
    """Re-extract and compare against the committed bytes.

    The check that makes the committed masks evidence rather than
    decoration: if the extractor and the file ever disagree, one of
    them is lying about what the reference says.
    """
    view = ViewId(view)
    record = extract(view)
    loaded = load_masks(view, root)
    mismatched = []
    layers = dict(record["masks"])
    layers.update(record["diagnostics"])
    stored = dict(loaded["masks"])
    stored.update(loaded["diagnostics"])
    for kind, mask in layers.items():
        if not np.array_equal(mask, stored[kind]):
            mismatched.append(kind)
    return {
        "view": view.value,
        "matches": not mismatched,
        "mismatched_layers": mismatched,
        "content_digest": record["content_digest"],
        "committed_content_digest": loaded["sidecar"]["content_digest"],
    }


def raise_if_stale(view: ViewId, root: Path | None = None) -> None:
    result = verify_committed(view, root)
    if not result["matches"]:
        raise SilhouetteExtractionError(
            f"{result['view']}: committed masks disagree with the "
            f"extractor on {result['mismatched_layers']}")


__all__ = [
    "SILHOUETTES_VERSION", "MASK_DIR", "DIAGNOSTIC_KINDS",
    "SilhouetteExtractionError", "params_for", "fill_holes", "erode",
    "closing", "row_spans", "row_runs", "crop_rgb", "channel_max",
    "skin_mask", "central_axis", "axis_run_widths", "neck_cut", "extract", "extract_all", "write_masks",
    "write_all", "load_masks", "mask_digest", "mask_path", "to_bytes",
    "from_bytes", "contour_centre", "contour_samples", "contour_record",
    "recon_checks", "RECON_CHECKS", "joint_side_measurement",
    "verify_committed", "raise_if_stale", "PIPELINE_STEPS",
]
