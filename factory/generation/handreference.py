"""The hand reference pack: four clean single-view inputs from one sheet.

WHY THIS IS NOT `reference.build_pack`. That builder is wired to the
character turnaround: it opens `assets/reference/lord-beeruz/`, derives
a FOUR-FIGURE layout and cuts full figures. The hand reference is a
different artifact with a different structure, and bending the figure
pipeline around it would have made both harder to read.

WHAT THE SOURCE ACTUALLY IS, measured rather than assumed. Gary
approved `00-approved-visual-anchor.png` on 2026-09-08. It is a
LABELLED COMPOSITE: a title band, four framed panels captioned BACK,
PALM, THREE-QUARTER and THUMB & PALM, decorative corner brackets, leaf
glyphs, and a footer reading "4 FINGERS + 1 THUMB - CONCEPT ART - NOT A
VERIFIED 3D MESH".

So the approved image MUST NOT be submitted as geometry. Gary's
instruction is explicit -- no blueprint grids, no labels, no multi-hand
collages as generation input -- and this sheet is all three. What it
carries is FOUR VIEWS OF ONE HAND, which is exactly the shape the
head's multi-view method consumes. This module splits it into those
four views and cuts each one clean.

`refuse_composite_as_a_view()` exists so that rule is enforced rather
than remembered.

NOTHING HERE LOOKS AT HUE. The panels are separated by position, the
hand is separated from its caption and frame by BRIGHTNESS and
CONNECTED-COMPONENT SIZE, and the alpha is the filled component. A hue
rule would key on the skin being purple, which is a design decision
that may change and is not a property of "this is the subject".

DETERMINISTIC. Identical input bytes produce identical output bytes, so
a view's own SHA-256 is usable evidence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from factory.rc1.silhouette import dilate
from factory.rc1g import silhouettes as SIL

from factory.generation.reference import (
    EXCLUDED_SHA256, MANIFEST_RELATIVE, ReferencePackError,
    TEXTURE_RADIUS, TEXTURE_THRESHOLD, erode, fill_holes,
    largest_component, local_std, read_png, write_rgba_png,
)

HAND_PACK_VERSION = "af-hand-reference-pack-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

PACK_DIR = "docs/r14/reference-proposals/hand-rebuild-pack-v1"

#: The approved sheet, bound by digest. Gary approved THIS FILE at THIS
#: DIGEST; a different image is a different approval.
ANCHOR_RELATIVE = f"{PACK_DIR}/00-approved-visual-anchor.png"
ANCHOR_SHA256 = (
    "c7448a93ba89fac7d9e68b64901ae3ec18463539b3584a5c777edd8938111055")

#: Images in the pack that are NOT generation inputs, and why. Recorded
#: so the exclusion is evidence rather than an omission -- the same
#: reason `reference.open_reference` returns its excluded entries.
NOT_A_GENERATION_INPUT = {
    "00-approved-visual-anchor.png":
        "the approved sheet ITSELF. A labelled four-panel composite "
        "with a title band and a footer. Its PANELS are the inputs; it "
        "is not one.",
    "01-close-up-modeling-blueprint.png":
        "annotated blueprint -- carries labels and a measurement grid.",
    "02-left-right-modeling-views.png":
        "a multi-hand layout.",
    "03-close-up-sculpt-reference.png":
        "a close-up detail study, not a whole-subject view.",
}

#: Which panel of the sheet each view comes from, top-left to
#: bottom-right. Position-derived; the captions are recorded to make a
#: misread obvious, never parsed.
PANEL_LAYOUT = ("hand_back", "hand_palm_front",
                "hand_three_quarter", "hand_thumb_palm")
PANEL_CAPTIONS = {
    "hand_back": "BACK",
    "hand_palm_front": "PALM",
    "hand_three_quarter": "THREE-QUARTER",
    "hand_thumb_palm": "THUMB & PALM",
}

#: SEND ORDER, and index 0 is the authoritative FRONT view.
#:
#: The palm leads, and the name says so rather than the position: a
#: hand in anatomical position faces palm-forward, so the palmar
#: surface IS the anterior one. `campaign_refs._is_front` reads the
#: PACK for this and refuses to infer it from the order, because
#: "putting another view there is a different request that would look
#: like this one in every report".
#:
#: The dorsal view follows. It is where the five digits separate most
#: legibly and where the nails read, which is why it was first while
#: the order was only a preference.
PANEL_ORDER = ("hand_palm_front", "hand_back",
               "hand_three_quarter", "hand_thumb_palm")

#: A panel's hand must be at least this many pixels, or the split found
#: something other than a hand and must say so rather than emit it.
MIN_HAND_PIXELS = 40_000

#: RETAINED FOR THE NEGATIVE FIXTURES that record the opening-based cut
#: this replaced. `_subject_from` no longer erodes anything: at the
#: radius that finally cleared the 6 px frame, the opening was also
#: eating thin anatomy -- skin beside the thumb nail in `hand_palm` at
#: (x=288, y=158), which the admission rule accepts and the erosion
#: removed.
#:
#: MEASURED, not guessed. The frame is ~6 px thick in the texture mask,
#: so 2.5 (removing <5 px) left it and the two panels whose forearm
#: touches it came back at 0.97 and 0.99 FILL -- the entire panel,
#: caption included, presented as subject. Swept:
#:
#:     r      three_quarter        thumb_palm
#:     2.5    324267 px (0.97)     315561 px (0.99)   <- the frame
#:     3.5    114602 px (0.37)     100271 px (0.49)   <- transition
#:     4.0    110740 px (0.45)      98928 px (0.50)
#:     5.0    109653 px (0.46)      98548 px (0.50)
#:
#: 4.0 is past the transition and stable, and it costs the two clean
#: panels 232 and 248 px -- 0.3% -- so the margin is nearly free.
FRAME_RADIUS = 4.0

#: How far below the panel's own plate a pixel must sit before it can
#: be subject at all. This is the HALO cut.
#:
#: `local_std` is LARGEST exactly at the subject's boundary, because an
#: anti-aliased edge is where the image varies most. So a texture rule
#: on its own admits a one-to-two pixel ring of blended GROUND all the
#: way around the hand -- invisible on a light matte and a pale halo on
#: a dark one. Measured before this cut: 3.6% to 5.9% of kept pixels
#: were brighter than 0.78, up to 0.988, which is the plate itself.
HALO_MARGIN = 0.06

#: How far below the plate a pixel may be subject WITHOUT any detail.
#:
#: The black band of the cuff is FLAT, so it carries almost no local
#: variance and a texture-only rule threw it away: 3,608 dark source
#: pixels were dropped from the back view's cuff band. Being much
#: darker than the ground is evidence of its own.
#:
#: 0.40, RAISED from 0.30 after an opaque grey patch was found under
#: the palm in `hand_three_quarter` at (x=263, y=413): luminance 0.529,
#: flat, admitted because 0.529 fell just under the 0.534 line. That is
#: the DEEP CORE of the cast shadow -- far darker than the 0.721
#: penumbra the first cut was measured against, and the first cut only
#: ever saw the penumbra.
#:
#: The line must sit between the shadow and the cuff, and the cuff is
#: what fixes it: black band 0.248 and gold rim 0.272, against a shadow
#: core running 0.391-0.539 (3,518 flat pixels in that panel alone).
#: 0.40 puts the line at about 0.434 -- clear of both.
#:
#: MEASURED COST: back -3 px, palm -29, thumb -146, and 3q -1,609 which
#: is the shadow itself. A threshold moved to where the populations
#: separate, not a blanket erosion.
DARK_MARGIN = 0.40

#: How far from NEUTRAL GREY a pixel must be for detail alone to admit
#: it. Chroma is max-min across channels: a distance from grey, not a
#: hue. A repaint moves every hue on the sheet and does not move this.
#:
#: THIS CORRECTS AN EARLIER CLAIM OF MINE. I rejected chroma outright
#: because the nails and the black cuff band fall to a 10th-percentile
#: chroma of 0.043 and 0.012, and a chroma REQUIREMENT would punch
#: holes in exactly the design Gary approved. That reasoning was right
#: about a requirement and wrong about a clause: the cuff arrives on
#: DEPTH at luminance 0.204, so chroma never has to speak for it.
#:
#: What forced the clause: the cast shadow's EDGE is a gradient, so it
#: carries local variance and `textured` admitted it -- the 0.0090
#: figure I measured first was the shadow's flat INTERIOR. Codex found
#: the result at (x=263, y=413) in `hand_three_quarter`, and a whole
#: band of it along the bottom of that panel.
#:
#: MEASURED: shadow chroma p50 0.031 / p90 0.051; forearm skin beside
#: it p50 0.151. 0.08 sits between them, nearer the shadow, so it is
#: the least aggressive line that clears it.
CHROMA_MIN = 0.08

#: A printed rule crosses at least this fraction of its panel.
FRAME_SPAN_FRACTION = 0.55

#: And carries empty sheet this far to either side of it, in pixels.
#: The rules measure ~6 px thick on this sheet's texture mask.
FRAME_THICKNESS = 10

#: How far inside a THICK printed rule the panel is clipped.
FRAME_CLIP_MARGIN = 3

#: Coverage a single row or column must ADD over its neighbours two
#: pixels away to count as a thin printed rule lying on the subject.
#:
#: The thumb panel's bottom rule is one pixel tall and sits on the
#: hand's last row, so it has no empty side and the thickness test
#: cannot see it: coverage runs 0.30, 0.30, 0.30, then 0.738, then
#: 0.000. The STEP is what gives it away. Measured across all four
#: panels this fires on seven coordinates, every one a known rule, and
#: on no row of hand.
RULE_STEP = 0.25

#: A row or column carrying no more than this many subject pixels
#: counts as empty when looking for the gap between panels.
GAP_INK_FLOOR = 20

#: Pixels of transparent margin kept around a cut hand.
CROP_PAD = 12


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def open_anchor(repo_root=None) -> dict:
    """The approved sheet, verified by digest. Fail-closed."""
    root = Path(repo_root or REPO_ROOT)
    path = root / ANCHOR_RELATIVE
    if not path.is_file():
        raise ReferencePackError(
            f"the approved hand anchor is missing: {ANCHOR_RELATIVE}")
    data = path.read_bytes()
    digest = _sha256(data)
    if digest != ANCHOR_SHA256:
        raise ReferencePackError(
            f"the approved hand anchor has changed. Gary approved "
            f"{ANCHOR_SHA256} and this file is {digest}. An approval "
            f"is bound to the bytes it was given; re-approve rather "
            f"than re-point.")
    array = read_png(path)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ReferencePackError("the anchor decoded with < 3 channels")
    if array.dtype != np.uint8:
        raise ReferencePackError("the anchor is not 8-bit")
    return {"path": path, "sha256": digest,
            "rgb8": array[:, :, :3],
            "rgb": array[:, :, :3].astype(np.float64) / 255.0}


def refuse_composite_as_a_view(name: str) -> None:
    """Raise if `name` is an image that may not drive geometry.

    Gary: do not submit blueprint grids, labels or multi-hand collages
    as geometry. This is that instruction as a call, so a later caller
    cannot satisfy it by remembering it.
    """
    why = NOT_A_GENERATION_INPUT.get(Path(name).name)
    if why:
        raise ReferencePackError(
            f"{Path(name).name} may not be submitted as a generation "
            f"input: {why}")


def textured(rgb: np.ndarray) -> np.ndarray:
    """Rendered surface, separated from flat ground by LOCAL VARIANCE.

    MEASURED on this sheet, and the numbers are why this is the rule
    rather than a brightness cut:

        region        luminance   local_std   max-min
        hand skin       0.516       0.0590     0.1651
        nail            0.421       0.0968     0.1184
        cuff, black     0.248       0.1102     0.1209
        cast shadow     0.721       0.0090     0.0457
        panel plate     0.846       0.0027     0.0285

    A BRIGHTNESS cut fails twice over. The sheet is vignetted, so one
    global threshold cannot serve four panels; and the CAST SHADOW is
    darker than the plate, so any cut that keeps the hand also keeps
    the shadow -- which a mesher would read as geometry.

    Local variance separates them by an order of magnitude, because a
    rendered surface has detail and a soft shadow on a flat plate has
    none.

    NOT SATURATION, though it looked tempting at 0.165 against 0.046:
    the nails and the black cuff band fall to a 10th-percentile
    saturation of 0.043 and 0.012, so a chroma cut punches holes in
    exactly the design features Gary approved. And it would be a
    statement about the skin being purple, which is a decision that
    may change.

    NOT HUE, at all, anywhere.
    """
    return local_std(SIL.channel_max(rgb), TEXTURE_RADIUS) > TEXTURE_THRESHOLD


def plate_luminance(rgb: np.ndarray, box=None) -> float:
    """The ground level of one panel, read from ITS OWN corners.

    Per panel, not per sheet: this sheet is vignetted, and a single
    global level is what made one quadrant's background darker than
    another quadrant's admission line.
    """
    lum = rgb.mean(axis=2)
    if box is not None:
        lum = lum[box["y0"]:box["y1"], box["x0"]:box["x1"]]
    k = 24
    corners = np.concatenate([lum[:k, :k].ravel(), lum[:k, -k:].ravel(),
                              lum[-k:, :k].ravel(), lum[-k:, -k:].ravel()])
    return float(np.median(corners))


def subject_mask(rgb: np.ndarray, box: dict) -> np.ndarray:
    """Subject pixels of one panel, before the frame is opened away.

    Two clauses, and each is answering a defect that was measured:

      NOT GROUND -- `lum < plate - HALO_MARGIN`. Kills the
      anti-aliased ring that a texture rule admits because an edge is
      where variance peaks. Kills the cast shadow too.

      DETAIL AND NOT GREY, OR DEPTH --
      `(textured AND chroma > CHROMA_MIN) OR lum < plate - DARK_MARGIN`.
      Texture alone dropped the cuff's flat black band AND kept the
      cast shadow's gradient EDGE. Depth alone would drop the
      mid-toned skin. So: detail admits a pixel only if it is also
      coloured, and the cuff -- neutral but very dark -- arrives on
      depth instead.

    CHROMA IS NOT HUE. It is distance from grey, so it says nothing
    about the skin being purple and does not move under a repaint;
    `test_the_rule_survives_a_repaint` holds that.
    """
    lum = rgb.mean(axis=2)
    plate = plate_luminance(rgb, box)
    not_ground = lum < (plate - HALO_MARGIN)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    has_detail = textured(rgb) & (chroma > CHROMA_MIN)
    is_deep = lum < (plate - DARK_MARGIN)
    mask = np.zeros(lum.shape, dtype=bool)
    window = np.zeros(lum.shape, dtype=bool)
    window[box["y0"]:box["y1"], box["x0"]:box["x1"]] = True
    mask[window] = (not_ground & (has_detail | is_deep))[window]
    return mask


def panel_splits(rgb: np.ndarray) -> tuple:
    """Where the panels actually divide, MEASURED from the gap.

    THE DEFECT THIS REPLACES. The split was `height // 2, width // 2`,
    and the panels are not centred: the BACK panel's cuff runs to row
    529 while the naive split cut at 512. Seventeen rows of cuff --
    gold rim, black band, leaf glyphs -- fell into the NEXT quadrant's
    window and were dropped from the subject, which read as the cuff
    being chewed off. Measured row by row against the source: dark
    content present at rows 512-529, kept 0.

    That was a MASKING defect and not missing anatomy, which is the
    distinction that matters here -- the pixels were in the sheet the
    whole time.

    The real gap between the row bands is 530-548, and between the
    column bands 756-765. So the split is taken from the widest run of
    almost-empty lines near the centre, and the panels are cut through
    the gap instead of through a hand.
    """
    lum = rgb.mean(axis=2)
    height, width = lum.shape
    plate = plate_luminance(rgb)
    ink = lum < (plate - HALO_MARGIN)

    def split(profile, centre, span, floor):
        runs, start = [], None
        lo, hi = max(0, centre - span), min(len(profile), centre + span)
        for i in range(lo, hi):
            if profile[i] <= floor:
                start = i if start is None else start
            elif start is not None:
                runs.append((start, i - 1))
                start = None
        if start is not None:
            runs.append((start, hi - 1))
        if not runs:
            # No gap found: the naive centre is the honest fallback,
            # and it is reported by the pack's own numbers rather than
            # hidden.
            return centre
        widest = max(runs, key=lambda r: (r[1] - r[0], -abs(
            (r[0] + r[1]) // 2 - centre)))
        return (widest[0] + widest[1]) // 2 + 1

    return (split(ink.sum(axis=1), height // 2, 140, GAP_INK_FLOOR),
            split(ink.sum(axis=0), width // 2, 140, GAP_INK_FLOOR))


def frame_coordinates(window: np.ndarray, box: dict) -> dict:
    """Where the panel's printed rules sit, as COORDINATES.

    A rule is LONG, THIN and STRAIGHT: it crosses most of the panel at
    one constant coordinate with empty sheet on BOTH sides.

    Both sides, and all three properties. Requiring only one empty side
    read the topmost row of the splayed fingers -- which crosses most
    of the panel and has nothing above it -- as a rule, and cut 130
    columns of fingertip out of `hand_back`.

    Coordinates rather than a pixel set, because where the forearm
    crosses a rule the union is thick and the rule is invisible to a
    local test exactly there. It is still plainly visible further along
    the same line, and a line has one coordinate.
    """
    sub = window[box["y0"]:box["y1"], box["x0"]:box["x1"]]
    height, width = sub.shape
    found = {"height": height, "width": width}
    for key, array in (("rows", sub), ("cols", sub.T)):
        profile = array.sum(axis=1) / array.shape[1]
        thick, thin = [], []
        for index in range(array.shape[0]):
            if profile[index] < FRAME_SPAN_FRACTION:
                continue

            def at(step):
                other = index + step
                return (profile[other]
                        if 0 <= other < array.shape[0] else 0.0)

            # A THICK rule: empty sheet a frame-width away on both
            # sides.
            if max(at(-FRAME_THICKNESS), at(FRAME_THICKNESS)) <= \
                    FRAME_SPAN_FRACTION * 0.5:
                thick.append(index)
                continue

            # A THIN rule LYING ON THE SUBJECT. The bottom rule of the
            # thumb panel is one pixel tall and sits on the hand's last
            # row, so there is no empty side to find: coverage runs
            # 0.30, 0.30, 0.30, then 0.738, then 0.000. What gives it
            # away is the STEP -- a printed line adds most of a panel's
            # width in a single row, and anatomy does not appear that
            # fast.
            #
            # Measured over every panel of this sheet, this fires on
            # seven coordinates and every one of them is a known rule.
            # No row of hand comes close.
            if profile[index] - max(at(-2), at(2)) > RULE_STEP:
                thin.append(index)
        found[key] = thick
        found["thin_" + key] = thin
    return found


def panel_inner_rect(window: np.ndarray, box: dict) -> dict:
    """The panel box, clipped to just inside its printed rules.

    NO EROSION ANYWHERE, which is the point. The frame leaves because
    it falls outside the clip, and everything inside keeps its true
    edge -- so a fingertip or a nail ridge survives.

    A side with no rule found is left where it was, and the hand is
    then bounded by the panel itself, which is how the sheet presents
    it.
    """
    found = frame_coordinates(window, box)
    inner = dict(box)

    def clip(hits, extent, lo_key, hi_key, origin, margin):
        near = [i for i in hits if i < extent // 3]
        far = [i for i in hits if i > 2 * extent // 3]
        # The low side must START AFTER the rule; the high side must
        # END AT it. Written out because the off-by-one is not
        # cosmetic: with a zero margin the previous form returned the
        # row AFTER the rule as the exclusive bound, so a one-pixel
        # rule stayed in the subject and the remnant did not move.
        if near:
            inner[lo_key] = max(inner[lo_key],
                                origin + max(near) + 1 + margin)
        if far:
            inner[hi_key] = min(inner[hi_key],
                                origin + min(far) - margin)

    # ONLY THICK rules move the panel edge. A THIN rule lies ON the
    # hand, so clipping at it takes the hand's own last row with it --
    # measured: 34 skin pixels at source row 968 of `hand_thumb_palm`,
    # luminance 0.399 and chroma 0.149, dropped with alpha 1 directly
    # above them. Thin rules are SUBTRACTED instead, in
    # `_without_thin_rules`, which removes the rule's extension beyond
    # the subject and keeps the row the hand actually occupies.
    clip(found["rows"], found["height"], "y0", "y1", box["y0"],
         FRAME_CLIP_MARGIN)
    clip(found["cols"], found["width"], "x0", "x1", box["x0"],
         FRAME_CLIP_MARGIN)
    return inner


def _without_thin_rules(window: np.ndarray, box: dict) -> np.ndarray:
    """Remove a thin printed rule WITHOUT removing the row it lies on.

    A thin rule crosses most of a panel at one coordinate and, in
    `hand_thumb_palm`, that coordinate IS the hand's last row. Clipping
    the panel there removed both, and a mask that loses real skin to
    delete a printed line has changed the approved hand.

    THE DISCRIMINATOR IS SUPPORT, not colour. Chroma cannot do it here:
    the rule measures 0.086-0.094 against skin at 0.149, and CHROMA_MIN
    is 0.08 -- the rule sits just above the line. But the hand's last
    row is CONTINUOUS WITH THE HAND ABOVE IT, and the rule's extension
    is not: it runs on across columns where there is no subject at all.

    So on a thin-rule line, a pixel is kept only where the neighbouring
    line towards the subject is also subject. That keeps every column
    the hand occupies and drops the printed run beyond it.
    """
    cleaned = window.copy()
    found = frame_coordinates(window, box)
    y0, y1, x0, x1 = box["y0"], box["y1"], box["x0"], box["x1"]
    sub = cleaned[y0:y1, x0:x1]

    for index in found["thin_rows"]:
        above = sub[index - 1] if index - 1 >= 0 else None
        below = sub[index + 1] if index + 1 < sub.shape[0] else None
        support = _support(above, below)
        if support is not None:
            sub[index] &= support
    for index in found["thin_cols"]:
        left = sub[:, index - 1] if index - 1 >= 0 else None
        right = sub[:, index + 1] if index + 1 < sub.shape[1] else None
        support = _support(left, right)
        if support is not None:
            sub[:, index] &= support

    cleaned[y0:y1, x0:x1] = sub
    return cleaned


def _support(before, after):
    """Whichever neighbouring line carries the subject, or their union.

    A rule at the very edge of the subject has support on ONE side
    only; taking the union where both exist keeps a pixel that either
    neighbour vouches for, which is the conservative direction when the
    question is whether real anatomy is about to be deleted.
    """
    lines = [line for line in (before, after) if line is not None]
    if not lines:
        return None
    support = lines[0].copy()
    for line in lines[1:]:
        support |= line
    return support


def _subject_from(window: np.ndarray, box: dict) -> np.ndarray:
    """The one solid subject inside a panel's printed rules.

    Clip, take the largest component, fill -- IN THAT ORDER.
    `fill_holes` fills whatever a closed outline encloses and the frame
    IS a closed outline, so an earlier version that filled while the
    frame was still present returned the entire panel, caption and all,
    at 0.89 and 0.91 alpha coverage.
    """
    trimmed = _without_thin_rules(window, box)
    inner = panel_inner_rect(trimmed, box)
    clipped = np.zeros(window.shape, dtype=bool)
    clipped[inner["y0"]:inner["y1"], inner["x0"]:inner["x1"]] = \
        trimmed[inner["y0"]:inner["y1"], inner["x0"]:inner["x1"]]
    subject = largest_component(clipped)
    if not subject.any():
        return subject
    return fill_holes(subject)


def derive_panels(rgb: np.ndarray) -> dict:
    """Split the sheet into its four panels by POSITION.

    The captions are not read and the frames are not traced. Each panel
    is a quadrant of the sheet, and the hand inside it is found as the
    largest dark component -- which is what excludes the caption text,
    the corner brackets and the leaf glyphs without needing to know
    what any of them are.
    """
    height, width = rgb.shape[:2]
    mid_y, mid_x = panel_splits(rgb)
    quadrants = {
        "hand_back": (0, mid_y, 0, mid_x),
        "hand_palm_front": (0, mid_y, mid_x, width),
        "hand_three_quarter": (mid_y, height, 0, mid_x),
        "hand_thumb_palm": (mid_y, height, mid_x, width),
    }
    panels = {}
    for name in PANEL_LAYOUT:
        y0, y1, x0, x1 = quadrants[name]
        box = {"y0": y0, "y1": y1, "x0": x0, "x1": x1}
        hand = _subject_from(subject_mask(rgb, box), box)
        pixels = int(hand.sum())
        if pixels < MIN_HAND_PIXELS:
            raise ReferencePackError(
                f"panel {name!r} yielded only {pixels} px; the split "
                f"found something that is not a hand")
        ys, xs = np.nonzero(hand)
        panels[name] = {
            "caption": PANEL_CAPTIONS[name],
            "quadrant": {"y0": y0, "y1": y1, "x0": x0, "x1": x1},
            "mask": hand,
            "pixels": pixels,
            "bbox": {"x0": int(xs.min()), "x1": int(xs.max()) + 1,
                     "y0": int(ys.min()), "y1": int(ys.max()) + 1},
        }
    return panels


def _crop_box(bbox: dict, shape, pad: int = CROP_PAD) -> dict:
    height, width = shape
    return {
        "x0": max(0, bbox["x0"] - pad), "x1": min(width, bbox["x1"] + pad),
        "y0": max(0, bbox["y0"] - pad), "y1": min(height, bbox["y1"] + pad),
    }


def excluded_proof(repo_root=None) -> list:
    """Prove BY HASH that the excluded image is absent from this pack.

    `assets/reference/lord-beeruz/MANIFEST.json` classifies one image
    EXCLUDED_FROM_DESIGN_TARGET: a graffiti-logo variant whose feline
    face and collar sit visibly closer to a protected character than
    the adopted design. It is retained as historical evidence and must
    never drive geometry.

    `campaign_refs.resolve_references` REFUSES a pack that cannot make
    this proof, and refuses one that could make it by simply omitting
    the section -- which is why the entry is built from the file on
    disk rather than asserted. If the image is present it is hashed; if
    it is absent from the checkout that is recorded too, and the digest
    still comes from the manifest that classified it.

    For this pack the proof is short and it is TRUE rather than
    convenient: the only source is the approved anchor, so the excluded
    image is neither a design target here nor the source of any view.
    """
    root = Path(repo_root or REPO_ROOT)
    manifest_path = root / MANIFEST_RELATIVE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    rows = []
    for name, entry in (manifest.get("files") or {}).items():
        if not isinstance(entry, dict):
            continue
        if entry.get("classification") != "EXCLUDED_FROM_DESIGN_TARGET":
            continue
        rel = str(entry.get("project_path") or "")
        path = root / rel if rel else None
        on_disk = (_sha256(path.read_bytes())
                   if path is not None and path.is_file() else None)
        rows.append({
            "path": rel or name,
            "sha256": str(entry.get("sha256")),
            "on_disk_sha256": on_disk,
            "classification": entry["classification"],
            "exclusion_reason": entry.get("exclusion_reason", ""),
            # This pack's ONLY design target is the approved anchor, and
            # its only view source is that anchor's four panels. Both
            # are False by construction and both are stated as measured
            # facts rather than as a promise.
            "appears_in_design_targets":
                str(entry.get("sha256")) == ANCHOR_SHA256,
            "appears_as_any_view_source":
                str(entry.get("sha256")) == ANCHOR_SHA256,
        })

    if not any(r["sha256"] == EXCLUDED_SHA256 for r in rows):
        raise ReferencePackError(
            f"the tracked package no longer carries the excluded image "
            f"{EXCLUDED_SHA256[:8]}; the proof this pack is required to "
            f"make cannot be made")
    return rows


def build_pack(out_dir, *, repo_root=None) -> dict:
    """Write the four cut views and `hand_reference_pack.json`.

    Deterministic: identical inputs give byte-identical outputs, and
    nothing is timestamped, so each view's SHA-256 is usable evidence.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    opened = open_anchor(repo_root)
    rgb, rgb8 = opened["rgb"], opened["rgb8"]
    panels = derive_panels(rgb)

    views = {}
    for name in PANEL_ORDER:
        panel = panels[name]
        box = _crop_box(panel["bbox"], rgb.shape[:2])
        sub_rgb = rgb8[box["y0"]:box["y1"], box["x0"]:box["x1"]]
        sub_alpha = panel["mask"][box["y0"]:box["y1"], box["x0"]:box["x1"]]

        # LEAK CHECK, not an assumption: no other panel's hand may be
        # SEALED INTO this subject. A neighbouring hand inside the
        # alpha is the failure a "looks right" glance cannot catch.
        #
        # Tested against the ALPHA, not the crop rectangle. The crops
        # are padded rectangles and neighbouring panels are close, so
        # they overlap as rectangles all the time -- and those pixels
        # are transparent, which is the whole point of cutting. An
        # earlier version compared rectangles and refused a pack that
        # was correct.
        leaked = {
            other: int((panels[other]["mask"][
                box["y0"]:box["y1"], box["x0"]:box["x1"]]
                & sub_alpha).sum())
            for other in PANEL_LAYOUT if other != name
        }
        if any(leaked.values()):
            raise ReferencePackError(
                f"view {name!r} seals in another panel's hand: {leaked}")

        path = out_dir / f"{name}.png"
        write_rgba_png(path, sub_rgb, sub_alpha)
        digest = _sha256(path.read_bytes())
        coverage = round(float(sub_alpha.sum()) / float(sub_alpha.size), 6)
        views[name] = {
            "view": name,
            # ONE FAMILY PER VIEW, on purpose. `_registration` requires
            # every view of a family to share one vertical span, so
            # that comparable crops can be padded onto a single canvas
            # without changing the character's height. That is exactly
            # right for a turnaround of one standing figure. These four
            # are one hand at four ORIENTATIONS, independently framed:
            # they have no common vertical datum, and declaring one
            # would be asserting a registration that does not exist.
            "family": name,
            "caption": panel["caption"],
            "outputs": {
                "rgba": {
                    "path": path.name,
                    "sha256": digest,
                    "bytes": path.stat().st_size,
                    "size": [int(box["x1"] - box["x0"]),
                             int(box["y1"] - box["y0"])],
                    "channels": 4,
                },
            },
            # Kept alongside for readers of this manifest.
            "path": path.name,
            "sha256": digest,
            "bytes": path.stat().st_size,
            "size": [int(box["x1"] - box["x0"]),
                     int(box["y1"] - box["y0"])],
            "crop": box,
            "subject_pixels": panel["pixels"],
            "alpha_coverage": coverage,
            "alpha_cut": True,
            "alpha_cut_reason": (
                "cut by local variance and depth against the panel's own "
                "plate, with the printed rules clipped by coordinate; "
                "verified by content-driven local controls, not by total "
                "area"),
        }

    document = {
        "schema": "af-hand-reference-pack/1",
        "version": HAND_PACK_VERSION,
        "what": ("four clean single-view hand inputs, split from the "
                 "sheet Gary approved on 2026-09-08 and cut by "
                 "brightness and connected-component size. No hue "
                 "rule, no label parsing, no frame tracing."),
        "source": {
            "path": ANCHOR_RELATIVE,
            "sha256": opened["sha256"],
            "is_itself_a_generation_input": False,
            "why_not": NOT_A_GENERATION_INPUT[
                "00-approved-visual-anchor.png"],
        },
        "sheet": {"path": ANCHOR_RELATIVE, "sha256": opened["sha256"]},
        "excluded_views_proven_absent": excluded_proof(repo_root),
        "ordered_view_ids": list(PANEL_ORDER),
        # A LIST, in send order, because that is what
        # `campaign_refs.resolve_references` reads. `views_by_id` is
        # the same objects keyed for humans.
        "views": [views[name] for name in PANEL_ORDER],
        "views_by_id": views,
        "excluded_from_generation": NOT_A_GENERATION_INPUT,
        "approval": {
            "what_gary_approved": "the LOOK of the sheet at "
                                  f"{ANCHOR_SHA256}",
            "what_it_is_not": ("an approval of any mesh. The sheet's "
                               "own footer reads 'CONCEPT ART - NOT A "
                               "VERIFIED 3D MESH'."),
            "chronicle": ["approval:zyvrax-five-digit-hand-direction",
                          "requirement:zyvrax-digit-count-five"],
        },
        "spend": {
            "submitted": False,
            "why": ("preparation only. Building a pack costs nothing "
                    "and authorises nothing; a paid request needs "
                    "consent, remaining budget and an empty "
                    "submit_refusals()."),
        },
    }
    (out_dir / "hand_reference_pack.json").write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    return document
