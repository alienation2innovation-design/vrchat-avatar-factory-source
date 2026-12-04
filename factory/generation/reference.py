"""AF-NEURAL (AFGEN) — the Lord Beeruz REFERENCE PACK.

Turns the tracked concept sheet into a normalized multi-view pack a
neural image-to-3D provider can consume, without any provider knowing
anything about Beeruz, `assets/`, or the rights system.

WHY THIS EXISTS AS A SEPARATE ORGAN

Multi-view-conditioned generators take several canonical views, and we
are the rare user who genuinely has them: the PRIMARY concept sheet is
a turnaround — front, left profile, back and three-quarter — plus a
head close-up. Feeding a provider one frontal crop when four calibrated
views exist throws away the largest quality lever available. Nothing
here is provider-specific: this module emits crops, alpha and hashes.
It names no model, no field and no setting.

That last sentence is enforced, not asserted. An earlier draft of this
docstring named the provider of the day two lines above claiming it
named none, and the neutrality grep caught it at integration. The
stack order is expected to change; a model name in the shared reference
organ is exactly what rots when it does.

THE ONE LEGAL PATH TO A PIXEL

    package = rc1.reference.build_package_from_manifest(manifest, rights)
    views   = rc1.reference.design_target_views(package)

`design_target_views()` cannot return the EXCLUDED_FROM_DESIGN_TARGET
graffiti image (`9eac8bff…`) on any code path — it exists because that
image sits visibly closer to a protected character. This module never
globs `assets/`, never reads `MANIFEST.json` directly, and never
re-implements the exclusion gate. There is exactly one door, and
`reference_pack.json` proves by hash that the excluded image was not
an input.

`assets/` is NEVER_OWNABLE and read-only. Nothing here writes to it.

WHAT IS FROZEN AND WHAT IS MINE — the line this module must not blur

FROZEN, INHERITED BYTE-FOR-BYTE from `factory.rc1g.views.VIEWS`:

    sheet_front  sheet_closeup  sheet_profile  sheet_three_quarter

Those are HEAD crops, validated by the Avatar Lead, and their alpha is
the COMMITTED AF-RC1G subject mask — already extracted, hash-bound and
QA'd. This module reads them; it does not re-derive them and it does
not edit `factory/rc1g/`.

DERIVED HERE, and therefore OWNED HERE:

    sheet_back            the head crop of turnaround figure 3
    figure_front          full-figure crop of turnaround figure 1
    figure_profile        full-figure crop of turnaround figure 2
    figure_back           full-figure crop of turnaround figure 3
    figure_three_quarter  full-figure crop of turnaround figure 4

`views.NOT_USED["turnaround_back"]` records that the back view was
excluded from AF-RC1G because it carries no facial landmark. That
reasoning is about LANDMARK MEASUREMENT. It does not transfer to
multi-view SHAPE conditioning, where a back view is precisely what
stops a generator inventing a back. The five derived crops are
measured, not guessed, and every one carries its method.

THE GREEN TRAP — measured by the Lead and re-stated here because a
future reader will be tempted

The eyes, the tiara gems, the necklace pendant and the smoke are ALL
saturated green and are NOT separable by colour (eye g-r +0.06…+0.10,
tiara gem +0.17, smoke +0.13). Nothing in this module thresholds hue.
Subjects are found by BRIGHTNESS above a very uniform dark backdrop,
by 4-connected COMPONENT, and by POSITION — never by colour.

AN UNMARKED BAD CUT IS WORSE THAN A MISSING ONE

Every view emits both `<view>.png` (the raw crop) and
`<view>_rgba.png`. When a subject cannot be separated defensibly the
RGBA carries a fully opaque alpha and the record says
`alpha_cut: false` with the reason and the numbers behind it. A
silently bad mask teaches a generator that Beeruz has a rectangle of
concept sheet welded to his shoulder; a declared failure teaches it
nothing at all, which is the correct amount.

RIGHTS

Two separate gates, never compressed into one. Authorisation to run a
generator on our own source art says nothing about whether the
produced character may be sold. See `RIGHTS_BLOCK`.
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np

from factory.rc1 import reference as REF
from factory.rc1.contracts import RC1Error, RightsMode, digest, file_digest
from factory.rc1.pngio import WRITE_COMPRESS_LEVEL, read_png, write_png
from factory.rc1.silhouette import dilate, iou
from factory.rc1g import silhouettes as SIL
from factory.rc1g import views as VIEWREG
from factory.rc1g.contracts import MaskKind, ViewId, crop

REFERENCE_PACK_VERSION = "afgen-reference-pack-0.1.0"

#: The campaign name this pack is built under. Recorded, not inferred.
CAMPAIGN = "afgen-n1-beeruz"

REPO_ROOT = Path(__file__).resolve().parents[2]

REGISTRY_RELATIVE = "assets/REGISTRY.json"
MANIFEST_RELATIVE = "assets/reference/lord-beeruz/MANIFEST.json"
REGISTRY_KEY = "lord-beeruz-references"
RECORD_PATHS = (REGISTRY_RELATIVE, MANIFEST_RELATIVE)

#: The image that may never be an input, restated as a constant so the
#: proof in `reference_pack.json` is checkable without the manifest.
EXCLUDED_SHA256 = ("9eac8bfff422355f8a9bb8c599680ac5e9b60a18632679d"
                   "4142985cf732cdf2c")

#: The authorised rights record for this wave, VERBATIM. The two gates
#: are separate lines because they are separate decisions.
RIGHTS_BLOCK: tuple = (
    "REFERENCE OWNERSHIP ................  OWNED_ORIGINAL",
    "EXACT REPRODUCTION .................  false",
    "NEURAL RECONSTRUCTION AUTHORIZATION   allowed from owned project "
    "reference",
    "COMMERCIAL CLEARANCE ...............  PENDING - Beeruz "
    "protected-character",
    "                                      + naming review (LB-17)",
)


class ReferencePackError(RC1Error):
    """A reference pack could not be built defensibly."""


# ---------------------------------------------------------------------
# View identity
# ---------------------------------------------------------------------

#: The four AF-RC1G head views, inherited unchanged.
FROZEN_HEAD_VIEWS: dict = {
    "sheet_front": ViewId.SHEET_FRONT,
    "sheet_closeup": ViewId.SHEET_CLOSEUP,
    "sheet_profile": ViewId.SHEET_PROFILE,
    "sheet_three_quarter": ViewId.SHEET_THREE_QUARTER,
}

#: The derived head view, and the four derived full-figure views.
DERIVED_HEAD_VIEWS: tuple = ("sheet_back",)
FIGURE_VIEWS: tuple = ("figure_front", "figure_profile", "figure_back",
                       "figure_three_quarter")

#: Emission order. Fixed, so the pack is byte-stable.
PACK_VIEW_ORDER: tuple = (
    "sheet_front", "sheet_closeup", "sheet_profile",
    "sheet_three_quarter", "sheet_back",
    "figure_front", "figure_profile", "figure_back",
    "figure_three_quarter",
)

#: Which turnaround figure each derived view reads, left to right on
#: the sheet. Figure 3 is the back; that is what `views.NOT_USED`
#: recorded as deliberately unused for LANDMARK work.
FIGURE_ORDER: tuple = ("front", "profile", "back", "three_quarter")


# ---------------------------------------------------------------------
# The one legal door
# ---------------------------------------------------------------------


def open_reference(*, repo_root=None, manifest_path=None,
                   registry_path=None, campaign: str = CAMPAIGN) -> dict:
    """Open the tracked reference through the AF-RC1 gate. Fail-closed.

    Returns the package, the derived rights record, the permitted
    design targets, the excluded entries (as PROOF, never as an input),
    and the verified path to the PRIMARY concept sheet.

    The sheet is identified by HASH, not by filename: the entry whose
    sha256 equals `views.SHEET_SHA256` is the one every AF-RC1G crop
    was measured against. If no permitted target carries that hash
    there is nothing this module is allowed to read, and it says so
    rather than reaching for a filename.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    manifest_path = Path(manifest_path) if manifest_path is not None \
        else root / MANIFEST_RELATIVE
    registry_path = Path(registry_path) if registry_path is not None \
        else root / REGISTRY_RELATIVE

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    rights = REF.derive_rights_from_registry(
        registry, REGISTRY_KEY, list(RECORD_PATHS))
    package = REF.build_package_from_manifest(
        manifest_path, rights, campaign=campaign)

    targets = REF.design_target_views(package)
    excluded = REF.excluded_views(package)

    target_hashes = {entry["sha256"] for entry in targets}
    if EXCLUDED_SHA256 in target_hashes:
        raise ReferencePackError(
            "the EXCLUDED_FROM_DESIGN_TARGET image reached the design "
            "targets; the AF-RC1 exclusion gate did not hold and no "
            "pack may be built from this package")

    sheet_entries = [entry for entry in targets
                     if entry["sha256"] == VIEWREG.SHEET_SHA256]
    if len(sheet_entries) != 1:
        raise ReferencePackError(
            f"expected exactly one permitted design target carrying "
            f"the frozen concept-sheet hash "
            f"{VIEWREG.SHEET_SHA256[:8]}…, found "
            f"{len(sheet_entries)}; the AF-RC1G crops are bound to "
            f"those bytes and cannot be applied to anything else")
    sheet_entry = sheet_entries[0]

    reference_root = manifest_path.parent
    sheet_path = reference_root / sheet_entry["path"]
    if not sheet_path.exists():
        raise ReferencePackError(
            f"the PRIMARY concept sheet is missing at {sheet_path}")

    actual = file_digest(sheet_path)
    if actual != sheet_entry["sha256"]:
        raise ReferencePackError(
            f"the PRIMARY concept sheet has changed on disk: the "
            f"tracked manifest declares {sheet_entry['sha256']}, the "
            f"file hashes to {actual}. Every crop in this pack is "
            f"bound to those bytes and none of them may be emitted.")
    if actual != VIEWREG.SHEET_SHA256:
        raise ReferencePackError(
            f"the concept sheet hashes to {actual}, but the frozen "
            f"AF-RC1G view registry was measured against "
            f"{VIEWREG.SHEET_SHA256}")
    if (sheet_entry["width"], sheet_entry["height"]) != VIEWREG.SHEET_SIZE:
        raise ReferencePackError(
            f"the concept sheet is "
            f"{sheet_entry['width']}x{sheet_entry['height']}, but the "
            f"frozen crops assume {VIEWREG.SHEET_SIZE}")

    _assert_rights_block_matches(rights)

    return {
        "package": package,
        "rights": rights,
        "targets": targets,
        "excluded": excluded,
        "sheet_entry": sheet_entry,
        "sheet_path": sheet_path,
        "reference_root": reference_root,
        "reference_root_recorded": _portable(reference_root, root),
        "manifest_path": manifest_path,
        "registry_path": registry_path,
    }


def _portable(path: Path, root: Path) -> str:
    """A repo-relative POSIX path, or the absolute one if it is outside.

    An absolute path in the pack would bake in whichever worktree built
    it, so the same inputs would produce a different `content_digest`
    in the main repo than in a lane's worktree. The pack's hashes are
    evidence and evidence must not depend on where it was produced.
    """
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _assert_rights_block_matches(rights: dict) -> None:
    """`RIGHTS_BLOCK` is prose. This checks it is TRUE prose.

    A verbatim block that drifted away from the record it describes
    would be worse than no block at all, so the four facts it asserts
    are re-checked against the derived rights record on every build.
    """
    problems = []
    if rights["mode"] != RightsMode.OWNED_ORIGINAL.value:
        problems.append(
            f"RIGHTS_BLOCK says OWNED_ORIGINAL, record says "
            f"{rights['mode']}")
    if rights["exact_reproduction"] is not False:
        problems.append(
            "RIGHTS_BLOCK says exact_reproduction false, record says "
            "true")
    if rights["commercial_use_cleared"] is not False:
        problems.append(
            "RIGHTS_BLOCK says commercial clearance is PENDING, the "
            "record says it is cleared")
    if not rights["originality_constraint"]:
        problems.append(
            "RIGHTS_BLOCK asserts a protected-character review, the "
            "record carries no originality constraint")
    if problems:
        raise ReferencePackError(
            "the verbatim rights block no longer describes the tracked "
            "record: " + "; ".join(problems))


def sheet_rgb(opened: dict) -> np.ndarray:
    """The verified sheet as float RGB in [0, 1]."""
    sheet = read_png(opened["sheet_path"])
    if sheet.ndim != 3 or sheet.shape[2] < 3:
        raise ReferencePackError(
            "the concept sheet decoded with fewer than 3 channels")
    if sheet.dtype != np.uint8:
        raise ReferencePackError(
            "the concept sheet is not 8-bit; the frozen AF-RC1G "
            "thresholds were measured on 8-bit samples")
    return sheet[:, :, :3].astype(np.float64) / 255.0


# ---------------------------------------------------------------------
# Deterministic morphology this lane needs and the frozen layer does
# not carry at full-sheet size
# ---------------------------------------------------------------------


def label_components(mask: np.ndarray) -> tuple:
    """4-connected labelling. Returns `(labels, sizes)`.

    Run-length union-find rather than a per-pixel flood fill: the
    frozen `rc1.silhouette.largest_component` is a Python stack walk
    over every pixel, which is fine on a 170x182 head crop and far too
    slow on the whole 1448x1086 sheet.

    Deterministic: components are renumbered by FIRST APPEARANCE in
    raster order, so the labels never depend on union order.
    """
    array = np.asarray(mask, dtype=bool)
    height, width = array.shape
    provisional = np.zeros((height, width), dtype=np.int32)
    parent = [0]

    def find(node: int) -> int:
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a == b:
            return
        if a < b:
            parent[b] = a
        else:
            parent[a] = b

    previous: list = []
    for y in range(height):
        row = array[y]
        if not row.any():
            previous = []
            continue
        edges = np.diff(np.concatenate(
            [[0], row.astype(np.int8), [0]]))
        starts = np.flatnonzero(edges == 1).tolist()
        ends = np.flatnonzero(edges == -1).tolist()
        current: list = []
        cursor = 0
        for start, end in zip(starts, ends):
            while cursor < len(previous) and previous[cursor][1] <= start:
                cursor += 1
            probe, chosen = cursor, 0
            while probe < len(previous) and previous[probe][0] < end:
                other = previous[probe][2]
                if chosen == 0:
                    chosen = other
                else:
                    union(chosen, other)
                probe += 1
            if chosen == 0:
                chosen = len(parent)
                parent.append(chosen)
            provisional[y, start:end] = chosen
            current.append((start, end, chosen))
        previous = current

    if len(parent) == 1:
        return np.zeros((height, width), dtype=np.int32), np.zeros(1,
                                                                   np.int64)
    roots = np.asarray([find(node) for node in range(len(parent))],
                       dtype=np.int32)
    resolved = roots[provisional]
    flat = resolved.ravel()
    positive = flat[flat > 0]
    if positive.size == 0:
        return np.zeros((height, width), dtype=np.int32), np.zeros(1,
                                                                   np.int64)
    _unique, first = np.unique(positive, return_index=True)
    ordered = positive[np.sort(first)]
    remap = np.zeros(int(resolved.max()) + 1, dtype=np.int32)
    remap[ordered] = np.arange(1, len(ordered) + 1, dtype=np.int32)
    labels = remap[resolved]
    sizes = np.bincount(labels.ravel(), minlength=len(ordered) + 1)
    sizes[0] = 0
    return labels, sizes


def largest_component(mask: np.ndarray) -> np.ndarray:
    """The largest 4-connected component; ties go to first appearance."""
    labels, sizes = label_components(mask)
    if sizes.size <= 1 or sizes[1:].max() == 0:
        return np.zeros(np.asarray(mask).shape, dtype=bool)
    return labels == (int(np.argmax(sizes[1:])) + 1)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Everything except the background connected to the frame.

    Same semantics as `rc1g.silhouettes.fill_holes` — verified against
    it in the unit suite — but built on `label_components`, so it is
    usable at whole-sheet size.
    """
    array = np.asarray(mask, dtype=bool)
    labels, _sizes = label_components(~array)
    if labels.max() == 0:
        return array.copy()
    border = np.concatenate([labels[0], labels[-1],
                             labels[:, 0], labels[:, -1]])
    outside = np.unique(border[border > 0])
    background = np.isin(labels, outside)
    return ~background


def erode(mask: np.ndarray, radius: float) -> np.ndarray:
    """Exact Euclidean erosion — the dual of `rc1.silhouette.dilate`."""
    array = np.asarray(mask, dtype=bool)
    if radius <= 0:
        return array.copy()
    return ~dilate(~array, radius)


def closing(mask: np.ndarray, radius: float) -> np.ndarray:
    """Dilate then erode: seals channels narrower than `2 * radius`.

    Matches `rc1g.silhouettes.closing` exactly, including its border
    behaviour, so head work done here measures the same way AF-RC1G's
    did. Use `padded_closing` when the array's edge is a SEARCH WINDOW
    rather than the picture's own edge.
    """
    return erode(dilate(mask, radius), radius)


def padded_closing(mask: np.ndarray, radius: float) -> np.ndarray:
    """`closing` on an array padded with background.

    Without the padding a closing grows the mask outward at the array's
    own edge, because the dilation is clipped there and the erosion has
    no background to eat back into. On a crop that edge is the picture
    and the behaviour is wanted; on a SEARCH WINDOW it is an artefact
    that would let the window's own boundary decide where a figure
    starts.
    """
    array = np.asarray(mask, dtype=bool)
    pad = 2 * (int(np.ceil(radius)) + 1)
    wide = np.zeros((array.shape[0] + 2 * pad,
                     array.shape[1] + 2 * pad), dtype=bool)
    wide[pad:-pad, pad:-pad] = array
    return closing(wide, radius)[pad:-pad, pad:-pad]


def _box_mean(array: np.ndarray, radius: int) -> np.ndarray:
    """Mean over a `(2r+1)` square, edge-extended. Summed-area table."""
    padded = np.pad(np.asarray(array, dtype=np.float64), radius,
                    mode="edge")
    table = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    side = 2 * radius + 1
    height, width = array.shape
    ys = np.arange(height)[:, None]
    xs = np.arange(width)[None, :]
    total = (table[ys + side, xs + side] - table[ys, xs + side]
             - table[ys + side, xs] + table[ys, xs])
    return total / float(side * side)


def local_std(array: np.ndarray, radius: int = 3) -> np.ndarray:
    """Local standard deviation over a `(2r+1)` square window.

    The field is centred on its own mean first. `E[x^2] - E[x]^2` on
    raw values loses most of its significant digits when the variance
    is small against the mean — which is exactly the regime this is
    used in, since the backdrop's standard deviation is 0.0025 against
    a level of 0.067 — and the centring turns a 1e-8 floor into a
    1e-17 one.
    """
    values = np.asarray(array, dtype=np.float64)
    values = values - float(values.mean())
    mean = _box_mean(values, radius)
    mean_square = _box_mean(values * values, radius)
    return np.sqrt(np.maximum(mean_square - mean * mean, 0.0))


def bbox(mask: np.ndarray) -> dict:
    """Inclusive pixel bounds of a mask, or an error if it is empty."""
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if xs.size == 0:
        raise ReferencePackError("cannot take the bbox of an empty mask")
    return {"x0": int(xs.min()), "x1": int(xs.max()),
            "y0": int(ys.min()), "y1": int(ys.max())}


# ---------------------------------------------------------------------
# Layout — where the turnaround figures actually are
# ---------------------------------------------------------------------

#: The search window the turnaround figures are looked for in. It is a
#: SEARCH WINDOW, not an answer: `derive_layout` refuses if a figure
#: touches its edge, because a figure clipped by the window would make
#: every extent below a lower bound rather than a measurement.
#:
#: Its bounds come from the sheet's own empty columns and rows, all
#: measured at `T_BACKDROP`: the decorative frame ends by x=10 and the
#: right-hand panel column begins in the empty run x=[988,1010); the
#: title block's last line ends at y=117 and the palette / callout
#: panels begin in the empty run y=[842,848). The topmost turnaround
#: pixel on the whole sheet is the three-quarter figure's ear tip at
#: y=120.
#:
#: The top edge is 115 rather than 118 so that the textured class's
#: `TEXTURE_RADIUS`-wide halo around that ear tip still lands strictly
#: inside the window and the clipping check below stays meaningful.
#: That admits the last two rows of the "VRCHAT AVATAR CONCEPT SHEET"
#: caption, which is why it is a search window and not an answer: the
#: caption is 11 px clear of the nearest figure, far more than the
#: seal can bridge, so it labels as its own component, fails the
#: attachment rule (it is above every figure's midpoint) and is
#: reported under `unassigned_parts` rather than silently absorbed.
#:
#: The bottom edge is 847 for the mirror-image reason. The three-
#: quarter figure's toes fade into a soft cast shadow that the bright
#: class loses at y=841 but the textured class still carries to y=845;
#: row 846 is empty, and the palette panel's own border begins at
#: y=848 with its halo on row 847.
TURNAROUND_WINDOW: dict = {"x0": 12, "x1": 1008, "y0": 115, "y1": 847}

#: THE DARK-GARMENT PROBLEM, and what actually solves it.
#:
#: AF-RC1G separates the subject from the backdrop with
#: `channel_max > 0.12`, and on a HEAD crop that is exact. On the full
#: figure it is not: the unlit lower garment is painted DARKER than the
#: backdrop. Measured over the whole turnaround band — backdrop median
#: 0.0667, 5th percentile 0.0588, 0.5th percentile 0.0510; the front
#: figure's trousers 25th percentile 0.0510 and 5th percentile 0.0157,
#: with 61% of them below the backdrop threshold altogether. The two
#: distributions overlap completely, so NO brightness threshold, in
#: either direction, can separate them, and a big morphological closing
#: only trades a shredded trouser hem for a welded tail.
#:
#: What does separate them is that the backdrop is not merely dark, it
#: is FLAT, while the garment carries leaf motifs, folds and gold
#: tracings even where it is nearly black. Measured local standard
#: deviation over a 5x5 window, over the turnaround band, comparing
#: backdrop at least 14 px clear of any figure against the figures' own
#: sub-threshold pixels:
#:
#:     backdrop           q50 0.0025  q95 0.0036
#:     dark figure pixels q05 0.0048  q25 0.0170  q50 0.0408
#:
#: `TEXTURE_THRESHOLD` sits in the gap between those two: above the
#: backdrop's 95th percentile and below the garment's 25th. At 0.012 it
#: keeps 85% of the dark garment, and the closing and hole fill recover
#: the rest of it from inside.
#:
#: It also keeps 1.3% of the backdrop sample — and that number is worth
#: reading rather than rounding away. Of those 2393 pixels, 1529 are
#: the right-hand panel's own border and 825 are the last two rows of
#: the sheet's title caption. Both are real structures, both are inside
#: the search window on purpose, and both are reported under
#: `unassigned_parts`. Everywhere else in 181247 px of backdrop the
#: rule fires on 39 pixels, which is 0.02%.
#:
#: `TEXTURE_RADIUS` is 2 and not 3 for a reason worth recording: a
#: window straddling the figure's own outline has a high standard
#: deviation whatever is on either side of it, so the textured class
#: carries a HALO `TEXTURE_RADIUS` px wide outside every figure. At
#: radius 3 that halo plus a seal of 3 px bridges the 12 px gap between
#: the back and three-quarter figures and welds two views of the
#: character into one component. Measured across radius 1..3, threshold
#: 0.008..0.020 and seal 1..3, radius 2 with seal 2 yields four
#: separate figures everywhere and their areas move by under 2% across
#: a 2.5x threshold range.
#:
#: This is a TEXTURE and POSITION rule. It is not a hue rule: the eyes,
#: the tiara gems, the necklace pendant and the smoke are all the same
#: saturated green and no step here could tell them apart by colour.
TEXTURE_RADIUS = 2
TEXTURE_THRESHOLD = 0.012

#: With the textured-dark class in the foreground the figure is nearly
#: complete before any morphology, so the seal only has to bridge the
#: painted shading lines. Kept small deliberately: a large closing is
#: what welds a tail to a leg.
FIGURE_SEAL_RADIUS = 2.0

#: A component must be at least this many pixels to be considered a
#: turnaround figure.
FIGURE_MIN_AREA = 20000

#: A detached part must be at least this many pixels to be attached.
PART_MIN_AREA = 400

#: Padding around a measured figure extent, in sheet pixels.
FIGURE_PAD = 8


def derive_layout(rgb: np.ndarray) -> dict:
    """Find the four turnaround figures and their parts. MEASURED.

    METHOD, and every step of it is a decision this lane owns:

      1. `foreground` is the union of two classes: BRIGHT, which is
         AF-RC1G's own `channel_max > T_BACKDROP`, and TEXTURED-DARK,
         which is `local_std > TEXTURE_THRESHOLD`. The second class
         exists because the unlit lower garment is painted darker than
         the backdrop and no brightness rule can recover it; see
         `TEXTURE_THRESHOLD`. Neither class looks at hue.
      2. Seal the painted shading lines with a closing at
         `FIGURE_SEAL_RADIUS` and fill enclosed holes, then label. The
         four largest components with area >= `FIGURE_MIN_AREA` are the
         figures.
      3. Refuse unless there are exactly four, their left edges run
         left to right in the order the sheet lays them out, none
         touches the search window, and their tops agree — the four
         turnaround figures are one camera and a disagreement means the
         segmentation found something else. Note they are NOT
         horizontally disjoint and are not required to be: the profile
         figure's tail sweeps back across the front figure's column.
         Separate COMPONENTS is the property that matters, and it is
         the one the labelling establishes.
      4. Attach detached parts. A part is attached when its centroid
         lies inside a figure's horizontal extent AND below that
         figure's vertical midpoint. Nothing else in the window
         satisfies both: the title caption is above every figure, and
         the right-hand panel's border — which IS inside the window —
         sits beside every figure rather than below one. Overlaps are
         resolved to the nearest figure centre and recorded, and
         anything left over is reported rather than dropped.

    Step 4 currently attaches NOTHING, and that is worth saying rather
    than leaving as a silently empty list. Under a brightness-only
    foreground the trouser hems detach the feet from every figure and
    the rule was load-bearing; with the textured-dark class the hem
    stays connected and each figure is one component. The rule is kept
    because it is the right rule if that connection ever breaks, and
    the same pass is what produces `unassigned_parts` — the audit trail
    for everything the search window caught that is not a figure.
    """
    win = TURNAROUND_WINDOW
    sub = rgb[win["y0"]:win["y1"], win["x0"]:win["x1"]]
    cmax = SIL.channel_max(sub)
    bright = cmax > SIL.T_BACKDROP
    textured = local_std(cmax, TEXTURE_RADIUS) > TEXTURE_THRESHOLD
    foreground = bright | textured

    sealed = fill_holes(padded_closing(foreground, FIGURE_SEAL_RADIUS))
    labels, sizes = label_components(sealed)
    big = [int(i) for i in np.flatnonzero(sizes >= FIGURE_MIN_AREA)]
    big.sort(key=lambda lab: (-int(sizes[lab]), lab))
    if len(big) != len(FIGURE_ORDER):
        raise ReferencePackError(
            f"expected {len(FIGURE_ORDER)} turnaround figures of at "
            f"least {FIGURE_MIN_AREA} px in the search window, found "
            f"{len(big)} (sizes "
            f"{sorted((int(sizes[i]) for i in big), reverse=True)})")

    seeds = []
    for lab in big:
        mask = labels == lab
        box = bbox(mask)
        seeds.append({"label": lab, "mask": mask, "bbox": box,
                      "area": int(sizes[lab])})
    seeds.sort(key=lambda s: s["bbox"]["x0"])
    for seed, name in zip(seeds, FIGURE_ORDER):
        seed["figure"] = name

    height, width = foreground.shape
    for seed in seeds:
        box = seed["bbox"]
        if (box["x0"] == 0 or box["y0"] == 0
                or box["x1"] == width - 1 or box["y1"] == height - 1):
            raise ReferencePackError(
                f"turnaround figure {seed['figure']!r} touches the "
                f"search window edge; its extent would be a bound, not "
                f"a measurement")
    tops = [s["bbox"]["y0"] for s in seeds]
    if max(tops) - min(tops) > 20:
        raise ReferencePackError(
            f"the four figures' tops span {max(tops) - min(tops)} px; "
            f"a turnaround is one camera and this is not one")
    for left, right in zip(seeds, seeds[1:]):
        if right["bbox"]["x0"] <= left["bbox"]["x0"]:
            raise ReferencePackError(
                "the turnaround figures are not laid out left to right")

    #: parts, attached by position — never by colour
    assigned: dict = {seed["figure"]: [] for seed in seeds}
    unassigned: list = []
    seed_labels = {seed["label"] for seed in seeds}
    for lab in range(1, len(sizes)):
        if lab in seed_labels or sizes[lab] < PART_MIN_AREA:
            continue
        mask = labels == lab
        ys, xs = np.nonzero(mask)
        cx, cy = float(xs.mean()), float(ys.mean())
        box = bbox(mask)
        candidates = []
        for seed in seeds:
            sb = seed["bbox"]
            midpoint = 0.5 * (sb["y0"] + sb["y1"])
            if sb["x0"] <= cx <= sb["x1"] and cy > midpoint:
                centre = 0.5 * (sb["x0"] + sb["x1"])
                candidates.append((abs(cx - centre), seed["figure"]))
        record = {"label": int(lab), "area": int(sizes[lab]),
                  "bbox": dict(box),
                  "centroid": [round(cx, 3), round(cy, 3)]}
        if not candidates:
            unassigned.append(record)
            continue
        candidates.sort()
        record["attached_to"] = candidates[0][1]
        record["also_matched"] = [name for _d, name in candidates[1:]]
        assigned[candidates[0][1]].append(record)

    figures = {}
    for seed in seeds:
        name = seed["figure"]
        mask = seed["mask"].copy()
        for part in assigned[name]:
            mask |= labels == part["label"]
        box = bbox(mask)
        figures[name] = {
            "seed_bbox": {k: v + (win["x0"] if k[0] == "x" else win["y0"])
                          for k, v in seed["bbox"].items()},
            "extent": {k: v + (win["x0"] if k[0] == "x" else win["y0"])
                       for k, v in box.items()},
            "seed_area": seed["area"],
            "parts": [
                {**part,
                 "bbox": {k: v + (win["x0"] if k[0] == "x" else win["y0"])
                          for k, v in part["bbox"].items()},
                 "centroid": [round(part["centroid"][0] + win["x0"], 3),
                              round(part["centroid"][1] + win["y0"], 3)]}
                for part in assigned[name]],
            "mask": mask,
            "label": seed["label"],
        }

    return {
        "window": dict(win),
        "seal_radius": FIGURE_SEAL_RADIUS,
        "backdrop_threshold": SIL.T_BACKDROP,
        "texture_radius": TEXTURE_RADIUS,
        "texture_threshold": TEXTURE_THRESHOLD,
        "foreground_classes": {
            "bright_px": int(bright.sum()),
            "textured_dark_px": int((textured & ~bright).sum()),
            "note": ("the textured-dark class is what recovers the "
                     "unlit lower garment, which is painted darker "
                     "than the backdrop and is invisible to any "
                     "brightness threshold"),
        },
        "figures": figures,
        "labels": labels,
        "foreground": foreground,
        "unassigned_parts": [
            {**part,
             "bbox": {k: v + (win["x0"] if k[0] == "x" else win["y0"])
                      for k, v in part["bbox"].items()},
             "centroid": [round(part["centroid"][0] + win["x0"], 3),
                          round(part["centroid"][1] + win["y0"], 3)]}
            for part in unassigned],
    }


# ---------------------------------------------------------------------
# Crop rectangles
# ---------------------------------------------------------------------


def figure_crops(layout: dict) -> dict:
    """Full-figure crop rectangles. DERIVED — these are mine.

    The four turnaround figures share one camera: measured, their head
    tops agree to within a few pixels and so do their feet. A crop that
    used each figure's own vertical extent would silently rescale the
    character between views, which is exactly the error a multi-view
    generator cannot recover from. So all four crops use ONE common
    vertical span — the union of the four measured extents, padded —
    and their own horizontal extent, padded.

    Horizontal overlap between neighbouring crops is expected and is
    not an error: the profile figure's tail sweeps back across the
    front figure's column. The alpha channel, not the rectangle, is
    what removes a neighbour.
    """
    extents = {name: fig["extent"] for name, fig in
               layout["figures"].items()}
    y0 = min(e["y0"] for e in extents.values()) - FIGURE_PAD
    y1 = max(e["y1"] for e in extents.values()) + 1 + FIGURE_PAD
    sheet_w, sheet_h = VIEWREG.SHEET_SIZE
    y0 = max(0, y0)
    y1 = min(sheet_h, y1)

    out = {}
    for name in FIGURE_ORDER:
        extent = extents[name]
        x0 = max(0, extent["x0"] - FIGURE_PAD)
        x1 = min(sheet_w, extent["x1"] + 1 + FIGURE_PAD)
        out[f"figure_{name}"] = {
            "crop": crop(x0, y0, x1, y1),
            "derived": True,
            "method": (
                "measured: the figure's own 4-connected extent in the "
                "turnaround search window (channel_max > "
                f"{SIL.T_BACKDROP} sealed at r={FIGURE_SEAL_RADIUS} px "
                "and hole-filled, plus the detached feet attached by "
                "position), padded by "
                f"{FIGURE_PAD} px horizontally. The VERTICAL span is "
                "COMMON to all four turnaround crops — the union of "
                "their four measured extents, padded by "
                f"{FIGURE_PAD} px — so the character keeps one scale "
                "and one vertical registration across the views."),
            "measured_extent": dict(extent),
            "figure": name,
        }
    return out


def back_head_crop(layout: dict, rgb: np.ndarray) -> dict:
    """The head crop of turnaround figure 3. DERIVED — this is mine.

    `views.NOT_USED["turnaround_back"]` excluded this figure from
    AF-RC1G because it carries no facial landmark. That is a statement
    about landmark measurement. For multi-view SHAPE conditioning the
    back view is the one that stops a generator inventing a back, so it
    is derived here.

    METHOD. The head extent is measured with the AF-RC1G recipe
    (`_head_body`), which finds the head POSITIVELY as the largest
    purple region rather than by subtracting detected jewelry, over a
    generous window spanning figure 3's own column. The crop is then
    the SHEET_FRONT crop's rectangle — 170x182 at y=[118,300) —
    translated so it is centred on that measured extent.

    WHY BORROW SHEET_FRONT'S RECTANGLE. Figure 1 and figure 3 are the
    same figure from opposite sides at the same camera distance; the
    check below asserts that from the measurement rather than assuming
    it. Reusing its size and its deliberately open-at-the-neck bottom
    edge makes the back view directly comparable with the frozen
    turnaround head views instead of introducing a fifth framing. The
    frozen crops do NOT share one margin rule — measured, their head
    margins are L26/R18, L41/R23, L46/R55, L61/R88 — so no single rule
    could have been inferred from them, and this module does not
    pretend one was.
    """
    figure = layout["figures"]["back"]
    seed = figure["seed_bbox"]
    front_box = VIEWREG.view_crop(ViewId.SHEET_FRONT)
    window = (seed["x0"], seed["x1"] + 1, front_box["y0"], front_box["y1"])
    extent, evidence = _head_body(rgb, *window)

    front_head, _ = _head_body(
        rgb, front_box["x0"], front_box["x1"],
        front_box["y0"], front_box["y1"])
    back_w = extent["x1"] - extent["x0"] + 1
    front_w = front_head["x1"] - front_head["x0"] + 1
    if abs(back_w - front_w) > 0.15 * front_w:
        raise ReferencePackError(
            f"the back figure's head is {back_w} px wide and the front "
            f"figure's is {front_w} px; they are not the same camera "
            f"and SHEET_FRONT's rectangle must not be reused")

    centre = 0.5 * (extent["x0"] + extent["x1"] + 1)
    x0 = int(np.floor(centre - front_box["width"] / 2.0 + 0.5))
    x1 = x0 + front_box["width"]
    sheet_w, _sheet_h = VIEWREG.SHEET_SIZE
    if x0 < 0 or x1 > sheet_w:
        raise ReferencePackError(
            "the derived back head crop falls outside the sheet")
    evidence = {k: v for k, v in evidence.items() if k != "body"}
    return {
        "crop": crop(x0, front_box["y0"], x1, front_box["y1"]),
        "derived": True,
        "method": back_head_crop.__doc__.strip(),
        "measured_extent": dict(extent),
        "evidence": {
            **evidence,
            "search_window": {"x0": window[0], "x1": window[1],
                              "y0": window[2], "y1": window[3]},
            "front_head_width_px": int(front_w),
            "back_head_width_px": int(back_w),
            "inherited_rectangle": {
                "from": ViewId.SHEET_FRONT.value,
                "width": front_box["width"],
                "height": front_box["height"],
                "y0": front_box["y0"], "y1": front_box["y1"],
                "why": ("same size and the same deliberately "
                        "open-at-the-neck bottom edge, translated to "
                        "the measured back-head centre"),
            },
            "not_used_record": dict(VIEWREG.NOT_USED),
        },
        "figure": "back",
    }


def _head_body(rgb: np.ndarray, x0: int, x1: int, y0: int,
               y1: int) -> tuple:
    """The AF-RC1G head body inside a window. Read-only reuse.

    Steps 1-5 of `rc1g.silhouettes.extract`, driven by that module's
    own constants (`T_BACKDROP`, `R_SEAL_FRACTION`, `R_RIM`) so the
    back view is measured the same way the four frozen views were. It
    is reimplemented here only because `extract` addresses views
    through the frozen `ViewId` enum, which has no back member, and
    `factory/rc1g/` is forbidden to this lane.
    """
    sub = rgb[y0:y1, x0:x1]
    cmax = SIL.channel_max(sub)
    foreground = cmax > SIL.T_BACKDROP
    blob = largest_component(foreground)
    skin = foreground & SIL.skin_mask(sub)
    if not skin.any():
        raise ReferencePackError(
            "no skin-coloured region in the head window; the material "
            "assumption does not hold and must not be thresholded past")
    seal = max(2.0, float(round(SIL.R_SEAL_FRACTION * (x1 - x0))))
    bridged = closing(skin, seal) & blob
    core = fill_holes(largest_component(bridged))
    body = fill_holes(largest_component(
        dilate(core, SIL.R_RIM) & blob))
    box = bbox(body)
    extent = {"x0": box["x0"] + x0, "x1": box["x1"] + x0,
              "y0": box["y0"] + y0, "y1": box["y1"] + y0}
    evidence = {
        "recipe": "rc1g.silhouettes.extract steps 1-5, read-only reuse",
        "t_backdrop": SIL.T_BACKDROP,
        "r_seal": seal,
        "r_rim": SIL.R_RIM,
        "body_area_px": int(body.sum()),
        "silhouettes_version": SIL.SILHOUETTES_VERSION,
    }
    return extent, (evidence | {"body": body})


# ---------------------------------------------------------------------
# Alpha
# ---------------------------------------------------------------------

#: How stable a derived FIGURE cut must be under the AF-RC1G backdrop
#: ambiguity band (0.10 .. 0.16) before it is offered as alpha. A cut
#: that moves under a threshold the Lead already recorded as ambiguous
#: is not a measurement of the subject, it is a measurement of the
#: threshold. Chosen after measuring: with the textured-dark class in
#: place the four figure views score 0.9996 or better at both bounds
#: and 0.970 or better under a 2x swing in `TEXTURE_THRESHOLD`, so
#: 0.95 is a floor with a real margin under it, not a fitted number.
ALPHA_STABILITY_MIN_IOU = 0.95


def frozen_head_alpha(view: ViewId, mask_root=None) -> tuple:
    """Alpha for a frozen head view: the COMMITTED AF-RC1G subject mask.

    Not recomputed. The committed masks are hash-bound evidence that
    has already been through clean-room QA, and a fresh extraction that
    silently disagreed with them would be the worst of both worlds.
    Interior holes are re-filled — a hoop crossing the cheek is carved
    out of `subject` as an occluder, and a hole in the middle of the
    face is not something a generator should be shown — but the
    boundary is never regrown, so the alpha can only ever be
    conservative.
    """
    view = ViewId(view)
    loaded = SIL.load_masks(view, root=mask_root)
    subject = loaded["masks"][MaskKind.SUBJECT.value]
    alpha = fill_holes(subject)
    evidence = {
        "source": "factory/rc1g/data/reference_masks (committed)",
        "mask_kind": MaskKind.SUBJECT.value,
        "mask_sha256": SIL.mask_digest(view, MaskKind.SUBJECT,
                                       root=mask_root),
        "mask_schema_version": loaded["sidecar"].get(
            "mask_schema_version"),
        "silhouettes_version": loaded["sidecar"].get(
            "silhouettes_version"),
        "subject_px": int(subject.sum()),
        "alpha_px": int(alpha.sum()),
        "interior_holes_refilled_px": int(alpha.sum() - subject.sum()),
        "uncertain_px_left_out": int(
            loaded["masks"][MaskKind.UNCERTAIN.value].sum()),
        "note": ("AF-RC1G carves an UNCERTAIN band out of the subject "
                 "at occluder contacts, at the backdrop-threshold "
                 "ambiguity and along the head/neck cut. Those pixels "
                 "are NOT added back, so this alpha is a subset of the "
                 "head, never a superset. The head/neck cut is applied, "
                 "so this is a head, not a head and shoulders."),
        "green_trap": ("no hue threshold is involved anywhere in this "
                       "mask; AF-RC1G finds the head positively as the "
                       "largest purple region and the eyes, gems, "
                       "pendant and smoke are never separated by "
                       "colour"),
    }
    return alpha, True, evidence


def _boundary(mask: np.ndarray) -> np.ndarray:
    """The mask's own outermost ring of pixels."""
    array = np.asarray(mask, dtype=bool)
    inner = erode(array, 1.0)
    return array & ~inner


def _stability(sub: np.ndarray, cut, nominal: np.ndarray, *,
               low_cut_is_clipped: bool) -> dict:
    """How much a cut moves across the recorded backdrop ambiguity band.

    `iou_at_t_hi` is the honest one: raising the threshold can only
    shrink the subject and nothing bounds how far, so it measures
    whether the boundary is real. `iou_at_t_lo` is reported too but is
    OPTIMISTIC BY CONSTRUCTION for the figure views — the low cut is
    clipped to the same component window as the nominal cut, so it
    cannot grow past it, and it therefore measures interior stability
    rather than boundary stability. `boundary_ambiguous_fraction` is
    the unbiased boundary number: the share of the subject's own
    outline that sits inside the band AF-RC1G already recorded as
    ambiguous.
    """
    cmax = SIL.channel_max(sub)
    low = cut(SIL.T_BACKDROP_LO)
    high = cut(SIL.T_BACKDROP_HI)
    edge = _boundary(nominal)
    ambiguous = (cmax > SIL.T_BACKDROP_LO) & (cmax <= SIL.T_BACKDROP_HI)
    edge_px = int(edge.sum())
    return {
        "t_backdrop": SIL.T_BACKDROP,
        "t_backdrop_lo": SIL.T_BACKDROP_LO,
        "t_backdrop_hi": SIL.T_BACKDROP_HI,
        "iou_at_t_lo": round(float(iou(nominal, low)), 6),
        "iou_at_t_hi": round(float(iou(nominal, high)), 6),
        "px_at_t_lo": int(low.sum()),
        "px_at_t_hi": int(high.sum()),
        "boundary_px": edge_px,
        "boundary_ambiguous_fraction": round(
            float((edge & ambiguous).sum()) / edge_px, 6) if edge_px
        else None,
        "iou_at_t_lo_is_optimistic": bool(low_cut_is_clipped),
    }


def derived_alpha(rgb: np.ndarray, box: dict, *, keep: np.ndarray | None,
                  reject: np.ndarray | None = None,
                  seal: float) -> tuple:
    """Cut a full figure out of a derived crop, and say whether it worked.

    `keep` is the sheet-sized mask of the pixels this view is allowed
    to claim (a figure's own component plus its attached parts), so a
    neighbouring figure can never be sealed into the subject. `reject`
    is the sheet-sized foreground of everything else, checked for
    afterwards so a leak is DETECTED rather than assumed away.

    Nothing here looks at hue.
    """
    sub = rgb[box["y0"]:box["y1"], box["x0"]:box["x1"]]
    window = None
    if keep is not None:
        window = keep[box["y0"]:box["y1"], box["x0"]:box["x1"]]
    cmax = SIL.channel_max(sub)
    textured = local_std(cmax, TEXTURE_RADIUS) > TEXTURE_THRESHOLD

    def cut(threshold: float) -> np.ndarray:
        foreground = (cmax > threshold) | textured
        if window is not None:
            foreground = foreground & window
        return fill_holes(closing(foreground, seal))

    nominal = cut(SIL.T_BACKDROP)
    if not nominal.any():
        return (np.zeros(sub.shape[:2], dtype=bool), False,
                {"failures": ["the cut produced an empty subject"]})

    labels, sizes = label_components(nominal)
    components = int((sizes[1:] > 0).sum())
    leak = 0
    if reject is not None:
        leak = int((reject[box["y0"]:box["y1"],
                           box["x0"]:box["x1"]] & nominal).sum())

    def texture_cut(factor: float) -> np.ndarray:
        foreground = ((cmax > SIL.T_BACKDROP)
                      | (local_std(cmax, TEXTURE_RADIUS)
                         > TEXTURE_THRESHOLD * factor))
        if window is not None:
            foreground = foreground & window
        return fill_holes(closing(foreground, seal))

    stability = _stability(sub, cut, nominal,
                           low_cut_is_clipped=window is not None)
    stability["texture_threshold"] = TEXTURE_THRESHOLD
    stability["texture_radius"] = TEXTURE_RADIUS
    stability["iou_at_half_texture_threshold"] = round(
        float(iou(nominal, texture_cut(0.5))), 6)
    stability["iou_at_double_texture_threshold"] = round(
        float(iou(nominal, texture_cut(2.0))), 6)
    failures = _stability_failures(stability)
    for key in ("iou_at_half_texture_threshold",
                "iou_at_double_texture_threshold"):
        if stability[key] < ALPHA_STABILITY_MIN_IOU:
            failures.append(
                f"the cut moves when the texture threshold is halved "
                f"or doubled: {key} = {stability[key]:.4f} against a "
                f"floor of {ALPHA_STABILITY_MIN_IOU}")
    #: NOT a failure: the figures' feet are separated from the body by
    #: a trouser hem the sheet paints darker than the backdrop, so a
    #: correct subject arrives as several components. Every one of them
    #: was attached to this figure by `derive_layout` and is inside
    #: `keep`; what would be wrong is a component that is NOT the
    #: character, and that is what `foreign_foreground_px` measures.
    if window is not None:
        dropped = int((window & ~nominal).sum())
        if dropped > 0.001 * int(window.sum()):
            failures.append(
                f"{dropped} px of this figure's own measured extent "
                f"fell outside the emitted subject")
    if leak:
        failures.append(
            f"{leak} px of another figure's foreground fell inside the "
            f"subject")

    evidence = {
        "recipe": (f"(channel_max > {SIL.T_BACKDROP}) OR (local_std "
                   f"over a {2 * TEXTURE_RADIUS + 1}x"
                   f"{2 * TEXTURE_RADIUS + 1} window > "
                   f"{TEXTURE_THRESHOLD}), restricted to this view's "
                   f"own measured figure, closed at r={seal} px and "
                   f"hole-filled; brightness, texture and position "
                   f"only, never hue"),
        **stability,
        "stability_floor": ALPHA_STABILITY_MIN_IOU,
        "components": components,
        "components_note": (
            "more than one component would not by itself be a fault — "
            "every component in this cut is inside the figure "
            "derive_layout measured, and under a brightness-only "
            "foreground the trouser hem detaches the feet. What would "
            "be a fault is a component that is NOT the character, and "
            "that is what foreign_foreground_px measures."),
        "largest_component_px": int(sizes[1:].max()) if components else 0,
        "subject_px": int(nominal.sum()),
        "crop_px": int(nominal.size),
        "foreign_foreground_px": leak,
        "failures": failures,
    }
    return nominal, not failures, evidence


def _stability_failures(stability: dict, floors: dict | None = None) -> list:
    floors = floors or {"iou_at_t_lo": ALPHA_STABILITY_MIN_IOU,
                        "iou_at_t_hi": ALPHA_STABILITY_MIN_IOU}
    out = []
    for key, threshold in (("iou_at_t_lo", SIL.T_BACKDROP_LO),
                           ("iou_at_t_hi", SIL.T_BACKDROP_HI)):
        if stability[key] < floors[key]:
            out.append(
                f"the cut moves under the AF-RC1G backdrop ambiguity "
                f"band: IoU {stability[key]:.4f} at t={threshold} "
                f"against a floor of {floors[key]}")
    return out


def head_stability_calibration(rgb: np.ndarray, *, mask_root=None) -> dict:
    """What "stable enough" MEANS for a head cut, measured not asserted.

    A single hand-picked IoU floor would be an authored number
    pretending to be a measurement. So the floor is derived from the
    four head crops the Avatar Lead has already accepted: this runs the
    same recipe over each of them and takes the WEAKEST result as the
    bar. The rule is then a statement anyone can check —

        a derived head cut is offered as alpha only if it is at least
        as stable as the least stable head crop AF-RC1G already
        accepted

    — and it can never quietly drift, because if AF-RC1G's own views
    become less stable the bar moves with them.

    The table also carries `iou_against_committed_subject`, which is
    the honest cross-check on this module: the recipe reimplemented
    here has to land on the committed mask, and if it stopped doing so
    the number would say so instead of the back view silently being
    measured a different way from the other four.
    """
    rows = {}
    for name in sorted(FROZEN_HEAD_VIEWS):
        view = FROZEN_HEAD_VIEWS[name]
        box = VIEWREG.view_crop(view)
        alpha, _ok, evidence = derived_head_alpha(rgb, box,
                                                  calibration=None)
        loaded = SIL.load_masks(view, root=mask_root)
        committed = loaded["masks"][MaskKind.SUBJECT.value]
        rows[name] = {
            "iou_at_t_lo": evidence["iou_at_t_lo"],
            "iou_at_t_hi": evidence["iou_at_t_hi"],
            "boundary_ambiguous_fraction": evidence[
                "boundary_ambiguous_fraction"],
            "neck_cut_row": evidence["neck_cut"]["row"],
            "neck_cut_confidence": evidence["neck_cut"]["confidence"],
            "iou_against_committed_subject": round(
                float(iou(alpha, committed)), 6),
        }
    floors = {
        "iou_at_t_lo": min(r["iou_at_t_lo"] for r in rows.values()),
        "iou_at_t_hi": min(r["iou_at_t_hi"] for r in rows.values()),
    }
    return {
        "rule": ("a derived head cut is accepted only if it is at "
                 "least as stable, under the AF-RC1G backdrop "
                 "ambiguity band, as the least stable of the four head "
                 "crops AF-RC1G already accepted"),
        "measured_on": sorted(FROZEN_HEAD_VIEWS),
        "views": rows,
        "floors": floors,
        "why_not_a_constant": (
            "the figure views clear 0.95 with room to spare, but the "
            "head recipe does not: applied to the Lead's own accepted "
            "crops it scores as low as "
            f"{floors['iou_at_t_hi']:.4f} at t={SIL.T_BACKDROP_HI}, "
            "because raising the backdrop threshold moves the measured "
            "head/neck cut row as well as the boundary. A 0.95 floor "
            "would have rejected three of the four views this project "
            "is already built on, which would make the floor wrong, "
            "not the views."),
    }


def derived_head_alpha(rgb: np.ndarray, box: dict, *,
                       calibration: dict | None = None) -> tuple:
    """Cut a HEAD out of a derived head crop, the AF-RC1G way.

    The frozen head views get the committed AF-RC1G subject mask. The
    derived back head view cannot: `rc1g.silhouettes.extract` addresses
    views through the frozen `ViewId` enum, which has no back member,
    and `factory/rc1g/` is forbidden to this lane. So the same recipe
    runs here over the derived crop — the head found POSITIVELY as the
    largest purple region, the rim light regrown, and the head/neck cut
    measured by `rc1g.silhouettes.neck_cut`, which is called directly
    rather than reimplemented.

    The result is a head, not a head and shoulders, so the back view
    is framed the same way as the four frozen ones.
    """
    sub = rgb[box["y0"]:box["y1"], box["x0"]:box["x1"]]
    seal = max(2.0, float(round(SIL.R_SEAL_FRACTION * box["width"])))

    def cut(threshold: float) -> np.ndarray:
        cmax = SIL.channel_max(sub)
        foreground = cmax > threshold
        blob = largest_component(foreground)
        skin = foreground & SIL.skin_mask(sub)
        if not skin.any():
            return np.zeros(sub.shape[:2], dtype=bool)
        bridged = closing(skin, seal) & blob
        core = fill_holes(largest_component(bridged))
        body = fill_holes(largest_component(dilate(core, SIL.R_RIM)
                                            & blob))
        outline = fill_holes(blob)
        rows = np.arange(body.shape[0])[:, None] * np.ones(
            (1, body.shape[1]), dtype=int)
        try:
            cut_record = SIL.neck_cut(body, outline)
        except SIL.SilhouetteExtractionError:
            return body
        return body & (rows <= cut_record["row"])

    nominal = cut(SIL.T_BACKDROP)
    if not nominal.any():
        return (np.zeros(sub.shape[:2], dtype=bool), False,
                {"failures": ["the head cut produced an empty subject"]})

    cmax = SIL.channel_max(sub)
    foreground = cmax > SIL.T_BACKDROP
    blob = largest_component(foreground)
    skin = foreground & SIL.skin_mask(sub)
    bridged = closing(skin, seal) & blob
    core = fill_holes(largest_component(bridged))
    body = fill_holes(largest_component(dilate(core, SIL.R_RIM) & blob))
    neck = SIL.neck_cut(body, fill_holes(blob))

    labels, sizes = label_components(nominal)
    components = int((sizes[1:] > 0).sum())
    stability = _stability(sub, cut, nominal, low_cut_is_clipped=False)
    floors = calibration["floors"] if calibration else None
    failures = (_stability_failures(stability, floors)
                if calibration else [])
    if components != 1:
        failures.append(
            f"the head cut is {components} separate components")

    evidence = {
        "recipe": ("rc1g.silhouettes.extract steps 1-6 applied to a "
                   "derived crop, using that module's own constants "
                   "and its own neck_cut; the head is found POSITIVELY "
                   "as the largest purple region, never by "
                   "subtracting detected jewelry and never by hue"),
        "r_seal": seal,
        "r_rim": SIL.R_RIM,
        "silhouettes_version": SIL.SILHOUETTES_VERSION,
        **stability,
        "stability_floors": floors,
        "stability_floors_source": (
            "head_stability_calibration, recorded once at the top of "
            "this pack under head_stability_calibration"),
        "components": components,
        "subject_px": int(nominal.sum()),
        "crop_px": int(nominal.size),
        "neck_cut": neck,
        "failures": failures,
    }
    return nominal, not failures, evidence


# ---------------------------------------------------------------------
# RGBA output
# ---------------------------------------------------------------------

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    return (struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))


def write_rgba_png(path, rgb: np.ndarray, alpha: np.ndarray) -> Path:
    """Write an 8-bit RGBA PNG deterministically.

    `rc1.pngio.write_png` is frozen at greyscale and RGB, and
    `factory/rc1/` is forbidden to this lane, so the RGBA case lives
    here. Same conventions as the frozen writer — filter type 0 on
    every scanline and `WRITE_COMPRESS_LEVEL` imported from it, not
    re-guessed — so a written file's own SHA-256 stays usable evidence.
    """
    colour = np.asarray(rgb, dtype=np.uint8)
    if colour.ndim != 3 or colour.shape[2] != 3:
        raise ReferencePackError(
            f"write_rgba_png takes (H, W, 3) colour; got {colour.shape}")
    mask = np.asarray(alpha)
    if mask.shape != colour.shape[:2]:
        raise ReferencePackError(
            f"alpha is {mask.shape}, colour is {colour.shape[:2]}")
    if mask.dtype == np.bool_:
        mask = np.where(mask, np.uint8(255), np.uint8(0))
    mask = mask.astype(np.uint8)

    height, width = colour.shape[:2]
    rgba = np.concatenate([colour, mask[:, :, None]], axis=2)
    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    rows = np.zeros((height, width * 4 + 1), dtype=np.uint8)
    rows[:, 1:] = rgba.reshape(height, width * 4)
    body = zlib.compress(rows.tobytes(), WRITE_COMPRESS_LEVEL)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_PNG_SIGNATURE + _png_chunk(b"IHDR", header)
                     + _png_chunk(b"IDAT", body)
                     + _png_chunk(b"IEND", b""))
    return path


# ---------------------------------------------------------------------
# The pack
# ---------------------------------------------------------------------


def _lane_a_contracts():
    """Lane A's contracts, if they have landed. Lazy and optional.

    This lane owns exactly one file inside `factory/generation/` and
    must reach done whether or not the rest of the package exists, so
    the import is inside the function and its absence is recorded as a
    fact rather than raised.
    """
    try:                                        # pragma: no cover
        from factory.generation import contracts  # noqa: PLC0415
    except Exception:
        return None
    return getattr(contracts, "GENERATION_CONTRACT_VERSION", None) \
        or getattr(contracts, "CONTRACT_VERSION", None) or "present"


def view_records(rgb: np.ndarray, layout: dict) -> dict:
    """Every view's crop rectangle, provenance and derivation status."""
    records: dict = {}
    for name, view in FROZEN_HEAD_VIEWS.items():
        entry = VIEWREG.VIEWS[view]
        records[name] = {
            "crop": dict(entry["crop"]),
            "derived": False,
            "frozen_from": (f"factory.rc1g.views.VIEWS"
                            f"[ViewId.{view.name}]['crop']"),
            "view_registry_version": VIEWREG.VIEW_REGISTRY_VERSION,
            "rc1g_view_id": view.value,
            "what": entry["what"],
            "shows_both_sides": entry["shows_both_sides"],
            "occluders": list(entry["occluders"]),
            "family": "head",
        }
    back = back_head_crop(layout, rgb)
    back["evidence"].pop("body", None)
    records["sheet_back"] = {
        "crop": back["crop"],
        "derived": True,
        "method": back["method"],
        "measured_extent": back["measured_extent"],
        "evidence": back["evidence"],
        "rc1g_view_id": None,
        "what": ("turnaround figure 3, the BACK view. Carries no "
                 "facial landmark, which is why AF-RC1G excluded it; "
                 "it carries the cranial and ear silhouette from "
                 "behind, which is why multi-view shape conditioning "
                 "wants it."),
        "shows_both_sides": True,
        "occluders": ["gold ear hoops on both ears", "gold collar"],
        "family": "head",
    }
    for name, record in figure_crops(layout).items():
        figure = layout["figures"][record["figure"]]
        records[name] = {
            "crop": record["crop"],
            "derived": True,
            "method": record["method"],
            "measured_extent": record["measured_extent"],
            "evidence": {
                "seed_bbox": figure["seed_bbox"],
                "seed_area_px": figure["seed_area"],
                "attached_parts": [
                    {k: v for k, v in part.items() if k != "label"}
                    for part in figure["parts"]],
                "seal_radius": FIGURE_SEAL_RADIUS,
                "pad_px": FIGURE_PAD,
            },
            "rc1g_view_id": None,
            "what": (f"turnaround figure, {record['figure']}, "
                     f"full figure from crown to feet"),
            "shows_both_sides": record["figure"] in ("front", "back"),
            "occluders": ["garment", "gold jewelry", "collar"],
            "family": "figure",
            "figure": record["figure"],
        }
    return records


def build_pack(out_dir, *, repo_root=None, manifest_path=None,
               registry_path=None, mask_root=None,
               campaign: str = CAMPAIGN) -> dict:
    """Build the whole pack: the view PNGs and `reference_pack.json`.

    Deterministic: identical inputs produce byte-identical outputs, so
    the pack's own hashes are usable evidence. Nothing is timestamped.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    opened = open_reference(repo_root=repo_root,
                            manifest_path=manifest_path,
                            registry_path=registry_path,
                            campaign=campaign)
    rgb = sheet_rgb(opened)
    sheet_u8 = np.rint(rgb * 255.0).astype(np.uint8)
    layout = derive_layout(rgb)
    records = view_records(rgb, layout)
    calibration = head_stability_calibration(rgb, mask_root=mask_root)

    sheet_w, sheet_h = VIEWREG.SHEET_SIZE
    figure_masks = {name: layout["figures"][name]["mask"]
                    for name in FIGURE_ORDER}
    win = layout["window"]
    full: dict = {}
    for name, mask in figure_masks.items():
        sheet_mask = np.zeros((sheet_h, sheet_w), dtype=bool)
        sheet_mask[win["y0"]:win["y1"], win["x0"]:win["x1"]] = mask
        full[name] = sheet_mask
    all_foreground = np.zeros((sheet_h, sheet_w), dtype=bool)
    all_foreground[win["y0"]:win["y1"], win["x0"]:win["x1"]] = \
        layout["foreground"]

    views_out = []
    for name in PACK_VIEW_ORDER:
        record = records[name]
        box = record["crop"]
        if not (0 <= box["x0"] < box["x1"] <= sheet_w
                and 0 <= box["y0"] < box["y1"] <= sheet_h):
            raise ReferencePackError(
                f"{name}: crop {box} does not lie inside the "
                f"{sheet_w}x{sheet_h} sheet")
        colour = sheet_u8[box["y0"]:box["y1"], box["x0"]:box["x1"], :3]

        if name in FROZEN_HEAD_VIEWS:
            alpha, ok, evidence = frozen_head_alpha(
                FROZEN_HEAD_VIEWS[name], mask_root=mask_root)
        elif name == "sheet_back":
            alpha, ok, evidence = derived_head_alpha(
                rgb, box, calibration=calibration)
        else:
            figure = record["figure"]
            alpha, ok, evidence = derived_alpha(
                rgb, box, keep=full[figure],
                reject=all_foreground & ~full[figure],
                seal=FIGURE_SEAL_RADIUS)

        if alpha.shape != colour.shape[:2]:
            raise ReferencePackError(
                f"{name}: alpha is {alpha.shape}, crop is "
                f"{colour.shape[:2]}")
        emitted = alpha if ok else np.ones(colour.shape[:2], dtype=bool)

        raw_path = out_dir / f"{name}.png"
        rgba_path = out_dir / f"{name}_rgba.png"
        write_png(raw_path, colour)
        write_rgba_png(rgba_path, colour, emitted)

        views_out.append({
            "view": name,
            "family": record["family"],
            "what": record["what"],
            "shows_both_sides": record["shows_both_sides"],
            "occluders": record["occluders"],
            "crop": box,
            "derived": record["derived"],
            "frozen_from": record.get("frozen_from"),
            "rc1g_view_id": record.get("rc1g_view_id"),
            "method": record.get("method"),
            "measured_extent": record.get("measured_extent"),
            "derivation_evidence": record.get("evidence"),
            "view_registry_version": record.get("view_registry_version"),
            "alpha_cut": bool(ok),
            "alpha_cut_reason": (
                "the subject was separated defensibly" if ok else
                "; ".join(evidence.get("failures")
                          or [evidence.get("reason", "unknown")])),
            "alpha_evidence": {k: v for k, v in evidence.items()
                               if k != "body"},
            "alpha_coverage": round(
                float(emitted.sum()) / float(emitted.size), 6),
            "outputs": {
                "raw": {"path": raw_path.name,
                        "sha256": file_digest(raw_path),
                        "bytes": raw_path.stat().st_size,
                        "size": [box["width"], box["height"]],
                        "channels": 3},
                "rgba": {"path": rgba_path.name,
                         "sha256": file_digest(rgba_path),
                         "bytes": rgba_path.stat().st_size,
                         "size": [box["width"], box["height"]],
                         "channels": 4},
            },
        })

    figure_boxes = [v["crop"] for v in views_out
                    if v["family"] == "figure"]
    if len({(b["y0"], b["y1"]) for b in figure_boxes}) != 1:
        raise ReferencePackError(
            "the full-figure crops do not share one vertical span; "
            "the character would be at a different scale in each view")
    common_frame = {
        "applies_to": list(FIGURE_VIEWS),
        "y0": figure_boxes[0]["y0"],
        "y1": figure_boxes[0]["y1"],
        "x0": min(b["x0"] for b in figure_boxes),
        "x1": max(b["x1"] for b in figure_boxes),
        "note": ("the four full-figure crops already share one "
                 "vertical span, so the character is at one scale and "
                 "one vertical registration across them. This is the "
                 "smallest rectangle that contains all four, offered "
                 "so a consumer can pad them onto ONE canvas exactly. "
                 "This module does not pad them itself: resizing and "
                 "canvas policy belong to whatever consumes the pack, "
                 "and a silently letterboxed image must not be handed "
                 "on as if it were the reference crop."),
    }

    #: the complete set of source images this pack actually read a
    #: pixel from. Every view is a crop of the one PRIMARY concept
    #: sheet; there is no other source, and the proof below is a set
    #: comparison rather than an assertion.
    source_hashes = {opened["sheet_entry"]["sha256"]}

    excluded_proof = []
    for entry in opened["excluded"]:
        path = opened["reference_root"] / entry["path"]
        excluded_proof.append({
            "path": entry["path"],
            "sha256": entry["sha256"],
            "declared_bytes": entry["bytes"],
            "on_disk_sha256": file_digest(path) if path.exists() else None,
            "classification": entry["classification"],
            "exclusion_reason": entry["exclusion_reason"],
            "appears_in_design_targets": any(
                t["sha256"] == entry["sha256"]
                for t in opened["targets"]),
            "appears_as_any_view_source": entry["sha256"] in source_hashes,
        })
    if any(item["appears_in_design_targets"]
           or item["appears_as_any_view_source"]
           for item in excluded_proof):
        raise ReferencePackError(
            "an EXCLUDED_FROM_DESIGN_TARGET entry reached the pack")
    if not any(item["sha256"] == EXCLUDED_SHA256
               for item in excluded_proof):
        raise ReferencePackError(
            f"the tracked package no longer carries the excluded "
            f"image {EXCLUDED_SHA256[:8]}…; the proof this pack is "
            f"required to make cannot be made")

    pack = {
        "schema_version": REFERENCE_PACK_VERSION,
        "campaign": campaign,
        "sheet": {
            "path": opened["sheet_entry"]["path"],
            "reference_root": opened["reference_root_recorded"],
            "sha256": opened["sheet_entry"]["sha256"],
            "bytes": opened["sheet_entry"]["bytes"],
            "size": [opened["sheet_entry"]["width"],
                     opened["sheet_entry"]["height"]],
            "classification": opened["sheet_entry"]["classification"],
            "role": opened["sheet_entry"]["role"],
            "verified": ("re-hashed from disk at build time and "
                         "matched against BOTH the tracked manifest "
                         "and the frozen AF-RC1G view registry"),
        },
        "reference_gate": {
            "door": ("factory.rc1.reference.build_package_from_manifest"
                     " -> design_target_views"),
            "package_digest": REF.package_digest(opened["package"]),
            "record_paths": list(RECORD_PATHS),
            "design_target_count": len(opened["targets"]),
            "design_target_hashes": sorted(
                t["sha256"] for t in opened["targets"]),
            "view_source_hashes": sorted(source_hashes),
            "note": ("no other path to a reference pixel exists in "
                     "this module: assets/ is never globbed and "
                     "MANIFEST.json is never read directly"),
        },
        "rights_block_verbatim": list(RIGHTS_BLOCK),
        "rights": dict(opened["rights"]),
        "rights_note": (
            "TWO SEPARATE GATES. Authorisation to run a generator on "
            "our own source art says nothing about whether the "
            "produced character may be sold. A high similarity score "
            "never overrides the originality constraint."),
        "excluded_views_proven_absent": excluded_proof,
        "head_stability_calibration": calibration,
        "layout": {
            "search_window": layout["window"],
            "backdrop_threshold": layout["backdrop_threshold"],
            "seal_radius": layout["seal_radius"],
            "texture_radius": layout["texture_radius"],
            "texture_threshold": layout["texture_threshold"],
            "foreground_classes": layout["foreground_classes"],
            "figures": {
                name: {
                    "seed_bbox": layout["figures"][name]["seed_bbox"],
                    "extent": layout["figures"][name]["extent"],
                    "seed_area_px": layout["figures"][name]["seed_area"],
                    "attached_parts": [
                        {k: v for k, v in part.items() if k != "label"}
                        for part in layout["figures"][name]["parts"]],
                }
                for name in FIGURE_ORDER},
            "unassigned_parts": [
                {k: v for k, v in part.items() if k != "label"}
                for part in layout["unassigned_parts"]],
        },
        "common_frame": common_frame,
        "crop_provenance": {
            "frozen": sorted(FROZEN_HEAD_VIEWS),
            "derived": sorted(list(DERIVED_HEAD_VIEWS) +
                              list(FIGURE_VIEWS)),
            "frozen_source": ("factory.rc1g.views.VIEWS, inherited "
                              "byte-for-byte; this lane does not own "
                              "them and did not re-derive them"),
            "derived_owner": "afgen-reference-pack",
        },
        "alpha_policy": {
            "frozen_head_views": ("the COMMITTED AF-RC1G subject mask, "
                                  "interior holes refilled, boundary "
                                  "never regrown"),
            "derived_figure_views": (
                "brightness above the AF-RC1G backdrop threshold OR "
                "local texture above a measured flatness bound, "
                "restricted to the view's own measured figure, sealed "
                "and hole-filled; accepted only if it holds across the "
                "recorded ambiguity band and across a 2x swing in the "
                "texture bound"),
            "derived_head_views": (
                "the AF-RC1G head recipe, accepted only if it is at "
                "least as stable as the least stable head crop "
                "AF-RC1G already accepted; see "
                "head_stability_calibration"),
            "figure_stability_floor_iou": ALPHA_STABILITY_MIN_IOU,
            "head_stability_floors": calibration["floors"],
            "green_trap": ("the eyes, tiara gems, necklace pendant and "
                           "smoke are all saturated green and are NOT "
                           "separable by colour. No step in this "
                           "module thresholds hue; subjects are found "
                           "by brightness, component and position."),
            "on_failure": ("the RGBA is emitted fully opaque and "
                           "alpha_cut is false with the numbers behind "
                           "it. An unmarked bad cut is worse than a "
                           "missing one."),
        },
        "lane_a_contracts": _lane_a_contracts(),
        "views": views_out,
        "determinism": ("pure numpy and stdlib over fixed file bytes; "
                        "no timestamp, no randomness and no "
                        "iteration-order dependence, so two runs give "
                        "byte-identical outputs"),
    }
    pack["content_digest"] = digest(
        {k: v for k, v in pack.items() if k != "content_digest"})

    path = out_dir / "reference_pack.json"
    path.write_bytes(
        (json.dumps(pack, indent=2, sort_keys=True, ensure_ascii=False)
         + "\n").encode("utf-8"))
    return pack


def load_pack(path) -> dict:
    """Read a built pack back."""
    return json.loads(Path(path).read_text(encoding="utf-8"))
