"""AF-RC1G WAVE F / LANE D — an INDEPENDENT cranium control.

WHY THIS MODULE EXISTS

`data/feline/cranium.json` carries `levels` and `sections` for the
forehead, cranium and crown, and **no knob of its own**. The only
things that could move the braincase until now were
`width_scale` / `depth_scale` / `height_scale`, and those live in
`data/feline_head/common.json`, act on the WHOLE head in
`feline_head2.build_rows()`, and are owned by NO region. A cranium
worker reaching for `height_scale` would move every other region's
geometry at the same time, so every other regional lane would have to
be told about it. That is not a correction, it is a collision.

This module is the cranium's own knob. It moves the cranium's OWN
levels and nothing else, so a cranium correction and a muzzle, jaw,
ear or eye correction can be planned concurrently and combined by
file, exactly as `corrections.combine` already requires.

WHAT IT MOVES, IN ONE SENTENCE

The z of the three levels `cranium.json` owns — `forehead`, `cranium`,
`crown` — scaled affinely about the highest level it does NOT own, so
a positive fraction raises the crown away from the face and a negative
one lowers it onto the face.

    z' = z + fraction * (z - pivot_z)

WHY THAT FORM AND NOT `z *= (1 + fraction)`

Two reasons, and both are load-bearing.

1. **It is exactly the identity at `fraction = 0.0`.** `z + 0.0 * d`
   is `z` in IEEE-754 for every finite z, with no special case and no
   short-circuit to forget. The multiplicative form pivoted about a
   non-zero level would have to compute `(z - p) * 1.0 + p`, which is
   NOT guaranteed to return the same double it started from. A control
   that perturbs the champion at its identity value is not a control,
   so the arithmetic is chosen to make the guarantee structural rather
   than tested-and-hoped-for. `test_cranium_control.py` proves it
   against the champion's own geometry hash anyway.
2. **Scaling about z = 0 would move the head, not the braincase.** The
   origin is the neck-interface centroid, most of a head below the
   cranium. Scaling the cranium levels about it slides the whole
   braincase up the neck. Pivoting on the level immediately below the
   cranium's own block keeps the face where it is and changes only how
   much braincase sits above it — which is what
   `cranial_height_over_head_height` measures.

THE AXIS ISOLATION — MEASURED, AND NARROWER THAN IT FIRST LOOKS

The knob writes `levels` and never touches `sections`, and the first
draft of this module claimed that therefore every vertex's x and y
come out bit-identical. **That claim was wrong and the build refuted
it.** The head is finished by surgery — patches opened for the eyes,
the ears and the muzzle and rebuilt — and which vertices fall inside a
patch depends on where the rows sit. Moving the cranium levels changes
the VERTEX COUNT (10287 at the champion; 10321, 10285, 10253, 10251 at
other fractions) so an index-wise vertex comparison is not even
defined across fractions.

What survives a topology change is an EXTENT, and the extents were
measured across 19 variants spanning -0.20 to +0.20:

  - the assembled avatar's **x extent is bit-identical** at every
    fraction: [-0.447145, 0.447145]
  - the assembled avatar's **y extent is bit-identical** at every
    fraction: [-0.155148, 0.110437]
  - `factory.rc1.targets.observe` reports `rear_front_ratio`,
    `face_width_mm`, `jaw_width_mm`, `muzzle_width_mm`,
    `cheek_to_jaw_ratio` and `chin_projection_mm` **unchanged to
    +0.00000 relative at every fraction tested**

That last line is why this control may exist at all. **`rear_front_ratio`
is C / UNKNOWN and the question is Gary's**: `occiput.C` is occluded in
all four views, and the rearmost column of the profile subject mask is
the ear and its hoop stack, not the braincase. A cranium control that
could move front-to-back depth would move the very axis nobody has
ruled on. This one does not move it, and that is a measurement across
the whole bound, not an argument from the source.

WHAT IT DOES DISTURB, STATED PLAINLY

It is not free. `MEASURED_COUPLING` records the whole sweep. The short
version: on the NEGATIVE side — the direction this target actually
needs — every non-cranium quantity stays inside 0.62% out to -0.18. On
the POSITIVE side the ear patch re-carves and the coupling turns on
abruptly between +0.02 and +0.03, reaching -8.87% on
`ear_base_width_mm`. The coupling is neither symmetric nor continuous,
so `MAX_FRACTION` is justified against the negative side only and the
positive side carries an explicit caveat.

WHAT THIS CONTROL REFUSES TO BE

It is not a depth control and not a width control. `REFUSED_DIMENSIONS`
records each refusal with the evidence behind it, and
`refuse_dimension()` raises rather than obliging. `skull_width` is
UNKNOWN in all four views, and
`envelope_width_incl_ears_over_head_height` INCLUDES THE EARS, so it
is not a cranium width and may not stand in for one.

WHERE IT STOPS

This lane builds and tests the control. The `CORRECTION_BOUNDS` entry
it needs lives in `factory/rc1/corrections.py`, which belongs to a
concurrent lane, so the entry is EMITTED AS DATA by
`correction_bounds_entry()` and the Avatar Lead wires it at
integration. Nothing here promotes anything, nothing here approves a
head, and `feline-head-2.0.0` remains an unapproved work in progress.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from factory.rc1.contracts import (
    Basis,
    Confidence,
    RC1Error,
    Region,
    algorithm,
    digest,
    measurement,
)

CRANIUM_CONTROL_VERSION = "rc1-cranium-control-0.1.0"


class CraniumControlError(RC1Error):
    """A cranium control could not be planned, applied or measured."""


# ---------------------------------------------------------------------
# The control's identity
# ---------------------------------------------------------------------

#: The region file this knob owns. `data/feline/<REGION_FILE>.json`.
REGION_FILE = "cranium"

#: The knob's name. Deliberately NOT `cranial_height_over_head_height`:
#: a knob is not its target, and Wave E's whole failure was a knob
#: named after a quantity it did not move.
KNOB = "cranial_height"

#: The gate-eligible RC1G RATIO this knob exists to move. Keyed by the
#: ratio name, never by a LOW_CONFIDENCE millimetre.
TARGET = "cranial_height_over_head_height"

#: The levels `cranium.json` owns, top-of-head last.
CRANIUM_LEVELS = ("forehead", "cranium", "crown")

#: The level the scaling pivots on: the highest level the cranium does
#: NOT own. Declared here so that a reshuffle of `level_order` is a
#: loud failure in `pivot_level()` rather than a silent change of
#: meaning.
PIVOT_LEVEL = "brow"

#: The identity value. Exactly reproduces the champion.
IDENTITY_FRACTION = 0.0

#: A fraction below -1 would invert the braincase through its pivot;
#: at exactly -1 the three levels collapse onto the pivot and
#: `levels_ascend` fails in `feline_anatomy.validate()`. This is the
#: architectural limit of the parameterisation, NOT the correction
#: bound.
MIN_REPRESENTABLE_FRACTION = -1.0

#: The correction bound: the most one iteration may apply, as a
#: fraction of the cranium's own height above the pivot.
#:
#: 0.15 and not the 0.20 the eye and ear entries use, and the
#: difference is MEASURED rather than cautious. Across the sweep in
#: `MEASURED_COUPLING`, -0.15 leaves every non-cranium RC1 observed
#: target inside 0.41%, while -0.20 puts -1.63% into `ear_h_over_w` —
#: the one quantity Wave E proved is already about 4x outside its band
#: and which a concurrent lane owns. Buying 1.2x the step by
#: perturbing that particular number is a bad trade.
#:
#: At the measured sensitivity this bound moves the target about 4.5%
#: per iteration against a 15.1% requirement, so the first proposal
#: clamps and reports ARCHITECTURE_LIMIT and the band is reached in
#: three to four bounded steps with a regression check at each. That
#: is the shape a correction wave is supposed to have.
MAX_FRACTION = 0.15


# ---------------------------------------------------------------------
# What this control is NOT, recorded with the evidence
# ---------------------------------------------------------------------

#: Dimension -> why this control will not address it. Every entry is a
#: measurement result from the frozen RC1G target set, not an opinion.
REFUSED_DIMENSIONS: dict = {
    "rear_front_ratio": (
        "C / UNKNOWN. `occiput.C` is OCCLUDED in all four views, and "
        "the rearmost column of the profile subject mask is the EAR "
        "and its hoop stack, not the braincase. Braincase depth is "
        "not measured anywhere in the frozen target set, so a depth "
        "control would be driven by an invented number. The 25% "
        "architecture bound is KEPT and the question is Gary's."),
    "skull_width": (
        "UNKNOWN in all four views. The ear bases occlude the lateral "
        "cranium frontally and a profile shows no lateral extent at "
        "all. Nothing measures it, so nothing may move it."),
    "envelope_width_incl_ears_over_head_height": (
        "INCLUDES THE EARS. It is an envelope, not a cranium width, "
        "and it may not stand in for one: widening the braincase and "
        "widening the ears move it identically, so a correction "
        "driven by it could not tell which one it had changed."),
}


#: RC1 observed targets measured UNCHANGED to +0.00000 relative at
#: every one of the 19 fractions swept over [-0.20, +0.20]. This is
#: the evidence behind `REFUSED_DIMENSIONS["rear_front_ratio"]` being a
#: refusal this control can actually keep, rather than an intention.
#: `test_cranium_control.py` re-proves the depth one on a live build.
MEASURED_INVARIANTS = (
    "rear_front_ratio",
    "face_width_mm",
    "jaw_width_mm",
    "muzzle_width_mm",
    "cheek_to_jaw_ratio",
    "chin_projection_mm",
)

#: The knob's own effect on skull height is exactly linear and exactly
#: predictable: raising the cranium levels by `fraction` about the
#: pivot multiplies (crown - pivot) by (1 + fraction), and
#: `head_height_mm` is (crown - jaw_base). So
#:
#:     d(head_height)/head_height per unit fraction
#:         = (crown - pivot) / (crown - jaw_base)
#:
#: which on the champion is 0.061 / 0.206 = 0.2961165..., and the
#: measured value at +-0.20 is 0.2961165. Asserted in closed form.
HEAD_HEIGHT_SENSITIVITY_IS_ANALYTIC = True

#: The cross-region coupling, measured. Quantity -> the worst relative
#: change seen anywhere on the NEGATIVE side within `MAX_FRACTION`,
#: which is the side this target's correction actually needs.
MEASURED_COUPLING = {
    "ear_height_over_skull": (
        0.0458,
        "DEFINITIONAL, not a perturbation: its denominator IS the "
        "skull height this knob deliberately changes. `ear_height_mm` "
        "itself moves -0.0006 over the same step, so the ear did not "
        "move; the thing it is divided by did."),
    "eye_slant_deg": (-0.0051, "sub-percent"),
    "ear_h_over_w": (-0.0040, "sub-percent"),
    "ear_base_width_mm": (0.0036, "sub-percent"),
    "ear_height_mm": (-0.0034, "sub-percent"),
    "eye_aperture_width_mm": (-0.0003, "negligible"),
    "eye_aperture_height_mm": (0.0002, "negligible"),
}

#: The coupling is NOT symmetric and NOT continuous. Recorded because
#: a reader who saw only the negative-side table would wrongly assume
#: it was.
POSITIVE_DIRECTION_CAVEAT = (
    "The measured coupling above justifies the bound on the NEGATIVE "
    "side only. On the positive side the ear patch re-carves: the "
    "assembled vertex count steps from 10287 to 10253 between +0.02 "
    "and +0.03, and `ear_base_width_mm` jumps to -8.87% at +0.03 "
    "before settling near -2.75% from +0.04 onward. A positive "
    "cranium step of ANY size must therefore re-measure the ears. "
    "This is not a reason to avoid the direction; it is a reason not "
    "to take it on trust. The correction this control exists for is "
    "negative in every view that can measure it.")


def refuse_dimension(dimension: str) -> None:
    """Raise, with the recorded reason, for a dimension this control
    will not address. Called rather than consulted, so that a caller
    reaching for the depth axis gets a stop and not a warning."""
    reason = REFUSED_DIMENSIONS.get(dimension)
    if reason is None:
        raise CraniumControlError(
            f"{dimension!r} is not a dimension this control has a "
            f"recorded refusal for; it is simply not addressed")
    raise CraniumControlError(
        f"the cranium control does not address {dimension!r}: "
        f"{reason}")


# ---------------------------------------------------------------------
# The pivot, derived from the region set rather than assumed
# ---------------------------------------------------------------------


def _read(region_set, name: str) -> dict:
    path = Path(region_set) / f"{name}.json"
    if not path.exists():
        raise CraniumControlError(
            f"region file {path} is missing; the cranium control "
            f"cannot be planned against an incomplete region set")
    return json.loads(path.read_text(encoding="utf-8"))


def pivot_level(region_set) -> str:
    """The level the cranium scales about, derived mechanically.

    The cranium's own levels must be the TOP CONTIGUOUS BLOCK of
    `common.json`'s `level_order` — there is nothing above the crown,
    and a gap would mean some other region owns a level in the middle
    of the braincase. Both are checked here, so that a region-set
    reshuffle stops this control instead of silently changing what it
    pivots on.
    """
    order = list(_read(region_set, "common")["level_order"])
    owned = set(_read(region_set, REGION_FILE)["levels"])
    unknown = sorted(owned - set(order))
    if unknown:
        raise CraniumControlError(
            f"cranium.json owns level(s) {unknown} that are not in "
            f"level_order")
    indices = sorted(order.index(name) for name in owned)
    if not indices:
        raise CraniumControlError("cranium.json owns no level")
    if indices[-1] != len(order) - 1:
        raise CraniumControlError(
            f"the cranium does not own the topmost level "
            f"{order[-1]!r}; this control assumes the braincase is "
            f"the top of the head")
    if indices != list(range(indices[0], indices[-1] + 1)):
        raise CraniumControlError(
            "the cranium's levels are not contiguous in level_order; "
            "another region owns a level inside the braincase and "
            "scaling about a single pivot would move it too")
    if indices[0] == 0:
        raise CraniumControlError(
            "the cranium owns every level, so there is no level below "
            "it to pivot on")
    return order[indices[0] - 1]


def pivot_z(region_set) -> float:
    """The pivot level's z, read from whichever region file owns it."""
    name = pivot_level(region_set)
    for candidate in sorted(Path(region_set).glob("*.json")):
        if candidate.name == "common.json":
            continue
        levels = json.loads(
            candidate.read_text(encoding="utf-8")).get("levels", {})
        if name in levels:
            return float(levels[name])
    raise CraniumControlError(
        f"no region file defines the pivot level {name!r}")


# ---------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------


def scaled_level(z: float, pivot: float, fraction: float) -> float:
    """One level's new z. Exactly `z` at `fraction = 0.0`."""
    return z + fraction * (z - pivot)


def check_fraction(fraction: float) -> float:
    fraction = float(fraction)
    if fraction != fraction:  # NaN
        raise CraniumControlError("the fraction is NaN")
    if fraction <= MIN_REPRESENTABLE_FRACTION:
        raise CraniumControlError(
            f"fraction {fraction:+.4f} collapses or inverts the "
            f"braincase through its pivot; the parameterisation is "
            f"only defined above {MIN_REPRESENTABLE_FRACTION:+.1f}")
    return fraction


def planned_levels(region_set, fraction: float) -> dict:
    """The cranium's levels after the knob is applied. Reads only."""
    fraction = check_fraction(fraction)
    pivot = pivot_z(region_set)
    levels = _read(region_set, REGION_FILE)["levels"]
    out = {}
    for name, z in levels.items():
        if float(z) <= pivot:
            raise CraniumControlError(
                f"cranium level {name!r} at z={z} is not above its "
                f"pivot {pivot}; the region set is not the shape this "
                f"control was written for")
        out[name] = scaled_level(float(z), pivot, fraction)
    return out


# ---------------------------------------------------------------------
# Applying — to a COPY of the region set, never the canonical one
# ---------------------------------------------------------------------


def _canonical_region_dir() -> Path | None:
    try:
        from builder.v2 import feline_anatomy
    except Exception:  # noqa: BLE001 - not importable outside a build
        return None
    return Path(feline_anatomy.CANONICAL_REGION_DIR)


def apply_cranial_height(source_dir, target_dir, fraction: float
                         ) -> dict:
    """Write a full candidate region set with ONLY `cranium.json`'s
    `levels` changed.

    The same shape `corrections.apply_correction` uses, and for the
    same reason: `AF_RC1_FELINE_REGION_DIR` needs a complete,
    self-contained set, and the canonical one is opened read-only.
    """
    fraction = check_fraction(fraction)
    source = Path(source_dir)
    target = Path(target_dir)
    if not source.exists():
        raise CraniumControlError(
            f"source region set {source} does not exist")
    if target.resolve() == source.resolve():
        raise CraniumControlError(
            "refusing to write a cranium control into the region set "
            "it reads; a candidate builds from its own copy")
    canonical = _canonical_region_dir()
    if canonical is not None and canonical.exists() \
            and target.resolve() == canonical.resolve():
        raise CraniumControlError(
            "refusing to write a cranium control into the CANONICAL "
            "region set; canonical_write is false for this lane")
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)

    pivot_name = pivot_level(target)
    pivot = pivot_z(target)
    path = target / f"{REGION_FILE}.json"
    region = json.loads(path.read_text(encoding="utf-8"))
    before = dict(region["levels"])
    sections_before = json.dumps(region["sections"], sort_keys=True)

    after = {name: scaled_level(float(z), pivot, fraction)
             for name, z in before.items()}
    if sorted(after) != sorted(before):
        raise CraniumControlError(
            "the cranium control changed which levels exist")
    region["levels"] = {name: after[name] for name in region["levels"]}

    if json.dumps(region["sections"], sort_keys=True) != sections_before:
        raise CraniumControlError(
            "the cranium control touched a cross-section; it moves z "
            "and nothing else")
    path.write_text(json.dumps(region, indent=2) + "\n",
                    encoding="utf-8")

    record = {
        "control": CRANIUM_CONTROL_VERSION,
        "region": Region.CRANIUM.value,
        "region_file": REGION_FILE,
        "knob": KNOB,
        "target": TARGET,
        "applied_fraction": fraction,
        "pivot_level": pivot_name,
        "pivot_z": pivot,
        "levels_before": before,
        "levels_after": {name: after[name] for name in before},
        "levels_moved": sum(1 for name in before
                            if after[name] != before[name]),
        "sections_touched": 0,
        "moves_axis": "z only",
        "region_set": str(target),
        "files_changed": [f"{REGION_FILE}.json"],
        "canonical_untouched": True,
        "algorithm": algorithm("apply_cranial_height", "1.0.0",
                               {"fraction": fraction,
                                "pivot_level": pivot_name}),
    }
    record["digest"] = digest(
        {k: v for k, v in record.items() if k != "digest"})
    return record


def correction_bounds_entry() -> dict:
    """The EXACT `CORRECTION_BOUNDS` entry this control needs.

    Emitted as data because `CORRECTION_BOUNDS` lives in
    `factory/rc1/corrections.py`, which belongs to a concurrent lane.
    The Avatar Lead wires it at integration. Keyed by the gate-eligible
    RATIO name, and carrying the measured DEFINITION it moves — the two
    things Wave E proved a bounds entry cannot be trusted without.
    """
    return {
        "target": TARGET,
        "entry": {
            "region": Region.CRANIUM,
            "file": REGION_FILE,
            "knob": KNOB,
            "max_fraction": MAX_FRACTION,
            "what": (
                "the z of the cranium's own levels (forehead, "
                "cranium, crown), scaled affinely about the brow "
                "level; a POSITIVE fraction raises the crown away "
                "from the face. Measured across 19 variants spanning "
                "the full bound: rear_front_ratio, face_width_mm, "
                "jaw_width_mm, muzzle_width_mm, cheek_to_jaw_ratio "
                "and chin_projection_mm all unchanged to +0.00000 "
                "relative, and the assembled avatar's x and y extents "
                "bit-identical. It is a height control and nothing "
                "else"),
        },
        "moves_definition": (
            "y-extent(crown.C -> nose_root.C) over "
            "y-extent(crown.C -> chin_bottom.C) in the frozen fit "
            "frame — refmetrics.RATIO_DEFINITIONS["
            "'cranial_height_over_head_height'] exactly, consumed and "
            "not restated"),
        "applier": (
            "factory.rc1.cranium_control.apply_cranial_height — the "
            "knob writes `levels`, which `corrections.apply_correction` "
            "has no branch for today; it scales `sections` components. "
            "Wire the call, do not re-implement the arithmetic"),
        "sign": (
            "POSITIVE, +0.2864 ratio-fraction per knob-fraction in "
            "sheet_front (the PRIMARY view), +0.2653..+0.3348 across "
            "every measurable view and every sampled fraction, with "
            "the sign agreeing in all of them. MEASURED on full "
            "builds through the frozen accepted cameras, not assumed. "
            "NO INVERSION is applied anywhere in this control, so "
            "`plan()`'s signed fraction passes through unchanged — "
            "unlike `chin_projection`, which `apply_correction` "
            "inverts explicitly, and unlike `ear_base_width`, which "
            "Wave E proved needed an inversion it did not have"),
        "direction_needed": (
            "NEGATIVE. The candidate measures 0.5515 in sheet_front "
            "against a reference CONSENSUS band of 0.4286-0.4684, so "
            "it is ABOVE band in every view that can measure it and "
            "the braincase must come DOWN. Reaching the near edge "
            "needs -15.07% of the current value, which at the "
            "measured sensitivity is a knob fraction of -0.526: "
            "beyond MAX_FRACTION, so the first proposal correctly "
            "clamps and reports ARCHITECTURE_LIMIT, and the band is "
            "3.51 bounded iterations away"),
        "positive_direction_caveat": POSITIVE_DIRECTION_CAVEAT,
        "note": (
            "`rear_front_ratio` already occupies a CORRECTION_BOUNDS "
            "slot for the same region file with knob `rear_depth`. "
            "This entry does NOT replace it and does not touch it: "
            "that target is C / UNKNOWN, its bound is KEPT, and the "
            "question is Gary's. The two knobs move perpendicular "
            "axes of the same file, so a combination that used both "
            "would not be independent and `corrections.combine` would "
            "correctly refuse it"),
    }


# ---------------------------------------------------------------------
# Measuring — the frozen definitions, consumed
# ---------------------------------------------------------------------

#: The three landmarks the cranium's vertical ratios rest on, and what
#: each one is on the CANDIDATE side. The classification is
#: `posecamera`'s own, not this module's.
LANDMARK_CLASS: dict = {
    "crown.C": "MORPHOLOGY_TARGET",
    "chin_bottom.C": "MORPHOLOGY_TARGET",
    "nose_root.C": "POSE_ANCHOR",
}

#: The one honest caveat on the target this control serves, stated
#: where a reader cannot miss it.
ANCHOR_CAVEAT = (
    "`nose_root.C` is a POSE_ANCHOR: it is one of the 21 "
    "correspondences the camera was fitted to. So the ABSOLUTE VALUE "
    "of cranial_height_over_head_height on the candidate is partly a "
    "property of the camera fit and is not a clean morphology score — "
    "the same circularity Lane C is investigating for the eyes. Its "
    "DERIVATIVE with respect to this knob is clean, for two reasons "
    "that are measured rather than assumed: the camera is FROZEN and "
    "re-verified by digest on entry and exit of measure_morphology, "
    "so it cannot refit; and nose_root.C's world point does not move "
    "when this knob moves, because the knob only moves levels above "
    "the pivot and nose_root sits below it. Both are asserted in "
    "test_cranium_control.py.")

#: Ratio name -> (numerator pair, denominator pair, provenance).
#: `cranial_height_over_head_height` is taken FROM the frozen
#: definition at import; nothing here restates a span.
_Y_BASIS_DIAGNOSTIC = "head_height_over_lower_face_height__Y_BASIS"


def frozen_ratio_definition() -> dict:
    """`cranial_height_over_head_height` as the frozen comparator
    defines it. Imported, never copied."""
    from factory.rc1g import refmetrics

    spec = refmetrics.RATIO_DEFINITIONS[TARGET]
    if spec["numerator"][0] != "y" or spec["denominator"][0] != "y":
        raise CraniumControlError(
            f"{TARGET} is no longer a y-over-y definition; this "
            f"control measures it from vertical extrema only and "
            f"would be measuring a different quantity")
    return spec


def ratio_from_y(y_by_landmark: dict, spec: dict) -> float:
    """Evaluate a y-over-y span ratio from vertical coordinates alone.

    Frame-independent on purpose. The fit frame is the isotropic frame
    scaled by crop_height / crop_width on BOTH axes, so a ratio of two
    vertical spans is identical in either — which is why this may be
    evaluated on `posecamera`'s fit-frame output without converting
    back to (u, v) first. `test_cranium_control.py` proves the
    equivalence against `refmetrics.ratio_values` rather than assuming
    it.
    """
    def span(pair):
        _kind, first, second = pair
        for name in (first, second):
            if y_by_landmark.get(name) is None:
                return None
        return abs(y_by_landmark[first] - y_by_landmark[second])

    numerator = span(spec["numerator"])
    denominator = span(spec["denominator"])
    if numerator is None or denominator is None:
        return None
    if denominator <= 0.0:
        raise CraniumControlError(
            "the denominator span is zero; the ratio is undefined")
    return numerator / denominator


def measure_view(view, *, mesh=None) -> dict:
    """The cranium's vertical ratios on the CANDIDATE, in one view.

    Everything goes through the accepted pose camera exactly as
    `posecamera.measure_morphology` uses it: the camera is frozen,
    passed by value, and this function returns no parameter of any
    kind. A landmark that the view cannot supply comes back UNKNOWN
    with the reason, and no number is invented for it.
    """
    import numpy as np

    from factory.rc1.camera import project
    from factory.rc1g import posecamera, refcamera
    from factory.rc1g.contracts import ViewId

    view = ViewId(view)
    record = posecamera.pose_camera_for(view)
    mesh = refcamera.candidate_mesh() if mesh is None else mesh
    morphology = posecamera.measure_morphology(record, mesh=mesh)
    evidence = refcamera.reference_evidence(view)

    y: dict = {}
    unavailable: dict = {}
    provenance: dict = {}

    for name in sorted(LANDMARK_CLASS):
        if name in refcamera.STATIC_PAIRINGS:
            points = refcamera.mesh_landmark_points(mesh)
            projected = project(
                record["camera"],
                np.array([points[name]], dtype=np.float64))
            y[name] = float(projected[0, 1])
            provenance[name] = (
                "static pairing projected through the frozen camera")
            continue
        detail = morphology["per_landmark_detail"].get(name)
        if detail is None:
            unavailable[name] = morphology["unmeasured"].get(
                name, "not measured in this view")
            y[name] = None
            continue
        if detail.get("axis") != "y":
            unavailable[name] = (
                f"the extremum axis is {detail.get('axis')!r}, not "
                f"'y'; this landmark carries no vertical measurement "
                f"in this view")
            y[name] = None
            continue
        want = evidence["extremum"][name]["image"]
        y[name] = float(want[1]) + float(detail["delta"][1])
        provenance[name] = (
            "projected extremum along y under the frozen camera")

    spec = frozen_ratio_definition()
    value = ratio_from_y(y, spec)

    diagnostic = ratio_from_y(
        y, {"numerator": ("y", "crown.C", "chin_bottom.C"),
            "denominator": ("y", "nose_root.C", "chin_bottom.C")})

    out = {
        "view": view.value,
        "control": CRANIUM_CONTROL_VERSION,
        "frozen_camera_digest": record["camera_digest"],
        "mesh_digest": mesh["digest"],
        "landmark_y": y,
        "landmark_class": dict(LANDMARK_CLASS),
        "landmark_provenance": provenance,
        "unavailable": unavailable,
        "anchor_caveat": ANCHOR_CAVEAT,
        "units": "fit-frame y; ratios of two y spans are frame-free",
        "measured_through": "the FROZEN accepted pose camera",
        "decides_about_the_camera": "NOTHING",
        TARGET: value,
        _Y_BASIS_DIAGNOSTIC: diagnostic,
        "diagnostic_note": (
            f"{_Y_BASIS_DIAGNOSTIC} is NOT the frozen supplementary "
            f"target `head_height_over_lower_face_height`, which is a "
            f"EUCLIDEAN span ratio. crown.C and chin_bottom.C are "
            f"projected extrema and `refcamera` states they are not "
            f"localised perpendicular to their own extremum "
            f"direction, so the candidate has no trustworthy x for "
            f"them and the Euclidean form cannot be evaluated on it "
            f"without borrowing the reference's x. The name carries "
            f"the __Y_BASIS suffix so it can never be differenced "
            f"against the frozen one: RELATED_NOT_COMPARABLE"),
    }
    if value is not None:
        out["measurement"] = measurement(
            TARGET, float(value), Basis.RATIO, Confidence.MEASURED,
            source=f"candidate {mesh['digest'][:12]}",
            provenance=("projected through the frozen accepted pose "
                        "camera for " + view.value))
    return out


def sensitivity(baseline: float, perturbed: float, fraction: float
                ) -> float:
    """Ratio-fraction per knob-fraction, WITH SIGN.

    Wave E's units, deliberately: a sign error is what sank it, and a
    number in different units could not be compared against the
    -0.2736 and +0.8702 already on the record.
    """
    fraction = float(fraction)
    if fraction == 0.0:
        raise CraniumControlError(
            "sensitivity at a zero knob-fraction is undefined")
    if baseline == 0.0:
        raise CraniumControlError(
            "the baseline ratio is zero; a relative sensitivity is "
            "undefined")
    return ((float(perturbed) - float(baseline)) / abs(float(baseline))
            ) / fraction


def moves_toward(observed: float, band, fraction: float,
                 sensitivity_value: float) -> bool:
    """Does applying `fraction` move `observed` TOWARD `band`?

    The test Wave E's freeze says the suite owed and did not have. A
    correction that is inside its bound, correctly signed and still
    moving away from its band is a defect, and this is what makes that
    statement checkable for this knob.
    """
    low, high = float(band[0]), float(band[1])
    if low > high:
        raise CraniumControlError(f"band {band!r} is inverted")
    observed = float(observed)
    if low <= observed <= high:
        return True
    predicted = observed * (1.0 + sensitivity_value * float(fraction))
    if observed < low:
        return predicted > observed
    return predicted < observed


#: The reference CONSENSUS band for `TARGET`, from the frozen target
#: set. A RANGE spanned by the two non-restricted views that can
#: measure it (sheet_closeup SUPPORTING 0.428571, sheet_front PRIMARY
#: 0.468354) and NOT a midpoint of them — a midpoint is a number no
#: view measured. `sheet_profile` cannot see `crown.C` at all and
#: `sheet_three_quarter` is RESTRICTED_DIAGNOSTIC, so neither
#: contributes.
REFERENCE_BAND = (0.428571429, 0.46835443)

#: Per view: the candidate's measured `TARGET`, and the sensitivity in
#: ratio-fraction per knob-fraction WITH SIGN. Wave E's units and
#: Wave E's method — full builds through the frozen accepted cameras,
#: one process per variant.
MEASURED_SENSITIVITY = {
    "sheet_front": {
        "authority": "PRIMARY",
        "baseline": 0.551471,
        "sensitivity": 0.2864,
        "range": (0.2672, 0.3076),
        "verdict": "ABOVE_BAND",
    },
    "sheet_closeup": {
        "authority": "SUPPORTING",
        "baseline": 0.536221,
        "sensitivity": 0.3112,
        "range": (0.2899, 0.3348),
        "verdict": "ABOVE_BAND",
    },
    "sheet_three_quarter": {
        "authority": "RESTRICTED_DIAGNOSTIC",
        "baseline": 0.552135,
        "sensitivity": 0.2842,
        "range": (0.2653, 0.3052),
        "verdict": "ABOVE_BAND",
        "note": "reported in full, authoritative over nothing, and "
                "contributing to no band",
    },
    "sheet_profile": {
        "authority": "PRIMARY",
        "baseline": None,
        "sensitivity": None,
        "verdict": "UNKNOWN",
        "note": "crown.C is not usable in this view, so the ratio is "
                "UNKNOWN here and stays UNKNOWN. Absence of evidence "
                "is not agreement and no value is invented for it.",
    },
}

SENSITIVITY_NOTE = (
    "Sensitivity is MEASURED, one process per variant, because "
    "`feline_anatomy.REGION_DIR` resolves at module import and a "
    "second region set cannot be loaded into a process that has "
    "already imported the first. Every variant was built into a "
    "temporary directory through AF_RC1_FELINE_REGION_DIR; the "
    "canonical region set was never written. The full sweep, with "
    "sign and per view, is in this lane's result.json.")
