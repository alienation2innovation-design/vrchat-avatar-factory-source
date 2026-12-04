"""AF-RC1 CORRECTION WAVE — bounded, region-owned challengers.

The error map says which region is wrong and which way it has to move.
This turns that into a CHALLENGER: a candidate head that differs from
the champion in exactly one region's own parameter file.

WHY THIS SHAPE

Five regional workers all descending from one champion is only real
concurrency if each owns disjoint parameters. That is what the
per-region split of `feline_anatomy` bought, and this module is what
spends it: a correction writes its own copy of the region set into its
own namespace, edits ONLY the file for its region, and builds against
that through `AF_RC1_FELINE_REGION_DIR`. The canonical region files are
never written.

BOUNDED MEANS BOUNDED

A correction is a named, signed, magnitude-limited change to a stated
quantity — not "make the cranium better". Each proposal records the
target it is trying to bring into band, the direction the error map
demanded, the parameter it moved, by how much, and the bound it was
clamped to. A proposal that would need to exceed its bound is reported
as `ARCHITECTURE_LIMIT` rather than silently going further.

A NAME IS NOT A QUANTITY  (AF-RC1G Wave F, lane rc1g-correction-bridge)

Wave E selected the ears because a target NAME matched a key in this
table. The name matched and the quantity did not: RC1G's
`ear_h_over_w` divides the ear's length by the ear ROOT'S FORE-AFT
FOOTPRINT, and the `ear_base_width` knob scales the ear BLADE. The
suite was green through all of it, because nothing asserted that a
planned correction moves its target TOWARD its band.

Three things follow, and they are the shape of this module now.

  1. EVERY ENTRY NAMES ITS MEASUREMENT SYSTEM. `factory.rc1.targets`
     measures world-space priors; `factory.rc1g.pixel_targets`
     measures dimensionless reference-pixel ratios. Two of the names
     appear in BOTH and mean different things, so the table is keyed
     by `(system, target)` and never by a bare name.

  2. EVERY ENTRY CARRIES ITS MEASURED SENSITIVITY, WITH SIGN, and
     `plan()` divides by it. The knob's direction is therefore read
     off a measurement instead of being written by hand — which is
     what went wrong before, in both directions: `ear_base_width` had
     no inversion and needed one, and `chin_projection` had an
     explicit inversion whose comment stated the correct physics and
     whose code implemented the opposite.

  3. A TARGET WITH NO TRUSTWORTHY KNOB IS RECORDED AS UNADDRESSABLE,
     with the measurement that establishes it. `UNADDRESSABLE` is data
     in this module, not an absence from it. An engine that quietly
     ignores a failure it cannot fix is worse than one that says so,
     and a knob wired to a perpendicular quantity is worse than both.

Every number in `MEASURED` was produced by full builds through the
accepted RC1G cameras — baseline plus a step on each knob, one process
per variant because `feline_anatomy.REGION_DIR` resolves at import.
None of it is estimated and none of it is inherited.

NOTHING HERE PROMOTES ANYTHING. A challenger is a candidate. It becomes
the ENGINEERING champion only if `errormap.accept_challenger` says so,
and an engineering champion is still not an approved head. Gary is the
visual gate.
"""

from __future__ import annotations

import json
import shutil
from enum import Enum
from pathlib import Path

from factory.rc1.contracts import (
    Direction,
    RC1Error,
    Region,
    StopReason,
    algorithm,
    digest,
)

CORRECTIONS_VERSION = "rc1-corrections-0.2.0"


class CorrectionError(RC1Error):
    """A correction could not be proposed or applied."""


class MeasurementSystem(str, Enum):
    """Which measuring instrument a target name belongs to.

    The two systems share several names and mean different things by
    them. Keying this table by a bare name is the defect Wave E found,
    so the name never travels without its system.
    """

    #: `factory.rc1.targets` — world space, measured on the assembled
    #: mesh against the anatomy contract's bands. Every millimetre is
    #: `Origin.DERIVED` and NONE of it is gate-eligible.
    RC1_PRIOR = "rc1_prior"

    #: `factory.rc1g.pixel_targets` — dimensionless ratios of spans in
    #: isotropic image units, read off the PRIMARY concept sheet
    #: through the accepted cameras. `Origin.REFERENCE_PIXEL`.
    RC1G_PIXEL = "rc1g_pixel"


class KnobStatus(str, Enum):
    """Whether a target may be driven, and if not, why not."""

    #: measured, monotone over its bound, and wired
    WIRED = "WIRED"
    #: measured, and the measurement says no knob reaches it
    UNADDRESSABLE = "UNADDRESSABLE"
    #: a knob reaches it, but the MEASUREMENT is not yet trustworthy
    BLOCKED = "BLOCKED"


# ---------------------------------------------------------------------
# The measurement campaign the table rests on
# ---------------------------------------------------------------------

#: How every sensitivity below was obtained. Recorded here so a reader
#: never has to take one on trust.
MEASUREMENT_METHOD = {
    "campaign": "AF-RC1G Wave F, lane rc1g-correction-bridge",
    "base_geometry_hash":
        "0023f660397dcf29b2cdb52a0cef26b00c43d91bc6eb4cc0ce64a645fe2f42a0",
    "how": "one full build per variant in a FRESH interpreter, because "
           "feline_anatomy.REGION_DIR resolves at module import; every "
           "variant is a complete copy of the region set reached "
           "through AF_RC1_FELINE_REGION_DIR, and the canonical set is "
           "opened read-only",
    "rc1g_measured_through":
        "the four frozen cameras in factory/rc1g/data/pose_cameras.json, "
        "held BY VALUE. Candidate landmark positions are the static "
        "pairings projected under the frozen camera and the extremum "
        "pairings re-selected under it, exactly as "
        "posecamera.measure_morphology does — legitimate because the "
        "camera cannot move, so the selection cannot steer the pose",
    "rc1_measured_through":
        "factory.rc1.targets.observe on the assembled mesh",
    "units": "ratio-fraction per knob-fraction: a sensitivity of +0.95 "
             "means a +10% move on the knob raises the measured "
             "quantity by about 9.5% of its own value",
    "restricted_views_excluded":
        "sheet_three_quarter is RESTRICTED_DIAGNOSTIC and contributes "
        "to no sensitivity here. It is recorded and is authoritative "
        "over nothing.",
    "planning_rule":
        "the planning sensitivity is the SMALLEST-MAGNITUDE measured "
        "value among the non-restricted views the definition is "
        "measurable in, carrying its sign. Smallest-magnitude is the "
        "conservative choice: a correction planned on it undershoots "
        "rather than overshoots. If two non-restricted views disagree "
        "in SIGN the knob is refused, because there is then no such "
        "thing as the direction it moves the quantity.",
}


def _measured(planning, per_view=None, *, monotone=True, note="",
              one_sided=None):
    return {"planning": planning, "per_view": dict(per_view or {}),
            "monotone": monotone, "note": note, "one_sided": one_sided}


# ---------------------------------------------------------------------
# What each region is allowed to move
# ---------------------------------------------------------------------

#: (system, target name) -> the bounded knob that MEASURABLY moves it.
#:
#: `max_fraction` is a fraction of the ORIGINAL value and every one of
#: them is the largest step measured to leave `feline_anatomy.validate`
#: entirely green — not a taste. `bound_reason` names the self-check
#: that sets it.
#:
#: `measures` is the DEFINITION the sensitivity was measured against.
#: It is not decoration: `check_definitions` asserts each RC1G entry
#: still matches `pixel_targets.SUPPLEMENTARY`, so a definition that
#: drifts is a test failure rather than a silent mismatch.
CORRECTION_BOUNDS = {
    # -- RC1G reference-pixel ratios: the gate-eligible evidence ------
    (MeasurementSystem.RC1G_PIXEL,
     "chin_projection_over_lower_face_height"): {
        "region": Region.CHIN,
        "file": "jaw_chin",
        "knob": "chin_projection",
        "max_fraction": 0.04,
        "what": "the forward (-y) reach of the chin cross-section",
        "measures":
            "SIGNED_X(chin_front.C, nose_tip.C) / |nose_root.C -> "
            "chin_bottom.C|, oriented by the view's facing_sign so "
            "POSITIVE is forward on the character",
        "measured": _measured(
            +5.663, {"sheet_profile": +5.663,
                     "sheet_three_quarter": +5.583},
            one_sided="FORWARD",
            note="the quantity is NEGATIVE on this candidate (-0.2139: "
                 "the chin sits BEHIND the nose tip) and the reference "
                 "is negative too (-0.1754), so the correction closes a "
                 "gap between two negative numbers. Measured forward: "
                 "f=+0.05 takes it -0.21392 -> -0.15335. The RETRACT "
                 "branch is SATURATED, not symmetric: chin_front.C is "
                 "an extremum on the chin pool, so once the chin "
                 "stations pull back the foremost vertex is re-selected "
                 "onto one the knob never moved, and the prior's "
                 "chin_projection_mm reads exactly 16.0 at f=-0.05, "
                 "-0.10 and -0.20 alike. Only the forward branch is a "
                 "measurement."),
        "denominator_moves": True,
        "denominator_note":
            "|nose_root.C -> chin_bottom.C| is measured to move with "
            "this knob (+0.077 per knob-fraction in sheet_profile) "
            "because chin_bottom.C is on the chin the knob is moving. "
            "The planning sensitivity above is of the RATIO, not the "
            "numerator, so the moving denominator is already inside it "
            "— which is the only safe way to carry it.",
        "bound_reason":
            "feline_anatomy.validate's chin_projects_beyond_the_jaw "
            "wants 5.0..18.0 mm and the candidate sits at 16.0. "
            "Measured: f=+0.04 keeps every check green, f=+0.05 reads "
            "18.9 mm and fails. f=-0.05 is green, f=-0.10 reads 4.2 mm "
            "and fails.",
    },
    # Wired by the LEAD at Wave-F integration, from the entry
    # `rc1g-cranium-control` emitted as data. Lane D built and measured
    # the control in its own module and deliberately did not write here,
    # because this file belonged to a lane running beside it. The
    # numbers below are that lane's measurements, not new ones.
    (MeasurementSystem.RC1G_PIXEL, "cranial_height_over_head_height"): {
        "region": Region.CRANIUM,
        "file": "cranium",
        "knob": "cranial_height",
        "max_fraction": 0.15,
        "what":
            "the z of the cranium's own levels (forehead, cranium, "
            "crown), scaled affinely about the brow level; a POSITIVE "
            "fraction raises the crown away from the face. Applied by "
            "factory.rc1.cranium_control.planned_levels, which derives "
            "the pivot from the region set's own level_order.",
        "measures":
            "y-extent(crown.C -> nose_root.C) / y-extent(crown.C -> "
            "chin_bottom.C)",
        # planning uses the SMALLEST magnitude among the non-restricted
        # views, per this table's own convention, so a plan undershoots
        # rather than overshooting. Lane D quoted +0.2864 as its
        # sheet_front figure; the conservative one is sheet_closeup.
        "measured": _measured(
            +0.2653, {"sheet_front": +0.2864, "sheet_closeup": +0.2653,
                      "sheet_three_quarter": +0.3348},
            note="measured on full builds through the frozen accepted "
                 "cameras across 19 variants spanning the bound, sign "
                 "agreeing in every measurable view and at every "
                 "sampled fraction. Axis-isolated: rear_front_ratio, "
                 "face_width_mm, jaw_width_mm, muzzle_width_mm, "
                 "cheek_to_jaw_ratio and chin_projection_mm are all "
                 "unchanged to +0.00000 relative, and the assembled "
                 "avatar's x and y extents are bit-identical. It is a "
                 "height control and nothing else."),
        "denominator_moves": True,
        "bound_reason":
            "0.15, not the 0.20 the eye and ear entries use, and the "
            "difference is measured: at -0.15 every non-cranium RC1 "
            "observed target stays within 0.41%, while at -0.20 "
            "ear_h_over_w moves -1.63% -- a quantity already far "
            "outside its band. The bound is justified on the NEGATIVE "
            "side, which is the direction the evidence needs: the "
            "candidate reads 0.5515 against a reference CONSENSUS band "
            "of 0.4286..0.4684, so the braincase must come DOWN. On the "
            "POSITIVE side the ear patch re-carves and ear_base_width_mm "
            "jumps -8.87% at f=+0.03, so a positive step needs its own "
            "measurement before it is trusted. This entry does NOT "
            "touch the rear_depth slot in the same file: "
            "rear_front_ratio is C / UNKNOWN, its bound is KEPT, and "
            "that question is Gary's.",
    },
    (MeasurementSystem.RC1G_PIXEL, "ear_height_over_skull"): {
        "region": Region.EARS,
        "file": "ears",
        "knob": "ear_height",
        "max_fraction": 0.20,
        "what": "EAR.height",
        "measures":
            "|ear_tip.L -> ear_root_front.L| / |crown.C -> "
            "chin_bottom.C|",
        "measured": _measured(
            +0.9458, {"sheet_closeup": +0.9514, "sheet_front": +0.9458,
                      "sheet_three_quarter": +0.9527},
            note="the one knob in the ears that was already wired to "
                 "the quantity its name claims. The ear-length span it "
                 "moves is the ratio's own numerator (+0.9514 / "
                 "+0.9458 measured on the span itself), and the ear "
                 "root's fore-aft footprint does not move at all "
                 "(-0.0001), so there is no cross-talk into "
                 "ear_h_over_w's denominator."),
        "denominator_moves": False,
        "bound_reason":
            "feline_anatomy.validate's ears_rival_the_skull wants "
            "0.72..1.15. Measured: f=-0.20 is green, f=-0.25 reads "
            "0.7136 and fails. f=+0.20 is green.",
    },

    # -- RC1 world-space priors: NOT gate-eligible, and said so ------
    (MeasurementSystem.RC1_PRIOR, "rear_front_ratio"): {
        "region": Region.CRANIUM,
        "file": "cranium",
        "knob": "rear_depth",
        "max_fraction": 0.25,
        "what": "the +y (rear) depth of the cranium, forehead and "
                "crown cross-sections",
        "measures":
            "factory.rc1.targets: skull mass behind the neck-interface "
            "origin over the mass in front of it",
        "measured": _measured(
            +0.1667, one_sided="DEEPER",
            note="+0.20 takes it 0.51639 -> 0.55082; -0.20 reads "
                 "0.51639, EXACTLY the baseline, so the shallow branch "
                 "is saturated. Two things this knob does that its "
                 "name does not say, both measured: at +0.20 the ear "
                 "root's fore-aft footprint COLLAPSES (sheet_front "
                 "0.05259 -> 0.01105) and RC1G's ear_h_over_w explodes "
                 "9.09 -> 43.27. Cranium depth is the largest single "
                 "influence on the ear-root footprint measured in this "
                 "campaign, and it is not an ear parameter."),
        "denominator_moves": False,
        "bound_reason":
            "KEPT at the value it already had. RC1G cannot see this "
            "quantity at all — occiput.C is OCCLUDED in all four views "
            "— so there is no reference evidence to re-derive a bound "
            "from, and inventing braincase depth is exactly what "
            "docs/rc1g/WAVE-F-DESIGN.md forbids. The question is "
            "Gary's.",
        "not_gate_eligible":
            "rear_front_ratio is in pixel_targets.UNSUPPLIABLE",
    },
    (MeasurementSystem.RC1_PRIOR, "eye_aperture_width_mm"): {
        "region": Region.EYES,
        "file": "orbital",
        "knob": "eye_aperture_width",
        "max_fraction": 0.17,
        "what": "EYE.aperture_width",
        "measures":
            "factory.rc1.targets: aperture width in millimetres, "
            "measured from the aperture RIM vertices",
        "measured": _measured(+0.9923),
        "denominator_moves": False,
        "bound_reason":
            "TIGHTENED from 0.20. feline_anatomy.validate's "
            "eye_aperture_large wants >= 38.0 mm against an authored "
            "46.0. Measured: f=-0.16 is green, f=-0.18 reads 37.72 and "
            "fails, f=-0.20 reads 36.8 and fails. The old 0.20 bound "
            "could produce a challenger that broke the anatomy "
            "contract and still called itself bounded.",
    },
    (MeasurementSystem.RC1_PRIOR, "eye_aperture_height_mm"): {
        "region": Region.EYES,
        "file": "orbital",
        "knob": "eye_aperture_height",
        "max_fraction": 0.20,
        "what": "EYE.aperture_height",
        "measures":
            "factory.rc1.targets: aperture height in millimetres, "
            "measured from the aperture RIM vertices",
        "measured": _measured(
            +0.9745,
            note="RC1G has NO ratio for eye height: pixel_targets "
                 "builds eye_width_over_head_height from the canthi and "
                 "no supplementary ratio uses eye_apex_upper/lower. "
                 "This knob is therefore reachable only from the prior, "
                 "and the prior is not gate-eligible."),
        "denominator_moves": False,
        "bound_reason":
            "measured green at f=+-0.25; held at 0.20, the table's "
            "standing step, because nothing measured argues for more.",
    },
    (MeasurementSystem.RC1_PRIOR, "ear_h_over_w"): {
        "region": Region.EARS,
        "file": "ears",
        "knob": "ear_base_width",
        "max_fraction": 0.20,
        "what": "EAR.base_width and EAR.mid_width (widening the blade "
                "lowers the prior's h/w)",
        "measures":
            "factory.rc1.targets: ear_height / ear_width from "
            "_principal_extents — the ear blade's own long axis over "
            "its own broad axis. THIS IS NOT RC1G's ear_h_over_w.",
        "measured": _measured(
            -1.0049,
            note="the prior responds almost exactly 1:1 and with the "
                 "sign its table always claimed. RC1G's same-named "
                 "ratio responds -0.2662 to the same knob, four times "
                 "weaker, because it is a different quantity: see "
                 "UNADDRESSABLE[(RC1G_PIXEL, 'ear_h_over_w')]."),
        "denominator_moves": False,
        "bound_reason":
            "measured green at f=+-0.25; held at 0.20, the table's "
            "standing step.",
    },
    (MeasurementSystem.RC1_PRIOR, "ear_height_over_skull"): {
        "region": Region.EARS,
        "file": "ears",
        "knob": "ear_height",
        "max_fraction": 0.20,
        "what": "EAR.height",
        "measures":
            "factory.rc1.targets: ear height over skull height, both "
            "world-space extents",
        "measured": _measured(+0.8529),
        "denominator_moves": False,
        "bound_reason":
            "feline_anatomy.validate's ears_rival_the_skull wants "
            "0.72..1.15; f=-0.25 reads 0.7136 and fails.",
    },
    (MeasurementSystem.RC1_PRIOR, "muzzle_width_mm"): {
        "region": Region.MUZZLE,
        "file": "nose_muzzle",
        "knob": "muzzle_width",
        "max_fraction": 0.20,
        "what": "the |x| of the muzzle-level cross-section stations",
        "measures":
            "factory.rc1.targets: NAME IS MISLEADING — the band "
            "0.34..0.56 is the muzzle's lateral extent as a RATIO of "
            "the cheekbone width, not millimetres",
        "measured": _measured(
            +0.7666,
            note="the knob does reach the PRIOR's quantity. It does not "
                 "reach RC1G's muzzle_width_over_head_height at all: "
                 "see UNADDRESSABLE."),
        "denominator_moves": False,
        "bound_reason": "measured green at f=+-0.25; held at 0.20.",
    },
    (MeasurementSystem.RC1_PRIOR, "chin_projection_mm"): {
        "region": Region.CHIN,
        "file": "jaw_chin",
        "knob": "chin_projection",
        "max_fraction": 0.04,
        "what": "the forward (-y) reach of the chin cross-section",
        "measures":
            "factory.rc1.targets: how far the chin reaches forward of "
            "the JAW's own forward extreme. RC1G cannot measure this — "
            "jaw_angle and jaw_side are occluded in sheet_profile, the "
            "only view with depth — so pixel_targets files it under "
            "UNSUPPLIABLE and measures "
            "chin_projection_over_lower_face_height instead, which "
            "PRIOR_LINKS correctly records as RELATED_NOT_COMPARABLE.",
        "measured": _measured(
            +3.625, one_sided="FORWARD",
            note="16.0 mm at rest, 18.9 at f=+0.05. The retract branch "
                 "reads exactly 16.0 at f=-0.05, -0.10 and -0.20: "
                 "saturated, not symmetric."),
        "denominator_moves": False,
        "bound_reason":
            "TIGHTENED from 0.25. feline_anatomy.validate's "
            "chin_projects_beyond_the_jaw wants 5.0..18.0 mm; f=+0.05 "
            "reads 18.9 and fails, f=+0.04 is green. A 0.25 bound was "
            "six times what the anatomy contract permits.",
    },
}


#: (system, target) -> why no knob in this module may drive it.
#:
#: These are RESULTS, not gaps. Each one is a measurement that came
#: back saying the correction cannot be made honestly, and each is
#: worth more than a knob that appears to work.
UNADDRESSABLE = {
    (MeasurementSystem.RC1G_PIXEL, "ear_h_over_w"): {
        "region": Region.EARS,
        "status": KnobStatus.UNADDRESSABLE,
        "measures":
            "|ear_tip.L -> ear_root_front.L| / |ear_root_front.L -> "
            "ear_root_rear.L| — ear length over the ear root's "
            "FORE-AFT FOOTPRINT",
        "observed": {"sheet_closeup": 8.3106, "sheet_front": 9.0949,
                     "sheet_three_quarter": 8.5937},
        "reference": {"sheet_closeup": 2.0940, "sheet_front": 2.3464,
                      "sheet_three_quarter": 2.6920},
        "why":
            "roughly four times the reference, and no knob reaches it "
            "honestly. Every candidate was built and measured:",
        "candidates_measured": {
            "ear_base_width":
                "-0.2662 (sheet_front), correct sign and monotone, but "
                "reaching the band needs about -74% of the ratio and "
                "this buys 5.3% at the 0.20 bound — roughly 14 times "
                "beyond it. It works by dragging the DENOMINATOR "
                "(+0.2608 measured on the root fore-aft span itself) "
                "while the numerator barely moves (-0.0048); the "
                "mechanism is real but the gain is not there.",
            "ear_height":
                "+0.9458, strong and clean, but wrong lever: closing a "
                "-74% gap on h/w this way means cutting the ears by "
                "three quarters, and ear_height_over_skull — a "
                "gate-eligible target in its own right, already wired "
                "above — would fall from 1.084 to about 0.28 against a "
                "reference of 0.79..0.87. feline_anatomy.validate's "
                "ears_rival_the_skull already fails at f=-0.25.",
            "root_t_lo / root_t_hi (the meridian arc)":
                "NON-MONOTONE, and the reason is structural. These are "
                "DISCRETE SELECTORS: _ks_between picks whole meridians "
                "and _order_arc requires a contiguous arc, so a "
                "fractional move re-selects a different vertex set "
                "rather than sliding one. Measured on the arc span "
                "about its own centre, sheet_front ear_h_over_w reads "
                "13.41 at -20%, 9.09 at rest and 34.21 at +20% — both "
                "directions move UP. A bounded fractional knob is not "
                "a meaningful description of this parameter.",
            "root_front_z / root_back_z (the row band)":
                "NON-MONOTONE, and MISNAMED for this purpose. The "
                "design contract expected these to govern the root's "
                "fore-aft footprint; they do not. `_rows_z` returns "
                "`verts[row[0]][2]`, so `_rows_between(labels, "
                "root_front_z, root_back_z, rows_z)` selects a band of "
                "skull rows by HEIGHT. Measured on the band about its "
                "own centre, sheet_closeup ear_h_over_w reads 6.62 at "
                "-20%, 8.31 at rest and 6.16 at +20% — both directions "
                "move DOWN. Discrete again, for the same reason.",
            "rear_depth (cranium)":
                "the largest measured influence by far — +0.20 takes "
                "sheet_front ear_h_over_w from 9.09 to 43.27, by "
                "collapsing the root footprint from 0.05259 to "
                "0.01105 — and it is not an ears knob at all. It also "
                "cannot be aimed: RC1G cannot see braincase depth "
                "(occiput.C occluded in all four views), so there is "
                "no reference evidence to steer it by. Recorded "
                "because it says where the quantity actually lives.",
        },
        "what_would_be_needed":
            "a CONTINUOUS parameter for the ear root's fore-aft extent. "
            "The candidate mesh does not have one: refcamera's "
            "`ear_root` set is the lowest band of the `ear_outer` "
            "region — 12 vertices — and its fore-aft extent is a "
            "consequence of where the root patch was cut, not of any "
            "authored number. That is a builder change and it is not "
            "this lane's to make.",
        "not_recorded_as": "a knob with a small sensitivity. Wave E's "
            "error was to treat -0.27 as a weak-but-usable gain when "
            "it is a side effect of a perpendicular move.",
    },
    (MeasurementSystem.RC1G_PIXEL, "ear_h_over_w_r"): {
        "region": Region.EARS,
        "status": KnobStatus.UNADDRESSABLE,
        "measures":
            "|ear_tip.R -> ear_root_front.R| / |ear_root_front.R -> "
            "ear_root_rear.R| — the character's RIGHT ear, same "
            "definition mirrored",
        "why": "identical finding to ear_h_over_w; the ears carry no "
               "continuous root-footprint parameter on either side.",
        "see": "ear_h_over_w",
    },
    (MeasurementSystem.RC1G_PIXEL, "muzzle_width_over_head_height"): {
        "region": Region.MUZZLE,
        "status": KnobStatus.UNADDRESSABLE,
        "measures":
            "|muzzle_side.L -> muzzle_side.R| / |crown.C -> "
            "chin_bottom.C|",
        "observed": {"sheet_closeup": 0.8377, "sheet_front": 0.8225},
        "reference": {"sheet_closeup": 0.4121, "sheet_front": 0.5440,
                      "consensus": "CONFLICT, 27.6% apart; the band is "
                                   "the RANGE they span and no "
                                   "midpoint is taken"},
        "why":
            "the muzzle_width knob moves this quantity by EXACTLY "
            "ZERO. Measured at f=+-0.20 the value reads 0.837744 in "
            "sheet_closeup and 0.822474 in sheet_front at every step, "
            "unchanged to every digit, while the geometry hash does "
            "change and the PRIOR's muzzle_width_mm moves +0.7666. "
            "The knob reaches geometry; it does not reach this "
            "measurement.",
        "root_cause":
            "`muzzle_side.L` is a STATIC pairing on the `muzzle_mass` "
            "vertex set, which refcamera._vertex_set defines as "
            "region 'muzzle' UNION region 'whisker_pad', selected by "
            "the `lateral` rule (greatest |x|). On this candidate the "
            "winner is vertex 788, region 'whisker_pad', at x=0.07125 "
            "— and the knob scales the muzzle-level cross-section "
            "stations in nose_muzzle.json, which never touch the "
            "whisker pads. The name matches and the quantity does not: "
            "the same defect as the ears, in a second family, exactly "
            "as the wave design predicted.",
        "what_would_be_needed":
            "either a whisker-pad width parameter, or a muzzle_side "
            "pairing that resolves inside the muzzle region. Both are "
            "changes to files this lane does not own — "
            "nose_muzzle.json's whisker-pad parameters and the "
            "byte-pinned refcamera.STATIC_PAIRINGS respectively. "
            "Recorded for the Lead.",
    },
}


#: (system, target) -> a knob exists and measures cleanly, but the
#: MEASUREMENT is not yet trustworthy enough to drive it.
#:
#: Distinct from UNADDRESSABLE on purpose: nothing is wrong with these
#: knobs. What is missing is an honest way to score the result.
BLOCKED = {
    (MeasurementSystem.RC1G_PIXEL, "eye_width_over_head_height_l"): {
        "region": Region.EYES,
        "status": KnobStatus.BLOCKED,
        "knob_would_be": "eye_aperture_width",
        "measures":
            "|canthus_inner.L -> canthus_outer.L| / |crown.C -> "
            "chin_bottom.C|",
        "measured": _measured(
            +1.0146, {"sheet_closeup": +1.0146, "sheet_front": +1.0191,
                      "sheet_three_quarter": +1.0284}),
        "why":
            "CIRCULAR. canthus_inner.L and canthus_outer.L are both "
            "posecamera.POSE_ANCHORS — two of the 21 correspondences "
            "the camera was fitted ON. Scoring the eyes against the "
            "reference through a camera that was moved until the eyes "
            "matched cannot tell an improvement from a regression, so "
            "a correction driven by it would be measuring its own "
            "input. The knob is sound; the score is not.",
        "owner":
            "the AF-RC1G Wave F lane rc1g-orbital-residual exists to "
            "break exactly this circularity or to prove it cannot be "
            "broken with this evidence. Both are acceptable outcomes "
            "there, and neither is this lane's to decide.",
        "note":
            "the same holds for eye_width_over_head_height_r and for "
            "every other ratio built only from POSE_ANCHORS. This "
            "entry is the family's representative, not its whole "
            "extent.",
    },
}


def check_definitions(supplementary=None) -> list:
    """Every RC1G entry still names the definition it was measured on.

    A `measures` string that drifts away from
    `pixel_targets.SUPPLEMENTARY` is the Wave E defect coming back, so
    it is checked mechanically rather than read. Returns the list of
    mismatches; empty means the table and the measuring instrument
    still agree.
    """
    if supplementary is None:
        from factory.rc1g.pixel_targets import SUPPLEMENTARY
        supplementary = SUPPLEMENTARY
        # EXTENDED BY THE LEAD AT WAVE-F INTEGRATION. A gate-eligible
        # RC1G target can come from either vocabulary: `SUPPLEMENTARY`
        # holds the quantities pixel_targets had to invent because an
        # occluder killed the frozen one, and `RATIO_DEFINITIONS` holds
        # the frozen ones that survived. `cranial_height_over_head_height`
        # is the first WIRED target from the frozen half, and without
        # this it would have been reported as having no definition at
        # all — which would have read as the Wave E defect while
        # actually being the checker's blind spot. Its numerator and
        # denominator carry a leading axis tag, which is skipped the
        # same way SIGNED_X already is.
        from factory.rc1g.refmetrics import RATIO_DEFINITIONS
        merged = dict(RATIO_DEFINITIONS)
        merged.update(supplementary)     # supplementary wins on a clash
        supplementary = merged
    problems = []
    tables = ((CORRECTION_BOUNDS, "CORRECTION_BOUNDS"),
              (UNADDRESSABLE, "UNADDRESSABLE"), (BLOCKED, "BLOCKED"))
    for table, label in tables:
        for (system, name), entry in table.items():
            if system is not MeasurementSystem.RC1G_PIXEL:
                continue
            spec = supplementary.get(name)
            if spec is None:
                problems.append(
                    f"{label}[{name}] claims to be an RC1G pixel "
                    f"target, but pixel_targets.SUPPLEMENTARY has no "
                    f"such definition")
                continue
            for landmark in set(spec["numerator"]) | set(spec["denominator"]):
                # "SIGNED_X" is a projection tag; "x"/"y"/"z" are the
                # axis tags a frozen RATIO_DEFINITIONS span carries.
                # Neither is a landmark and neither belongs in a
                # `measures` string.
                if landmark in ("SIGNED_X", "x", "y", "z"):
                    continue
                if landmark not in entry.get("measures", ""):
                    problems.append(
                        f"{label}[{name}].measures does not mention "
                        f"{landmark!r}, which is in the measured "
                        f"definition")
    return problems


# ---------------------------------------------------------------------
# Proposing
# ---------------------------------------------------------------------


def _lookup(system, name):
    key = (system, name)
    if key in CORRECTION_BOUNDS:
        return "WIRED", CORRECTION_BOUNDS[key]
    if key in UNADDRESSABLE:
        return "UNADDRESSABLE", UNADDRESSABLE[key]
    if key in BLOCKED:
        return "BLOCKED", BLOCKED[key]
    return None, None


def propose(band_verdicts: dict, *, regions=None,
            system=MeasurementSystem.RC1_PRIOR) -> tuple:
    """Turn out-of-band targets into bounded correction proposals.

    One proposal per out-of-band target whose region is eligible and
    whose knob is known. A target with no knob is reported as
    unaddressable rather than silently dropped — an engine that
    quietly ignores a failure it cannot fix is worse than one that
    says so.

    `system` says which measuring instrument produced `band_verdicts`.
    It defaults to `RC1_PRIOR`, the world-space bands
    `factory.rc1.targets.band_verdicts` emits, because that is what
    every existing caller feeds it. An RC1G caller must pass
    `RC1G_PIXEL` and gets a different, correctly-keyed table — the two
    systems share several names and mean different things by them.
    """
    system = MeasurementSystem(system)
    eligible = ({Region(r) for r in regions} if regions
                else set(Region))
    proposals, unaddressable = [], []
    for name in band_verdicts["outside_band"]:
        entry = band_verdicts["targets"][name]
        status, spec = _lookup(system, name)
        if status is None:
            unaddressable.append({
                "target": name, "measurement_system": system.value,
                "region": entry["region"],
                "why": "no bounded knob is defined for this target"})
            continue
        if status != "WIRED":
            unaddressable.append({
                "target": name, "measurement_system": system.value,
                "region": entry["region"],
                "status": spec["status"].value,
                "why": spec["why"]})
            continue
        if spec["region"] not in eligible:
            unaddressable.append({
                "target": name, "measurement_system": system.value,
                "region": entry["region"],
                "why": f"{spec['region'].value} is not eligible in "
                       f"this wave"})
            continue
        proposals.append({
            "target": name,
            "measurement_system": system.value,
            "region": spec["region"].value,
            "region_file": spec["file"],
            "knob": spec["knob"],
            "moves": spec["what"],
            "measures": spec["measures"],
            "direction": entry["direction"],
            "observed": entry["observed"],
            "band": [entry["low"], entry["high"]],
            "band_error": entry["band_error"],
            "max_fraction": spec["max_fraction"],
            "sensitivity": spec["measured"]["planning"],
            "sensitivity_per_view": dict(spec["measured"]["per_view"]),
            "one_sided": spec["measured"]["one_sided"],
            "denominator_moves": spec["denominator_moves"],
            "bound_reason": spec["bound_reason"],
        })
    proposals.sort(key=lambda p: (-p["band_error"], p["target"]))
    return proposals, unaddressable


def _needed_fraction(proposal: dict) -> float:
    """How far the OBSERVATION must move, as a fraction of its own
    magnitude, to reach the near edge of the band.

    Divided by `abs(observed)` and not by `observed`, so a NEGATIVE
    quantity — and `chin_projection_over_lower_face_height` is one:
    the chin sits behind the nose tip — still reports "up the number
    line" as a positive fraction. A signed divisor would flip the
    meaning of the whole plan for exactly the quantities whose sign is
    the finding.
    """
    observed = float(proposal["observed"])
    low, high = proposal["band"]
    if observed == 0.0:
        raise CorrectionError(
            f"{proposal['target']} observed zero; a relative "
            f"correction is undefined")
    edge = low if proposal["direction"] == Direction.INCREASE.value \
        else high
    return (edge - observed) / abs(observed)


def plan(proposal: dict, *, overshoot: float = 1.05) -> dict:
    """Decide the actual signed KNOB fraction to apply, clamped.

    The whole correction of this module lives in one line: the knob
    fraction is the needed RATIO fraction divided by the knob's
    MEASURED sensitivity. Sensitivity carries its sign, so the knob's
    direction is read off a measurement instead of being asserted in a
    comment. `ear_base_width` needed an inversion and had none;
    `chin_projection` had one whose comment stated the correct physics
    and whose code did the opposite. Neither can happen here without
    the measurement itself being wrong, and `moves_toward_band` is the
    test that catches that.

    `overshoot` aims slightly past the band edge. It is a small margin
    for the residual nonlinearity of a measured gain — NOT a guess
    about how much the knob buys, which is now measured.
    """
    sensitivity = float(proposal["sensitivity"])
    if sensitivity == 0.0:
        raise CorrectionError(
            f"{proposal['target']} has a measured sensitivity of zero "
            f"to {proposal['knob']!r}; a knob that does not move its "
            f"target may not be planned against")
    needed_ratio = _needed_fraction(proposal) * overshoot
    needed = needed_ratio / sensitivity
    bound = proposal["max_fraction"]
    clamped = max(-bound, min(bound, needed))
    limited = abs(needed) > bound

    stop_reason = StopReason.ARCHITECTURE_LIMIT.value if limited else None
    saturated = None
    one_sided = proposal.get("one_sided")
    if one_sided and clamped < 0.0:
        # the knob was measured to move its target in one direction
        # only; the other branch reads the baseline back
        saturated = one_sided
        stop_reason = StopReason.NO_PROGRESS.value

    return {
        **proposal,
        "needed_ratio_fraction": needed_ratio,
        "needed_fraction": needed,
        "applied_fraction": clamped,
        "clamped": limited,
        "saturated_branch": saturated,
        "stop_reason": stop_reason,
        "note": (
            f"the knob is measured at {sensitivity:+.4f} ratio-fraction "
            f"per knob-fraction, so moving the observation by "
            f"{needed_ratio:+.3f} of itself needs {needed:+.3f} on the "
            f"knob; " + (
                f"the bound is +-{bound:.2f}, so this iteration "
                f"applies {clamped:+.3f} and the rest is left for the "
                f"next one" if limited else
                f"applies {clamped:+.3f} of the current value")
            + (f". REFUSED: this knob only moves its target "
               f"{one_sided}, and the plan asks for the other branch, "
               f"where the measurement reads the baseline back"
               if saturated else "")),
    }


def predicted_observation(planned: dict) -> float:
    """Where the measured sensitivity says the observation will land.

    A linear read of a measured gain, not a promise: the challenger is
    built and measured again regardless. Its job is to make the
    DIRECTION checkable before anything is built.
    """
    observed = float(planned["observed"])
    fraction = float(planned["applied_fraction"])
    sensitivity = float(planned["sensitivity"])
    return observed + abs(observed) * sensitivity * fraction


def moves_toward_band(planned: dict) -> dict:
    """Does this plan move its target TOWARD its band? The missing test.

    A suite of 747 tests was green while `ear_base_width` was wired to
    push `ear_h_over_w` further out of band, because nothing anywhere
    asked this question. It is asked here, and
    `test_corrections.py` asks it of every wired knob.

    Returns the distance to the band before and after, and the verdict.
    `ok` is False for a plan that moves away OR does not move at all —
    "no worse" is not an improvement.
    """
    low, high = planned["band"]

    def distance(value):
        if low is not None and value < low:
            return low - value
        if high is not None and value > high:
            return value - high
        return 0.0

    before = distance(float(planned["observed"]))
    predicted = predicted_observation(planned)
    after = distance(predicted)
    return {
        "target": planned["target"],
        "measurement_system": planned["measurement_system"],
        "knob": planned["knob"],
        "sensitivity": planned["sensitivity"],
        "applied_fraction": planned["applied_fraction"],
        "observed": float(planned["observed"]),
        "predicted": predicted,
        "band": [low, high],
        "distance_before": before,
        "distance_after": after,
        "ok": after < before,
        "reached_band": after == 0.0,
        "basis": "the knob's MEASURED sensitivity, linearised over the "
                 "applied fraction. The challenger is built and "
                 "measured again; this only proves the plan points the "
                 "right way.",
    }


# ---------------------------------------------------------------------
# Applying — to a COPY of the region set, never the canonical one
# ---------------------------------------------------------------------


def _scale_section_component(region: dict, levels, index: int,
                             stations, fraction: float) -> int:
    """Scale one component of chosen stations on chosen levels."""
    moved = 0
    for level in levels:
        rows = region["sections"].get(level)
        if not rows:
            continue
        for station in stations:
            if station >= len(rows):
                continue
            rows[station][index] *= (1.0 + fraction)
            moved += 1
    return moved


#: station indices, matching feline_anatomy.STATIONS
_MIDLINE, _BRIDGE, _FLANK, _WHISKER = 0, 1, 2, 3
_CHEEK_FRONT, _CHEEKBONE, _TEMPLE = 4, 5, 6
_SIDE, _REAR_SIDE, _OCCIPUT = 7, 8, 9

_REAR_STATIONS = (_TEMPLE, _SIDE, _REAR_SIDE, _OCCIPUT)
_MUZZLE_STATIONS = (_BRIDGE, _FLANK, _WHISKER)
_FRONT_STATIONS = (_MIDLINE, _BRIDGE, _FLANK)


def apply_correction(source_dir, target_dir, planned: dict) -> dict:
    """Write a full candidate region set with ONE file changed.

    Every region file is copied so the candidate is a complete,
    self-contained set that `AF_RC1_FELINE_REGION_DIR` can point at;
    only the file this correction owns is modified. The canonical set
    is opened read-only.

    NO KNOB HERE FLIPS A SIGN. Every branch applies `+fraction`
    exactly as planned, and the direction the knob moves its target
    lives in the measured sensitivity `plan()` divided by. The one
    hand-written inversion this function used to carry — `-fraction`
    for `chin_projection`, with a comment stating the correct physics —
    was measured to be backwards: -y is forward, so projecting FURTHER
    means multiplying by (1 + fraction), and negating first retracted
    the chin instead. Measured, f=+0.05 under this convention takes
    `chin_projection_over_lower_face_height` from -0.2139 to -0.1534
    and `chin_projection_mm` from 16.0 to 18.9.
    """
    source = Path(source_dir)
    target = Path(target_dir)
    if target.resolve() == source.resolve():
        raise CorrectionError(
            "refusing to write a correction into the canonical region "
            "set; a challenger builds from its own copy")
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)

    name = planned["region_file"]
    path = target / f"{name}.json"
    region = json.loads(path.read_text(encoding="utf-8"))
    fraction = float(planned["applied_fraction"])
    knob = planned["knob"]
    moved = 0

    if knob == "rear_depth":
        # +y is backward; growing it deepens the skull behind the
        # interface, which is what rear_front_ratio measures
        moved = _scale_section_component(
            region, list(region["sections"]), 1, _REAR_STATIONS,
            fraction)
    elif knob == "eye_aperture_width":
        region["landmarks"]["EYE"]["aperture_width"] *= (1.0 + fraction)
        moved = 1
    elif knob == "eye_aperture_height":
        region["landmarks"]["EYE"]["aperture_height"] *= (1.0 + fraction)
        moved = 1
    elif knob == "ear_base_width":
        region["landmarks"]["EAR"]["base_width"] *= (1.0 + fraction)
        region["landmarks"]["EAR"]["mid_width"] *= (1.0 + fraction)
        moved = 2
    elif knob == "ear_height":
        region["landmarks"]["EAR"]["height"] *= (1.0 + fraction)
        moved = 1
    elif knob == "muzzle_width":
        moved = _scale_section_component(
            region, ["muzzle"], 0, _MUZZLE_STATIONS, fraction)
    elif knob == "chin_projection":
        # -y is forward, so a POSITIVE fraction makes the chin
        # stations more negative and the chin projects further. No
        # inversion: see this function's own docstring.
        moved = _scale_section_component(
            region, ["chin"], 1, _FRONT_STATIONS, fraction)
    elif knob == "cranial_height":
        # The one knob that writes `levels` rather than `sections`.
        # Wired by the Lead at Wave-F integration; the arithmetic
        # belongs to `factory.rc1.cranium_control` and is CALLED here,
        # not restated — the pivot is derived from the region set's own
        # level_order, so re-deriving it in a second place is exactly
        # how the two would drift apart.
        from factory.rc1 import cranium_control
        region["levels"] = cranium_control.planned_levels(source,
                                                          fraction)
        moved = len(region["levels"])
    else:
        raise CorrectionError(f"unknown knob {knob!r}")

    if not moved:
        raise CorrectionError(
            f"correction {knob!r} moved nothing in {name}.json")
    path.write_text(json.dumps(region, indent=2) + "\n",
                    encoding="utf-8")

    record = {
        **planned,
        "algorithm": algorithm("apply_correction", "2.0.0",
                               {"knob": knob,
                                "fraction": fraction}),
        "region_set": str(target),
        "values_moved": moved,
        "files_changed": [f"{name}.json"],
        "canonical_untouched": True,
        "toward_band": moves_toward_band(planned),
    }
    record["digest"] = digest(
        {k: v for k, v in record.items() if k != "digest"})
    return record


def challenger_id(planned: dict) -> str:
    return f"{planned['region']}-{planned['knob']}"


def combine(source_dir, target_dir, planned_list) -> dict:
    """Build one candidate region set carrying SEVERAL corrections.

    Only corrections that touch DIFFERENT region files may be
    combined: two edits to one file are not independent, and stacking
    them would silently compound. That is checked, not assumed.

    A combined challenger is a NEW candidate and must be measured
    again. Independent improvements are not assumed to compose —
    widening the eye apertures and deepening the cranium both move the
    orbital region's surroundings, and whether they still both help
    together is an empirical question. This module measured a sharper
    version of the same point: `rear_depth` at +20% collapses the ear
    root's fore-aft footprint and takes RC1G's `ear_h_over_w` from
    9.09 to 43.27, in a region no cranium correction names.
    """
    planned_list = list(planned_list)
    if len(planned_list) < 2:
        raise CorrectionError(
            "a combination needs at least two corrections")
    files = [p["region_file"] for p in planned_list]
    if len(set(files)) != len(files):
        raise CorrectionError(
            f"corrections {files} touch the same region file more "
            f"than once; those are not independent and may not be "
            f"combined")

    source = Path(source_dir)
    target = Path(target_dir)
    if target.resolve() == source.resolve():
        raise CorrectionError(
            "refusing to write a combination into the canonical "
            "region set")
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)

    applied = []
    for planned in sorted(planned_list, key=lambda p: p["region_file"]):
        # each correction is applied IN PLACE to the growing candidate
        # set, one owned file at a time
        staged = target.parent / f"_stage-{planned['region_file']}"
        record = apply_correction(target, staged, planned)
        shutil.rmtree(target)
        shutil.move(str(staged), str(target))
        applied.append(record)

    combined = {
        "algorithm": algorithm("combine", "1.0.0", {
            "corrections": [p["knob"] for p in planned_list]}),
        "region_set": str(target),
        "corrections": applied,
        "files_changed": sorted(f"{f}.json" for f in files),
        "canonical_untouched": True,
        "must_be_remeasured": True,
        "note": "independent improvements are not assumed to compose; "
                "this is a new candidate and is measured again",
    }
    combined["digest"] = digest(
        {k: v for k, v in combined.items() if k != "digest"})
    return combined
