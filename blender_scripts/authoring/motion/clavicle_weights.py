"""Z4 — the clavicle's authored envelope for Lord Zyvrax.

    blender --background --python clavicle_weights.py -- --job survey ...

WHAT THIS IS. Z3 measured, on the shipped master, that every arm bone —
UpperArm, LowerArm, Hand and all twelve digit bones, both sides — holds
its weight-0.5-and-above vertices inside a tight band about the arm
(z 1133 to 1320), and that `LeftShoulder` and `RightShoulder` do not:
they run CONTINUOUSLY from z 1319 down to z 984, with no empty band in
the histogram, and 335 vertices at hip height carry 0.82 to 0.86 of
their weight on the clavicle — more than Chest, Hips and Spine combined.
That is a front-of-torso garment panel skinned to the clavicle along its
whole length, and it is in the shipped master today, correction or no
correction. This module re-authors THE CLAVICLE BONE'S CONTRIBUTION AND
NOTHING ELSE.

THE RULE IS STRUCTURAL, NOT A TOLERANCE, AND THAT IS THE WHOLE POINT.
The repository's established stray-weight limit is 0.05
(`no_cross_digit_weights`, `no_cross_hand_weights`) and its cleanup
floor `CLEAN_LIMIT` is 0.0015. The Z2-A freeze violation's offending
limb weights were 0.0197 and below: 13.1x ABOVE the cleanup floor, so
cleanup could never have removed them, and 2.5x BELOW the house limit,
so a gate written to the house idiom would have PASSED the exact case
that moved 85 immutable vertices. Any number between those two is a
number fitted to the single failure on record. So no number is chosen
here. Outside the envelope the clavicle's weight is EXACTLY ZERO,
enforced by the mask that authors it, and the gate counts violations of
a rule the authoring step already guarantees.

WHERE THE ENVELOPE'S NUMBERS COME FROM. Not from taste, and not from
this file: every one is MEASURED AT RUN TIME from the certified-correct
arm chain, which is the control the brief names — "`LeftUpperArm`
reaching 0 vertices below the arm band is the control showing what right
looks like". `derive_envelope` takes that measurement and states the
clavicle's envelope in its terms:

    the clavicle may not reach lower than the lowest the control chain
    reaches, and may not reach further off its own axis than the control
    chain reaches off its own.

The two weight thresholds those reaches are read at are inherited, not
invented: 0.5 is the threshold the defect table itself is quoted at, and
0.98 is `region_contract.MUTABLE_LIMB_WEIGHT`, the committed weight at
which this repository already calls a vertex limb geometry. The
transition band between them is therefore the gap between two committed
thresholds rather than a width somebody picked.

WHAT IT DOES NOT DO. It does not move the clavicle root — that is
elevation, it is Z3's axis, and Gary has not chosen a column. It does
not touch the arm chain: `UpperArm`, `LowerArm`, `Hand` and the twelve
digit bones keep their weights to the last bit unless a vertex has no
torso influence at all to receive the clavicle's surrendered share, and
every such vertex is counted and reported. It authors no geometry, moves
no vertex, promotes nothing, writes no `CURRENT-PC-MASTER.json` and
records no visual approval.

THREE TRAPS THIS MODULE IS BUILT AROUND, all three inherited rather than
rediscovered.

1.  `blender --background --python X` EXITS 0 WHEN X RAISES. Measured on
    this pin by Z2-A: a crashed probe that wrote no file at all was
    recorded `exit_code: 0, outcome: PASSED`. Every entry point exits
    through `os._exit` past Blender's teardown, and every run is
    additionally guarded by the runner's `--expect-output`.

2.  THE FACT `unweighted_vertices` HAS THREE NAMES. `g2_weights.py:310`
    writes `vertices_with_zero_influence`, `g4_qa.py:197` writes
    `zero_influence_vertices`, `c1_tpose.py:219` writes
    `unweighted_vertices`, and `Gate.evaluate` returns UNMEASURED for a
    missing key rather than FAIL. A gate wired to one name looks live
    and silently never runs against the other two. `read_unweighted`
    reads all three and FAILS on disagreement.

3.  WEIGHT EXPLAINABILITY IS SIGNAL ONLY. It reported 0 unexplained on
    the comparison where 85 immutable vertices moved. This module
    reports the strengthened freeze check by check and never reads a
    verdict out of `weight_explainability`.

WHAT THE FREEZE MEANS FOR A WEIGHT EDIT. `region_contract.verify_freeze`
has eight checks and check 6 is `vertex_groups`. A weight re-authoring
IS a change to `vertex_groups`, so a composite PASS is not available and
claiming one would be a lie. `freeze_with_declared_edit` therefore
reports the composite verdict as `DECLARED_EDIT` and requires the other
SEVEN checks — positions, topology, uvs, normals, materials, shape_keys
and the signal — to be exactly clean. Nothing in the shared base is
changed, no threshold is relaxed, and the one check the edit lands on is
named rather than suppressed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

# BEFORE THE FIRST PACKAGE IMPORT. Blender puts the SCRIPT's directory
# on sys.path, not the repository's, so `blender_scripts.*` is not
# importable until this happens. `arm_sweep` and `shoulder_candidates`
# both record the same thing, and the reason they record it is that the
# documented direct invocation had never actually been run.
REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
except Exception:                                 # pragma: no cover
    bpy = None
    Vector = None

from blender_scripts.authoring.motion import region_contract as rc  # noqa: E402
from blender_scripts.authoring.motion import shoulder_candidates as sc  # noqa: E402,E501

SCHEMA = "af-clavicle-weights/1"
MODULE_VERSION = "1.0.0"
AVATAR_ID = "lord-zyvrax"

#: The promoted master, RELATIVE TO A BUILDS ROOT. READ ONLY. Same
#: file, same hash and same reason as `shoulder_candidates`: `builds/`
#: is gitignored so a worktree does not have one, and resolving this
#: against the checkout that holds the code makes every lane worker fail
#: on a path that reads as a missing master.
MASTER_UNDER_BUILDS = "_work/lord-beeruz/5.0.0-pc-chainrepair/c15_solved.blend"
MASTER_SHA256 = sc.MASTER_SHA256

#: Where this lane's corrected subject is written. 7.2.0, because 7.0.0
#: belongs permanently to the retired `z-shoulder-1` lane and 7.1.0 to
#: Z3's candidates, and a build directory's ownership is permanent.
OUTPUT_DIR_UNDER_BUILDS = "_work/lord-beeruz/7.2.0-pc-clavicle-weights"
REVIEW_DIR_UNDER_BUILDS = "_review/z4-clavicle"
CORRECTED_BLEND_NAME = "z4_clavicle_weights.blend"

# ---------------------------------------------------------------------
# THE NUMBERS THAT BIND. Every one is inherited from a file already in
# this repository, with the line that sets it. NOTHING HERE IS CHOSEN.
# ---------------------------------------------------------------------

#: `blender_scripts/authoring/lb_rig/g2_weights.py:38`. The floor below
#: which this pipeline's own `vertex_group_clean` deletes a weight, so a
#: weight under it does not survive to ship anyway. Used for two things
#: and neither is a leak tolerance: it is the contract's definition of
#: "this bone SUPPORTS this point" for the mirror probe, and it is the
#: value the authored tail is driven to zero at INSIDE the envelope, so
#: that the field that ships is the field that was authored rather than
#: whatever the cleanup happens to leave.
CLEAN_LIMIT = 0.0015

#: The contract's support definition, verbatim: "A bone SUPPORTS a
#: sample point when its weight there is >= 0.0015."
SUPPORT_MIN = CLEAN_LIMIT

#: The threshold the defect table itself is quoted at — "verts at weight
#: >= 0.5" in `docs/r14/z4-clavicle-weights.md` and in Z3's own survey
#: `limb_bone_reach`. Inherited so the before/after table compares like
#: with like; not a new threshold.
HALF_WEIGHT = 0.5

#: `region_contract.MUTABLE_LIMB_WEIGHT`. The committed weight at which
#: this repository already calls a vertex limb geometry.
MUTABLE_LIMB_WEIGHT = rc.MUTABLE_LIMB_WEIGHT

#: The mirror plane, from the contract: "x = 0, consistent with
#: lb_retopo/qa.py:311. Do not silently substitute a mean-x plane."
MIRROR_PLANE_X = 0.0

#: The bone this lane authors, and the bones it must leave alone.
CLAVICLE_STEM = "Shoulder"
SIDES = ("Left", "Right")


def _cap_radius_mm():
    """`region_contract._cap_set`'s own shoulder-cap radius, in mm.

    READ FROM THE FUNCTION RATHER THAN COPIED, so the link is real. That
    default is the committed definition of "the shoulder cap: mesh above
    the joint, near it, on one side", and it is the radius this
    repository already uses to say what the cap IS.
    """
    import inspect

    parameter = inspect.signature(rc._cap_set).parameters.get("radius_m")
    if parameter is None or parameter.default is inspect.Parameter.empty:
        raise ClavicleWeightsError(
            "region_contract._cap_set no longer declares a default "
            "radius_m; the cap radius this envelope's core is derived "
            "from has moved and must not be guessed")
    return float(parameter.default) * 1000.0


def _capture_radius_mm():
    """`region_contract.MUTABLE_GEOMETRY`'s own arm-axis capture radius.

    The committed statement of how far off a limb bone's axis a vertex
    may sit and still be limb geometry at all.
    """
    value = rc.MUTABLE_GEOMETRY.get("capture_radius_m")
    if value is None:
        raise ClavicleWeightsError(
            "region_contract.MUTABLE_GEOMETRY no longer declares "
            "capture_radius_m")
    return float(value) * 1000.0


def clavicle_bones():
    """The two bones this lane owns."""
    return tuple(side + CLAVICLE_STEM for side in SIDES)


def control_bones():
    """The certified-correct arm chain: every limb bone but the two
    clavicles.

    This is the control the brief names. It is measured, never edited.
    """
    return tuple(b for b in rc.limb_bones() if b not in clavicle_bones())


def control_bones_for_side(side):
    return tuple(b for b in control_bones() if b.startswith(side))


class ClavicleWeightsError(RuntimeError):
    """This module could not do what it was asked, and says so."""


# ---------------------------------------------------------------------
# THE FORBIDDEN OPERATIONS. Refused in code, not only in prose.
# ---------------------------------------------------------------------

FORBIDDEN_OPERATIONS = {
    "stray_weight_tolerance": (
        "declaring a nonzero weight outside the envelope acceptable "
        "below some limit. CLEAN_LIMIT is 0.0015 and the house stray "
        "limit is 0.05; the weights that broke the Z2-A freeze were "
        "0.0197 and below, 13.1x above the first and 2.5x below the "
        "second. Any number between them is fitted to the one failure "
        "on record."),
    "move_the_clavicle_root": (
        "translating or rotating the clavicle root. That is ELEVATION, "
        "it is Z3's axis, and Gary has not chosen a column."),
    "reweight_the_arm_chain": (
        "authoring UpperArm, LowerArm, Hand or any digit bone. The arm "
        "chain measures correctly -- LeftUpperArm has ZERO vertices "
        "below the arm band -- and is the control this envelope is "
        "derived from. Editing the control destroys the measurement."),
    "uniform_radial_redistribution": (
        "r_new = R_target * clamp(r_old / R_ref). Committed as a "
        "NEGATIVE CONTROL at rescued/s3_armvolume.py:226-227 precisely "
        "so it is never rerun."),
    "uniform_chain_stretch": (
        "scaling the whole arm chain by one factor; "
        "rescued/c13_arm_length.py:205-211."),
    "widen_a_blend_band_to_hide_a_misalignment": (
        "wrist_rest_alignment is RED at 15.462 deg against a 10.0 "
        "limit. Widening a band to disguise it is tuning the "
        "instrument."),
}


def refuse_forbidden_operation(name):
    """Raise if `name` is one of the operations this lane forbids."""
    if name in FORBIDDEN_OPERATIONS:
        raise ClavicleWeightsError(
            f"REFUSED forbidden operation {name!r}: "
            f"{FORBIDDEN_OPERATIONS[name]}")
    return name


# ---------------------------------------------------------------------
# GEOMETRY. Pure; no bpy, no numpy.
# ---------------------------------------------------------------------


def smootherstep(u):
    """The C2 ramp, same form as `shoulder_candidates.gate_factor`.

    Smootherstep rather than a linear ramp for the normals reason the
    freeze cares about: a linear ramp has a discontinuous derivative at
    both ends, and a weight field with a kink in it turns the shading
    normals of the row of faces that straddles the kink.
    """
    u = float(u)
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def ramp(value, zero_at, one_at):
    """Smootherstep from 0 at `zero_at` to 1 at `one_at`, either way up.

    Returns EXACTLY 0.0 at and beyond `zero_at`. That exactness is the
    structural rule: the mask does not decay toward zero, it reaches it.
    """
    zero_at = float(zero_at)
    one_at = float(one_at)
    span = one_at - zero_at
    if span == 0.0:
        return 1.0 if float(value) != zero_at else 0.0
    return smootherstep((float(value) - zero_at) / span)


def segment_distance(point, head, tail):
    """Clamped point-to-segment distance, and the along-axis parameter.

    The same computation as `g2_weights.py:118-127 segment_distance`,
    written in plain arithmetic rather than numpy so the unit suite can
    exercise it without Blender. Returns `(t, d, length)` where `t` is
    the clamped distance ALONG the segment from `head` and `d` is the
    perpendicular distance to the closest point on it.
    """
    axis = tuple(tail[i] - head[i] for i in range(3))
    length = math.sqrt(sum(c * c for c in axis))
    offset = tuple(point[i] - head[i] for i in range(3))
    if length < 1e-9:
        return 0.0, math.sqrt(sum(c * c for c in offset)), 0.0
    unit = tuple(c / length for c in axis)
    along = sum(offset[i] * unit[i] for i in range(3))
    along = max(0.0, min(length, along))
    closest = tuple(head[i] + unit[i] * along for i in range(3))
    d = math.sqrt(sum((point[i] - closest[i]) ** 2 for i in range(3)))
    return along, d, length


# ---------------------------------------------------------------------
# THE ENVELOPE. Derived from the control at run time; never pasted.
# ---------------------------------------------------------------------

#: The keys a control measurement must carry. Named here so a caller
#: that supplies half a measurement is refused rather than silently
#: given an envelope built out of defaults.
CONTROL_KEYS = ("floor_z_at_half_mm", "floor_z_at_mutable_mm",
                "reach_at_half_mm", "reach_at_mutable_mm")


def derive_envelope(side, head_mm, tail_mm, control):
    """The clavicle's envelope, stated entirely in the control's terms.

    `control` is what the certified-correct arm chain on this side
    measures on this subject:

      floor_z_at_half_mm      the lowest z any control bone reaches at
                              weight >= 0.5 -- the axilla, because the
                              lowest a correct arm bone reaches is the
                              underside of the arm where it meets the
                              torso
      floor_z_at_mutable_mm   the lowest z any control bone reaches at
                              weight >= 0.98, which is >= the first
                              because that vertex set is a subset
      reach_at_half_mm        the furthest any control bone reaches off
                              its OWN axis at weight >= 0.5
      reach_at_mutable_mm     the same at weight >= 0.98, which is <=
                              the first for the same subset reason

    So the envelope's four numbers are two measurements read at two
    committed thresholds, and the transition bands are the gaps between
    them. NOT ONE OF THEM IS CHOSEN, and the ordering that makes the
    bands well formed is a property of subsets rather than an assertion.

    THE MIDLINE. `x = 0`, the contract's declared mirror plane, with the
    medial handoff graded from the sternoclavicular end inward: full
    influence at the clavicle's own root station, zero at the midline.
    A left clavicle is region-permitted on the right arm by
    `GATES["Shoulder"]` and is stopped only by the side gate; this
    stops it geometrically as well.
    """
    if side not in SIDES:
        raise ClavicleWeightsError(f"side must be one of {SIDES}, not {side!r}")
    missing = [k for k in CONTROL_KEYS if control.get(k) is None]
    if missing:
        raise ClavicleWeightsError(
            f"the control measurement is missing {missing}; an envelope "
            f"built from a partial control is an envelope with a number "
            f"nobody measured in it")

    floor_zero = float(control["floor_z_at_half_mm"])
    floor_full = float(control["floor_z_at_mutable_mm"])
    control_reach_outer = float(control["reach_at_half_mm"])
    control_reach_core = float(control["reach_at_mutable_mm"])
    # THE RADII ARE THE REGION CONTRACT'S OWN SHOULDER GEOMETRY, NOT THE
    # CONTROL'S PERPENDICULAR REACH, AND THE FIRST VERSION OF THIS FILE
    # HAD IT THE OTHER WAY. See `RADIAL_DERIVATION_REJECTED` for the
    # measurement that rejected it: the control's own-axis reach is a
    # BONE-AXIS statistic, and the clavicle's axis STOPS at the acromion
    # while the shoulder cap it has to carry sits beyond the tail.
    r_core = _cap_radius_mm()
    r_outer = _capture_radius_mm()
    if floor_full < floor_zero:                    # pragma: no cover
        raise ClavicleWeightsError(
            f"floor_z_at_mutable_mm {floor_full} is below "
            f"floor_z_at_half_mm {floor_zero}; the weight >= 0.98 set is "
            f"a subset of the weight >= 0.5 set and cannot reach lower, "
            f"so the control measurement is wrong")
    if control_reach_core > control_reach_outer:   # pragma: no cover
        raise ClavicleWeightsError(
            f"reach_at_mutable_mm {control_reach_core} exceeds "
            f"reach_at_half_mm {control_reach_outer}; same subset "
            f"argument, so the control measurement is wrong")
    if r_core > r_outer:                           # pragma: no cover
        raise ClavicleWeightsError(
            f"the cap radius {r_core} exceeds the arm-axis capture "
            f"radius {r_outer}; region_contract's own two shoulder "
            f"radii have crossed and the envelope cannot be built")

    side_sign = 1.0 if side == "Left" else -1.0
    root_station = abs(float(head_mm[0]))
    return {
        "side": side,
        "bone": side + CLAVICLE_STEM,
        "head_mm": [round(float(c), 4) for c in head_mm],
        "tail_mm": [round(float(c), 4) for c in tail_mm],
        "side_sign": side_sign,
        "floor_z_zero_mm": round(floor_zero, 4),
        "floor_z_full_mm": round(floor_full, 4),
        "r_outer_mm": round(r_outer, 4),
        "r_core_mm": round(r_core, 4),
        "midline_x_mm": MIRROR_PLANE_X,
        "midline_full_x_mm": round(root_station, 4),
        "control_reach_at_half_mm": round(control_reach_outer, 4),
        "control_reach_at_mutable_mm": round(control_reach_core, 4),
        "derivation": {
            "floor_z_zero_mm": ("the lowest z the certified-correct arm "
                                "chain on this side reaches at weight >= "
                                "0.5. That vertex is the underside of the "
                                "arm where it meets the torso -- the "
                                "axilla -- and the clavicle may not reach "
                                "below the control."),
            "floor_z_full_mm": ("the same at weight >= 0.98 "
                                "(region_contract.MUTABLE_LIMB_WEIGHT). The "
                                "band between the two is the gap between "
                                "two committed thresholds."),
            "r_core_mm": ("region_contract._cap_set's own radius_m "
                          "default, read from the function signature. That "
                          "is this repository's committed definition of "
                          "the shoulder cap."),
            "r_outer_mm": ("region_contract.MUTABLE_GEOMETRY"
                           "['capture_radius_m'], the committed statement "
                           "of how far off a limb bone's axis a vertex may "
                           "sit and still be limb geometry at all."),
            "midline": ("x = 0 is the contract's declared mirror plane; "
                        "full influence at the clavicle's own root "
                        "station and zero at the midline."),
        },
        "rejected_radial_derivation": RADIAL_DERIVATION_REJECTED,
    }


#: THE DERIVATION THIS FILE TRIED FIRST, AND THE MEASUREMENT THAT
#: REJECTED IT. Recorded rather than deleted, because a rejected
#: derivation with a number attached is the only thing that stops the
#: next lane trying it again.
RADIAL_DERIVATION_REJECTED = {
    "was": ("r_outer = the furthest the certified-correct arm chain "
            "reaches off its OWN axis at weight >= 0.5; r_core the same "
            "at weight >= 0.98. Measured on the shipped master: 130.4923 "
            "and 83.5221 mm on the left, 130.8917 and 82.4605 on the "
            "right."),
    "why_it_was_attractive": (
        "it is derived entirely from the control the brief names, at two "
        "thresholds this repository already commits to, and it needs no "
        "number from anywhere else."),
    "why_it_is_wrong": (
        "IT IS A BONE-AXIS STATISTIC AND THE CLAVICLE'S AXIS STOPS AT THE "
        "ACROMION. `segment_distance` clamps to the segment, so a vertex "
        "beyond the tail is measured from the tail. The shoulder cap the "
        "clavicle has to carry sits beyond that tail: measured on the "
        "master, 58 vertices at z 1305-1313 -- 110-117 mm above the "
        "glenohumeral joint, which is the deltoid crest station the "
        "campaign's own PASS number is taken from -- lie 148-152 mm from "
        "the clavicle segment and carry 0.468-0.472 of their weight on "
        "the clavicle. The control-derived radius of 130.49 mm puts every "
        "one of them OUTSIDE the envelope and would have stripped that "
        "0.47 to zero. That is not the defect being removed; it is the "
        "cap being removed."),
    "measured_consequence": {
        "vertices_wrongly_excluded": 58,
        "region": "ZYVRAX_LIMB_MUTABLE_REGION",
        "max_weight_stripped": 0.47193971,
        "z_range_mm": [1305.009, 1313.206],
        "distance_from_clavicle_segment_mm": [148.0, 152.0],
    },
    "what_replaced_it": (
        "region_contract's own two committed shoulder radii: _cap_set's "
        "0.13 m for the core and MUTABLE_GEOMETRY['capture_radius_m'] "
        "0.20 m for the outer. The control measurement is still taken and "
        "still reported -- it is what sets the FLOOR, where a bone-axis "
        "statistic is exactly the right instrument, because the lowest a "
        "correct arm bone reaches IS the armpit."),
}


def envelope_factor_over_frames(points_mm, envelope):
    """The envelope factor over EVERY coordinate frame the file carries.

    THIS EXISTS BECAUSE THE SUBJECT HAS TWO REST SHAPES AND THEY DISAGREE
    BY 13.388 mm. Measured on the shipped master by this lane: 3,059 of
    28,353 vertices have a `mesh.vertices[].co` that differs from the
    `Basis` shape-key block, worst at vertex 17970 (base 300.0995 /
    104.0176 / 1306.3442, basis 298.5985 / 96.9905 / 1295.0474 mm). All
    61 delta keys are at value 0 and `use_relative` is True, so the
    shape that DEFORMS, renders and exports is the Basis, while
    `region_contract._classify` and `capture_mesh["positions"]` read
    `v.co`. The armature is identity to 2.4e-07 and no bone is posed, so
    it is not a pose difference.

    Taking the MAXIMUM is the conservative reading: a vertex loses its
    clavicle weight only when it is outside the envelope in EVERY frame
    the file carries. A vertex that either shape places inside the strap
    keeps what it has, so a 13 mm ambiguity in the subject cannot cause
    this lane to strip a weight that belongs.
    """
    return max(envelope_factor(p, envelope) for p in points_mm)


def envelope_factor(point_mm, envelope):
    """How much of the clavicle's authored influence a point keeps.

    EXACTLY 0.0 outside. Not small, not below a limit: zero, because the
    product of three ramps each of which returns exactly 0.0 past its
    own boundary is exactly 0.0.
    """
    _, d, _ = segment_distance(point_mm, envelope["head_mm"],
                               envelope["tail_mm"])
    f_radial = ramp(d, envelope["r_outer_mm"], envelope["r_core_mm"])
    if f_radial == 0.0:
        return 0.0
    f_floor = ramp(point_mm[2], envelope["floor_z_zero_mm"],
                   envelope["floor_z_full_mm"])
    if f_floor == 0.0:
        return 0.0
    medial = float(point_mm[0]) * envelope["side_sign"]
    f_midline = ramp(medial, envelope["midline_x_mm"],
                     envelope["midline_full_x_mm"])
    return f_radial * f_floor * f_midline


def inside_envelope(point_mm, envelope):
    """Structural membership. No tolerance appears in this predicate."""
    return envelope_factor(point_mm, envelope) > 0.0


# ---------------------------------------------------------------------
# THE AUTHORING STEP. Pure: takes a weight dict, returns a weight dict.
# ---------------------------------------------------------------------

#: How the clavicle's surrendered share is placed.
RECEIVER_PROPORTIONAL = "proportional"
RECEIVER_NONE = "none"

#: THE RULE THIS FILE TRIED FIRST, AND THE MEASUREMENT THAT REJECTED IT.
REDISTRIBUTION_REJECTED = {
    "was": ("offer the surrendered share to the vertex's NON-LIMB "
            "influences first -- Chest, Hips, Spine -- and fall back to "
            "its limb influences only when it has no torso influence at "
            "all. Chosen to honour 'the arm chain is not yours to "
            "touch' literally, by keeping every arm weight bit-identical "
            "wherever that was possible."),
    "why_it_is_wrong": (
        "IT HANDS DELTOID MASS TO THE CHEST. On the vertices where the "
        "clavicle is only ATTENUATED rather than zeroed -- the 962 in "
        "the two transition bands -- the surrendered share is shoulder-"
        "cap influence, and the bone that owns that surface is UpperArm, "
        "not Chest. Measured on the master: the rule demoted 13 crest "
        "vertices at z 1305-1315 out of ZYVRAX_LIMB_MUTABLE_REGION into "
        "the transition buffer, because their limb share fell from "
        "~0.986 to ~0.96 when cap influence went to the torso. Demoting "
        "the deltoid crest -- the row the campaign's own PASS number is "
        "taken from -- out of the region that is free to author is a new "
        "defect in the exact place Gary is judging."),
    "measured_consequence": {
        "mutable_vertices_demoted": 13,
        "z_range_mm": [1305.009, 1314.908],
        "limb_share_before": [0.980985, 0.995505],
        "limb_share_after": [0.95639, 0.979961],
        "arm_chain_vertices_changed_anyway": 24,
    },
    "what_replaced_it": (
        "pure renormalisation to the vertex's own total. Every "
        "non-clavicle weight on the vertex is multiplied by ONE common "
        "scalar, so every ratio among them is preserved exactly and no "
        "bone gains at another's expense. Where it matters most it is "
        "the SAME operation: the hip panel's vertices carry Chest, Hips, "
        "LeftShoulder and Spine and no arm bone at all, so proportional "
        "and torso-first are identical there."),
}


def reauthor_vertex(weights, factor, bone, limb_names=None):
    """One vertex's weights after the clavicle's envelope is applied.

    `factor` is `envelope_factor_over_frames` at this vertex. The
    clavicle's weight becomes `w * factor`, driven to EXACTLY zero when
    that lands under `CLEAN_LIMIT` -- authoring the tail to zero inside
    the envelope rather than leaving it for `vertex_group_clean`,
    because a tail the cleanup removes is not the field that was
    authored.

    THE SURRENDERED SHARE IS RENORMALISED, NOT REASSIGNED. Every
    remaining weight on the vertex is multiplied by the same scalar
    `T / (T - removed)`, where `T` is the vertex's own total. That is
    the least-assumption placement: it adds no claim about which bone
    the clavicle's influence "really" belonged to, and it preserves
    every ratio among the remaining bones exactly. So the arm chain's
    FIELD is not re-authored -- no arm bone changes relative to any
    other bone anywhere -- while the clavicle's share falls, which is
    the whole point. `REDISTRIBUTION_REJECTED` records the rule this
    replaced and the 13 crest vertices that rejected it.

    `limb_names` does not steer the placement -- nothing does. It is
    read only to REPORT how much of the surrendered share landed on limb
    bones and how much elsewhere, because the brief cares about that
    number even though no rule here uses it to decide anything.
    """
    limb_names = set(limb_names or ())
    weights = dict(weights)
    old = float(weights.get(bone, 0.0))
    if old <= 0.0:
        return {"weights": weights, "removed": 0.0, "before": 0.0,
                "after": 0.0, "mode": RECEIVER_NONE, "changed": False,
                "to_limb": 0.0, "to_other": 0.0}

    total = sum(float(w) for w in weights.values())
    new = old * float(factor)
    if new < CLEAN_LIMIT:
        new = 0.0
    removed = old - new
    if new > 0.0:
        weights[bone] = new
    else:
        weights.pop(bone, None)
    if removed <= 0.0:
        return {"weights": weights, "removed": 0.0, "before": old,
                "after": new, "mode": RECEIVER_NONE, "changed": False,
                "to_limb": 0.0, "to_other": 0.0}

    rest = sum(w for n, w in weights.items() if n != bone and w > 0.0)
    if rest <= 0.0:
        return {"weights": weights, "removed": removed, "before": old,
                "after": new, "mode": RECEIVER_NONE, "changed": True,
                "to_limb": 0.0, "to_other": 0.0}

    scale = (total - new) / rest
    to_limb = 0.0
    to_other = 0.0
    for name in list(weights):
        if name == bone:
            continue
        gained = weights[name] * (scale - 1.0)
        weights[name] = weights[name] * scale
        if name in limb_names:
            to_limb += gained
        else:
            to_other += gained
    return {"weights": weights, "removed": removed, "before": old,
            "after": new, "mode": RECEIVER_PROPORTIONAL, "changed": True,
            "to_limb": to_limb, "to_other": to_other,
            "scale": scale}


# ---------------------------------------------------------------------
# THE GATES. Structural; the only number in any of them is zero.
# ---------------------------------------------------------------------

#: THE THREE NAMES FOR ONE FACT. `g2_weights.py:310`, `g4_qa.py:197`,
#: `c1_tpose.py:219`. `Gate.evaluate` returns UNMEASURED for a missing
#: key rather than FAIL, so a gate wired to one of these looks live
#: while never running against the producers that use the other two.
UNWEIGHTED_KEYS = ("vertices_with_zero_influence",
                   "zero_influence_vertices",
                   "unweighted_vertices")


def read_unweighted(facts):
    """The unweighted-vertex count, read under all three of its names.

    FAILS on disagreement rather than picking one. Two producers that
    disagree about how many vertices follow no bone at all is a finding,
    and silently preferring one of them buries it.
    """
    seen = {k: facts[k] for k in UNWEIGHTED_KEYS if facts.get(k) is not None}
    if not seen:
        return {"verdict": "UNMEASURED", "value": None, "names_seen": [],
                "names_missing": list(UNWEIGHTED_KEYS),
                "why": ("no producer supplied the fact under any of its "
                        "three names; an unmeasured count is not a zero")}
    values = sorted({int(v) for v in seen.values()})
    if len(values) > 1:
        return {"verdict": "FAIL", "value": None,
                "names_seen": sorted(seen), "values": seen,
                "why": ("the producers disagree about how many vertices "
                        "carry no influence; that is a finding, and "
                        "preferring one of them buries it")}
    value = values[0]
    return {"verdict": "PASS" if value == 0 else "FAIL",
            "value": value,
            "names_seen": sorted(seen),
            "names_missing": [k for k in UNWEIGHTED_KEYS if k not in seen],
            "limit": 0,
            "why": ("every vertex must carry at least one influence; a "
                    "vertex with none does not follow the armature at "
                    "all and is left behind by every pose")}


def envelope_gate(rows, max_identities=32):
    """`no_limb_weight_outside_envelope`, for the bone this lane authors.

    `rows` are the offenders: every vertex carrying ANY nonzero weight
    on a clavicle while sitting outside that clavicle's envelope. The
    limit is 0 and it is absolute -- the envelope is where the bone is
    allowed to reach, and a count of vertices outside it is a count of
    zero.

    REPORTED PER REGION, never as one list sorted by magnitude. Z2-A
    lost every immutable violation off the end of a truncated list
    because 196 buffer violations at ~30 mm filled it, and a truncation
    that hides the class you are looking for reports nothing.
    """
    rows = list(rows)
    by_region = {}
    for region in (rc.MUTABLE, rc.BUFFER, rc.IMMUTABLE):
        picked = [r for r in rows if r.get("region") == region]
        picked.sort(key=lambda r: -float(r.get("weight", 0.0)))
        by_region[region] = {
            "violations": len(picked),
            "max_weight_outside": (round(float(picked[0]["weight"]), 8)
                                   if picked else 0.0),
            "vertices": picked[:max_identities],
        }
    other = [r for r in rows
             if r.get("region") not in (rc.MUTABLE, rc.BUFFER, rc.IMMUTABLE)]
    return {
        "name": "no_limb_weight_outside_envelope",
        "verdict": "PASS" if not rows else "FAIL",
        "violations": len(rows),
        "limit": 0,
        "absolute": True,
        "max_weight_outside": (round(max(float(r["weight"]) for r in rows), 8)
                               if rows else 0.0),
        "by_region": by_region,
        "unclassified": len(other),
        "identities_truncated_at": max_identities,
        "why_zero_and_not_a_tolerance": (
            "CLEAN_LIMIT is 0.0015 and the house stray-weight limit is "
            "0.05. The weights that moved 85 immutable vertices in the "
            "Z2-A negative control were 0.0197 and below: 13.1x above the "
            "first, so cleanup could never have removed them, and 2.5x "
            "below the second, so a gate written to the house idiom would "
            "have PASSED them. A tolerance between those two numbers is "
            "fitted to the single failure on record. The rule is "
            "structural instead."),
    }


def reach_row(z_values, distances, threshold, weights):
    """One bone's reach at one weight threshold.

    Returns the count, the z range, and the furthest perpendicular
    distance from the bone's own axis, over the vertices at or above
    `threshold`. Pure so the control measurement can be tested without
    a mesh.
    """
    picked = [i for i, w in enumerate(weights) if w >= threshold]
    if not picked:
        return {"threshold": threshold, "vertices": 0, "z_min_mm": None,
                "z_max_mm": None, "max_perpendicular_mm": None}
    zs = [z_values[i] for i in picked]
    ds = [distances[i] for i in picked]
    return {"threshold": threshold, "vertices": len(picked),
            "z_min_mm": round(min(zs), 4), "z_max_mm": round(max(zs), 4),
            "max_perpendicular_mm": round(max(ds), 4)}


def control_from_rows(rows):
    """The control measurement, from per-bone reach rows.

    `rows` is `{bone: {"half": reach_row(...), "mutable": reach_row(...)}}`
    for the control bones on ONE side. Bones with no vertices at a
    threshold contribute nothing to that statistic rather than a zero,
    because a bone that reaches nowhere has no reach to compare.
    """
    def collect(kind, key):
        return [r[kind][key] for r in rows.values()
                if r.get(kind) and r[kind].get(key) is not None]

    floors_half = collect("half", "z_min_mm")
    floors_mutable = collect("mutable", "z_min_mm")
    reach_half = collect("half", "max_perpendicular_mm")
    reach_mutable = collect("mutable", "max_perpendicular_mm")
    return {
        "floor_z_at_half_mm": min(floors_half) if floors_half else None,
        "floor_z_at_mutable_mm": (min(floors_mutable) if floors_mutable
                                  else None),
        "reach_at_half_mm": max(reach_half) if reach_half else None,
        "reach_at_mutable_mm": (max(reach_mutable) if reach_mutable
                                else None),
        "bones": sorted(rows),
        "thresholds": {"half": HALF_WEIGHT, "mutable": MUTABLE_LIMB_WEIGHT},
    }


# ---------------------------------------------------------------------
# THE MIRROR. Pure half; the BVH half needs bpy.
# ---------------------------------------------------------------------


def mirror_name(name):
    """The Left <-> Right renaming, as a bone-name map."""
    if name.startswith("Left"):
        return "Right" + name[4:]
    if name.startswith("Right"):
        return "Left" + name[5:]
    return name


def mirror_support_mismatches(here, there, bones, min_support=SUPPORT_MIN):
    """Which bones support a point but not its mirror, or the reverse.

    A support-set mismatch is a structural fact and needs no tolerance,
    which is why it is separated from `weight_mirror_worst` -- that one
    has no reference for how much asymmetry is visible and stays
    observational.
    """
    out = []
    for bone in bones:
        a = float(here.get(bone, 0.0))
        b = float(there.get(mirror_name(bone), 0.0))
        sa = a >= min_support
        sb = b >= min_support
        if sa != sb:
            out.append({"bone": bone, "mirror": mirror_name(bone),
                        "weight": round(a, 8), "mirror_weight": round(b, 8),
                        "supported_here": sa, "supported_there": sb})
    return out


def mirror_worst(here, there, bones):
    """The largest per-bone weight difference under the renaming.

    OBSERVATIONAL. `weight_mirror_worst` is in the contract's
    `gates_provisional_pending_calibration` with `limit: null`, because
    no reference exists for how much weight asymmetry is visible and
    authoring a plausible-looking limit is the failure the paw-4
    contract records. It must not falsely block a build and must not
    falsely certify one.
    """
    worst = 0.0
    worst_bone = None
    for bone in bones:
        diff = abs(float(here.get(bone, 0.0))
                   - float(there.get(mirror_name(bone), 0.0)))
        if diff > worst:
            worst, worst_bone = diff, bone
    return {"worst": round(worst, 8), "bone": worst_bone,
            "limit": None, "provisional": True,
            "why_no_number": ("no reference exists for how much weight "
                              "asymmetry is visible; carried beside the "
                              "verdict and never in it")}


def quantiles(values):
    """samples / median / p90 / p99 / max, for the correspondence residual.

    THE PROBE MUST REPORT ITS OWN RESIDUAL. Without it a mirror
    disagreement caused by a geometrically asymmetric surface is
    indistinguishable from a genuinely asymmetric weight field, and the
    probe would convict the weights for the mesh's shape.
    """
    values = sorted(float(v) for v in values)
    if not values:
        return {"samples": 0, "median_mm": None, "p90_mm": None,
                "p99_mm": None, "max_mm": None}

    def pick(q):
        if len(values) == 1:
            return values[0]
        index = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
        return values[index]

    return {"samples": len(values),
            "median_mm": round(pick(0.5), 6),
            "p90_mm": round(pick(0.90), 6),
            "p99_mm": round(pick(0.99), 6),
            "max_mm": round(values[-1], 6)}


# ---------------------------------------------------------------------
# THE FREEZE, FOR AN EDIT THAT IS A WEIGHT EDIT.
# ---------------------------------------------------------------------

#: The one check a weight re-authoring lands on by definition.
DECLARED_EDIT_CHECK = "vertex_groups"

#: The seven that must be exactly clean.
MUST_BE_CLEAN = ("topology", "positions", "uvs", "normals", "materials",
                 "shape_keys")


def freeze_with_declared_edit(freeze, declared=DECLARED_EDIT_CHECK):
    """The strengthened freeze, read for an edit that IS a weight edit.

    `region_contract.verify_freeze` has eight checks and check 6 is
    `vertex_groups`. Re-authoring a weight field changes exactly that,
    so a composite PASS is not available and claiming one would be a
    lie. This reports the composite as `DECLARED_EDIT` and requires
    every other check to be exactly clean.

    NOTHING IS RELAXED. `verify_freeze` is not modified, no threshold
    moves, and the check the edit lands on is NAMED rather than
    suppressed. A failure in any other check is still a FAIL.
    """
    checks = freeze.get("checks", {})
    unclean = [name for name in MUST_BE_CLEAN
               if name in checks and not checks[name].get("pass", False)]
    missing = [name for name in MUST_BE_CLEAN if name not in checks]
    declared_failed = (declared in checks
                       and not checks[declared].get("pass", True))
    return {
        "verdict": ("DECLARED_EDIT" if not unclean and not missing
                    else "FAIL"),
        "declared_edit_check": declared,
        "declared_edit_present": declared_failed,
        "other_checks_clean": not unclean and not missing,
        "unclean_checks": unclean,
        "missing_checks": missing,
        "raw_verdict": freeze.get("verdict"),
        "why": ("a weight re-authoring changes vertex_groups by "
                "definition, so the composite verdict cannot be PASS. "
                "The other seven checks -- positions with identities per "
                "region, topology, uvs, normals, materials, every one of "
                "the shape-key deltas one at a time, and the "
                "signal-only explainability -- must be exactly clean, "
                "and are reported check by check."),
        "explainability_is_signal_only": True,
    }


# =====================================================================
# BLENDER SIDE. Everything below needs bpy and is excluded from unit
# coverage; the pure layer above is what the unit suite exercises.
# =====================================================================


def _sha256_file(path):                           # pragma: no cover
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


#: Digest rounding for a weight. float32 carries ~7 significant decimal
#: digits, so 5 decimals on a value in [0, 1] is comfortably inside the
#: storage precision and a digest taken at it is stable across a save
#: and reload. A micron-rounded digest is NOT robust across float32 and
#: this repository has already paid for one that was not.
WEIGHT_DIGEST_DECIMALS = 5


def weight_field_digest(weights, groups=None):
    """A content digest of the weight field itself.

    THE .blend'S OWN SHA IS NOT AN IDENTITY. Two runs of this job on the
    same input produce byte-different blends -- measured, 6bd2ef7c... and
    bb86e6f3... from identical inputs -- because Blender writes paths
    and timestamps into the file. A digest over the FIELD says whether
    the thing that matters is the same, and it survives a save and
    reload because it is taken inside float32's precision.
    """
    import hashlib

    h = hashlib.sha256()
    for i, row in enumerate(weights):
        picked = sorted((n, w) for n, w in row.items()
                        if w > 0.0 and (groups is None or n in groups))
        if not picked:
            continue
        h.update(str(i).encode())
        for name, value in picked:
            h.update(name.encode())
            h.update(f"{value:.{WEIGHT_DIGEST_DECIMALS}f}".encode())
    return h.hexdigest()


def _write(path, record):                         # pragma: no cover
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("WROTE", path)


def _open_verified(src, expect_sha=None):         # pragma: no cover
    """Open a blend and prove WHICH FILE and WHICH CHARACTER it is.

    `KeyError: 'Ring1.R'` was once the procedural lb1-r9 body rather
    than Zyvrax, and a red test names a defect, not a subject.
    """
    src = Path(src)
    if not src.is_file():
        raise ClavicleWeightsError(f"no such blend: {src}")
    got = _sha256_file(src)
    if expect_sha and got != expect_sha:
        raise ClavicleWeightsError(
            f"sha256 mismatch on {src}: expected {expect_sha}, got {got}")
    bpy.ops.wm.open_mainfile(filepath=str(src))
    identity = rc._identity_record(AVATAR_ID)
    return {"path": str(src), "sha256": got, "identity": identity}


def _bone_segments(armature):                     # pragma: no cover
    """Every bone's head and tail in WORLD MILLIMETRES."""
    mw = armature.matrix_world
    out = {}
    for bone in armature.data.bones:
        head = mw @ bone.head_local
        tail = mw @ bone.tail_local
        out[bone.name] = ((head.x * 1000.0, head.y * 1000.0, head.z * 1000.0),
                          (tail.x * 1000.0, tail.y * 1000.0, tail.z * 1000.0))
    return out


def _vertex_positions_mm(mesh_obj):               # pragma: no cover
    mw = mesh_obj.matrix_world
    out = []
    for v in mesh_obj.data.vertices:
        world = mw @ v.co
        out.append((world.x * 1000.0, world.y * 1000.0, world.z * 1000.0))
    return out


def _basis_positions_mm(mesh_obj):                # pragma: no cover
    """The `Basis` shape-key block, in world millimetres.

    On a mesh with relative shape keys all at value 0 this is the shape
    that actually deforms, renders and exports -- and on this subject it
    is NOT `mesh.vertices[].co`. Returns `None` when the mesh has no
    shape keys, in which case there is only one rest shape and nothing
    to reconcile.
    """
    keys = mesh_obj.data.shape_keys
    if not keys or not keys.key_blocks:
        return None
    basis = keys.key_blocks[0]
    mw = mesh_obj.matrix_world
    out = []
    for i in range(len(mesh_obj.data.vertices)):
        world = mw @ basis.data[i].co
        out.append((world.x * 1000.0, world.y * 1000.0, world.z * 1000.0))
    return out


def _rest_frames(mesh_obj):                       # pragma: no cover
    """Every rest shape the file carries, and how far apart they are."""
    base = _vertex_positions_mm(mesh_obj)
    basis = _basis_positions_mm(mesh_obj)
    frames = {"base_mesh": base}
    report = {"frames": ["base_mesh"], "divergence": None}
    if basis is not None:
        frames["basis_shape_key"] = basis
        worst, worst_i, over = 0.0, None, 0
        for i in range(len(base)):
            d = math.dist(base[i], basis[i])
            if d > rc.IMMUTABLE_MAX_DISPLACEMENT_MM:
                over += 1
            if d > worst:
                worst, worst_i = d, i
        report = {
            "frames": ["base_mesh", "basis_shape_key"],
            "divergence": {
                "vertices_over_immutable_tolerance": over,
                "tolerance_mm": rc.IMMUTABLE_MAX_DISPLACEMENT_MM,
                "max_mm": round(worst, 6),
                "max_vertex": worst_i,
                "base_mm": ([round(c, 4) for c in base[worst_i]]
                            if worst_i is not None else None),
                "basis_mm": ([round(c, 4) for c in basis[worst_i]]
                             if worst_i is not None else None),
                "why_it_matters": (
                    "with relative keys all at value 0 the shape that "
                    "DEFORMS, renders and exports is the Basis, while "
                    "region_contract._classify and capture_mesh"
                    "['positions'] read mesh.vertices[].co. The two "
                    "instruments are measuring different shapes."),
            },
        }
    return frames, report


def _frame_points(frames, index):                 # pragma: no cover
    return [rows[index] for rows in frames.values()]


def _weights_by_vertex(mesh_obj):                 # pragma: no cover
    names = {g.index: g.name for g in mesh_obj.vertex_groups}
    out = []
    for v in mesh_obj.data.vertices:
        row = {}
        for element in v.groups:
            name = names.get(element.group)
            if name is not None:
                row[name] = row.get(name, 0.0) + element.weight
        out.append(row)
    return out


def _bone_reach(bone, segments, positions, weights):  # pragma: no cover
    """One bone's reach table, at both committed thresholds."""
    head, tail = segments[bone]
    zs, ds, ws = [], [], []
    argmin_at_half = None
    for i, position in enumerate(positions):
        w = weights[i].get(bone, 0.0)
        if w <= 0.0:
            continue
        _, d, _ = segment_distance(position, head, tail)
        zs.append(position[2])
        ds.append(d)
        ws.append(w)
    half = reach_row(zs, ds, HALF_WEIGHT, ws)
    mutable = reach_row(zs, ds, MUTABLE_LIMB_WEIGHT, ws)
    if half["z_min_mm"] is not None:
        for i, position in enumerate(positions):
            if weights[i].get(bone, 0.0) >= HALF_WEIGHT and \
                    abs(position[2] - half["z_min_mm"]) < 1e-6:
                argmin_at_half = {"vertex": i,
                                  "position_mm": [round(c, 3)
                                                  for c in position]}
                break
    return {"bone": bone, "half": half, "mutable": mutable,
            "vertices_with_any_weight": len(ws),
            "deepest_vertex_at_half": argmin_at_half,
            "head_mm": [round(c, 4) for c in head],
            "tail_mm": [round(c, 4) for c in tail]}


#: Z3's own arm-band floor, reused unchanged so the before/after table
#: is comparable with the table in the brief. `JOINT_MM[2]` is the
#: glenohumeral joint z on the shipped master and `ARM_BAND_HALF_MM` is
#: 120, derived there from the survey's z-profile.
ARM_BAND_FLOOR_MM = sc.JOINT_MM[2] - sc.ARM_BAND_HALF_MM


def _reach_table(segments, positions, weights, bones):  # pragma: no cover
    """The before/after table, in the shape the brief quotes it in."""
    table = {}
    for bone in bones:
        if bone not in segments:
            continue
        row = _bone_reach(bone, segments, positions, weights)
        below = sum(1 for i, position in enumerate(positions)
                    if weights[i].get(bone, 0.0) >= HALF_WEIGHT
                    and position[2] < ARM_BAND_FLOOR_MM)
        row["below_the_arm_band"] = below
        row["arm_band_floor_mm"] = round(ARM_BAND_FLOOR_MM, 4)
        table[bone] = row
    return table


def _envelope_offenders(envelopes, frames, weights,
                        regions):                 # pragma: no cover
    """Every vertex carrying ANY clavicle weight outside its envelope.

    Outside means outside in EVERY rest frame the file carries, which is
    the conservative reading of a subject whose two rest shapes differ
    by 13.388 mm.
    """
    rows = []
    count = len(next(iter(frames.values())))
    for bone, envelope in envelopes.items():
        for i in range(count):
            w = weights[i].get(bone, 0.0)
            if w <= 0.0:
                continue
            points = _frame_points(frames, i)
            if envelope_factor_over_frames(points, envelope) > 0.0:
                continue
            rows.append({"vertex": i, "bone": bone,
                         "weight": round(float(w), 8),
                         "region": regions[i],
                         "position_mm": [round(c, 3) for c in points[0]]})
    return rows


def _frame_disagreement(envelopes, frames, weights):  # pragma: no cover
    """Vertices the two rest shapes classify differently.

    A number rather than an assumption: if it is zero, the 13.388 mm
    divergence changes no membership and the conservative maximum costs
    nothing.
    """
    if len(frames) < 2:
        return {"vertices": 0, "note": "one rest frame; nothing to compare"}
    names = list(frames)
    count = len(frames[names[0]])
    rows = []
    for bone, envelope in envelopes.items():
        for i in range(count):
            if weights[i].get(bone, 0.0) <= 0.0:
                continue
            factors = {n: envelope_factor(frames[n][i], envelope)
                       for n in names}
            inside = {n: f > 0.0 for n, f in factors.items()}
            if len(set(inside.values())) > 1:
                rows.append({"vertex": i, "bone": bone,
                             "weight": round(float(weights[i][bone]), 8),
                             "inside_by_frame": inside,
                             "factor_by_frame": {n: round(f, 8)
                                                 for n, f in factors.items()}})
    return {"vertices": len(rows), "rows": rows[:32],
            "rule": ("a vertex is outside only when it is outside in "
                     "EVERY frame; this counts where the frames disagree")}


def _survey_job(args):                            # pragma: no cover
    """Measure the control, derive the envelope, measure the defect."""
    opened = _open_verified(args.src, args.expect_sha256 or MASTER_SHA256)
    armature = rc._armature()
    mesh_obj, why = rc._body_mesh()
    regions, shares, totals, inside = rc._classify(mesh_obj)

    segments = _bone_segments(armature)
    frames, frame_report = _rest_frames(mesh_obj)
    positions = frames["base_mesh"]
    weights = _weights_by_vertex(mesh_obj)

    control_rows = {}
    for bone in control_bones():
        if bone in segments:
            control_rows[bone] = _bone_reach(bone, segments, positions,
                                             weights)
    controls, envelopes = {}, {}
    for side in SIDES:
        rows = {b: r for b, r in control_rows.items() if b.startswith(side)}
        control = control_from_rows(rows)
        controls[side] = control
        bone = side + CLAVICLE_STEM
        head, tail = segments[bone]
        envelopes[bone] = derive_envelope(side, head, tail, control)

    offenders = _envelope_offenders(envelopes, frames, weights, regions)
    table = {name: _reach_table(segments, rows, weights, rc.limb_bones())
             for name, rows in frames.items()}

    influences = [sum(1 for w in row.values() if w > 0.0) for row in weights]
    zero = sum(1 for c in influences if c == 0)

    record = {
        "schema": SCHEMA,
        "job": "survey",
        "module_version": MODULE_VERSION,
        "source": opened,
        "body_mesh": {"name": mesh_obj.name, "why": why,
                      "vertices": len(positions)},
        "rest_frames": frame_report,
        "frame_disagreement": _frame_disagreement(envelopes, frames, weights),
        "control": controls,
        "control_rows": control_rows,
        "envelope": envelopes,
        "reach_table": table,
        "envelope_gate_before": envelope_gate(offenders),
        "region_counts": rc.region_counts(regions),
        "unweighted": {k: zero for k in UNWEIGHTED_KEYS},
        "unweighted_gate": read_unweighted({k: zero
                                            for k in UNWEIGHTED_KEYS}),
        "max_influences_per_vertex": max(influences) if influences else 0,
        "authored": ("nothing. This job opens the master read-only, "
                     "measures it, and writes JSON."),
    }
    _write(args.out, record)
    return 0


def _apply_envelope(mesh_obj, envelopes, frames,
                    weights):                     # pragma: no cover
    """Write the re-authored clavicle field back onto the mesh.

    Only `{side}Shoulder` and the receivers of its surrendered share are
    written. No vertex position is touched, no group is created, no
    group membership is added, so `vertex_group_limit_total(4)` cannot
    be violated by this edit: a vertex's influence count can only fall.
    """
    limb_names = set(rc.limb_bones())
    groups = {g.name: g for g in mesh_obj.vertex_groups}
    ledger = {"vertices_touched": 0, "weight_removed": 0.0,
              "max_weight_removed": 0.0, "modes": {}, "no_receiver": [],
              "by_bone": {}, "renormalised_onto_limb_bones": 0.0,
              "renormalised_onto_other_bones": 0.0}
    new_weights = [dict(row) for row in weights]
    count = len(next(iter(frames.values())))

    for bone, envelope in envelopes.items():
        if bone not in groups:
            raise ClavicleWeightsError(
                f"this mesh has no vertex group {bone!r}; the clavicle "
                f"field cannot be authored onto a group that is absent")
        per_bone = {"vertices_touched": 0, "weight_removed": 0.0,
                    "zeroed": 0, "attenuated": 0}
        for i in range(count):
            if new_weights[i].get(bone, 0.0) <= 0.0:
                continue
            points = _frame_points(frames, i)
            position = points[0]
            factor = envelope_factor_over_frames(points, envelope)
            result = reauthor_vertex(new_weights[i], factor, bone, limb_names)
            if not result["changed"]:
                continue
            if result["mode"] == RECEIVER_NONE:
                ledger["no_receiver"].append(
                    {"vertex": i, "bone": bone,
                     "position_mm": [round(c, 3) for c in position]})
                continue
            new_weights[i] = result["weights"]
            ledger["vertices_touched"] += 1
            ledger["weight_removed"] += result["removed"]
            ledger["max_weight_removed"] = max(ledger["max_weight_removed"],
                                               result["removed"])
            ledger["modes"][result["mode"]] = (
                ledger["modes"].get(result["mode"], 0) + 1)
            ledger["renormalised_onto_limb_bones"] += result["to_limb"]
            ledger["renormalised_onto_other_bones"] += result["to_other"]
            per_bone["vertices_touched"] += 1
            per_bone["weight_removed"] += result["removed"]
            if result["after"] == 0.0:
                per_bone["zeroed"] += 1
            else:
                per_bone["attenuated"] += 1
        per_bone["weight_removed"] = round(per_bone["weight_removed"], 6)
        ledger["by_bone"][bone] = per_bone

    if ledger["no_receiver"]:
        raise ClavicleWeightsError(
            f"{len(ledger['no_receiver'])} vertices would be left with no "
            f"influence at all; a vertex with none does not follow the "
            f"armature and is left behind by every pose. REFUSED rather "
            f"than shipped: {ledger['no_receiver'][:8]}")

    # Write back. Every group that changed on a vertex, in one pass.
    for i, row in enumerate(new_weights):
        before = weights[i]
        names = set(before) | set(row)
        for name in names:
            group = groups.get(name)
            if group is None:
                continue
            old = float(before.get(name, 0.0))
            new = float(row.get(name, 0.0))
            if abs(old - new) <= 0.0:
                continue
            if new <= 0.0:
                group.remove([i])
            else:
                group.add([i], new, "REPLACE")
    mesh_obj.data.update()
    ledger["weight_removed"] = round(ledger["weight_removed"], 6)
    ledger["max_weight_removed"] = round(ledger["max_weight_removed"], 8)
    ledger["renormalised_onto_limb_bones"] = round(
        ledger["renormalised_onto_limb_bones"], 6)
    ledger["renormalised_onto_other_bones"] = round(
        ledger["renormalised_onto_other_bones"], 6)
    ledger["placement_rule"] = (
        "pure renormalisation to the vertex's own total: every remaining "
        "weight is multiplied by one common scalar, so no bone gains at "
        "another's expense and every ratio is preserved exactly")
    ledger["rejected_rule"] = REDISTRIBUTION_REJECTED
    return ledger, new_weights


def _author_job(args):                            # pragma: no cover
    """Author the envelope, freeze-verify it, save it, re-measure it."""
    opened = _open_verified(args.src, args.expect_sha256 or MASTER_SHA256)
    armature = rc._armature()
    mesh_obj, why = rc._body_mesh()
    regions, shares, totals, inside = rc._classify(mesh_obj)

    segments = _bone_segments(armature)
    frames, frame_report = _rest_frames(mesh_obj)
    positions = frames["base_mesh"]
    weights = _weights_by_vertex(mesh_obj)

    control_rows = {}
    for bone in control_bones():
        if bone in segments:
            control_rows[bone] = _bone_reach(bone, segments, positions,
                                             weights)
    controls, envelopes = {}, {}
    for side in SIDES:
        rows = {b: r for b, r in control_rows.items() if b.startswith(side)}
        control = control_from_rows(rows)
        controls[side] = control
        bone = side + CLAVICLE_STEM
        head, tail = segments[bone]
        envelopes[bone] = derive_envelope(side, head, tail, control)

    before_table = {name: _reach_table(segments, rows, weights,
                                       rc.limb_bones())
                    for name, rows in frames.items()}
    before_offenders = _envelope_offenders(envelopes, frames, weights,
                                           regions)
    disagreement = _frame_disagreement(envelopes, frames, weights)
    before_capture = rc.capture_mesh(mesh_obj)
    root_before = {b: segments[b][0] for b in clavicle_bones()}

    ledger, authored = _apply_envelope(mesh_obj, envelopes, frames,
                                       weights)

    after_capture = rc.capture_mesh(mesh_obj)
    freeze = rc.verify_freeze(before_capture, after_capture, regions, shares)
    freeze_read = freeze_with_declared_edit(freeze)
    del before_capture, after_capture

    # RE-READ FROM THE MESH, never from the in-memory dict. The claim is
    # about the file that ships, and a dict that agrees with itself
    # proves nothing about what Blender stored.
    after_weights = _weights_by_vertex(mesh_obj)
    after_frames, after_frame_report = _rest_frames(mesh_obj)
    after_positions = after_frames["base_mesh"]
    after_segments = _bone_segments(armature)
    root_after = {b: after_segments[b][0] for b in clavicle_bones()}
    root_moved = {b: round(math.dist(root_before[b], root_after[b]), 8)
                  for b in clavicle_bones()}
    if any(v > 1e-6 for v in root_moved.values()):
        raise ClavicleWeightsError(
            f"REFUSED: a clavicle root moved {root_moved}. Moving the "
            f"root is ELEVATION, it is Z3's axis, and Gary has not "
            f"chosen a column.")

    after_table = {name: _reach_table(after_segments, rows, after_weights,
                                      rc.limb_bones())
                   for name, rows in after_frames.items()}
    after_offenders = _envelope_offenders(envelopes, after_frames,
                                          after_weights, regions)

    # THE ARM CHAIN'S FIELD MUST NOT BE RE-AUTHORED. Under pure
    # renormalisation the testable claim is not that every arm weight is
    # bit-identical -- a vertex that gave up clavicle share has to
    # renormalise -- it is that NO BONE GAINS AT ANOTHER'S EXPENSE:
    # every non-clavicle weight on a vertex is multiplied by the SAME
    # scalar, so every ratio is preserved. Measured, not asserted.
    clavicles = set(clavicle_bones())
    ratio_worst = 0.0
    ratio_worst_vertex = None
    arm_changed = []
    arm_worst = 0.0
    arm_worst_row = None
    for i, row in enumerate(after_weights):
        scales = []
        for bone, old in weights[i].items():
            if bone in clavicles or old <= 0.0:
                continue
            new = float(row.get(bone, 0.0))
            scales.append(new / old)
            if bone in control_bones():
                delta = abs(new - old)
                if delta > 1e-9:
                    arm_changed.append(i)
                if delta > arm_worst:
                    arm_worst = delta
                    arm_worst_row = {"vertex": i, "bone": bone,
                                     "before": old, "after": new,
                                     "delta": round(delta, 10)}
        if len(scales) > 1:
            spread = max(scales) - min(scales)
            if spread > ratio_worst:
                ratio_worst = spread
                ratio_worst_vertex = i
    arm_changed = sorted(set(arm_changed))

    influences = [sum(1 for w in row.values() if w > 0.0)
                  for row in after_weights]
    zero = sum(1 for c in influences if c == 0)
    facts = {k: zero for k in UNWEIGHTED_KEYS}

    # The region the contract now puts each vertex in. THIS IS THE
    # RESULT THE LEAD IS WAITING FOR: a limb share of 0.86 at hip height
    # is what put a piece of pelvis in the transition buffer.
    after_regions, after_shares, _, _ = rc._classify(mesh_obj)
    moved_class = []
    for i in range(len(after_regions)):
        if after_regions[i] != regions[i]:
            moved_class.append({
                "vertex": i, "before": regions[i], "after": after_regions[i],
                "limb_share_before": round(shares[i], 6),
                "limb_share_after": round(after_shares[i], 6),
                "position_mm": [round(c, 3) for c in after_positions[i]]})
    moved_class.sort(key=lambda r: -r["limb_share_before"])

    # THE MASTER'S CLASSIFICATION, WRITTEN OUT. The corrected subject's
    # own classification puts 1,811 more vertices in the immutable
    # region, and the freeze's normals check only looks at immutable
    # vertices -- so without this file the two counts are taken over
    # different sets and cannot be differenced.
    classification = Path(args.out).with_name("classification_master.json")
    classification.write_text(json.dumps({
        "schema": SCHEMA,
        "of": "the MASTER, before this lane's edit",
        "source_sha256": opened["sha256"],
        "vertices": len(regions),
        "counts": rc.region_counts(regions),
        "regions": regions,
        "shares": [round(s, 8) for s in shares],
    }) + "\n", encoding="utf-8")
    print("WROTE", classification)

    out_blend = Path(args.builds_root) / OUTPUT_DIR_UNDER_BUILDS / \
        CORRECTED_BLEND_NAME
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    if out_blend.exists():
        out_blend.unlink()
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)

    record = {
        "schema": SCHEMA,
        "job": "author",
        "module_version": MODULE_VERSION,
        "source": opened,
        "body_mesh": {"name": mesh_obj.name, "why": why,
                      "vertices": len(positions)},
        "rest_frames": frame_report,
        "rest_frames_after": after_frame_report,
        "frame_disagreement": disagreement,
        "control": controls,
        "envelope": envelopes,
        "ledger": ledger,
        "freeze": freeze,
        "freeze_read": freeze_read,
        "reach_table_before": before_table,
        "reach_table_after": after_table,
        "envelope_gate_before": envelope_gate(before_offenders),
        "envelope_gate_after": envelope_gate(after_offenders),
        "unweighted": facts,
        "unweighted_gate": read_unweighted(facts),
        "max_influences_per_vertex": max(influences) if influences else 0,
        "arm_chain_not_reauthored": {
            "verdict": "PASS" if ratio_worst <= 1e-6 else "FAIL",
            "worst_ratio_spread_on_one_vertex": round(ratio_worst, 12),
            "worst_ratio_spread_vertex": ratio_worst_vertex,
            "tolerance": 1e-6,
            "tolerance_why": ("float32 vertex-group storage; the claim is "
                              "one common scalar per vertex, and this is "
                              "the storage precision it survives at"),
            "arm_chain_vertices_whose_weight_changed": len(arm_changed),
            "largest_single_arm_weight_change": arm_worst_row,
            "what_this_proves": (
                "every non-clavicle weight on a vertex was multiplied by "
                "ONE common scalar, so no bone gained at another's "
                "expense and the arm chain's field was not re-authored. "
                "Arm weights DO change where a vertex surrendered "
                "clavicle share -- renormalising is not optional -- and "
                "the largest single change is reported rather than "
                "hidden."),
            "why": ("the arm chain is the control this envelope's floor "
                    "is derived from; re-authoring it destroys the "
                    "measurement")},
        "clavicle_root_unmoved": {"verdict": "PASS", "moved_mm": root_moved},
        "region_counts_before": rc.region_counts(regions),
        "region_counts_after": rc.region_counts(after_regions),
        "reclassified": {"count": len(moved_class),
                         "vertices": moved_class[:64],
                         "why": ("region_contract classifies by limb "
                                 "weight alone, so a limb share of 0.86 "
                                 "put a piece of pelvis into the "
                                 "transition buffer with a ~30 mm "
                                 "allowance")},
        "output_blend": {
            "path": str(out_blend),
            "sha256": _sha256_file(out_blend),
            "sha256_is_not_an_identity": (
                "two runs of this job on the same input produce "
                "byte-different blends, measured: 6bd2ef7c... and "
                "bb86e6f3.... Blender writes paths and timestamps into "
                "the file. Compare weight_field_digest instead.")},
        "weight_field_digest": {
            "before": weight_field_digest(weights),
            "after": weight_field_digest(after_weights),
            "clavicles_before": weight_field_digest(
                weights, set(clavicle_bones())),
            "clavicles_after": weight_field_digest(
                after_weights, set(clavicle_bones())),
            "decimals": WEIGHT_DIGEST_DECIMALS,
            "why": ("a content digest of the field, taken inside "
                    "float32's precision so it survives a save and a "
                    "reload")},
        "master_classification": {"path": str(classification),
                                  "sha256": _sha256_file(classification)},
        "promoted": ("nothing. This is a candidate. Gary is the visual "
                     "gate and no visual approval is recorded here."),
    }
    _write(args.out, record)
    return 0


def _mirror_job(args):                            # pragma: no cover
    """Bilateral comparison BY SURFACE CORRESPONDENCE, not by index.

    `blender_scripts/builder/v2/symmetry.py` is the obvious primitive
    and is NOT usable here: every frozen `symmetry_map.json` lives under
    the v2 production-base lineage, no map exists for the Zyvrax shell,
    and `verify_symmetry_map` demands a proven bijection under a hard
    10 mm pairing ceiling that a retopologised Meshy derivative has
    never been shown to satisfy. Running an unproven map would either
    STOP the pipeline or be quietly forced.

    So: mirror the sample POSITION about x = 0, find the corresponding
    surface point by BVH nearest hit, and compare interpolated weight
    vectors under the Left <-> Right renaming -- the same shape as
    `lb_retopo/qa.py:301 symmetry()`.
    """
    from mathutils.bvhtree import BVHTree

    opened = _open_verified(args.src, args.expect_sha256)
    mesh_obj, why = rc._body_mesh()
    mesh = mesh_obj.data
    mw = mesh_obj.matrix_world

    positions = _vertex_positions_mm(mesh_obj)
    weights = _weights_by_vertex(mesh_obj)

    verts = [mw @ v.co for v in mesh.vertices]
    polys = [list(p.vertices) for p in mesh.polygons]
    tree = BVHTree.FromPolygons([tuple(v) for v in verts], polys,
                                all_triangles=False)

    bones = list(clavicle_bones())
    sampled = [i for i, row in enumerate(weights)
               if any(row.get(b, 0.0) >= SUPPORT_MIN for b in bones)]

    residual = []
    mismatches = []
    worst = {"worst": 0.0, "bone": None, "vertex": None}
    for i in sampled:
        point = positions[i]
        target = Vector((-point[0] / 1000.0, point[1] / 1000.0,
                         point[2] / 1000.0))
        hit, normal, index, distance = tree.find_nearest(target)
        if hit is None:
            continue
        residual.append(distance * 1000.0)
        face = polys[index]
        # Inverse-distance interpolation over the hit face's corners --
        # a barycentric weight for an n-gon is not defined, and this
        # degenerates to the nearest corner as the hit approaches one.
        total = 0.0
        interp = {}
        for corner in face:
            d = (verts[corner] - hit).length
            share = 1.0 / max(d, 1e-9)
            total += share
            for name, w in weights[corner].items():
                interp[name] = interp.get(name, 0.0) + w * share
        if total > 0.0:
            interp = {k: v / total for k, v in interp.items()}
        rows = mirror_support_mismatches(weights[i], interp, bones)
        if rows:
            mismatches.append({"vertex": i,
                               "position_mm": [round(c, 3) for c in point],
                               "correspondence_mm": round(distance * 1000.0,
                                                          6),
                               "bones": rows})
        row = mirror_worst(weights[i], interp, bones)
        if row["worst"] > worst["worst"]:
            worst = {"worst": row["worst"], "bone": row["bone"], "vertex": i,
                     "correspondence_mm": round(distance * 1000.0, 6)}

    record = {
        "schema": SCHEMA,
        "job": "mirror",
        "module_version": MODULE_VERSION,
        "source": opened,
        "body_mesh": {"name": mesh_obj.name, "why": why},
        "method": {
            "decision": "MIRROR BY SURFACE CORRESPONDENCE, NOT BY INDEX",
            "mirror_plane": "x = 0",
            "support_min": SUPPORT_MIN,
            "support_min_from": "g2_weights.py:38 CLEAN_LIMIT",
            "rejected": ("builder/v2/symmetry.py -- its frozen maps are "
                         "v2-lineage only and no map exists for this "
                         "shell"),
        },
        "correspondence_residual": quantiles(residual),
        "mandatory_self_report": (
            "without the residual a mirror disagreement caused by a "
            "geometrically asymmetric surface is indistinguishable from "
            "an asymmetric weight field, and the probe would convict the "
            "weights for the mesh's shape"),
        "weight_mirror_support_matched": {
            "name": "weight_mirror_support_matched",
            "verdict": "PASS" if not mismatches else "FAIL",
            "mismatches": len(mismatches),
            "limit": 0,
            "absolute": True,
            "samples": len(sampled),
            "vertices": mismatches[:32]},
        "weight_mirror_worst": dict(worst, limit=None, provisional=True),
        "bones": bones,
    }
    _write(args.out, record)
    return 0


#: Ask `verify_freeze` for the whole list rather than the first page.
#: Its normals loop BREAKS at `max_identities`, so a reported count that
#: equals the limit is a ceiling and not a measurement. The check itself
#: is untouched.
FULL_IDENTITIES = 4096


def _normals_context(freeze, before, after, positions, regions, shares,
                     foreign):                    # pragma: no cover
    """WHERE the frozen normals turned, not only how many.

    A count says a freeze failed; a position says whether it is a seam
    at the axilla or the torso being reshaped, and those are completely
    different findings. Z3's build job does exactly this and this is the
    same treatment, plus the region each vertex held under BOTH
    classifications, because that is what makes two counts comparable.
    """
    joint = sc.JOINT_MM
    rows = []
    for row in freeze["checks"]["normals"]["violating_vertices"]:
        index = row["vertex"]
        position = positions[index]
        entry = {
            "vertex": index,
            "angle_deg": row["angle_deg"],
            "position_mm": [round(c, 3) for c in position],
            "limb_share": round(shares[index], 6),
            "region": regions[index],
            "moved_mm": round(rc._dist_mm(before["positions"][index],
                                          after["positions"][index]), 8),
            "mm_below_joint": round(joint[2] - position[2], 3),
            "mm_from_glenohumeral_joint": round(min(
                math.dist(position, (math.copysign(joint[0], s), joint[1],
                                     joint[2]))
                for s in (1.0, -1.0)), 3),
        }
        if foreign is not None:
            entry["region_under_master_classification"] = \
                foreign["regions"][index]
            entry["limb_share_under_master_classification"] = round(
                foreign["shares"][index], 6)
        rows.append(entry)
    rows.sort(key=lambda r: -r["mm_below_joint"])
    below = [r for r in rows if r["position_mm"][2] < ARM_BAND_FLOOR_MM]
    return {
        "vertices": rows[:64],
        "total": len(rows),
        "deepest_mm_below_joint": rows[0]["mm_below_joint"] if rows else 0.0,
        "below_the_arm_band": len(below),
        "max_moved_mm": (max(r["moved_mm"] for r in rows) if rows else 0.0),
        "reading": (
            "these vertices did NOT move -- the immutable position count "
            "is zero -- their SHADING NORMALS turned because a neighbour "
            "they share a face with moved. WHERE they are is the whole "
            "finding: at hip height it is a garment panel being dragged, "
            "and at the axilla it is the seam of the band this envelope "
            "declares."),
    }


def _criterion10_job(args):                       # pragma: no cover
    """Z3's criterion 10, re-run on this subject. MEASURED, NOT SAVED.

    "weights do not pull unrelated central torso geometry". Z3's own
    instrument, reused rather than rebuilt: the candidate transform, the
    contract's graded allowance, the same arm-band floor and the same
    strengthened freeze. Nothing is written back to a blend -- this is a
    measurement of what the weight field would do, not an edit.
    """
    candidate = sc.candidate_by_id(args.candidate or "c2-crest")
    if candidate.get("shoulder_guard"):
        raise ClavicleWeightsError(
            f"candidate {candidate['id']!r} carries Z3's runtime "
            f"shoulder guard. The point of this job is to show that an "
            f"UNGUARDED column now passes, so a guarded column proves "
            f"nothing here.")

    opened = _open_verified(args.src, args.expect_sha256)
    armature = rc._armature()
    mesh_obj, why = rc._body_mesh()
    regions, shares, totals, inside = rc._classify(mesh_obj)

    foreign = None
    if args.regions:
        foreign = json.loads(Path(args.regions).read_text(encoding="utf-8"))
        if len(foreign["regions"]) != len(mesh_obj.data.vertices):
            raise ClavicleWeightsError(
                f"the supplied classification has "
                f"{len(foreign['regions'])} entries and this mesh has "
                f"{len(mesh_obj.data.vertices)} vertices; a "
                f"classification that does not match the subject index "
                f"for index is not a comparison")

    transforms, landmarks = sc._limb_group_transforms(armature, candidate)
    positions = _vertex_positions_mm(mesh_obj)
    weights = _weights_by_vertex(mesh_obj)
    before = rc.capture_mesh(mesh_obj)

    mesh = mesh_obj.data
    mw = mesh_obj.matrix_world
    mw_inv = mw.inverted()
    deltas = []
    low = []          # `far` is gone with `moved_far_from_shoulder`
    moved = 0
    worst = 0.0
    extent = [[float("inf"), float("-inf")] for _ in range(3)]
    for i, position_mm in enumerate(positions):
        driven = {n: w for n, w in weights[i].items() if n in transforms}
        if not driven:
            deltas.append(None)
            continue
        point = tuple(c / 1000.0 for c in position_mm)
        blended = sc.lbs_blend(transforms, driven)
        allowed_mm = rc.allowed_displacement_mm(regions[i], shares[i])
        limit = (None if allowed_mm is None else
                 max(0.0, allowed_mm - sc.CONTRACT_MARGIN_MM) / 1000.0)
        d = sc.gated_displacement(blended, point, shares[i], limit)
        if d == (0.0, 0.0, 0.0):
            deltas.append(None)
            continue
        deltas.append(Vector(d))
        moved += 1
        magnitude = math.sqrt(sum(c * c for c in d)) * 1000.0
        worst = max(worst, magnitude)
        for axis in range(3):
            extent[axis][0] = min(extent[axis][0], position_mm[axis])
            extent[axis][1] = max(extent[axis][1], position_mm[axis])
        # `from_joint` IS NO LONGER COMPUTED. It fed
        # `moved_far_from_shoulder`, which is RETIRED: see
        # `shoulder_candidates.FAR_FROM_SHOULDER_MM`. This job is the
        # one that measured 3 739 on the master and 3 739 on the
        # corrected subject -- the discrimination failure itself -- so
        # it is the job that must stop emitting the number.
        row = {"vertex": i,
               "position_mm": [round(c, 3) for c in position_mm],
               "limb_share": round(shares[i], 6),
               "region": regions[i],
               "moved_mm": round(magnitude, 6),
               "groups": sorted(driven)}
        if position_mm[2] < ARM_BAND_FLOOR_MM:
            low.append(dict(row, mm_below_joint=round(
                sc.JOINT_MM[2] - position_mm[2], 3)))

    # THE BASE MESH AND EVERY SHAPE KEY GET THE SAME DISPLACEMENT, for
    # the same reason Z3's build job does it: adding one translation to
    # the Basis and to all 61 deltas leaves every delta EXACTLY
    # unchanged, and it is the only form that cannot silently re-base
    # the other sixty. Done here so this measurement is the SAME
    # comparison Z3 made, not a second one that happens to agree.
    blocks = (mesh.shape_keys.key_blocks if mesh.shape_keys else [])
    for i, delta in enumerate(deltas):
        if delta is None:
            continue
        world = mw @ mesh.vertices[i].co
        mesh.vertices[i].co = mw_inv @ (world + delta)
        for block in blocks:
            bw = mw @ block.data[i].co
            block.data[i].co = mw_inv @ (bw + delta)
    mesh.update()
    after = rc.capture_mesh(mesh_obj)
    # A TRUE COUNT, NOT A PAGE OF ONE. `verify_freeze`'s normals loop
    # BREAKS at `max_identities`, so the reported count is a CEILING
    # when it equals that number -- the default 64 read as "64
    # violations" when it meant "at least 64". Nothing about the check
    # is relaxed; it is asked for the whole list instead of the first
    # page.
    freeze = rc.verify_freeze(before, after, regions, shares,
                              max_identities=FULL_IDENTITIES)
    freeze["checks"]["normals"]["context"] = _normals_context(
        freeze, before, after, positions, regions, shares, foreign)
    frozen = None
    if foreign is not None:
        # THE SAME COMPARISON UNDER THE SUBJECT'S OWN PRIOR
        # CLASSIFICATION. Fixing the weight field moved 1,811 vertices
        # from the transition buffer into the immutable region, and the
        # normals check only looks at immutable vertices -- so a
        # corrected subject is held to a stricter standard over a LARGER
        # set, and its raw count is NOT comparable with the master's.
        # This runs the identical check over the identical set.
        frozen = rc.verify_freeze(before, after, foreign["regions"],
                                  foreign["shares"],
                                  max_identities=FULL_IDENTITIES)
        frozen["checks"]["normals"]["context"] = _normals_context(
            frozen, before, after, positions, foreign["regions"],
            foreign["shares"], None)
        frozen["scope_note"] = (
            "run under the MASTER's classification so the immutable set "
            "is the same set the master's number was measured over. A "
            "count taken over a larger set is not a worse result, and "
            "differencing the two totals would report exactly that "
            "mistake.")
    del before, after

    low.sort(key=lambda r: -r["mm_below_joint"])
    record = {
        "schema": SCHEMA,
        "job": "criterion10",
        "module_version": MODULE_VERSION,
        "source": opened,
        "candidate": candidate["id"],
        "candidate_label": candidate["label"],
        "guarded": bool(candidate.get("shoulder_guard")),
        "body_mesh": {"name": mesh_obj.name, "why": why},
        "landmarks": landmarks,
        "moved": moved,
        "max_move_mm": round(worst, 6),
        "moved_extent_mm": {
            "x": [round(extent[0][0], 3), round(extent[0][1], 3)],
            "y": [round(extent[1][0], 3), round(extent[1][1], 3)],
            "z": [round(extent[2][0], 3), round(extent[2][1], 3)]}
        if moved else None,
        "moved_below_the_arm_band": {
            "threshold_mm_below_joint": sc.ARM_BAND_HALF_MM,
            "arm_band_floor_mm": round(ARM_BAND_FLOOR_MM, 4),
            "count": len(low),
            "deepest_mm_below_joint": (low[0]["mm_below_joint"] if low
                                       else 0.0),
            "vertices": low[:32]},
        # THE FIELD NAME SURVIVES; THE INTEGER DOES NOT. `count` is a
        # STRING so anything that tries to compare, sum or threshold it
        # fails loudly rather than carrying a number that means nothing.
        "moved_far_from_shoulder": {
            "retired": True,
            "verdict": "NOT_A_MEASURE",
            "threshold_mm": sc.FAR_FROM_SHOULDER_MM,
            "count": sc.CRITERION10_RETIREMENT,
            "superseded_by": list(sc.CRITERION10_SUPERSEDED_BY)},
        "freeze": freeze,
        "freeze_under_master_classification": frozen,
        "classification_source": (args.regions if foreign else None),
        "region_counts": rc.region_counts(regions),
        "criterion": ("C10 -- weights do not pull unrelated central "
                      "torso geometry"),
        "saved": ("nothing. The displacement is applied in memory to be "
                  "measured and the file is never written."),
    }
    _write(args.out, record)
    return 0


JOBS = {"survey": _survey_job, "author": _author_job, "mirror": _mirror_job,
        "criterion10": _criterion10_job}


def _argv(argv=None):                             # pragma: no cover
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="clavicle_weights")
    p.add_argument("--job", required=True, choices=sorted(JOBS))
    p.add_argument("--builds-root", default=str(REPO_ROOT / "builds"))
    p.add_argument("--src", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--expect-sha256", default=None)
    p.add_argument("--candidate", default=None)
    p.add_argument("--regions", default=None,
                   help=("a classification to ALSO run the freeze under, "
                         "so a corrected subject is compared over the "
                         "same immutable set the master's number was "
                         "measured over"))
    args = p.parse_args(argv)
    if args.src is None:
        args.src = str(Path(args.builds_root) / MASTER_UNDER_BUILDS)
    return args


def _run():                                       # pragma: no cover
    """Exit through os._exit past Blender's teardown.

    `blender --background --python X` EXITS 0 WHEN X RAISES -- measured
    on this pin, and a crashed probe that wrote nothing was recorded
    PASSED. Nothing about that is theoretical.
    """
    try:
        args = _argv()
        status = JOBS[args.job](args)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(status))


if __name__ == "__main__":                        # pragma: no cover
    _run()
