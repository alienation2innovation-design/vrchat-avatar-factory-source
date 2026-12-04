"""O4 measured as the TRAJECTORY THE THUMB PAD ACTUALLY TRAVELS.

WHY THIS MODULE EXISTS, AND WHY IT IS NOT A WAIVER. `factory.motion.o4`
already repaired O4's *instrument*: it derives both operands from heads,
tails and one target point, so no bone roll can reach the number. That
repair is correct and it is what proved the remaining defect. The
repaired reading is STRUCTURALLY INVERTED as a gate:

    a perfectly planar paw scores 90.000000 deg -- the maximum the
    statistic can return -- and increasing real out-of-plane thumb
    motion LOWERS it (90.000000 at 0 deg of opposition, 50.06 at 10,
    22.53 at 30, 15.15 at 50).

So a LOWER bound on it rewards the exact failure O4 existed to reject.
Gary's ruling of 2026-09-05:

    O4's opposition requirement is PRESERVED. The axis-angle statistic
    and its 45-degree lower bound are SUPERSEDED. This is not a waiver,
    not a threshold widening, and not permission to choose pinch over
    opposition.

WHAT REPLACES IT. Not another angle between two axes. An angle between
two axes is a property of a REST POSE, and a rest pose can be arranged.
What a thumb has to do is TRAVEL: leave its own side of the hand, cross
the palm, rise out of the palm plane on the palm side, and arrive near
the thing it is closing on, along a path a rig can actually execute.
This module measures that journey, sampled, signed, in the canonical
palm frame, one side at a time.

FIVE QUANTITIES, FIVE CONDITIONS, AND A THIRD VERDICT. `sample_opposition_trajectory`
records what the pad did; `evaluate` says whether that is opposition.
The verdict vocabulary is PASS / FAIL / STOP, and STOP is the whole
point: a trajectory measured on an empty vertex set is not a trajectory
worth zero, it is a measurement that did not happen. `blender_scripts/
authoring/thumb/thumbpinch.py` already encodes this rule for the pinch
(`UNMEASURABLE / EMPTY_PAD`, "absence fails; it does not pass") and this
module encodes the same rule for the trajectory, because the two
instruments read the SAME pad and that pad is measured EMPTY on this
lineage.

WHAT IS DERIVED, AND FROM WHAT.

    across-palm axis   From the NEUTRAL PAD's own across-coordinate,
                       pointing toward the knuckle-row centroid -- i.e.
                       from the thumb's own side of the hand toward the
                       palm. Per side, from that side's own geometry.
                       It is deliberately NOT derived from the target,
                       so condition 1 and condition 3 can disagree.

    volar direction    +N of the canonical palm frame, which
                       `factory.motion.hand.palm_frame` signs for each
                       side independently from that side's own wrist.

    handedness         The INDEX RAY's across-coordinate. The palm frame
                       is right-handed by construction (N = F x S) with
                       F distal and N volar, so the index necessarily
                       lies at NEGATIVE S on a left hand and POSITIVE S
                       on a right one. Measured on the 8.4.0 fixture:
                       Left index tail S = -35.253, Right = +35.253.

NO COMPONENT-WISE MIRRORING, ANYWHERE. There is no argument that takes
both sides, no helper that derives one side from the other, and no place
where a sign is flipped because of a side NAME. Every per-side direction
above is read off that side's own bones. A mirror is not expressible
through this interface, which is why the interface has the shape it has.

ROLL CANNOT REACH ANY NUMBER HERE, BY CONSTRUCTION AND NOT BY TOLERANCE.
The module reads positions: pad coordinates, the palm frame's three
vectors and its origin, a pivot, an axis, an angle and a target point.
It never reads `bone.x_axis`, a roll number, a rest matrix or a
`bend_axis` field. `evidence_digest` hashes the MEASURED PROJECTION --
exactly the fields listed in `EVIDENCE_FIELDS` -- rather than the raw
input dicts, precisely so that adding or changing a roll field cannot
move even the digest. `tests/unit/motion/test_o4_trajectory.py` drives
that to failure: it re-runs the whole measurement with roll, x_axis,
bend_axis and matrix fields injected and asserts the returned dict is
IDENTICAL, not merely still-failing.

THIS MODULE INVENTS NO THRESHOLD. Every "is that enough?" question is
answered from `factory/motion/data/o4_thresholds.json`, which
`z22-o4-calibration` owns and pre-registers from fixtures without
looking at the preferred candidate. What this module owns instead is the
DIRECTIONAL half of each condition, which needs no threshold at all: a
pad that moves the wrong way across the palm, the wrong way out of the
palm plane, or away from its target has failed regardless of how much it
moved. That split is why every negative control in the test suite fails
with `thresholds=None`.

THE 45 IS NOT HERE. It is recorded once, in `CONTRACT_STANDINGS`, as a
named historical witness carrying the standing `SUPERSEDED_SEMANTICS`.
Nothing in this module compares anything against it, in either
direction, and a test asserts that.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics

from factory.motion import digit_axis as da

# ---------------------------------------------------------------------
# The contract, versioned rather than quietly redefined
# ---------------------------------------------------------------------

#: The opposition contract this module implements. It is a NEW version
#: with a NEW fact key. The old key keeps its old meaning, its old
#: derivation and its old readers; nothing about it changes, which is
#: the point of versioning instead of editing.
OPPOSITION_CONTRACT_ID = "af-opposition-contract/2"
OPPOSITION_CONTRACT_VERSION = "2.0.0"

#: The key the trajectory contract gates on. It is deliberately not
#: `thumb_flexion_plane_deg` and deliberately not in degrees: the new
#: contract's verdict is a per-condition record, not a scalar, because
#: five things had to be true and a single number could not say which
#: one failed.
FACT_KEY = "thumb_opposition_trajectory"

#: The key contract version 1 gates on. UNCHANGED. Listed so that a
#: reader of either contract can see the other exists.
LEGACY_FACT_KEY = "thumb_flexion_plane_deg"

MODULE_VERSION = "1.0.0"

PASS = "PASS"
FAIL = "FAIL"
STOP = "STOP"

#: Gary's four standings, preserved verbatim in effect and labelled.
#: This table IS the contract versioning: it is what stops a proof
#: crossing from one contract version to another by implication.
CONTRACT_STANDINGS = {
    "legacy_bone_x_axis_o4": {
        "what": ("`thumb_flexion_plane_deg` derived from `bend_axis`, "
                 "which `c15_hand_opposition._bone_record` filled from "
                 "`bone.x_axis` for every bone -- a pure function of "
                 "bone ROLL, on BOTH operands"),
        "where": "factory/motion/hand.py measure_opposition",
        "standing": "SUPERSEDED_INSTRUMENT / NON_AUTHORITATIVE",
        "why": ("sweeping thumb roll over +/-180 deg moved the reading "
                "across 33.589222 -> 88.146061 deg -- 66.67 % of rolls "
                "clear the 45 deg floor -- while the posed pad-to-pad "
                "pinch moved 0.000012 mm"),
    },
    "repaired_axis_angle_o4": {
        "what": ("the roll-free axis-angle reading, both operands from "
                 "heads, tails and one target point"),
        "where": "factory/motion/o4.py flexion_plane",
        "standing": "VALID_DIAGNOSTIC_ONLY / NOT_GATE_ELIGIBLE",
        "why": ("the instrument is correct and the metric is "
                "structurally inverted: a planar paw reads 90.000000 "
                "deg, this rig reads 63.093999 deg, and more real "
                "out-of-plane thumb motion lowers the score"),
        "measured_on_this_rig_deg": 63.093999,
        "measured_on_a_planar_paw_deg": 90.000000,
    },
    "the_45_degree_lower_bound": {
        "what": "`thumb_flexion_plane >= 45.0`",
        "where": ("contracts/hands/lord-zyvrax.json "
                  "#/opposition_thresholds/thumb_flexion_plane, and the "
                  "same key in kairo.json and gumbo-gator.json"),
        "standing": "SUPERSEDED_SEMANTICS",
        "why": ("a lower bound on an inverted statistic rewards the "
                "exact failure the gate existed to reject"),
        "not_preserved": True,
        "not_flipped_into_an_upper_bound": True,
        "recorded_value_deg": 45.0,
        "recorded_only_as": ("a named historical witness. Nothing in "
                             "factory/motion/o4traj.py compares any "
                             "measured quantity against this number, in "
                             "either direction."),
    },
    "historical_results_and_tests": {
        "what": ("every O4 number, sweep, screen and test recorded "
                 "under contract version 1 -- including the "
                 "0-of-1561 single-hinge impossibility"),
        "standing": "NAMED_WITNESSES_NOT_CURRENT_GATES",
        "why": ("they are true statements about the contract they were "
                "measured under. They are not statements about this "
                "one, and this module provides no path by which one "
                "becomes the other."),
    },
}

#: UNCHANGED BY THIS MODULE, and named so that a future reader can see
#: the boundary was deliberate rather than accidental.
UNCHANGED_BY_THIS_CONTRACT = (
    "O1 thumb_opposition_deg >= 30",
    "O2 thumb_opposition_margin_ratio >= 4.0",
    "O3 thumb_base_proximal_fraction <= -0.25",
    "O5 thumb_pinch_gap_mm, and the real bilateral pad-gap ceiling of "
    "5.0 mm",
    "four-digit anatomy",
    "opposition trajectory execution",
    "deformation requirements",
)

# ---------------------------------------------------------------------
# The single-hinge rerun -- preserved, and left runnable, and NOT
# transferred
# ---------------------------------------------------------------------

SINGLE_HINGE_RERUN = {
    "historical_result": {
        "measured_by": "z15-hinge-writer",
        "producer": "builds/_agents/z15-hinge-writer/reachable_axes.py",
        "published_in": "docs/r14/ZYVRAX-HINGE-CANDIDATE.md section 3",
        "rotations_measured_per_side": 1561,
        "rotations_passing_both": 0,
        "rotations_with_free_table_pinch_le_5mm": 295,
        "rotations_passing_o1_o3_o4": 497,
        "best_pinch_while_the_gates_pass_mm": 9.699150,
        "best_o4_while_the_pinch_passes_deg": 40.599669,
        "gap_between_the_two_windows_deg": 6.40,
        "contract_version": "af-opposition-contract/1",
        "standing": "PRESERVED / NAMED_WITNESS",
    },
    "transfers_to_this_contract": False,
    "why_it_does_not_transfer": (
        "The 0 of 1561 was measured against O4 >= 45 deg on the "
        "axis-angle statistic. Both the statistic and the bound are "
        "SUPERSEDED. A rotation that failed O4 >= 45 tells you nothing "
        "about whether its pad travels across the palm, so 'impossible' "
        "under contract 1 is not evidence of anything under contract 2. "
        "Gary: 'Do not silently transfer a proof from one contract "
        "version to another.'"),
    "how_to_rerun_under_this_contract": {
        "family": (
            "the same 1561 rigid re-placements: 1 deg over the full "
            "circle, then 0.05 deg over 60-120 deg, applied with "
            "factory.motion.thumbsolve.reoriented(problem.thumb, "
            "toward, deg) where `toward` is unit(IndexDistal.tail - "
            "ThumbProximal.head) in the palm frame"),
        "step_1": (
            "build the motion for each rotation with "
            "single_hinge_family_motions(doc, side), which yields "
            "(rotation_deg, motion) pairs ready for "
            "sample_opposition_trajectory. This is pure Python over "
            "tests/fixtures/motion/zyvrax-thumb-pinch-geometry-8.4.0"
            ".json and needs no Blender."),
        "step_2": (
            "supply `pads` and the opposing surface. THIS IS THE HALF "
            "THIS LANE CANNOT RUN: the ThumbDistal pad vertex set at "
            "the contract weight floor comes out of Blender, via "
            "blender_scripts/authoring/thumb/thumbprobe.pad_vertices "
            "(PAD_WEIGHT_FLOOR = 0.5, quoted from "
            "docs/r14/ZYVRAX-THUMB-PREP.md section 5), and this lane is "
            "forbidden Blender. On the current lineage that probe "
            "measures ZERO vertices on {side}ThumbDistal, so the "
            "honest rerun of all 1561 rows today is 1561 STOPs, not "
            "1561 failures and not 1561 passes."),
        "step_3": (
            "evaluate(facts, thresholds) with "
            "factory/motion/data/o4_thresholds.json, and record the "
            "result under its own contract version. Do not compare the "
            "count with 0-of-1561."),
    },
}

# ---------------------------------------------------------------------
# Constants that are NOT thresholds
# ---------------------------------------------------------------------

#: A numerical zero, not a gate. One picometre: nine orders of magnitude
#: below the smallest quantity this repository has ever reported (the
#: 0.000012 mm the pinch moved under a full roll sweep). It exists so
#: that "did the pad move at all in this direction" is a question about
#: sign rather than about floating-point dust. Nothing tunable is
#: expressed with it.
ZERO_MM = 1.0e-9

#: The pad's weight floor, QUOTED from
#: `blender_scripts/authoring/thumb/thumbprobe.PAD_WEIGHT_FLOOR`, which
#: quotes `docs/r14/ZYVRAX-THUMB-PREP.md` section 5. It is duplicated as
#: a number rather than imported because importing it would drag a
#: Blender-dependent module into `factory/`. It is never re-chosen here:
#: a caller declaring a LOWER floor is refused, because a lower floor
#: admits vertices the contract does not call pad.
CONTRACT_PAD_WEIGHT_FLOOR = 0.5

#: How many trajectory points. 129 points = 128 intervals. For a hinge
#: of total angle T at radius R the sampled polyline underestimates the
#: arc by about R*T^3/(24*N^2); on this rig (R ~ 110 mm, T ~ 60 deg)
#: that is 3.2e-4 mm at N = 128 and 2.1e-2 mm at N = 16.
#: `test_o4_trajectory.py::test_the_sample_count_makes_path_length_stable`
#: measures the convergence rather than trusting the algebra.
DEFAULT_SAMPLES = 129

#: Exactly the input fields the measurement reads. `evidence_digest`
#: hashes this projection and nothing else, which is what makes the
#: digest roll-invariant too.
EVIDENCE_FIELDS = (
    "pads.vertices[].co",
    "pads.vertices[].weight",
    "pads.weight_floor",
    "pads.bone",
    "pads.space",
    "pads.unit",
    "palm_frame.F", "palm_frame.S", "palm_frame.N",
    "palm_frame.knuckle_centroid",
    "palm_frame.palm_length_mm",
    "motion.kind", "motion.side", "motion.pivot_palm_mm",
    "motion.axis_palm", "motion.angle_deg", "motion.knots",
    "motion.start_pose", "motion.end_pose",
    "target.point", "target.surface", "target.space", "target.unit",
    "samples",
)

_UNIT_TO_MM = {"m": 1000.0, "mm": 1.0}


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------

def _vec(value):
    if isinstance(value, dict):
        return (float(value["F"]), float(value["S"]), float(value["N"]))
    return (float(value[0]), float(value[1]), float(value[2]))


def _round(value, places=9):
    return None if value is None else round(float(value), places)


def _round_vec(v, places=9):
    return [round(float(x), places) for x in v]


def _canonical_digest(payload) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _is_full_sha256(value) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(c in "0123456789abcdef" for c in value)


# ---------------------------------------------------------------------
# Reading the inputs. Every read is a place a caller can be wrong, so
# every read either produces a value or names what was missing.
# ---------------------------------------------------------------------

class _Stops:
    """Accumulated reasons the measurement did not happen.

    Deliberately not an exception. A STOP must still return every fact
    it managed to measure, because the calibration lane reads the facts
    and a raise would hand it nothing.
    """

    def __init__(self):
        self.reasons = []

    def add(self, code, detail):
        self.reasons.append({"code": code, "detail": detail})

    def __bool__(self):
        return bool(self.reasons)


def _read_pads(pads, stops):
    """The pad vertex set, its declared floor and its declared space.

    `pads` EMPTY IS STOP, NOT ZERO. A trajectory measured on an empty
    vertex set is not a trajectory that went nowhere; it is a
    measurement of a surface that does not exist. This is the same rule
    `thumbpinch.verdict_for` already applies to the pinch, and it
    matters on this subject specifically: `{side}ThumbDistal` is
    measured carrying ZERO vertices at the contract floor on every build
    in this lineage.
    """
    if isinstance(pads, dict):
        vertices = pads.get("vertices")
        floor = pads.get("weight_floor")
        bone = pads.get("bone")
        space = pads.get("space", "armature")
        unit = pads.get("unit", "m")
    else:
        vertices = pads
        floor = None
        bone = None
        space = "armature"
        unit = "m"

    if vertices is None:
        stops.add("MISSING_PADS",
                  "no pad vertex set was supplied at all")
        return None, None, None, None, None
    vertices = list(vertices)
    if not vertices:
        stops.add(
            "EMPTY_PAD",
            "the pad vertex set is empty. A trajectory measured on an "
            "empty vertex set is not a trajectory: there is no surface "
            "whose motion could have been recorded. STOP, never zero.")
        return None, None, None, None, None

    if floor is None:
        stops.add(
            "MISSING_WEIGHT_FLOOR",
            "pads.weight_floor was not declared. The pad's weight floor "
            "is a contract quantity (thumbprobe.PAD_WEIGHT_FLOOR = "
            f"{CONTRACT_PAD_WEIGHT_FLOOR}, from ZYVRAX-THUMB-PREP.md "
            "section 5) and this module will not choose one for a "
            "caller: a floor this module picked is a floor this module "
            "could tune.")
    elif float(floor) < CONTRACT_PAD_WEIGHT_FLOOR:
        stops.add(
            "WEIGHT_FLOOR_BELOW_CONTRACT",
            f"pads.weight_floor is {float(floor)}, below the contract "
            f"floor {CONTRACT_PAD_WEIGHT_FLOOR}. A lower floor admits "
            "vertices the contract does not call pad, so the trajectory "
            "would be measured on a larger surface than the one the "
            "5 mm pinch ceiling is written against.")

    if unit not in _UNIT_TO_MM:
        stops.add("UNKNOWN_UNIT",
                  f"pads.unit {unit!r} is not one of "
                  f"{sorted(_UNIT_TO_MM)}")
        return None, None, None, None, None

    points = []
    weights = []
    for i, vertex in enumerate(vertices):
        if isinstance(vertex, dict):
            co = vertex.get("co")
            if co is None:
                stops.add("MALFORMED_PAD_VERTEX",
                          f"pad vertex {i} has no `co`")
                return None, None, None, None, None
            points.append(_vec(co))
            weights.append(
                None if vertex.get("weight") is None
                else float(vertex["weight"]))
        else:
            points.append(_vec(vertex))
            weights.append(None)
    return points, weights, floor, space, unit


def _read_frame(palm_frame, stops):
    if not isinstance(palm_frame, dict):
        stops.add("MISSING_FRAME", "palm_frame is not a mapping")
        return None
    missing = [k for k in ("F", "S", "N", "knuckle_centroid")
               if palm_frame.get(k) is None]
    if missing:
        stops.add("INCOMPLETE_FRAME",
                  "the canonical palm frame is missing "
                  f"{missing}; factory.motion.hand.palm_frame supplies "
                  "all of them")
        return None
    try:
        frame = {
            "F": da.unit(_vec(palm_frame["F"])),
            "S": da.unit(_vec(palm_frame["S"])),
            "N": da.unit(_vec(palm_frame["N"])),
            "origin": _vec(palm_frame["knuckle_centroid"]),
            "palm_length_mm": (
                None if palm_frame.get("palm_length_mm") is None
                else float(palm_frame["palm_length_mm"])),
        }
    except (ValueError, KeyError, TypeError) as exc:
        stops.add("DEGENERATE_FRAME", f"palm frame unusable: {exc}")
        return None
    return frame


def _to_palm(point, frame, unit, space):
    """A point in the declared space -> palm coordinates (F, S, N), mm.

    Same construction as `factory.motion.o4._to_palm`: the origin is the
    knuckle-row centroid, which is what makes the two hands' numbers
    comparable at all without either being derived from the other.
    """
    if space == "palm_mm":
        return _vec(point)
    rel = da.sub(_vec(point), frame["origin"])
    k = _UNIT_TO_MM[unit]
    return tuple(da.dot(rel, frame[axis]) * k for axis in ("F", "S", "N"))


def _read_target(target, frame, stops):
    """The opposition target point, and the surface it belongs to.

    THE INTERFACE IS SILENT ABOUT THE SURFACE AND THIS IS THE CHOICE
    THIS LANE MADE. `endpoint_surface_gap_mm` is a REQUIRED returned
    fact and it is a SURFACE gap; a point cannot answer it. Rather than
    invent a second positional argument the sibling lane does not know
    about, `target` accepts the richer form

        {"point": [...], "surface": [[...], ...], "space": ..., "unit": ...}

    and a bare 3-vector still works -- it just leaves
    `endpoint_surface_gap_mm` UNMEASURED, which never passes. Reported
    to the Lead as a seam observation: the interface document should say
    where the opposing surface comes from.
    """
    space = "armature"
    unit = "m"
    surface = None
    if isinstance(target, dict) and "point" in target:
        point = target["point"]
        surface = target.get("surface")
        space = target.get("space", space)
        unit = target.get("unit", unit)
    else:
        point = target
    if point is None:
        stops.add("MISSING_TARGET",
                  "no opposition target point was supplied")
        return None, None, None
    if unit not in _UNIT_TO_MM:
        stops.add("UNKNOWN_UNIT", f"target.unit {unit!r} is not one of "
                                  f"{sorted(_UNIT_TO_MM)}")
        return None, None, None
    palm_point = _to_palm(point, frame, unit, space)
    palm_surface = None
    if surface is not None:
        rows = [v.get("co") if isinstance(v, dict) else v
                for v in surface]
        if not rows:
            stops.add(
                "EMPTY_OPPOSING_SURFACE",
                "target.surface was supplied and is empty. The same "
                "rule as an empty pad: an absent surface is STOP, not a "
                "gap of zero and not a gap of infinity.")
        else:
            palm_surface = [_to_palm(r, frame, unit, space) for r in rows]
    return palm_point, palm_surface, {"space": space, "unit": unit}


# ---------------------------------------------------------------------
# The motion. A rigid transform per sample, and nothing that reads a
# roll.
# ---------------------------------------------------------------------

def _sample_transforms(motion, samples, stops):
    """[(t, rotation, translation)], in palm coordinates.

    Three kinds, and the second two exist so that the ruling's named
    negative controls can be BUILT rather than described:

      hinge     rotation about (pivot, axis) by t * angle_deg. The
                honest case.
      path      an explicit list of knots, sampled exactly as given and
                never interpolated -- so a path with a jump in it stays
                a path with a jump in it.
      endpoint  start and end only. This is the teleport: a motion that
                declares no interior, and therefore cannot be sampled as
                asked.
    """
    if not isinstance(motion, dict):
        stops.add("MISSING_MOTION", "motion is not a mapping")
        return None
    kind = motion.get("kind")
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    if kind == "hinge":
        for key in ("pivot_palm_mm", "axis_palm", "angle_deg"):
            if motion.get(key) is None:
                stops.add("INCOMPLETE_MOTION",
                          f"a hinge motion needs {key}")
                return None
        pivot = _vec(motion["pivot_palm_mm"])
        try:
            axis = da.unit(_vec(motion["axis_palm"]))
        except ValueError:
            stops.add("DEGENERATE_MOTION",
                      "motion.axis_palm has zero length, so it names no "
                      "hinge")
            return None
        angle = float(motion["angle_deg"])
        out = []
        for i in range(samples):
            t = 0.0 if samples == 1 else i / float(samples - 1)
            rot = da.rotation_about(axis, math.radians(t * angle))
            # p -> pivot + R(p - pivot)
            translation = da.sub(pivot, da.mat_apply(rot, pivot))
            out.append((t, rot, translation))
        return out

    if kind in ("path", "endpoint"):
        knots = motion.get("knots")
        if not knots:
            stops.add("INCOMPLETE_MOTION",
                      f"a {kind} motion needs knots")
            return None
        out = []
        for knot in knots:
            rot = knot.get("rotation") or identity
            rot = tuple(tuple(float(x) for x in row) for row in rot)
            translation = _vec(knot.get("translation") or (0.0, 0.0, 0.0))
            out.append((float(knot.get("t", 0.0)), rot, translation))
        return out

    stops.add("UNKNOWN_MOTION_KIND",
              f"motion.kind {kind!r} is not one of "
              "('hinge', 'path', 'endpoint')")
    return None


# ---------------------------------------------------------------------
# The measurement
# ---------------------------------------------------------------------

def sample_opposition_trajectory(pads, palm_frame, motion, target,
                                 samples=DEFAULT_SAMPLES,
                                 provenance=None):
    """The signed, sampled thumb-pad trajectory, for ONE side.

    `pads`        the {side}ThumbDistal pad vertex set at the contract
                  weight floor, as
                  `{"vertices": [{"co": [...], "weight": w}, ...],
                    "weight_floor": 0.5, "bone": ..., "space": ...,
                    "unit": ...}`. A bare sequence of points is accepted
                  and STOPs for the missing floor.
    `palm_frame`  `factory.motion.hand.palm_frame`'s output for THIS
                  side. Not for both. There is no argument that takes
                  both sides.
    `motion`      the contract-defined neutral -> opposition motion; see
                  `_sample_transforms`. Must declare `side`.
    `target`      the contract's opposition target point
                  ({side}IndexDistal.tail), optionally carrying the
                  opposing `surface`.
    `samples`     how many trajectory points. Default DEFAULT_SAMPLES =
                  129, which is 128 intervals; see that constant for why
                  and the test that measures it.
    `provenance`  `{"candidate": <full sha256>, ...}`. The candidate
                  identity is part of the measurement, not decoration: a
                  trajectory that cannot say what it was measured on is
                  UNMEASURED.

    Returns the eleven facts the interface requires, always all eleven,
    with `None` and a named reason wherever one could not be measured.
    """
    stops = _Stops()
    samples = int(samples)
    if samples < 2:
        stops.add("SAMPLES_TOO_FEW",
                  f"samples={samples}: two points is the minimum that "
                  "can describe any motion at all, and two points is "
                  "already a teleport")

    frame = _read_frame(palm_frame, stops)
    pad_points, pad_weights, floor, pad_space, pad_unit = _read_pads(
        pads, stops)

    facts = {
        "across_palm_progress_mm": None,
        "volar_excursion_mm": None,
        "target_progress_mm": None,
        "path_length_mm": None,
        "samples": None,
        "endpoint_surface_gap_mm": None,
        "coordinate_frame": None,
        "pose": None,
        "candidate": None,
        "producer": (
            f"factory.motion.o4traj/{MODULE_VERSION} "
            f"({OPPOSITION_CONTRACT_ID} {OPPOSITION_CONTRACT_VERSION})"),
        "evidence_digest": None,
        # Beyond the required eleven -- recorded because a reviewer, and
        # the calibration lane, need them.
        "contract": {
            "id": OPPOSITION_CONTRACT_ID,
            "version": OPPOSITION_CONTRACT_VERSION,
            "fact_key": FACT_KEY,
            "supersedes": {
                "fact_key": LEGACY_FACT_KEY,
                "meaning_unchanged": True,
                "standings": CONTRACT_STANDINGS,
            },
        },
        "sample_count": 0,
        "pad_population": 0 if pad_points is None else len(pad_points),
        "weight_floor": floor,
        "continuity": None,
        "volar_position_mm": None,
        "handedness": None,
        "anatomical_scales_mm": None,
        "trajectory_point_definition": (
            "the arithmetic mean of the pad vertices, in palm "
            "coordinates (F, S, N), millimetres. A pad that rotates "
            "about its own centroid has not travelled, and this "
            "definition says so."),
        "stop_reasons": stops.reasons,
        "evidence_fields": list(EVIDENCE_FIELDS),
    }

    # Provenance. Computed where it can be, refused where it cannot.
    candidate = (provenance or {}).get("candidate")
    if candidate is None and isinstance(motion, dict):
        candidate = (motion.get("provenance") or {}).get("candidate")
    if candidate is None:
        stops.add(
            "MISSING_CANDIDATE",
            "no candidate identity was supplied. A trajectory that "
            "cannot name what it was measured on is UNMEASURED, and "
            "UNMEASURED never passes.")
    elif not _is_full_sha256(candidate):
        stops.add(
            "TRUNCATED_CANDIDATE",
            f"candidate {candidate!r} is not a full 64-hex sha256. A "
            "truncated hash is how a provenance message stops catching "
            "the thing it was written to catch.")
    else:
        facts["candidate"] = candidate

    if frame is None or pad_points is None:
        return facts

    if not isinstance(motion, dict) or motion.get("side") not in (
            "Left", "Right"):
        stops.add(
            "MISSING_DECLARED_SIDE",
            "motion.side must be 'Left' or 'Right'. It is the claim "
            "condition 5 checks the geometry against; without it there "
            "is nothing to contradict.")

    transforms = _sample_transforms(motion, samples, stops)

    palm_pads = [_to_palm(p, frame, pad_unit, pad_space)
                 for p in pad_points]
    target_point, target_surface, target_space = _read_target(
        target, frame, stops)

    facts["coordinate_frame"] = {
        "what": ("the canonical palm frame from "
                 "factory.motion.hand.palm_frame, origin at the "
                 "knuckle-row centroid, axes (F, S, N), millimetres"),
        "F": _round_vec(frame["F"]),
        "S": _round_vec(frame["S"]),
        "N": _round_vec(frame["N"]),
        "knuckle_centroid": _round_vec(frame["origin"]),
        "palm_length_mm": _round(frame["palm_length_mm"], 6),
        "volar_is": ("+N, signed for this side alone by "
                     "hand.palm_frame from this side's own wrist"),
        "right_handed": "N = F x S, by construction in palm_frame",
    }
    facts["pose"] = {
        "start": (motion or {}).get("start_pose", "neutral"),
        "end": (motion or {}).get("end_pose", "opposition"),
        "motion_kind": (motion or {}).get("kind"),
        "declared_side": (motion or {}).get("side"),
        "name": (motion or {}).get("name"),
        "source": (motion or {}).get("source"),
        "pad_bone": (pads.get("bone") if isinstance(pads, dict)
                     else None),
        "samples_requested": samples,
    }

    projection = {
        "pad_palm_mm": [_round_vec(p, 9) for p in palm_pads],
        "pad_weights": [_round(w, 9) for w in pad_weights],
        "weight_floor": _round(floor, 9),
        "pad_bone": facts["pose"]["pad_bone"],
        "frame": {"F": _round_vec(frame["F"]),
                  "S": _round_vec(frame["S"]),
                  "N": _round_vec(frame["N"]),
                  "origin": _round_vec(frame["origin"]),
                  "palm_length_mm": _round(frame["palm_length_mm"], 9)},
        "motion": {
            "kind": (motion or {}).get("kind"),
            "side": (motion or {}).get("side"),
            "pivot_palm_mm": (
                None if (motion or {}).get("pivot_palm_mm") is None
                else _round_vec(_vec(motion["pivot_palm_mm"]))),
            "axis_palm": (
                None if (motion or {}).get("axis_palm") is None
                else _round_vec(_vec(motion["axis_palm"]))),
            "angle_deg": _round((motion or {}).get("angle_deg"), 9),
            "knots": [
                [_round(t, 9),
                 [_round_vec(row) for row in rot],
                 _round_vec(tr)]
                for t, rot, tr in (transforms or [])],
            "start_pose": facts["pose"]["start"],
            "end_pose": facts["pose"]["end"],
        },
        "target": {
            "point_palm_mm": (None if target_point is None
                              else _round_vec(target_point)),
            "surface_palm_mm": (None if target_surface is None
                                else [_round_vec(p)
                                      for p in target_surface]),
            "space": target_space,
        },
        "samples_requested": samples,
    }
    facts["evidence_digest"] = _canonical_digest(projection)

    if transforms is None or target_point is None:
        return facts

    # --- the trajectory itself ---------------------------------------
    trajectory = []
    posed_pads_at_end = None
    for t, rot, translation in transforms:
        posed = [da.add(da.mat_apply(rot, p), translation)
                 for p in palm_pads]
        centroid = tuple(
            sum(p[i] for p in posed) / float(len(posed))
            for i in range(3))
        trajectory.append({"t": _round(t, 9),
                           "point_palm_mm": _round_vec(centroid, 6)})
        posed_pads_at_end = posed

    points = [_vec(row["point_palm_mm"]) for row in trajectory]
    facts["samples"] = trajectory
    facts["sample_count"] = len(trajectory)

    start, end = points[0], points[-1]

    # --- the across-palm axis, derived from THIS side's own pad ------
    #
    # The positive across-palm direction runs from the neutral pad's own
    # across-coordinate toward the knuckle-row centroid: from the
    # thumb's own side of the hand, across the palm. It is read off this
    # side's geometry and it is NOT derived from the target, so
    # condition 1 and condition 3 remain able to disagree.
    across_offset = start[1]
    if abs(across_offset) <= ZERO_MM:
        stops.add(
            "NO_ACROSS_PALM_DIRECTION",
            "the neutral pad centroid sits on the palm's own mid-line "
            f"(S = {across_offset!r}), so this geometry names no "
            "across-palm direction to measure progress along. STOP: "
            "there is no direction, not a progress of zero.")
        return facts
    across_sign = -1.0 if across_offset > 0.0 else 1.0
    across_hat = (0.0, across_sign, 0.0)
    volar_hat = (0.0, 0.0, 1.0)

    displacement = da.sub(end, start)
    facts["across_palm_progress_mm"] = _round(
        da.dot(displacement, across_hat), 6)
    facts["volar_excursion_mm"] = _round(
        max(da.dot(da.sub(p, start), volar_hat) for p in points), 6)
    # Reported beside the gated displacement because the difference
    # between them is the whole finding on this rig: a pad can sit far
    # volar of the palm plane at rest and DESCEND during opposition.
    # Position is a rest-pose property and a rest pose can be arranged,
    # which is why the gated fact is the displacement.
    facts["volar_position_mm"] = {
        "at_neutral": _round(start[2], 6),
        "at_end": _round(end[2], 6),
        "lowest_on_the_path": _round(min(p[2] for p in points), 6),
        "gated_fact_is": "volar_excursion_mm, the signed displacement",
    }
    facts["target_progress_mm"] = _round(
        da.length(da.sub(target_point, start))
        - da.length(da.sub(target_point, end)), 6)

    steps = [da.length(da.sub(points[i + 1], points[i]))
             for i in range(len(points) - 1)]
    path_length = sum(steps)
    facts["path_length_mm"] = _round(path_length, 6)
    chord = da.length(displacement)
    facts["continuity"] = {
        "steps_measured": len(steps),
        "max_step_mm": _round(max(steps) if steps else None, 6),
        "median_step_mm": _round(
            statistics.median(steps) if steps else None, 6),
        "step_ratio": _round(
            (max(steps) / statistics.median(steps))
            if steps and statistics.median(steps) > ZERO_MM else None, 6),
        "chord_mm": _round(chord, 6),
        "straightness": _round(
            (chord / path_length) if path_length > ZERO_MM else None, 6),
    }

    facts["anatomical_scales_mm"] = {
        "palm_length_mm": _round(frame["palm_length_mm"], 6),
        "knuckle_row_half_width_mm": _round(abs(target_point[1]), 6),
        "pad_to_target_at_neutral_mm": _round(
            da.length(da.sub(target_point, start)), 6),
        "pad_travel_radius_mm": _round(
            da.length(da.sub(start, _vec(
                motion.get("pivot_palm_mm") or (0.0, 0.0, 0.0))))
            if motion.get("pivot_palm_mm") is not None else None, 6),
        "why": ("both raw millimetres and a normalised reading are "
                "required so a threshold generalises past Zyvrax. These "
                "are the scales this measurement can offer; which one a "
                "threshold divides by is z22-o4-calibration's to state "
                "and justify, not this module's to choose."),
    }

    # --- handedness ---------------------------------------------------
    #
    # The palm frame is right-handed (N = F x S) with F distal and N
    # volar, so the INDEX RAY lies at negative S on a left hand and
    # positive S on a right one. That is a chirality fact about the
    # frame construction, not a per-side constant, and it is read from
    # this side's own target point. Measured on the 8.4.0 fixture:
    # Left index tail S = -35.253, Right index tail S = +35.253.
    declared_side = (motion or {}).get("side")
    measured_side = None
    if abs(target_point[1]) <= ZERO_MM:
        stops.add(
            "NO_CHIRALITY_READING",
            "the opposition target sits on the palm's mid-line, so the "
            "index ray names no side and the geometry cannot be asked "
            "which hand it is.")
    else:
        measured_side = "Left" if target_point[1] < 0.0 else "Right"

    sweep_sense = None
    pivot = (None if (motion or {}).get("pivot_palm_mm") is None
             else _vec(motion["pivot_palm_mm"]))
    if pivot is None:
        pivot = (0.0, 0.0, 0.0)
    r0 = da.sub(start, pivot)
    r1 = da.sub(end, pivot)
    sweep = da.cross(r0, r1)
    expected = da.cross(volar_hat, across_hat)
    if da.length(sweep) > ZERO_MM:
        sweep_sense = _round(
            da.dot(da.unit(sweep), da.unit(expected)), 9)

    facts["handedness"] = {
        "declared_side": declared_side,
        "measured_side": measured_side,
        "measured_from": (
            "the sign of the opposition target's across-coordinate in "
            "the canonical palm frame. The frame is right-handed with F "
            "distal and N volar, so the index ray is at negative S on a "
            "left hand and positive S on a right one."),
        "target_across_mm": _round(target_point[1], 6),
        "across_axis_palm": _round_vec(across_hat),
        "across_axis_from": (
            "the neutral pad centroid's own across-coordinate "
            f"({_round(across_offset, 6)} mm), pointing toward the "
            "knuckle-row centroid"),
        "sweep_sense": sweep_sense,
        "sweep_sense_is": (
            "dot(unit(cross(r_start, r_end)), unit(cross(N, across))), "
            "r measured from the motion pivot. Positive is the sense a "
            "closing thumb sweeps in on THIS side. RECORDED, NOT "
            "GATED, and that is a measured decision rather than a "
            "cautious one: driven to failure against the suppressed-"
            "component controls it flips sign on the planar paw, which "
            "condition 2 already owns and owns for a better reason. A "
            "second reading of the same failure is not a second "
            "condition, so condition 5 rests on measured_side == "
            "declared_side alone and this number is reported beside "
            "it."),
        "no_component_mirroring": (
            "every direction above is read off this side's own "
            "geometry. No sign is flipped because of a side NAME, and "
            "there is no argument that takes both sides."),
    }

    # --- the endpoint surface gap ------------------------------------
    if target_surface is None:
        stops.add(
            "MISSING_OPPOSING_SURFACE",
            "target.surface was not supplied, so the real surface gap "
            "at the end pose could not be measured. "
            "endpoint_surface_gap_mm is a REQUIRED fact and a required "
            "fact that is missing is UNMEASURED, which never passes. "
            "See the module docstring: the interface document does not "
            "say where the opposing surface comes from, and it must.")
    elif posed_pads_at_end:
        facts["endpoint_surface_gap_mm"] = _round(
            min(da.length(da.sub(a, b))
                for a in posed_pads_at_end for b in target_surface), 6)

    return facts


# ---------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------

def _threshold(thresholds, key, facts):
    """Find one pre-registered threshold, raw or normalised.

    Returns (value_mm, provenance) or (None, why-not). This module never
    supplies a default: a missing threshold is STOP for that condition,
    which is the difference between "not enough" and "nobody has said
    how much is enough yet".
    """
    if not isinstance(thresholds, dict):
        return None, "no thresholds document was supplied"
    raw = thresholds.get("raw_mm") or {}
    if key in raw and raw[key] is not None:
        return float(raw[key]), {
            "from": f"raw_mm.{key}",
            "version": thresholds.get("version"),
        }
    normalized = thresholds.get("normalized") or {}
    if key in normalized and normalized[key] is not None:
        scale = thresholds.get("scale") or {}
        basis = scale.get("basis")
        scales = facts.get("anatomical_scales_mm") or {}
        scale_mm = scales.get(basis)
        if scale_mm is None:
            return None, (
                f"normalized.{key} is declared against scale basis "
                f"{basis!r}, which this measurement does not carry. "
                f"Available: {sorted(k for k in scales if k != 'why')}")
        return float(normalized[key]) * float(scale_mm), {
            "from": f"normalized.{key} x {basis} ({scale_mm} mm)",
            "version": thresholds.get("version"),
        }
    return None, (f"no pre-registered threshold for {key!r} in raw_mm "
                  "or normalized")


def _signed_condition(name, measured, threshold_key, thresholds, facts,
                      direction_why):
    """Direction first, magnitude second.

    THE DIRECTIONAL HALF NEEDS NO THRESHOLD. A pad that moves the wrong
    way across the palm has failed opposition whatever the numbers say,
    and calling that STOP because nobody has pre-registered a magnitude
    yet would be an absence passing for a doubt. So a wrong sign is
    FAIL, and only a right sign asks the calibration lane how much is
    enough.
    """
    if measured is None:
        return {"verdict": STOP, "measured": None,
                "why": f"{name} was not measured"}
    if measured <= ZERO_MM:
        return {"verdict": FAIL, "measured": measured, "threshold": None,
                "why": direction_why}
    limit, provenance = _threshold(thresholds, threshold_key, facts)
    if limit is None:
        return {"verdict": STOP, "measured": measured,
                "threshold": None,
                "why": ("the direction is right and nobody has "
                        f"pre-registered how much is enough: "
                        f"{provenance}"),
                "direction": PASS}
    return {
        "verdict": PASS if measured >= limit else FAIL,
        "measured": measured,
        "threshold": limit,
        "threshold_from": provenance,
        "why": (f"{measured} mm against a pre-registered "
                f"{limit} mm"),
        "direction": PASS,
    }


def _continuity_condition(facts, thresholds):
    """Executable, continuous, and actually sampled.

    Three structural refusals that need no threshold at all, because
    none of them is a question of degree:

      * a motion that could not be sampled as asked is a TELEPORT. An
        `endpoint` motion declares two poses and no interior; asking it
        for 129 points and receiving 2 is the refusal.
      * a path of zero length went nowhere.
      * a path whose median step is zero while its maximum step is not
        is one JUMP among stationary samples, which is a discontinuity
        however small the jump.
    """
    continuity = facts.get("continuity")
    pose = facts.get("pose") or {}
    requested = pose.get("samples_requested")
    count = facts.get("sample_count") or 0
    if continuity is None:
        return {"verdict": STOP, "measured": None,
                "why": "no trajectory was measured"}
    if requested and count < requested:
        return {
            "verdict": FAIL, "measured": {"requested": requested,
                                          "returned": count},
            "why": (f"the motion yielded {count} of the {requested} "
                    "trajectory points asked for. A motion that "
                    "declares only its endpoints is a teleport, not an "
                    "executable trajectory."),
        }
    if not continuity.get("max_step_mm"):
        return {"verdict": FAIL, "measured": continuity,
                "why": "the pad did not move: the path has zero length"}
    median = continuity.get("median_step_mm")
    if median is None or median <= ZERO_MM:
        return {
            "verdict": FAIL, "measured": continuity,
            "why": ("the median step is zero while the maximum is "
                    f"{continuity.get('max_step_mm')} mm: the pad is "
                    "stationary for most of the path and jumps once. "
                    "That is a discontinuity, not a trajectory."),
        }
    limit, provenance = _threshold(thresholds, "step_ratio_max", facts)
    if limit is None:
        return {"verdict": STOP, "measured": continuity,
                "why": ("the path is continuous and non-degenerate, and "
                        "nobody has pre-registered how uneven a step "
                        f"may be: {provenance}"),
                "direction": PASS}
    ratio = continuity.get("step_ratio")
    return {
        "verdict": PASS if (ratio is not None and ratio <= limit)
        else FAIL,
        "measured": continuity,
        "threshold": limit,
        "threshold_from": provenance,
        "why": f"step_ratio {ratio} against a pre-registered {limit}",
        "direction": PASS,
    }


def _handedness_condition(facts):
    """The declared side against the side the geometry actually is.

    No threshold, and no mirror. A rig, a motion or a fixture authored
    for one hand and reported as the other fails here and only here --
    which is what makes this condition worth having separately from
    condition 1, where a wrong-way motion also lands.
    """
    handedness = facts.get("handedness")
    if not handedness:
        return {"verdict": STOP, "measured": None,
                "why": "handedness was not measured"}
    declared = handedness.get("declared_side")
    measured = handedness.get("measured_side")
    if declared is None:
        return {"verdict": STOP, "measured": handedness,
                "why": "motion.side was not declared, so there is no "
                       "claim for the geometry to contradict"}
    if measured is None:
        return {"verdict": STOP, "measured": handedness,
                "why": "the geometry names no side"}
    if declared != measured:
        return {
            "verdict": FAIL, "measured": handedness,
            "why": (f"declared {declared!r} but the geometry is "
                    f"{measured!r}: the opposition target sits at "
                    f"S = {handedness.get('target_across_mm')} mm in a "
                    "right-handed palm frame with F distal and N volar, "
                    f"which is a {measured} hand."),
        }
    return {"verdict": PASS, "measured": handedness,
            "why": f"declared and measured side agree ({declared})"}


#: The five conditions, in the ruling's order.
CONDITIONS = (
    "across_palm_progress",
    "volar_excursion",
    "target_approach",
    "executable_trajectory",
    "bilateral_handedness",
)


def evaluate(facts, thresholds=None) -> dict:
    """PASS only if all five pass; STOP when evidence is missing.

    PRECEDENCE, and this is a judgement the interface document did not
    make. FAIL outranks STOP. The interface says the overall verdict is
    "STOP -- not FAIL -- when evidence is missing", and that is honoured:
    a run where nothing definitively failed and something was not
    measured is STOP. But a definite failure is KNOWLEDGE, not an
    absence of it, and letting an unrelated missing threshold soften a
    measured wrong-way motion into "we could not tell" would be exactly
    the false-amber this repository keeps paying for. So: any FAIL ->
    FAIL, else any STOP -> STOP, else PASS.

    GATE ELIGIBILITY IS NOT THIS FUNCTION'S TO GRANT. The thresholds
    document carries `gate_eligible`, it starts false, and only the Lead
    flips it after the separation between positive and negative controls
    is demonstrated. Until then every verdict here is ADVISORY, and it
    says so in its own return value.
    """
    stop_reasons = list(facts.get("stop_reasons") or [])

    conditions = {
        "across_palm_progress": _signed_condition(
            "across_palm_progress_mm",
            facts.get("across_palm_progress_mm"),
            "across_palm_progress_mm", thresholds, facts,
            "the pad did not make signed progress across the palm. A "
            "thumb that stays on its own side of the hand, or moves "
            "further onto it, is not opposing."),
        "volar_excursion": _signed_condition(
            "volar_excursion_mm", facts.get("volar_excursion_mm"),
            "volar_excursion_mm", thresholds, facts,
            "the pad made no signed excursion in the volar direction. "
            "This is the planar paw: it moves sideways in the palm "
            "plane and never rises out of it, which is the exact "
            "failure O4 existed to reject and the one the superseded "
            "axis-angle statistic scored 90.000000 deg."),
        "target_approach": _signed_condition(
            "target_progress_mm", facts.get("target_progress_mm"),
            "target_progress_mm", thresholds, facts,
            "the pad ended no closer to the declared opposition target "
            "than it started. A thumb travelling volarly but AWAY from "
            "the target is not opposing."),
        "executable_trajectory": _continuity_condition(facts, thresholds),
        "bilateral_handedness": _handedness_condition(facts),
    }

    # Provenance completeness is reported beside the five conditions
    # rather than folded into one of them, so the calibration lane can
    # read magnitudes from a run whose candidate identity is still being
    # wired without that reading as a geometric verdict.
    provenance_missing = [
        key for key in ("candidate", "evidence_digest", "producer",
                        "coordinate_frame", "pose",
                        "endpoint_surface_gap_mm")
        if facts.get(key) is None]

    verdicts = [c["verdict"] for c in conditions.values()]
    if FAIL in verdicts:
        overall = FAIL
    elif STOP in verdicts or provenance_missing or stop_reasons:
        overall = STOP
    else:
        overall = PASS

    gate_eligible = bool((thresholds or {}).get("gate_eligible"))
    return {
        "schema": "af-o4-trajectory-verdict/1",
        "contract": {"id": OPPOSITION_CONTRACT_ID,
                     "version": OPPOSITION_CONTRACT_VERSION,
                     "fact_key": FACT_KEY},
        "verdict": overall,
        "conditions": conditions,
        "failed": [name for name in CONDITIONS
                   if conditions[name]["verdict"] == FAIL],
        "stopped": [name for name in CONDITIONS
                    if conditions[name]["verdict"] == STOP],
        "provenance_incomplete": provenance_missing,
        "stop_reasons": stop_reasons,
        "candidate": facts.get("candidate"),
        "evidence_digest": facts.get("evidence_digest"),
        "producer": facts.get("producer"),
        "thresholds_version": (thresholds or {}).get("version"),
        "gate_eligible": gate_eligible,
        "authority": (
            "GATE" if gate_eligible
            else "ADVISORY_NOT_GATE_ELIGIBLE"),
        "authority_why": (
            "thresholds.gate_eligible starts false and only the Lead "
            "flips it, and only after the separation between positive "
            "and negative controls is demonstrated."),
        "does_not_transfer": {
            "what": ("any verdict here, to or from "
                     "af-opposition-contract/1"),
            "why": SINGLE_HINGE_RERUN["why_it_does_not_transfer"],
        },
    }


# ---------------------------------------------------------------------
# Leaving the single-hinge family runnable
# ---------------------------------------------------------------------

def single_hinge_family_rotations(samples_coarse=360,
                                  fine_from=60.0, fine_to=120.0,
                                  fine_step=0.05):
    """The 1561 rotations, reconstructed as a list of degrees.

    QUOTED SHAPE, NOT A RE-DERIVED RESULT. `z15-hinge-writer` searched
    "1 deg over the full circle, then 0.05 deg over 60-120 deg"; 360 +
    1201 = 1561, which is the count that lane published. Reconstructing
    the GRID is not reconstructing the FINDING, and nothing here should
    be read as corroborating 0-of-1561 -- see SINGLE_HINGE_RERUN.
    """
    coarse = [i * 360.0 / samples_coarse for i in range(samples_coarse)]
    fine = []
    steps = int(round((fine_to - fine_from) / fine_step)) + 1
    for i in range(steps):
        fine.append(fine_from + i * fine_step)
    return coarse + fine


def single_hinge_family_motions(pivot_palm_mm, axis_palm, angle_deg,
                                side, rotations=None,
                                about_palm=None):
    """(rotation_deg, motion) pairs for the single-hinge family.

    Everything the rerun needs EXCEPT the pad vertex set and the
    opposing surface, which come out of Blender and which this lane is
    forbidden. See SINGLE_HINGE_RERUN["how_to_rerun_under_this_contract"]
    for the whole route and for why today's honest answer is 1561 STOPs.

    `about_palm` is the axis the rigid re-placement rotates the whole
    thumb about -- `toward` in `cmcfixture.single_hinge_regression`,
    i.e. unit(IndexDistal.tail - ThumbProximal.head) in palm
    coordinates. The elected closing hinge is carried round with it,
    which is precisely why the reachable set is one great circle.
    """
    if rotations is None:
        rotations = single_hinge_family_rotations()
    about = da.unit(_vec(about_palm)) if about_palm is not None else None
    base_axis = _vec(axis_palm)
    for deg in rotations:
        axis = base_axis
        if about is not None:
            axis = da.mat_apply(
                da.rotation_about(about, math.radians(deg)), base_axis)
        yield deg, {
            "kind": "hinge",
            "side": side,
            "pivot_palm_mm": list(_vec(pivot_palm_mm)),
            "axis_palm": list(axis),
            "angle_deg": float(angle_deg),
            "start_pose": "neutral",
            "end_pose": "opposition",
            "name": f"single-hinge family, re-placement {deg:g} deg",
            "source": ("the family z15-hinge-writer measured under "
                       "af-opposition-contract/1; rerun separately "
                       "under this contract and recorded separately"),
        }
