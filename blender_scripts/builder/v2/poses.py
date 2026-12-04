"""S2 deformation-QA pose matrix: frozen deterministic pose definitions.

Pure math, no bpy. Each pose is a dict of per-bone rotations
{bone: {"axis": (x,y,z), "angle_deg": a}} with the axis in WORLD space
at rest, applied about the bone's rest head and composed root-down
(see `deform_checks.pose_bone_matrices`). Angles/axes are FROZEN QA
data: they were chosen anatomically for the canonical A-pose body
(character faces -Y, +X is the character's LEFT, arms hanging) and are
part of the deterministic contract — changing them changes the QA
baseline and needs the same care as any frozen threshold.

Sided poses are authored for the LEFT side only; `expand_poses` derives
the exact-mirror right twin (swap .L/.R bone names, mirror the axis
across the x=0 plane: (ax,ay,az) -> (ax,-ay,-az), same angle). A pose
equal to its own mirror is tagged `symmetric` and must deform the body
into an exactly self-mirrored shape; a sided pose and its twin must
deform into exact mirror images of each other — both are hard gates.

Axis cheat-sheet for this body (derived once, verified by the
direction tests): limb hangs/points DOWN (-Z) =>
  axis (-1,0,0)  swings it FORWARD (-Y)   [flexion]
  axis ( 1,0,0)  swings it BACKWARD (+Y)  [extension]
  axis ( 0,-1,0) swings it OUT to +X      [left abduction / lateral]
  axis ( 0,1,0)  curls it toward -X       [left finger curl / adduction]
  axis ( 0,0,1)  spins it about vertical  [twist / rotation]
For UP-pointing chains (spine, neck, head) the sagittal axes invert:
  axis ( 1,0,0)  bends it FORWARD (-Y); axis (-1,0,0) bends it BACKWARD.
Fingers point down with the left palm facing the thigh (-X), so the
left curl axis is (0,1,0); the thumb column uses the vertical axis for
opposition sweeps.
"""

from __future__ import annotations

from builder.v2.skeleton2 import (
    BONE_NAMES_V2, DEFAULT_AVATAR, FINGERS,
    digits_for as skeleton_digits_for,
)

# The non-thumb digits, DERIVED from the anatomy contract rather than
# spelled out: the four-digit decision removed Ring, and every literal
# ("Index", "Middle", "Ring", "Little") in this module was a place the
# removal had to be remembered. Now there is none to remember.
_CURLABLE_FINGERS = tuple(f for f in FINGERS if f != "Thumb")

# Bones that QA poses may never rotate: eye bones carry no body weights
# in S2 (no eye geometry until M1B) — posing them would silently test
# nothing.
UNPOSABLE_BONES = frozenset({"Eye.L", "Eye.R"})

MAX_POSE_ANGLE_DEG = 150.0

_FLEX = (-1.0, 0.0, 0.0)     # forward swing for a hanging limb
_EXTEND = (1.0, 0.0, 0.0)    # backward swing
_FLEX_UP = (1.0, 0.0, 0.0)   # forward bend for an up-pointing chain
_EXTEND_UP = (-1.0, 0.0, 0.0)

# The skeleton-fit revision the fist frame/angles below were measured
# against. R3 re-derived the frame and re-fitted every angle against
# the corrected skelfit-2.0.0 chains (anatomical finger PIP/DIP, thumb
# CMC->MCP->IP) on the promoted m1a-r6 canonical body — the fist pose
# is CURRENT production QA data again (no stale marking, no pinned
# transitional FAIL).
FIST_POSE_FIT_VERSION = "skelfit-2.0.0"

# ---- measured hand-fist frame (frozen, derived from the skeleton fit)
# The hand does NOT hang world-axis-aligned: the fitted Hand.L bone
# points (0.483, -0.478, -0.733) — down, forward, and outward — so the
# world-axis curls used by the generic grasp/curl poses are off-plane
# for a true fist. These constants are the measured left-hand frame:
#   _HAND_DIR      Hand.L head->tail direction
#   _HAND_BACK     back-of-hand normal = normalize(cross(_HAND_DIR,
#                  Index1.L head -> Little1.L head)), +x-signed
#   _FIST_HINGE[f] per-finger flexion hinge = normalize(cross(
#                  _HAND_BACK, finger-1 bone direction))
#   _THUMB_OPP     thumb opposition/wrap axis = normalize(cross(
#                  Thumb1 direction, Thumb1 head -> Middle1 head)) —
#                  rotating the thumb column about it carries the pad
#                  toward the finger row (the CMC opposition plane)
# Frozen as literals (right hand mirrors automatically); the unit test
# test_fist_frame_matches_the_frozen_skeleton_fit re-derives them from
# the fitted skeleton and fails on any drift.
_HAND_DIR = (0.483193, -0.478145, -0.733418)
_HAND_BACK = (0.87541, 0.250949, 0.413137)
_FIST_HINGE = {
    "Index": (0.028729, 0.826159, -0.562704),
    "Middle": (-0.082108, 0.919458, -0.384519),
    "Little": (-0.290059, 0.956416, 0.033668),
    "Thumb": (0.25426, 0.487838, -0.835084),
}
_THUMB_OPP = (0.634232, -0.386322, 0.669705)
assert set(_FIST_HINGE) >= set(FINGERS), (
    f"poses._FIST_HINGE covers {sorted(_FIST_HINGE)!r}, which does not "
    f"include {DEFAULT_AVATAR}'s digits {sorted(FINGERS)!r}"
)
# Fist fitted by measurement on the m1a-r6 canonical body: MCP-deep
# distribution (base fold carries the finger mass to the palm — the
# rounder 105/105 split left visible tunnels between the curl arcs and
# the palm), fingertips at +4..+5 mm signed palm-plane height (light
# contact), the ulnar-most finger closing slightly deeper. That
# finger's MCP rotation COMPOSES a small adduction about the
# back-of-hand normal into one axis-angle (closing the rest-pose
# finger splay so the fist packs with no see-through gap):
# R(_HAND_BACK, adduct) o R(hinge, mcp), frozen here and re-derived
# from the fit by the frame drift test.
#
# The measurements above were taken when the hand had a Ring column
# between Middle and Little; the four-digit contract removed it, so
# the Ring rows are gone and the splay figures that quoted a
# middle-ring / ring-little gap no longer describe this hand. The
# remaining numbers are per-finger and unaffected.
_FIST_ADDUCT_DEG = {"Index": 0.0, "Middle": 0.0, "Little": 10.0}
_FIST_MCP = {  # finger -> (composed axis, full MCP angle)
    "Index": ((0.028729, 0.826159, -0.562704), 110.0),
    "Middle": ((-0.082108, 0.919458, -0.384519), 110.0),
    "Little": ((-0.273629, 0.952231, 0.135586), 115.2776),
}
_FIST_PIP_DIP = {  # finger -> (PIP, DIP) about the finger hinge
    "Index": (100.0, 50.0),
    "Middle": (100.0, 60.0),
    "Little": (105.0, 42.0),
}
# THE TABLES MUST AGREE WITH EACH OTHER, unconditionally. Whether they
# COVER a given avatar is a different question and is answered by
# `fist_tables_for()`, at the point of use.
assert set(_FIST_MCP) == set(_FIST_PIP_DIP) == set(_FIST_ADDUCT_DEG), (
    "poses fist tables disagree with each other: "
    f"MCP {sorted(_FIST_MCP)!r}, PIP/DIP {sorted(_FIST_PIP_DIP)!r}, "
    f"adduction {sorted(_FIST_ADDUCT_DEG)!r}")


class PoseMeasurementMissing(KeyError):
    """A digit this avatar has, that nobody has measured a fist for."""


def fist_tables_for(avatar_id: str = DEFAULT_AVATAR) -> dict:
    """The fist tables restricted to ONE avatar's digits.

    REFUSES rather than inventing. Every number in these tables was
    FITTED BY MEASUREMENT on the m1a-r6 canonical body, and the module
    already records that the Ring rows were deleted when the digit was
    -- "the measurements above were taken when the hand had a Ring
    column between Middle and Little". So a five-digit avatar cannot be
    posed by interpolating a Ring row out of its neighbours: that would
    be a fabricated measurement wearing the same type as a real one,
    and the fist is the pose the hand is JUDGED in.

    The measurement has to be taken on the hand that actually exists.
    Until then this says so, by name, at the point of use -- rather
    than at import, where it would stop unrelated avatars building.
    """
    digits = skeleton_digits_for(avatar_id)
    curlable = tuple(d for d in digits if d != "Thumb")
    missing = sorted(
        {d for d in digits if d not in _FIST_HINGE}
        | {d for d in curlable if d not in _FIST_MCP})
    if missing:
        raise PoseMeasurementMissing(
            f"{avatar_id} has {missing!r}, and no fist has been "
            f"measured for those digits. The tables here were fitted "
            f"on the m1a-r6 canonical body and a missing row may not "
            f"be interpolated from its neighbours -- measure the pose "
            f"on the hand that exists.")
    return {
        "digits": digits,
        "curlable": curlable,
        "hinge": {d: _FIST_HINGE[d] for d in digits},
        "mcp": {d: _FIST_MCP[d] for d in curlable},
        "pip_dip": {d: _FIST_PIP_DIP[d] for d in curlable},
        "adduct_deg": {d: _FIST_ADDUCT_DEG[d] for d in curlable},
    }
# Thumb: the metacarpal sweeps across the palm about the hand axis
# (CMC opposition), then the MCP/IP wrap about _THUMB_OPP lays the pad
# over the curled index/middle middle phalanges (measured 20.9 mm to
# the nearer phalanx axis = light surface contact, +7 mm in front of
# the palm plane, tip short of the index tip along the knuckle row —
# across the fist, never a peg beside it; IP at 80 deg keeps the tip
# fold soft where 90 pinched a visible crease).
_FIST_THUMB = {"sweep": 70.0, "flex2": 50.0, "flex3": 80.0}

# The fist CLOSES as an anatomical sequence, not a uniform scale: MCP
# flexion establishes the arc first, PIP folds the middle phalanges,
# DIP tucks the tips last; the thumb opposes across the palm early and
# wraps only in the second half. Each ramp is linear in the stage
# parameter t in [0,1] between its (start, end) window.
_FIST_STAGES = {
    "mcp": (0.0, 0.8),
    "pip": (0.1, 0.9),
    "dip": (0.25, 1.0),
    "sweep": (0.0, 0.6),
    "wrap": (0.5, 1.0),
}


def _stage_ramp(t: float, window: tuple[float, float]) -> float:
    lo, hi = window
    if t <= lo:
        return 0.0
    if t >= hi:
        return 1.0
    return (t - lo) / (hi - lo)


def fist_rotations(t: float = 1.0) -> dict:
    """The left-hand fist at closing stage t in [0,1] (1 = closed).
    Deterministic staged ramps (see _FIST_STAGES); zero-angle joints
    are omitted (the pose table forbids zero rotations)."""
    ramps = {k: _stage_ramp(t, w) for k, w in _FIST_STAGES.items()}
    rotations = {}
    for finger, (axis, mcp) in _FIST_MCP.items():
        pip, dip = _FIST_PIP_DIP[finger]
        hinge = _FIST_HINGE[finger]
        angle = mcp * ramps["mcp"]
        if angle > 0.0:
            rotations[f"{finger}1.L"] = _rot(axis, angle)
        for joint, full, ramp in ((2, pip, ramps["pip"]),
                                  (3, dip, ramps["dip"])):
            angle = full * ramp
            if angle > 0.0:
                rotations[f"{finger}{joint}.L"] = _rot(hinge, angle)
    sweep = _FIST_THUMB["sweep"] * ramps["sweep"]
    if sweep > 0.0:
        rotations["Thumb1.L"] = _rot(_HAND_DIR, sweep)
    for joint, key in ((2, "flex2"), (3, "flex3")):
        angle = _FIST_THUMB[key] * ramps["wrap"]
        if angle > 0.0:
            rotations[f"Thumb{joint}.L"] = _rot(_THUMB_OPP, angle)
    return rotations
_ABDUCT_L = (0.0, -1.0, 0.0)  # left limb out to +X
_CURL_L = (0.0, 1.0, 0.0)    # left fingers toward the palm (-X)
_TWIST_UP = (0.0, 0.0, 1.0)


def _rot(axis, angle):
    return {"axis": tuple(axis), "angle_deg": float(angle)}


def _fingers_curl(side: str, families=FINGERS, angle=(55.0, 65.0, 55.0)) -> dict:
    """Full curl for the named finger families on one side."""
    axis = _CURL_L if side == ".L" else (0.0, -1.0, 0.0)
    rotations = {}
    for finger in families:
        for joint, a in zip((1, 2, 3), angle):
            rotations[f"{finger}{joint}{side}"] = _rot(axis, a)
    return rotations


# ---- the authored pose table ----------------------------------------
# name -> {"group": ..., "sided": bool, "render": bool,
#          "rotations": {bone: rot}}
# Sided poses are authored LEFT; expand_poses adds the .R mirror twin.

def _authored_poses() -> dict[str, dict]:
    poses: dict[str, dict] = {}

    def add(name, group, rotations, sided=True, render=False):
        poses[name] = {
            "group": group,
            "sided": sided,
            "render": render,
            "rotations": rotations,
        }

    # -- shoulders / clavicle / armpit (first-class) --
    add("shoulder_lateral_raise", "shoulders", {
        "Shoulder.L": _rot(_ABDUCT_L, 10.0),
        "UpperArm.L": _rot(_ABDUCT_L, 60.0),
    }, render=True)
    add("shoulder_forward_raise", "shoulders", {
        "Shoulder.L": _rot(_FLEX, 8.0),
        "UpperArm.L": _rot(_FLEX, 75.0),
    })
    add("shoulder_overhead_raise", "shoulders", {
        "Shoulder.L": _rot(_ABDUCT_L, 20.0),
        "UpperArm.L": _rot(_ABDUCT_L, 130.0),
    }, render=True)
    add("shoulder_extension", "shoulders", {
        "UpperArm.L": _rot(_EXTEND, 35.0),
    })

    # -- elbows --
    add("elbow_bend_moderate", "elbows", {"LowerArm.L": _rot(_FLEX, 45.0)})
    add("elbow_bend_strong", "elbows", {"LowerArm.L": _rot(_FLEX, 90.0)}, render=True)
    add("elbow_bend_max", "elbows", {"LowerArm.L": _rot(_FLEX, 135.0)})

    # -- wrists --
    add("wrist_flex", "wrists", {"Hand.L": _rot(_FLEX, 60.0)})
    add("wrist_extend", "wrists", {"Hand.L": _rot(_EXTEND, 45.0)})
    add("wrist_deviation", "wrists", {"Hand.L": _rot(_ABDUCT_L, 25.0)})

    # -- hands / fingers --
    # R3: the whole closed-hand family is one anatomical closing
    # sequence about the measured skelfit-2.0.0 hinges (fist_rotations,
    # staged ramps): open -> 25% -> half curl (50%) -> 75% -> fist.
    add("hand_open", "fingers", {
        f"{finger}1.L": _rot((0.0, -1.0, 0.0), 12.0) for finger in FINGERS
    }, render=True)
    add("fist_close_25", "fingers", fist_rotations(0.25))
    add("hand_half_curl", "fingers", fist_rotations(0.5), render=True)
    add("fist_close_75", "fingers", fist_rotations(0.75))
    add("hand_fist", "fingers", fist_rotations(1.0), render=True)
    add("thumb_opposition", "fingers", {
        "Thumb1.L": _rot(_HAND_DIR, 55.0),
        "Thumb2.L": _rot(_THUMB_OPP, 30.0),
    }, render=True)
    # per-digit curls flex about the measured per-finger hinges (the
    # corrected pivots make the world-axis curls of the v1 era
    # off-plane); the thumb curl is a smaller opposition + wrap
    add("thumb_curl", "fingers", {
        "Thumb1.L": _rot(_HAND_DIR, 35.0),
        "Thumb2.L": _rot(_THUMB_OPP, 40.0),
        "Thumb3.L": _rot(_THUMB_OPP, 45.0),
    })
    for family in _CURLABLE_FINGERS:
        hinge = _FIST_HINGE[family]
        add(f"{family.lower()}_curl", "fingers", {
            f"{family}1.L": _rot(hinge, 55.0),
            f"{family}2.L": _rot(hinge, 65.0),
            f"{family}3.L": _rot(hinge, 55.0),
        })

    # -- spine / torso --
    add("spine_forward_bend", "spine", {
        "Spine": _rot(_FLEX_UP, 22.0),
        "Chest": _rot(_FLEX_UP, 18.0),
        "UpperChest": _rot(_FLEX_UP, 8.0),
    }, sided=False, render=False)
    add("spine_backward_bend", "spine", {
        "Spine": _rot(_EXTEND_UP, 15.0),
        "Chest": _rot(_EXTEND_UP, 12.0),
        "UpperChest": _rot(_EXTEND_UP, 6.0),
    }, sided=False)
    add("spine_lateral_bend", "spine", {
        "Spine": _rot((0.0, 1.0, 0.0), 14.0),
        "Chest": _rot((0.0, 1.0, 0.0), 12.0),
        "UpperChest": _rot((0.0, 1.0, 0.0), 6.0),
    })
    add("torso_twist", "spine", {
        "Spine": _rot(_TWIST_UP, 18.0),
        "Chest": _rot(_TWIST_UP, 14.0),
        "UpperChest": _rot(_TWIST_UP, 8.0),
    }, render=True)

    # -- hips / pelvis / crotch (first-class) --
    add("hip_flex", "hips", {"UpperLeg.L": _rot(_FLEX, 80.0)}, render=True)
    add("hip_extension", "hips", {"UpperLeg.L": _rot(_EXTEND, 25.0)})
    add("hip_abduction", "hips", {"UpperLeg.L": _rot(_ABDUCT_L, 40.0)}, render=True)
    add("hip_rotation", "hips", {"UpperLeg.L": _rot(_TWIST_UP, 30.0)})

    # -- knees --
    add("knee_bend_moderate", "knees", {
        "UpperLeg.L": _rot(_FLEX, 25.0),
        "LowerLeg.L": _rot(_EXTEND, 45.0),
    })
    add("knee_bend_strong", "knees", {
        "UpperLeg.L": _rot(_FLEX, 40.0),
        "LowerLeg.L": _rot(_EXTEND, 90.0),
    }, render=True)
    add("knee_bend_max", "knees", {
        "UpperLeg.L": _rot(_FLEX, 55.0),
        "LowerLeg.L": _rot(_EXTEND, 130.0),
    })

    # -- ankles / feet / toes --
    add("ankle_plantarflex", "feet", {"Foot.L": _rot(_EXTEND, 40.0)})
    add("ankle_dorsiflex", "feet", {"Foot.L": _rot(_FLEX, 25.0)}, render=True)
    add("foot_roll", "feet", {"Foot.L": _rot((0.0, -1.0, 0.0), 25.0)})
    add("toe_bend", "feet", {"Toe.L": _rot(_EXTEND, 35.0)}, render=True)

    # -- combined / compound --
    add("deep_crouch", "combined", {
        "UpperLeg.L": _rot(_FLEX, 100.0), "UpperLeg.R": _rot(_FLEX, 100.0),
        "LowerLeg.L": _rot(_EXTEND, 120.0), "LowerLeg.R": _rot(_EXTEND, 120.0),
        "Foot.L": _rot(_FLEX, 20.0), "Foot.R": _rot(_FLEX, 20.0),
        "Spine": _rot(_FLEX_UP, 25.0), "Chest": _rot(_FLEX_UP, 12.0),
        "UpperArm.L": _rot(_FLEX, 45.0), "UpperArm.R": _rot(_FLEX, 45.0),
    }, sided=False, render=True)
    add("arms_overhead_both", "combined", {
        "Shoulder.L": _rot(_ABDUCT_L, 20.0),
        "Shoulder.R": _rot((0.0, 1.0, 0.0), 20.0),
        "UpperArm.L": _rot(_ABDUCT_L, 130.0),
        "UpperArm.R": _rot((0.0, 1.0, 0.0), 130.0),
        "Neck": _rot(_EXTEND_UP, 10.0),
    }, sided=False, render=True)
    add("running_stride", "combined", {
        "UpperLeg.L": _rot(_FLEX, 40.0),
        "LowerLeg.L": _rot(_EXTEND, 35.0),
        "UpperLeg.R": _rot(_EXTEND, 22.0),
        "LowerLeg.R": _rot(_EXTEND, 30.0),
        "UpperArm.L": _rot(_EXTEND, 28.0),
        "UpperArm.R": _rot(_FLEX, 35.0),
        "LowerArm.R": _rot(_FLEX, 55.0),
        "Spine": _rot(_TWIST_UP, 10.0),
    }, render=True)
    add("reach_and_grasp", "combined", {
        "Shoulder.L": _rot(_FLEX, 8.0),
        "UpperArm.L": _rot(_FLEX, 85.0),
        "LowerArm.L": _rot(_FLEX, 35.0),
        "Hand.L": _rot(_FLEX, 20.0),
        **_fingers_curl(".L", _CURLABLE_FINGERS, (35.0, 40.0, 35.0)),
        "Thumb1.L": _rot(_TWIST_UP, 40.0),
        "Spine": _rot(_TWIST_UP, 8.0),
    }, render=True)
    add("idle_relaxed", "combined", {
        "LowerArm.L": _rot(_FLEX, 25.0), "LowerArm.R": _rot(_FLEX, 25.0),
        **_fingers_curl(".L", FINGERS, (15.0, 18.0, 15.0)),
        **_fingers_curl(".R", FINGERS, (15.0, 18.0, 15.0)),
        "Neck": _rot(_FLEX_UP, 6.0),
        "Head": _rot(_FLEX_UP, 4.0),
    }, sided=False, render=True)

    return poses


# ---- mirroring + expansion ------------------------------------------

def mirror_bone(name: str) -> str:
    if name.endswith(".L"):
        return name[:-2] + ".R"
    if name.endswith(".R"):
        return name[:-2] + ".L"
    return name


def mirror_rotations(rotations: dict) -> dict:
    """Exact mirror across x=0: swap sides, mirror the axis, same angle."""
    return {
        mirror_bone(bone): {
            "axis": (spec["axis"][0], -spec["axis"][1], -spec["axis"][2]),
            "angle_deg": spec["angle_deg"],
        }
        for bone, spec in rotations.items()
    }


def _normalized(rotations: dict) -> dict:
    return {
        bone: (tuple(spec["axis"]), spec["angle_deg"])
        for bone, spec in rotations.items()
    }


def expand_poses() -> list[dict]:
    """The full frozen matrix: sided poses become name.L + name.R
    (exact mirror twins); unsided poses are verified self-mirror and
    tagged symmetric. Deterministic order."""
    expanded: list[dict] = []
    for name, spec in _authored_poses().items():
        if spec["sided"]:
            left = dict(spec, name=name + ".L", symmetric=False,
                        mirror_of=None, rotations=spec["rotations"])
            right = dict(spec, name=name + ".R", symmetric=False,
                         mirror_of=name + ".L", render=False,
                         rotations=mirror_rotations(spec["rotations"]))
            expanded.extend([left, right])
        else:
            mirrored = mirror_rotations(spec["rotations"])
            symmetric = _normalized(mirrored) == _normalized(spec["rotations"])
            if not symmetric:
                # unsided but not self-mirror: author it as sided instead
                raise ValueError(f"unsided pose {name!r} is not self-mirrored")
            expanded.append(dict(spec, name=name, symmetric=symmetric,
                                 mirror_of=None, rotations=spec["rotations"]))
    for pose in expanded:
        pose.pop("sided")
    return expanded


def validate_poses(poses: list[dict]) -> list[dict]:
    """Pose-table battery: known/posable bones, bounded angles, exact
    mirror pairing, symmetric tags true. [{name, ok, expected, actual}]"""
    checks: list[dict] = []
    known = set(BONE_NAMES_V2)
    by_name = {p["name"]: p for p in poses}

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    dupes = len(poses) - len(by_name)
    check("unique_pose_names", dupes == 0, 0, dupes)

    bad_bones = [
        (p["name"], sorted(set(p["rotations"]) - known))
        for p in poses if set(p["rotations"]) - known
    ]
    check("known_bones_only", not bad_bones, [], bad_bones)

    eye_posed = [p["name"] for p in poses if set(p["rotations"]) & UNPOSABLE_BONES]
    check("no_unposable_bones", not eye_posed, [], eye_posed)

    bad_angle = [
        p["name"] for p in poses
        if any(
            not (0.0 < spec["angle_deg"] <= MAX_POSE_ANGLE_DEG)
            for spec in p["rotations"].values()
        )
    ]
    check("angles_bounded", not bad_angle, f"(0, {MAX_POSE_ANGLE_DEG}]", bad_angle)

    bad_axis = [
        p["name"] for p in poses
        if any(spec["axis"] == (0.0, 0.0, 0.0) for spec in p["rotations"].values())
    ]
    check("axes_non_zero", not bad_axis, [], bad_axis)

    mirror_bad = []
    for p in poses:
        if p["mirror_of"] is None:
            continue
        twin = by_name.get(p["mirror_of"])
        if twin is None or _normalized(mirror_rotations(twin["rotations"])) \
                != _normalized(p["rotations"]):
            mirror_bad.append(p["name"])
    check("mirror_twins_exact", not mirror_bad, [], mirror_bad)

    sym_bad = [
        p["name"] for p in poses
        if p["symmetric"] and _normalized(mirror_rotations(p["rotations"]))
        != _normalized(p["rotations"])
    ]
    check("symmetric_tags_true", not sym_bad, [], sym_bad)

    groups = {"shoulders", "elbows", "wrists", "fingers", "spine", "hips",
              "knees", "feet", "combined"}
    missing = sorted(groups - {p["group"] for p in poses})
    check("all_body_groups_covered", not missing, [], missing)

    return checks
