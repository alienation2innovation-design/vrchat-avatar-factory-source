"""Pose the arms, and measure what happens.

WHAT THIS ADDS TO `c9_verify`, which already measured the arms. Every
one of `c9_verify`'s arm facts is taken AT REST: elbow fraction,
segment difference, biacromial width, mirror distance. That is the
pose in which the two vertices weighted 1.000 to a stranger bone were
perfectly still, and they only flew 183.5mm and 163.4mm when the rest
pose itself changed. A rig is not certified by the one pose it was
modelled in.

So this drives the poses the motion contract requires and measures at
each of them. The measurements that only exist because something was
got wrong:

  * ELBOW BEND IS A SIGN. Recorded against the flexion axis the
    ANATOMY CONTRACT declares. Where the contract declares none, the
    sign is recorded as None and the direction gate reports UNMEASURED
    -- a guessed flexion axis would turn that gate into a coin toss,
    which is worse than not having it.

  * REACH IS PER DIRECTION AND NEVER POOLED. Zyvrax passes lateral
    reach by 3mm on a biacromial width 25% wider than a human of that
    scale, while forward, overhead and cross-body all fail. One
    pooled number reads green.

  * REACH IS NORMALISED AGAINST EYE HEIGHT, because that is what
    VRChat scales a wearer on. Skeleton height is carried alongside
    for diagnosis and is not the denominator.

THE SCENE IS RESTORED EXACTLY AFTERWARDS. A forensic probe that leaves
the avatar posed is a probe that ships its own measurement into the
build.

Run:
    blender -b <blend> -P blender_scripts/authoring/motion/arm_sweep.py \\
        -- --avatar lord-zyvrax --out <dir> --generation <sha12>
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

# BEFORE THE FIRST PACKAGE IMPORT, for the reason `run_sweeps.py`
# already records: Blender runs a `--python` script with the SCRIPT's
# directory on `sys.path`, not the repository's, so
# `blender_scripts.authoring.motion` is not importable until this
# happens -- and the three lines inside `motion.common` run too late,
# because importing the package is what needs the path.
#
# WITHOUT THESE, THE INVOCATION IN THIS MODULE'S OWN DOCSTRING FAILS.
# Measured: `blender -b <blend> -P blender_scripts/authoring/motion/
# arm_sweep.py -- --avatar lord-zyvrax --out <dir>` exits on
# `ModuleNotFoundError: No module named 'blender_scripts'`. Every run
# to date has gone through `run_sweeps.py`, which carries the lines, so
# the documented direct command had never been exercised.
REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.motion import common as motion_common  # noqa: E402
from factory.motion import elbowhinge  # noqa: E402
from factory.motion import sweep as sweep_mod  # noqa: E402

try:                                              # pragma: no cover
    import bpy
    from mathutils import Matrix, Quaternion, Vector
except ImportError:                               # pragma: no cover
    bpy = None

#: How each required arm sweep poses the chain: (bone role, axis,
#: degrees). Declared as data so a new pose is a table row rather than
#: a branch, and so the harness and the contract can be compared.
POSES = {
    "arm.rest": [],
    # AIMED POSES. These five used to be `[]` (which is REST: the arm
    # about 49 degrees BELOW horizontal, so "T-pose" and "lateral" were
    # the A-pose) or a local-axis rotation nobody had checked against
    # the rig (`arm.forward` reached +Y, which is BEHIND this
    # character; `arm.overhead` stopped at wrist z 1.673 under a crown
    # at 1.741). Each now drives upper arm, forearm and hand to ONE
    # direction in the character's own frame -- a straight chain --
    # so the pose is what its name says and the reach is measured, not
    # implied. The directions are `factory.motion.sweep.AIM_POSES`.
    "arm.tpose": [("chain", "AIM", "lateral")],
    "arm.forward": [("chain", "AIM", "forward")],
    "arm.lateral": [("chain", "AIM", "lateral")],
    "arm.overhead": [("chain", "AIM", "overhead")],
    "arm.cross_body": [("chain", "AIM", "cross_body")],
    # FLEXION IS NOT AN AXIS NAME, and that is the point. Which local
    # axis closes an elbow is a property of how the armature was
    # built, and this table drove local X on every avatar. On Lord
    # Zyvrax local X bends the forearm SIDEWAYS: swept to 150 degrees
    # it brings the wrist to 138.6mm of the shoulder while the real
    # flexion axis brings it to 112.4mm, and the anatomical minimum
    # the two segment lengths allow is 81.2mm. Four sweeps named
    # `elbow` were bending something that is not the elbow.
    #
    # `FLEXION` resolves through the anatomy contract's
    # `arm_chains[].elbow_bend_axis`. A contract that declares none
    # leaves the bone AT REST and the sample says so, because a
    # harness that falls back to an axis nobody declared is the
    # hard-coded table again with an extra step.
    "arm.elbow_15": [("lower", "FLEXION", 15.0)],
    "arm.elbow_45": [("lower", "FLEXION", 45.0)],
    "arm.elbow_90": [("lower", "FLEXION", 90.0)],
    "arm.elbow_135": [("lower", "FLEXION", 135.0)],
    "arm.pronation": [("lower", "Y", 80.0)],
    "arm.supination": [("lower", "Y", -80.0)],
    "wrist.flex": [("hand", "X", -60.0)],
    "wrist.extend": [("hand", "X", 60.0)],
    "wrist.lateral": [("hand", "Z", 25.0)],
    "wrist.rotate": [("hand", "Y", 45.0)],
}

AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}

#: How far the elbow-flexion probe turns the forearm looking for the
#: axis that CLOSES the arm. Swept rather than sampled once: at 45
#: degrees this rig answers `Z`, at 90 it answers `X`, and only the
#: axis that goes on closing is the flexion axis.
ELBOW_PROBE_DEGREES = (30.0, 60.0, 90.0, 120.0, 150.0)


def _bone(armature, name):
    return armature.pose.bones.get(name)


def _world_head(armature, bone):
    return armature.matrix_world @ bone.head


def _rotate(bone, axis: str, degrees: float):
    bone.rotation_mode = "QUATERNION"
    vector = [0.0, 0.0, 0.0]
    vector[AXIS_INDEX[axis]] = 1.0
    _rotate_about(bone, vector, degrees)


def _rotate_about(bone, axis_vector, degrees: float):
    """Rotate about an arbitrary local axis. `_rotate` is the special
    case where the axis is one of the three; the mirrored side needs
    the general form because its axis is derived from the rest
    skeleton rather than named."""
    bone.rotation_mode = "QUATERNION"
    bone.rotation_quaternion = Quaternion(
        Vector([float(value) for value in axis_vector]),
        math.radians(degrees))


def _rest3(armature, bone_name):
    """A bone's rest matrix in ARMATURE space, as nested lists.

    Handed to `factory.motion.sweep` as plain numbers so the mirror
    arithmetic stays testable without Blender.
    """
    bone = armature.data.bones.get(bone_name)
    if bone is None:
        return None
    matrix = bone.matrix_local.to_3x3()
    return [[float(matrix[row][col]) for col in range(3)]
            for row in range(3)]


def _pose_bone_vector(armature, bone):
    """A pose bone's head->tail in ARMATURE space."""
    return Vector(bone.tail) - Vector(bone.head)


def _aim(armature, bone, direction_world, along=None):
    """Swing `bone` (about its own head) so `along` -- by default its
    own axis -- points along `direction_world`.

    A pure swing: the rotation axis is perpendicular to both vectors,
    so no twist is spent getting there. `direction_world` is converted
    into armature space here, because pose bones live in it.
    """
    to_arm = armature.matrix_world.to_3x3().inverted()
    target = (to_arm @ Vector([float(v) for v in direction_world]))
    target.normalize()
    current = Vector(along) if along is not None         else _pose_bone_vector(armature, bone)
    current.normalize()
    swing = current.rotation_difference(target).to_matrix().to_4x4()
    pivot = Matrix.Translation(Vector(bone.head))
    bone.matrix = pivot @ swing @ pivot.inverted() @ bone.matrix
    bpy.context.view_layer.update()


def _digit_bones_on(anatomy, side):
    """(digit, last-joint bone name) per physical digit on `side`."""
    out = []
    for digit in anatomy.digits_on(side):
        joints = anatomy.joints(digit)
        if joints:
            out.append((digit, anatomy.bone(side, digit, joints[-1])))
    return out


def _digit_tip(armature, anatomy, side, wrist_world):
    """The farthest digit tail from the wrist, in WORLD space.

    `hand.tail` is a bone's end, not a fingertip; the reach a wearer
    has is to where the fingers end. None when no digit bone exists.
    """
    best = None
    for digit, name in _digit_bones_on(anatomy, side):
        bone = _bone(armature, name)
        if bone is None:
            continue
        point = armature.matrix_world @ bone.tail
        distance = (point - wrist_world).length
        if best is None or distance > best[0]:
            best = (distance, digit, point)
    return best


def _tip_axis(armature, anatomy, side, hand):
    """Wrist -> the farthest digit tip, in ARMATURE space, or None."""
    wrist_world = armature.matrix_world @ hand.head
    found = _digit_tip(armature, anatomy, side, wrist_world)
    if found is None:
        return None
    tip_arm = armature.matrix_world.inverted() @ found[2]
    return tip_arm - Vector(hand.head)


def _aim_chain(armature, anatomy, side, chain_bones, upper_dir,
               lower_dir, hand_dir):
    """Drive upper -> lower -> hand, in that order, each to its own
    direction. The hand is aimed by its FARTHEST FINGERTIP rather than
    by its bone axis, so the straight chain ends on a fingertip."""
    upper, lower, hand = chain_bones
    _aim(armature, upper, upper_dir)
    _aim(armature, lower, lower_dir)
    _aim(armature, hand, hand_dir,
         along=_tip_axis(armature, anatomy, side, hand))


def _clear(armature):
    for bone in armature.pose.bones:
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        bone.location = Vector((0.0, 0.0, 0.0))
        bone.scale = Vector((1.0, 1.0, 1.0))


def _elbow_sign(anatomy, side, upper, lower, agrees=None):
    """How far the elbow bent, and whether it bent the RIGHT way.

    Returns (degrees, sign), sign None when the contract declares no
    flexion axis. None is the honest answer and the gate reports
    UNMEASURED; a guess would make it a coin toss.

    THE SIGN IS THE DECLARATION SCORED AGAINST THE RIG, not against
    the pose. Reading back the rotation this harness just applied and
    checking it against the axis the harness was told to apply is a
    tautology -- it can only ever agree. What the gate is for is the
    case where the declaration and the armature disagree: a contract
    that says +Z is flexion on a rig where +Z opens the arm. So
    `agrees` comes from `elbow_flexion_probe`, which turns the forearm
    both ways and measures which direction actually closes it, and a
    disagreement makes every elbow pose report its full bend angle as
    bent backwards.

    A STRAIGHT REST POSE CANNOT ANSWER THIS GEOMETRICALLY. From a
    T-pose both directions bring the wrist nearer the shoulder, so
    there is no purely geometric definition of "backwards" -- which is
    exactly why the axis has to be declared, and why the declaration
    has to be checkable.
    """
    forearm = (lower.tail - lower.head).normalized()
    upper_arm = (upper.tail - upper.head).normalized()
    degrees = math.degrees(
        math.acos(max(-1.0, min(1.0, upper_arm.dot(forearm)))))
    if not anatomy.elbow_flexion(side):
        return degrees, None
    if agrees is None:
        return degrees, None
    return degrees, (1 if agrees else -1)


def _rot3(matrix):
    """The pure rotation of a Blender matrix as nested lists (scale and shear removed)."""
    rotation = matrix.to_3x3().to_quaternion().to_matrix()
    return [[float(rotation[row][col]) for col in range(3)] for row in range(3)]


def _upper_pose_rest(armature, chain):
    upper_name = chain["upper"]
    rest = _rot3(armature.matrix_world @ armature.data.bones[upper_name].matrix_local)
    pose = _rot3(armature.matrix_world @ armature.pose.bones[upper_name].matrix)
    return rest, pose


def _bound_flexion_move(armature, binding, anatomy, side, degrees):
    """`FLEXION` about the candidate's AUTHORED hinge: (bone-local axis, degrees).

    The hinge is a world direction, rigid with the upper arm at the bind. The forearm is turned about it by posing the lower bone about the
    local axis whose world image is that hinge (`rest^-1 @ hinge`); a positive angle swings the forearm ANTERIORLY. No axis is searched for and the
    contract's local axis is never consulted."""
    chain = anatomy.arm(side)
    lower_rest = _rot3(armature.matrix_world @ armature.data.bones[chain["lower"]].matrix_local)
    upper_rest, upper_pose = _upper_pose_rest(armature, chain)
    hinge = elbowhinge.carried_hinge(binding["sides"][side]["hinge"], upper_rest, upper_pose)
    return list(elbowhinge.local_axis_for(hinge, lower_rest)), degrees


def _world_dir(armature, tail, head):
    """A segment direction in world space in DOUBLE arithmetic: the float32 endpoints are converted first, then subtracted and rotated, so no extra float32 error is created."""
    matrix = armature.matrix_world.to_3x3()
    delta = [float(t) - float(h) for t, h in zip(tail, head)]
    return tuple(sum(float(matrix[row][col]) * delta[col] for col in range(3)) for row in range(3))


def _bound_elbow_fields(armature, binding, anatomy, side, upper, lower):
    """The elbow's sample fields about the CARRIED authored hinge: sign, magnitude and the inverse control from ONE signed flexion (`elbowhinge.elbow_fields`)."""
    chain = anatomy.arm(side)
    upper_dir = _world_dir(armature, upper.tail, upper.head)
    fore_dir = _world_dir(armature, lower.tail, lower.head)
    upper_rest, upper_pose = _upper_pose_rest(armature, chain)
    hinge = elbowhinge.carried_hinge(binding["sides"][side]["hinge"], upper_rest, upper_pose)
    return elbowhinge.elbow_fields(upper_dir, fore_dir, hinge)


def _flexion_move(anatomy, side, degrees):
    """Resolve a `FLEXION` pose into (axis vector, degrees), or None.

    None means the contract declares no flexion axis for this side, so
    there is no such pose to strike.
    """
    axis = anatomy.elbow_flexion(side)
    if not axis:
        return None
    vector = [0.0, 0.0, 0.0]
    vector[AXIS_INDEX[axis["local_axis"]]] = 1.0
    sign = 1.0 if axis.get("positive_is_flexion", True) else -1.0
    return vector, degrees * sign


def sample_pose(anatomy, armature, sweep_id, side, shell=None,
                agrees=None, hinge_binding=None):
    """One measurement, at one pose, on one side.

    With `hinge_binding` the elbow's sign is the signed flexion about the candidate's authored hinge (see `factory.motion.elbowhinge`); without it
    the legacy declaration check applies."""
    chain = anatomy.arm(side)
    upper = _bone(armature, chain["upper"])
    lower = _bone(armature, chain["lower"])
    hand = _bone(armature, chain["hand"])
    shoulder = _bone(armature, chain["shoulder"])
    if not all((upper, lower, hand, shoulder)):
        return {"pose": sweep_id, "side": side,
                "chain_intact": False,
                "why": "a declared arm bone is not in this rig"}

    degrees, sign = _elbow_sign(anatomy, side, upper, lower, agrees)
    bound = None
    if hinge_binding is not None:
        bound = _bound_elbow_fields(armature, hinge_binding, anatomy, side, upper, lower)
    world = armature.matrix_world
    wrist = world @ hand.head
    tip = world @ hand.tail
    sample = {
        "pose": sweep_id,
        "side": side,
        "shoulder": [round(v, 6) for v in (world @ upper.head)],
        "elbow": [round(v, 6) for v in (world @ lower.head)],
        "wrist": [round(v, 6) for v in wrist],
        "fingertip": [round(v, 6) for v in tip],
        "elbow_bend_deg": round(degrees, 5),
        "elbow_bend_sign": sign,
        "twist_fraction": _twist_fraction(upper),
        "chain_intact": _chain_intact(upper, lower, hand),
    }
    if bound is not None:
        # sign AND magnitude from the same signed hinge flexion; the legacy 3D deviation is kept as `elbow_total_deviation_deg`
        sample.update(bound)
    found = _digit_tip(armature, anatomy, side, wrist)
    if found is not None:
        sample["digit_tip"] = [round(v, 6) for v in found[2]]
        sample["digit_tip_digit"] = found[1]
    return sample


def _twist_fraction(bone):
    """How much of the twist range this bone has already spent.

    Unity centres its arm muscles on the SUPPLIED rest pose, so twist
    spent at rest is twist no animation can reach. `RigPose.cs`
    measured 0.5268 of it spent on the A-posed master.

    `Quaternion.to_swing_twist` RETURNS THE TWIST AS AN ANGLE, not as
    a second quaternion -- `(swing: Quaternion, angle: float)` -- and
    this function asked the float for `to_axis_angle()`. It raised on
    the first bone of the first pose, which is to say this harness had
    never been run against a rig. The fix is the measurement it always
    meant to take; the reason it is worth a comment is that a sweep
    nobody has executed is indistinguishable from one that works.
    """
    _swing, angle = bone.matrix_basis.to_quaternion().to_swing_twist("Y")
    return round(math.degrees(angle) / 180.0, 6)


def _chain_intact(upper, lower, hand):
    """A wrist that has left its forearm is a rig fault, and it only
    appears under load."""
    return bool(
        (lower.head - upper.tail).length < 1e-4
        and (hand.head - lower.tail).length < 1e-4)


def elbow_flexion_probe(anatomy, armature) -> dict:
    """WHICH WAY this rig's elbow closes, measured rather than assumed.

    Reported as evidence for a human to DECLARE in the anatomy
    contract, and deliberately not fed to `elbow_bend_direction`
    itself. A gate scored against an axis this same harness picked
    would be scoring its own calibration; the contract is where a
    measured anatomical fact becomes a rule, and it carries who
    measured it.

    The test is the one `hand_sweep.measure_bend` uses on a digit --
    turn the forearm each way about each local axis and keep whichever
    brings the WRIST closest to the SHOULDER -- SWEPT THROUGH A RANGE
    rather than tried at one angle. At 45 degrees alone this rig
    answered `Z` by 13mm over `X`, and at 90 it answers `X` by 75mm:
    on a stylised chain more than one axis closes the arm a little
    near rest, and the flexion axis is the one that goes on closing
    it. One sample cannot tell those apart.
    """
    rows = {}
    for side in anatomy.sides:
        chain = anatomy.arm(side)
        upper = _bone(armature, chain["upper"])
        lower = _bone(armature, chain["lower"])
        hand = _bone(armature, chain["hand"])
        if not all((upper, lower, hand)):
            continue
        saved = lower.matrix_basis.copy()
        saved_mode = lower.rotation_mode

        def separation():
            bpy.context.view_layer.update()
            return (hand.head - upper.head).length

        rest = separation()
        best = None
        curve = {}
        for axis, index in sorted(AXIS_INDEX.items()):
            for sign in (1.0, -1.0):
                vector = [0.0, 0.0, 0.0]
                vector[index] = 1.0
                deepest = None
                for degrees in ELBOW_PROBE_DEGREES:
                    _rotate_about(lower, vector, degrees * sign)
                    distance = separation()
                    deepest = distance if deepest is None \
                        else min(deepest, distance)
                key = f"{'+' if sign > 0 else '-'}{axis}"
                curve[key] = round(deepest * 1000.0, 3)
                if best is None or deepest < best[0]:
                    best = (deepest, axis, sign)
        lower.rotation_mode = saved_mode
        lower.matrix_basis = saved
        bpy.context.view_layer.update()
        rows[side] = {
            "local_axis": best[1],
            "positive_is_flexion": best[2] > 0,
            "rest_wrist_to_shoulder_mm": round(rest * 1000.0, 3),
            "flexed_wrist_to_shoulder_mm": round(best[0] * 1000.0, 3),
            "closest_approach_mm_per_direction": curve,
        }
    return {
        "per_side": rows,
        "agree": len({(row["local_axis"], row["positive_is_flexion"])
                      for row in rows.values()}) == 1 if rows else None,
        "why": "evidence for a DECLARATION in the anatomy contract's "
               "`arm_chains[].elbow_bend_axis`, not an input to the "
               "gate. `elbow_bend_direction` reports UNMEASURED until "
               "a human declares the axis, because a harness that "
               "both picks the axis and scores against it measures "
               "nothing.",
    }


def _declaration_check(anatomy, probe) -> dict:
    """Does the contract's declared flexion direction match the rig?

    Per side: True when the declared (axis, direction) is the one the
    probe measured as closing the arm, False when it is the opposite,
    and absent when nothing is declared -- which leaves the sign None
    and `elbow_bend_direction` UNMEASURED.
    """
    per_side, rows = {}, {}
    for side in anatomy.sides:
        declared = anatomy.elbow_flexion(side)
        measured = (probe.get("per_side") or {}).get(side)
        if not declared or not measured:
            continue
        agrees = (
            declared["local_axis"] == measured["local_axis"]
            and bool(declared.get("positive_is_flexion", True))
            == bool(measured["positive_is_flexion"]))
        per_side[side] = agrees
        rows[side] = {
            "declared": {
                "local_axis": declared["local_axis"],
                "positive_is_flexion": bool(
                    declared.get("positive_is_flexion", True))},
            "measured": {
                "local_axis": measured["local_axis"],
                "positive_is_flexion": measured[
                    "positive_is_flexion"]},
            "agrees": agrees,
        }
    return {"per_side": per_side, "rows": rows,
            "why": "the contract's declaration scored against the "
                   "armature. Reading back the rotation the harness "
                   "itself applied could only ever agree; this is "
                   "what makes `elbow_bend_direction` a measurement."}


def _mirror_plan(anatomy, armature, reference: str) -> dict:
    """For every non-reference side, role and authored axis: which
    axis to turn in THAT bone's local frame.

    Derived from the two bones' REST matrices, never from where the
    posed wrists end up. Calibrating it against the endpoints would
    make `sweep_symmetry` a check on its own calibration; deriving it
    from the rest skeleton leaves the gate free to find a chain that
    stops mirroring under load.
    """
    plan = {}
    axis_index = anatomy.side_axis_index()
    for side in anatomy.sides:
        if side == reference:
            continue
        for role in ("shoulder", "upper", "lower", "hand"):
            left_name = anatomy.arm(reference).get(role)
            right_name = anatomy.arm(side).get(role)
            left = _rest3(armature, left_name) if left_name else None
            right = _rest3(armature, right_name) if right_name else None
            if left is None or right is None:
                continue
            for axis, index in AXIS_INDEX.items():
                mirrored = sweep_mod.mirror_pose(
                    left, right, index, 1.0, axis_index)
                if mirrored is None:
                    continue
                plan[(side, role, axis)] = {"axis": mirrored[0]}
    return plan


def mirror_report(anatomy, armature, reference: str) -> dict:
    """What the mirroring derivation found, recorded as a FACT.

    A rig whose correspondence is not diagonal still gets a correct
    geometric mirror -- what it does not get is the reassurance that
    its two chains were built the same way, and this says so rather
    than implying it by silence.
    """
    axis_index = anatomy.side_axis_index()
    rows = {}
    for side in anatomy.sides:
        if side == reference:
            continue
        for role in ("shoulder", "upper", "lower", "hand"):
            left_name = anatomy.arm(reference).get(role)
            right_name = anatomy.arm(side).get(role)
            left = _rest3(armature, left_name) if left_name else None
            right = _rest3(armature, right_name) if right_name else None
            if left is None or right is None:
                continue
            correspondence = sweep_mod.mirror_correspondence(
                left, right, axis_index)
            rows[f"{side}:{role}"] = {
                "clean": sweep_mod.is_cleanly_mirrored(correspondence),
                "correspondence": [
                    [round(value, 6) for value in row]
                    for row in (correspondence or [])],
            }
    return {"reference_side": reference,
            "mirror_axis_index": axis_index,
            "pairs": rows,
            "all_cleanly_mirrored": all(
                row["clean"] for row in rows.values()) if rows
            else None,
            "why": "the pose is authored for the reference side and "
                   "MIRRORED onto the others, because a rotation "
                   "reflects to a rotation about the reflected axis "
                   "by the opposite angle. Driving both sides with "
                   "the same local axis and angle read as 862mm of "
                   "asymmetry at arm.overhead on a skeleton whose "
                   "chains mirror to five decimal places."}


def _rest_world(armature, name):
    bone = armature.data.bones.get(name)
    return (armature.matrix_world @ Vector(bone.head_local)
            if bone else None)


def landmarks(anatomy, armature, crown_m, signs):
    """Concrete reach targets, world space, from the REST skeleton.

    Bone-centre landmarks, said plainly: the chest is the Chest bone's
    head, the face is the midpoint between the eye bones, the head-top
    is the crown height above the Head bone, the overhead point is the
    crown height straight above the reaching arm's own shoulder, and
    the cross-body point is the OPPOSITE shoulder joint. None of them
    is a surface, so `TARGET_CONTACT_MM` reads as a tolerance on a
    landmark, not as skin contact.

    Returns {target: {side: [x, y, z]}}. A landmark whose bone is
    absent is absent, never zero.
    """
    out = {}
    chest = _rest_world(armature, "Chest")
    if chest is not None:
        out["chest"] = {side: list(chest) for side in anatomy.sides}
    left = _rest_world(armature, "LeftEye")
    right = _rest_world(armature, "RightEye")
    if left is not None and right is not None:
        face = (left + right) * 0.5
        out["face"] = {side: list(face) for side in anatomy.sides}
    head = _rest_world(armature, "Head")
    if head is not None and crown_m:
        top = [head.x, head.y, float(crown_m)]
        out["head_top"] = {side: list(top) for side in anatomy.sides}
    shoulders = {side: _rest_world(armature, anatomy.arm(side)["upper"])
                 for side in anatomy.sides}
    if crown_m and all(v is not None for v in shoulders.values()):
        out["overhead"] = {
            side: [p.x, p.y, float(crown_m)]
            for side, p in shoulders.items()}
    if len(anatomy.sides) == 2 and all(
            v is not None for v in shoulders.values()):
        first, second = anatomy.sides
        out["cross_body"] = {first: list(shoulders[second]),
                             second: list(shoulders[first])}
    return out


def measure_targets(anatomy, armature, crown_m, eye_height_m, signs):
    """Pose each arm to reach each landmark two ways and MEASURE.

    `tip`   -- the hand held straight with the forearm, the farthest
               fingertip sent to the landmark;
    `wrist` -- the wrist sent to the landmark (the only way to reach
               something nearer than the straight-hand fold allows).

    The analytic solve only decides where the segments point. The gap
    reported is read from the POSED bones, so a fingertip that is off
    the forearm axis shows up as a gap instead of hiding in the plan.
    Returns (rows, facts).
    """
    axis_index = anatomy.side_axis_index()
    up = anatomy.up_vector()
    points = landmarks(anatomy, armature, crown_m, signs)
    rows = []
    for side in anatomy.sides:
        chain = anatomy.arm(side)
        upper = _bone(armature, chain["upper"])
        lower = _bone(armature, chain["lower"])
        hand = _bone(armature, chain["hand"])
        if not all((upper, lower, hand)):
            continue
        _clear(armature)
        bpy.context.view_layer.update()
        world = armature.matrix_world
        shoulder = world @ upper.head
        upper_len = (world.to_3x3() @ (upper.tail - upper.head)).length
        lower_len = (world.to_3x3() @ (lower.tail - lower.head)).length
        found = _digit_tip(armature, anatomy, side, world @ hand.head)
        hand_reach = found[0] if found else \
            (world.to_3x3() @ (hand.tail - hand.head)).length
        outward = [0.0, 0.0, 0.0]
        outward[axis_index] = signs[side]
        pole = [-u * 1.0 + o * 0.5 for u, o in zip(up, outward)]
        for name, by_side in sorted(points.items()):
            target = by_side.get(side)
            if target is None:
                continue
            for mode, reach in (("tip", lower_len + hand_reach),
                                ("wrist", lower_len)):
                solved = sweep_mod.solve_reach(
                    list(shoulder), target, upper_len, reach, pole)
                _clear(armature)
                bpy.context.view_layer.update()
                elbow = solved["elbow"]
                end = solved["end"]
                up_dir = sweep_mod._unit(
                    sweep_mod._sub(elbow, list(shoulder)))
                low_dir = sweep_mod._unit(sweep_mod._sub(end, elbow))
                _aim_chain(armature, anatomy, side, (upper, lower, hand),
                           up_dir, low_dir, low_dir)
                wrist = world @ hand.head
                found_now = _digit_tip(armature, anatomy, side, wrist)
                tip = list(found_now[2]) if found_now else None
                rows.append(dict(
                    sweep_mod.target_row(
                        name, target, list(shoulder), list(wrist), tip,
                        upper_len + lower_len, solved["gap_m"],
                        eye_height_m, crown_m, mode),
                    side=side, solver_why=solved["why"]))
    _clear(armature)
    bpy.context.view_layer.update()
    return rows, sweep_mod.analyse_targets(rows)


def run(avatar_id, out_dir, generation=None, armature_name=None,
        eye_height_m=None, repo_root=None, hinge_binding=None,
        hinge_binding_sha256=None):
    """Every arm and wrist sweep the contract requires.

    `hinge_binding` is the sealed `af-elbow-hinge-binding/1` document of the candidate being measured. When given, the elbow is posed and scored
    about THAT hinge and the legacy axis search is not run at all; it is re-validated here against the sha the launcher sealed and against the hash
    of the blend actually open, so a hinge for another candidate cannot be used. Without it the legacy contract-axis behaviour is unchanged."""
    anatomy = motion_common.Anatomy.load(avatar_id, repo_root)
    armature = _find_armature(armature_name)
    binding = None
    if hinge_binding is not None:
        binding = motion_common.checked_hinge_binding(
            hinge_binding, anatomy, expected_binding_sha256=hinge_binding_sha256)
    before = {bone.name: bone.matrix_basis.copy()
              for bone in armature.pose.bones}

    # THE POSE IS AUTHORED FOR ONE SIDE AND MIRRORED ONTO THE OTHERS.
    # Driving both sides with the same local axis and the same angle
    # is not the same pose twice: a rotation reflects to a rotation
    # about the reflected axis by the OPPOSITE angle, so +90 about
    # local Z swings one arm forward and the other back. That read as
    # 862mm of asymmetry at `arm.overhead` on a skeleton whose two
    # chains mirror to five decimal places.
    reference = anatomy.sides[0]
    mirror = _mirror_plan(anatomy, armature, reference)

    # REST-ONLY FACTS FIRST. The proportions read bones' rest data and
    # undeformed vertices, so they are the same before and after the
    # poses; they are needed up front because the crown is a reach
    # target. Outward per side is MEASURED from the shoulders.
    props = proportions(anatomy, armature, _body_mesh())
    crown_m = props.get("crown_m")
    rest_shoulders = {
        side: list(armature.matrix_world @ Vector(
            armature.data.bones[anatomy.arm(side)["upper"]].head_local))
        for side in anatomy.sides}
    signs = sweep_mod.side_signs(rest_shoulders, anatomy.side_axis_index())
    forward, up = anatomy.forward_vector(), anatomy.up_vector()

    # WHICH DIRECTION ACTUALLY CLOSES THE ARM, measured before any
    # pose is struck, so `elbow_bend_direction` scores the contract's
    # declaration against the armature rather than against the pose
    # this harness was told to apply.
    if binding is None:
        probe = elbow_flexion_probe(anatomy, armature)
        declaration = _declaration_check(anatomy, probe)
    else:
        # NO AXIS IS SEARCHED FOR. The wrist-to-shoulder closest-approach probe is the substitution the bound hinge replaces; it is not run.
        probe = {"skipped": "the candidate-bound arm-process hinge supersedes the closest-approach axis search",
                 "hinge_binding_sha256": binding["binding_sha256"]}
        declaration = {"per_side": {}, "mode": "BOUND_HINGE", "why": "the elbow is scored against the candidate's authored hinge"}

    reports = []
    try:
        for sweep_id, moves in POSES.items():
            samples = []
            for side in anatomy.sides:
                _clear(armature)
                chain = anatomy.arm(side)
                for role, axis, degrees in moves:
                    if axis == "AIM":
                        direction = sweep_mod.aim_direction(
                            degrees, signs[side],
                            anatomy.side_axis_index(), forward, up)
                        chain_bones = tuple(
                            _bone(armature, chain[r])
                            for r in ("upper", "lower", "hand"))
                        if all(chain_bones):
                            _aim_chain(armature, anatomy, side,
                                       chain_bones, direction,
                                       direction, direction)
                        continue
                    bone = _bone(armature, chain[role])
                    if bone is None:
                        continue
                    if axis == "FLEXION":
                        # Resolved per SIDE, so the mirror plan never
                        # touches it: the contract already declares
                        # each side's own flexion direction, and
                        # mirroring a direction that is already
                        # side-specific would undo it.
                        resolved = (_flexion_move(anatomy, side, degrees) if binding is None
                                    else _bound_flexion_move(armature, binding, anatomy, side, degrees))
                        if resolved is not None:
                            _rotate_about(bone, resolved[0],
                                          resolved[1])
                        continue
                    if side == reference:
                        _rotate(bone, axis, degrees)
                        continue
                    mirrored = mirror.get((side, role, axis))
                    if mirrored is None:
                        # No correspondence could be derived, so
                        # there is no mirrored pose to apply. Posing
                        # it as authored would silently measure a
                        # DIFFERENT pose and report the difference as
                        # rig asymmetry; leaving the bone at rest is
                        # visible in the sample, and `_mirror_plan`
                        # records that it could not be derived.
                        continue
                    _rotate_about(bone, mirrored["axis"], -degrees)
                bpy.context.view_layer.update()
                samples.append(sample_pose(
                    anatomy, armature, sweep_id, side,
                    agrees=declaration["per_side"].get(side),
                    hinge_binding=binding))
            facts = sweep_mod.analyse_arm_sweep(
                samples, anatomy.side_axis_index(), eye_height_m,
                crown_m)
            reports.append(motion_common.sweep_report(
                sweep_id, samples, facts,
                measured_by="blender_scripts/authoring/motion/"
                            "arm_sweep.py",
                generation=generation, section="arms"))
        # CONCRETE TARGETS, inside the same restore-on-exit guard.
        target_rows, target_facts = measure_targets(
            anatomy, armature, crown_m, eye_height_m, signs)
    finally:
        # RESTORED EXACTLY. A probe that leaves the avatar posed is a
        # probe that ships its own measurement into the build.
        for bone in armature.pose.bones:
            bone.matrix_basis = before[bone.name]
        bpy.context.view_layer.update()

    out_dir = Path(out_dir)
    for report in reports:
        motion_common.write_report(
            out_dir / f"{report['sweep'].replace('.', '_')}.json",
            report)

    # The cross-sweep facts: everything measured across every pose at
    # once, which is where symmetry-under-load and the worst backward
    # elbow actually live.
    every = [s for report in reports for s in report["samples"]]
    combined = sweep_mod.analyse_arm_sweep(
        every, anatomy.side_axis_index(), eye_height_m, crown_m)
    # The static proportions the envelope gates read, measured on the
    # same rig in the same run so a certificate cannot mix a sweep
    # from one generation with proportions from another.
    combined.update(props)
    combined["targets"] = target_facts
    combined["target_rows"] = target_rows
    combined["pose_directions"] = {
        pose: {side: [round(v, 6) for v in sweep_mod.aim_direction(
            name, signs[side], anatomy.side_axis_index(), forward, up)]
               for side in anatomy.sides}
        for pose, name in sweep_mod.AIM_POSES.items()}
    # `to_chest` IS THE GEOMETRIC FLOOR, not the deepest pose struck.
    # Both body profiles derive the requirement from |upper - lower|,
    # and a sweep pose answers a different question -- one that moves
    # when somebody adds a row to the table. The posed approach is
    # kept beside it rather than thrown away.
    floor = sweep_mod.minimum_reach(combined.get("upper_arm_mm"),
                                    combined.get("lower_arm_mm"),
                                    eye_height_m)
    if floor and combined.get("reach"):
        posed = combined["reach"].get("to_chest")
        if posed:
            floor["deepest_posed_approach"] = posed
        combined["reach"]["to_chest"] = floor
    combined["mirroring"] = mirror_report(anatomy, armature, reference)
    combined["elbow_flexion_probe"] = probe
    combined["elbow_flexion_declaration"] = declaration
    if binding is not None:
        combined["elbow_hinge"] = hinge_facts(binding, every)
    summary = motion_common.sweep_report(
        "arm.sweep_summary", every, combined,
        measured_by="blender_scripts/authoring/motion/arm_sweep.py",
        generation=generation, section="arms")
    motion_common.write_report(out_dir / "arm_sweep_summary.json",
                               summary)
    return {"reports": reports, "summary": summary,
            "facts": {"arms": combined}}


def hinge_facts(binding, samples) -> dict:
    """What was scored against the bound hinge, and the MUST-FAIL CONTROL that proves the gate can fail.

    The inverted hinge (every hinge negated: anterior flexion read as posterior) is applied to the SAME samples. If it does not produce a backward
    elbow somewhere, the poses never bent the elbow and `elbow_bend_direction` would pass regardless of the rig, so the sweep refuses rather than
    reporting a measurement that could not have failed."""
    real = [abs(float(s.get("elbow_bend_deg") or 0.0)) for s in samples if s.get("elbow_bend_sign") == -1]
    control = [abs(float(s.get("elbow_bend_deg") or 0.0)) for s in samples if s.get("elbow_bend_sign_inverted_control") == -1]
    facts = {
        "binding_sha256": binding["binding_sha256"], "process_sha256": binding["process_sha256"], "hinge_sha256": binding["hinge_sha256"],
        "candidate_sha256": binding["candidate_sha256"], "blend_sha256": binding["blend_sha256"], "lineage": binding["lineage"],
        "sides": {side: row["hinge"] for side, row in binding["sides"].items()},
        "axis_source": "candidate-bound arm-process hinge; no axis search, no contract local axis",
        "real_wrong_way_deg": max(real or [0.0]),                   # full precision: computational, never rounded before the gate or the control reads it
        "wrong_way_rows": [{"pose": s.get("pose"), "side": s.get("side"), "signed_flexion_deg": s.get("elbow_signed_flexion_deg"),
                            "total_deviation_deg": s.get("elbow_total_deviation_deg")} for s in samples if s.get("elbow_bend_sign") == -1],
        "inverted_control_wrong_way_deg": max(control or [0.0]),
        "control_discriminates": bool(control),
        "signed_flexion_deg_range": [min([float(s["elbow_signed_flexion_deg"]) for s in samples if "elbow_signed_flexion_deg" in s] or [0.0]),
                                     max([float(s["elbow_signed_flexion_deg"]) for s in samples if "elbow_signed_flexion_deg" in s] or [0.0])],
    }
    if not facts["control_discriminates"]:
        raise SystemExit("REFUSED: the inverted-hinge control produced no backward elbow, so this sweep could not have failed "
                         "`elbow_bend_direction`; a measurement that cannot fail is not reported.")
    return facts


def proportions(anatomy, armature, mesh=None) -> dict:
    """The arm PROPORTIONS the envelope gates read.

    Measured here rather than only in `c9_verify`, which is the Zyvrax
    correction wave's own stage: an avatar that never went through
    that wave would have no elbow fraction, no chain length and no
    stature, so every envelope gate would be UNMEASURED for ever.

    STATURE COMES FROM THE CONTRACT. `c9_verify` took the maximum Z of
    the body mesh and called it `skull_top`; on a feline that is an
    EAR TIP, and 158.9mm of ears in the denominator carried the frozen
    master's shoulder ratio from 0.29495 to 0.27028 -- across the 0.28
    limit, from FAIL to PASS. The contract's `stature.excludes` says
    what is ornament, and nothing here guesses.
    """
    from blender_scripts.authoring.motion import shoulder_width_probe

    bones = {bone.name: bone for bone in armature.data.bones}

    def head(name):
        bone = bones.get(name)
        return Vector(bone.head_local) if bone else None

    def length(name):
        bone = bones.get(name)
        if bone is None:
            return None
        return (Vector(bone.tail_local)
                - Vector(bone.head_local)).length

    sides = list(anatomy.sides)
    if not sides:
        return {}
    chain_spec = anatomy.arm(sides[0])
    upper = length(chain_spec["upper"])
    lower = length(chain_spec["lower"])
    hand = length(chain_spec["hand"])
    if not upper or not lower:
        return {}
    chain = upper + lower

    facts = {
        "upper_arm_mm": round(upper * 1000.0, 3),
        "lower_arm_mm": round(lower * 1000.0, 3),
        "hand_mm": round(hand * 1000.0, 3) if hand else None,
        "chain_mm": round(chain * 1000.0, 3),
        "elbow_fraction": round(upper / chain, 5),
        "segment_difference_fraction": round(
            abs(upper - lower) / chain, 5),
    }

    # -- the REST pose facts `c9_verify` measured on this avatar's own
    # correction stage, taken here from the contract instead so an
    # avatar that never went through that wave has them too.
    #
    # MIRROR AT REST is not the same measurement as mirror UNDER LOAD,
    # and both gates exist. This one is the modelling tolerance -- two
    # chains agree to a hundredth of a millimetre or the rig is
    # asymmetric -- and it is what proved the asymmetric spike could
    # not have been the skeleton.
    axis_index = anatomy.side_axis_index()
    worst_mirror = None
    if len(sides) == 2:
        for role in ("shoulder", "upper", "lower", "hand"):
            points = [head(anatomy.arm(side).get(role))
                      for side in sides]
            if any(point is None for point in points):
                continue
            mirrored = Vector(points[1])
            mirrored[axis_index] = -mirrored[axis_index]
            delta = (points[0] - mirrored).length
            worst_mirror = delta if worst_mirror is None \
                else max(worst_mirror, delta)
    if worst_mirror is not None:
        facts["mirror_worst_mm"] = round(worst_mirror * 1000.0, 5)

    # REST IS THE MUSCLE REFERENCE. Unity's BuildHumanAvatar takes the
    # supplied rest pose as its reference and runs no alignment step,
    # so a modelled A-pose becomes what Unity believes a T-pose is.
    worst_rest = None
    for side in sides:
        for role in ("upper", "lower"):
            name = anatomy.arm(side).get(role)
            bone = bones.get(name) if name else None
            if bone is None:
                continue
            direction = (Vector(bone.tail_local)
                         - Vector(bone.head_local))
            if direction.length == 0.0:
                continue
            elevation = abs(math.degrees(math.asin(
                max(-1.0, min(1.0, direction.normalized().z)))))
            worst_rest = elevation if worst_rest is None \
                else max(worst_rest, elevation)
    if worst_rest is not None:
        facts["rest_worst_from_horizontal_deg"] = round(worst_rest, 4)

    joints = [head(anatomy.arm(side)["upper"]) for side in sides]
    if len(joints) == 2 and all(joint is not None for joint in joints):
        width = (joints[0] - joints[1]).length
        facts["biacromial_mm"] = round(width * 1000.0, 3)
    wrist = head(chain_spec["hand"])
    if wrist is not None and joints and joints[0] is not None:
        facts["shoulder_to_wrist_mm"] = round(
            (wrist - joints[0]).length * 1000.0, 3)

    if mesh is not None:
        points = [mesh.matrix_world @ vertex.co
                  for vertex in mesh.data.vertices]
        mesh_top = max(point.z for point in points)
        facts["skull_top_m"] = round(mesh_top, 5)

        excludes = anatomy.contract.stature()["excludes"]
        ornament = (
            shoulder_width_probe.ornament_vertices(mesh, excludes)
            if excludes else set())
        crown = (max(point.z for index, point in enumerate(points)
                     if index not in ornament)
                 if ornament else mesh_top)
        facts["crown_m"] = round(crown, 5)
        facts["stature_datum"] = (
            "crown" if ornament else "mesh_top")
        facts["ornament_vertices"] = len(ornament)
        if facts.get("biacromial_mm"):
            facts["biacromial_over_height"] = round(
                facts["biacromial_mm"] / (mesh_top * 1000.0), 5)
            facts["biacromial_over_crown"] = round(
                facts["biacromial_mm"] / (crown * 1000.0), 5)

    eye = head("LeftEye")
    if eye is not None:
        facts["eye_height_m"] = round(float(eye.z), 5)
        if facts.get("shoulder_to_wrist_mm"):
            facts["reach_over_eye_height"] = round(
                facts["shoulder_to_wrist_mm"] / (float(eye.z) * 1000.0),
                5)
    return facts


def _body_mesh():
    """The body shell: the biggest skinned mesh in the file.

    By vertex count rather than by name, so this is not another place
    an avatar's object names are hard-coded.
    """
    meshes = [obj for obj in bpy.data.objects if obj.type == "MESH"]
    return max(meshes, key=lambda obj: len(obj.data.vertices)) \
        if meshes else None


def _find_armature(name=None):
    if name:
        found = bpy.data.objects.get(name)
        if found is None:
            raise SystemExit(f"REFUSED: no armature named {name!r}")
        return found
    armatures = [obj for obj in bpy.data.objects
                 if obj.type == "ARMATURE"]
    if len(armatures) != 1:
        raise SystemExit(
            f"REFUSED: {len(armatures)} armatures in this scene; name "
            f"the one to sweep with --armature")
    return armatures[0]


def main(argv=None):                              # pragma: no cover
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    parser = argparse.ArgumentParser(prog="arm_sweep")
    parser.add_argument("--avatar", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--generation")
    parser.add_argument("--armature")
    parser.add_argument("--eye-height", type=float)
    parser.add_argument("--hinge-binding",
                        help="the sealed af-elbow-hinge-binding/1 json of the candidate being swept")
    parser.add_argument("--hinge-binding-sha256",
                        help="the binding_sha256 the launcher sealed; the file must carry exactly it")
    args = parser.parse_args(argv)
    binding = None
    if args.hinge_binding:
        import json
        binding = json.loads(Path(args.hinge_binding).read_text(encoding="utf-8"))
    run(args.avatar, args.out, args.generation, args.armature,
        args.eye_height, hinge_binding=binding,
        hinge_binding_sha256=args.hinge_binding_sha256)


if __name__ == "__main__":                        # pragma: no cover
    main()
