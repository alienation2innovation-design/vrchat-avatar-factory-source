"""ZYVRAX WAVE 1 -- the arm's foundation, not its mobility.

WHAT WAVE 0 ACTUALLY FOUND. The corrected Unity range sweep reports
159.993 degrees of one-way elbow flexion and a mirror gap of exactly
zero. THE ELBOW WAS NEVER LOCKED. What is wrong is where the chain
STARTS and how its length is DISTRIBUTED, and this stage corrects
exactly that and nothing else. No muscle limit is touched, no rotation
range is changed, and the total arm length is deliberately NOT
finalised here -- that decision needs the reach remeasured against the
corrected foundation first.

THE FOUR CORRECTIONS, AND WHERE EVERY NUMBER COMES FROM.

1. THE SHOULDER JOINTS COME IN.
   `biacromial_mm` is the distance between the two UpperArm heads. It
   measures 513.621mm, which is 0.31849 of the 1612.7mm eye height.
   BOTH commercial body profiles -- `arm-span-convention` and
   `segment-sum-convention` -- carry the same
   `shoulder_width_over_eye_height` band, 0.2450 to 0.2670, target
   0.25479. The avatar is ABOVE it, and being above it is what makes
   `compensating_proportions` fire: the lateral reach passes on width
   the body it is matched to does not have, while forward, overhead
   and cross-body fail. Wide shoulders make cross-body reach HARDER.
   The target is the profiles' own target: 0.25479 of eye height.

2. THE CLAVICLE STOPS DOING THE ARM'S JOB.
   The Shoulder bone is 259.082mm -- 1.48x the 175.587mm humerus --
   and its head sits at x = -1.91mm, ON THE MIDLINE. So the clavicle
   spans the entire half width and the arm root is parked 256.8mm out.
   Unity gives the Shoulder two low-range muscles and VRChat solves
   reach through UpperArm and LowerArm, so none of that span is reach:
   it swings the whole arm through a 259mm radius for a small muscle
   value, which is what "the shoulders feel locked" is made of.
   `clavicle_span_fraction` is 1.00885 against a gate of 0.75. The
   target here is 0.62 -- comfortably inside the gate, and the value at
   which the clavicle head lands 78mm off the midline, which is where
   two earlier independent derivations put it.

3. THE ELBOW MOVES DISTALLY.
   `elbow_fraction` is UpperArm / (UpperArm + LowerArm) and measures
   0.40612 against a band of 0.50-0.60. THE SEGMENTS ARE THE OTHER WAY
   ROUND FROM A HUMAN ARM: the humerus is 175.587mm and the forearm is
   256.761mm, so the visual elbow sits too close to the shoulder and
   the two-bone IK grows an 81.2mm minimum reach
   (`segment_difference_fraction` 0.18775 against a gate of 0.15).
   Both profiles target 0.55. Moving the elbow to 0.55 of the
   shoulder-to-wrist line clears BOTH gates at once and leaves the
   segments differing by 0.10 of the chain.

   A NOTE ON +40.587mm. That figure is exactly the move that puts the
   fraction at 0.50000 -- the bottom EDGE of the band, where the two
   segments become identical. It is arithmetically correct and it is
   not what this stage uses: a value sitting exactly on a gate boundary
   has no margin, and any later arm-length change moves it across.
   0.55 is the target both profiles actually declare.

4. THE HAND COMES INTO LINE WITH ITS OWN FOREARM.
   `wrist_rest_deviation_deg` is the angle between the LowerArm's
   direction and the Hand's, and it measures 15.462 degrees against a
   gate of 10. `rest_is_t_pose` could never see it, because that gate
   measures height above the horizontal plane and this deviation lies
   INSIDE that plane. Unity takes the supplied rest pose as its muscle
   reference, so the deviation is baked into every retargeted hand
   pose. The hand is rotated about the wrist until it is 0.

   AND THE ROTATION CARRIES THE ROLL. It did not always. The first
   version moved head and tail and left each bone's `roll` scalar
   alone, which is a rotation of the DIRECTION and something else of
   the FRAME -- measured on this rig, 7.659 degrees of frame drift on
   Index, 6.073 on Thumb, 5.697 on Little, all different from one
   another. That drift is the entire deformation
   `docs/ARM-HAND-DEFORMATION-BISECT.md` bisected to this stage: the
   digit closing axis is chosen by SEARCH over the local frame, so
   Little's was re-elected from Z to X and the finger closed across
   the palm into Middle, which sits 2.35mm away. The correction is
   unchanged -- the deviation still goes to 0.000, from the same
   quaternion about the same pivot -- and the frames now rotate by
   exactly that quaternion, which leaves the search invariant. The
   argument is in `_rotate_about`, and every run records what it
   achieved in `wrist_frame_carry_error_deg`.

WHAT THIS STAGE DOES NOT DO, ON PURPOSE.
  - It does not change the total arm length. `shoulder_to_wrist_mm` is
    preserved to the millimetre, because the smallest lengthening that
    clears the full commercial envelope can only be computed AFTER the
    foundation moves, and computing it from the old foundation is what
    produced two different answers (+65.11mm and +125.30mm) that
    disagree by more than half the deficit.
  - It does not rebuild the hand. Four digits stay four digits, the
    digit geometry is carried rigidly, and the known-defective parallel
    "thumb" is left exactly as it is. Mixing a hand rebuild into a
    structural arm wave would make the arm measurements unattributable.
  - It does not touch the hips, the feet, the head or the eyes. The
    floor-placement fix is a proven win and a physical PASS is recorded
    against it; nothing here may move the viewpoint. The stage refuses
    if the eye moves at all.

ORDERING. This stage slides joints along X and re-places heads and
tails; it rotates only the hand, about its own wrist. Like `c8_reach`
it does not rotate the upper or lower arm, so a following `c1_tpose`
re-rest remains valid and is not required by this stage.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_correct import c1_tpose      # noqa: E402
from blender_scripts.authoring.lb_correct import common        # noqa: E402

STAGE = "c12_arm_structure"
OUT_BLEND = "c12_arm_structure.blend"

#: The promoted master this wave corrects. Read from the pointer rather
#: than typed, and re-hashed, so the stage cannot silently correct a
#: file that is no longer the master.
POINTER = REPO_ROOT / "builds" / "_work" / "lord-beeruz" / "CURRENT-PC-MASTER.json"

# --- targets, every one of them derived ------------------------------

#: `shoulder_width_over_eye_height`, the target both commercial body
#: profiles declare. contracts/bodies/{arm-span,segment-sum}-convention.
SHOULDER_WIDTH_OVER_EYE_TARGET = 0.25479

#: `clavicle_span_fraction`. The gate is <= 0.75; 0.62 leaves 0.13 of
#: margin and puts the clavicle head ~78mm off the midline.
CLAVICLE_SPAN_FRACTION_TARGET = 0.62

#: `elbow_fraction`. Band 0.50-0.60, and 0.55 is both profiles' target.
ELBOW_FRACTION_TARGET = 0.55

#: The hand is brought into line with its forearm.
WRIST_DEVIATION_TARGET_DEG = 0.0

# --- refusals --------------------------------------------------------

#: A shoulder that has to move more than this is a different character,
#: not a rebalance, and it needs Gary's word rather than this stage's
#: arithmetic. Expressed as a fraction of the measured biacromial.
MAX_SHOULDER_SHIFT_FRACTION = 0.15

TOL_MM = 0.5
TOL_FRACTION = 0.002
TOL_DEG = 0.5
#: The hand, the eye and the mirror must not move at all.
TOL_RIGID_MM = 0.01

SIDES = ("Left", "Right")


def _bone_length_mm(bones, name: str) -> float:
    bone = bones[name]
    return (Vector(bone.tail_local) - Vector(bone.head_local)).length * 1000.0


def _measure(armature) -> dict:
    """Exactly the quantities `c9_verify` gates on, computed the same way.

    Deliberately duplicated from `c9_verify._arm_facts` rather than
    imported: this stage must be able to REFUSE ITSELF before it saves,
    and a stage that measured with different arithmetic from the gate
    would refuse on one number and be gated on another.
    """
    bones = armature.data.bones
    upper = _bone_length_mm(bones, "LeftUpperArm")
    lower = _bone_length_mm(bones, "LeftLowerArm")
    hand = _bone_length_mm(bones, "LeftHand")
    chain = upper + lower

    left_joint = Vector(bones["LeftUpperArm"].head_local)
    right_joint = Vector(bones["RightUpperArm"].head_local)
    biacromial = (left_joint - right_joint).length * 1000.0

    clavicle = _bone_length_mm(bones, "LeftShoulder")
    half_span = biacromial / 2.0

    fore = bones["LeftLowerArm"]
    palm = bones["LeftHand"]
    fore_dir = Vector(fore.tail_local) - Vector(fore.head_local)
    palm_dir = Vector(palm.tail_local) - Vector(palm.head_local)
    wrist_deviation = math.degrees(fore_dir.angle(palm_dir))

    eye_z_mm = float(Vector(bones["LeftEye"].head_local).z) * 1000.0

    return {
        "upper_arm_mm": round(upper, 3),
        "lower_arm_mm": round(lower, 3),
        "hand_mm": round(hand, 3),
        "chain_mm": round(chain, 3),
        "clavicle_mm": round(clavicle, 3),
        "clavicle_span_fraction": round(clavicle / half_span, 5),
        "clavicle_head_offset_mm": round(
            abs(float(Vector(bones["LeftShoulder"].head_local).x)) * 1000.0,
            3),
        "wrist_rest_deviation_deg": round(wrist_deviation, 4),
        "elbow_fraction": round(upper / chain, 5),
        "segment_difference_fraction": round(abs(upper - lower) / chain, 5),
        "biacromial_mm": round(biacromial, 3),
        "shoulder_joint_x_mm": round(float(left_joint.x) * 1000.0, 3),
        "shoulder_to_wrist_mm": round(
            (Vector(bones["LeftHand"].head_local) - left_joint).length
            * 1000.0, 3),
        "eye_height_mm": round(eye_z_mm, 3),
        "mirror_worst_mm": round(_mirror_worst_mm(armature), 4),
    }


def _mirror_worst_mm(armature) -> float:
    """The worst left/right disagreement across the arm chains.

    Two sides that disagree are a finding, not a rounding error: the
    whole point of driving both sides from one plan is that the result
    mirrors exactly.
    """
    bones = armature.data.bones
    worst = 0.0
    for name in ("Shoulder", "UpperArm", "LowerArm", "Hand"):
        left = bones.get("Left" + name)
        right = bones.get("Right" + name)
        if left is None or right is None:
            continue
        for attr in ("head_local", "tail_local"):
            lv = Vector(getattr(left, attr))
            rv = Vector(getattr(right, attr))
            mirrored = Vector((-rv.x, rv.y, rv.z))
            worst = max(worst, (lv - mirrored).length * 1000.0)
    return worst


def _chain_of(edit_bones, root_name: str):
    root = edit_bones[root_name]
    return [root] + list(root.children_recursive)


# SNAPSHOT, THEN ASSIGN. MEASURED THE HARD WAY.
#
# Blender keeps a CONNECTED child's head glued to its parent's tail. So
# a loop that reads `bone.head`, adds a delta and writes it back moves
# every connected bone TWICE: once when the parent's tail was assigned,
# and again when the child's own turn comes.
#
# The first run of this stage refused itself on exactly that. It
# reported `hand_mm` 157.393 against 106.033 -- longer by 51.361mm,
# which is precisely the per-side shoulder shift -- and
# `shoulder_to_wrist_mm` 381.007 against 431.084. The hand had grown by
# one whole delta because its head moved twice and its tail once.
#
# Every transform below therefore reads ALL original positions first and
# then writes absolute values, which is the shape `c8_reach` already
# uses for the same reason.

def _snapshot(bones) -> dict:
    return {b.name: (Vector(b.head), Vector(b.tail)) for b in bones}


def _apply(bones, placed: dict) -> None:
    for bone in bones:
        head, tail = placed[bone.name]
        bone.head = head
        bone.tail = tail


def _translate(bones, delta: Vector) -> None:
    before = _snapshot(bones)
    _apply(bones, {name: (head + delta, tail + delta)
                   for name, (head, tail) in before.items()})


# A ROTATION IS NOT HEAD AND TAIL. MEASURED THE HARD WAY, TWICE.
#
# An edit bone's rest frame is (head, tail, ROLL), and `roll` is a
# SCALAR measured against a global reference -- Blender rebuilds the
# frame with `vec_roll_to_mat3`, which swings the +Y axis onto the bone
# vector by the shortest arc and then twists by `roll`. That
# construction is not equivariant: for a rotation R,
#
#     mat3(R @ v, roll)  !=  R @ mat3(v, roll)
#
# So moving head and tail and leaving `roll` alone is a rotation of the
# bone's DIRECTION and something else entirely of its FRAME. Every bone
# in the carried subtree lands with its own drift, which is the two
# defects `docs/ARM-HAND-DEFORMATION-BISECT.md` bisected to this
# function:
#
#   * the mesh is not carried rigidly. `_skin_matrices` is built from
#     `matrix_local`, so a drifted frame twists the vertices weighted to
#     that bone about its own axis, and neighbouring digits twist by
#     different amounts.
#   * the digit closing axis is RE-ELECTED. `hand_sweep.measure_bend`
#     chooses each digit's closing axis by trying its LOCAL X, Y and Z,
#     and a drifted local frame changes which one wins. Little's flipped
#     Z -> X and the finger closed across the palm into Middle.
#
# Carrying the roll makes the whole subtree's frames rotate by exactly
# R, which leaves the axis election invariant (a rigid rotation of both
# the digit and the palm preserves every tip-to-palm distance the search
# scores) while `wrist_rest_deviation_deg` -- computed from head and
# tail alone -- is corrected exactly as before.
#
# `align_roll` takes the direction the bone's local +Z should point.
# `R @ z_before` is already perpendicular to the rotated bone vector, so
# the alignment is exact rather than a projection.

def _rotate_about(bones, pivot: Vector, quaternion,
                  carry_roll: bool = True) -> None:
    before = _snapshot(bones)
    z_before = {b.name: (b.matrix.to_3x3() @ Vector((0.0, 0.0, 1.0)))
                for b in bones}
    _apply(bones, {
        name: (pivot + quaternion @ (head - pivot),
               pivot + quaternion @ (tail - pivot))
        for name, (head, tail) in before.items()})
    if not carry_roll:
        return
    for bone in bones:
        bone.align_roll(quaternion @ z_before[bone.name])


def _frame_carry_error_deg(bones, before: dict, quaternion) -> dict:
    """How far each bone's rest FRAME is from the rigid carry.

    Zero is a rigid rotation. Anything else is roll drift, and it is
    reported per bone rather than summarised so the digit that drifted
    can be named.
    """
    target = quaternion.to_matrix()
    per_bone = {}
    for bone in bones:
        old = before.get(bone.name)
        if old is None:
            continue
        error = (target @ old).inverted() @ bone.matrix.to_3x3()
        trace = error[0][0] + error[1][1] + error[2][2]
        cosine = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
        per_bone[bone.name] = round(math.degrees(math.acos(cosine)), 4)
    worst = max(per_bone.values()) if per_bone else 0.0
    return {
        "worst_deg": round(worst, 4),
        "worst_bone": (max(per_bone, key=per_bone.get)
                       if per_bone else None),
        "per_bone_deg": per_bone,
    }


def _skin_matrices(armature, before: dict) -> dict:
    """Per bone: rest-to-new-rest, in armature space."""
    out = {}
    for bone in armature.data.bones:
        old = before.get(bone.name)
        if old is None:
            continue
        out[bone.name] = bone.matrix_local @ old.inverted()
    return out


def _source_from_pointer(job) -> Path:
    """The promoted master, resolved from the pointer and re-hashed."""
    import json

    override = job.get("source_blend")
    if override:
        return Path(override)
    pointer = json.loads(POINTER.read_text(encoding="utf-8"))
    path = REPO_ROOT / pointer["current"]
    declared = pointer["current_sha256"]
    measured = common.quest.sha256_file(path)
    if measured != declared:
        raise SystemExit(
            f"REFUSED: {path} hashes {measured} but "
            f"{POINTER.name} declares {declared}. The master pointer and "
            f"the file on disk disagree, and correcting a blend that is "
            f"not the master is how a wave lands on the wrong ancestor.")
    return path


def main() -> None:
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    stem = str(job.get("out_stem") or STAGE)
    blend_out = common.guard_output(out_dir / f"{stem}.blend")
    json_out = common.guard_output(out_dir / f"{stem}.json")

    source = _source_from_pointer(job)
    if source.resolve() == blend_out.resolve():
        raise SystemExit(
            "REFUSED: this stage may not read its own output; that is how "
            "a correction compounds silently across runs.")

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    armature = common.armature_of(bpy.data.objects)

    report = {
        "stage": STAGE,
        "wave": "zyvrax-wave-1",
        "source": common.source_record(source),
        "targets": {
            "shoulder_width_over_eye_height": SHOULDER_WIDTH_OVER_EYE_TARGET,
            "clavicle_span_fraction": CLAVICLE_SPAN_FRACTION_TARGET,
            "elbow_fraction": ELBOW_FRACTION_TARGET,
            "wrist_rest_deviation_deg": WRIST_DEVIATION_TARGET_DEG,
        },
        "corrects": [
            "clavicle origin and span",
            "shoulder joint separation",
            "elbow position along the chain",
            "hand alignment to the forearm at rest",
        ],
        "deliberately_not_done": [
            "total arm length is NOT finalised: shoulder_to_wrist_mm is "
            "preserved, because the smallest lengthening that clears the "
            "commercial envelope can only be computed against the "
            "corrected foundation",
            "the hand is NOT rebuilt: four digits stay four digits and "
            "the known-defective parallel thumb is untouched",
            "no muscle range, rotation limit or mobility value is "
            "changed anywhere",
        ],
    }

    # ABLATION SWITCHES. Each correction can be turned off on its own,
    # so a side effect can be ATTRIBUTED to the move that caused it
    # rather than guessed at. `posed_cross_digit_aspect` moved from
    # 10.389 to 28.901 on the first full run, and the only way to know
    # which of the four moves did it is to run three of them.
    do_shoulder = bool(job.get("do_shoulder", True))
    do_clavicle = bool(job.get("do_clavicle", True))
    do_elbow = bool(job.get("do_elbow", True))
    do_wrist = bool(job.get("do_wrist", True))
    # HOW the wrist correction is REPRESENTED, not whether it happens.
    # False reproduces the head-and-tail-only rotation this stage
    # shipped before the roll drift was measured; it is a control, not
    # a configuration, and the default is the rigid carry.
    wrist_carries_roll = bool(job.get("wrist_carries_roll", True))

    before_facts = _measure(armature)
    report["before"] = before_facts
    report["applied"] = {
        "shoulder_joints": do_shoulder, "clavicle": do_clavicle,
        "elbow": do_elbow, "wrist": do_wrist,
    }
    report["wrist_carries_roll"] = wrist_carries_roll
    ablated = not (do_shoulder and do_clavicle and do_elbow and do_wrist)
    report["is_ablation"] = ablated

    eye_mm = before_facts["eye_height_mm"]
    biacromial_target = SHOULDER_WIDTH_OVER_EYE_TARGET * eye_mm
    half_target_mm = biacromial_target / 2.0
    clavicle_target_mm = CLAVICLE_SPAN_FRACTION_TARGET * half_target_mm

    shift_mm = abs(before_facts["biacromial_mm"] - biacromial_target) / 2.0
    limit_mm = MAX_SHOULDER_SHIFT_FRACTION * before_facts["biacromial_mm"]
    if shift_mm > limit_mm:
        raise SystemExit(
            f"REFUSED: each shoulder joint would move {shift_mm:.3f}mm, "
            f"more than {MAX_SHOULDER_SHIFT_FRACTION:.0%} of the "
            f"{before_facts['biacromial_mm']:.3f}mm biacromial "
            f"({limit_mm:.3f}mm). That is a different character rather "
            f"than a rebalance, and it needs Gary's word rather than this "
            f"stage's arithmetic.")

    report["derivation"] = {
        "eye_height_mm": eye_mm,
        "biacromial_target_mm": round(biacromial_target, 3),
        "shoulder_joint_x_target_mm": round(half_target_mm, 3),
        "shoulder_joint_shift_per_side_mm": round(shift_mm, 3),
        "clavicle_target_mm": round(clavicle_target_mm, 3),
        "elbow_fraction_target": ELBOW_FRACTION_TARGET,
    }

    # --- the rest edit ------------------------------------------------
    before_matrices = {b.name: b.matrix_local.copy()
                       for b in armature.data.bones}
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = armature.data.edit_bones
    moves = {}
    frame_carry = {}
    for side in SIDES:
        sign = common.side_sign(side)
        upper = edit_bones[side + "UpperArm"]
        shoulder = edit_bones[side + "Shoulder"]
        lower = edit_bones[side + "LowerArm"]
        hand = edit_bones[side + "Hand"]

        # 1. THE WHOLE ARM SLIDES INBOARD. Translating the chain rather
        #    than scaling it is what preserves every segment length and
        #    the shoulder-to-wrist distance exactly.
        joint_old = Vector(upper.head)
        joint_new = (Vector((sign * half_target_mm / 1000.0,
                             joint_old.y, joint_old.z))
                     if do_shoulder else Vector(joint_old))
        if do_shoulder:
            _translate(_chain_of(edit_bones, side + "UpperArm"),
                       joint_new - joint_old)

        # 2. THE CLAVICLE IS SHORTENED FROM ITS HEAD. The tail is the
        #    shoulder joint and follows it; the head moves OUTBOARD from
        #    the midline until the bone is the target length. Its y and
        #    z are preserved, so the collar keeps its shape and only the
        #    span changes.
        shoulder.tail = joint_new
        if do_clavicle:
            head_old = Vector(shoulder.head)
            planar = math.hypot(joint_new.y - head_old.y,
                                joint_new.z - head_old.z)
            target_m = clavicle_target_mm / 1000.0
            if target_m <= planar:
                raise SystemExit(
                    f"REFUSED: a {clavicle_target_mm:.3f}mm clavicle "
                    f"cannot span the {planar * 1000.0:.3f}mm the head "
                    f"already sits from the joint in y and z.")
            dx = math.sqrt(target_m * target_m - planar * planar)
            shoulder.head = Vector((joint_new.x - sign * dx,
                                    head_old.y, head_old.z))

        # 3. THE ELBOW MOVES ALONG THE SHOULDER-TO-WRIST LINE. Placing
        #    it on the line makes the fraction exact and straightens the
        #    1.264mm of rest bend at the same time; the wrist itself does
        #    not move, so the hand and every digit stay where they are.
        wrist = Vector(hand.head)
        if do_elbow:
            elbow_new = (joint_new
                         + (wrist - joint_new) * ELBOW_FRACTION_TARGET)
            upper.tail = elbow_new
            lower.head = elbow_new
            lower.tail = wrist
        else:
            elbow_new = Vector(lower.head)

        # 4. THE HAND ROTATES INTO LINE WITH ITS OWN FOREARM, about the
        #    wrist, carrying every digit rigidly with it.
        fore_dir = (wrist - elbow_new).normalized()
        palm_dir = (Vector(hand.tail) - Vector(hand.head))
        deviation_before = math.degrees(palm_dir.angle(fore_dir))
        if do_wrist:
            rotation = palm_dir.normalized().rotation_difference(fore_dir)
            subtree = [hand] + list(hand.children_recursive)
            frames_before = {b.name: b.matrix.to_3x3().copy()
                             for b in subtree}
            _rotate_about(subtree, wrist, rotation,
                          carry_roll=wrist_carries_roll)
            frame_carry[side] = _frame_carry_error_deg(
                subtree, frames_before, rotation)

        moves[side] = {
            "shoulder_joint_from_mm": [round(float(c) * 1000.0, 3)
                                       for c in joint_old],
            "shoulder_joint_to_mm": [round(float(c) * 1000.0, 3)
                                     for c in joint_new],
            "shoulder_joint_moved_mm": round(
                (joint_new - joint_old).length * 1000.0, 3),
            "clavicle_head_x_mm": round(float(shoulder.head.x) * 1000.0, 3),
            "elbow_to_mm": [round(float(c) * 1000.0, 3) for c in elbow_new],
            "wrist_rotated_deg": round(deviation_before, 4),
        }

    bpy.ops.object.mode_set(mode="OBJECT")
    report["moves"] = moves
    if frame_carry:
        report["wrist_frame_carry_error_deg"] = frame_carry

    # --- carry the mesh, and every shape key --------------------------
    skin = _skin_matrices(armature, before_matrices)
    deformed = {}
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if not any(m.type == "ARMATURE" and m.object is armature
                   for m in obj.modifiers):
            continue
        deformed[obj.name] = c1_tpose._deform(obj, armature, skin)
    report["deformed"] = deformed

    # --- re-measure, and refuse ourselves before saving ---------------
    after = _measure(armature)
    report["after"] = after

    problems = []

    def _miss(name, got, want, tol, unit=""):
        if abs(got - want) > tol:
            problems.append(
                f"{name} is {got}{unit}, target {want}{unit} "
                f"(tolerance {tol}{unit})")

    # An ablation is not expected to hit the targets it did not apply.
    # Its rigid-preservation checks below still hold, because those are
    # about what must never move regardless of which move ran.
    if do_shoulder:
        _miss("biacromial_mm", after["biacromial_mm"],
              round(biacromial_target, 3), TOL_MM, "mm")
    if do_shoulder and do_clavicle:
        _miss("clavicle_mm", after["clavicle_mm"],
              round(clavicle_target_mm, 3), TOL_MM, "mm")
        _miss("clavicle_span_fraction", after["clavicle_span_fraction"],
              CLAVICLE_SPAN_FRACTION_TARGET, TOL_FRACTION)
    if do_elbow:
        _miss("elbow_fraction", after["elbow_fraction"],
              ELBOW_FRACTION_TARGET, TOL_FRACTION)
    if do_wrist:
        _miss("wrist_rest_deviation_deg",
              after["wrist_rest_deviation_deg"],
              WRIST_DEVIATION_TARGET_DEG, TOL_DEG, "deg")

    # THE THINGS THAT MUST NOT HAVE MOVED.
    _miss("hand_mm", after["hand_mm"], before_facts["hand_mm"],
          TOL_RIGID_MM, "mm")
    _miss("eye_height_mm", after["eye_height_mm"],
          before_facts["eye_height_mm"], TOL_RIGID_MM, "mm")
    _miss("shoulder_to_wrist_mm", after["shoulder_to_wrist_mm"],
          before_facts["shoulder_to_wrist_mm"], TOL_MM, "mm")
    if after["mirror_worst_mm"] > TOL_RIGID_MM:
        problems.append(
            f"the two sides disagree by {after['mirror_worst_mm']}mm; "
            f"both sides are driven from one plan, so any disagreement "
            f"is a defect rather than a rounding error")

    report["problems"] = problems
    report["gate_expectations"] = {
        "clavicle_span": {"limit": 0.75, "measured":
                          after["clavicle_span_fraction"],
                          "expected": "PASS"},
        "wrist_rest_alignment": {"limit": 10.0, "measured":
                                 after["wrist_rest_deviation_deg"],
                                 "expected": "PASS"},
        "elbow_fraction": {"band": [0.50, 0.60], "measured":
                           after["elbow_fraction"], "expected": "PASS"},
        "min_reach": {"limit": 0.15, "measured":
                      after["segment_difference_fraction"],
                      "expected": "PASS"},
        "shoulder_width_over_crown": {
            "limit": 0.28,
            "note": "recomputed by c9_verify against the crown datum; "
                    "this stage records the biacromial it produced",
            "biacromial_mm": after["biacromial_mm"]},
    }

    # The evidence is written BEFORE any refusal, so a refused run still
    # leaves the numbers that justified the refusal on disk.
    common.write_json(json_out, report)
    if problems:
        raise SystemExit("REFUSED: " + "; ".join(problems))

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = common.source_record(blend_out)
    common.write_json(json_out, report)
    common.announce({
        "stage": STAGE,
        "ok": True,
        "out": str(blend_out),
        "before": {k: before_facts[k] for k in
                   ("biacromial_mm", "clavicle_mm",
                    "clavicle_span_fraction", "elbow_fraction",
                    "segment_difference_fraction",
                    "wrist_rest_deviation_deg", "shoulder_to_wrist_mm")},
        "after": {k: after[k] for k in
                  ("biacromial_mm", "clavicle_mm",
                   "clavicle_span_fraction", "elbow_fraction",
                   "segment_difference_fraction",
                   "wrist_rest_deviation_deg", "shoulder_to_wrist_mm")},
    })


if __name__ == "__main__":
    main()
