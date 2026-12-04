"""C8 -- rebalance the arms against GARY'S body, not against a table.

BLOCKED BY DESIGN UNTIL HE MEASURES. This stage refuses to run without
`measurements/gary-body.json`, and that refusal is the point.

WHY A TABLE WILL NOT DO. Scaling Gary to the avatar's 1.6127m eye
height gives an equivalent human of 1.7230m. Anchored on arm span
being roughly equal to height, that body wants shoulder-to-wrist
0.4962m against the avatar's 0.43108 -- 65.1mm short. Anchored on the
segment-sum convention (0.332 H) it wants 0.5721m -- 140.9mm short.
The two standard conventions disagree by 76mm about this one rig,
which is more than half the deficit being argued about. A correction
picked from either would be a guess wearing a decimal point.

WHAT MAKES THE DEFICIT INVISIBLE. The lateral reach is already almost
exact: that equivalent body wants a lateral wrist at |x| = 0.6754m and
the avatar reaches 0.67838 -- 3.0mm of margin. It gets there on a
513.620mm biacromial width, 25% wider than a human of that height,
which flatters every sideways check and does nothing whatever for
forward, upward or across-the-body reach. That is exactly the
complaint: the arms feel short everywhere except the one direction
anybody had measured.

SO BOTH ARE MOVED TOGETHER, which is Gary's instruction: narrow the
shoulders toward a human ratio and lengthen the arm chain to match his
proportions, so reach improves forward and laterally without growing
an oversized wingspan.

WHAT IS PRESERVED. The T-pose rest and the centred twist -- this stage
scales along each arm's own axis and slides the shoulder joints along
X, and neither operation rotates anything. `c1_tpose` still runs after
it, on this stage's output, and re-asserts the rest angles itself.

THE MESH COMES WITH THE BONES, by the same linear blend skinning
`c1_tpose` uses, applied to the basis and to all 62 shape keys with
the identical per-vertex matrix -- Blender cannot put an Armature
modifier through a mesh with shape keys, and this mesh has 62.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

from blender_scripts.authoring.lb_correct import common  # noqa: E402

OUT_BLEND = "c8_reach.blend"
MEASUREMENTS = REPO_ROOT / "measurements" / "gary-body.json"

#: The five tape measurements this stage needs, in millimetres, and
#: what each one is for. Named here so the refusal can say exactly
#: what is missing instead of failing on a KeyError.
REQUIRED = {
    "eye_height_mm":
        "floor to the centre of the pupil, standing. The scale "
        "reference everything else is expressed against.",
    "shoulder_width_mm":
        "biacromial: across the back, bony point of one shoulder to "
        "the other. Sets how far inboard the shoulder joints move.",
    "shoulder_to_elbow_mm":
        "acromion to the elbow crease. Becomes UpperArm.",
    "elbow_to_wrist_mm":
        "elbow crease to the wrist crease. Becomes LowerArm.",
    "wrist_to_middle_fingertip_mm":
        "wrist crease to the tip of the middle finger. Checks the "
        "hand, which is NOT rescaled -- the digits are approved "
        "geometry and a hand that grows with the arm stops matching "
        "the controller.",
}

#: How far the arm may be scaled in one wave. A correction larger than
#: this is not a rebalance, it is a different character, and it should
#: be a decision rather than an arithmetic result.
MAX_SCALE = 1.35
MIN_SCALE = 0.75

#: How far each shoulder joint may slide inboard, as a fraction of the
#: current biacromial width. The armpit is the tightest region on this
#: mesh and sliding the deltoid over the ribcage is the one thing this
#: correction can do that the arm-only version cannot.
MAX_SHOULDER_SHIFT = 0.12


def _load_measurements() -> dict:
    if not MEASUREMENTS.is_file():
        raise SystemExit(
            "REFUSED: no measurements at "
            f"{MEASUREMENTS.relative_to(REPO_ROOT)}.\n"
            "This stage will not pick an arm length from an "
            "anthropometric table: the two standard conventions "
            "disagree about this rig by 76mm, which is more than half "
            "the deficit. Gary's five measurements are:\n  "
            + "\n  ".join(f"{k}: {v}" for k, v in REQUIRED.items()))
    data = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise SystemExit(
            f"REFUSED: {MEASUREMENTS.name} is missing {missing}")
    bad = [k for k in REQUIRED
           if not isinstance(data[k], (int, float)) or data[k] <= 0]
    if bad:
        raise SystemExit(
            f"REFUSED: {MEASUREMENTS.name} has non-positive {bad}")
    return data


def _targets(gary: dict, avatar: dict) -> dict:
    """Gary's proportions, expressed at the avatar's own eye height.

    EVERY TARGET IS A RATIO OF EYE HEIGHT, never a millimetre carried
    across from a different body. The avatar is 1.6127m to the eye and
    Gary is not; what transfers is the shape of the body, not its size.
    """
    scale = avatar["eye_height_mm"] / gary["eye_height_mm"]
    return {
        "gary_to_avatar_scale": round(scale, 6),
        "upper_arm_mm": round(gary["shoulder_to_elbow_mm"] * scale, 3),
        "lower_arm_mm": round(gary["elbow_to_wrist_mm"] * scale, 3),
        "chain_mm": round((gary["shoulder_to_elbow_mm"]
                           + gary["elbow_to_wrist_mm"]) * scale, 3),
        "biacromial_mm": round(gary["shoulder_width_mm"] * scale, 3),
        "hand_mm": round(gary["wrist_to_middle_fingertip_mm"] * scale,
                         3),
        "reach_over_eye_height": round(
            (gary["shoulder_to_elbow_mm"] + gary["elbow_to_wrist_mm"])
            / gary["eye_height_mm"], 5),
    }


def _measure(armature, shell) -> dict:
    bones = armature.data.bones

    def length(name):
        bone = bones[name]
        return (Vector(bone.tail_local)
                - Vector(bone.head_local)).length * 1000.0

    left = Vector(bones["LeftUpperArm"].head_local)
    right = Vector(bones["RightUpperArm"].head_local)
    return {
        "upper_arm_mm": round(length("LeftUpperArm"), 3),
        "lower_arm_mm": round(length("LeftLowerArm"), 3),
        "hand_mm": round(length("LeftHand"), 3),
        "biacromial_mm": round((left - right).length * 1000.0, 3),
        "eye_height_mm": round(
            float(Vector(bones["LeftEye"].head_local).z) * 1000.0, 3),
        "shoulder_to_wrist_mm": round(
            (Vector(bones["LeftHand"].head_local) - left).length
            * 1000.0, 3),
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


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    blend_out = common.guard_output(out_dir / OUT_BLEND)
    common.guard_output(out_dir / "c8_reach.json")

    gary = _load_measurements()

    default = out_dir / "c7_eye_rest.blend"
    source = common.resolve_source(
        job, default if default.is_file() else common.SOURCE_BLEND,
        blend_out)
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    armature = common.armature_of(bpy.data.objects)
    shell = bpy.data.objects[common.SHELL]

    avatar = _measure(armature, shell)
    targets = _targets(gary, avatar)

    chain_now = avatar["upper_arm_mm"] + avatar["lower_arm_mm"]
    scale = targets["chain_mm"] / chain_now
    shift = (avatar["biacromial_mm"] - targets["biacromial_mm"]) / 2.0
    max_shift = avatar["biacromial_mm"] * MAX_SHOULDER_SHIFT
    clamped_shift = max(-max_shift, min(max_shift, shift))

    report = {
        "stage": "c8_reach",
        "source": common.source_record(source),
        "gary": gary,
        "avatar_before": avatar,
        "targets": targets,
        "chain_scale": round(scale, 6),
        "shoulder_shift_mm": round(shift, 3),
        "shoulder_shift_applied_mm": round(clamped_shift, 3),
        "shoulder_shift_clamped": abs(shift - clamped_shift) > 1e-6,
        "limits": {"max_scale": MAX_SCALE, "min_scale": MIN_SCALE,
                   "max_shoulder_shift_fraction": MAX_SHOULDER_SHIFT},
    }

    if not MIN_SCALE <= scale <= MAX_SCALE:
        common.write_json(out_dir / "c8_reach.json", report)
        raise SystemExit(
            f"REFUSED: the measurements ask for an arm scale of "
            f"{scale:.4f}, outside {MIN_SCALE}-{MAX_SCALE}. That is a "
            f"different character rather than a rebalance, and it "
            f"needs Gary's word rather than this stage's arithmetic")

    # --- the rest edit ------------------------------------------------
    before = {b.name: b.matrix_local.copy()
              for b in armature.data.bones}
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")

    moves = {}
    for side in ("Left", "Right"):
        sign = common.side_sign(side)
        upper = armature.data.edit_bones[side + "UpperArm"]
        anchor = Vector(upper.head) - Vector(
            (sign * clamped_shift / 1000.0, 0.0, 0.0))

        # Every bone from the shoulder joint outward moves with the
        # joint and scales about it, along the chain's own direction.
        chain = [upper]
        stack = list(upper.children_recursive)
        chain.extend(stack)
        placed = {}
        for bone in chain:
            for attr in ("head", "tail"):
                point = Vector(getattr(bone, attr))
                offset = point - Vector(upper.head)
                placed.setdefault(bone.name, {})[attr] = (
                    anchor + offset * scale)
        for bone in chain:
            bone.head = placed[bone.name]["head"]
            bone.tail = placed[bone.name]["tail"]

        # THE HAND IS NOT GROWN. The digits are approved geometry and
        # a hand that scales with the arm stops matching the
        # controller it has to hold. Everything from the wrist out is
        # translated back to its original size about the new wrist.
        hand = armature.data.edit_bones[side + "Hand"]
        wrist = Vector(hand.head)
        for bone in [hand] + list(hand.children_recursive):
            for attr in ("head", "tail"):
                point = Vector(getattr(bone, attr))
                setattr(bone, attr, wrist + (point - wrist) / scale)
        moves[side] = {
            "shoulder_joint_moved_mm": round(
                abs(clamped_shift), 3),
            "wrist_head": [round(float(c), 6) for c in hand.head],
        }
    bpy.ops.object.mode_set(mode="OBJECT")
    report["moves"] = moves

    # --- carry the mesh, and all 62 shape keys ------------------------
    skin = _skin_matrices(armature, before)
    from blender_scripts.authoring.lb_correct.c1_tpose import _deform

    deformed = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        if not any(m.type == "ARMATURE" and m.object == armature
                   for m in obj.modifiers):
            continue
        deformed.append(_deform(obj, armature, skin))
    report["meshes"] = deformed

    after = _measure(armature, shell)
    report["avatar_after"] = after
    report["achieved"] = {
        "upper_arm_error_mm": round(
            after["upper_arm_mm"] - targets["upper_arm_mm"], 3),
        "lower_arm_error_mm": round(
            after["lower_arm_mm"] - targets["lower_arm_mm"], 3),
        "biacromial_error_mm": round(
            after["biacromial_mm"] - targets["biacromial_mm"], 3),
        "hand_unchanged_mm": round(
            after["hand_mm"] - avatar["hand_mm"], 4),
        "reach_over_eye_height": round(
            after["shoulder_to_wrist_mm"] / after["eye_height_mm"], 5),
        "gary_reach_over_eye_height": targets["reach_over_eye_height"],
    }

    problems = []
    if abs(report["achieved"]["hand_unchanged_mm"]) > 0.01:
        problems.append("the hand changed length; it must not")
    if abs(report["achieved"]["upper_arm_error_mm"]) > 1.0:
        problems.append("the upper arm missed its target by more "
                        f"than 1mm: {report['achieved']}")
    report["problems"] = problems
    if problems:
        common.write_json(out_dir / "c8_reach.json", report)
        raise SystemExit("REFUSED: " + "; ".join(problems))

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["written"] = str(blend_out)
    report["wall_seconds"] = round(time.time() - started, 3)
    common.write_json(out_dir / "c8_reach.json", report)
    common.announce({"stage": "c8_reach", "ok": True,
                     "before": avatar, "after": after,
                     "targets": targets,
                     "achieved": report["achieved"]})


if __name__ == "__main__":
    main()
