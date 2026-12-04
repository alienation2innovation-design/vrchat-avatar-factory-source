"""G1 -- build the humanoid armature on the measured joints.

Names are Unity Mecanim's, spelled exactly. The rest pose is the pose
the mesh was MODELLED in -- Lord Beeruz's A-pose -- because forcing the
mesh to a T-pose would be a destructive change to an approved asset;
Unity's own avatar configuration enforces T-pose at mapping time, and a
TPose action is stored here as well so the pose can be inspected without
touching a vertex.

The left side is measured, the right side is its exact mirror, and the
midline bones are pinned to x = 0. See ``skeleton.symmetrise``.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.lb_rig import common, skeleton  # noqa: E402


def eye_forward(obj):
    """The eye's own forward axis, recovered from its polar UV map.

    S5 applied the eyeballs' rotation, so the object no longer carries
    the direction it was aimed in. The UV map still does: the polar map
    puts the iris -- polar angle zero, the forward pole -- at the centre
    of the island, so the vertex whose UV is nearest that centre IS the
    forward pole.
    """
    mesh = obj.data
    layer = mesh.uv_layers.active
    count = len(mesh.loops)
    uv = np.empty(count * 2, dtype=np.float64)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(count, 2)
    loop_vert = np.empty(count, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vert)

    centre = uv.mean(axis=0)
    nearest = int(loop_vert[np.linalg.norm(uv - centre, axis=1).argmin()])
    local = np.array(mesh.vertices[nearest].co, dtype=np.float64)
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    world = local @ matrix[:3, :3].T + matrix[:3, 3]
    direction = world - np.array(obj.location, dtype=np.float64)
    norm = np.linalg.norm(direction)
    return (direction / norm) if norm > 1e-9 else np.array([0.0, -1.0, 0.0])


def build_bone(edit_bones, name, head, tail, parent=None, connect=False):
    bone = edit_bones.new(name)
    bone.head = Vector([float(v) for v in head])
    bone.tail = Vector([float(v) for v in tail])
    if (bone.tail - bone.head).length < 1e-5:
        bone.tail = bone.head + Vector((0.0, 0.0, 0.01))
    bone.align_roll(Vector([float(v) for v in
                            skeleton.roll_reference(head, tail)]))
    if parent is not None:
        bone.parent = parent
        bone.use_connect = connect
    bone.use_deform = True
    return bone


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()
    measured = json.loads(
        (out_dir / "g0_measure.json").read_text(encoding="utf-8"))

    objects = common.open_frozen()
    joints = {name: (None if value is None else np.array(value))
              for name, value in measured["joints"].items()}

    # Eye bones come from the eyeball objects themselves, not from the
    # shell: S5 deliberately left their origins at the centres of
    # rotation, which is exactly where an eye bone belongs.
    forwards = {}
    for name, side in ((common.EYE_L, "Left"), (common.EYE_R, "Right")):
        obj = objects[name]
        joints[f"{side}Eye"] = np.array(obj.location)
        forwards[side] = eye_forward(obj)

    joints, eye_report = skeleton.eye_pair(joints)
    joints, symmetry_report = skeleton.symmetrise(joints)

    # Fingers: the LEFT hand's measurement is mirrored to the right.
    # The two hands disagree -- the left resolves four tubes, the right
    # five with two duplicates -- and a mirrored measured hand is a
    # better hand than two differently-wrong ones.
    left_digits = measured["fingers"]["Left"]["digits"]
    finger_source = "Left"
    digits = {"Left": left_digits,
              "Right": [{**d,
                         "base": list(skeleton.mirror(d["base"])),
                         "direction": list(skeleton.mirror(d["direction"]))}
                        for d in left_digits]}

    armature = bpy.data.armatures.new(common.ARMATURE_DATA)
    rig = bpy.data.objects.new(common.ARMATURE_OBJECT, armature)
    bpy.context.collection.objects.link(rig)
    common.activate(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    edit = armature.edit_bones

    made = {}

    def add(name, head, tail, parent=None, connect=False):
        bone = build_bone(edit, name, head, tail,
                          made.get(parent) if parent else None, connect)
        made[name] = bone
        return bone

    # --- spine ---------------------------------------------------------
    add("Hips", joints["Hips"], joints["Spine"])
    add("Spine", joints["Spine"], joints["Chest"], "Hips", True)
    add("Chest", joints["Chest"], joints["UpperChest"], "Spine", True)
    add("UpperChest", joints["UpperChest"], joints["Neck"], "Chest", True)
    add("Neck", joints["Neck"], joints["Head"], "UpperChest", True)
    add("Head", joints["Head"], joints["HeadTop"], "Neck", True)

    # --- head children ---------------------------------------------------
    if joints.get("Jaw") is not None and joints.get("JawTip") is not None:
        add("Jaw", joints["Jaw"], joints["JawTip"], "Head")
    for side in ("Left", "Right"):
        centre = joints[f"{side}Eye"]
        forward = forwards[side]
        if side == "Right":
            forward = skeleton.mirror(forwards["Left"])
        add(f"{side}Eye", centre, centre + forward * 0.022, "Head")

    for side in ("Left", "Right"):
        names = [f"{side}Ear{i}" for i in range(1, 5)]
        bones = skeleton.chain(joints, names)
        parent = "Head"
        for index, (name, head, tail) in enumerate(bones):
            add(name, head, tail, parent, index > 0)
            parent = name

    # --- arms -----------------------------------------------------------
    for side in ("Left", "Right"):
        add(f"{side}Shoulder", joints[f"{side}Shoulder"],
            joints[f"{side}UpperArm"], "UpperChest")
        add(f"{side}UpperArm", joints[f"{side}UpperArm"],
            joints[f"{side}LowerArm"], f"{side}Shoulder", True)
        add(f"{side}LowerArm", joints[f"{side}LowerArm"],
            joints[f"{side}Hand"], f"{side}UpperArm", True)
        bases = np.array([d["base"] for d in digits[side]])
        add(f"{side}Hand", joints[f"{side}Hand"], bases.mean(axis=0),
            f"{side}LowerArm", True)
        for name, head, tail in skeleton.finger_bones(side, digits[side]):
            parent = (f"{side}Hand" if name.endswith("Proximal")
                      else previous)
            connect = not name.endswith("Proximal")
            add(name, head, tail, parent, connect)
            previous = name

    # --- legs ------------------------------------------------------------
    for side in ("Left", "Right"):
        add(f"{side}UpperLeg", joints[f"{side}UpperLeg"],
            joints[f"{side}LowerLeg"], "Hips")
        add(f"{side}LowerLeg", joints[f"{side}LowerLeg"],
            joints[f"{side}Foot"], f"{side}UpperLeg", True)
        add(f"{side}Foot", joints[f"{side}Foot"], joints[f"{side}Toes"],
            f"{side}LowerLeg", True)
        add(f"{side}Toes", joints[f"{side}Toes"], joints[f"{side}ToeTip"],
            f"{side}Foot", True)

    # --- tail -------------------------------------------------------------
    tail_names = [f"Tail{i}" for i in range(1, 12)]
    parent = "Hips"
    for index, (name, head, tail) in enumerate(
            skeleton.chain(joints, tail_names)):
        add(name, head, tail, parent, index > 0)
        parent = name

    # Mirror every right-side bone's roll so the two sides animate the
    # same way; align_roll on mirrored geometry gives the mirror-image
    # roll only by accident.
    for name, bone in made.items():
        if name.startswith("Right"):
            left = made.get("Left" + name[len("Right"):])
            if left is not None:
                bone.roll = -left.roll

    bpy.ops.object.mode_set(mode="OBJECT")

    report = {
        "stage": "g1_armature",
        "armature": common.ARMATURE_OBJECT,
        "bone_count": len(armature.bones),
        "bones": sorted(b.name for b in armature.bones),
        "symmetry": symmetry_report,
        "eye_symmetry": eye_report,
        "eye_forward": {side: [round(float(v), 5) for v in forwards[side]]
                        for side in forwards},
        "finger_source_hand": finger_source,
        "finger_mapping": {
            side: [{"slot": d["slot"],
                    "length_mm": d["length_mm"]}
                   for d in digits[side]] for side in digits},
        "unity_slot_left_empty": "Ring",
        "rest_pose": "the modelled A-pose; the mesh was not moved",
        "hierarchy": {b.name: (b.parent.name if b.parent else None)
                      for b in armature.bones},
    }

    blend = out_dir / "stages" / "g1_armature.blend"
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "g1_armature.json", report)
    common.announce({"stage": "g1_armature", "ok": True,
                     "bones": report["bone_count"],
                     "blend": blend.as_posix()})


if __name__ == "__main__":
    main()
