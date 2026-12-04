"""S4 gate: deformation sanity renders of the RIGGED body at the gate angles (elbow, knee, neck +-60, shoulder raise 90, tail sweep).  Clay Workbench renders of the evaluated (posed) body; nothing is saved to the .blend.
    blender -b --factory-startup --python tools/phase/s4_pose_render.py -- spec.json      spec = {blend, out_dir, tag}"""
import json
import math
import os
import sys

import bpy
import mathutils

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
arm = bpy.data.objects["Armature"]
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = 800, 900
sh = sc.display.shading
sh.light = "STUDIO"
sh.color_type = "SINGLE"
sh.single_color = (0.8, 0.72, 0.85)
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.2, 0.2, 0.22)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = "ORTHO"
out = spec["out_dir"]
os.makedirs(out, exist_ok=True)


def shoot(name, target, direction, scale):
    t = mathutils.Vector(target)
    d = mathutils.Vector(direction).normalized()
    cam.location = t + d * 3
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = scale
    sc.render.filepath = os.path.abspath(f"{out}/{spec['tag']}_{name}.png")
    bpy.ops.render.render(write_still=True)


def rest_pose():
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
    bpy.context.view_layer.update()


def rotate(name, axis_world, deg):
    """Rotate the pose bone about its head by `deg` about a world axis (parents unposed)."""
    pb = arm.pose.bones[name]
    head = arm.matrix_world @ pb.bone.head_local
    R = mathutils.Matrix.Rotation(math.radians(deg), 4, mathutils.Vector(axis_world).normalized())
    M = mathutils.Matrix.Translation(head) @ R @ mathutils.Matrix.Translation(-head) @ (arm.matrix_world @ pb.bone.matrix_local)
    pb.matrix = arm.matrix_world.inverted() @ M
    bpy.context.view_layer.update()


def bone_dir(name):
    b = arm.pose.bones[name].bone
    return (arm.matrix_world @ b.tail_local - arm.matrix_world @ b.head_local).normalized()


FRONT, BACK = mathutils.Vector((0, -1, 0)), mathutils.Vector((0, 1, 0))
poses = []
for sgn in (1, -1):
    side = "Left" if sgn > 0 else "Right"
    for deg in (60, -60):
        poses.append((f"elbow_{side}_{deg}", [(f"{side}LowerArm", bone_dir(f"{side}LowerArm").cross(FRONT), deg)], ([sgn * 0.45, -0.1, 1.1], [0, -1, 0.1], 0.9)))
        poses.append((f"knee_{side}_{deg}", [(f"{side}LowerLeg", bone_dir(f"{side}LowerLeg").cross(BACK), deg)], ([sgn * 0.12, 0.0, 0.35], [-sgn, -0.6, 0.1], 1.1)))
for deg in (60, -60):
    poses.append((f"neck_{deg}", [("Neck", mathutils.Vector((1, 0, 0)), deg)], ([0, 0, 1.55], [1, 0, 0.1], 0.9)))
poses.append(("shoulder_raise_90_Left", [("LeftUpperArm", mathutils.Vector((0, 1, 0)), -90)], ([0.3, 0, 1.3], [0, -1, 0.1], 1.4)))
poses.append(("tail_sweep", [(f"Tail{i}", mathutils.Vector((0, 0, 1)), 25) for i in range(1, 8)], ([0, 0.3, 0.5], [0, 0, 1], 1.4)))
rep = {}
rest_pose()
shoot("rest_front", [0, 0, 0.95], [0, -1, 0], 2.15)
for name, ops, view in poses:
    rest_pose()
    for b, axis, deg in ops:
        rotate(b, axis, deg)
    shoot(name, view[0], view[1], view[2])
    rep[name] = "rendered"
rest_pose()
json.dump(rep, open(f"{out}/{spec['tag']}_poses.json", "w"), indent=1)
print("POSED", len(rep))
