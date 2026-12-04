"""G3: the deformation gates for a rigged candidate (permanent).  For each gate pose of the CLAUDE.md motion set: pose the armature, evaluate the skinned body, and measure the CROSS-SECTION AREA of the band at the joint
(vertices within 14 mm of the plane perpendicular to the parent/child bisector through the rest joint, within 90 mm of it) against rest: area = convex hull of the band projected onto its own principal plane; ratio < 0.85 =
more than 15 percent loss = the candy-wrapper gate fails.  Also writes a full-size (1400x1600) clay render per pose for judge-a.
    blender -b --factory-startup --python tools/phase/s4_deform_gate.py -- spec.json      spec = {blend, out_dir, tag, only:[pose names]|null}
Limit recorded: any two-bone linear blend skinning loses area as cos(angle/2) at the exact joint (0.866 at 60 degrees, 0.707 at 90): the gate reports it, it does not hide it.
"""
import json
import math
import os
import sys

import bpy
import mathutils
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
arm = bpy.data.objects[spec.get("armature", "Armature")]
body = bpy.data.objects[spec.get("body", "Lord_Z_Base_Body")]
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = 1400, 1600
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
FRONT, BACK = mathutils.Vector((0, -1, 0)), mathutils.Vector((0, 1, 0))
M = body.matrix_world


def rest_pose():
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
    bpy.context.view_layer.update()


def rotate(name, axis_world, deg):
    pb = arm.pose.bones[name]
    head = arm.matrix_world @ pb.bone.head_local
    R = mathutils.Matrix.Rotation(math.radians(deg), 4, mathutils.Vector(axis_world).normalized())
    Mx = mathutils.Matrix.Translation(head) @ R @ mathutils.Matrix.Translation(-head) @ (arm.matrix_world @ pb.bone.matrix_local)
    pb.matrix = arm.matrix_world.inverted() @ Mx
    bpy.context.view_layer.update()


def bdir(name):
    b = arm.pose.bones[name].bone
    return (arm.matrix_world @ b.tail_local - arm.matrix_world @ b.head_local).normalized()


def posed_positions():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.array([tuple(M @ v.co) for v in me.vertices])
    ev.to_mesh_clear()
    return co


def hull_area(P, normal):
    from math import atan2
    n = normal / np.linalg.norm(normal)
    a = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    Q = np.stack([(P - P.mean(axis=0)) @ a, (P - P.mean(axis=0)) @ b], 1)
    pts = sorted(map(tuple, Q))

    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    h = lo[:-1] + up[:-1]
    return 0.5 * abs(sum(h[i][0] * h[(i + 1) % len(h)][1] - h[(i + 1) % len(h)][0] * h[i][1] for i in range(len(h))))


rest_pose()
REST = posed_positions()


def band(joint_bone, parent_bone, child_bone):
    jb = arm.pose.bones[joint_bone].bone
    J = np.array(arm.matrix_world @ jb.head_local)
    d1, d2 = np.array(bdir(parent_bone)), np.array(bdir(child_bone))
    bis = d1 + d2
    bis /= np.linalg.norm(bis)
    rel = REST - J
    sel = (np.abs(rel @ bis) < 0.014) & (np.linalg.norm(rel, axis=1) < 0.09)
    return np.flatnonzero(sel), bis


def pose_bisector(parent_bone, child_bone):
    b = np.array(bdir(parent_bone)) + np.array(bdir(child_bone))
    return b / np.linalg.norm(b)


POSES = []
for sg, side in ((1, "Left"), (-1, "Right")):
    for deg in (60, -60, 90):
        POSES.append((f"elbow_{side}_{deg}", [(f"{side}LowerArm", lambda s=side: np.cross(bdir(f"{s}LowerArm"), FRONT), deg)], (f"{side}LowerArm", f"{side}UpperArm", f"{side}LowerArm"), ([sg * 0.45, -0.1, 1.1], [0, -1, 0.1], 1.0)))
    for deg in (60, -60):
        POSES.append((f"knee_{side}_{deg}", [(f"{side}LowerLeg", lambda s=side: np.cross(bdir(f"{s}LowerLeg"), BACK), deg)], (f"{side}LowerLeg", f"{side}UpperLeg", f"{side}LowerLeg"), ([sg * 0.12, 0.0, 0.35], [-sg, -0.6, 0.1], 1.1)))
    POSES.append((f"wrist_{side}_flex45", [(f"{side}Hand", lambda s=side: np.cross(bdir(f"{s}Hand"), FRONT), 45)], (f"{side}Hand", f"{side}LowerArm", f"{side}Hand"), ([sg * 0.55, -0.05, 0.95], [0, -1, 0.1], 0.5)))
    POSES.append((f"wrist_{side}_ext45", [(f"{side}Hand", lambda s=side: np.cross(bdir(f"{s}Hand"), FRONT), -45)], (f"{side}Hand", f"{side}LowerArm", f"{side}Hand"), ([sg * 0.55, -0.05, 0.95], [0, -1, 0.1], 0.5)))
    POSES.append((f"forearm_twist_{side}_90", [(f"{side}Hand", lambda s=side: bdir(f"{s}LowerArm"), 90)], (f"{side}Hand", f"{side}LowerArm", f"{side}Hand"), ([sg * 0.5, -0.05, 1.0], [0, -1, 0.1], 0.6)))
POSES.append(("shoulder_raise_90_Left", [("LeftUpperArm", lambda: np.array([0, 1.0, 0]), -90)], ("LeftUpperArm", "UpperChest", "LeftUpperArm"), ([0.3, 0, 1.3], [0, -1, 0.1], 1.4)))
POSES.append(("shoulder_cross_body_Left", [("LeftUpperArm", lambda: np.array([0, 0, 1.0]), 70)], ("LeftUpperArm", "UpperChest", "LeftUpperArm"), ([0.1, -0.1, 1.2], [0, -1, 0.2], 1.1)))
for deg in (60, -60):
    POSES.append((f"neck_{deg}", [("Neck", lambda: np.array([1.0, 0, 0]), deg)], ("Neck", "UpperChest", "Neck"), ([0, 0, 1.55], [1, 0, 0.1], 0.9)))
POSES.append(("tail_sweep", [(f"Tail{i}", lambda: np.array([0, 0, 1.0]), 25) for i in range(1, 8) if f"Tail{i}" in arm.pose.bones], None, ([0, 0.3, 0.5], [0, 0, 1], 1.4)))
rep = {}
for name, ops, bandspec, view in POSES:
    if spec.get("only") and name not in spec["only"]:
        continue
    rest_pose()
    if bandspec:
        idx, bis0 = band(*bandspec)
        a0 = hull_area(REST[idx], bis0) if len(idx) > 8 else None
    for b, axf, deg in ops:
        rotate(b, axf(), deg)
    r = {"band_vertices": 0}
    if bandspec and a0:
        P = posed_positions()
        a1 = hull_area(P[idx], pose_bisector(bandspec[1], bandspec[2]))
        r = {"band_vertices": int(len(idx)), "area_ratio": round(a1 / a0, 3), "loss_percent": round(100 * (1 - a1 / a0), 1), "gate_15_percent": "PASS" if a1 / a0 >= 0.85 else "FAIL"}
    t = mathutils.Vector(view[0])
    d = mathutils.Vector(view[1]).normalized()
    cam.location = t + d * 3
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = view[2]
    sc.render.filepath = os.path.abspath(f"{out}/{spec['tag']}_{name}.png")
    bpy.ops.render.render(write_still=True)
    rep[name] = r
    print("POSE", name, r, flush=True)
rest_pose()
json.dump(rep, open(f"{out}/{spec['tag']}_deform_gate.json", "w"), indent=1)
print("DEFORM_GATE_DONE", len(rep))
