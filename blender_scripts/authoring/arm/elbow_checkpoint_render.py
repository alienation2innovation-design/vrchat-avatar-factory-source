"""Matched clay + textured checkpoint renders of the elbow in authored and Unity-replay poses. READ ONLY.

The same script renders the BEFORE and the AFTER blend; cameras are derived from the posed armature (identical in both
files because the rig is frozen), so the images are matched. Views per (pose, side): crease (camera on the inner
bisector), hinge (along the flexion hinge), outer (camera on the posterior bisector), arm (whole arm, hinge direction).

    blender -b --factory-startup --python elbow_checkpoint_render.py -- --blend X --out DIR --tag before|after
"""
import json
import sys
from pathlib import Path

import numpy as np
import bpy
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import elbow_common as C

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
blend = Path(A["blend"]).resolve()
out = Path(A["out"]).resolve(); out.mkdir(parents=True, exist_ok=True)
TAG = A.get("tag", "x")
rig = C.init(blend)
arm = rig.arm
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = scene.render.resolution_y = 720
scene.display.shading.light = "STUDIO"
scene.display.shading.show_xray = False
scene.view_settings.view_transform = "Standard"
world = scene.world or bpy.data.worlds.new("w"); scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.35, 0.37, 1)
for o in bpy.data.objects:
    if o.type == "ARMATURE":
        o.hide_render = True
    if o.type == "MESH":
        o.color = (0.72, 0.72, 0.72, 1) if o.name == "Beeruz_Body" else (0.55, 0.62, 0.85, 1)
cd = bpy.data.cameras.new("rc"); cd.type = "ORTHO"; cd.clip_start = 0.01; cd.clip_end = 20
cam = bpy.data.objects.new("rc", cd); scene.collection.objects.link(cam); scene.camera = cam


def look(pos, target, up):
    z = -(np.array(target) - np.array(pos)); z /= np.linalg.norm(z)
    x = np.cross(up, z); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    cam.location = Vector(pos)
    cam.rotation_euler = Matrix(np.stack([x, y, z], 1).tolist()).to_euler()


def render(path, mode):
    if mode == "clay":
        scene.display.shading.color_type = "SINGLE"
        scene.display.shading.single_color = (0.72, 0.72, 0.72)
    else:
        scene.display.shading.color_type = "TEXTURE"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def wpos(name, tail=False):
    pb = arm.pose.bones[name]
    return np.array(arm.matrix_world @ (pb.tail if tail else pb.head))


POSES = [("neutral", None, None)]
for deg in (90, 120):
    POSES.append(("auth%d" % deg, "authored", deg))
for lab in ("angle.elbow_90", "angle.elbow_120"):
    POSES.append((lab.replace("angle.", "unity_"), "unity", lab))
made = []
for pname, fam, arg in POSES:
    for side in ("Left", "Right"):
        if fam is None:
            rig.clear_pose()
        elif fam == "authored":
            rig.pose_authored(side, arg)
        else:
            rig.pose_unity(arg)
        bpy.context.view_layer.update()
        S = rig.sides[side]; n = S["names"]
        sh, el, wr = wpos(n["upper"]), wpos(n["lower"]), wpos(n["hand"])
        u = sh - el; u /= np.linalg.norm(u); f = wr - el; f /= np.linalg.norm(f)
        hinge = np.cross(u, f)
        if np.linalg.norm(hinge) < 1e-6:
            hinge = np.cross(u, S["m"])
        hinge /= np.linalg.norm(hinge)
        if hinge @ (rig.Aw[:3, :3] @ np.array(S["axes"]["flex_axis"])) < 0:
            hinge = -hinge
        # face the camera to the outside of the body for the hinge view
        if (hinge[0] > 0) != (side == "Left"):
            hinge_v = -hinge
        else:
            hinge_v = hinge
        bis = u + f
        if np.linalg.norm(bis) < 1e-6:
            bis = S["m"]
        bis /= np.linalg.norm(bis)
        if pname == "neutral":
            bis = S["m"]                                   # neutral: crease camera on the inner side
        views = {"crease": (bis, el, 0.30, u), "outer": (-bis, el, 0.34, u), "hinge": (hinge_v, el, 0.42, u),
                 "arm": (hinge_v, (sh + wr) / 2, 0.95, u)}
        for vn, (dv, tgt, span, up) in views.items():
            look(np.array(tgt) + dv * 3.0, tgt, np.array(up))
            cd.ortho_scale = span
            for mode in ("clay", "tex"):
                fp = out / ("%s_%s_%s_%s_%s.png" % (TAG, pname, side, vn, mode))
                render(fp, mode)
                made.append(fp.name)
(out / ("%s_index.json" % TAG)).write_text(json.dumps({"blend": blend.as_posix(), "files": made}, indent=1), encoding="utf-8")
print("<<<RENDER_OK>>>", len(made))
