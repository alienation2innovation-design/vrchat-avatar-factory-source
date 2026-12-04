"""Matched clay + textured checkpoint renders for the hinge-fix lane. READ ONLY (renders; never saves the blend).

Cameras are fixed in WORLD space from constants below (identical for every blend), so before/after images are matched.
Views: full front, full side (from the model's left), full top, arm-plan close-ups (front, top) and the elbow at an
authored absolute flexion of 90 deg (view along the authored hinge, and from the front).

    blender -b --factory-startup --python hinge_render.py -- --blend X --out DIR --tag T --chain arm_chain.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import bpy
from mathutils import Matrix, Quaternion, Vector

REPO = Path(r"C:\Projects\vrchat-avatar-factory")
sys.path.insert(0, str(REPO))
from factory.limbs.arm_chain import rotation_to_flexion

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
out = Path(A["out"]).resolve()
out.mkdir(parents=True, exist_ok=True)
TAG = A["tag"]
chain = json.loads(Path(A["chain"]).read_text())
bpy.ops.wm.open_mainfile(filepath=str(Path(A["blend"]).resolve()), load_ui=False)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
Aw = np.array(arm.matrix_world)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = scene.render.resolution_y = 900
scene.display.shading.light = "STUDIO"
scene.display.shading.show_xray = False
scene.view_settings.view_transform = "Standard"
world = scene.world or bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.35, 0.37, 1)
for o in bpy.data.objects:
    if o.type == "ARMATURE":
        o.hide_render = True
    if o.type == "MESH":
        o.color = (0.72, 0.72, 0.72, 1) if o.name == "Beeruz_Body" else (0.55, 0.62, 0.85, 1)
cd = bpy.data.cameras.new("rc")
cd.type = "ORTHO"
cd.clip_start = 0.01
cd.clip_end = 30
cam = bpy.data.objects.new("rc", cd)
scene.collection.objects.link(cam)
scene.camera = cam


def look(pos, target, up):
    z = -(np.array(target) - np.array(pos))
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    cam.location = Vector(pos)
    cam.rotation_euler = Matrix(np.stack([x, y, z], 1).tolist()).to_euler()


def shoot(name, pos_dir, target, scale, up):
    look(np.array(target) + np.array(pos_dir) * 5.0, target, np.array(up))
    cd.ortho_scale = scale
    for mode in ("clay", "tex"):
        if mode == "clay":
            scene.display.shading.color_type = "SINGLE"
            scene.display.shading.single_color = (0.72, 0.72, 0.72)
        else:
            scene.display.shading.color_type = "TEXTURE"
        fp = out / ("%s_%s_%s.png" % (TAG, name, mode))
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        made.append(fp.name)


def wpos(pb, tail=False):
    return np.array(arm.matrix_world @ (pb.tail if tail else pb.head))


made = []
UP = (0, 0, 1)
# neutral, whole upper body
for pb in arm.pose.bones:
    pb.matrix_basis = Matrix.Identity(4)
bpy.context.view_layer.update()
shoot("n_front", (0, -1, 0), (0, 0, 1.12), 1.75, UP)
shoot("n_left_side", (1, 0, 0), (0.3, 0, 1.12), 1.1, UP)
shoot("n_top", (0, 0, 1), (0, 0, 1.0), 1.75, (0, 1, 0))
shoot("n_front_leftarm", (0, -1, 0), (0.43, 0, 1.12), 0.85, UP)
shoot("n_front_rightarm", (0, -1, 0), (-0.43, 0, 1.12), 0.85, UP)
shoot("n_top_leftarm", (0, 0, 1), (0.43, 0.02, 1.0), 0.85, (0, 1, 0))
shoot("n_top_rightarm", (0, 0, 1), (-0.43, 0.02, 1.0), 0.85, (0, 1, 0))
shoot("n_elbow_left", (0, -1, 0), (0.33, 0.04, 1.2), 0.42, UP)
shoot("n_elbow_right", (0, -1, 0), (-0.33, 0.04, 1.2), 0.42, UP)
shoot("n_wrist_left", (0, -1, 0), (0.5, 0.0, 0.98), 0.3, UP)
shoot("n_wrist_right", (0, -1, 0), (-0.5, 0.0, 0.98), 0.3, UP)
# elbow at an authored absolute flexion of 90 deg about the authored hinge
for deg in (90,):
    for side in ("Left", "Right"):
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        h = np.array(chain["sides"][side]["hinge_world"])
        pbL = arm.pose.bones[side + "LowerArm"]
        S, E, W = wpos(arm.pose.bones[side + "UpperArm"]), wpos(pbL), wpos(arm.pose.bones[side + "Hand"])
        u_ = (E - S) / np.linalg.norm(E - S)
        h = h - (h @ u_) * u_
        h = h / np.linalg.norm(h)   # float32 bone heads: re-orthogonalise the authored hinge against the upper arm
        delta = rotation_to_flexion(E - S, W - E, h, deg)
        M3 = Aw[:3, :3] @ np.array(pbL.bone.matrix_local)[:3, :3]
        local_axis = np.linalg.inv(M3) @ h
        pbL.rotation_mode = "QUATERNION"
        pbL.rotation_quaternion = Quaternion(Vector(local_axis.tolist()).normalized(), np.radians(delta))
        bpy.context.view_layer.update()
        E2, W2 = wpos(pbL), wpos(arm.pose.bones[side + "Hand"])
        sgn = 1 if side == "Left" else -1
        hv = h if (h[0] > 0) == (side == "Left") else -h
        shoot("e%d_%s_hinge" % (deg, side), tuple(hv), tuple((S + W2) / 2), 0.9, UP)
        shoot("e%d_%s_front" % (deg, side), (0, -1, 0), tuple((S + W2) / 2), 0.9, UP)
        shoot("e%d_%s_top" % (deg, side), (0, 0, 1), tuple((S + W2) / 2), 0.9, (0, 1, 0))
        made.append("wrist_after_%s=%s" % (side, np.round(W2, 4).tolist()))
(out / ("%s_index.json" % TAG)).write_text(json.dumps({"blend": Path(A["blend"]).as_posix(), "files": made}, indent=1), encoding="utf-8")
print("<<<RENDER_OK>>>", len(made))
