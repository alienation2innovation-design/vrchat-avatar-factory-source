"""READ-ONLY: neutral-light review renders of a BASE-v1 candidate 4: whole body, close-ups and posed frames.  Nothing is saved back.

    blender -b <candidate.blend> --python base_v1_c4_review_render.py -- <out_dir> <textured|clay|wire> <shots.json> [resolution]
shots.json: [{"name", "az_deg" (0 = front, 90 = left of the body, 180 = back), "el_deg", "target": [x, y, z], "scale_m", "pose": null | name}, ...]

Neutral light: Standard view transform, exposure 0, white world at strength 1, no emission anywhere; textured uses the candidate's own material (the lavender albedo + the world-space detail layer);
clay and wire are Workbench.  Posed frames use the verifier's pose set; the corrective drivers evaluate.
"""
import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index("--") + 1:]
out = Path(a[0])
mode = a[1]
shots = json.load(open(a[2]))
res = int(a[3]) if len(a) > 3 else 1400
out.mkdir(parents=True, exist_ok=True)
arm = bpy.data.objects.get("Beeruz_Armature")          # a generated-source scene has no armature: only unposed frames are possible there
sc = bpy.context.scene
sc.render.resolution_x = sc.render.resolution_y = res
sc.render.film_transparent = False
sc.view_settings.view_transform = "Standard"
sc.view_settings.look = "None"
sc.view_settings.exposure = 0.0
sc.view_settings.gamma = 1.0
w = bpy.data.worlds.new("neutral") if not sc.world else sc.world
sc.world = w
w.use_nodes = True
bg = w.node_tree.nodes["Background"]
bg.inputs["Color"].default_value = (1, 1, 1, 1)
bg.inputs["Strength"].default_value = 1.0
for o in bpy.data.objects:
    if o.name.startswith("JOIN_"):
        o.hide_render = True
if mode == "textured":
    sc.render.engine = "BLENDER_EEVEE_NEXT"
    sun = bpy.data.objects.new("key", bpy.data.lights.new("key", "SUN"))
    sun.data.energy = 1.2
    sun.rotation_euler = (math.radians(55), 0, math.radians(-25))
    sc.collection.objects.link(sun)
    fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "SUN"))          # soft opposite fill so back and side views are not left dark (neutral: no emission, no exposure change)
    fill.data.energy = 0.7
    fill.rotation_euler = (math.radians(55), 0, math.radians(155))
    sc.collection.objects.link(fill)
else:
    sc.render.engine = "BLENDER_WORKBENCH"
    sh = sc.display.shading
    sh.background_type = "VIEWPORT"
    sh.background_color = (0.25, 0.25, 0.27)
    if mode == "clay":
        sh.light = "STUDIO"
        sh.color_type = "SINGLE"
        sh.single_color = (0.72, 0.66, 0.78)
    else:
        wm = bpy.data.materials.new("WIRE_LINE")
        wm.diffuse_color = (0.02, 0.02, 0.05, 1)
        body = bpy.data.objects.get("Beeruz_Body") or next(o for o in bpy.data.objects if o.type == "MESH")
        body.data.materials.append(wm)
        md = body.modifiers.new("WIRE", "WIREFRAME")
        md.thickness = 0.0006
        md.use_replace = False
        md.material_offset = len(body.data.materials) - 1
        md.use_boundary = True
        sh.light = "FLAT"
        sh.color_type = "MATERIAL"
_ov = os.environ.get("AF_OVERLAY_JSON")
if _ov and mode in ("clay", "wire"):                                       # optional read-only overlay: the recorded interface loop as a thin red tube (never saved)
    _rec = json.load(open(_ov))
    _cu = bpy.data.curves.new("OVERLAY_LOOP", "CURVE")
    _cu.dimensions = "3D"
    _cu.bevel_depth = 0.0009
    _sp = _cu.splines.new("POLY")
    _pts = _rec["interface_loop_coordinates"]
    _sp.points.add(len(_pts) - 1)
    for _i, _p in enumerate(_pts):
        _sp.points[_i].co = (_p[0], _p[1], _p[2], 1.0)
    _sp.use_cyclic_u = True
    _ob = bpy.data.objects.new("OVERLAY_LOOP", _cu)
    _mt = bpy.data.materials.new("OVERLAY_RED")
    _mt.diffuse_color = (0.9, 0.05, 0.05, 1)
    _cu.materials.append(_mt)
    sc.collection.objects.link(_ob)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
cam.data.clip_end = 40
sc.collection.objects.link(cam)
sc.camera = cam
POSES = {
    "arms_raised_60": [(f"{s}UpperArm", (0, 1, 0), 60.0, (0, 0, 1)) for s in ("Left", "Right")],
    "hips_70_knees_80": [(f"{s}UpperLeg", (1, 0, 0), 70.0, (0, -1, 0)) for s in ("Left", "Right")] + [(f"{s}LowerLeg", (1, 0, 0), 80.0, (0, 1, 0)) for s in ("Left", "Right")],
    "squat_hips_95_knees_115": [(f"{s}UpperLeg", (1, 0, 0), 95.0, (0, -1, 0)) for s in ("Left", "Right")] + [(f"{s}LowerLeg", (1, 0, 0), 115.0, (0, 1, 0)) for s in ("Left", "Right")],
    "torso_twist_30": [("Spine", (0, 0, 1), 30.0, (1, 0, 0)), ("Chest", (0, 0, 1), 15.0, (1, 0, 0))],
    "arms_forward_45": [(f"{s}UpperArm", (1, 0, 0), 45.0, (0, -1, 0)) for s in ("Left", "Right")],
    "wrists_extend_60": [(f"{s}Hand", (0, 1, 0), 60.0, (0, 0, 1)) for s in ("Left", "Right")],
    "forearm_twist_80": [(f"{s}LowerArm", (1, 0, 0), 80.0, (0, 1, 0)) for s in ("Left", "Right")],
    "ankles_plantarflex_45": [(f"{s}Foot", (1, 0, 0), 45.0, (0, 0, -1)) for s in ("Left", "Right")],
}


def bone_w(name, which="head"):
    pb = arm.pose.bones[name]
    return arm.matrix_world @ (pb.head if which == "head" else pb.tail)


def rot_world(name, axis, deg_):
    pb = arm.pose.bones[name]
    rest_m = arm.matrix_world @ pb.matrix
    pivot = rest_m.translation.copy()
    new = Matrix.Translation(pivot) @ Matrix.Rotation(math.radians(deg_), 4, Vector(axis)) @ Matrix.Translation(-pivot) @ rest_m
    pb.matrix = arm.matrix_world.inverted() @ new
    bpy.context.view_layer.update()


def swing(name, axis, deg_, toward):
    v0 = bone_w(name, "tail") - bone_w(name, "head")
    moved = Matrix.Rotation(math.radians(10.0), 3, Vector(axis)) @ v0
    sgn = 1.0 if (moved - v0).dot(Vector(toward)) > 0 else -1.0
    rot_world(name, Vector(axis) * sgn, deg_)


def reset():
    if arm is None:
        return
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()


for sh_ in shots:
    reset()
    if sh_.get("pose") and arm is None:
        continue
    if sh_.get("pose"):
        if sh_["pose"] == "elbows_90":
            for s in ("Left", "Right"):
                lo = bone_w(f"{s}LowerArm", "tail") - bone_w(f"{s}LowerArm", "head")
                up = bone_w(f"{s}UpperArm", "tail") - bone_w(f"{s}UpperArm", "head")
                ax = up.cross(lo)
                ax = ax.normalized() if ax.length > 1e-6 else Vector((0, 1, 0))
                moved = Matrix.Rotation(math.radians(10.0), 3, ax) @ lo
                rot_world(f"{s}LowerArm", ax * (1.0 if (moved - lo).y < 0 else -1.0), 90.0)
        else:
            for st in POSES[sh_["pose"]]:
                swing(*st)
    az = math.radians(sh_["az_deg"])
    el = math.radians(sh_.get("el_deg", 0))
    d = Vector((-math.sin(az) * -1 if False else math.sin(az), -math.cos(az), 0)) * math.cos(el) + Vector((0, 0, math.sin(el)))
    tgt = Vector(sh_["target"])
    cam.data.ortho_scale = sh_["scale_m"]
    cam.location = tgt + d * 8
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = str(out / (sh_["name"] + ".png"))
    bpy.ops.render.render(write_still=True)
reset()
print("C4_REVIEW_RENDER_DONE")
