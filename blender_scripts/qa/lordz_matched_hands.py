"""Headless, read-only MATCHED renders of the hands, wrists and cuffs of a Lord Z blend (Workbench, studio light, base-colour textures).  The same camera rule is applied to every file so e98e90a6, b328e382 and the combined
candidate can be compared view by view.

    blender -b <file.blend> --python blender_scripts/qa/lordz_matched_hands.py -- <out_dir> <tag>

Camera rule (identical to the live viewer's): per side, palm normal from the hand bone and the finger bones' resting curl; hand centre = midpoint of the hand bone head and the middle-distal tail; wrist views centre on the midpoint of the hand
head and the cuff centre (or the hand head when the file has no cuff objects).  Nothing is saved except the PNGs."""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

OUT = Path(sys.argv[sys.argv.index("--") + 1])
TAG = sys.argv[sys.argv.index("--") + 2]
OUT.mkdir(parents=True, exist_ok=True)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
    pb.location = (0, 0, 0)
    pb.scale = (1, 1, 1)
bpy.context.view_layer.update()


def bone_w(name, end="head"):
    b = arm.data.bones[name]
    return arm.matrix_world @ (b.head_local if end == "head" else b.tail_local)


def dir_w(name):
    return (bone_w(name, "tail") - bone_w(name, "head")).normalized()


def derive(s):
    hd = dir_w(f"{s}Hand")
    idx_h, lit_h = bone_w(f"{s}IndexProximal"), bone_w(f"{s}LittleProximal")
    n = hd.cross(lit_h - idx_h).normalized()
    curl = bone_w(f"{s}IndexDistal", "tail") - idx_h
    curl -= dir_w(f"{s}IndexProximal") * curl.dot(dir_w(f"{s}IndexProximal"))
    if curl.dot(n) > 0:
        n = -n
    return {"n": n, "flex": n.cross(hd).normalized()}


def center_of(name):
    o = bpy.data.objects.get(name)
    if not o:
        return None
    pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
    return sum(pts, Vector()) / len(pts)


sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x = sc.render.resolution_y = 900
sc.render.image_settings.file_format = "PNG"
sh = sc.display.shading
sh.light, sh.color_type, sh.show_cavity, sh.show_specular_highlight = "STUDIO", "TEXTURE", False, False
sc.view_settings.view_transform = "Standard"
sc.world = sc.world or bpy.data.worlds.new("w")
sc.world.color = (0.32, 0.33, 0.35)
cam_data = bpy.data.cameras.new("matched")
cam_data.lens, cam_data.clip_start, cam_data.clip_end = 50.0, 0.001, 50.0
cam = bpy.data.objects.new("matched", cam_data)
sc.collection.objects.link(cam)
sc.camera = cam
# hide the armature; everything else visible
for o in bpy.data.objects:
    if o.type == "ARMATURE":
        o.hide_render = True
done = {}
AXES = {"Left": derive("Left")}
nl = AXES["Left"]["n"]
n_r = Vector((-nl.x, nl.y, nl.z)).normalized()   # the finger-curl rule picked the dorsal side on the Right of some files; the Right palm normal is the Left's mirrored in X
AXES["Right"] = {"n": n_r, "flex": n_r.cross(dir_w("RightHand")).normalized()}
for s in ("Left", "Right"):
    a = AXES[s]
    hc = (bone_w(f"{s}Hand") + bone_w(f"{s}MiddleDistal", "tail")) * 0.5
    wr = bone_w(f"{s}Hand")
    cuff = center_of(f"{s}ForearmCuff") or wr
    views = [(f"{s}-palm", hc, a["n"], 0.46), (f"{s}-dorsal", hc, -a["n"], 0.46), (f"{s}-wrist-dorsal", (wr + cuff) * 0.5, -a["n"], 0.36), (f"{s}-wrist-thumbside", (wr + cuff) * 0.5, a["flex"], 0.36)]
    for vid, tgt, d, dist in views:
        d = Vector(d).normalized()
        cam.location = Vector(tgt) + d * dist
        cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        f = OUT / f"{TAG}__{vid}.png"
        sc.render.filepath = str(f)
        bpy.ops.render.render(write_still=True)
        done[vid] = f.name
(OUT / f"{TAG}__views.json").write_text(json.dumps({"tag": TAG, "blend": bpy.data.filepath, "views": done}, indent=1))
print("matched hands done", TAG, len(done))
