"""Headless, read-only MATCHED renders of Lord Z's clothing (Workbench, studio light, base-colour textures): whole front/back, vest front/back, pendant, belt, trousers front/back, both cuffs.  The same camera rule is applied to every file.

    blender -b <file.blend> --python blender_scripts/qa/lordz_matched_clothing.py -- <out_dir> <tag> [<diamond_base.png for a candidate04 reference file>]

When a base-map path is given (the candidate04 reference blend, whose own material still points at its parent atlas) the image of the body material's base-colour node is swapped IN MEMORY for that exact map, as the live candidate04 preview does.  Nothing is saved except the PNGs."""
import json
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion, Vector

args = sys.argv[sys.argv.index("--") + 1:]
OUT, TAG = Path(args[0]), args[1]
BASEMAP = args[2] if len(args) > 2 else None
OUT.mkdir(parents=True, exist_ok=True)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
    pb.location = (0, 0, 0)
    pb.scale = (1, 1, 1)
bpy.context.view_layer.update()
if BASEMAP:
    mat = bpy.data.materials["Remesh_PBR"]
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    src = bsdf.inputs["Base Color"].links[0].from_node
    src.image = bpy.data.images.load(BASEMAP, check_existing=False)
    mat.node_tree.nodes.active = src


def bw(name, end="head"):
    b = arm.data.bones[name]
    return arm.matrix_world @ (b.head_local if end == "head" else b.tail_local)


eyes = [bpy.data.objects[n] for n in ("LeftEye", "RightEye", "Eye_left", "Eye_right") if n in bpy.data.objects]
mid_eye = sum((o.matrix_world.translation for o in eyes), Vector()) / max(len(eyes), 1)
head = bw("Head")
F = Vector((mid_eye.x - head.x, mid_eye.y - head.y, 0)).normalized()
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
lo, hi = Vector((min(p[i] for p in pts) for i in range(3))), Vector((max(p[i] for p in pts) for i in range(3)))
height, mid = hi.z - lo.z, (lo + hi) * 0.5
chest, uchest, hips = bw("Chest"), bw("UpperChest"), bw("Hips")
thigh = (bw("LeftUpperLeg") + bw("RightUpperLeg")) * 0.5


def cuff_c(side):
    o = bpy.data.objects.get(f"{side}ForearmCuff")
    if o:
        q = [o.matrix_world @ Vector(c) for c in o.bound_box]
        return sum(q, Vector()) / len(q)
    return (bw(f"{side}LowerArm") * 0.3 + bw(f"{side}Hand") * 0.7)


views = [("whole-front", mid, F, height * 1.35), ("whole-back", mid, -F, height * 1.35), ("vest-front", chest, F, 0.55), ("vest-back", uchest, -F, 0.60),
         ("pendant", chest + Vector((0, 0, 0.07)), F, 0.26), ("belt", hips + Vector((0, 0, 0.02)), F, 0.45), ("trousers-front", thigh, F, 0.95), ("trousers-back", thigh, -F, 0.95),
         ("Left-cuff", cuff_c("Left"), F, 0.30), ("Right-cuff", cuff_c("Right"), F, 0.30)]
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x = sc.render.resolution_y = 1000
sh = sc.display.shading
sh.light, sh.color_type, sh.show_cavity, sh.show_specular_highlight = "STUDIO", "TEXTURE", False, False
sc.view_settings.view_transform = "Standard"
sc.world = sc.world or bpy.data.worlds.new("w")
sc.world.color = (0.32, 0.33, 0.35)
cd = bpy.data.cameras.new("m")
cd.lens, cd.clip_start, cd.clip_end = 50.0, 0.001, 50.0
cam = bpy.data.objects.new("m", cd)
sc.collection.objects.link(cam)
sc.camera = cam
arm.hide_render = True
done = {}
for vid, tgt, d, dist in views:
    d = Vector(d).normalized()
    cam.location = Vector(tgt) + d * dist
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    f = OUT / f"{TAG}__{vid}.png"
    sc.render.filepath = str(f)
    bpy.ops.render.render(write_still=True)
    done[vid] = f.name
(OUT / f"{TAG}__views.json").write_text(json.dumps({"tag": TAG, "blend": bpy.data.filepath, "basemap": BASEMAP, "views": done}, indent=1))
print("matched clothing done", TAG, len(done))
