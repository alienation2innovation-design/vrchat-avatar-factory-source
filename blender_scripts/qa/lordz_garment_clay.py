"""Headless read-only CLAY / WIREFRAME / TEXTURED renders of named garment objects (Workbench), from matched cameras around each object's bounding box.

    blender -b <candidate.blend> --python blender_scripts/qa/lordz_garment_clay.py -- <out_dir> <tag> <mode: clay|wire|tex> <obj1,obj2,...> [views: front,back,side,oblique,top]

Camera: target = bounding-box centre of the listed objects, distance = 2.2 x the largest bounding-box extent; the directions are the avatar's own front (-Y), back, side (+X), an oblique and top.  Nothing is saved except the PNGs."""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

a = sys.argv[sys.argv.index("--") + 1:]
OUT, TAG, MODE, NAMES = Path(a[0]), a[1], a[2], a[3].split(",")
VIEWS = a[4].split(",") if len(a) > 4 else ["front", "back", "side", "oblique"]
ONLY = len(a) > 5 and a[5] == "only"      # hide every mesh that is not listed (garments alone, body hidden)
OUT.mkdir(parents=True, exist_ok=True)
objs = [bpy.data.objects[n] for n in NAMES]
pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
lo, hi = Vector((min(p[i] for p in pts) for i in range(3))), Vector((max(p[i] for p in pts) for i in range(3)))
tgt, ext = (lo + hi) / 2, max((hi - lo))
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x = sc.render.resolution_y = 1000
sh = sc.display.shading
sh.show_cavity = False
if MODE == "tex":
    sh.light, sh.color_type, sh.show_specular_highlight = "STUDIO", "TEXTURE", False
else:
    sh.light, sh.color_type, sh.show_specular_highlight = "STUDIO", "OBJECT", False   # per-object colour so every garment is identifiable
    pal = [(0.85, 0.55, 0.30, 1), (0.40, 0.70, 0.85, 1), (0.60, 0.85, 0.45, 1), (0.85, 0.45, 0.70, 1), (0.90, 0.85, 0.40, 1), (0.55, 0.50, 0.90, 1), (0.45, 0.85, 0.75, 1), (0.85, 0.40, 0.40, 1)]
    for k, ob in enumerate(objs):
        ob.color = pal[k % len(pal)]
    for ob in bpy.data.objects:
        if ob.type == "MESH" and ob.name not in NAMES:
            ob.color = (0.62, 0.60, 0.66, 1)
    sh.show_shadows = True
sc.display.render_aa = "8"
sc.world = sc.world or bpy.data.worlds.new("w")
sc.world.color = (0.30, 0.31, 0.33)
sc.view_settings.view_transform = "Standard"
dirs = {"front": Vector((0, -1, 0)), "back": Vector((0, 1, 0)), "side": Vector((1, 0, 0)), "oblique": Vector((0.6, -0.7, 0.45)), "top": Vector((0, -0.05, 1))}
cd = bpy.data.cameras.new("c")
cd.lens, cd.clip_start, cd.clip_end = 60.0, 0.001, 50.0
cam = bpy.data.objects.new("c", cd)
sc.collection.objects.link(cam)
sc.camera = cam
for o in bpy.data.objects:
    if o.type == "ARMATURE":
        o.hide_render = True
    elif o.type == "MESH" and o.name not in NAMES:
        o.hide_render = bool(ONLY)
# wireframe: add a wireframe overlay by rendering a second modifier-free pass is not available in Workbench; use per-object wire display in the render via a Wireframe modifier on the listed objects (in memory only)
if MODE == "wire":
    for o in objs:
        m = o.modifiers.new("wire_tmp", "WIREFRAME")
        m.thickness, m.use_replace = 0.00035, False
done = {}
for vname in VIEWS:
    d = dirs[vname].normalized()
    cam.location = tgt + d * (ext * 2.3)   # 60 mm lens on a 36 mm sensor sees 0.6 x distance: the object fills ~45 % of the frame
    cam.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()
    f = OUT / f"{TAG}__{MODE}__{vname}.png"
    sc.render.filepath = str(f)
    bpy.ops.render.render(write_still=True)
    done[vname] = f.name
(OUT / f"{TAG}__{MODE}__views.json").write_text(json.dumps({"blend": bpy.data.filepath, "objects": NAMES, "mode": MODE, "views": done}, indent=1))
print("garment renders done", TAG, MODE)
