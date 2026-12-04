"""Fast Blender-side mouth close-ups (READ-ONLY: never saves the blend) for iterating on mouth geometry without a Unity build.  Matched cameras across candidates; Workbench with the real texture colour, so it shows geometry,
facets, intersections and the texel-coloured tongue, NOT Unity's lighting or shading (Unity captures stay the evidence of record).

    blender -b <candidate.blend> --python tools/phase/render_mouth_blender.py -- spec.json
spec = {out_dir, states [..], centre_mm [x, y, z] (default: centroid of the ring around `hub`), hub (20325), fov_deg (5), dist_m (0.6), yaw_deg (0), res (640), object}
Writes <out_dir>/<state>_<yaw>.png and report.json."""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
out = spec["out_dir"]
os.makedirs(out, exist_ok=True)
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
if spec.get("centre_mm"):
    centre = Vector([c / 1000.0 for c in spec["centre_mm"]])
else:
    hub = int(spec.get("hub", 20325))
    ring = sorted({v for p in me.polygons if hub in p.vertices for v in p.vertices if v != hub})
    centre = sum((KB[0].data[v].co for v in ring), Vector()) / len(ring)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x = sc.render.resolution_y = int(spec.get("res", 640))
sc.render.film_transparent = False
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "TEXTURE"
sc.display.shading.show_backface_culling = True
sc.view_settings.view_transform = "Standard"
cam_data = bpy.data.cameras.new("mouthcam")
cam_data.angle = math.radians(float(spec.get("fov_deg", 5.0)))
cam = bpy.data.objects.new("mouthcam", cam_data)
sc.collection.objects.link(cam)
sc.camera = cam
for o in bpy.data.objects:
    if o.type == "MESH" and o.name != ob.name:
        o.hide_render = True                                                                  # only the body: the garments do not enter the mouth view
yaw = float(spec.get("yaw_deg", 0.0))
d = Vector((math.sin(math.radians(yaw)), -math.cos(math.radians(yaw)), 0.0)) * float(spec.get("dist_m", 0.6))
cam.location = centre + d
direction = centre - cam.location
cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
rep = {"centre_mm": [round(c * 1000, 1) for c in centre], "images": []}
for st in spec["states"]:
    for k in KB:
        k.value = 0.0
    if st != "sil":
        KB["vrc.v_" + st].value = 1.0
    bpy.context.view_layer.update()
    p = os.path.join(out, "%s_%+d.png" % (st, int(yaw)))
    sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    rep["images"].append(p)
json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
print("RENDERED", len(rep["images"]))
