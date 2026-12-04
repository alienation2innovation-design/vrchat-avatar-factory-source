"""READ-ONLY probe: draw the proposed BASE-v1 join planes on the Lord Z body and render close crops (nothing is saved back to the source blend).

    blender -b <b328e382 rigged.blend> --python base_v1_plane_probe.py -- <spec.json>
spec: {"out_dir": ..., "planes": {name: {"point": [x,y,z], "normal": [x,y,z], "radius": r}}, "crops": {name: {"center": [x,y,z], "scale": s, "view": "front|side|back"}}}
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
out = Path(SPEC["out_dir"])
out.mkdir(parents=True, exist_ok=True)
for o in bpy.data.objects:
    if o.type == "MESH" and o.name != "Beeruz_Body":
        o.hide_set(True)
body = bpy.data.objects["Beeruz_Body"]
body.color = (0.62, 0.64, 0.78, 1)
for name, p in SPEC["planes"].items():
    n = Vector(p["normal"]).normalized()
    me = bpy.data.meshes.new("PL_" + name)
    r = p.get("radius", 0.12)
    me.from_pydata([(r * math.cos(a), r * math.sin(a), 0) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)] + [(0, 0, 0)], [], [(i, (i + 1) % 40, 40) for i in range(40)])
    me.update()
    ob = bpy.data.objects.new("PL_" + name, me)
    ob.location = Vector(p["point"])
    ob.rotation_euler = n.to_track_quat("Z", "Y").to_euler()
    ob.color = (1.0, 0.1, 0.1, 1)
    bpy.context.scene.collection.objects.link(ob)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = 900, 900
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "OBJECT"
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type = "ORTHO"
bpy.context.scene.collection.objects.link(cam)
sc.camera = cam
views = {"front": ((0, -4, 0), (math.pi / 2, 0, 0)), "side": ((4, 0, 0), (math.pi / 2, 0, math.pi / 2)), "back": ((0, 4, 0), (math.pi / 2, 0, math.pi))}
for name, c in SPEC["crops"].items():
    v = c.get("view", "front")
    loc, rot = views[v]
    cen = Vector(c["center"])
    cam.data.ortho_scale = c["scale"]
    cam.location = Vector(loc) + Vector((cen.x if v != "side" else 0, 0 if v != "side" else cen.y, cen.z)) if v != "side" else Vector((4, cen.y, cen.z))
    if v in ("front", "back"):
        cam.location = Vector((cen.x, -4 if v == "front" else 4, cen.z))
    cam.rotation_euler = rot
    sc.render.filepath = str(out / f"crop_{name}.png")
    bpy.ops.render.render(write_still=True)
print("PLANE_PROBE_DONE")
