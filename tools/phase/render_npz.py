"""Headless Blender (Workbench) renderer for diagnostic phase boards: objects given as npz meshes with a colour, several named cameras.

    blender -b --factory-startup --python tools/phase/render_npz.py -- spec.json

spec = {"out": dir, "res": [w, h], "objects": [{"npz": path, "key_v": "V", "key_f": "F", "color": [r,g,b], "name": str, "xform": {"s":..,"R":3x3,"t":3} | null}],
        "views": [{"name": str, "target": [x,y,z], "dir": [dx,dy,dz] (camera direction FROM target), "dist": m, "ortho_scale": m | null}]}
Nothing is saved to a .blend; this is a viewer, not a writer.
"""
import json
import sys

import bpy
import mathutils
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = spec.get("res", [800, 800])
sh = sc.display.shading
sh.light = "STUDIO"
sh.color_type = "OBJECT"
sh.show_cavity = False
sc.view_settings.view_transform = "Standard"
if spec.get("transparent"):
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.36, 0.36, 0.38)
for spc in spec["objects"]:
    z = np.load(spc["npz"])
    v = z[spc.get("key_v", "V")].astype(float)
    f = z[spc.get("key_f", "F")].reshape(-1, 3).astype(np.int64)
    x = spc.get("xform")
    if x:
        v = (x["s"] * (np.asarray(x["R"]) @ v.T)).T + np.asarray(x["t"])
    me = bpy.data.meshes.new(spc["name"])
    me.from_pydata(v.tolist(), [], f.tolist())
    me.update()
    ob = bpy.data.objects.new(spc["name"], me)
    ob.color = (*spc["color"], 1.0)
    sc.collection.objects.link(ob)
    for p in me.polygons:
        p.use_smooth = spc.get("smooth", True)
cam_d = bpy.data.cameras.new("c")
cam = bpy.data.objects.new("c", cam_d)
sc.collection.objects.link(cam)
sc.camera = cam
for vw in spec["views"]:
    tgt = mathutils.Vector(vw["target"])
    d = mathutils.Vector(vw["dir"]).normalized()
    cam.location = tgt + d * vw.get("dist", 1.0)
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    if vw.get("ortho_scale"):
        cam_d.type = "ORTHO"
        cam_d.ortho_scale = vw["ortho_scale"]
    else:
        cam_d.type = "PERSP"
        cam_d.lens = vw.get("lens", 50)
    cam_d.clip_start, cam_d.clip_end = 0.001, 50
    sh.show_xray = bool(vw.get("xray"))
    sh.xray_alpha = float(vw.get("xray", 0.5) or 0.5)
    sc.render.filepath = f'{spec["out"]}/{vw["name"]}.png'
    bpy.ops.render.render(write_still=True)
print("RENDERED", [v["name"] for v in spec["views"]])
