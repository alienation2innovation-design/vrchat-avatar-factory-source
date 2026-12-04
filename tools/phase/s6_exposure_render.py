"""S6-T3 (read-only Blender viewer): flat-colour ID renders for the exposure detector.  Garment = green, body (without the tail) = red, tail = blue, no shading, no antialiasing.

    blender -b --factory-startup --python tools/phase/s6_exposure_render.py -- spec.json
spec = {"out": dir, "res": [w, h], "body": npz (V, F), "tail_mask": npy (bool per body vertex), "pieces": [npz...], "views": [{"name", "target", "dir", "dist", "ortho_scale"}]}
Writes <out>/<view>_id.png.  Nothing is saved to a .blend.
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
sc.render.resolution_x, sc.render.resolution_y = spec.get("res", [2000, 2000])
sc.render.resolution_percentage = 100
sc.render.film_transparent = False
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGB"
sc.display.render_aa = "OFF"
sh = sc.display.shading
sh.light = "FLAT"
sh.color_type = "OBJECT"
sh.show_object_outline = False
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0, 0, 0)


def add(name, V, F, color):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(V, float).tolist(), [], np.asarray(F).reshape(-1, 3).tolist())
    me.update()
    ob = bpy.data.objects.new(name, me)
    ob.color = (*color, 1.0)
    sc.collection.objects.link(ob)
    return ob


b = np.load(spec["body"])
BV, BF = b["V"], b["F"]
tail = np.load(spec["tail_mask"])
tail_faces = tail[BF].all(axis=1)
add("body", BV, BF[~tail_faces], (1, 0, 0))
add("tail", BV, BF[tail_faces], (0, 0, 1))
for k, pth in enumerate(spec["pieces"]):
    z = np.load(pth)
    add("piece%d" % k, z["V"], z["F"], (0, 1, 0))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
for v in spec["views"]:
    tgt = mathutils.Vector(v["target"])
    d = mathutils.Vector(v["dir"]).normalized()
    cam.location = tgt + d * v.get("dist", 6.0)
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = v["ortho_scale"]
    sc.render.filepath = "%s/%s_id.png" % (spec["out"], v["name"])
    bpy.ops.render.render(write_still=True)
