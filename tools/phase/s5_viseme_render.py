"""S5 gate renders: each viseme key at full weight, head close-up three-quarter + front (clay).  spec = {blend, out_dir, keys:[...]}"""
import json
import os
import sys

import bpy
import mathutils

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = 1400, 1400
sh = sc.display.shading
sh.light = "STUDIO"
sh.color_type = "SINGLE"
sh.single_color = (0.8, 0.72, 0.85)
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.2, 0.2, 0.22)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = "ORTHO"
cam.data.ortho_scale = 0.22
os.makedirs(spec["out_dir"], exist_ok=True)
for k in spec["keys"]:
    for kb in body.data.shape_keys.key_blocks:
        kb.value = 1.0 if kb.name == f"vrc.v_{k}" else 0.0
    for tag, d in (("front", (0, -1, 0)), ("side", (-1, -0.2, 0))):
        t = mathutils.Vector((0, -0.12, 1.52))
        dd = mathutils.Vector(d).normalized()
        cam.location = t + dd * 3
        cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = os.path.abspath(f"{spec['out_dir']}/viseme_{k}_{tag}.png")
        bpy.ops.render.render(write_still=True)
print("DONE")
