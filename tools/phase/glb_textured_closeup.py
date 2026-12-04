"""Textured close-ups of the vault generation mesh in the registered (master) frame: master = Blender-imported frame + (0, 0.151, 0.9526).
blender -b --factory-startup --python tools/phase/glb_textured_closeup.py -- spec.json   spec = {glb, out, res, views: [{name, target, dir, ortho_scale}]}"""
import json
import sys

import bpy
import mathutils

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=spec["glb"])
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = spec.get("res", [900, 900])
sh = sc.display.shading
sh.light = "FLAT"
sh.color_type = "TEXTURE"
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.6, 0.6, 0.62)
# glb frame -> master frame (rotation about x by +90 deg maps y_up to z_up, then flip y): build the matrix explicitly
M = mathutils.Matrix(((1, 0, 0, 0), (0, 1, 0, 0.151), (0, 0, 1, 0.9526), (0, 0, 0, 1)))      # the glTF importer already converts y-up to z-up: Blender (x, y, z) = (gx, -gz, gy)
for ob in list(bpy.data.objects):
    if ob.parent is None:
        ob.matrix_world = M @ ob.matrix_world
bpy.context.view_layer.update()
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = "ORTHO"
for v in spec["views"]:
    t = mathutils.Vector(v["target"])
    d = mathutils.Vector(v["dir"]).normalized()
    cam.location = t + d * 3.0
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = v["ortho_scale"]
    sc.render.filepath = f"{spec['out']}/{v['name']}.png"
    bpy.ops.render.render(write_still=True)
print("RENDERED", [v["name"] for v in spec["views"]])
