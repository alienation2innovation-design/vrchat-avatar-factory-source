"""S1a/S9 textured renders of the real candidate body with an albedo image (Workbench TEXTURE shading), headless:
    blender -b --factory-startup --python tools/phase/s1_swatch_render.py -- spec.json
spec = {blend, albedo, out_dir, tag, res:[w,h], views:[{name,target,dir,dist,ortho_scale}], hide:[object name prefixes]}"""
import json
import os
import sys

import bpy
import mathutils

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
m = bpy.data.materials.new("S1_albedo")
m.use_nodes = True
nt = m.node_tree
pb = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
tx = nt.nodes.new("ShaderNodeTexImage")
tx.image = bpy.data.images.load(spec["albedo"])
tx.image.colorspace_settings.name = "sRGB"
nt.links.new(tx.outputs["Color"], pb.inputs["Base Color"])
body.data.materials.clear()
body.data.materials.append(m)
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.render.resolution_x, sc.render.resolution_y = spec.get("res", [900, 1100])
sh = sc.display.shading
sh.light = "STUDIO"
sh.color_type = "TEXTURE"
sh.show_cavity = False
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.16, 0.16, 0.18)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.type = "ORTHO"
for o in bpy.data.objects:
    if o.type == "MESH" and any(o.name.startswith(p) for p in spec.get("hide", [])):
        o.hide_render = True
for v in spec["views"]:
    t = mathutils.Vector(v["target"])
    d = mathutils.Vector(v["dir"]).normalized()
    cam.location = t + d * v.get("dist", 3.0)
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.ortho_scale = v["ortho_scale"]
    sc.render.filepath = os.path.abspath(f'{spec["out_dir"]}/{spec["tag"]}_{v["name"]}.png')    # absolute: a relative path resolves against the blend file's drive root
    bpy.ops.render.render(write_still=True)
print("RENDERED")
