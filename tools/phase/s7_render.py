"""Lit, textured renders (Eevee) of the real candidate: body with albedo + tangent normal map, plus garment/jewelry pieces from npz with flat colour materials.  S2/S7/S9 evidence and store renders.
    blender -b --factory-startup --python tools/phase/s7_render.py -- spec.json
spec = {blend, albedo, normal, pieces:[{npz,color,metallic,rough,name}], views:[{name,target,dir,ortho_scale|lens,dist}], out_dir, tag, res, bg}"""
import json
import os
import sys

import bpy
import mathutils
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
KEEP = bool(spec.get("keep"))                                        # keep: render the assembled ship blend as it is (its own materials and garment mesh)
for o in bpy.data.objects:
    if o.type == "MESH" and o.name != body.name and not KEEP:
        o.hide_render = True                                         # eyes/teeth/tongue ride inside the sealed head; Track B paints the eyes on the body texture


def principled(name, color=None, metallic=0.0, rough=0.5, albedo=None, normal=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    pb = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    pb.inputs["Metallic"].default_value = metallic
    pb.inputs["Roughness"].default_value = rough
    if albedo:
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = bpy.data.images.load(albedo)
        tx.image.colorspace_settings.name = "sRGB"
        nt.links.new(tx.outputs["Color"], pb.inputs["Base Color"])
    else:
        pb.inputs["Base Color"].default_value = (*color, 1.0)
    if normal:
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = bpy.data.images.load(normal)
        tn.image.colorspace_settings.name = "Non-Color"
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.space = "TANGENT"
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], pb.inputs["Normal"])
    return m


if not KEEP:
    body.data.materials.clear()
    body.data.materials.append(principled("body", albedo=spec["albedo"], normal=spec.get("normal"), rough=0.6))
for pc in ([] if KEEP else spec.get("pieces", [])):
    z = np.load(pc["npz"])
    v, f = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    me = bpy.data.meshes.new(pc["name"])
    me.from_pydata(v.tolist(), [], f.tolist())
    me.update()
    ob = bpy.data.objects.new(pc["name"], me)
    bpy.context.scene.collection.objects.link(ob)
    for p in me.polygons:
        p.use_smooth = True
    me.materials.append(principled(pc["name"], color=pc["color"], metallic=pc.get("metallic", 0.0), rough=pc.get("rough", 0.5)))
sc = bpy.context.scene
sc.render.engine = "BLENDER_EEVEE_NEXT"
sc.render.resolution_x, sc.render.resolution_y = spec.get("res", [900, 1200])
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.use_nodes = True
bgc = spec.get("bg", [0.12, 0.12, 0.14])
sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (*bgc, 1)
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
for nm, loc, e in (("key", (-1.5, -2.5, 3.0), 3.0), ("fill", (2.5, -2.0, 1.5), 1.2), ("rim", (0, 2.5, 2.5), 2.0)):
    ld = bpy.data.lights.new(nm, "SUN")
    ld.energy = e
    lo = bpy.data.objects.new(nm, ld)
    lo.location = loc
    lo.rotation_euler = (mathutils.Vector((0, 0, 1.0)) - mathutils.Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(lo)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
os.makedirs(spec["out_dir"], exist_ok=True)
for v in spec["views"]:
    t = mathutils.Vector(v["target"])
    d = mathutils.Vector(v["dir"]).normalized()
    cam.location = t + d * v.get("dist", 3.0)
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    if v.get("ortho_scale"):
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = v["ortho_scale"]
    else:
        cam.data.type = "PERSP"
        cam.data.lens = v.get("lens", 70)
    sc.render.filepath = os.path.abspath(f"{spec['out_dir']}/{spec['tag']}_{v['name']}.png")
    bpy.ops.render.render(write_still=True)
print("RENDERED")
