"""STOP S2 preview (read-only Blender viewer): the body (grey) plus textured garment npz pieces, several cameras.  Writes only images.

    blender -b --factory-startup --python tools/phase/s2_preview.py -- spec.json
spec = {"out": dir, "res": [w, h], "body": npz, "albedo": png, "pieces": [npz...], "views": [{"name", "target", "dir", "dist", "ortho_scale"}], "wire": false}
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
sc.render.resolution_x, sc.render.resolution_y = spec.get("res", [900, 1300])
sh = sc.display.shading
sh.light = "STUDIO"
sh.color_type = "TEXTURE"
sh.show_cavity = False
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.color = (0.36, 0.36, 0.38)


def add(name, V, F, UV=None, color=None, image=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(V, float).tolist(), [], np.asarray(F).reshape(-1, 3).tolist())
    me.update()
    if UV is not None:
        uvl = me.uv_layers.new(name="UVMap")
        vi = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", vi)
        uvl.data.foreach_set("uv", np.asarray(UV, np.float32)[vi].reshape(-1))
    for p in me.polygons:
        p.use_smooth = True
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    if image is not None:
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = image
        nt.links.new(tn.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    mat.diffuse_color = (*(color or (0.6, 0.6, 0.6)), 1.0)
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


b = np.load(spec["body"])
add("body", b["V"], b["F"], color=(0.62, 0.55, 0.75))
for k, pc in enumerate(spec["pieces"]):
    pth, alb = (pc["npz"], pc.get("albedo")) if isinstance(pc, dict) else (pc, spec.get("albedo"))
    img = bpy.data.images.load(alb) if alb else None
    z = np.load(pth)
    add("piece%d" % k, z["V"], z["F"], UV=z["UV"] if "UV" in z.files else None, color=(0.3, 0.6, 0.3), image=img)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
for v in spec["views"]:
    tgt = mathutils.Vector(v["target"])
    d = mathutils.Vector(v["dir"]).normalized()
    cam.location = tgt + d * v.get("dist", 6.0)
    cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
    if v.get("ortho_scale"):
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = v["ortho_scale"]
    sc.render.filepath = "%s/%s.png" % (spec["out"], v["name"])
    bpy.ops.render.render(write_still=True)
