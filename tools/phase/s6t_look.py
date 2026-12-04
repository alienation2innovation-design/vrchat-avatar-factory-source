"""Read-only Blender look render of a baked garment: the body (grey), the garment with its albedo AND tangent normal map on a principled cloth shader (Cycles CPU).  Writes images only.

    blender -b --factory-startup --python tools/phase/s6t_look.py -- spec.json
spec = {"out": dir, "res": [w, h], "samples": 48, "body": npz, "pieces": [{"npz", "albedo", "normal"} | {"npz", "color": [r, g, b]} (a piece without an albedo is drawn in one colour)], "views": [{"name", "target", "dir", "dist", "ortho_scale"}]}
"""
import json
import sys

import bpy
import mathutils
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = int(spec.get("samples", 48))
sc.render.resolution_x, sc.render.resolution_y = spec.get("res", [1000, 1100])
sc.view_settings.view_transform = "Standard"
sc.world = bpy.data.worlds.new("w")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.55, 0.58, 1)
sc.world.node_tree.nodes["Background"].inputs[1].default_value = 1.0


def mesh(name, V, F, UV=None):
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
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def principled(name, color=None, albedo=None, normal=None, rough=0.55):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    if color:
        bsdf.inputs["Base Color"].default_value = (*color, 1)
    if albedo:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(albedo)
        nt.links.new(t.outputs["Color"], bsdf.inputs["Base Color"])
    if normal:
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(normal)
        t.image.colorspace_settings.name = "Non-Color"
        n = nt.nodes.new("ShaderNodeNormalMap")
        n.space = "TANGENT"
        nt.links.new(t.outputs["Color"], n.inputs["Color"])
        nt.links.new(n.outputs["Normal"], bsdf.inputs["Normal"])
    return m


MODE = spec.get("mode", "production")                                           # AC-2.5 / L-78: production boards need the candidate's body blend with its full material stack; anything else is a labelled diagnostic
if MODE == "production":
    _why = []
    if not spec.get("body_blend"):
        _why.append("no body_blend (a flat-clay NPZ body misrepresents a normal-mapped LOD)")
    for _i, _pc in enumerate(spec["pieces"]):
        if not (_pc.get("albedo") and _pc.get("normal")):
            _why.append("piece %d has no baked albedo and normal" % _i)
    if _why:
        raise SystemExit("production render REFUSED (L-78): " + "; ".join(_why) + "  [use mode=diagnostic for a labelled flat-clay board]")
if spec.get("body_blend"):                                                       # the candidate's own body with its full material stack (albedo + baked normal): a bare-geometry render of a normal-mapped LOD misrepresents it
    with bpy.data.libraries.load(spec["body_blend"], link=False) as (src, dst):
        dst.objects = [spec.get("body_object", "Lord_Z_Base_Body")]
    body = dst.objects[0]
    sc.collection.objects.link(body)
    for md in list(body.modifiers):
        body.modifiers.remove(md)
    _texs = sorted({n.image.filepath_from_user() for m_ in body.data.materials if m_ and m_.use_nodes for n in m_.node_tree.nodes if n.type == "TEX_IMAGE" and n.image})
    if MODE == "production" and (len(_texs) < 2 or not all(__import__("os").path.isfile(t) for t in _texs)):
        raise SystemExit("production render REFUSED (L-78): the body's material has %d image texture(s) on disk (albedo and normal are both required): %s" % (len(_texs), _texs))
    json.dump(_texs, open(spec["out"] + "/body_textures.json", "w"))
    for p in body.data.polygons:
        p.use_smooth = True
else:
    b = np.load(spec["body"])
    body = mesh("body", b["V"], b["F"])
    body.data.materials.append(principled("skin", color=(0.46, 0.42, 0.62), rough=0.5))
for k, pc in enumerate(spec["pieces"]):
    z = np.load(pc["npz"])
    textured = bool(pc.get("albedo"))
    ob = mesh("piece%d" % k, z["V"], z["F"], z["UV"] if textured else None)
    ob.data.materials.append(principled("cloth%d" % k, albedo=pc.get("albedo"), normal=pc.get("normal"), color=None if textured else tuple(pc.get("color", (0.25, 0.45, 0.3))), rough=0.6))
if spec.get("hide_body"):                                                          # f3: garment-only views (optional spec key; the body stays in the scene for lighting but is not drawn)
    body.hide_render = True
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.0
sun.rotation_euler = (0.9, 0.2, 0.6)
sc.collection.objects.link(sun)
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
    sun.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    sc.render.filepath = "%s/%s%s" % (spec["out"], v["name"], ".DIAGNOSTIC.png" if MODE != "production" else ".png")
    bpy.ops.render.render(write_still=True)
