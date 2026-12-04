"""STOP S2.4 (Blender): unwrap the retopologised garment and bake the SOURCE's albedo and tangent normal onto it (the master's own texture is the garment's texture: its leaf print, gold trim and engraving are not repainted).

    blender -b --factory-startup --python tools/phase/s2_bake.py -- spec.json
spec = {"hi": <piece>.source.npz (V, F, UV: the master submesh), "lo": <piece>.prefit.npz (V, F: the retopologised surface BEFORE the body fit, so the rays reach the source), "albedo": master albedo png,
        "out_dir": dir, "piece": str, "res": 2048, "cage": 0.02, "ray": 0.06}
writes <out_dir>/<piece>_albedo.png, <piece>_normal.png, <piece>.loopuv.npz (per-loop UV of the low mesh in polygon order) and <piece>.bake.json (hit evidence).
"""
import json
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 4
piece, res = spec["piece"], int(spec.get("res", 2048))


def mesh_obj(name, V, F, UV=None):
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


h = np.load(spec["hi"])
hi = mesh_obj("hi", h["V"], h["F"], h["UV"])
l = np.load(spec["lo"])
lo = mesh_obj("lo", l["V"], l["F"])

# source material: the master albedo emitted (flat, unlit) so the bake returns the texture colour
img = bpy.data.images.load(spec["albedo"])
m = bpy.data.materials.new("src")
m.use_nodes = True
nt = m.node_tree
for n in list(nt.nodes):
    nt.nodes.remove(n)
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = img
em = nt.nodes.new("ShaderNodeEmission")
out = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(tex.outputs["Color"], em.inputs["Color"])
nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
hi.data.materials.append(m)

# unwrap the low mesh
bpy.context.view_layer.objects.active = lo
lo.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=float(spec.get("angle_limit", 1.15)), island_margin=0.004, area_weight=0.6)
bpy.ops.uv.pack_islands(margin=0.004)
bpy.ops.object.mode_set(mode="OBJECT")

lm = bpy.data.materials.new("dst")
lm.use_nodes = True
lo.data.materials.append(lm)


def target(name, color_space):
    im = bpy.data.images.new("%s_%s" % (piece, name), res, res, alpha=False)
    im.colorspace_settings.name = color_space
    n = lm.node_tree.nodes.new("ShaderNodeTexImage")
    n.image = im
    lm.node_tree.nodes.active = n
    return im


report = {}
for kind, bake_type, cs, extra in (("albedo", "EMIT", "sRGB", {}), ("normal", "NORMAL", "Non-Color", {"normal_space": "TANGENT"})):
    im = target(kind, cs)
    for ob in bpy.context.selected_objects:
        ob.select_set(False)
    hi.select_set(True)
    lo.select_set(True)
    bpy.context.view_layer.objects.active = lo
    bpy.ops.object.bake(type=bake_type, use_selected_to_active=True, cage_extrusion=float(spec.get("cage", 0.02)), max_ray_distance=float(spec.get("ray", 0.06)), margin=8, margin_type="EXTEND",
                        use_clear=True, **extra)
    path = "%s/%s_%s.png" % (spec["out_dir"], piece, kind)
    if kind == "normal":
        # a ray that lands on another layer (the flap, the far wall of a fold) returns a wildly tilted normal; real cloth relief tilts a few tens of degrees.  Texels tilted beyond `max_tilt_deg` are set flat.
        full = np.asarray(im.pixels[:], dtype=np.float32).reshape(res, res, 4)
        v = full[..., :3] * 2.0 - 1.0
        tilt = np.degrees(np.arccos(np.clip(v[..., 2] / np.maximum(np.linalg.norm(v, axis=2), 1e-6), -1, 1)))
        bad = tilt > float(spec.get("max_tilt_deg", 50.0))
        full[bad, 0], full[bad, 1], full[bad, 2] = 0.5, 0.5, 1.0
        im.pixels[:] = full.reshape(-1).tolist()
        clamped = float(bad.mean())
    im.filepath_raw = path
    im.file_format = "PNG"
    im.save()
    px = np.asarray(im.pixels[:], dtype=np.float32).reshape(res, res, 4)[..., :3]
    report[kind] = {"path": path, "mean_rgb": px.reshape(-1, 3).mean(0).round(4).tolist(), "nonblack_share": float((px.max(axis=2) > 0.02).mean())}
    if kind == "normal":
        report[kind]["tilt_clamped_share"] = clamped

uvl = lo.data.uv_layers["UVMap"]
luv = np.empty(len(lo.data.loops) * 2, np.float32)
uvl.data.foreach_get("uv", luv)
np.savez("%s/%s.loopuv.npz" % (spec["out_dir"], piece), loop_uv=luv.reshape(-1, 2), loops_per_poly=np.array([p.loop_total for p in lo.data.polygons], np.int32))
json.dump(report, open("%s/%s.bake.json" % (spec["out_dir"], piece), "w"), indent=1)
