"""S1 synthetic (Blender): a coloured high-poly sphere (textured with a flat orange base colour) baked onto a DECIMATED low-poly sphere through the same recipe as s1_albedo_bake (emission rewire, selected-to-active, cage +
ray, EXTEND margin) must reproduce the colour within tolerance with full UV coverage.   blender -b --factory-startup --python tools/phase/s1_synthetic_bake.py -- out.json"""
import json
import sys

import bpy
import numpy as np

out = sys.argv[sys.argv.index("--") + 1]
bpy.ops.wm.read_factory_settings(use_empty=True)
COLOR = (0.80, 0.30, 0.10)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=0.5)
hi = bpy.context.object
img_src = bpy.data.images.new("src", 64, 64)
px = np.tile(np.array([*COLOR, 1.0], np.float32), 64 * 64)
img_src.pixels.foreach_set(px)
m = bpy.data.materials.new("m")
m.use_nodes = True
nt = m.node_tree
tx = nt.nodes.new("ShaderNodeTexImage")
tx.image = img_src
em = nt.nodes.new("ShaderNodeEmission")
nt.links.new(tx.outputs["Color"], em.inputs["Color"])
nt.links.new(em.outputs["Emission"], nt.nodes["Material Output"].inputs["Surface"])
hi.data.materials.append(m)
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.5)
lo = bpy.context.object
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.02)
bpy.ops.object.mode_set(mode="OBJECT")
tm = bpy.data.materials.new("t")
tm.use_nodes = True
tn = tm.node_tree
tex = tn.nodes.new("ShaderNodeTexImage")
lo.data.materials.append(tm)
res = 256
img = bpy.data.images.new("bake", res, res, alpha=False)
img.generated_color = (0.5, 0.5, 0.5, 1)
tex.image = img
tn.nodes.active = tex
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 1
sc.view_settings.view_transform = "Standard"
for o in bpy.context.selected_objects:
    o.select_set(False)
hi.select_set(True)
lo.select_set(True)
bpy.context.view_layer.objects.active = lo
bpy.ops.object.bake(type="EMIT", use_selected_to_active=True, cage_extrusion=0.02, max_ray_distance=0.05, margin=8, margin_type="EXTEND", use_clear=True)
p = np.empty(res * res * 4, np.float32)
img.pixels.foreach_get(p)
p = p.reshape(res, res, 4)[..., :3]
# island texels: rasterise the low sphere's UV triangles coarsely by sampling the face centres
uv = lo.data.uv_layers.active.data
inside = np.zeros((res, res), bool)
for poly in lo.data.polygons:
    pts = np.array([uv[i].uv for i in poly.loop_indices])
    c = pts.mean(axis=0)
    inside[int(np.clip((c[1]) * res, 0, res - 1)), int(np.clip(c[0] * res, 0, res - 1))] = True
near = np.abs(p - np.array(COLOR)).max(axis=-1) < 0.02
json.dump({"color_in": COLOR, "mean_baked_color_of_matching_texels": p[near].mean(axis=0).tolist() if near.any() else None, "fraction_texels_within_0.02": float(near.mean()),
           "face_centre_texels_correct": float(near[inside].mean()), "hi_faces": len(hi.data.polygons), "lo_faces": len(lo.data.polygons)}, open(out, "w"))
print("DONE")
