"""S7 (Blender writer): put the decimated body into the candidate .blend (same object name, transform, UV layer, PART_* groups from the decimation's part mask), bake the TANGENT NORMAL map from the full-resolution
body (appended from the source blend) onto it at 4096 with the recipe's cage/ray tuning, and save a NEW versioned .blend.
    blender -b --factory-startup --python-exit-code 1 --python tools/phase/s7_apply.py -- spec.json
spec = {blend, lod_npz, out_blend, out_dir, resolution, cage_extrusion_m, max_ray_distance_m, margin_px}"""
import json
import os
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
os.makedirs(spec["out_dir"], exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
# the full-resolution body is the bake source: duplicate it first
high = body.copy()
high.data = body.data.copy()
high.name = "HIGH_source"
bpy.context.scene.collection.objects.link(high)
for g in list(high.vertex_groups):
    high.vertex_groups.remove(g)
z = np.load(spec["lod_npz"])
V, F = z["V"].astype(float), z["F"].astype(np.int64)
parts = [str(p) for p in z["parts"]]
pm = z["part_mask"]
me = body.data
me.clear_geometry()
me.from_pydata(V.tolist(), [], F.tolist())
me.update()
me.uv_layers.new(name="UVMap")
for p in me.polygons:
    p.use_smooth = True
# the old UV cannot ride a decimated mesh (a coarse triangle cannot carry a curved island map): re-unwrap (smart project: automatic island cuts), equalise island scale, pack
import math
bpy.ops.object.select_all(action="DESELECT")
body.select_set(True)
bpy.context.view_layer.objects.active = body
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.004, area_weight=0.5, correct_aspect=True, scale_to_bounds=False)
bpy.ops.uv.average_islands_scale()
bpy.ops.uv.pack_islands(margin=0.004, rotate=True)
bpy.ops.object.mode_set(mode="OBJECT")
for g in list(body.vertex_groups):
    body.vertex_groups.remove(g)
for pi, name in enumerate(parts):
    ids = np.flatnonzero(pm[:, pi])
    if len(ids):
        body.vertex_groups.new(name="PART_" + name).add([int(i) for i in ids], 1.0, "REPLACE")
print("PROGRESS lod applied", len(me.vertices), len(me.polygons), flush=True)
# normal bake high -> low
res = int(spec["resolution"])
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 1
sc.cycles.use_denoising = False
mat = bpy.data.materials.new("S7_normal_target")
mat.use_nodes = True
nt = mat.node_tree
tex = nt.nodes.new("ShaderNodeTexImage")
me.materials.clear()
me.materials.append(mat)
img = bpy.data.images.new("lod_normal", res, res, alpha=False)
img.generated_color = (0.5, 0.5, 1.0, 1)
img.colorspace_settings.name = "Non-Color"
tex.image = img
nt.nodes.active = tex
for o in bpy.context.selected_objects:
    o.select_set(False)
high.select_set(True)
body.select_set(True)
bpy.context.view_layer.objects.active = body
bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", use_selected_to_active=True, cage_extrusion=spec["cage_extrusion_m"], max_ray_distance=spec["max_ray_distance_m"], margin=spec["margin_px"], margin_type="EXTEND", use_clear=True)
img.filepath_raw, img.file_format = os.path.join(spec["out_dir"], "body-normal-lod.png"), "PNG"
img.save()
px = np.empty(res * res * 4, np.float32)
img.pixels.foreach_get(px)
px = px.reshape(res, res, 4)
bad = float(((px[..., 2] < 0.5)).mean())
bpy.data.objects.remove(high)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump({"faces": len(me.polygons), "vertices": len(me.vertices), "normal_texels_with_z_below_half_fraction": bad, "resolution": res, "cage_extrusion_m": spec["cage_extrusion_m"], "max_ray_distance_m": spec["max_ray_distance_m"]}, open(os.path.join(spec["out_dir"], "lod-apply.json"), "w"), indent=1)
print("LOD DONE", flush=True)
