"""v5i J4: garment bake path.  A garment shell (npz V/F) is UV-unwrapped, a HIGH-RES FOLD PASS is made from a copy (subdivision level 2 + a displacement of fine cloth folds, plus a 1 mm weave), and the tangent-space
NORMAL map (4096) is baked high -> low with Cycles (selected to active, cage extrusion 4 mm).  The low-poly object keeps its triangles, gets the map in a material, and is saved as .blend + .glb with a stage report.
    blender -b --factory-startup --python-exit-code 1 --python blender_scripts/authoring/garment_bake.py -- spec.json
    spec = {npz, name, out_blend, out_glb, out_normal, size (4096), fold_mm (1.2), seed, colour [r,g,b]}"""
import json
import sys

import bpy
import numpy as np
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
SIZE = int(SPEC.get("size", 4096))
bpy.ops.wm.read_factory_settings(use_empty=True)
z = np.load(SPEC["npz"])
V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(int)
me = bpy.data.meshes.new(SPEC["name"])
me.from_pydata(V.tolist(), [], F.tolist())
me.update()
low = bpy.data.objects.new(SPEC["name"], me)
anchor = bpy.data.objects.new("Body_Anchor", None)
sc = bpy.context.scene
sc.collection.objects.link(anchor)
sc.collection.objects.link(low)
low.parent = anchor
bpy.context.view_layer.objects.active = low
low.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.004)
bpy.ops.object.mode_set(mode="OBJECT")
# high-res fold pass
high = low.copy()
high.data = low.data.copy()
high.name = SPEC["name"] + "_high"
sc.collection.objects.link(high)
sub = high.modifiers.new("sub", "SUBSURF")
sub.levels = 2
sub.render_levels = 2
tex = bpy.data.textures.new("folds", "CLOUDS")
tex.noise_scale = float(SPEC.get("fold_scale_m", 0.035))
tex.noise_depth = 3
d1 = high.modifiers.new("folds", "DISPLACE")
d1.texture = tex
d1.strength = float(SPEC.get("fold_mm", 1.2)) / 1000.0
d1.mid_level = 0.5
tex2 = bpy.data.textures.new("weave", "MARBLE")
tex2.noise_scale = 0.004
d2 = high.modifiers.new("weave", "DISPLACE")
d2.texture = tex2
d2.strength = 0.0004
d2.mid_level = 0.5
bpy.context.view_layer.objects.active = high
bpy.ops.object.modifier_apply(modifier="sub")
bpy.ops.object.modifier_apply(modifier="folds")
bpy.ops.object.modifier_apply(modifier="weave")
n_high = len(high.data.polygons)
# bake target
img = bpy.data.images.new(SPEC["name"] + "_normal", SIZE, SIZE, float_buffer=False)
img.colorspace_settings.name = "Non-Color"
mat = bpy.data.materials.new(SPEC["name"] + "_mat")
mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
c = SPEC.get("colour", [0.1, 0.1, 0.12])
bsdf.inputs["Base Color"].default_value = (c[0], c[1], c[2], 1)
bsdf.inputs["Roughness"].default_value = 0.8
tn = nt.nodes.new("ShaderNodeTexImage")
tn.image = img
tn.select = True
nt.nodes.active = tn
nm = nt.nodes.new("ShaderNodeNormalMap")
nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
low.data.materials.append(mat)
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 1
sc.render.bake.use_selected_to_active = True
sc.render.bake.cage_extrusion = 0.004
sc.render.bake.max_ray_distance = 0.02
sc.render.bake.margin = 8
bpy.ops.object.select_all(action="DESELECT")
high.select_set(True)
low.select_set(True)
bpy.context.view_layer.objects.active = low
bpy.ops.object.bake(type="NORMAL")
img.filepath_raw = SPEC["out_normal"]
img.file_format = "PNG"
img.save()
bpy.ops.object.select_all(action="DESELECT")
bpy.data.objects.remove(high, do_unlink=True)
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out_blend"], compress=True)
_sr_stage_report.write_stage_report(_SRPath(SPEC["out_blend"]), stage="garment_bake", extra={"name": SPEC["name"], "triangles": len(F), "high_polygons": n_high, "normal_map": SPEC["out_normal"], "size": SIZE})
bpy.ops.export_scene.gltf(filepath=SPEC["out_glb"], export_format="GLB", use_selection=False)
print("GARMENT_BAKED", SPEC["name"], len(F), n_high)
