"""SINGLE BLENDER WRITER (diagnostic scene only): the constructed cuff prototype on the approved avatar, BESIDE the unmodified Meshy source shell for matched views.

    blender -b <cuff-construct.blend> --python lordz_cuff_proto_scene.py -- <spec.json>

spec: {"out": <blend>, "source_blend": <diag-fit.blend>, "source_object": "Cuff_Meshy_Fit_Left", "frame": {origin_mm, axis}, "cap_rim_station_mm": -31.3, "bench_offset_m": [x,y,z],
       "view_center_station_mm": -51.3, "palm_dir": [...], "radial_dir": [...], "worst": {...}}
Adds BENCH_MeshySource_Cuff_Left (a rigid copy of the fit-scene Meshy shell, clay, translated along the forearm axis to the prototype's cap rim station and then by the bench offset: the same shell the
earlier boards showed, raw and torn, shown here ONLY as the shape reference) and LABEL_BENCH_* text.  Removes the joined check object.  The prototype objects are not touched.
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
org = np.array(SPEC["frame"]["origin_mm"])
ax = np.array(SPEC["frame"]["axis"])
for o in list(bpy.data.objects):
    if o.name.endswith("_CHECK"):
        bpy.data.objects.remove(o, do_unlink=True)
with bpy.data.libraries.load(SPEC["source_blend"], link=False) as (a, b):
    b.objects = [n for n in a.objects if n == SPEC["source_object"]]
src = b.objects[0]
bpy.context.scene.collection.objects.link(src)
V0 = np.array([tuple(src.matrix_world @ v.co) for v in src.data.vertices]) * 1000.0
rim0 = float(((V0 - org) @ ax).max())
delta = (SPEC["cap_rim_station_mm"] - rim0) / 1000.0
src.name = "BENCH_MeshySource_Cuff_Left"
src.location = src.location + Vector(tuple(ax * delta)) + Vector(SPEC["bench_offset_m"])
src.modifiers.clear()
for vg in list(src.vertex_groups):
    src.vertex_groups.remove(vg)
mat = bpy.data.materials.get("diag_clay") or bpy.data.materials.new("diag_clay")
mat.use_nodes = True
mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.30, 0.52, 0.95, 1)
mat.diffuse_color = (0.30, 0.52, 0.95, 1)
src.data.materials.clear()
src.data.materials.append(mat)
src["af_role"] = "MESHY SOURCE SHELL, raw and unmodified - shape reference only, NOT the cuff"
cen = (org + ax * SPEC["view_center_station_mm"]) / 1000.0
off = Vector(SPEC["bench_offset_m"])
cu = bpy.data.curves.new("LABEL_BENCH_Meshy", "FONT")
cu.body = "MESHY SOURCE SHELL (raw, torn, no thickness) - shape reference only"
cu.size = 0.012
cu.align_x = "CENTER"
lab = bpy.data.objects.new("LABEL_BENCH_Meshy", cu)
lab.location = Vector(tuple(cen)) + off + Vector((0, 0, -0.10))
lab.rotation_euler = (math.radians(90), 0, 0)
lm = bpy.data.materials.new("LABEL_BENCH_m")
lm.use_nodes = True
lm.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (1, 1, 0.4, 1)
lm.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 1.0
cu.materials.append(lm)
bpy.context.scene.collection.objects.link(lab)
sc = bpy.context.scene
sc["wb_palm_normal"] = SPEC["palm_dir"]
sc["wb_radial"] = SPEC["radial_dir"]
sc["wb_side"] = "Left"
sc["proto_view"] = json.dumps({"center_m": [float(c) for c in cen], "bench_offset_m": list(SPEC["bench_offset_m"]), "worst": SPEC["worst"]})
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='lordz_cuff_proto_scene')
print("PROTO_SCENE_DONE", round(rim0, 2))
