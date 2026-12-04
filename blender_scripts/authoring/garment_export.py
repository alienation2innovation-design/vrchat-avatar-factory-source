"""v5g Part 2: export one garment shell (npz V/F) as a UV'd object `<name>` parented to an empty `Body_Anchor`, .blend + .glb, with a stage report.
    blender -b --factory-startup --python blender_scripts/authoring/garment_export.py -- spec.json   spec = {npz, name, out, glb}"""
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
bpy.ops.wm.read_factory_settings(use_empty=True)
z = np.load(SPEC["npz"])
V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(int)
me = bpy.data.meshes.new(SPEC["name"])
me.from_pydata(V.tolist(), [], F.tolist())
me.update()
ob = bpy.data.objects.new(SPEC["name"], me)
anchor = bpy.data.objects.new("Body_Anchor", None)
bpy.context.scene.collection.objects.link(anchor)
bpy.context.scene.collection.objects.link(ob)
ob.parent = anchor
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.003)
bpy.ops.object.mode_set(mode="OBJECT")
uv = me.uv_layers.active
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"], compress=True)
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage="garment_export", extra={"name": SPEC["name"], "triangles": len(F)})
bpy.ops.export_scene.gltf(filepath=SPEC["glb"], export_format="GLB", use_selection=False)
print("GARMENT_EXPORTED", SPEC["name"], len(F), "uv" if uv else "no-uv")
