"""SINGLE BLENDER WRITER (diagnostic scene only): the EXACT Meshy cuff, unmodified, moved RIGIDLY along the forearm axis to several distal-rim stations.

    blender -b <diag-fit.blend (approved body + armature + Cuff_Meshy_Fit_Left)> --python lordz_cuff_placement_choice.py -- <spec.json>

spec: {"out": <blend>, "frame": {origin_mm, axis}, "stations_mm": {"A": -67.0, ...}, "mode": "board" | "check", "letter": "A" (check mode: keep only that variant, named Cuff_Meshy_Fit_Left),
       "center_mm": [x,y,z], "palm_dir": [..], "radial_dir": [..], "variants_meta": {...}}

A rigid translation along the placement frame's axis only: no scaling, no rotation, no cut, no thickness, no ornament, no texture.  It exists to let a human see which distal-rim station reads as
'directly at the wrist' on the exact approved hand, because no measured landmark could establish it.  Every variant keeps the fit object's rigid <Side>LowerArm weights and Armature modifier.
The rejected prototype, negative-control and target bench objects of the source scene are removed from this NEW file.
"""
import json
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
    if o.name.startswith(("NEGCTRL_", "TARGET_", "LABEL_", "Cuff_Meshy_Fit_Right", "Garment_", "Trim_", "Ornament_")):
        bpy.data.objects.remove(o, do_unlink=True)
base = bpy.data.objects["Cuff_Meshy_Fit_Left"]
base.name = "_base_to_remove"                       # free the name for the variant (check mode names its variant Cuff_Meshy_Fit_Left)
V0 = np.array([tuple(base.matrix_world @ v.co) for v in base.data.vertices]) * 1000.0
rim0 = float(((V0 - org) @ ax).max())
made = {}
for letter, station in SPEC["stations_mm"].items():
    if SPEC["mode"] == "check" and letter != SPEC["letter"]:
        continue
    ob = base.copy()
    ob.data = base.data.copy()
    ob.name = "Cuff_Meshy_Fit_Left" if SPEC["mode"] == "check" else f"Cuff_Meshy_Fit_Left_{letter}"
    bpy.context.scene.collection.objects.link(ob)
    delta = (station - rim0) / 1000.0
    ob.location = ob.location + Vector(tuple(ax * delta))
    ob["af_choice_letter"] = letter
    ob["af_choice_rim_station_mm"] = float(station)
    made[letter] = ob.name
bpy.data.objects.remove(base, do_unlink=True)
if SPEC["mode"] == "board":
    sc = bpy.context.scene
    sc["wb_center_m"] = [c * 0.001 for c in SPEC["center_mm"]]
    sc["wb_palm_normal"] = SPEC["palm_dir"]
    sc["wb_radial"] = SPEC["radial_dir"]
    sc["wb_side"] = "Left"
    sc["choice_variants"] = json.dumps(SPEC["variants_meta"])
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='lordz_cuff_placement_choice')
print("CHOICE_DONE", json.dumps({"source_rim_station_mm": round(rim0, 2), "variants": made}))
