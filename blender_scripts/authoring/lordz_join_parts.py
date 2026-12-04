"""SINGLE BLENDER WRITER: join the separately built parts of one garment (the trousers: pelvis skirt + two legs) into ONE object, the gate's unit.

    blender -b <blend with the part objects> --python blender_scripts/authoring/lordz_join_parts.py -- <spec.json> <out.blend>

spec: {"name": "Garment_Trousers", "parts": ["Garment_Trousers_Skirt", "Garment_Trousers_LegL", "Garment_Trousers_LegR"]}
The parts stay separate shells inside the one mesh (no vertex is merged, moved or removed); the first part's mesh data is kept and renamed.  Every other object, the body, hands and armature are untouched."""
import json
import sys

import bpy
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
objs = [bpy.data.objects[n] for n in SPEC["parts"]]
n_before = sum(len(o.data.vertices) for o in objs)
bpy.ops.object.select_all(action="DESELECT")
for o in objs:
    o.select_set(True)
bpy.context.view_layer.objects.active = objs[0]
bpy.ops.object.join()
joined = bpy.context.view_layer.objects.active
joined.name = SPEC["name"]
joined.data.name = SPEC["name"] + "_mesh"
assert len(joined.data.vertices) == n_before, "join changed the vertex count"
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_join_parts')
print("PARTS JOINED", OUT, SPEC["name"], len(joined.data.vertices), len(joined.data.polygons))
