"""SINGLE BLENDER WRITER (review copy only): add the review tour (scene property mvreview) to the registered Meshy review scene.

    blender -b <meshy_mv1_registered_review.blend> --python mv_scene.py -- <spec.json>
spec: {"out": <new blend>, "identity": {...}, "items": [...]}.  The imported mesh and its textures are untouched; the vaulted GLB is never written.
"""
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
bpy.context.scene["mvreview"] = json.dumps({"identity": SPEC["identity"], "items": SPEC["items"]})
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"], compress=True)
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='mv_scene')
print("MV_SCENE_DONE")
