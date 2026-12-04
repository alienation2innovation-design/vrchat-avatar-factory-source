"""READ-ONLY: dump the mesh of a delivered torso .blend to an npz so every gate and board is measured on the DELIVERED file, not on the plan that produced it.

    blender -b --factory-startup --python base_v1_torso_export.py -- <spec.json>     spec: {"blend": path, "out": npz}
"""
import json
import sys

import bpy
import numpy as np

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=SPEC["blend"])
obs = [o for o in bpy.data.objects if o.type == "MESH"]
assert len(obs) == 1, f"expected one mesh object, found {[o.name for o in obs]}"
ob = obs[0]
me = ob.data
M = np.array(ob.matrix_world)
V = np.array([(M @ np.append(np.array(v.co), 1.0))[:3] for v in me.vertices], np.float64)
F = np.array([i for p in me.polygons for i in p.vertices], np.int32)
FL = np.array([len(p.vertices) for p in me.polygons], np.int32)
np.savez(SPEC["out"], V=V, F=F, F_len=FL)
print("EXPORT_DONE", len(V), len(FL))
