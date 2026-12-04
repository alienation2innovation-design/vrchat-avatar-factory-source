"""R-D2 writer: author the UpperArm bone rolls so Unity's humanoid reconstruction agrees with the authored axes (new versioned .blend; the source is never touched).

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/arm_roll_author.py -- spec.json
    spec = {blend, out_blend, roll_deg: {"Left": x, "Right": y}, children_follow: bool, report}

A bone roll turns the bone's frame about its own long axis.  The rest pose, the heads/tails and the vertex groups do not change, so the skin and its weights are untouched (verified below by comparing
the evaluated mesh before and after).  With `children_follow` the LowerArm/Hand rolls turn by the same amount so their world frames do not change relative to the UpperArm.
Measured need (docs/r14/evidence/ship-r5/arm-divergence): +18.7 / -17.1 deg about the lateral axis zeroes the Unity roundtrip rotation on ship-r5.
"""
import json
import math
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
arm = bpy.data.objects["Armature"]
body = bpy.data.objects["Lord_Z_Base_Body"]


def verts():
    dg = bpy.context.evaluated_depsgraph_get()
    me = body.evaluated_get(dg).to_mesh()
    co = np.array([tuple(body.matrix_world @ v.co) for v in me.vertices])
    body.evaluated_get(dg).to_mesh_clear()
    return co


before = verts()
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.data.edit_bones
rep = {"blend": spec["blend"], "roll_deg": spec["roll_deg"], "children_follow": bool(spec.get("children_follow")), "bones": {}}
for side, deg in spec["roll_deg"].items():
    names = [side + "UpperArm"] + ([side + "LowerArm", side + "Hand"] if spec.get("children_follow") else [])
    for n in names:
        old = eb[n].roll
        eb[n].roll = old + math.radians(deg)
        rep["bones"][n] = {"roll_before_deg": math.degrees(old), "roll_after_deg": math.degrees(eb[n].roll)}
bpy.ops.object.mode_set(mode="OBJECT")
after = verts()
rep["max_vertex_shift_mm"] = float(np.abs(after - before).max() * 1000)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("ROLL_AUTHORED", json.dumps(rep)[:400], flush=True)
