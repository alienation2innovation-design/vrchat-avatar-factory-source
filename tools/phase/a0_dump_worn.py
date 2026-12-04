"""supersedes: nothing (read-only instrument).  A0.3: dump the worn candidate's body (world positions) and its dense weight matrix + bone heads to an npz.
    blender -b --factory-startup --python tools/phase/a0_dump_worn.py -- spec.json   spec = {blend, body, armature, out_npz}"""
import json
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body, arm = bpy.data.objects[spec["body"]], bpy.data.objects[spec["armature"]]
names = [g.name for g in body.vertex_groups]
W = np.zeros((len(body.data.vertices), len(names)), np.float32)
for v in body.data.vertices:
    for g in v.groups:
        W[v.index, g.group] = g.weight
V = np.array([tuple(body.matrix_world @ v.co) for v in body.data.vertices])
bones = {b.name: np.array(arm.matrix_world @ b.head_local) for b in arm.data.bones}
np.savez(spec["out_npz"], V=V, W=W, names=np.array(names), bone_names=np.array(list(bones)), bone_heads=np.array(list(bones.values())))
print("DUMPED", V.shape, W.shape)
