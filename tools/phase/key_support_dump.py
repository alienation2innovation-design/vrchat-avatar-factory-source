"""Blender (read-only): for a garment object, write the rest positions of its vertices and, for each named shape key, the mask of vertices that key moves from the Basis (any float32 difference).  The input of tools/phase/corrective_fit.py.

    blender -b blend --python tools/phase/key_support_dump.py -- spec.json
spec = {object (Lord_Z_Garments), keys [names], out (npz)}"""
import json
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
ob = bpy.data.objects[spec["object"]]
KB = ob.data.shape_keys.key_blocks
B = np.array([q.co[:] for q in KB[0].data], np.float32)
me = ob.data
me.calc_loop_triangles()
tv = np.array([t.vertices[:] for t in me.loop_triangles], np.int64).reshape(-1, 3)
tm = np.array([t.material_index for t in me.loop_triangles], np.int64)
out = {"rest_blender": B.astype(np.float64), "tri_verts": tv, "tri_mat": tm}
for k in spec["keys"]:
    K = np.array([q.co[:] for q in KB[k].data], np.float32)
    out["mask_" + k] = (K != B).any(axis=1)
np.savez(spec["out"], **out)
print("KEY SUPPORT OK", {k: int(v.sum()) for k, v in out.items() if k.startswith("mask_")})
