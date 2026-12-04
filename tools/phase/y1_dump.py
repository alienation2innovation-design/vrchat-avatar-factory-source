"""Y1 helper (Blender, read-only): dump the body mesh of a blend for host-side weight analysis and tests.

    blender -b --factory-startup --python tools/phase/y1_dump.py -- spec.json      spec = {blend, out_npz, [armature]}
npz: V (n,3 world), F (m,3), parts (names), part_mask (n,len(parts) bool), and, if the body already carries bone vertex groups, W (n,nb) + names (the bone vertex-group names).
Writes nothing but the npz.
"""
import json
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
me = body.data
V = np.array([tuple(body.matrix_world @ v.co) for v in me.vertices])
F = np.array([tuple(p.vertices) for p in me.polygons if len(p.vertices) == 3], dtype=np.int64)
vg = {g.index: g.name for g in body.vertex_groups}
parts = sorted({n[5:] for n in vg.values() if n.startswith("PART_")})
mask = np.zeros((len(V), len(parts)), bool)
bones = [n for n in vg.values() if not n.startswith("PART_")]
W = np.zeros((len(V), len(bones)))
for v in me.vertices:
    for g in v.groups:
        n = vg[g.group]
        if n.startswith("PART_"):
            if g.weight > 0.5:
                mask[v.index, parts.index(n[5:])] = True
        else:
            W[v.index, bones.index(n)] = g.weight
np.savez(spec["out_npz"], V=V, F=F, parts=np.array(parts), part_mask=mask, W=W, names=np.array(bones))
print("DUMPED", len(V), len(F), parts, len(bones), flush=True)
