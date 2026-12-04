"""Read-only dump of a merged garment mesh for host-side piece work: rest vertices, faces, skin weights, per-vertex material, every Corr_ key's displacement, and the vertices each Toggle_*_off key moves.

    blender -b --python tools/phase/garment_dump.py -- <blend> <object> <out.npz>
Writes nothing but the npz.  Piece ownership is read from the toggle keys (a piece is what its own key moves), never from vertex numbers."""
import sys

import bpy
import numpy as np

blend, obj, out = sys.argv[sys.argv.index("--") + 1:][:3]
bpy.ops.wm.open_mainfile(filepath=blend)
ob = bpy.data.objects[obj]
me = ob.data
n = len(me.vertices)
names = [vg.name for vg in ob.vertex_groups]
W = np.zeros((n, len(names)), np.float32)
for v in me.vertices:
    for g in v.groups:
        W[v.index, g.group] = g.weight
V = np.empty(n * 3, np.float32); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3)
F = np.array([p.vertices for p in me.polygons], np.int32)
mat = np.full(n, -1, np.int32)
for p in me.polygons:
    for v in p.vertices:
        mat[v] = p.material_index
kb = me.shape_keys.key_blocks
basis = np.array([p.co[:] for p in kb[0].data], np.float32)
pack = {"V": V, "F": F, "W": W, "bone_names": np.array(names), "mat": mat, "mat_names": np.array([m.name if m else "" for m in me.materials])}
for b in kb[1:]:
    d = np.array([p.co[:] for p in b.data], np.float32) - basis
    if b.name.startswith("Corr_"):
        pack["corr:" + b.name] = d
    elif b.name.startswith("Toggle_"):
        pack["own:" + b.name] = np.linalg.norm(d, axis=1) > 1e-7
np.savez(out, **pack)
print("DUMP OK", n, len(F), len(names), [k for k in pack if k.startswith(("corr:", "own:"))])
