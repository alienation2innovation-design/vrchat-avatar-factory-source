"""READ-ONLY extraction of named garment objects for the host-side texture bake: world vertices, triangles, per-corner UVs and area-weighted vertex normals.

    blender -b <candidate.blend> --python blender_scripts/qa/lordz_garment_extract.py -- <out.npz> <obj1,obj2,...>

Arrays per object: `<name>__verts` (n,3), `<name>__tris` (m,3), `<name>__uv` (m,3,2; Blender V-up), `<name>__normals` (n,3).  Nothing is saved except the npz."""
import sys

import bpy
import numpy as np

OUT = sys.argv[sys.argv.index("--") + 1]
NAMES = sys.argv[sys.argv.index("--") + 2].split(",")
data = {}
for n in NAMES:
    o = bpy.data.objects[n]
    me = o.data
    me.calc_loop_triangles()
    mw = o.matrix_world
    V = np.array([tuple(mw @ v.co) for v in me.vertices])
    T = np.array([tuple(t.vertices) for t in me.loop_triangles])
    uvl = me.uv_layers.active.data
    UV = np.array([[tuple(uvl[l].uv) for l in t.loops] for t in me.loop_triangles])
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    data[n + "__verts"], data[n + "__tris"], data[n + "__uv"], data[n + "__normals"] = V, T, UV, N
np.savez_compressed(OUT, **data)
print("garment arrays written", OUT, {k: v.shape for k, v in data.items()})
