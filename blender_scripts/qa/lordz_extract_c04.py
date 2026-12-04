"""READ-ONLY: dump candidate04's slot-0 body surface (world vertices, triangles, per-corner UVs) for the host-side correspondence.

    blender -b <candidate04 candidate.blend> --python blender_scripts/qa/lordz_extract_c04.py -- <out.npz>"""
import sys

import bpy
import numpy as np

o = bpy.data.objects["Beeruz_Body"]
me = o.data
me.calc_loop_triangles()
mw = o.matrix_world
V = np.array([tuple(mw @ v.co) for v in me.vertices])
sel = [t for t in me.loop_triangles if me.polygons[t.polygon_index].material_index == 0]
uvl = me.uv_layers.active.data
np.savez_compressed(sys.argv[sys.argv.index("--") + 1], c04_verts=V, c04_tris=np.array([tuple(t.vertices) for t in sel]), c04_uv=np.array([[tuple(uvl[l].uv) for l in t.loops] for t in sel]))
print("c04 arrays written")
