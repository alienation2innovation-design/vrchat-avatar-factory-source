"""S7: dump the body (positions, triangle corners, per-corner UV, per-vertex part set) of a candidate .blend to an npz for host-side decimation.
    blender -b --factory-startup --python tools/phase/s7_dump.py -- spec.json      spec = {blend, out_npz}"""
import json
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
me = body.data
me.calc_loop_triangles()
n = len(me.vertices)
co = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", co)
tri = np.empty(len(me.loop_triangles) * 3, np.int32)
me.loop_triangles.foreach_get("vertices", tri)
tl = np.empty(len(me.loop_triangles) * 3, np.int32)
me.loop_triangles.foreach_get("loops", tl)
uv = np.empty(len(me.loops) * 2, np.float32)
me.uv_layers.active.data.foreach_get("uv", uv)
uv = uv.reshape(-1, 2)
vgn = {g.index: g.name for g in body.vertex_groups}
parts = sorted({g.name[5:] for g in body.vertex_groups if g.name.startswith("PART_")})
pm = np.zeros((n, len(parts)), bool)
for v in me.vertices:
    for g in v.groups:
        nm = vgn[g.group]
        if nm.startswith("PART_") and g.weight > 0.5:
            pm[v.index, parts.index(nm[5:])] = True
np.savez(spec["out_npz"], V=co.reshape(-1, 3), F=tri.reshape(-1, 3), FUV=uv[tl].reshape(-1, 3, 2), parts=np.array(parts), part_mask=pm, matrix_world=np.array(body.matrix_world))
print("DUMPED", n, len(me.loop_triangles), parts)
