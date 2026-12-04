"""READ-ONLY (npz -> npz): collapse-decimate an extracted source-skin region.   blender -b --factory-startup --python base_v1_decimate.py -- <spec.json>

spec: {"in_npz": V,F[,lock] , "out": out npz path, "ratio": r}.   `lock` (bool per vertex) are the SURVIVING vertices of the simplified feature polyline (the region's rim): they get vertex-group weight 0 so the collapse leaves them
alone (seq 51: lock only what survives the polyline simplification, never a dense feature set).  Every other vertex is weight 1.  The result is triangulated and written with the surviving original vertex positions only
(Blender's collapse places new vertices on quadric-optimal positions, so the host re-pins them to the source afterwards).
"""
import json
import sys

import bpy
import numpy as np

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
z = np.load(SPEC["in_npz"])
V, F = z["V"].astype(float), z["F"].reshape(-1, 3)
lock = z["lock"].astype(bool) if "lock" in z.files else np.zeros(len(V), bool)
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new("region")
me.from_pydata([tuple(v) for v in V], [], [tuple(int(i) for i in f) for f in F])
me.update()
ob = bpy.data.objects.new("region", me)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
vg = ob.vertex_groups.new(name="free")
vg.add([int(i) for i in np.where(~lock)[0]], 1.0, "REPLACE")
vg.add([int(i) for i in np.where(lock)[0]], 0.0, "REPLACE")
m = ob.modifiers.new("dec", "DECIMATE")
m.decimate_type = "COLLAPSE"
m.ratio = float(SPEC["ratio"])
m.use_collapse_triangulate = True
m.vertex_group = "free"
m.vertex_group_factor = 1.0
dg = bpy.context.evaluated_depsgraph_get()
ev = ob.evaluated_get(dg)
em = ev.to_mesh()
Vo = np.array([tuple(v.co) for v in em.vertices], np.float64)
Fo = np.array([tuple(p.vertices) for p in em.polygons if len(p.vertices) == 3], np.int32)
np.savez(SPEC["out"], V=Vo, F=Fo.ravel())
print("DECIMATE_DONE", len(F), "->", len(Fo), "tris;", len(V), "->", len(Vo), "verts")
