"""Read-only comparison of the approved hand/wrist candidate (e98e90a6) against the assembled geometry base (b328e382): for every arm-skin vertex (material slots 2 and 5 of Beeruz_Body) of the file opened,
the distance to the closest surface point of the same slots of the file passed as argument, grouped by dominant bone class and side.

    blender -b <e98e90a6 rigged.blend> --python blender_scripts/qa/lordz_hand_compare.py -- <b328e382 rigged.blend> <out.json>

Nothing is saved.  Classes: `digits` (Thumb/Index/Middle/Ring/Little bones), `hand` (palm/hand bone), `lowerarm`, `upperarm`, `other`."""
import json
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

OTHER = sys.argv[sys.argv.index("--") + 1]
OUT = sys.argv[sys.argv.index("--") + 2]
SLOTS = (2, 5)


def arm_mesh(o):
    me = o.data
    me.calc_loop_triangles()
    keep = [t for t in me.loop_triangles if me.polygons[t.polygon_index].material_index in SLOTS]
    verts = [o.matrix_world @ v.co for v in me.vertices]
    return me, verts, [tuple(t.vertices) for t in keep], {v for p in me.polygons if p.material_index in SLOTS for v in p.vertices}


def klass(o, v):
    gs = sorted(v.groups, key=lambda g: -g.weight)
    if not gs:
        return "other"
    n = o.vertex_groups[gs[0].group].name
    if any(k in n for k in ("Thumb", "Index", "Middle", "Ring", "Little")):
        return "digits"
    if n.endswith("Hand"):
        return "hand"
    if "LowerArm" in n or "Elbow" in n:
        return "lowerarm"
    if "UpperArm" in n or "Shoulder" in n:
        return "upperarm"
    return "other"


a = bpy.data.objects["Beeruz_Body"]
with bpy.data.libraries.load(OTHER, link=False) as (src, dst):
    dst.objects = ["Beeruz_Body"]
b = dst.objects[0]
assert b is not a
ma, va, ta, sa = arm_mesh(a)
mb, vb, tb, sb = arm_mesh(b)
bvh_b = BVHTree.FromPolygons(vb, tb)
bvh_a = BVHTree.FromPolygons(va, ta)
res = {"faces_in_this_file": sum(1 for p in ma.polygons if p.material_index in SLOTS), "faces_in_other_file": sum(1 for p in mb.polygons if p.material_index in SLOTS), "classes": {}}
for direction, verts_o, ids, mesh, obj, bvh in (("this_to_other", va, sa, ma, a, bvh_b), ("other_to_this", vb, sb, mb, b, bvh_a)):
    buckets = {}
    for vi in ids:
        p = verts_o[vi]
        side = "Left" if mesh.vertices[vi].co.x > 0 else "Right"
        key = f"{side}:{klass(obj, mesh.vertices[vi])}"
        loc, nor, idx, dist = bvh.find_nearest(p)
        buckets.setdefault(key, []).append(dist if dist is not None else 9.0)
    res["classes"][direction] = {k: {"n": len(v), "p50_mm": float(np.percentile(v, 50)) * 1000, "p99_mm": float(np.percentile(v, 99)) * 1000, "max_mm": float(np.max(v)) * 1000, "frac_over_0.1mm": float((np.array(v) > 1e-4).mean())}
                                 for k, v in sorted(buckets.items())}
open(OUT, "w").write(json.dumps(res, indent=1))
print("hand compare written", OUT)
