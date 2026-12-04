"""Blender (read-only): the approved Meshy source's own arm points against ONE intermediate blend's body surface, so every step of a lineage is measured with the same yardstick.  Never saves.

    blender -b <blend> --python tools/phase/source_arm_chain_distance.py -- <source.glb> <out.json> [body object name | auto]

The yardstick is fixed by the source alone: source vertices more than 0.20 m from the source's own centre line (x) and above 0.60 m of its height, in lateral bands (0.20-0.30 shoulder, 0.30-0.45 upper arm,
0.45-0.58 forearm and wrist, beyond 0.58 hand; bands, not anatomy).  Registration: uniform scale of the source to the blend's body height, floor and x/y centre matched, then a rigid translation fitted on the
source's chest and abdomen (|x| < 0.12 m, 1.00-1.45 m) against the body surface; its residual is reported as the floor.  Armatures in REST.  Distances: source point -> nearest body surface, mm."""
import json
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

argv = sys.argv[sys.argv.index("--") + 1:]
GLB, OUT = argv[0], Path(argv[1]); BODY = argv[2] if len(argv) > 2 else "auto"
for a in bpy.data.objects:
    if a.type == "ARMATURE":
        a.data.pose_position = "REST"
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
dg = bpy.context.evaluated_depsgraph_get()


def world_verts(o):
    e = o.evaluated_get(dg); m = e.to_mesh(); vs = [o.matrix_world @ v.co for v in m.vertices]; e.to_mesh_clear(); return vs


body = bpy.data.objects[BODY] if BODY != "auto" else max(meshes, key=lambda o: len(o.data.vertices))
bv = world_verts(body)
blo = Vector([min(v[i] for v in bv) for i in range(3)]); bhi = Vector([max(v[i] for v in bv) for i in range(3)])
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=GLB)
src = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
dg = bpy.context.evaluated_depsgraph_get()
sv = [v for o in src for v in world_verts(o)]
slo = Vector([min(v[i] for v in sv) for i in range(3)]); shi = Vector([max(v[i] for v in sv) for i in range(3)])
k = (bhi.z - blo.z) / (shi.z - slo.z)
sc = Vector(((slo.x + shi.x) / 2, (slo.y + shi.y) / 2, slo.z)); bc = Vector(((blo.x + bhi.x) / 2, (blo.y + bhi.y) / 2, blo.z))
P = [(v - sc) * k + bc for v in sv]                                      # source points in the blend's frame
bm = bmesh.new(); me = body.evaluated_get(dg).to_mesh(); bm.from_mesh(me); bm.transform(body.matrix_world); body.evaluated_get(dg).to_mesh_clear()
tree = BVHTree.FromBMesh(bm)
H = bhi.z - blo.z
rel = [((p.x - bc.x) / k, (p.z - blo.z) / k) for p in P]                 # source-native lateral offset and height, metres
torso = [p for p, (x, z) in zip(P, rel) if abs(x) < 0.12 and 1.00 <= z + 0.0 <= 1.45]
shift = Vector((0, 0, 0))
for _ in range(15):
    acc, n = Vector((0, 0, 0)), 0
    for p in torso[::2]:
        h = tree.find_nearest(p + shift)
        if h[0] is not None and h[3] < 0.05:
            acc += h[0] - (p + shift); n += 1
    if n:
        shift += acc / n
tres = sorted(tree.find_nearest(p + shift)[3] * 1000 for p in torso)
bands = {"shoulder |x| 0.20-0.30": (0.20, 0.30), "upper arm |x| 0.30-0.45": (0.30, 0.45), "forearm+wrist |x| 0.45-0.58": (0.45, 0.58), "hand |x| > 0.58": (0.58, 9.0)}
out = {"blend": bpy.data.filepath, "body": body.name, "body_vertices": len(bv), "source_scale": k, "torso_shift_m": list(shift),
       "torso_points": len(torso), "torso_residual_median_mm": tres[len(tres) // 2] if tres else None, "torso_residual_p90_mm": tres[int(0.9 * (len(tres) - 1))] if tres else None, "bands": {}}
for name, (a, b) in bands.items():
    for side, sgn in (("Left", 1), ("Right", -1)):           # the avatar's left is +x when it faces -y
        ds = sorted(tree.find_nearest(p + shift)[3] * 1000 for p, (x, z) in zip(P, rel) if a <= sgn * x < b and z > 0.60)
        out["bands"]["%s %s" % (side, name)] = {"points": len(ds), "median_mm": ds[len(ds) // 2], "p90_mm": ds[int(0.9 * (len(ds) - 1))], "max_mm": ds[-1]} if ds else None
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
print("CHAIN", json.dumps(out))
