"""READ-ONLY: does the cuff clear the upper arm / body with the elbow bent (nothing is saved).

    blender -b <blend with Beeruz_Body, Beeruz_Armature and the cuff object> --python lordz_cuff_elbow_check.py -- <spec.json>

spec: {"cuff_object": "Garment_Cuff_Left_CHECK", "side": "Left", "angles": [30, 60, 90, 120], "out": <json>}
For each elbow angle the LowerArm is rotated about the flexion axis (perpendicular to the upper-arm / lower-arm plane, signed so the wrist moves toward the shoulder), the depsgraph is evaluated
and the cuff is tested against every body triangle NOT weighted mostly to the forearm/hand (upper arm, torso, shoulder): exact BVH overlap pairs plus the closest approach in mm.  Elbow flexion
is a pose of the SKELETON, never a limit of the cuff: any overlap found is reported, not hidden.
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
SIDE = SPEC["side"]
arm = bpy.data.objects["Beeruz_Armature"]
body = bpy.data.objects["Beeruz_Body"]
cuff = bpy.data.objects[SPEC["cuff_object"]]
FOREARM = (f"{SIDE}LowerArm", f"{SIDE}Hand")
forearm_ids = [g.index for g in body.vertex_groups if g.name.startswith(FOREARM) or g.name.startswith(f"{SIDE}Thumb") or any(g.name.startswith(f"{SIDE}{d}") for d in ("Index", "Middle", "Ring", "Little"))]
w_fore = np.array([sum(g.weight for g in v.groups if g.group in forearm_ids) for v in body.data.vertices])
bw = arm.matrix_world


def bone_w(name, end="head"):
    b = arm.pose.bones[name]
    return bw @ (b.head if end == "head" else b.tail)


for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = (1, 0, 0, 0)
bpy.context.view_layer.update()
up, lo = f"{SIDE}UpperArm", f"{SIDE}LowerArm"
ud = (bone_w(up, "tail") - bone_w(up)).normalized()
ld = (bone_w(lo, "tail") - bone_w(lo)).normalized()
flex = ud.cross(ld).normalized()
wrist = bone_w(lo, "tail")
head = bone_w(lo)
probe = Matrix.Rotation(math.radians(10.0), 3, flex) @ (wrist - head) + head
if (probe - bone_w(up)).length > (wrist - bone_w(up)).length:
    flex = -flex
res = {}


def eval_mesh(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    e = ob.evaluated_get(dg)
    m = e.to_mesh()
    V = [ob.matrix_world @ v.co for v in m.vertices]
    m.calc_loop_triangles()
    T = [tuple(t.vertices) for t in m.loop_triangles]
    return e, m, V, T


for deg in SPEC["angles"]:
    for pb in arm.pose.bones:
        pb.rotation_quaternion = (1, 0, 0, 0)
    pb = arm.pose.bones[lo]
    axis_local = (bw.to_3x3().inverted() @ flex).normalized()
    pb.rotation_quaternion = Matrix.Rotation(math.radians(deg), 3, axis_local).to_quaternion()
    bpy.context.view_layer.update()
    eb, mb, Vb, Tb = eval_mesh(body)
    keep = [i for i, t in enumerate(Tb) if np.mean([w_fore[x] for x in t]) < 0.5]
    bvh_b = BVHTree.FromPolygons(Vb, [Tb[i] for i in keep])
    ec, mc, Vc, Tc = eval_mesh(cuff)
    bvh_c = BVHTree.FromPolygons(Vc, Tc)
    pairs = bvh_c.overlap(bvh_b)
    best = 1e9
    for v in Vc[::7]:
        loc, nor, idx, dist = bvh_b.find_nearest(v)
        if loc is not None:
            best = min(best, dist)
    res[str(deg)] = {"bvh_pairs": len(pairs), "closest_approach_mm": round(best * 1000.0, 2)}
    eb.to_mesh_clear()
    ec.to_mesh_clear()
json.dump({"flexion_axis_world": list(flex), "angles": res}, open(SPEC["out"], "w"), indent=1)
print("ELBOW_DONE", json.dumps(res))
