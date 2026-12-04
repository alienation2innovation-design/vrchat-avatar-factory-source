"""Blender (read-only) pose dump of a garment piece in the format `tools/phase/opening_motion_metrics.py` reads (geometry.json + <pose>_driven_V.f32 + rest_V.f32), so a topology-changing repair can be SCREENED locally with the density-normalised area-fraction metric before any Unity build.

    blender -b <blend> --python tools/phase/blender_pose_dump.py -- spec.json
spec = {out_dir, garment (Lord_Z_Garments), armature (Armature), centre_world: [x,y,z] (a point on the piece), upper_leg_bones: ["LeftUpperLeg","RightUpperLeg"], lower_leg_bones: [...], poses: {name: [[side, hip_deg, knee_deg], ...]}}

It poses the leg bones about the world X axis (hip flexion lifts the thigh toward the front), evaluates the armature-deformed garment with every shape key at 0 (NO correctives: this is a SCREEN for the skinning of the region, not the Unity driven result, and is only ever compared between candidates measured the same way), and writes world-space
vertices.  `host` is the connected piece that owns the vertex nearest centre_world.  The output carries no avatar names or heights: bones, centre and poses come from the spec."""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
out = spec["out_dir"]
os.makedirs(out, exist_ok=True)
g = bpy.data.objects[spec.get("garment", "Lord_Z_Garments")]
arm = bpy.data.objects[spec.get("armature", "Armature")]
me = g.data
for ob in bpy.data.objects:
    if ob.type == "MESH" and ob.data.shape_keys:
        for k in ob.data.shape_keys.key_blocks:
            k.value = 0.0
mw = np.array(g.matrix_world)
to_w = lambda A: (np.c_[A, np.ones(len(A))] @ mw.T)[:, :3]
n = len(me.vertices)
par = list(range(n))


def find(a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


for e in me.edges:
    ra, rb = find(e.vertices[0]), find(e.vertices[1])
    if ra != rb:
        par[ra] = rb
B = to_w(np.array([v.co[:] for v in me.vertices], np.float64))
centre = np.array(spec["centre_world"], float)
root = find(int(np.argmin(np.linalg.norm(B - centre, axis=1))))
host = [i for i in range(n) if find(i) == root]
tris = []
hs = set(host)
for p in me.polygons:
    vs = list(p.vertices)
    for k in range(1, len(vs) - 1):
        t = (vs[0], vs[k], vs[k + 1])
        if all(x in hs for x in t):
            tris.append(t)
json.dump({"vertices": n, "triangles": [int(x) for t in tris for x in t], "host": [int(i) for i in host], "piece": []}, open(os.path.join(out, "geometry.json"), "w"))


def posed():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = g.evaluated_get(dg)
    m = ev.to_mesh()
    P = to_w(np.array([v.co[:] for v in m.vertices], np.float64))
    ev.to_mesh_clear()
    return P


def rot_about_world_x(pb, deg, pivot):
    R = Matrix.Rotation(math.radians(deg), 4, "X")
    from mathutils import Matrix as Mx
    T1, T2 = Mx.Translation(pivot), Mx.Translation(-pivot)
    pb.matrix = (T1 @ R @ T2) @ pb.matrix
    bpy.context.view_layer.update()


for pb in arm.pose.bones:
    pb.matrix_basis = Matrix.Identity(4)
bpy.context.view_layer.update()
posed().astype("<f4").tofile(os.path.join(out, "rest_V.f32"))
posed().astype("<f4").tofile(os.path.join(out, "rest_driven_V.f32"))
ups, los = spec["upper_leg_bones"], spec["lower_leg_bones"]
for name, legs in spec["poses"].items():
    for pb in arm.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    for side, hip, knee in legs:
        up, lo = arm.pose.bones[ups[0] if side == "L" else ups[1]], arm.pose.bones[los[0] if side == "L" else los[1]]
        rot_about_world_x(up, -hip, arm.matrix_world @ up.head)
        rot_about_world_x(lo, knee, arm.matrix_world @ lo.head)
    posed().astype("<f4").tofile(os.path.join(out, "%s_driven_V.f32" % name))
print("POSE DUMP OK", len(host), len(tris), list(spec["poses"]))
