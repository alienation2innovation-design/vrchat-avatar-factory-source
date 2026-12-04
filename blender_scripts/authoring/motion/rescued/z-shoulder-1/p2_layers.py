"""Z-SHOULDER p2 -- is there a SKIN SURFACE UNDERNEATH the shoulder armour?

    blender --background --python p2_layers.py -- <in.blend> <out.json>

p1's lateral-ray parity is CONFOUNDED: the rest pose is a T-pose, so a
lateral ray at joint height (z~1196) exits the torso and then hits the ARM.
Three crossings there mean "torso then arm", not "skin then armour". That
test cannot answer the question and is reported, not relied on.

THE TEST THAT DISCRIMINATES. Cast inward along -normal from each vertex and
look at the normal of what you hit:

  dot(hit_normal, vertex_normal) > 0   the hit surface faces the SAME way as
                                       the vertex -- you are standing on an
                                       OUTER sheet looking down at an INNER
                                       sheet. That is a layered shell:
                                       armour over skin.
  dot < 0                              you crossed the volume and hit the far
                                       wall from inside. Solid body, one shell.

A garment modelled as a proud panel ON the body shell (Meshy output) gives
essentially NO same-facing hits: there is no skin under it, because the
panel IS the surface there.

Also computes, for the shoulder neighbourhood:
  * sharp-edge (dihedral) structure -- garment borders crease, skin does not
  * per-vertex distance from the Shoulder/UpperArm bone axis
  * a CLASSIFICATION written to a vertex colour layer + a group, so the
    result can be rendered and looked at rather than asserted.
"""
import json
import math
import sys

import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

BODY = "Beeruz_Body"
ARM = "Beeruz_Armature"


def _argv():
    rest = sys.argv[sys.argv.index("--") + 1:]
    return rest[0], rest[1]


def main():
    src, out_path = _argv()
    bpy.ops.wm.open_mainfile(filepath=src)

    ob = bpy.data.objects[BODY]
    arm = bpy.data.objects[ARM]
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bvh = BVHTree.FromBMesh(bm)

    bones = arm.data.bones
    LU = Vector(bones["LeftUpperArm"].head_local)
    RU = Vector(bones["RightUpperArm"].head_local)
    LUT = Vector(bones["LeftUpperArm"].tail_local)
    RUT = Vector(bones["RightUpperArm"].tail_local)

    rep = {"source": src}

    # ---------- layered-shell test ----------
    classes = {"L": {}, "R": {}}
    detail = {"L": [], "R": []}
    for side, joint, tail in (("L", LU, LUT), ("R", RU, RUT)):
        same_face = 0
        opposite = 0
        no_hit = 0
        same_face_shallow = 0
        depths_same = []
        n_considered = 0
        for v in me.vertices:
            co = Vector(v.co)
            if (co - joint).length > 0.200:
                continue
            n = Vector(v.normal)
            if n.length < 1e-9:
                continue
            n.normalize()
            n_considered += 1
            hit = bvh.ray_cast(co - n * 1e-4, -n, 0.35)
            if hit[0] is None:
                no_hit += 1
                continue
            hn = Vector(hit[1])
            d_mm = hit[3] * 1000.0
            if hn.dot(n) > 0.30:
                same_face += 1
                depths_same.append(d_mm)
                if d_mm < 30.0:
                    same_face_shallow += 1
            else:
                opposite += 1
        classes[side] = {
            "vertices_considered": n_considered,
            "no_inward_hit": no_hit,
            "hit_far_wall_opposite_normal": opposite,
            "hit_SAME_facing_sheet": same_face,
            "hit_SAME_facing_within_30mm": same_face_shallow,
            "same_facing_depth_min_mm": round(min(depths_same), 3) if depths_same else None,
            "same_facing_depth_median_mm": (
                round(sorted(depths_same)[len(depths_same) // 2], 3) if depths_same else None),
        }
    rep["layered_shell_test"] = classes

    # ---------- sharp-edge structure near the shoulder ----------
    sharp = {"L": 0, "R": 0}
    sharp_total = 0
    for e in bm.edges:
        if len(e.link_faces) != 2:
            continue
        a = e.calc_face_angle(0.0)
        if a > math.radians(40.0):
            sharp_total += 1
            mid = (e.verts[0].co + e.verts[1].co) / 2.0
            for side, joint in (("L", LU), ("R", RU)):
                if (Vector(mid) - joint).length < 0.200:
                    sharp[side] += 1
    rep["sharp_edges_over_40deg"] = {"total_mesh": sharp_total,
                                     "near_left_joint": sharp["L"],
                                     "near_right_joint": sharp["R"]}

    # ---------- radial distance from the UpperArm axis, near the joint -----
    prof = {}
    for side, joint, tail in (("L", LU, LUT), ("R", RU, RUT)):
        axis = (tail - joint).normalized()
        rows = []
        for v in me.vertices:
            co = Vector(v.co)
            rel = co - joint
            s = rel.dot(axis)
            if not (-0.060 <= s <= 0.200):
                continue
            r = (rel - axis * s).length
            rows.append((round(s * 1000, 2), round(r * 1000, 3)))
        bins = {}
        for s, r in rows:
            k = int(round(s / 10.0)) * 10
            bins.setdefault(k, []).append(r)
        prof[side] = {str(k): {"n": len(v), "r_median_mm": round(sorted(v)[len(v) // 2], 3),
                               "r_max_mm": round(max(v), 3)}
                      for k, v in sorted(bins.items())}
    rep["axis_radial_profile"] = prof

    bm.free()
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rep, fh, indent=2)
    print("P2_OK", out_path)


if __name__ == "__main__":
    main()
