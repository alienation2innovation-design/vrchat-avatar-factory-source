"""Z-SHOULDER p1 -- DELIVERABLE 1: can the armour be separated from skin at all?

    blender --background --python p1_separator.py -- <in.blend> <out.json>

r12 reported cap depth as contaminated because the mesh has ONE material.
Material is not the only separator. p0 already killed two more:
  * connected components : Beeruz_Body is ONE component (28,353 verts)
  * materials            : one, LB_Beeruz_Body, all 28,752 polys

This probe runs the test that actually decides the question:

  RAY-CROSSING PARITY. Fire a horizontal ray laterally outward from inside
  the torso, at many heights through the shoulder. A body wearing a proud
  armour SHELL over a skin surface gives >=3 crossings (exit skin, enter
  armour, exit armour). A body whose armour is MODELLED INTO the skin shell
  gives exactly 1. If it is 1 everywhere, there is no skin under the armour
  to measure and "skin-only bideltoid" is not recoverable by ANY separator --
  which is a finding, not a failure.

It also records the surface landmarks the height argument needs (acromion,
shoulder superior contour, neck base, ribcage lateral wall, axilla floor).
Read only; nothing is mutated.
"""
import json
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


def crossings(bvh, origin, direction, max_dist=1.5):
    """All surface hits along a ray, as distances in mm."""
    out = []
    d = Vector(direction).normalized()
    p = Vector(origin)
    travelled = 0.0
    for _ in range(24):
        hit = bvh.ray_cast(p + d * 1e-5, d, max_dist - travelled)
        if hit[0] is None:
            break
        step = hit[3] + 1e-5
        travelled += step
        p = p + d * step
        out.append(round(travelled * 1000.0, 4))
    return out


def main():
    src, out_path = _argv()
    bpy.ops.wm.open_mainfile(filepath=src)

    ob = bpy.data.objects[BODY]
    arm = bpy.data.objects[ARM]
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bvh = BVHTree.FromBMesh(bm)

    bones = arm.data.bones
    LU = Vector(bones["LeftUpperArm"].head_local)
    RU = Vector(bones["RightUpperArm"].head_local)
    LS = Vector(bones["LeftShoulder"].head_local)
    NECK = Vector(bones["Neck"].head_local)
    UCH = Vector(bones["UpperChest"].head_local)

    rep = {"source": src}

    # ---------- TEST A: lateral ray-crossing parity through the shoulder ----
    # Start on the midline (definitely inside the torso), fire +X and -X.
    rows = []
    for z_mm in range(1080, 1481, 10):
        z = z_mm / 1000.0
        for side, dirv in (("L", (1, 0, 0)), ("R", (-1, 0, 0))):
            for y_mm in (-20.0, 20.0, 52.62):
                o = Vector((0.0, y_mm / 1000.0, z))
                cr = crossings(bvh, o, dirv)
                rows.append({"z_mm": z_mm, "side": side, "y_mm": y_mm,
                             "n_crossings": len(cr), "crossings_mm": cr})
    rep["lateral_ray_parity"] = rows
    hist = {}
    for r in rows:
        hist[r["n_crossings"]] = hist.get(r["n_crossings"], 0) + 1
    rep["lateral_ray_crossing_histogram"] = dict(sorted(hist.items()))

    # ---------- TEST B: inward-ray depth for every vertex near the shoulder --
    # A vertex belonging to a proud outer shell sees another surface a few mm
    # inside. Classify the shoulder neighbourhood, both sides.
    def near_shoulder(co, joint):
        return (Vector(co) - joint).length < 0.180

    depth_rows = {"L": [], "R": []}
    for v in me.vertices:
        co = Vector(v.co)
        for side, joint in (("L", LU), ("R", RU)):
            if not near_shoulder(co, joint):
                continue
            n = Vector(v.normal)
            if n.length < 1e-9:
                continue
            n.normalize()
            hit = bvh.ray_cast(co - n * 1e-4, -n, 0.30)
            depth_rows[side].append(
                round(hit[3] * 1000.0, 3) if hit[0] is not None else -1.0)
    summary = {}
    for side, ds in depth_rows.items():
        hits = [d for d in ds if d >= 0]
        summary[side] = {
            "vertices_near_joint_180mm": len(ds),
            "with_inward_hit": len(hits),
            "inward_hit_under_25mm": sum(1 for d in hits if d < 25.0),
            "inward_hit_under_10mm": sum(1 for d in hits if d < 10.0),
        }
    rep["shoulder_inward_depth"] = summary

    # ---------- TEST C: surface landmarks the height argument needs ---------
    verts = [Vector(v.co) for v in me.vertices]

    def band(pred):
        return [v for v in verts if pred(v)]

    lm = {}
    # Shoulder superior contour: highest surface point in a lateral slab
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        slab = band(lambda v, s=sgn: 0.120 < s * v.x < 0.220 and abs(v.y) < 0.120)
        if slab:
            top = max(slab, key=lambda v: v.z)
            lm[f"shoulder_superior_{side}"] = {
                "x_mm": round(top.x * 1000, 3), "y_mm": round(top.y * 1000, 3),
                "z_mm": round(top.z * 1000, 3), "n_in_slab": len(slab)}
    # Widest surface row (bideltoid, raw silhouette) per 5 mm z band
    wide = {}
    for v in verts:
        k = int(round(v.z * 1000.0 / 5.0)) * 5
        e = wide.setdefault(k, {"xmax": -9, "xmin": 9})
        e["xmax"] = max(e["xmax"], v.x)
        e["xmin"] = min(e["xmin"], v.x)
    rows2 = [{"z_mm": k, "width_mm": round((e["xmax"] - e["xmin"]) * 1000, 3),
              "xmax_mm": round(e["xmax"] * 1000, 3),
              "xmin_mm": round(e["xmin"] * 1000, 3)}
             for k, e in sorted(wide.items()) if 1000 <= k <= 1550]
    rep["width_profile_rows"] = rows2
    widest = max(rows2, key=lambda r: r["width_mm"])
    lm["widest_shoulder_row"] = widest

    # Neck base: narrowest row between neck head and above
    neck_rows = [r for r in rows2 if 1440 <= r["z_mm"] <= 1520]
    if neck_rows:
        lm["neck_narrowest_row"] = min(neck_rows, key=lambda r: r["width_mm"])

    # Crown / sole for the stature datum
    lm["mesh_z_max_mm"] = round(max(v.z for v in verts) * 1000, 3)
    lm["mesh_z_min_mm"] = round(min(v.z for v in verts) * 1000, 3)

    lm["joint_separation_mm"] = round((LU - RU).length * 1000, 4)
    lm["joint_z_mm"] = round((LU.z + RU.z) / 2 * 1000, 4)
    lm["clavicle_root_z_mm"] = round(LS.z * 1000, 4)
    lm["neck_head_z_mm"] = round(NECK.z * 1000, 4)
    lm["upperchest_head_z_mm"] = round(UCH.z * 1000, 4)
    rep["landmarks"] = lm

    bm.free()
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rep, fh, indent=2)
    print("P1_OK", out_path)


if __name__ == "__main__":
    main()
