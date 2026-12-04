"""READ-ONLY structural / topology / join / weight / shape-key / deformation verification of a BASE-v1 candidate (nothing is saved back).

    blender -b <candidate.blend> --python base_v1_verify.py -- <spec.json> <out.json> [<reference_candidate.blend for shape-key comparison: unused>]
spec: {"planes": {...join planes...}, "join_reference": {name: {"radius": r, "center": [..]}}, "source_shape_keys": [names], "body": "Beeruz_Body"}
Every number in the output is measured on the exact file that was opened; nothing is inferred from the build report.
"""
import json
import math
import sys
from collections import defaultdict

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

a = sys.argv[sys.argv.index("--") + 1:]
SPEC = json.load(open(a[0]))
OUT = a[1]
R = {}
body = bpy.data.objects[SPEC.get("body", "Beeruz_Body")]
arm = bpy.data.objects["Beeruz_Armature"]
me = body.data
n = len(me.vertices)

# ---------------------------------------------------------------- inventory
imgs = {}
mats = {}
for m in bpy.data.materials:
    if m.users == 0:
        continue
    ims = [nd.image.name for nd in m.node_tree.nodes if nd.type == "TEX_IMAGE" and nd.image] if m.use_nodes else []
    mats[m.name] = {"images": ims, "users": m.users}
for im in bpy.data.images:
    if im.users:
        imgs[im.name] = {"size": list(im.size), "packed": bool(im.packed_file), "filepath": im.filepath}
R["inventory"] = {"objects": [{"name": o.name, "type": o.type, "verts": len(o.data.vertices) if o.type == "MESH" else None,
                               "materials": [s.material.name if s.material else None for s in o.material_slots] if o.type == "MESH" else None, "hide_viewport": o.hide_viewport, "hide_render": o.hide_render} for o in bpy.data.objects],
                  "materials": mats, "images": imgs, "body_material_slots": [m.name if m else None for m in me.materials]}

# ---------------------------------------------------------------- topology
bm = bmesh.new()
bm.from_mesh(me)
bnd = sum(1 for e in bm.edges if len(e.link_faces) == 1)
nm_e = sum(1 for e in bm.edges if len(e.link_faces) > 2)
nm_v = sum(1 for v in bm.verts if not v.is_manifold)
wind = 0
for e in bm.edges:
    if len(e.link_faces) == 2:
        f1, f2 = e.link_faces
        if [l for l in f1.loops if l.edge is e][0].vert is [l for l in f2.loops if l.edge is e][0].vert:
            wind += 1
seen, comps = set(), []
for v in bm.verts:
    if v in seen:
        continue
    st, c = [v], 0
    seen.add(v)
    while st:
        x = st.pop()
        c += 1
        for e in x.link_edges:
            o = e.other_vert(x)
            if o not in seen:
                seen.add(o)
                st.append(o)
    comps.append(c)
tiny = sum(1 for f in bm.faces if f.calc_area() < 1e-8)
tri = sum(len(f.verts) - 2 for f in bm.faces)
quads = sum(1 for f in bm.faces if len(f.verts) == 4)
tris_only = sum(1 for f in bm.faces if len(f.verts) == 3)
ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
euler = len(bm.verts) - len(bm.edges) + len(bm.faces)
uvl = bm.loops.layers.uv.active
zero_uv = sum(1 for f in bm.faces if all(abs(l[uvl].uv[0]) < 1e-9 and abs(l[uvl].uv[1]) < 1e-9 for l in f.loops)) if uvl else len(bm.faces)
R["topology"] = {"verts": len(bm.verts), "edges": len(bm.edges), "faces": len(bm.faces), "triangles_after_triangulation": tri, "quads": quads, "tris": tris_only, "ngons": ngons, "boundary_edges": bnd, "nonmanifold_edges": nm_e,
                 "nonmanifold_vertices": nm_v, "inconsistent_winding_edges": wind, "connected_components": sorted(comps, reverse=True), "euler_characteristic": euler, "degenerate_faces": tiny,
                 "faces_with_no_uv_zero_area_or_unset": zero_uv, "closed_manifold": bnd == 0 and nm_e == 0 and wind == 0 and nm_v == 0, "closed_edge_manifold_ignoring_pinch_vertices": bnd == 0 and nm_e == 0 and wind == 0}
bm.free()

# ---------------------------------------------------------------- weights
gname = {g.index: g.name for g in body.vertex_groups}
bones = {b.name for b in arm.data.bones}
sums, infl, unw, orphan = [], [], 0, set()
group_use = defaultdict(int)
for v in me.vertices:
    if not v.groups:
        unw += 1
    s = 0.0
    for g in v.groups:
        s += g.weight
        group_use[gname[g.group]] += 1
        if gname[g.group] not in bones:
            orphan.add(gname[g.group])
    sums.append(s)
    infl.append(len(v.groups))
sums = np.array(sums)
R["weights"] = {"unweighted_vertices": unw, "sum_min": round(float(sums.min()), 6), "sum_max": round(float(sums.max()), 6), "vertices_sum_outside_0p999_1p001": int(((sums < 0.999) | (sums > 1.001)).sum()),
                "max_influences": int(max(infl)), "vertices_over_4_influences": int(sum(1 for i in infl if i > 4)), "groups_not_in_armature": sorted(orphan), "armature_bones": len(bones),
                "bones_with_no_vertices": sorted(b for b in bones if group_use.get(b, 0) == 0)[:60], "vertex_groups": len(body.vertex_groups)}

# ---------------------------------------------------------------- shape keys
kb = me.shape_keys.key_blocks if me.shape_keys else []
names = [k.name for k in kb]
basis = np.empty(n * 3, np.float32)
kb[0].data.foreach_get("co", basis)
basis = basis.reshape(-1, 3)
mx = {}
reg = {"head(z>1.5)": lambda p: p[:, 2] > 1.5, "torso/legs(z<1.5)": lambda p: p[:, 2] <= 1.5}
tmp = np.empty(n * 3, np.float32)
nonzero_body = 0
for k in kb[1:]:
    k.data.foreach_get("co", tmp)
    d = np.linalg.norm(tmp.reshape(-1, 3) - basis, axis=1)
    mx[k.name] = float(d.max())
    if float(d[basis[:, 2] <= 1.4].max()) > 1e-6:
        nonzero_body += 1
src = SPEC.get("source_shape_keys")
R["shape_keys"] = {"count": len(names), "names_equal_to_source": (names == src) if src else None, "keys_with_any_delta": sum(1 for v in mx.values() if v > 1e-6), "keys_with_delta_below_z1.4": nonzero_body,
                   "max_delta_mm": round(max(mx.values()) * 1000, 2) if mx else 0.0, "relative_key_ok": all(k.relative_key.name in names for k in kb)}

# ---------------------------------------------------------------- joins measured on THIS file
P = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", P)
P = P.reshape(-1, 3).astype(float)
joins = []
for jn, pl in SPEC["planes"].items():
    pt = np.array(pl["point"], float)
    nr = np.array(pl["normal"], float)
    nr /= np.linalg.norm(nr)
    d = (P - pt) @ nr
    ref = SPEC["join_reference"].get(jn)
    cen_ref = np.array(ref["center"], float) if ref else pt
    rad_vec = P - pt - np.outer(d, nr)
    rr = np.linalg.norm(rad_vec - (cen_ref - pt - ((cen_ref - pt) @ nr) * nr), axis=1)
    r0 = ref["radius"] if ref else 0.06
    sel = (np.abs(d) < 0.004) & (rr > 0.6 * r0) & (rr < 1.3 * r0)
    if sel.sum() < 6:
        joins.append({"name": jn, "error": "no ring found"})
        continue
    cen = P[sel].mean(0)
    rad = np.linalg.norm(P[sel] - cen - np.outer((P[sel] - cen) @ nr, nr), axis=1)
    joins.append({"name": jn, "center": [round(float(x), 4) for x in cen], "radius_mm": round(float(rad.mean() * 1000), 1), "radius_std_mm": round(float(rad.std() * 1000), 1), "ring_vertices": int(sel.sum()),
                  "reference_radius_mm": round(ref["radius"] * 1000, 1) if ref else None, "radius_delta_mm": round(float(rad.mean() - ref["radius"]) * 1000, 1) if ref else None,
                  "centre_offset_mm": round(float(np.linalg.norm(cen - cen_ref)) * 1000, 1)})
# seam smoothness: dihedral angle across every edge that lies within 6 mm of the former join plane near the join centre (a visible seam is a ridge: a high dihedral angle)
bmj = bmesh.new()
bmj.from_mesh(me)
bmj.normal_update()
for j in joins:
    pl = SPEC["planes"][j["name"]]
    pt, nr = np.array(pl["point"], float), np.array(pl["normal"], float)
    nr /= np.linalg.norm(nr)
    ref = SPEC["join_reference"].get(j["name"])
    cen_ref = np.array(ref["center"], float) if ref else pt
    r0 = ref["radius"] if ref else 0.06
    angs = []
    for e in bmj.edges:
        if len(e.link_faces) != 2:
            continue
        mid = (np.array(e.verts[0].co) + np.array(e.verts[1].co)) / 2
        if abs((mid - pt) @ nr) > 0.006:
            continue
        rad = mid - pt - ((mid - pt) @ nr) * nr
        cr = cen_ref - pt - ((cen_ref - pt) @ nr) * nr
        if not (0.55 * r0 < np.linalg.norm(rad - cr) < 1.4 * r0):
            continue
        f1, f2 = e.link_faces
        angs.append(math.degrees(f1.normal.angle(f2.normal)))
    if angs:
        j["seam_dihedral_deg"] = {"edges": len(angs), "p50": round(float(np.percentile(angs, 50)), 1), "p95": round(float(np.percentile(angs, 95)), 1), "max": round(float(max(angs)), 1), "edges_over_60deg": int(sum(1 for x in angs if x > 60))}
bmj.free()
R["joins"] = joins

# ---------------------------------------------------------------- dimensions
R["dimensions"] = {"height_m": round(float(P[:, 2].max() - P[:, 2].min()), 4), "z_min": round(float(P[:, 2].min()), 4), "z_max": round(float(P[:, 2].max()), 4), "x_extent_m": round(float(P[:, 0].max() - P[:, 0].min()), 4)}

# ---------------------------------------------------------------- bilateral deformation
rest = P.copy()
kd = KDTree(n)
for i in range(n):
    kd.insert(Vector(rest[i]), i)
kd.balance()
mirror = np.full(n, -1, np.int64)
mdist = np.zeros(n)
for i in range(n):
    co, j, dist = kd.find(Vector((-rest[i, 0], rest[i, 1], rest[i, 2])))
    mirror[i], mdist[i] = j, dist
good = (mdist < 0.006) & (np.abs(rest[:, 0]) > 0.02)
R["deformation_pairing"] = {"vertices_with_mirror_within_6mm": int(good.sum()), "of": n}


def bone_w(name, which="head"):
    pb = arm.pose.bones[name]
    return arm.matrix_world @ (pb.head if which == "head" else pb.tail)


def rot_world(name, axis, deg):
    pb = arm.pose.bones[name]
    rest_m = arm.matrix_world @ pb.matrix
    pivot = rest_m.translation.copy()
    rot = Matrix.Rotation(math.radians(deg), 4, Vector(axis))
    new = Matrix.Translation(pivot) @ rot @ Matrix.Translation(-pivot) @ rest_m
    pb.matrix = arm.matrix_world.inverted() @ new
    bpy.context.view_layer.update()


def swing(name, axis, deg, toward):
    v0 = bone_w(name, "tail") - bone_w(name, "head")
    moved = Matrix.Rotation(math.radians(10.0), 3, Vector(axis)) @ v0
    sgn = 1.0 if (moved - v0).dot(Vector(toward)) > 0 else -1.0
    rot_world(name, Vector(axis) * sgn, deg)


def posed_positions():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    mm_ = ev.to_mesh()
    out = np.empty(len(mm_.vertices) * 3, np.float32)
    mm_.vertices.foreach_get("co", out)
    ev.to_mesh_clear()
    return (np.array(body.matrix_world) @ np.c_[out.reshape(-1, 3), np.ones(len(out) // 3)].T).T[:, :3]


edges_all = []
bm2 = bmesh.new()
bm2.from_mesh(me)
edges_all = np.array([[e.verts[0].index, e.verts[1].index] for e in bm2.edges])
bm2.free()
rest_len = np.linalg.norm(rest[edges_all[:, 0]] - rest[edges_all[:, 1]], axis=1)
POSES = {
    "elbows_90": [],
    "arms_raised_60": [(f"{s}UpperArm", (0, 1, 0), 60.0, (0, 0, 1)) for s in ("Left", "Right")],
    "hips_70_knees_80": [(f"{s}UpperLeg", (1, 0, 0), 70.0, (0, -1, 0)) for s in ("Left", "Right")] + [(f"{s}LowerLeg", (1, 0, 0), 80.0, (0, 1, 0)) for s in ("Left", "Right")],
    "spine_lean_25_chest_15": [("Spine", (1, 0, 0), 25.0, (0, -1, 0)), ("Chest", (1, 0, 0), 15.0, (0, -1, 0))],
    "squat_hips_95_knees_115": [(f"{s}UpperLeg", (1, 0, 0), 95.0, (0, -1, 0)) for s in ("Left", "Right")] + [(f"{s}LowerLeg", (1, 0, 0), 115.0, (0, 1, 0)) for s in ("Left", "Right")],
    "torso_twist_30": [("Spine", (0, 0, 1), 30.0, (1, 0, 0)), ("Chest", (0, 0, 1), 15.0, (1, 0, 0))],
    "arms_forward_45": [(f"{s}UpperArm", (1, 0, 0), 45.0, (0, -1, 0)) for s in ("Left", "Right")],
}
regions = {"arms(|x|>0.3,z>0.75)": (np.abs(rest[:, 0]) > 0.3) & (rest[:, 2] > 0.75) & (rest[:, 2] < 1.45), "torso(|x|<0.3,0.9<z<1.45)": (np.abs(rest[:, 0]) < 0.3) & (rest[:, 2] > 0.9) & (rest[:, 2] < 1.45),
           "legs(z<0.9)": (rest[:, 2] < 0.9) & (rest[:, 1] < 0.2), "head(z>1.5)": rest[:, 2] > 1.5}
tmpl = {}
for pname, steps in POSES.items():
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()
    try:
        if pname == "elbows_90":
            for s in ("Left", "Right"):
                lo = bone_w(f"{s}LowerArm", "tail") - bone_w(f"{s}LowerArm", "head")
                up = bone_w(f"{s}UpperArm", "tail") - bone_w(f"{s}UpperArm", "head")
                ax = up.cross(lo)
                ax = ax.normalized() if ax.length > 1e-6 else Vector((0, 1, 0))
                # fold the forearm toward the front (-y): probe the sign
                v0 = lo
                moved = Matrix.Rotation(math.radians(10.0), 3, ax) @ v0
                sgn = 1.0 if (moved - v0).y < 0 else -1.0
                rot_world(f"{s}LowerArm", ax * sgn, 90.0)
        else:
            for st in steps:
                swing(st[0], st[1], st[2], st[3])
        pp = posed_positions()
    except Exception as ex:  # pragma: no cover - reported, never hidden
        tmpl[pname] = {"error": repr(ex)}
        continue
    disp = pp - rest
    mdisp = disp[mirror] * np.array([-1.0, 1.0, 1.0])
    asym = np.linalg.norm(disp - mdisp, axis=1)
    mag = np.linalg.norm(disp, axis=1)
    plen = np.linalg.norm(pp[edges_all[:, 0]] - pp[edges_all[:, 1]], axis=1)
    ratio = plen / np.maximum(rest_len, 1e-7)
    worst = np.argsort(-ratio)[:6]
    wl = [{"ratio": round(float(ratio[k]), 2), "rest_mid_xyz": [round(float(x), 3) for x in (rest[edges_all[k, 0]] + rest[edges_all[k, 1]]) / 2], "rest_len_mm": round(float(rest_len[k] * 1000), 2)} for k in worst]
    res = {"worst_edges": wl, "max_vertex_displacement_mm": round(float(mag.max() * 1000), 1), "edge_stretch_ratio_p99": round(float(np.percentile(ratio, 99)), 3), "edge_stretch_ratio_max": round(float(ratio.max()), 3),
           "edge_compress_ratio_p01": round(float(np.percentile(ratio, 1)), 3), "nan_vertices": int(np.isnan(pp).any(axis=1).sum()), "regions": {}}
    for rn, m in regions.items():
        mm_ = m & good
        if mm_.sum() < 20:
            continue
        res["regions"][rn] = {"pairs": int(mm_.sum()), "mirror_asymmetry_mm_p50": round(float(np.percentile(asym[mm_], 50) * 1000), 2), "p95": round(float(np.percentile(asym[mm_], 95) * 1000), 2),
                              "max": round(float(asym[mm_].max() * 1000), 2), "mean_displacement_mm": round(float(mag[mm_].mean() * 1000), 1)}
    tmpl[pname] = res
for pb in arm.pose.bones:
    pb.rotation_quaternion = (1, 0, 0, 0)
    pb.location = (0, 0, 0)
R["deformation"] = tmpl

json.dump(R, open(OUT, "w"), indent=1, default=str)
print("VERIFY_DONE")
