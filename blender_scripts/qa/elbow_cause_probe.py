"""WEIGHTING OR TOPOLOGY? The elbow's flex failures, separated. READ ONLY.

Codex (2026-09-27): "For elbows, demonstrate whether weighting or
insufficient topology causes the failure before subdivision." On e98e90a6
flex 90/120 add 49/69 (L) and 27/37 (R) self-intersecting pairs and a few
folds -- identical to attempt 11, so no recent work caused them.

THE EXPERIMENT, per side, per flex angle, all posed by linear blend
skinning computed HERE (numpy) from the armature's own posed matrices, so a
weight variant is tried without writing a weight or a vertex:
  (a) CURRENT weights;
  (b) SMOOTH weights on the SAME topology: in the elbow band (vertices whose
      UpperArm+LowerArm mass is > 0.3 within 70 mm of the joint), the pair's
      mass is re-split by a smoothstep of the vertex's station along the
      arm, for several half-widths and centre shifts; every other weight
      unchanged; pair mass preserved;
  (c) SUBDIVIDED crease: faces of the elbow band over 40 mm^2 split once
      (bmesh in memory, never saved), new vertices taking the mean of their
      edge's weights, measured with (a)'s and with (b)'s best weights.
Counted per variant over the arm faces within 90 mm of the joint: folded
faces (normal opposing its neighbours' mean) and self-intersecting face
pairs that share no vertex (BVH overlap). A weighting cause is shown when
some (b) clears what (a) fails on the same topology; a topology cause when
only (c) does. The triangle cost of (c) is reported against the budget.

    blender -b --factory-startup --python blender_scripts/qa/elbow_cause_probe.py -- \
        --blend <candidate.blend> --out <json> [--mesh Beeruz_Body]
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

BAND_MM = 70.0
MEASURE_MM = 90.0
PAIR_MIN = 0.3
HALF_WIDTHS_MM = (15.0, 25.0, 35.0, 50.0)
SHIFTS_MM = (-10.0, 0.0, 10.0)
SUBDIV_MIN_AREA_MM2 = 40.0
ANGLES = (90.0, 120.0)
BUDGET_TRIS = 70000


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def split_weights(station_mm, pair_mass, half_width_mm, shift_mm):
    """(upper, lower) weights for a pair mass split by a smoothstep centred at
    the joint + shift: lower share 0 at -half_width, 1 at +half_width."""
    t = smoothstep((np.asarray(station_mm) - shift_mm + half_width_mm) / (2.0 * half_width_mm))
    return pair_mass * (1.0 - t), pair_mass * t


def tri_tri_segment(t1, t2):
    """Length of the segment where two triangles intersect (0 if they do not):
    each triangle is clipped to the other's plane, and the two resulting
    segments on the planes' common line are overlapped."""
    def clip(t, n, d):
        s = t @ n - d
        pts = []
        for i in range(3):
            a, b = s[i], s[(i + 1) % 3]
            if abs(a) < 1e-15:
                pts.append(t[i])
            if a * b < 0:
                pts.append(t[i] + (t[(i + 1) % 3] - t[i]) * (a / (a - b)))
        return pts
    n1 = np.cross(t1[1] - t1[0], t1[2] - t1[0])
    n2 = np.cross(t2[1] - t2[0], t2[2] - t2[0])
    if np.linalg.norm(n1) < 1e-18 or np.linalg.norm(n2) < 1e-18:
        return 0.0
    L = np.cross(n1, n2)
    if np.linalg.norm(L) < 1e-18:
        return 0.0                              # parallel or coplanar: no crossing curve
    p1 = clip(t1, n2, n2 @ t2[0])
    p2 = clip(t2, n1, n1 @ t1[0])
    if len(p1) < 2 or len(p2) < 2:
        return 0.0
    L = L / np.linalg.norm(L)
    a = sorted(float(p @ L) for p in p1)
    b = sorted(float(p @ L) for p in p2)
    lo, hi = max(a[0], b[0]), min(a[-1], b[-1])
    return max(0.0, hi - lo)


def skin(points, weights, mats, idx):
    outp = np.zeros((len(idx), 3))
    for k, i in enumerate(idx):
        acc, tot = np.zeros(3), 0.0
        p = np.append(points[i], 1.0)
        for g, w in weights[i].items():
            M = mats.get(g)
            if M is None:
                continue
            acc += w * (M @ p)[:3]
            tot += w
        outp[k] = acc / tot if tot > 1e-9 else points[i]
    return outp

def defects(face_list, P):
    """(folded faces, self-intersecting pairs sharing no vertex, total
    intersection-curve length in mm)."""
    from mathutils.bvhtree import BVHTree
    polys = [tuple(f) for f in face_list]
    normals = []
    for f in polys:
        n = np.cross(P[f[1]] - P[f[0]], P[f[2]] - P[f[0]])
        ln = np.linalg.norm(n)
        normals.append(n / ln if ln > 1e-15 else n)
    edge_faces = {}
    for k, f in enumerate(polys):
        for e in zip(f, f[1:] + f[:1]):
            edge_faces.setdefault(tuple(sorted(e)), []).append(k)
    folded = 0
    adj = {}
    for lst in edge_faces.values():
        for x in lst:
            for y in lst:
                if x != y:
                    adj.setdefault(x, set()).add(y)
    for k, n in enumerate(normals):
        nb = adj.get(k)
        if nb:
            m = sum(normals[j] for j in nb)
            if np.dot(n, m) < 0.0:
                folded += 1
    tree = BVHTree.FromPolygons([tuple(q) for q in P], polys, all_triangles=False)
    pairs = tree.overlap(tree)
    crossing, length = 0, 0.0
    for x, y in pairs:
        if x < y and not (set(polys[x]) & set(polys[y])):
            crossing += 1
            length += tri_tri_segment(P[list(polys[x][:3])], P[list(polys[y][:3])])
    return folded, crossing, round(length * 1000.0, 2)



def main() -> int:
    import bmesh
    import bpy
    from mathutils import Matrix, Quaternion, Vector
    from mathutils.bvhtree import BVHTree
    sys.path.insert(0, str(HERE.parent))
    import arm_deformation_board as AB

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
    blend = Path(a["blend"]).resolve()
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    body = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    arm, _meshes = AB._find_rig()
    me = body.data
    Mw = np.array(body.matrix_world)
    groups = {g.index: g.name for g in body.vertex_groups}
    nv = len(me.vertices)
    rest = np.array([np.array(v.co) for v in me.vertices]) @ Mw[:3, :3].T + Mw[:3, 3]
    W = {}                                    # vertex -> {group name: weight}
    for v in me.vertices:
        W[v.index] = {groups[g.group]: g.weight for g in v.groups if g.weight > 0.0}
    report = {"schema": "af-elbow-cause-probe/1", "blend": {"path": blend.as_posix(),
              "sha256": hashlib.sha256(blend.read_bytes()).hexdigest()},
              "triangles_now": int(sum(len(p.vertices) - 2 for p in me.polygons)),
              "budget_triangles": BUDGET_TRIS, "sides": {}}

    def bone_mats():
        A = np.array(arm.matrix_world)
        out = {}
        for pb in arm.pose.bones:
            rest_m = np.array(pb.bone.matrix_local)
            out[pb.name] = A @ np.array(pb.matrix) @ np.linalg.inv(rest_m) @ np.linalg.inv(A)
        return out

    sides = [s for s in ("Left", "Right") if s + "LowerArm" in arm.data.bones]
    for side in sides:
        names = AB._bone_names(arm, side)
        axes = AB._derive_axes(arm, side, names)
        upper, lower = names["upper"], names["lower"]
        A = np.array(arm.matrix_world)
        joint = (A @ np.append(np.array(arm.data.bones[lower].head_local), 1.0))[:3]
        u_dir = joint - (A @ np.append(np.array(arm.data.bones[upper].head_local), 1.0))[:3]
        l_dir = (A @ np.append(np.array(arm.data.bones[lower].tail_local), 1.0))[:3] - joint
        u_dir /= np.linalg.norm(u_dir)
        l_dir /= np.linalg.norm(l_dir)
        axis = (u_dir + l_dir) / np.linalg.norm(u_dir + l_dir)
        station = (rest - joint) @ axis * 1000.0
        dist = np.linalg.norm(rest - joint, axis=1) * 1000.0
        pair = np.array([W[i].get(upper, 0.0) + W[i].get(lower, 0.0) for i in range(nv)])
        band = np.where((pair > PAIR_MIN) & (dist < BAND_MM))[0]
        near = set(np.where(dist < MEASURE_MM)[0].tolist())
        faces = [tuple(p.vertices) for p in me.polygons if all(v in near for v in p.vertices)]
        idx = sorted(near)
        remap = {v: k for k, v in enumerate(idx)}
        local_faces = [tuple(remap[v] for v in f) for f in faces]

        def pose(deg):
            for pb in arm.pose.bones:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
            rest_m = arm.data.bones[lower].matrix_local.to_3x3()
            local = rest_m.inverted() @ Vector(axes["flex_axis"])
            arm.pose.bones[lower].rotation_quaternion = Quaternion(local.normalized(), math.radians(deg))
            bpy.context.view_layer.update()
            return bone_mats()

        def variant_weights(hw, sh):
            Wv = dict(W)
            u, l = split_weights(station[band], pair[band], hw, sh)
            for k, i in enumerate(band):
                d = dict(W[i])
                d[upper], d[lower] = float(u[k]), float(l[k])
                Wv[i] = d
            return Wv

        side_rep = {"band_vertices": int(len(band)), "measured_faces": len(faces), "variants": {}}
        mats = {deg: pose(deg) for deg in ANGLES}
        for name, Wv in [("a_current", W)] + [("b_smooth_hw%d_shift%+d" % (hw, sh), variant_weights(hw, sh))
                                             for hw in HALF_WIDTHS_MM for sh in SHIFTS_MM]:
            row = {}
            for deg in ANGLES:
                P = skin(rest, Wv, mats[deg], idx)
                f0, c0, l0 = defects(local_faces, P)
                row["flex%d" % deg] = {"folded": f0, "self_intersecting": c0, "intersection_length_mm": l0}
            side_rep["variants"][name] = row
        P0 = rest[idx]
        side_rep["rest"] = dict(zip(("folded", "self_intersecting", "intersection_length_mm"), defects(local_faces, P0)))
        best = min((k for k in side_rep["variants"] if k.startswith("b_")),
                   key=lambda k: sum(v["intersection_length_mm"] + v["folded"] for v in side_rep["variants"][k].values()))
        side_rep["best_smooth"] = best

        # (c) subdivide the crease in memory
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bandset = set(band.tolist())
        big = [f for f in bm.faces if any(v.index in bandset for v in f.verts)
               and f.calc_area() * (Mw[0, 0] ** 2) * 1e6 >= SUBDIV_MIN_AREA_MM2]
        edges = list({e for f in big for e in f.edges})
        n_before_v = len(bm.verts)
        tri_before = sum(len(f.verts) - 2 for f in bm.faces)
        res = bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
        # new BMVerts carry STALE indices until index_update: positions read in
        # iteration order and faces/weights read by .index then disagree
        bm.verts.index_update()
        bm.verts.ensure_lookup_table()
        new_verts = [v for v in res["geom_inner"] if isinstance(v, bmesh.types.BMVert)]
        # an edge split beside an unsplit face leaves that face an n-gon with a
        # collinear corner: triangulate everything touched, so the fold and
        # overlap tests read real triangles (the first pass counted >1,000
        # artefact "intersections" from those n-gons)
        touched = {f for v in new_verts for f in v.link_faces}
        bmesh.ops.triangulate(bm, faces=list(touched))
        bm.verts.index_update()
        bm.faces.index_update()
        bm.verts.ensure_lookup_table()
        if [v.index for v in bm.verts] != list(range(len(bm.verts))):
            raise SystemExit("bmesh vertex indices are not the iteration order")
        tri_after = sum(len(f.verts) - 2 for f in bm.faces)
        co2 = np.array([np.array(v.co) for v in bm.verts]) @ Mw[:3, :3].T + Mw[:3, 3]
        W2 = dict(W)
        # new vertices take the mean weights of their WEIGHTED neighbours,
        # repeated until every one has weights: a grid-fill centre vertex has
        # only new neighbours, and on the first pass (neighbours restricted to
        # original vertices) it got none -- LBS then left it at rest while the
        # arm bent, which manufactured ~200 mm of "intersection"
        todo = [v for v in bm.verts if v.index >= n_before_v]
        for _round in range(20):
            left = []
            for v in todo:
                nb = [e.other_vert(v) for e in v.link_edges if e.other_vert(v).index in W2]
                if not nb:
                    left.append(v)
                    continue
                acc = {}
                for o in nb:
                    for g, w in W2[o.index].items():
                        acc[g] = acc.get(g, 0.0) + w / len(nb)
                W2[v.index] = acc
            if not left:
                break
            todo = left
        missing = [v.index for v in bm.verts if v.index not in W2]
        if missing:
            raise SystemExit("%d subdivided vertices could not be weighted" % len(missing))
        dist2 = np.linalg.norm(co2 - joint, axis=1) * 1000.0
        near2 = set(np.where(dist2 < MEASURE_MM)[0].tolist())
        faces2 = [tuple(v.index for v in f.verts) for f in bm.faces if all(v.index in near2 for v in f.verts)]
        idx2 = sorted(near2)
        rm2 = {v: k for k, v in enumerate(idx2)}
        lf2 = [tuple(rm2[v] for v in f) for f in faces2]
        station2 = (co2 - joint) @ axis * 1000.0
        pair2 = np.array([W2[i].get(upper, 0.0) + W2[i].get(lower, 0.0) for i in range(len(co2))])
        band2 = np.where((pair2 > PAIR_MIN) & (dist2 < BAND_MM))[0]
        hw, sh = (float(x) for x in best.replace("b_smooth_hw", "").split("_shift"))
        W2s = dict(W2)
        u, l = split_weights(station2[band2], pair2[band2], hw, sh)
        for k, i in enumerate(band2):
            d = dict(W2[i])
            d[upper], d[lower] = float(u[k]), float(l[k])
            W2s[i] = d
        sub = {"faces_split": len(big), "triangles_added": int(tri_after - tri_before),
               "triangles_total_after": int(report["triangles_now"] + tri_after - tri_before)}
        sub["rest"] = dict(zip(("folded", "self_intersecting", "intersection_length_mm"), defects(lf2, co2[idx2])))
        for label, Wv in (("c_subdiv_current_weights", W2), ("c_subdiv_best_smooth", W2s)):
            row = {}
            for deg in ANGLES:
                P = skin(co2, Wv, mats[deg], idx2)
                f0, c0, l0 = defects(lf2, P)
                row["flex%d" % deg] = {"folded": f0, "self_intersecting": c0, "intersection_length_mm": l0}
            sub[label] = row
        bm.free()
        side_rep["subdivision"] = sub
        report["sides"][side] = side_rep
        print(side, "rest", json.dumps(side_rep["rest"]), json.dumps({k: side_rep["variants"][k] for k in ("a_current", best)}), json.dumps(sub), flush=True)
    report["reading_rule"] = ("weighting cause: some b_ variant clears most of a_current's defects on the same "
                              "topology; topology cause: only the c_ variants do; neither: both persist")
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    Path(a["out"]).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print("<<<ELBOW_CAUSE_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
