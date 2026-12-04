"""Posed-deformation metrics over a FIXED, INDEPENDENT vertex/triangle set
(READ ONLY; the blend is opened in memory and never saved).

Stage args: --blend <path> --regions <regions.json> --out <json>
            [--avatar lord-z] [--no-gate]

WHY THIS EXISTS. The gate classifies a vertex by its DOMINANT bone, so a
weight change that makes the palm dominant on a vertex removes that vertex
from the very measurement it was failing (bridge_triangles_measured
3908 -> 3649 on hr1b). Everything here is taken over the sets recorded in
the regions file and never re-derived from weights:

  * frozen_reference.hand_polygons  the ORIGINAL 3908 hand triangles
  * labels / geometric_owner        independent regions (mesh + landmarks)
  * frozen_reference.owner          the reference gate owners, frozen

Per pose (curl grades, the eight gestures, pinch/grip/object_hold):
  * edge stretch, by region kind (FINGER / WEB / PALM+other)
  * neighbourhood-deviation spike growth, by region kind
  * crease growth on interior edges of the fixed polygons
  * self-intersections of the fixed triangles: total, and cross-digit and
    distal cross-digit under (I) the INDEPENDENT owners and (F) the FROZEN
    reference owners; the gate's own weight-derived numbers (G) come from
    `HandSkin.measure` so this stage reproduces them for the reference.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from blender_scripts.authoring.hand.hr_probe import load, weights_digest  # noqa: E402
from blender_scripts.authoring.motion import deform as deform_mod  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402
from factory.motion import pinchboards, sweep as sweep_mod, topology  # noqa: E402

KIND = {"FINGER": 1, "WEB": 2, "PALM": 3}
KIND_NAME = {1: "FINGER", 2: "WEB", 3: "PALM"}
CURL_POSE_GRADES = (0.5, 1.0)


class Fixed:
    """Everything that does not depend on the weights or the pose."""

    def __init__(self, skin, mesh, regions):
        data = mesh.data
        n = len(data.vertices)
        self.n = n
        self.labels = regions["labels"]
        self.kind = np.zeros(n, dtype=np.int8)
        for v, lab in self.labels.items():
            self.kind[int(v)] = KIND[lab.split(":")[0]]
        polys = regions["frozen_reference"]["hand_polygons"]
        self.faces = [list(data.polygons[p].vertices) for p in polys]
        self.tris = topology.triangulate(self.faces)
        edges = set()
        edge_faces = {}
        for fi, face in enumerate(self.faces):
            for k in range(len(face)):
                a, b = face[k], face[(k + 1) % len(face)]
                key = (a, b) if a < b else (b, a)
                edges.add(key)
                edge_faces.setdefault(key, []).append(fi)
        self.edges = np.array(sorted(edges), dtype=np.int64)
        self.interior = [(k, v[0], v[1]) for k, v in edge_faces.items()
                         if len(v) == 2]
        self.rest = np.array([list(v) for v in skin.rest], dtype=np.float64)
        d = self.rest[self.edges[:, 0]] - self.rest[self.edges[:, 1]]
        self.rest_len = np.linalg.norm(d, axis=1)
        k0, k1 = self.kind[self.edges[:, 0]], self.kind[self.edges[:, 1]]
        ekind = np.full(len(self.edges), 3, dtype=np.int8)
        ekind[(k0 == 1) & (k1 == 1)] = 1
        ekind[(k0 == 2) | (k1 == 2)] = 2
        self.ekind = ekind
        # spike neighbourhood (whole mesh adjacency)
        nb = {}
        for e in data.edges:
            a, b = e.vertices
            nb.setdefault(a, []).append(b)
            nb.setdefault(b, []).append(a)
        members = sorted({v for f in self.faces for v in f}
                         | {int(v) for v in self.labels})
        self.spike_v = np.array(members, dtype=np.int64)
        self.nb = nb
        # independent owner map and fractions (regions file)
        geo = regions["geometric_owner"]
        t_own = regions["t_owner"]
        self.owner_I = {}
        self.frac_I = {}
        for v, lab in self.labels.items():
            if lab.startswith("FINGER"):
                self.owner_I[int(v)] = geo[v]
                self.frac_I[int(v)] = t_own[v]
        # frozen reference gate owners + fractions from the digit axes
        self.owner_F = {}
        self.frac_F = {}
        for v, o in regions["frozen_reference"]["owner"].items():
            side, digit = o.split(":")
            self.owner_F[int(v)] = o
            axis = skin.digit_axis.get((side, digit))
            if axis:
                start, direction, length = axis
                self.frac_F[int(v)] = float(
                    (skin.rest[int(v)] - start).dot(direction) / length)
        self.region_rows = regions
        # vertices whose position is needed for a pose
        need = set(members)
        for v in members:
            need.update(nb.get(v, ()))
        self.need = np.array(sorted(need), dtype=np.int64)
        self.slot = -np.ones(n, dtype=np.int64)
        self.slot[self.need] = np.arange(len(self.need))
        self.bvh_polys = [tuple(t) for t, _f in self.tris]


def lbs_arrays(skin, need, bone_names):
    bidx = {b: i for i, b in enumerate(bone_names)}
    vi, bi, wv = [], [], []
    for slot, v in enumerate(need):
        for bone, w in skin.influences[int(v)]:
            if bone in bidx:
                vi.append(slot)
                bi.append(bidx[bone])
                wv.append(w)
    return (np.array(vi), np.array(bi), np.array(wv))


def pose_points(fx, arrays, armature, mesh, bone_names):
    mats = deform_mod._skin_matrices(armature, mesh)
    M = np.stack([np.array(mats[b]) for b in bone_names])
    vi, bi, wv = arrays
    co = np.ones((len(fx.need), 4))
    co[:, :3] = fx.rest[fx.need]
    contrib = np.einsum("kij,kj->ki", M[bi], co[vi]) * wv[:, None]
    out = np.zeros((len(fx.need), 4))
    np.add.at(out, vi, contrib)
    used = np.zeros(len(fx.need))
    np.add.at(used, vi, wv)
    used[used == 0] = 1.0
    pts = fx.rest.copy()
    pts[fx.need] = out[:, :3] / used[:, None]
    return pts


def spike(fx, pts, rest_dev):
    worst, worst_v = {1: 0.0, 2: 0.0, 3: 0.0}, {}
    for v in fx.spike_v:
        near = fx.nb.get(int(v))
        if not near:
            continue
        dev = np.linalg.norm(pts[v] - pts[near].mean(axis=0))
        growth = (dev - rest_dev[int(v)]) * 1000.0
        k = int(fx.kind[v]) or 3
        if growth > worst[k]:
            worst[k], worst_v[k] = growth, int(v)
    return ({KIND_NAME[k]: round(worst[k], 4) for k in worst},
            {KIND_NAME[k]: worst_v.get(k) for k in worst})


def face_normal(pts, face):
    a, b, c = pts[face[0]], pts[face[1]], pts[face[2]]
    n = np.cross(b - a, c - a)
    L = np.linalg.norm(n)
    return n / L if L > 0 else n


def crease(fx, pts, rest_ang):
    worst = {1: 0.0, 2: 0.0, 3: 0.0}
    over = 0
    for i, (key, f1, f2) in enumerate(fx.interior):
        n1, n2 = face_normal(pts, fx.faces[f1]), face_normal(pts, fx.faces[f2])
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(n1 @ n2)))))
        g = ang - rest_ang[i]
        k = int(fx.ekind_of(key))
        if g > worst[k]:
            worst[k] = g
        if g >= topology.CREASE_GROWTH_DEG:
            over += 1
    return ({KIND_NAME[k]: round(worst[k], 3) for k in worst}, over)


def stretch(fx, pts):
    d = pts[fx.edges[:, 0]] - pts[fx.edges[:, 1]]
    ratio = np.linalg.norm(d, axis=1) / np.maximum(fx.rest_len, 1e-9)
    out = {}
    for k in (1, 2, 3):
        r = ratio[fx.ekind == k]
        if len(r):
            out[KIND_NAME[k]] = {"max": round(float(r.max()), 4),
                                 "min": round(float(r.min()), 4),
                                 "p99": round(float(np.percentile(r, 99)), 4),
                                 "n_gt_1.5": int((r > 1.5).sum()),
                                 "n": int(len(r))}
    return out


def crossings(fx, pts, positions_list, tree_polys, owner, frac, keep=60):
    tree = BVHTree.FromPolygons(positions_list, tree_polys,
                                all_triangles=True, epsilon=0.0)
    pairs = sorted({(a, b) if a < b else (b, a)
                    for a, b in tree.overlap(tree) if a != b})
    res = topology.analyse_self_intersections(
        fx.faces, positions_list, owner, candidate_pairs=pairs,
        vertex_fraction=frac, keep=keep)
    return res


def make_ekind_lookup(fx):
    table = {}
    for i, (a, b) in enumerate(fx.edges.tolist()):
        table[(a, b)] = int(fx.ekind[i])
    fx.ekind_of = lambda key: table.get(key, 3)


def run_poses(anatomy, armature, hs_mod, bend_mode="elected"):
    """Yield (pose_id, description) after posing the armature. Mirrors
    hand_sweep.run / run_gestures / run_opposition exactly."""
    bends = {}

    def bend(side, digit):
        if (side, digit) not in bends:
            hs_mod._clear(armature)
            if (bend_mode == "anatomical"
                    and not hs_mod.is_opposable(anatomy, digit)):
                from blender_scripts.authoring.hand import hr2_bends
                bends[(side, digit)] = hr2_bends.anatomical_bend(
                    anatomy, armature, side, digit)
            else:
                bends[(side, digit)] = hs_mod.measure_bend(
                    anatomy, armature, side, digit)
            hs_mod._clear(armature)
        return bends[(side, digit)]

    for side in anatomy.sides:
        for digit in anatomy.digits_on(side):
            for grade in CURL_POSE_GRADES:
                hs_mod._clear(armature)
                hs_mod._pose_digit(anatomy, armature, side, digit, grade,
                                   bend(side, digit))
                bpy.context.view_layer.update()
                yield f"curl:{side}:{digit}:{grade}", {
                    "kind": "curl", "side": side, "digit": digit,
                    "grade": grade}
    for step in sweep_mod.gesture_plan(anatomy.digits, anatomy.sides):
        side, gesture = step["side"], step["gesture"]
        closed = [d for d in step["closed"] if d in anatomy.digits_on(side)]
        hs_mod._clear(armature)
        for digit in closed:
            hs_mod._pose_digit(anatomy, armature, side, digit, 1.0,
                               bend(side, digit))
        bpy.context.view_layer.update()
        yield f"gesture:{side}:{gesture}", {
            "kind": "gesture", "side": side, "gesture": gesture,
            "closed": closed}
    for side in anatomy.sides:
        digits = anatomy.digits_on(side)
        opposed = [d for d in digits if hs_mod.is_opposable(anatomy, d)]
        thumb = opposed[0]
        fingers = [d for d in digits if d != thumb]
        b = {d: bend(side, d) for d in fingers}
        hs_mod._clear(armature)
        b[thumb] = hs_mod.measure_bend_toward(
            anatomy, armature, side, thumb,
            hs_mod._tip_bone(anatomy, side, fingers[0]))
        hs_mod._clear(armature)
        for probe in pinchboards.OPPOSITION_PROBES:
            spec = pinchboards.resolve_probe(probe)
            closed = hs_mod.closed_digits(probe, spec, fingers)
            hs_mod._clear(armature)
            hs_mod._pose_digit_table(anatomy, armature, side, thumb,
                                     spec["curl"]["thumb"], b[thumb])
            for digit in closed:
                hs_mod._pose_digit_table(anatomy, armature, side, digit,
                                         spec["curl"]["finger"], b[digit])
            bpy.context.view_layer.update()
            yield f"opposition:{side}:{probe}", {
                "kind": "opposition", "side": side, "probe": probe,
                "closed": closed}
    hs_mod._clear(armature)


def digits_pair(between):
    return "+".join(sorted(between))


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--regions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--avatar", default="lord-z")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--bend", default="elected",
                    choices=("elected", "anatomical"),
                    help="finger curl driver: the harness election, or the "
                         "palm-normal election (hr2_bends)")
    a = ap.parse_args(argv)
    t0 = time.time()
    regions = json.load(open(a.regions, encoding="utf-8"))
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    fx = Fixed(skin, mesh, regions)
    make_ekind_lookup(fx)
    bone_names = [b.name for b in armature.data.bones]
    arrays = lbs_arrays(skin, fx.need, bone_names)
    # rest-state references
    rest_dev = {}
    for v in fx.spike_v:
        near = fx.nb.get(int(v))
        if near:
            rest_dev[int(v)] = float(np.linalg.norm(
                fx.rest[v] - fx.rest[near].mean(axis=0)))
    rest_ang = []
    for key, f1, f2 in fx.interior:
        n1 = face_normal(fx.rest, fx.faces[f1])
        n2 = face_normal(fx.rest, fx.faces[f2])
        rest_ang.append(math.degrees(math.acos(max(-1.0, min(
            1.0, float(n1 @ n2))))))
    per_pose = {}
    for pose_id, desc in run_poses(anatomy, armature, hs, a.bend):
        pts = pose_points(fx, arrays, armature, mesh, bone_names)
        plist = [tuple(p) for p in pts.tolist()]
        row = dict(desc)
        row["stretch"] = stretch(fx, pts)
        row["spike_mm"], row["spike_vertex"] = spike(fx, pts, rest_dev)
        row["crease_growth_deg"], row["creases_over_120"] = crease(
            fx, pts, rest_ang)
        for name, owner, frac in (("I", fx.owner_I, fx.frac_I),
                                  ("F", fx.owner_F, fx.frac_F)):
            r = crossings(fx, pts, plist, fx.bvh_polys, owner, frac)
            keep = {k: r[k] for k in (
                "self_intersections", "cross_digit_self_intersections",
                "distal_cross_digit_self_intersections",
                "worst_self_intersection_overlap_mm",
                "worst_distal_cross_digit_overlap_mm")}
            keep["distal_pairs"] = [
                {"between": e["between"], "overlap_mm": e["overlap_mm"]}
                for e in r["self_intersection_examples"]
                if e["above_the_crotch"]]
            keep["cross_pairs"] = sorted({
                digits_pair(e["between"]) for e in
                r["self_intersection_examples"] if e["cross_digit"]})
            row["owner_" + name] = keep
        if not a.no_gate:
            g = skin.measure(points=[deform_mod.Vector(p)
                                     for p in pts.tolist()])
            row["gate_replica"] = {k: g.get(k) for k in (
                "worst_edge_stretch", "spike_mm", "self_intersections",
                "cross_digit_self_intersections",
                "distal_cross_digit_self_intersections",
                "worst_distal_cross_digit_overlap_mm",
                "worst_crease_growth_deg", "creased_edges",
                "worst_face_area_ratio", "collapsed_faces")}
        per_pose[pose_id] = row
    # aggregate
    def agg(fn):
        vals = [fn(r) for r in per_pose.values()]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else None

    summary = {
        "stretch_max": {k: agg(lambda r, k=k: r["stretch"].get(k, {}).get("max"))
                        for k in ("FINGER", "WEB", "PALM")},
        "stretch_n_gt_1.5_max": {k: agg(lambda r, k=k: r["stretch"].get(k, {}).get("n_gt_1.5"))
                                 for k in ("FINGER", "WEB", "PALM")},
        "spike_mm_max": {k: agg(lambda r, k=k: r["spike_mm"][k])
                         for k in ("FINGER", "WEB", "PALM")},
        "crease_growth_deg_max": {k: agg(lambda r, k=k: r["crease_growth_deg"][k])
                                  for k in ("FINGER", "WEB", "PALM")},
        "creases_over_120_max": agg(lambda r: r["creases_over_120"]),
    }
    for name in ("I", "F"):
        key = "owner_" + name
        summary[key] = {
            "self_intersections_max": agg(lambda r: r[key]["self_intersections"]),
            "cross_digit_max": agg(lambda r: r[key]["cross_digit_self_intersections"]),
            "distal_cross_digit_total": sum(
                r[key]["distal_cross_digit_self_intersections"]
                for r in per_pose.values()),
            "worst_distal_overlap_mm": agg(
                lambda r: r[key]["worst_distal_cross_digit_overlap_mm"]),
            "poses_with_distal": sorted(
                p for p, r in per_pose.items()
                if r[key]["distal_cross_digit_self_intersections"]),
        }
    if not a.no_gate:
        summary["gate_replica_max"] = {
            k: agg(lambda r, k=k: r["gate_replica"].get(k))
            for k in ("worst_edge_stretch", "spike_mm",
                      "distal_cross_digit_self_intersections",
                      "worst_distal_cross_digit_overlap_mm",
                      "worst_crease_growth_deg")}
    result = {"bend_mode": a.bend, "blend": a.blend, "regions_sha256": regions["content_sha256"],
              "weights_sha256": weights_digest(mesh),
              "poses": len(per_pose), "seconds": round(time.time() - t0, 1),
              "hand_triangles_fixed": len(fx.tris),
              "summary": summary, "per_pose": per_pose}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    print("<<<HR2METRICS>>>" + json.dumps(summary, default=str)
          + "<<<END>>>")


if __name__ == "__main__":
    main()
