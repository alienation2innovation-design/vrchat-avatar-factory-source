"""geom3 shared library (needs Blender): fixed hand sets, custom-Fist posing,
posed-mesh metrics and the frozen-set proof for the hand GEOMETRY candidates.

Nothing here saves a file. The candidate scripts (geom3_a_smooth.py,
geom3_b_hypothenar.py, geom3_c_middleknuckle.py) do that, under the writer
lease, and call `write_stage_report` on the line after `save_as_mainfile`.

FIXED SETS (independent of weights and pose, from the regions-v2 file):
  hp       frozen_reference.hand_polygons (the ORIGINAL hand faces)
  labels   PALM / WEB / FINGER:<side>:<digit> per vertex
  segment  FINGER vertices split into Proximal / Intermediate / Distal by the
           nearest REST bone segment (geometry, not weights)

POSING. The custom Fist recipe of gesture-fix (total flexion per joint, deg,
from the imported bind: Index 105/80/50, Middle 75/85/70, Ring 105/85/65,
Little 130/75/45) is applied about the hinge the harness measures for every
digit (`hand_sweep.measure_bend`, the driver native-gestures/run1 used).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402

from blender_scripts.authoring.hand.hr_probe import load, weights_digest  # noqa: E402
from blender_scripts.authoring.motion import deform as deform_mod  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Ring", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")
CUSTOM_FIST = {"Index": (105, 80, 50), "Middle": (75, 85, 70),
               "Ring": (105, 85, 65), "Little": (130, 75, 45)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


class Ctx:
    """One loaded candidate plus the fixed hand sets."""

    def __init__(self, blend, regions_path, avatar="lord-z"):
        self.blend = str(blend)
        self.regions = json.load(open(regions_path, encoding="utf-8"))
        self.anatomy, self.arm, self.mesh, self.skin = load(self.blend, avatar)
        d = self.mesh.data
        self.n = len(d.vertices)
        self.co = self.coords()
        self.labels = {int(k): v for k, v in self.regions["labels"].items()}
        self.hp_gate = list(self.regions["frozen_reference"]["hand_polygons"])
        self.bone = {b.name: (np.array(b.head_local, float), np.array(b.tail_local, float))
                     for b in self.arm.data.bones}
        # HAND SKIN = every mesh polygon whose vertices are all labelled (regions-v2) to
        # one side and within 0.26 m of that side's Hand head, connected component
        # holding the fingers.  (The gate's frozen hand_polygons cover only the
        # digit-weighted skin and end INSIDE the palm; they are not the hand surface.)
        head = {s: self.bone[f"{s}Hand"][0] for s in SIDES}
        lab_ok = set()
        for v, l in self.labels.items():
            side = l.split(":")[1]
            if np.linalg.norm(self.co[v] - head[side]) <= 0.26:
                lab_ok.add(v)
        self.hp = [p.index for p in d.polygons if all(int(v) in lab_ok for v in p.vertices)]
        self.tris, self.tri_poly = [], []
        for p in self.hp:
            vs = list(d.polygons[p].vertices)
            for i in range(1, len(vs) - 1):
                self.tris.append((vs[0], vs[i], vs[i + 1]))
                self.tri_poly.append(p)
        self.tris = np.array(self.tris, dtype=np.int64)
        self.hv = np.array(sorted({int(v) for t in self.tris for v in t}), dtype=np.int64)
        # edges of the hand patch
        edge_faces = {}
        for fi, p in enumerate(self.hp):
            vs = d.polygons[p].vertices
            for i in range(len(vs)):
                a, b = vs[i], vs[(i + 1) % len(vs)]
                edge_faces.setdefault((min(a, b), max(a, b)), []).append(p)
        self.edge_faces = edge_faces
        self.interior = [(k, v[0], v[1]) for k, v in edge_faces.items() if len(v) == 2]
        self.boundary_v = sorted({v for k, f in edge_faces.items() if len(f) == 1 for v in k})
        self.nb = {}
        for e in d.edges:
            a, b = e.vertices
            self.nb.setdefault(a, set()).add(b)
            self.nb.setdefault(b, set()).add(a)
        self.side_of = {}
        self.kind_of = {}
        for v, l in self.labels.items():
            p = l.split(":")
            self.kind_of[v] = p[0]
            self.side_of[v] = p[1]
        # bones (armature space == mesh space here; asserted)
        assert np.allclose(np.array(self.mesh.matrix_world), np.eye(4))
        assert np.allclose(np.array(self.arm.matrix_world), np.eye(4))
        self.bone_names = [b.name for b in self.arm.data.bones]
        self.segment = self._segments()
        self.bends = {}
        for side in SIDES:
            for f in FINGERS:
                hs._clear(self.arm)
                self.bends[(side, f)] = hs.measure_bend(self.anatomy, self.arm, side, f)
                hs._clear(self.arm)
        bpy.context.view_layer.update()
        self.arrays = self._lbs_arrays()
        self.weld = self._weld()

    # -- fixed geometry helpers ---------------------------------------
    def coords(self):
        buf = np.empty(self.n * 3)
        self.mesh.data.vertices.foreach_get("co", buf)
        return buf.reshape(-1, 3).astype(np.float64)

    def _segments(self):
        seg = {}
        for v, l in self.labels.items():
            if not l.startswith("FINGER"):
                continue
            _k, side, f = l.split(":")
            if f == "Thumb":
                continue
            best = None
            for j in JOINTS:
                h, t = self.bone[f"{side}{f}{j}"]
                u = t - h
                s = np.clip(((self.co[v] - h) @ u) / (u @ u), 0.0, 1.0)
                dist = np.linalg.norm(self.co[v] - (h + s * u))
                # a vertex proximal of the Proximal head belongs to it; distal
                # of the Distal tail to Distal (clip handles both)
                if best is None or dist < best[0] - 1e-12:
                    best = (dist, j)
            seg[v] = best[1]
        return seg

    def _lbs_arrays(self):
        bidx = {b: i for i, b in enumerate(self.bone_names)}
        slot = {int(v): i for i, v in enumerate(self.hv)}
        vi, bi, wv = [], [], []
        for v in self.hv:
            for bone, w in self.skin.influences[int(v)]:
                if bone in bidx:
                    vi.append(slot[int(v)]); bi.append(bidx[bone]); wv.append(w)
        return np.array(vi), np.array(bi), np.array(wv)

    def _weld(self):
        key = np.round(self.co * 1e5).astype(np.int64)
        _, w = np.unique(key, axis=0, return_inverse=True)
        return w.ravel()

    # -- posing -------------------------------------------------------
    def pose(self, recipe=None, sides=SIDES, overrides=None):
        """Pose the armature: recipe = {finger: (a1,a2,a3)} deg; overrides =
        {(side, finger): (a1,a2,a3)}. Thumb stays at rest."""
        hs._clear(self.arm)
        for side in sides:
            for f in FINGERS:
                ang = (overrides or {}).get((side, f)) or (recipe or {}).get(f)
                if ang is None:
                    continue
                for j, a in zip(JOINTS, ang):
                    pb = self.arm.pose.bones.get(f"{side}{f}{j}")
                    hs._drive(pb, self.bends[(side, f)], float(a))
        bpy.context.view_layer.update()

    def posed(self, rest=None):
        """Posed coordinates of every vertex (non-hand vertices stay at rest)."""
        mats = deform_mod._skin_matrices(self.arm, self.mesh)
        M = np.stack([np.array(mats[b]) for b in self.bone_names])
        base = self.co if rest is None else rest
        vi, bi, wv = self.arrays
        co = np.ones((len(self.hv), 4))
        co[:, :3] = base[self.hv]
        contrib = np.einsum("kij,kj->ki", M[bi], co[vi]) * wv[:, None]
        out = np.zeros((len(self.hv), 4))
        np.add.at(out, vi, contrib)
        used = np.zeros(len(self.hv))
        np.add.at(used, vi, wv)
        used[used == 0] = 1.0
        pts = base.copy()
        pts[self.hv] = out[:, :3] / used[:, None]
        return pts

    # -- metrics ------------------------------------------------------
    def tri_normals(self, pts):
        a, b, c = pts[self.tris[:, 0]], pts[self.tris[:, 1]], pts[self.tris[:, 2]]
        n = np.cross(b - a, c - a)
        L = np.linalg.norm(n, axis=1)
        return n / np.maximum(L, 1e-30)[:, None]

    def dihedral(self, pts, mask_fn=None):
        """Per interior edge dihedral between the two faces' normals (deg).
        Polygon normals from the triangle fan's FIRST triangle are used for
        the 4 quads; everything else is a triangle."""
        d = self.mesh.data
        first = {}
        for i, p in enumerate(self.tri_poly):
            first.setdefault(p, i)
        N = self.tri_normals(pts)
        out, ids = [], []
        for (k, f1, f2) in self.interior:
            if mask_fn is not None and not mask_fn(k):
                continue
            n1, n2 = N[first[f1]], N[first[f2]]
            out.append(math.degrees(math.acos(max(-1.0, min(1.0, float(n1 @ n2))))))
            ids.append(k)
        return np.array(out), ids

    def edge_kind(self, k):
        kinds = {self.kind_of.get(k[0]), self.kind_of.get(k[1])}
        if "WEB" in kinds:
            return "WEB"
        if kinds == {"FINGER"}:
            return "FINGER"
        return "PALM"

    def dihedral_stats(self, pts):
        ang, ids = self.dihedral(pts)
        res = {"interior_edges": int(len(ang)),
               "frac_gt25": round(float((ang > 25).mean()), 5),
               "frac_gt45": round(float((ang > 45).mean()), 5),
               "mean_deg": round(float(ang.mean()), 3),
               "pcts": {str(p): round(float(np.percentile(ang, p)), 2) for p in (50, 75, 90, 95, 99)}}
        by = {}
        kinds = np.array([self.edge_kind(k) for k in ids])
        for kd in ("FINGER", "WEB", "PALM"):
            a = ang[kinds == kd]
            if len(a):
                by[kd] = {"n": int(len(a)), "frac_gt25": round(float((a > 25).mean()), 5),
                          "p95": round(float(np.percentile(a, 95)), 2)}
        res["by_kind"] = by
        el = np.array([np.linalg.norm(pts[a] - pts[b]) * 1000 for (a, b) in self.edge_faces])
        res["mean_edge_mm"] = round(float(el.mean()), 4)
        return res

    def target_tris(self, side, finger):
        """Palm skin for `finger`: hand triangles wholly PALM/WEB of `side`, or
        in the Proximal segment of another (non-thumb) finger of `side`."""
        ok = set()
        for v, l in self.labels.items():
            p = l.split(":")
            if p[1] != side:
                continue
            if p[0] in ("PALM", "WEB"):
                ok.add(v)
            elif p[0] == "FINGER" and p[2] not in (finger, "Thumb") and self.segment.get(v) == "Proximal":
                ok.add(v)
        m = np.array([all(int(x) in ok for x in t) for t in self.tris])
        return m

    def pad_vertices(self, side, finger):
        return [v for v, l in self.labels.items()
                if l == f"FINGER:{side}:{finger}" and self.segment.get(v) == "Distal"]

    def gaps(self, pts, side, finger):
        m = self.target_tris(side, finger)
        tri = self.tris[m]
        verts = [tuple(p) for p in pts.tolist()]
        bvh = BVHTree.FromPolygons(verts, [tuple(t) for t in tri.tolist()], all_triangles=True, epsilon=0.0)
        pad = self.pad_vertices(side, finger)
        d = []
        for v in pad:
            loc, nrm, idx, dist = bvh.find_nearest(Vector(pts[v]))
            d.append(dist if dist is not None else 9.9)
        d = np.array(d) * 1000
        tip = self.arm.pose.bones[f"{side}{finger}Distal"].tail
        loc, nrm, idx, dist = bvh.find_nearest(tip)
        return {"pad_verts": len(pad), "min_gap_mm": round(float(d.min()), 2),
                "p10_gap_mm": round(float(np.percentile(d, 10)), 2),
                "tip_point_to_palm_mm": round(float(dist) * 1000, 2)}

    def owner_of_tri(self, t):
        labs = [self.labels.get(int(v)) for v in t]
        keys = []
        for l in labs:
            if l is None:
                keys.append("other")
                continue
            p = l.split(":")
            keys.append(f"{p[1]}:{p[2]}" if p[0] == "FINGER" else f"{p[1]}:Hand")
        vals, cnt = np.unique(keys, return_counts=True)
        return vals[cnt.argmax()] if cnt.max() >= 2 else keys[0]

    def crossings(self, pts, side=None):
        """Triangle/triangle overlaps of the FIXED hand triangles, welded
        adjacency excluded; per owner pair with plane penetration depth."""
        verts = [tuple(p) for p in pts.tolist()]
        tris = [tuple(t) for t in self.tris.tolist()]
        tree = BVHTree.FromPolygons(verts, tris, all_triangles=True, epsilon=0.0)
        pairs = sorted({(min(a, b), max(a, b)) for a, b in tree.overlap(tree) if a != b})
        owners = [self.owner_of_tri(t) for t in self.tris]
        out, by, depth, rows = 0, {}, {}, []
        for a, b in pairs:
            wa, wb = set(self.weld[self.tris[a]]), set(self.weld[self.tris[b]])
            if wa & wb:
                continue
            oa, ob = owners[a], owners[b]
            if side and not (oa.startswith(side) or ob.startswith(side)):
                continue
            A = pts[self.tris[a]]; B = pts[self.tris[b]]
            n1 = np.cross(A[1] - A[0], A[2] - A[0]); n1 /= max(np.linalg.norm(n1), 1e-30)
            n2 = np.cross(B[1] - B[0], B[2] - B[0]); n2 /= max(np.linalg.norm(n2), 1e-30)

            def pen(P, Q, n):
                dv = (P - Q[0]) @ n
                return float(min(dv.max(), -dv.min())) if (dv.max() > 0 and dv.min() < 0) else 0.0
            p = max(pen(A, B, n2), pen(B, A, n1)) * 1000
            k = " x ".join(sorted([oa, ob]))
            out += 1
            by[k] = by.get(k, 0) + 1
            depth[k] = max(depth.get(k, 0.0), p)
            rows.append({"a": int(a), "b": int(b), "key": k, "pen_mm": round(p, 3),
                         "verts": sorted({int(v) for v in list(self.tris[a]) + list(self.tris[b])}),
                         "centroid_mm": [round(float(x) * 1000, 2) for x in np.vstack([A, B]).mean(0)]})
        return {"pairs": out, "by_owner_pair": by,
                "max_pen_mm": {k: round(v, 3) for k, v in depth.items()}, "rows": rows}


# --------------------------------------------------------------------- freeze proof
def _h(chunks):
    d = hashlib.sha256()
    for c in chunks:
        d.update(c if isinstance(c, bytes) else str(c).encode())
    return d.hexdigest()


def full_snapshot():
    """Everything a hand-geometry candidate must not change outside its touched
    vertices, per object. Arrays are kept (not just hashes) so the diff can be
    taken PER VERTEX."""
    snap = {}
    for o in bpy.data.objects:
        rec = {"type": o.type,
               "matrix_world": [round(c, 6) for r in o.matrix_world for c in r],
               "parent": o.parent.name if o.parent else None,
               "modifiers": [m.name for m in o.modifiers]}
        if o.type == "MESH":
            d = o.data
            names = {g.index: g.name for g in o.vertex_groups}
            n = len(d.vertices)
            co = np.empty(n * 3); d.vertices.foreach_get("co", co)
            rec["coords"] = co.reshape(-1, 3).copy()
            rec["topology"] = _h(struct.pack("<i", i) for p in d.polygons for i in p.vertices)
            rec["poly_material"] = _h(struct.pack("<i", p.material_index) for p in d.polygons)
            uvs = {}
            for u in d.uv_layers:
                buf = np.empty(len(u.data) * 2); u.data.foreach_get("uv", buf)
                uvs[u.name] = buf.reshape(-1, 2).copy()
            rec["uv"] = uvs
            keys = {}
            if d.shape_keys:
                for k in d.shape_keys.key_blocks:
                    buf = np.empty(len(k.data) * 3); k.data.foreach_get("co", buf)
                    keys[k.name] = buf.reshape(-1, 3).copy()
            rec["shape_keys"] = keys
            rec["key_meta"] = ({k.name: (k.value, k.relative_key.name, k.slider_min, k.slider_max, k.vertex_group, k.mute)
                                for k in d.shape_keys.key_blocks} if d.shape_keys else {})
            rec["vertex_groups"] = sorted(names.values())
            rec["materials"] = [m.name if m else None for m in d.materials]
            # loop -> vertex map for UV attribution
            lv = np.empty(len(d.loops), dtype=np.int64); d.loops.foreach_get("vertex_index", lv)
            rec["loop_vertex"] = lv
            w = {}
            for v in d.vertices:
                w[v.index] = {names[e.group]: float(e.weight) for e in v.groups if e.group in names}
            rec["weights"] = w
        elif o.type == "ARMATURE":
            rec["bones"] = {b.name: {"head": np.array(b.head_local, float), "tail": np.array(b.tail_local, float),
                                     "matrix_local": np.array([list(r) for r in b.matrix_local], float),
                                     "roll_matrix": np.array([list(r) for r in b.matrix], float),
                                     "parent": b.parent.name if b.parent else None,
                                     "connect": b.use_connect, "deform": b.use_deform}
                            for b in o.data.bones}
        snap[o.name] = rec
    return snap


def freeze_proof(s0, s1, touched_by_object):
    """Diff two full snapshots. `touched_by_object` = {object name: set(vertex ids)
    the candidate was allowed to move}. Returns (report, violations)."""
    rep, bad = {"objects_added": sorted(set(s1) - set(s0)), "objects_removed": sorted(set(s0) - set(s1)),
                "per_object": {}}, []
    if rep["objects_added"] or rep["objects_removed"]:
        bad.append("objects added/removed")
    for name in sorted(set(s0) & set(s1)):
        a, b = s0[name], s1[name]
        r = {}
        for k in ("type", "matrix_world", "parent", "modifiers", "topology", "poly_material",
                  "vertex_groups", "materials", "key_meta"):
            if a.get(k) != b.get(k):
                r[k + "_differs"] = True
                bad.append(f"{name}.{k}")
        if a["type"] == "MESH":
            touched = touched_by_object.get(name, set())
            tv = np.zeros(len(a["coords"]), bool)
            if touched:
                tv[list(touched)] = True
            dco = np.abs(a["coords"] - b["coords"]).max(axis=1)
            moved = dco > 0
            outside = moved & ~tv
            r["coords_moved_total"] = int(moved.sum())
            r["coords_moved_outside_touched"] = int(outside.sum())
            r["coords_outside_hash_identical"] = _h([a["coords"][~tv].tobytes()]) == _h([b["coords"][~tv].tobytes()])
            r["max_move_mm"] = round(float(np.linalg.norm(a["coords"] - b["coords"], axis=1).max()) * 1000, 5)
            if outside.any() or not r["coords_outside_hash_identical"]:
                bad.append(f"{name}: coordinates changed outside the touched set")
            # shape keys: identical outside touched; inside touched the DELTA
            # to Basis must be unchanged (the key moves with its vertex)
            ks = {}
            for kn in a["shape_keys"]:
                ka, kb = a["shape_keys"][kn], b["shape_keys"].get(kn)
                if kb is None:
                    bad.append(f"{name}: shape key {kn} lost")
                    continue
                out_same = bool(np.array_equal(ka[~tv], kb[~tv]))
                ba, bb = a["shape_keys"]["Basis"], b["shape_keys"]["Basis"]
                d_same = float(np.abs((ka - ba)[tv] - (kb - bb)[tv]).max()) if tv.any() else 0.0
                ks[kn] = {"outside_identical": out_same, "delta_to_basis_change_mm_inside": round(d_same * 1000, 7)}
                if not out_same or d_same > 1e-7:
                    bad.append(f"{name}: shape key {kn} changed beyond the touched set")
            basis_vs_co = float(np.abs(b["shape_keys"]["Basis"] - b["coords"]).max()) if "Basis" in b["shape_keys"] else None
            r["shape_keys_checked"] = len(ks)
            r["shape_keys_all_ok"] = all(v["outside_identical"] and v["delta_to_basis_change_mm_inside"] < 1e-4 for v in ks.values())
            r["basis_matches_coordinates_mm"] = None if basis_vs_co is None else round(basis_vs_co * 1000, 6)
            # UV: loops of untouched vertices identical; touched loops must be identical too (UVs never move)
            for un in a["uv"]:
                same = bool(np.array_equal(a["uv"][un], b["uv"].get(un)))
                r.setdefault("uv_identical", {})[un] = same
                if not same:
                    bad.append(f"{name}: UV layer {un} changed")
            # weights: per vertex
            wchg = [v for v in a["weights"] if a["weights"][v] != b["weights"].get(v)]
            r["weights_changed_total"] = len(wchg)
            r["weights_changed_outside_touched"] = len([v for v in wchg if v not in touched])
            if r["weights_changed_outside_touched"]:
                bad.append(f"{name}: weights changed outside the touched set")
            r["touched_vertices"] = len(touched)
        elif a["type"] == "ARMATURE":
            moved = []
            worst_ht = worst_m = worst_roll = 0.0
            for bn, x in a["bones"].items():
                y = b["bones"].get(bn)
                if y is None or x["parent"] != y["parent"] or x["connect"] != y["connect"] or x["deform"] != y["deform"]:
                    moved.append(bn); continue
                ht = max(np.abs(x["head"] - y["head"]).max(), np.abs(x["tail"] - y["tail"]).max())
                mm = np.abs(x["matrix_local"] - y["matrix_local"]).max()
                rl = np.abs(x["roll_matrix"] - y["roll_matrix"]).max()
                worst_ht, worst_m, worst_roll = max(worst_ht, ht), max(worst_m, mm), max(worst_roll, rl)
                if not (np.array_equal(x["head"], y["head"]) and np.array_equal(x["tail"], y["tail"])
                        and np.array_equal(x["matrix_local"], y["matrix_local"])):
                    moved.append(bn)
            r["bones_total"] = len(a["bones"])
            r["bones_bit_identical"] = len(a["bones"]) - len(moved)
            r["bones_not_identical"] = moved
            r["max_head_tail_diff_m"] = float(worst_ht)
            r["max_matrix_local_diff"] = float(worst_m)
            r["max_bone_matrix_diff"] = float(worst_roll)
            if moved:
                bad.append(f"bones not bit-identical: {moved}")
        rep["per_object"][name] = r
    return rep, bad


def shift_all_keys(mesh_data, delta):
    """Move EVERY shape key block by `delta` (n x 3) so keys travel with their
    vertices; Basis included (a Basis left behind diverges from coordinates)."""
    if not mesh_data.shape_keys:
        return
    for kb in mesh_data.shape_keys.key_blocks:
        buf = np.empty(len(kb.data) * 3)
        kb.data.foreach_get("co", buf)
        kb.data.foreach_set("co", (buf.reshape(-1, 3) + delta).ravel())


def set_coords(mesh_obj, new_co):
    """Set object-mode coordinates AND move every shape key by the same delta."""
    d = mesh_obj.data
    old = np.empty(len(d.vertices) * 3)
    d.vertices.foreach_get("co", old)
    old = old.reshape(-1, 3)
    delta = new_co - old
    d.vertices.foreach_set("co", new_co.ravel())
    shift_all_keys(d, delta)
    d.update()
    return delta


def write_lf_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
        f.write("\n")


# --------------------------------------------------------------------- smoothing
def hand_adjacency(ctx):
    """Graph of the hand patch only (edges of the fixed hand polygons)."""
    nbr = {int(v): set() for v in ctx.hv}
    for (a, b) in ctx.edge_faces:
        nbr[a].add(b)
        nbr[b].add(a)
    return {v: sorted(s) for v, s in nbr.items()}


def hop_from(ctx, nbr, sources, limit=6):
    dist = {int(s): 0 for s in sources}
    frontier = list(dist)
    for h in range(1, limit + 1):
        nxt = []
        for v in frontier:
            for w in nbr[v]:
                if w not in dist:
                    dist[w] = h
                    nxt.append(w)
        frontier = nxt
    return dist


def digit_param(ctx, v, side, finger):
    """(nearest rest bone segment name, raw parameter along that segment, its
    length) for a vertex of digit `finger` (thumb included)."""
    best = None
    for j in JOINTS:
        h, t = ctx.bone[f"{side}{finger}{j}"]
        u = t - h
        s_raw = ((ctx.co[v] - h) @ u) / (u @ u)
        s = float(np.clip(s_raw, 0.0, 1.0))
        dist = float(np.linalg.norm(ctx.co[v] - (h + s * u)))
        if best is None or dist < best[0] - 1e-12:
            best = (dist, j, float(s_raw), float(np.linalg.norm(u)))
    return best[1], best[2], best[3]


def smoothing_weights(ctx, nbr, boundary_ramp=3, tip_from=0.55, joint_mm=3.5, pin_webs=True):
    """Per-vertex movement weight in [0,1] over ctx.hv, and the reasons for 0.
    0 = pinned: patch boundary (wrist seam), fingertip caps incl. nails (Distal
    bone parameter >= tip_from), joint bands (within joint_mm along the digit
    axis of any joint head of the digit). Weight rises linearly with graph
    distance from the boundary."""
    w = {int(v): 1.0 for v in ctx.hv}
    why = {"boundary": set(), "tip": set(), "joint": set(), "web": set()}
    hop = hop_from(ctx, nbr, ctx.boundary_v, limit=boundary_ramp)
    for v, h in hop.items():
        w[v] = min(w[v], h / float(boundary_ramp))
    for v in ctx.boundary_v:
        why["boundary"].add(int(v))
        w[int(v)] = 0.0
    for v in ctx.hv:
        v = int(v)
        p = ctx.labels.get(v, "").split(":")
        if p[0] == "WEB" and pin_webs:
            w[v] = 0.0
            why["web"].add(v)
            continue
        if p[0] != "FINGER":
            continue
        side, f = p[1], p[2]
        seg, s_raw, blen = digit_param(ctx, v, side, f)
        if seg == "Distal" and s_raw >= tip_from:
            w[v] = 0.0
            why["tip"].add(v)
        for j in JOINTS:
            h, t = ctx.bone[f"{side}{f}{j}"]
            u = (t - h) / np.linalg.norm(t - h)
            if abs(float((ctx.co[v] - h) @ u)) * 1000 <= joint_mm:
                w[v] = 0.0
                why["joint"].add(v)
    return w, why


def vertex_normals(ctx, co):
    a, b, c = co[ctx.tris[:, 0]], co[ctx.tris[:, 1]], co[ctx.tris[:, 2]]
    fn = np.cross(b - a, c - a)
    vn = np.zeros_like(co)
    for k in range(3):
        np.add.at(vn, ctx.tris[:, k], fn)
    L = np.linalg.norm(vn, axis=1)
    return vn / np.maximum(L, 1e-30)[:, None]


def signed_volume(ctx, co):
    """Divergence-theorem volume of the hand triangles about the origin. With
    the boundary held fixed, the DIFFERENCE between two states is exactly the
    enclosed volume between the two surfaces."""
    a, b, c = co[ctx.tris[:, 0]], co[ctx.tris[:, 1]], co[ctx.tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def taubin_normal(ctx, nbr, w, lam, mu, iters, mode="normal"):
    """Volume-preserving (Taubin lambda|mu) smoothing of the movable vertices.
    mode normal: each vertex moves only ALONG ITS OWN NORMAL by the normal
    component of the umbrella displacement (tangent-plane smoothing: the
    triangulation is not re-spaced); mode full: the plain Taubin umbrella."""
    co = ctx.co.copy()
    mv = [v for v in w if w[v] > 0.0]
    wv = np.array([w[v] for v in mv])
    nb = [np.array(nbr[v]) for v in mv]
    for _ in range(iters):
        for step in (lam, mu):
            vn = vertex_normals(ctx, co)
            new = co.copy()
            for k, v in enumerate(mv):
                lap = co[nb[k]].mean(axis=0) - co[v]
                if mode == "normal":
                    lap = (lap @ vn[v]) * vn[v]
                new[v] = co[v] + step * wv[k] * lap
            co = new
    return co


def umbrella_noise(ctx, nbr, co, ids):
    """|normal component of the umbrella Laplacian| (mm) over `ids`."""
    vn = vertex_normals(ctx, co)
    out = []
    for v in ids:
        lap = co[nbr[v]].mean(axis=0) - co[v]
        out.append(abs(float(lap @ vn[v])) * 1000)
    return np.array(out)


def hc_smooth(ctx, nbr, w, iters, alpha=0.5, beta=0.5):
    """Vollmer HC-Laplacian (shrinkage-compensated): the correction b pulls the
    smoothed point back toward the ORIGINAL and the previous position, so the
    surface cannot drift far from where it was. Weighted by w (0 = pinned)."""
    o = ctx.co.copy()
    x = ctx.co.copy()
    mv = [v for v in w if w[v] > 0.0]
    wv = np.array([w[v] for v in mv])
    nb = {v: np.array(nbr[v]) for v in mv}
    allv = sorted(set(mv) | {n for v in mv for n in nbr[v]})
    for _ in range(iters):
        q = x.copy()
        for v in allv:
            q[v] = x[np.array(nbr[v])].mean(axis=0)
        b = q - (alpha * o + (1.0 - alpha) * x)
        new = x.copy()
        for k, v in enumerate(mv):
            nx = q[v] - (beta * b[v] + (1.0 - beta) * b[nb[v]].mean(axis=0))
            new[v] = x[v] + wv[k] * (nx - x[v])
        x = new
    return x


def surface_deviation(ctx, new_co, ids=None):
    """Geometric (not parametric) deviation: distance from each new vertex to the
    ORIGINAL hand surface and from each original vertex to the NEW surface (mm).
    Tangential sliding inside the surface costs nothing here, which is the point."""
    tris = [tuple(t) for t in ctx.tris.tolist()]
    b_old = BVHTree.FromPolygons([tuple(p) for p in ctx.co.tolist()], tris, all_triangles=True, epsilon=0.0)
    b_new = BVHTree.FromPolygons([tuple(p) for p in new_co.tolist()], tris, all_triangles=True, epsilon=0.0)
    ids = [int(v) for v in (ctx.hv if ids is None else ids)]
    if not ids:
        return {"new_to_old_max_mm": 0.0, "old_to_new_max_mm": 0.0, "hausdorff_mm": 0.0, "p95_mm": 0.0}
    d1, d2 = [], []
    for v in ids:
        r = b_old.find_nearest(Vector(new_co[v]))
        d1.append(r[3] if r[3] is not None else 0.0)
        r = b_new.find_nearest(Vector(ctx.co[v]))
        d2.append(r[3] if r[3] is not None else 0.0)
    d1, d2 = np.array(d1) * 1000, np.array(d2) * 1000
    return {"new_to_old_max_mm": round(float(d1.max()), 3), "old_to_new_max_mm": round(float(d2.max()), 3),
            "hausdorff_mm": round(float(max(d1.max(), d2.max())), 3),
            "p95_mm": round(float(np.percentile(np.concatenate([d1, d2]), 95)), 3)}


def tri_quality(ctx, co):
    a, b, c = co[ctx.tris[:, 0]], co[ctx.tris[:, 1]], co[ctx.tris[:, 2]]
    def ang(p, q, r):
        u, v = q - p, r - p
        return np.degrees(np.arccos(np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-30), -1, 1)))
    A, B, C = ang(a, b, c), ang(b, c, a), ang(c, a, b)
    mn = np.minimum(np.minimum(A, B), C)
    return {"mean_min_angle_deg": round(float(mn.mean()), 3), "frac_min_angle_lt15": round(float((mn < 15).mean()), 4)}


def normal_filter_update(ctx, w, filt_iters=3, sigma_deg=40.0, upd_iters=15, cap_mm=None, blend=1.0):
    """Feature-preserving normal filtering + vertex update (Sun et al. 2007).
    1. face normals are averaged over the vertex-sharing faces, weighted by area
       and a bilateral term exp(-(angle/sigma)^2) (edges sharper than ~sigma are kept);
    2. vertices are relaxed so the faces' normals approach the filtered normals:
       x_i += w_i/|F_i| * sum_f n'_f (n'_f . (c_f - x_i)).  The update moves a vertex
       ALONG the filtered normals only, so nothing slides tangentially and pinned
       vertices (w=0) never move.  cap_mm soft-clamps the per-vertex displacement."""
    tris = ctx.tris
    nt = len(tris)
    vf = {}
    for f, t in enumerate(tris):
        for v in t:
            vf.setdefault(int(v), []).append(f)
    # face adjacency by shared vertex
    fnb = []
    for f, t in enumerate(tris):
        s = set()
        for v in t:
            s.update(vf[int(v)])
        s.discard(f)
        fnb.append(np.array(sorted(s)))
    co0 = ctx.co.copy()
    x = co0.copy()
    sig = np.radians(sigma_deg)

    def face_geom(x):
        a, b, c = x[tris[:, 0]], x[tris[:, 1]], x[tris[:, 2]]
        n = np.cross(b - a, c - a)
        A = 0.5 * np.linalg.norm(n, axis=1)
        n = n / np.maximum(2 * A, 1e-30)[:, None]
        return n, A, (a + b + c) / 3.0

    n0, A0, _ = face_geom(x)
    nf = n0.copy()
    for _ in range(filt_iters):
        new = nf.copy()
        for f in range(nt):
            g = fnb[f]
            ang = np.arccos(np.clip(nf[g] @ nf[f], -1, 1))
            wt = A0[g] * np.exp(-(ang / sig) ** 2)
            v = (wt[:, None] * nf[g]).sum(axis=0) + A0[f] * nf[f]
            L = np.linalg.norm(v)
            new[f] = v / L if L > 1e-12 else nf[f]
        nf = new
    wv = np.zeros(len(x))
    for v, ww in w.items():
        wv[v] = ww
    movable = [v for v in w if w[v] > 0.0]
    for _ in range(upd_iters):
        _n, _A, cen = face_geom(x)
        new = x.copy()
        for v in movable:
            fs = vf[v]
            acc = np.zeros(3)
            for f in fs:
                acc += nf[f] * (nf[f] @ (cen[f] - x[v]))
            new[v] = x[v] + wv[v] * acc / len(fs)
        x = new
    d = x - co0
    if cap_mm is not None:
        cap = cap_mm / 1000.0
        L = np.linalg.norm(d, axis=1)
        scale = np.where(L > 1e-12, cap * np.tanh(L / cap) / np.maximum(L, 1e-12), 1.0)
        d = d * scale[:, None]
    x = co0 + blend * d
    return x


def restore_volume(ctx, co, w):
    """Move the movable vertices along their normals by one common offset so the
    enclosed volume between old and new surfaces (boundary fixed) is zero."""
    dV = signed_volume(ctx, co) - signed_volume(ctx, ctx.co)
    vn = vertex_normals(ctx, co)
    a, b, c = co[ctx.tris[:, 0]], co[ctx.tris[:, 1]], co[ctx.tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    va = np.zeros(len(co))
    for k in range(3):
        np.add.at(va, ctx.tris[:, k], area / 3.0)
    wv = np.zeros(len(co))
    for v, ww in w.items():
        wv[v] = ww
    denom = float((va * wv).sum())
    t = -dV / denom if denom > 0 else 0.0
    out = co + (t * wv)[:, None] * vn
    return out, t


# --------------------------------------------------------------------- hypothenar bump
def palm_frame_np(ctx, side):
    from blender_scripts.authoring.hand.hr_thumb_probe import records
    from factory.motion import hand as hand_mod
    fr = hand_mod.palm_frame(records(ctx.arm, side))
    F, S, N = (np.array(fr[k], float) for k in ("F", "S", "N"))
    wrist = np.array(fr["wrist"], float)
    lk = ctx.bone[f"{side}LittleProximal"][0]
    ik = ctx.bone[f"{side}IndexProximal"][0]
    sgn = 1.0 if (lk - ik) @ S > 0 else -1.0
    return F, S * sgn, N, wrist       # U = toward the little finger


def hypothenar_bump(ctx, side, h_mm, centre_FUN_mm, radii_mm, nmin=0.15, nfull=0.6, web_rings=3):
    """Raise the palmar skin of the hypothenar by up to h_mm (peak) along the palm-frame normal N,
    weighted by hypothenar_field (elliptical raised-cosine falloff x palm-facing gate x taper away
    from the finger webs).  Returns (new_co, info)."""
    F, U, N, wrist = palm_frame_np(ctx, side)
    field = hypothenar_field(ctx, side, centre_FUN_mm, radii_mm, nmin, nfull, web_rings)
    co = ctx.co.copy()
    moved = {}
    for v, (fall, gate) in field.items():
        dv = h_mm / 1000.0 * fall * gate
        if dv <= 0:
            continue
        co[v] = ctx.co[v] + N * dv
        moved[v] = dv * 1000
    return co, {"moved": len(moved), "max_mm": max(moved.values()) if moved else 0.0, "ids": sorted(moved)}


def hypothenar_field(ctx, side, centre_FUN_mm, radii_mm, nmin=0.15, nfull=0.6, web_rings=3):
    """{vertex: (falloff, gate)} for PALM-labelled hand-skin vertices of `side` inside the
    elliptical support (rest), boundary excluded. falloff = raised cosine of the elliptical
    radius; gate = smoothstep of the rest normal facing the palm side."""
    F, U, N, wrist = palm_frame_np(ctx, side)
    vn = vertex_normals(ctx, ctx.co)
    bset = set(int(b) for b in ctx.boundary_v)
    cF, cU, _cN = centre_FUN_mm
    RF, RU = radii_mm
    nbr = hand_adjacency(ctx)
    webs = [int(v) for v in ctx.hv if ctx.labels.get(int(v), "").startswith("WEB") or ctx.labels.get(int(v), "").startswith("FINGER")]
    hop = hop_from(ctx, nbr, webs, limit=max(1, web_rings))
    out = {}
    for v in ctx.hv:
        v = int(v)
        if ctx.labels.get(v) != f"PALM:{side}" or v in bset:
            continue
        d = (ctx.co[v] - wrist) * 1000
        r = float(np.hypot((float(d @ F) - cF) / RF, (float(d @ U) - cU) / RU))
        if r >= 1.0:
            continue
        fall = 0.5 * (1.0 + np.cos(np.pi * r))
        # taper toward the webs / finger skin: a vertex k rings from them keeps k/web_rings of the change
        k = hop.get(v, web_rings + 1)
        t = min(1.0, k / float(web_rings)) if web_rings > 0 else 1.0
        t = t * t * (3 - 2 * t)
        g = float(np.clip((float(vn[v] @ N) - nmin) / (nfull - nmin), 0.0, 1.0))
        out[v] = (fall * t, g * g * (3 - 2 * g))
    return out


def raw_row(ctx, v):
    names = {g.index: g.name for g in ctx.mesh.vertex_groups}
    return {names[e.group]: float(e.weight) for e in ctx.mesh.data.vertices[v].groups if e.group in names}


def palm_owned_weights(ctx, side, field, strength=1.0):
    """New RAW vertex-group rows for the vertices of `field`: the weight held by the four
    fingers' bones (never the thumb, never Hand) is moved to the Hand bone by
    t = strength*falloff*gate.  The raw row sum is preserved exactly; Hand only gains.
    Returns {v: {bone: weight}} (only vertices that change)."""
    hand = f"{side}Hand"
    fingers = {f"{side}{f}{j}" for f in FINGERS for j in JOINTS}
    rows = {}
    for v, (fall, gate) in field.items():
        t = float(np.clip(strength * fall * gate, 0.0, 1.0))
        if t <= 0:
            continue
        old = raw_row(ctx, v)
        moved = sum(w for b, w in old.items() if b in fingers) * t
        if moved <= 1e-9:
            continue
        new = {b: (w * (1.0 - t) if b in fingers else w) for b, w in old.items()}
        new[hand] = new.get(hand, 0.0) + moved
        rows[v] = new
    return rows


def normalised_rows(rows):
    out = {}
    for v, r in rows.items():
        tot = sum(r.values()) or 1.0
        out[v] = sorted(((b, w / tot) for b, w in r.items() if w > 0), key=lambda kw: -kw[1])
    return out


def apply_influences_in_memory(ctx, rows):
    saved = {v: ctx.skin.influences[v] for v in rows}
    for v, r in normalised_rows(rows).items():
        ctx.skin.influences[v] = r
    ctx.arrays = ctx._lbs_arrays()
    return saved


def restore_influences_in_memory(ctx, saved):
    for v, r in saved.items():
        ctx.skin.influences[v] = r
    ctx.arrays = ctx._lbs_arrays()


def battery(c):
    """Deformation battery over fixed hand-skin edges/triangles, on the CURRENT coordinates:
    per pose the crossing pairs (hand triangles, welded adjacency excluded), the worst edge
    stretch ratio and p99 (posed/rest), edges over 1.5 and the smallest triangle area ratio.
    Poses: rest, custom Fist, Little/Ring/Middle/Index alone, both hands."""
    edges = np.array(sorted(c.edge_faces), dtype=np.int64)
    rest_len = np.linalg.norm(c.co[edges[:, 0]] - c.co[edges[:, 1]], axis=1)

    def area(P):
        a, b, cc = P[c.tris[:, 0]], P[c.tris[:, 1]], P[c.tris[:, 2]]
        return 0.5 * np.linalg.norm(np.cross(b - a, cc - a), axis=1)
    rest_area = area(c.co)
    rest_ang, _ids = c.dihedral(c.co)
    poses = {"rest": None, "fist": CUSTOM_FIST,
             "little105": {"Little": (105, 75, 45)}, "ring100": {"Ring": (100, 70, 45)},
             "middle90": {"Middle": (90, 60, 40)}, "index100": {"Index": (100, 60, 40)}}
    out = {}
    for name, rec in poses.items():
        c.pose(rec)
        P = c.posed()
        ratio = np.linalg.norm(P[edges[:, 0]] - P[edges[:, 1]], axis=1) / np.maximum(rest_len, 1e-9)
        ar = area(P) / np.maximum(rest_area, 1e-12)
        cx = c.crossings(P)
        pa, _i = c.dihedral(P)
        growth = pa - rest_ang
        out[name] = {"crease_growth_max_deg": round(float(growth.max()), 2), "edges_growth_gt60": int((growth > 60).sum()),
                     "pairs": cx["pairs"], "by": cx["by_owner_pair"],
                     "max_pen_mm": max(cx["max_pen_mm"].values() or [0.0]),
                     "edge_stretch_max": round(float(ratio.max()), 4), "edge_stretch_p99": round(float(np.percentile(ratio, 99)), 4),
                     "edges_gt_1.5": int((ratio > 1.5).sum()), "min_area_ratio": round(float(ar.min()), 4),
                     "tris_area_lt_0.15": int((ar < 0.15).sum())}
    c.pose()
    return out


def limit_edge_change(ctx, nbr, old, new, w, lo=0.85, hi=1.15, iters=10, abs_tol_mm=0.0):
    """Per-vertex line search: any moved vertex with an incident hand edge whose length ratio
    (new/old) leaves [lo, hi] has its displacement halved, repeated.  Keeps rest edges (and so
    the posed stretch ratios that divide by them) from collapsing or ballooning."""
    cur = new.copy()
    mv = [v for v in w if w[v] > 0 and np.abs(cur[v] - old[v]).max() > 0]
    for _ in range(iters):
        bad = []
        for v in mv:
            nb = np.array(nbr[v])
            lo_e = np.linalg.norm(old[nb] - old[v], axis=1)
            ne = np.linalg.norm(cur[nb] - cur[v], axis=1)
            r = ne / np.maximum(lo_e, 1e-9)
            if abs_tol_mm > 0:
                r = np.where(np.abs(ne - lo_e) <= abs_tol_mm / 1000.0, 1.0, r)
            if r.min() < lo or r.max() > hi:
                bad.append(v)
        if not bad:
            break
        for v in bad:
            cur[v] = old[v] + 0.5 * (cur[v] - old[v])
    return cur


BATTERY_POSES = {"rest": None, "fist": CUSTOM_FIST,
                 "little105": {"Little": (105, 75, 45)}, "ring100": {"Ring": (100, 70, 45)},
                 "middle90": {"Middle": (90, 60, 40)}, "index100": {"Index": (100, 60, 40)}}


def crossing_pair_set(c, poses=None):
    """{pose: set of (tri_a, tri_b)} for the hand triangles on the CURRENT coordinates."""
    out = {}
    for name, rec in (poses or BATTERY_POSES).items():
        c.pose(rec)
        cx = c.crossings(c.posed())
        out[name] = {(r["a"], r["b"]) for r in cx["rows"]}
    c.pose()
    return out


def crossing_guard(c, nbr, old, new, w, iters=8, poses=None):
    """Make the edit introduce NO crossing that the source did not already have: for every pose
    of the battery, the triangle pairs that cross on `new` but not on `old` have their six
    vertices' (and 1-rings') displacement halved; repeated until none remain (or iters).
    Returns (co, history)."""
    c.co = old.copy()
    base = crossing_pair_set(c, poses)
    cur = new.copy()
    hist = []
    for it in range(iters):
        c.co = cur.copy()
        now = crossing_pair_set(c, poses)
        newpairs = {n: sorted(now[n] - base[n]) for n in now}
        total = sum(len(v) for v in newpairs.values())
        hist.append({"iter": it, "new_pairs": total, "by_pose": {n: len(v) for n, v in newpairs.items()}})
        if total == 0:
            break
        vs = set()
        for n, prs in newpairs.items():
            for a_, b_ in prs:
                for t in (a_, b_):
                    for v in c.tris[t]:
                        vs.add(int(v))
                        vs.update(nbr.get(int(v), ()))
        for v in vs:
            if w.get(v, 0.0) > 0:
                cur[v] = old[v] + 0.5 * (cur[v] - old[v])
    c.co = old.copy()
    return cur, hist


# --------------------------------------------------------------------- commit a candidate
def commit_candidate(c, new_co, touched_ids, out_blend, report_path, stage, params, before, after_fn,
                     source_blend, script, purpose, regions_sha256, weight_rows=None):
    """Apply `new_co` (n x 3, mesh space) to the body mesh (every shape key moves with its
    vertex) and `weight_rows` ({v: {bone: raw weight}}) to the vertex groups, prove that
    everything outside `touched_ids` is identical, measure `after_fn(c)`, then save a COPY and
    write the stage report beside it.  Returns (report, violations).  Nothing is saved when the
    freeze proof fails."""
    mesh = c.mesh
    s0 = full_snapshot()
    delta = set_coords(mesh, new_co)
    wstat = None
    if weight_rows:
        groups = {g.name: g for g in mesh.vertex_groups}
        drift, hand_loss = 0.0, 0.0
        for v, row in weight_rows.items():
            cur = raw_row(c, v)
            for b in cur:
                if b not in row:
                    groups[b].remove([int(v)])
            for b, wgt in row.items():
                groups[b].add([int(v)], float(wgt), "REPLACE")
            drift = max(drift, abs(sum(cur.values()) - sum(row.values())))
            for b in cur:
                if b.endswith("Hand") and row.get(b, 0.0) < cur[b] - 1e-9:
                    hand_loss = max(hand_loss, cur[b] - row.get(b, 0.0))
        wstat = {"rows_rewritten": len(weight_rows), "max_row_sum_drift": drift, "max_hand_weight_loss": hand_loss}
    bpy.context.view_layer.update()
    s1 = full_snapshot()
    proof, bad = freeze_proof(s0, s1, {mesh.name: set(int(v) for v in touched_ids)})
    d = np.linalg.norm(delta, axis=1) * 1000
    tid = sorted(int(v) for v in touched_ids)
    report = {"schema": "af-hand-geometry-candidate/1", "stage": stage, "params": params,
              "source": {"path": str(source_blend), "sha256": sha256_file(source_blend)},
              "regions_sha256": regions_sha256,
              "touched_vertices": len(tid), "touched_vertex_ids": tid,
              "max_vertex_displacement_mm": round(float(d.max()), 4),
              "p95_displacement_touched_mm": round(float(np.percentile(d[tid], 95)), 4) if tid else 0.0,
              "mean_displacement_touched_mm": round(float(d[tid].mean()), 4) if tid else 0.0,
              "freeze_proof": proof, "violations": bad, "before": before}
    c.co = c.coords()
    if weight_rows:
        report["weights_rewritten"] = wstat
        for v, r in normalised_rows({v: raw_row(c, v) for v in weight_rows}).items():
            c.skin.influences[v] = r
        c.arrays = c._lbs_arrays()
    report["after"] = after_fn(c)
    write_lf_json(report_path, report)
    if bad:
        return report, bad
    out_blend = Path(out_blend)
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)
    from blender_scripts.authoring import stage_report as _sr
    extra = json.loads(json.dumps({k: v for k, v in report.items() if k != "touched_vertex_ids"}, default=str))
    extra.update({"script": script, "kind": "hand_geometry_candidate",
                  "approval": "UNAPPROVED_DIAGNOSTIC_CANDIDATE", "purpose": purpose,
                  "touched_vertex_ids_sha256": _h([str(tid)])})
    report["stage_report"] = str(_sr.write_stage_report(out_blend, stage=stage, extra=extra))
    report["output_sha256"] = sha256_file(out_blend)
    write_lf_json(report_path, report)
    return report, bad


def measure_summary(c, poses=("rest", "fist")):
    """Fast fixed-set numbers on the CURRENT coordinates c.co: rest dihedral,
    custom-Fist gaps + crossing pairs by owner pair, rest crossings."""
    out = {}
    c.pose()
    P = c.posed()
    out["rest_dihedral"] = c.dihedral_stats(P)
    cr = c.crossings(P)
    out["rest_crossings"] = {"pairs": cr["pairs"], "by": cr["by_owner_pair"], "max_pen_mm": cr["max_pen_mm"]}
    c.pose(CUSTOM_FIST)
    P = c.posed()
    out["fist_dihedral"] = c.dihedral_stats(P)
    out["fist_gaps"] = {s: {f: c.gaps(P, s, f) for f in FINGERS} for s in SIDES}
    cr = c.crossings(P)
    out["fist_crossings"] = {"pairs": cr["pairs"], "by": cr["by_owner_pair"], "max_pen_mm": cr["max_pen_mm"]}
    c.pose()
    return out


def edge_ratio_range(ctx, nbr, old, new, touched):
    """(min, max) of new/old length over every hand edge incident to a touched vertex."""
    lo, hi = 9e9, 0.0
    for v in touched:
        for n in nbr[int(v)]:
            a = np.linalg.norm(old[v] - old[n])
            if a < 1e-9:
                continue
            r = np.linalg.norm(new[v] - new[n]) / a
            lo, hi = min(lo, r), max(hi, r)
    return [round(float(lo), 3), round(float(hi), 3)]


def tri_area(ctx, P):
    a, b, c = P[ctx.tris[:, 0]], P[ctx.tris[:, 1]], P[ctx.tris[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def min_area_ratio(ctx, rest_co, P):
    return float((tri_area(ctx, P) / np.maximum(tri_area(ctx, rest_co), 1e-12)).min())
