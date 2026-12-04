# -*- coding: utf-8 -*-
"""CUFF SOURCE PILOT v2 -- the actual Meshy cuff surface, simplified in
isolation by a bounded SOURCE-FOLLOWING TOPOLOGY EXPERIMENT (Gary
2026-09-25: "Perform one bounded source-following topology experiment").

Derivation SOURCE_SURFACE_RETOPOLOGY. The construction source is the bound
arm extract (`MeshyCuff_Left/Right`, faces carrying `af_master_face`, the
master's own UVs); the appearance source is the bound Meshy master blend
(`Material_0`: base colour, metallic/roughness and the ORIGINAL normal map,
all through the source UVs). Both arrive in the job from the project
package and are re-hashed here. The ACCEPTANCE (what "follows the source"
means, and its limits) arrives bound in the job too; the stage never
invents or loosens it.

Nothing about the cuff is re-made. Per side, the source object is COPIED
and the copy simplified by Blender's collapse decimation with a PROTECTED
vertex set (weight 0 in the decimation group -- the length-scaled penalty
makes that a lock in practice). The strategies differ only in what they
protect:

  locked-boundary   the rims (every boundary vertex): v1's method, kept as
                    the 12% reference
  free              nothing: Blender's own boundary quadrics decide
  seams             UV-discontinuity vertices (texture islands cannot be
                    interpolated across)
  seams-uvjac       + the vertices where the source UV map is least affine
                    (a coarse triangle there cannot reproduce the texture)
  seams-uvjac-curv  + the sharpest-curvature vertices (trim ridges, beads)

at fixed triangle targets. Every variant is measured against the bound
acceptance in BOTH directions -- every vertex AND area-weighted face-interior
samples -- and selection is by that acceptance ALONE: the cheapest variant
that meets it, or NONE. Nothing falls back to the largest variant.

DIAGNOSTICS are labelled DIAGNOSTIC_UNVALIDATED and never gate or select:
the UV displacement (in texels) between the candidate's own UV and the
source UV at the corresponding surface point, and the rim deviation.

For the kept candidates the stage also builds the CLOSURE a separate closed
garment needs (rim strips + an inner wall at a fixed thickness inside the
outer surface) and costs it; then, with the parent d45 opened read-only and
never saved, classifies every parent vertex under the cuff as hidden-safe /
inside the garment shell / poking through, and measures the ACTUAL hidden-
only saving a boundary-locked simplification of the hidden-safe patch buys
(an in-memory copy; nothing is written back).

It writes an isolated pilot .blend, matched boards (source | 12% reference |
each economical strategy | closed | parent) from one camera plan plus
close-up UV-checker and no-normal-map diagnostics, a hash-bound
consumption PROOF (af-source-consumption-proof/1) the launch boundary
recomputes, and a receipt. Approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import wrist_corrected_candidate as CC
from blender_scripts.authoring.lord_z import wrist_clay_silhouette as W

SCHEMA = "af-lord-z-cuff-source-pilot/2"
PROOF_SCHEMA = "af-source-consumption-proof/1"
SIDES = ("Left", "Right")
CEILING = 70000

STRATEGIES = ("free", "featureline-coarse", "featureline-rimfine", "featureline-rimlocked",
              "featureline-rimfine-band", "featureline-rimlocked-band")
#: run 230524Z: every simplified Left variant kept 1-5 lip crossings at the same
#: rim sites (faces 0.3-1.5 mm from the rim fold back); the dense reference did
#: not. `-band` also protects the one-ring beside the rim so the faces touching
#: it keep the source's shape. `featureline-fine` never won; dropped.
#: run 211608Z: `featureline-coarser` (0.6 mm / 6 texels) leaves a non-manifold
#: edge on both sides and opens a third boundary loop on the Left -- a topology
#: change, so invalid at every target. Dropped; the evidence stays in that receipt.
#: run 205841Z measured `seams-uvjac` and `seams-uvjac-curv`: locking 1,600-2,200
#: vertices stops the target being reached (4,000-5,400 tris) and fans needles
#: (p99 1.6-3.8 mm). Dropped from the grid; the evidence stays in that receipt.
#: (seam mm, seam texels, RIM mm). Run 225414Z: no Left featureline variant could
#: be closed (3-4 lip crossings) while the rim-locked reference closed clean --
#: simplifying the spiky Left RIM folds the fill beside it. The rim gets its own
#: tolerance; 0.0 keeps every rim vertex.
FEATURELINE = {"featureline-fine": (0.2, 2.0, 0.2), "featureline-coarse": (0.4, 4.0, 0.4),
               "featureline-coarser": (0.6, 6.0, 0.6),
               "featureline-rimfine": (0.4, 4.0, 0.1), "featureline-rimlocked": (0.4, 4.0, 0.0),
               "featureline-rimfine-band": (0.4, 4.0, 0.1), "featureline-rimlocked-band": (0.4, 4.0, 0.0)}
#: run 210605Z: `seams` (every UV-seam vertex locked) is dominated by the
#: featureline strategies at every target and was dropped from the grid.
#: TIE-BREAK, declared: at an equal triangle count a strategy that preserves UV
#: seams BY CONSTRUCTION comes first. This is a property of how the candidate
#: was built, not a measurement, so no diagnostic ever selects.
SERIES = "featureline-coarse"          # rendered at EVERY target: the visible cost of each budget
TIE_ORDER = ("featureline-rimlocked-band", "featureline-rimfine-band", "featureline-rimlocked", "featureline-rimfine", "featureline-coarser", "featureline-coarse",
             "featureline-fine", "locked-boundary", "free")
TARGETS = (1700, 1900, 2100, 2400, 2700)          # triangles per cuff, outer surface
REFERENCE = ("locked-boundary", 0.12)    # v1's chosen pilot, kept for comparison
UVJAC_TOP = 0.10                         # fraction of vertices protected as least-affine UV
CURV_TOP = 0.05                          # fraction protected as sharpest curvature
SEED = 20260925
MEASURE_BUDGET_S = 1500.0                # projected measurement time that stops the grid

# closure: a fixed wall thickness inside the outer surface
WALL_MM = 1.5
RIM_INSET_MM = 2.0                     # default; the grid below searches it
#: (K rings, M segments, rim inset mm). Run 223328Z: at a 2 mm inset the rim
#: strips crossed the outer surface 4-22 times (the outer surface curls inward
#: within 2 mm of the rim), which is how the strips covered the ornament.
#: Run 224022Z: the remaining crossings were ALL rim-strip triangles with 8-27 mm
#: edges (one coarse ring vertex fanned across a spiky rim), 0.4-2 mm from the
#: rim. A LIP ring made of every `lip`-th rim vertex, pulled in by the wall,
#: keeps the rim-side triangles short; the coarse wall starts behind it.
#: run 230004Z: on the Left even a rim kept whole could not be closed with a
#: RADIAL lip -- the coarse faces beside the curled rim tilt inward deeper than
#: the lip offset. A lip offset along the outer surface's own inward vertex
#: normal (a solidify rim) follows that curl. (inset 2.0 and M 24 never won; dropped)
#: run 231030Z: with the outer crossings gone, the Left kept 2-6 SELF crossings
#: in the lip-to-wall band (dense spiky rim, lip ring folding onto a 3 mm band);
#: the wall-start depth joins the search. The normal-offset lip never won; dropped.
CLOSURE_GRID = [(k, m, inset, lip, "radial", depth) for depth in (3.0, 6.0) for lip in (2, 4, 8)
                for inset in (0.3, 1.0) for m in (12, 16, 24) for k in (2, 3)]
#: the coarse wall starts this far BEHIND the lip ring (run 224506Z: at the lip's
#: own station the lip-to-wall band folded on itself -- 7-57 self crossings)
LIP_DEPTH_MM = 3.0
MIN_WALL_CLEARANCE_MM = 0.3
# the intended fit: hidden means inside the inner wall by a margin and away from the rims
HIDDEN_RADIAL_MARGIN_MM = 0.5
HIDDEN_AXIAL_MARGIN_MM = 3.0
HIDDEN_RATIOS = (0.5, 0.25, 0.1)

#: The acceptance the package is to bind. Used ONLY when a pre-binding job
#: carries none, and then the whole run is labelled EXPLORATORY_UNBOUND and
#: can never deliver a candidate.
PRE_BINDING_ACCEPTANCE = {"correspondence": {
    "meaning": ("unsigned nearest-surface distance in millimetres, measured in BOTH directions: "
                "every candidate vertex plus area-weighted face-interior samples to the source "
                "surface, and every source vertex plus area-weighted face-interior samples to the "
                "candidate surface; nothing excluded; percentile is numpy's default linear "
                "interpolation over all samples of one object"),
    "candidate_to_source": {"p99_mm": 0.5, "max_mm": 1.0},
    "source_to_candidate": {"p99_mm": 0.8, "max_mm": 2.0},
    "min_face_interior_samples": 20000},
    "appearance": {
        "meaning": ("UV displacement: at every candidate face-interior sample, the distance in texels (of the "
                    "bound appearance source's base-colour atlas, its larger side) between the candidate's own "
                    "UV and the source's UV at the nearest source surface point; the fraction of samples over "
                    "the threshold is the area fraction whose texture is displaced"),
        "uv_offset_texels": 8.0, "max_area_fraction": 0.01}}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _abs(repo_root, p):
    p = Path(p)
    return p if p.is_absolute() else Path(repo_root) / p


# --- mesh arrays and measurement (numpy; BVH queries bounded + logged) -------

def mesh_arrays(o):
    """World-space vertices, loop triangles, their UVs and polygon ids."""
    me = o.data
    me.calc_loop_triangles()
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(o.matrix_world)
    co = co @ M[:3, :3].T + M[:3, 3]
    lt = me.loop_triangles
    T = len(lt)
    tv = np.empty(T * 3, dtype=np.int64)
    lt.foreach_get("vertices", tv)
    tl = np.empty(T * 3, dtype=np.int64)
    lt.foreach_get("loops", tl)
    tp = np.empty(T, dtype=np.int64)
    lt.foreach_get("polygon_index", tp)
    out = {"co": co, "tv": tv.reshape(-1, 3), "tp": tp}
    if me.uv_layers.active is not None:
        uv = np.empty(len(me.loops) * 2)
        me.uv_layers.active.data.foreach_get("uv", uv)
        out["tuv"] = uv.reshape(-1, 2)[tl.reshape(-1, 3)]
    else:
        out["tuv"] = np.zeros((T, 3, 2))
    return out


def tree_of(A):
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons(A["co"].tolist(), A["tv"].tolist(), all_triangles=True, epsilon=0.0)


def nearest(points, tree):
    """(distance mm, triangle index, hit point) for every point; nan/-1 on a miss."""
    n = len(points)
    d = np.full(n, np.nan)
    fi = np.full(n, -1, dtype=np.int64)
    hp = np.full((n, 3), np.nan)
    for i in range(n):
        loc, _nor, idx, dist = tree.find_nearest(tuple(points[i]))
        if loc is not None:
            d[i] = dist * 1000.0
            fi[i] = idx
            hp[i] = loc
    return d, fi, hp


def area_samples(A, n, rng):
    P = A["co"][A["tv"]]
    area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    idx = rng.choice(len(area), size=n, p=area / area.sum())
    r1 = np.sqrt(rng.random(n))
    r2 = rng.random(n)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1)
    return np.einsum("ij,ijk->ik", w, P[idx]), np.einsum("ij,ijk->ik", w, A["tuv"][idx]), idx


def barycentric(P, pts):
    a = P[:, 0]
    v0, v1, v2 = P[:, 1] - a, P[:, 2] - a, pts - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.stack([1 - v - w, v, w], axis=1)


def summary(d):
    d = np.asarray(d, dtype=np.float64)
    return {"p50_mm": round(float(np.percentile(d, 50)), 4), "p99_mm": round(float(np.percentile(d, 99)), 4),
            "max_mm": round(float(np.max(d)), 4), "n": int(d.size)}


def geometry_sha(A):
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(A["co"], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(A["tv"], dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(A["tuv"], dtype=np.float32).tobytes())
    return h.hexdigest()


def cuff_frame(points):
    c = points.mean(axis=0)
    _u, _s, vt = np.linalg.svd(points - c, full_matrices=False)
    axis = vt[0] / np.linalg.norm(vt[0])
    ref = np.cross(axis, [0.0, 0.0, 1.0])
    if np.linalg.norm(ref) < 1e-6:
        ref = np.cross(axis, [0.0, 1.0, 0.0])
    ref /= np.linalg.norm(ref)
    return c, axis, ref, np.cross(axis, ref)


def cyl(points, frame):
    c, axis, ref, ref2 = frame
    rel = points - c
    s = rel @ axis
    d = rel - np.outer(s, axis)
    return s, np.arctan2(d @ ref2, d @ ref), np.linalg.norm(d, axis=1)


# --- source features: what each strategy protects -------------------------

def source_features(o, A):
    """Per source vertex: boundary, UV seam, UV-map non-affinity, curvature."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.verts.ensure_lookup_table()
    uvl = bm.loops.layers.uv.active
    n = len(bm.verts)
    boundary = np.zeros(n, dtype=bool)
    seam = np.zeros(n, dtype=bool)
    for e in bm.edges:
        if e.is_boundary:
            boundary[e.verts[0].index] = boundary[e.verts[1].index] = True
            continue
        if len(e.link_faces) != 2:
            continue
        f1, f2 = e.link_faces
        for v in e.verts:
            a = next(l[uvl].uv for l in f1.loops if l.vert == v)
            b = next(l[uvl].uv for l in f2.loops if l.vert == v)
            if (a - b).length > 1e-6:
                seam[e.verts[0].index] = seam[e.verts[1].index] = True
                break
    curv = np.zeros(n)
    for v in bm.verts:
        ns = [f.normal for f in v.link_faces]
        if len(ns) > 1:
            curv[v.index] = max(v.normal.angle(m, 0.0) for m in ns)
    bm.free()
    # UV-map non-affinity: each triangle's 3D->UV Jacobian, compared around every vertex
    P = A["co"][A["tv"]]
    e1, e2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
    u1, u2 = A["tuv"][:, 1] - A["tuv"][:, 0], A["tuv"][:, 2] - A["tuv"][:, 0]
    x = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    nrm = np.cross(e1, e2)
    y = np.cross(nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12), x)
    E = np.stack([np.stack([(e1 * x).sum(1), (e1 * y).sum(1)], 1),
                  np.stack([(e2 * x).sum(1), (e2 * y).sum(1)], 1)], axis=1)          # (T,2,2) rows = edges
    U = np.stack([u1, u2], axis=1)                                                    # (T,2,2)
    det = E[:, 0, 0] * E[:, 1, 1] - E[:, 0, 1] * E[:, 1, 0]
    ok = np.abs(det) > 1e-14
    Einv = np.zeros_like(E)
    Einv[ok, 0, 0], Einv[ok, 1, 1] = E[ok, 1, 1] / det[ok], E[ok, 0, 0] / det[ok]
    Einv[ok, 0, 1], Einv[ok, 1, 0] = -E[ok, 0, 1] / det[ok], -E[ok, 1, 0] / det[ok]
    J = np.einsum("tij,tjk->tik", Einv, U).reshape(-1, 4)                             # UV per metre
    uvjac = np.zeros(n)
    acc = [[] for _ in range(n)]
    for t, (a, b, c) in enumerate(A["tv"]):
        if ok[t]:
            acc[a].append(t); acc[b].append(t); acc[c].append(t)
    for i, ts in enumerate(acc):
        if len(ts) > 1:
            Jm = J[ts].mean(axis=0)
            uvjac[i] = float(np.max(np.linalg.norm(J[ts] - Jm, axis=1)) / max(np.linalg.norm(Jm), 1e-12))
    return {"boundary": boundary, "seam": seam, "uvjac": uvjac, "curv": curv}


def topology(o):
    """Structural facts a distance metric cannot see: open loops and non-manifold edges."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    nm = sum(1 for e in bm.edges if not e.is_boundary and not e.is_manifold)
    nb = sum(1 for e in bm.edges if e.is_boundary)
    bad_verts = sum(1 for v in bm.verts if not v.is_manifold)
    bm.free()
    return {"boundary_loops": len(boundary_loops(mesh_arrays(o))), "boundary_edges": nb,
            "non_manifold_edges": nm, "non_manifold_vertices": bad_verts}


def protected_set(strategy, F):
    n = len(F["boundary"])
    if strategy == "locked-boundary":
        return F["boundary"].copy()
    keep = np.zeros(n, dtype=bool)
    if strategy == "free":
        return keep
    keep |= F["seam"]
    if strategy in ("seams-uvjac", "seams-uvjac-curv"):
        keep |= F["uvjac"] >= np.quantile(F["uvjac"], 1.0 - UVJAC_TOP)
    if strategy == "seams-uvjac-curv":
        keep |= F["curv"] >= np.quantile(F["curv"], 1.0 - CURV_TOP)
    return keep


def decimate_copy(bpy, S, name, protect, ratio):
    P = S.copy()
    P.data = S.data.copy()
    P.name = name
    bpy.context.scene.collection.objects.link(P)
    vg = P.vertex_groups.new(name="_af_collapse")
    free = [int(i) for i in np.nonzero(~protect)[0]]
    locked = [int(i) for i in np.nonzero(protect)[0]]
    if free:
        vg.add(free, 1.0, "REPLACE")
    if locked:
        vg.add(locked, 0.0, "REPLACE")
    mod = P.modifiers.new("_af_retopo", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.vertex_group = "_af_collapse"
    mod.vertex_group_factor = 1.0
    mod.use_collapse_triangulate = True
    mod.ratio = float(min(max(ratio, 1e-4), 1.0))
    with bpy.context.temp_override(object=P, active_object=P):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    P.vertex_groups.remove(P.vertex_groups["_af_collapse"])
    return P


def measure(A_s, tree_s, s_samples, P, n_interior, rng, atlas_px):
    """Both directions, vertices + interior samples; the UV displacement diagnostic."""
    A_p = mesh_arrays(P)
    tree_p = tree_of(A_p)
    c_pts, c_uvs, _ = area_samples(A_p, n_interior, rng)
    d_cv, _, _ = nearest(A_p["co"], tree_s)
    d_ci, fi, hp = nearest(c_pts, tree_s)
    d_sv, _, _ = nearest(A_s["co"], tree_p)
    d_si, _, _ = nearest(s_samples, tree_p)
    # DIAGNOSTIC: where the candidate's own UV lands against the source UV at the same point
    hit = fi >= 0
    src_uv = np.einsum("ij,ijk->ik", barycentric(A_s["co"][A_s["tv"][fi[hit]]], hp[hit]), A_s["tuv"][fi[hit]])
    off = np.linalg.norm(c_uvs[hit] - src_uv, axis=1) * atlas_px
    return A_p, {
        "candidate_to_source_mm": np.concatenate([d_cv, d_ci]),
        "source_to_candidate_mm": np.concatenate([d_sv, d_si]),
        "sampling": {"candidate_vertices": int(len(d_cv)), "candidate_face_interior": int(len(d_ci)),
                     "source_vertices": int(len(d_sv)), "source_face_interior": int(len(d_si)), "seed": SEED},
        "uv_offset_texels": off,
    }


def meets(acc, samples):
    c = acc["correspondence"]
    out = {}
    for key in ("candidate_to_source", "source_to_candidate"):
        d = samples[key + "_mm"]
        finite = bool(np.all(np.isfinite(d)))
        p99 = float(np.percentile(d, 99)) if finite else float("nan")
        mx = float(np.max(d)) if finite else float("nan")
        out[key] = {"p99_mm": round(p99, 4), "max_mm": round(mx, 4), "finite": finite,
                    "p99_limit_mm": c[key]["p99_mm"], "max_limit_mm": c[key]["max_mm"],
                    "pass": finite and p99 <= c[key]["p99_mm"] and mx <= c[key]["max_mm"]}
    out["pass"] = all(out[k]["pass"] for k in ("candidate_to_source", "source_to_candidate"))
    ap = acc.get("appearance")
    if ap is not None:
        off = samples["uv_offset_texels"]
        finite = bool(off.size) and bool(np.all(np.isfinite(off)))
        frac = float(np.mean(off > ap["uv_offset_texels"])) if finite else float("nan")
        out["appearance"] = {"area_fraction_over": round(frac, 5), "threshold_texels": ap["uv_offset_texels"],
                             "max_area_fraction": ap["max_area_fraction"], "finite": finite,
                             "pass": finite and frac <= ap["max_area_fraction"]}
        out["pass"] = out["pass"] and out["appearance"]["pass"]
    return out


# --- closure: rim strips + an inner wall inside the outer surface ------------

def boundary_loops(A):
    edges = {}
    for a, b, c in A["tv"].tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            k = (min(u, v), max(u, v))
            edges[k] = edges.get(k, 0) + 1
    adj = {}
    for (u, v), cnt in edges.items():
        if cnt == 1:
            adj.setdefault(u, []).append(v)
            adj.setdefault(v, []).append(u)
    loops, seen = [], set()
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [w for w in adj[cur] if w != prev]
            if not nxt or nxt[0] == start:
                break
            prev, cur = cur, nxt[0]
            if cur in seen:
                break
            seen.add(cur)
            loop.append(cur)
        loops.append(loop)
    return loops


def ray_radius(tree, frame, s, th):
    c, axis, ref, ref2 = frame
    o = c + axis * s
    d = math.cos(th) * ref + math.sin(th) * ref2
    loc, _n, _i, dist = tree.ray_cast(tuple(o), tuple(d), 0.2)
    return None if loc is None else float(dist)


def loop_station(A, loop, frame):
    s, th, _r = cyl(A["co"][loop], frame)
    order = np.argsort(th)
    return th[order], s[order]


def interp_periodic(th_q, th, val):
    th2 = np.concatenate([th - 2 * math.pi, th, th + 2 * math.pi])
    v2 = np.concatenate([val, val, val])
    return np.interp(th_q, th2, v2)


def build_closure(A, frame, K, M, tree, inset_mm=RIM_INSET_MM, lip=4, lipdir="radial", depth_mm=LIP_DEPTH_MM):
    """Vertices/triangles of rim strips + inner wall, or (None, why)."""
    loops = boundary_loops(A)
    if len(loops) != 2:
        return None, "the outer surface has %d boundary loops, not 2" % len(loops)
    st = [loop_station(A, l, frame) for l in loops]
    means = [float(np.mean(x[1])) for x in st]
    lo, hi = (0, 1) if means[0] < means[1] else (1, 0)
    th_ring = np.linspace(-math.pi, math.pi, M, endpoint=False)
    wall_in = inset_mm + (depth_mm if lip else 0.0)
    s_lo = interp_periodic(th_ring, *st[lo]) + wall_in / 1000.0
    s_hi = interp_periodic(th_ring, *st[hi]) - wall_in / 1000.0
    if np.any(s_hi <= s_lo):
        return None, "the cuff is shorter than twice the rim inset"
    c, axis, ref, ref2 = frame
    rings = []
    dth = 2 * math.pi / M
    for j in range(K):
        t = j / (K - 1)
        ring = []
        for m in range(M):
            s = s_lo[m] * (1 - t) + s_hi[m] * t
            # the wall sits under the MINIMUM outer radius of its window (both
            # neighbouring rings, both neighbouring angles), so a chord between two
            # rings stays under every groove between the trims -- a local radius did not
            t0, t1 = max(0.0, (j - 1) / (K - 1)), min(1.0, (j + 1) / (K - 1))
            rmin = None
            for tt in np.linspace(t0, t1, 12):
                for dm in (-0.5, -0.25, 0.0, 0.25, 0.5):
                    th = th_ring[m] + dm * dth
                    lo_ = interp_periodic(np.array([th]), *st[lo])[0] + wall_in / 1000.0
                    hi_ = interp_periodic(np.array([th]), *st[hi])[0] - wall_in / 1000.0
                    r = ray_radius(tree, frame, lo_ * (1 - tt) + hi_ * tt, th)
                    if r is not None:
                        rmin = r if rmin is None else min(rmin, r)
            if rmin is None:
                return None, "no outer surface at ring %d angle %.2f" % (j, th_ring[m])
            r = rmin - WALL_MM / 1000.0
            d = math.cos(th_ring[m]) * ref + math.sin(th_ring[m]) * ref2
            ring.append(c + axis * s + d * r)
        rings.append(np.array(ring))
    base = len(A["co"])
    verts = np.concatenate(rings)
    tris = []

    def ring_idx(j, m):
        return base + j * M + (m % M)

    for j in range(K - 1):
        for m in range(M):
            a, b, cc, d = ring_idx(j, m), ring_idx(j, m + 1), ring_idx(j + 1, m + 1), ring_idx(j + 1, m)
            tris += [(a, b, cc), (a, cc, d)]
    def merge(A_idx, A_th, B_idx, B_th):
        """Close the band between two loops, both ordered by increasing angle."""
        i = m = 0
        n, nb = len(A_idx), len(B_idx)
        while i < n or m < nb:
            ta = A_th[i % n] + (2 * math.pi if i >= n else 0)
            tb = B_th[m % nb] + (2 * math.pi if m >= nb else 0)
            if (i < n and ta <= tb) or m >= nb:
                tris.append((A_idx[i % n], A_idx[(i + 1) % n], B_idx[m % nb]))
                i += 1
            else:
                tris.append((A_idx[i % n], B_idx[(m + 1) % nb], B_idx[m % nb]))
                m += 1

    extra = []
    vnorm = None
    if lipdir == "normal":
        P = A["co"][A["tv"]]
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        vnorm = np.zeros_like(A["co"])
        for q in range(3):
            np.add.at(vnorm, A["tv"][:, q], fn)
        rel_ = A["co"] - c
        radial_ = rel_ - np.outer(rel_ @ axis, axis)
        flip = np.sum(vnorm * radial_, axis=1) < 0                   # orient outward
        vnorm[flip] *= -1.0
        vnorm /= np.maximum(np.linalg.norm(vnorm, axis=1, keepdims=True), 1e-12)
    for li, j, sign in ((lo, 0, 1.0), (hi, K - 1, -1.0)):
        loop = list(loops[li])
        _s, th_l, _r = cyl(A["co"][loop], frame)
        # the loop's own adjacency order (sorting a spiky rim by angle scrambles it):
        # increasing angle, start at the vertex nearest -pi, unwrap
        if np.sum(np.diff(np.unwrap(np.append(th_l, th_l[0])))) < 0:
            loop.reverse()
            th_l = th_l[::-1]
        k0 = int(np.argmin(th_l))
        L = loop[k0:] + loop[:k0]
        tl = np.unwrap(np.concatenate([th_l[k0:], th_l[:k0]]))
        tl = tl - (tl[0] - th_l[k0])
        # MONOTONE (run 213848Z): a backward step in angle advances nothing
        tl = np.minimum(np.maximum.accumulate(tl), tl[0] + 2 * math.pi - 1e-9)
        # the LIP ring: every `lip`-th rim vertex, pulled radially in by the wall and
        # axially into the cuff by the inset
        pick = list(range(0, len(L), lip))
        lip_idx, lip_th = [], []
        for q in pick:
            pnt = A["co"][L[q]]
            rel = pnt - c
            sq = float(rel @ axis)
            radial = rel - axis * sq
            rn = float(np.linalg.norm(radial))
            if rn < 1e-9:
                return None, "a rim vertex sits on the cuff axis"
            inward = (radial / rn) if vnorm is None else vnorm[L[q]]
            lip_p = pnt - inward * (WALL_MM / 1000.0) + axis * (sign * inset_mm / 1000.0)
            lip_idx.append(base + len(verts) + len(extra))
            extra.append(lip_p)
            lip_th.append(tl[q])
        merge(L, tl, lip_idx, np.array(lip_th))
        merge(lip_idx, np.array(lip_th), [ring_idx(j, m) for m in range(M)], th_ring)
    if extra:
        verts = np.concatenate([verts, np.array(extra)])
    return {"verts": verts, "tris": np.array(tris, dtype=np.int64), "loops": [len(l) for l in loops],
            "K": K, "M": M}, None


def crossing_pairs(co_a, tris_a, co_b, tris_b):
    """The intersecting (a, b) triangle pairs that share no vertex (one index space)."""
    from mathutils.bvhtree import BVHTree
    ta = BVHTree.FromPolygons(co_a.tolist(), tris_a.tolist(), all_triangles=True, epsilon=0.0)
    tb = BVHTree.FromPolygons(co_b.tolist(), tris_b.tolist(), all_triangles=True, epsilon=0.0)
    return [(i, j) for i, j in ta.overlap(tb) if not (set(tris_a[i].tolist()) & set(tris_b[j].tolist()))]


def crossings_between(co_a, tris_a, co_b, tris_b, *, same_index_space):
    """Triangle pairs that intersect, not counting pairs that share a vertex
    (adjacent faces touch by construction). `same_index_space` when both index
    the same vertex array, so a shared index is a shared vertex."""
    from mathutils.bvhtree import BVHTree
    ta = BVHTree.FromPolygons(co_a.tolist(), tris_a.tolist(), all_triangles=True, epsilon=0.0)
    tb = BVHTree.FromPolygons(co_b.tolist(), tris_b.tolist(), all_triangles=True, epsilon=0.0)
    n = 0
    for i, j in ta.overlap(tb):
        if same_index_space and (set(tris_a[i].tolist()) & set(tris_b[j].tolist())):
            continue
        if same_index_space and i == j and tris_a is tris_b:
            continue
        n += 1
    return n


def closure_valid(A, cl, tree_outer):
    """EVERY closure face -- inner wall AND rim strips -- must stay off the outer
    surface (run 213848Z tested only the inner wall, and the strips covered the
    ornament); the closure must not cross itself; the wall keeps its clearance."""
    co = np.concatenate([A["co"], cl["verts"]])
    tris = cl["tris"]
    pairs = crossing_pairs(co, tris, co, A["tv"])
    outer_x = len(pairs)
    base = len(A["co"])
    rim = np.array(sorted({v for l in boundary_loops(A) for v in l}))
    where = []
    for i, j in pairs[:40]:
        t = tris[i].tolist()
        cen = A["co"][A["tv"][j]].mean(axis=0)
        where.append({"closure_face": "rim-strip" if min(t) < base else "inner-wall",
                      "outer_face_to_rim_mm": round(float(np.min(np.linalg.norm(A["co"][rim] - cen, axis=1))) * 1000.0, 2),
                      "closure_face_edge_mm": round(float(max(np.linalg.norm(co[t[a]] - co[t[b]]) for a, b in ((0, 1), (1, 2), (2, 0)))) * 1000.0, 2)})
    self_x = crossings_between(co, tris, co, tris, same_index_space=True) // 2
    d, _, _ = nearest(cl["verts"], tree_outer)
    return {"closure_outer_crossings": outer_x, "closure_self_crossings": self_x, "crossing_sample": where,
            "min_wall_clearance_mm": round(float(np.nanmin(d)), 4),
            "valid": outer_x == 0 and self_x == 0 and float(np.nanmin(d)) >= MIN_WALL_CLEARANCE_MM}


def closure_object(bpy, src, name, A, cl):
    """A copy of the outer candidate (UVs, material, attributes kept) plus the
    closure. Closure faces take the UV of the nearest outer rim vertex -- the
    rim's own colour, never a single atlas texel for the whole wall."""
    import bmesh
    o = src.copy()
    o.data = src.data.copy()
    o.name = name
    bpy.context.scene.collection.objects.link(o)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.verts.ensure_lookup_table()
    uvl = bm.loops.layers.uv.active
    # the rim's own colour, pulled 30% toward the centre of a face it owns: the
    # island's very edge bleeds into the neighbouring (skin) texels of the atlas
    rim_uv = {}
    for v in bm.verts:
        if v.is_boundary and v.link_loops:
            l0 = v.link_loops[0]
            cen = sum((l[uvl].uv for l in l0.face.loops), l0[uvl].uv * 0) / len(l0.face.loops)
            rim_uv[v.index] = tuple(l0[uvl].uv * 0.7 + cen * 0.3)
    rim_idx = np.array(sorted(rim_uv))
    rim_co = A["co"][rim_idx]
    Minv = np.linalg.inv(np.array(o.matrix_world))
    old = list(bm.verts)          # held BEFORE new verts: the lookup table goes stale on insert
    new = [bm.verts.new(tuple((Minv[:3, :3] @ p) + Minv[:3, 3])) for p in cl["verts"]]
    base = len(A["co"])
    world = np.concatenate([A["co"], cl["verts"]])
    failed = 0
    for t in cl["tris"].tolist():
        vs = [old[i] if i < base else new[i - base] for i in t]
        try:
            f = bm.faces.new(vs)
        except ValueError:
            failed += 1
            continue
        # ONE UV per closure face -- that of the rim vertex nearest its centre: the
        # lip reads as solid rim colour. Interpolating between different rim UVs
        # across a lip face striped it where a rim notch lets it show (run 233040Z)
        cen = world[t].mean(axis=0)
        k = int(np.argmin(np.linalg.norm(rim_co - cen, axis=1)))
        uv_face = rim_uv[int(rim_idx[k])]
        for l in f.loops:
            l[uvl].uv = uv_face
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    nb = sum(1 for e in bm.edges if e.is_boundary)
    nm = sum(1 for e in bm.edges if not e.is_manifold)
    vol = bm.calc_volume(signed=True)
    mats = sorted({f.material_index for f in bm.faces})
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()
    Ac = mesh_arrays(o)
    self_x = crossings_between(Ac["co"], Ac["tv"], Ac["co"], Ac["tv"], same_index_space=True) // 2
    # PLACEMENT PROOF: the closure vertices, read back from the object in world
    # space, against where the validated closure put them
    placed = Ac["co"][base:base + len(cl["verts"])]
    placement = float(np.max(np.linalg.norm(placed - cl["verts"], axis=1))) * 1000.0 if len(placed) else None
    outer_moved = float(np.max(np.linalg.norm(Ac["co"][:base] - A["co"], axis=1))) * 1000.0
    return o, {"boundary_edges": nb, "non_manifold_edges": nm, "faces_refused": failed,
               "closure_vertex_placement_max_mm": round(placement, 4) if placement is not None else None,
               "outer_vertex_moved_max_mm": round(outer_moved, 4),
               "matrix_world": [list(map(float, r)) for r in o.matrix_world],
               "self_intersections": self_x, "material_indices": mats,
               "materials": [m.name if m else None for m in o.data.materials],
               "signed_volume_mm3": round(vol * 1e9, 1)}


# --- boundary simplification that keeps UV seams ------------------------------

_FEATURELINE_CACHE = {}


def featureline_base(bpy, S, side, strategy, atlas_px):
    """The source copy with its rim and UV-seam polylines simplified (cached per
    side/strategy) and the mask of the feature vertices that remain."""
    key = (side, strategy)
    if key not in _FEATURELINE_CACHE:
        tol_mm, tol_px, rim_mm = FEATURELINE[strategy]
        o, note = featureline_simplify(bpy, S, "af_featureline_%s_%s" % (side, strategy), tol_mm, tol_px, atlas_px,
                                       rim_mm=rim_mm)
        A = mesh_arrays(o)
        F = source_features(o, A)
        protect = F["boundary"] | F["seam"]
        if strategy.endswith("-band"):
            ring = np.zeros_like(protect)
            touch = np.any(F["boundary"][A["tv"]], axis=1)
            ring[np.unique(A["tv"][touch])] = True
            note["rim_band_vertices"] = int((ring & ~protect).sum())
            protect = protect | ring
        _FEATURELINE_CACHE[key] = (o, protect, note)
    return _FEATURELINE_CACHE[key]


def featureline_simplify(bpy, S, name, tol_mm, tol_px, atlas_px, rim_mm=None):
    """Douglas-Peucker on every rim and UV-seam polyline in a joint metric (3D mm
    against tol_mm, and each adjacent island's UV in texels against tol_px);
    dropped vertices are welded into the nearer kept one along their chain and
    every corner that moved takes its island's UV of the target, so a seam stays
    a seam. Junctions (seam meets rim, branch points) are never dropped."""
    import bmesh
    o = S.copy()
    o.data = S.data.copy()
    o.name = name
    bpy.context.scene.collection.objects.link(o)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    # layers FIRST: adding a custom-data layer reallocates every element, and any
    # BMVert held from before it reads "has been removed"
    lay_drop = bm.verts.layers.int.new("_af_drop")
    lay_seam = bm.verts.layers.int.new("_af_seam")
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.verts.index_update()
    bm.edges.index_update()
    bm.faces.index_update()
    uvl = bm.loops.layers.uv.active
    parent = list(range(len(bm.faces)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def uv_of(f, v):
        return next(l[uvl].uv for l in f.loops if l.vert == v)

    seam, bnd = set(), set()
    for e in bm.edges:
        if len(e.link_faces) != 2:
            bnd.add(e)
            continue
        f1, f2 = e.link_faces
        if all((uv_of(f1, v) - uv_of(f2, v)).length <= 1e-6 for v in e.verts):
            a, b = find(f1.index), find(f2.index)
            if a != b:
                parent[a] = b
        else:
            seam.add(e)
    island = {f: find(f.index) for f in bm.faces}
    vuv = {}
    for f in bm.faces:
        for l in f.loops:
            vuv.setdefault(l.vert, {})[island[f]] = l[uvl].uv.copy()
    # DETERMINISM: every walk below runs in bmesh INDEX order. Iterating these
    # sets directly follows object addresses, which changed the kept vertices --
    # and the candidate -- from run to run (26af292a vs bb2b4d1d, same inputs)
    feat = sorted(seam | bnd, key=lambda e: e.index)
    fadj = {}
    for e in feat:
        for v in e.verts:
            fadj.setdefault(v, []).append(e)
    fixed = {v for v, es in fadj.items() if len(es) != 2 or len({x in bnd for x in es}) > 1}
    visited, chains = set(), []

    def walk(v0, e0):
        chain, e, v = [v0], e0, v0
        while True:
            visited.add(e)
            w = e.other_vert(v)
            chain.append(w)
            if w in fixed or w is v0:
                return chain
            nxt = [x for x in fadj[w] if x is not e and x not in visited]
            if not nxt:
                return chain
            e, v = nxt[0], w

    for v in sorted(fixed, key=lambda x: x.index):
        for e in fadj[v]:
            if e not in visited:
                chains.append(walk(v, e))
    for e in feat:
        if e not in visited:
            v0 = e.verts[0]
            fixed.add(v0)
            chains.append(walk(v0, e))

    rim_tol = tol_mm if rim_mm is None else rim_mm

    def dev(chain, i, a, b, tol3):
        if tol3 <= 0.0:
            return float("inf")                      # tolerance 0: keep every vertex
        X = [chain[k].co for k in (a, b, i)]
        ab = X[1] - X[0]
        L = ab.length_squared
        t = 0.0 if L < 1e-18 else max(0.0, min(1.0, (X[2] - X[0]).dot(ab) / L))
        d = ((X[0] + ab * t) - X[2]).length * 1000.0 / tol3
        for k, uv in vuv[chain[i]].items():
            ua, ub = vuv[chain[a]].get(k), vuv[chain[b]].get(k)
            if ua is None or ub is None:
                return float("inf")
            d = max(d, ((ua + (ub - ua) * t) - uv).length * atlas_px / tol_px)
        return d

    keep = set()
    for chain in chains:
        n = len(chain)
        e01 = bm.edges.get([chain[0], chain[1]]) if n > 1 else None
        tol3 = rim_tol if (e01 is not None and e01 in bnd) else tol_mm
        closed = chain[0] is chain[-1]
        keep.add(chain[0])
        keep.add(chain[-1])
        if n < 3:
            continue
        stack = [(0, n - 1)]
        if closed:                                   # a loop needs a second anchor
            far = max(range(1, n - 1), key=lambda k: (chain[k].co - chain[0].co).length)
            keep.add(chain[far])
            stack = [(0, far), (far, n - 1)]
        while stack:
            a, b = stack.pop()
            if b - a < 2:
                continue
            i, dmax = max(((k, dev(chain, k, a, b, tol3)) for k in range(a + 1, b)), key=lambda x: x[1])
            if dmax > 1.0:
                keep.add(chain[i])
                stack += [(a, i), (i, b)]
    # REMOVAL WITHOUT MOVING ANYTHING (run 213848Z: welding a dropped vertex into
    # its kept neighbour dragged every corner it owned up to a few mm along the
    # seam -- the Left crease and dent). Open the UV seams so each island is its
    # own sheet (every face keeps its UVs), DISSOLVE the dropped rim/seam vertices
    # on every sheet so their neighbours stay where the source put them, fill the
    # merged n-gons by ear clipping, then close the seams by merging the
    # coincident split vertices again.
    drop = set()
    for chain in chains:
        idx = [k for k, v in enumerate(chain) if v in keep]
        for j in range(len(idx) - 1):
            for k in range(idx[j] + 1, idx[j + 1]):
                if chain[k] not in keep:
                    drop.add(chain[k])
    dropped = len(drop)
    for v in drop:
        v[lay_drop] = 1
    seam_edges = sorted(seam, key=lambda e: e.index)
    for e in seam_edges:
        for v in e.verts:
            v[lay_seam] = 1
    bmesh.ops.split_edges(bm, edges=seam_edges)
    victims = [v for v in bm.verts if v[lay_drop]]
    bmesh.ops.dissolve_verts(bm, verts=victims, use_face_split=False, use_boundary_tear=False)
    ngons = [f for f in bm.faces if len(f.verts) > 3]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons, quad_method="BEAUTY", ngon_method="EAR_CLIP")
    rejoin = [v for v in bm.verts if v[lay_seam]]
    bmesh.ops.remove_doubles(bm, verts=rejoin, dist=1e-7)
    left_over = sum(1 for v in bm.verts if v[lay_drop])
    bm.verts.layers.int.remove(lay_drop)
    bm.verts.layers.int.remove(lay_seam)
    bm.to_mesh(o.data)
    bm.free()
    o.data.update()
    note = {"method": "split-seams / dissolve / ear-clip / rejoin (no vertex moves)",
            "tolerance_mm": tol_mm, "tolerance_texels": tol_px, "rim_tolerance_mm": rim_tol,
            "feature_vertices_before": len(fadj),
            "feature_vertices_dropped": dropped, "dropped_vertices_left_over": left_over,
            "ngons_filled": len(ngons), "chains": len(chains),
            "triangles_after": int(len(mesh_arrays(o)["tv"]))}
    return o, note


# --- the stage -----------------------------------------------------------

def run_pilot(job: dict) -> dict:
    import bpy
    common.transaction_owner("lord_z cuff source pilot")
    started = time.time()
    timeline = []
    repo_root = Path(job.get("repo_root") or ".")
    out_dir = Path(job["staging"]) / "stage-cuff-source-pilot"
    out_dir.mkdir(parents=True, exist_ok=True)

    def mark(w):
        row = {"t_s": round(time.time() - started, 1), "step": w}
        timeline.append(row)
        with open(out_dir / "progress.log", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + chr(10))

    cs = job.get("construction_source") or {}
    if job.get("derivation") != "SOURCE_SURFACE_RETOPOLOGY" or not cs:
        raise common.JobError("the job carries no bound SOURCE_SURFACE_RETOPOLOGY work")
    acceptance = job.get("acceptance")
    binding = "BOUND_BY_PLAN"
    if acceptance is None:
        acceptance, binding = PRE_BINDING_ACCEPTANCE, "EXPLORATORY_UNBOUND"
    n_interior = max(int(acceptance["correspondence"]["min_face_interior_samples"]), 20000)
    src_path = _abs(repo_root, cs["path"])
    if _sha(src_path) != cs["sha256"]:
        raise common.JobError("the construction source no longer hashes to its binding")
    apps = cs.get("appearance_sources") or []
    if len(apps) != 1:
        raise common.JobError("exactly one appearance source must be bound, got %d" % len(apps))
    app = apps[0]
    app_path = _abs(repo_root, app["path"])
    app_sha = _sha(app_path)
    if app_sha != app["sha256"]:
        raise common.JobError("the appearance source no longer hashes to its binding")
    subject = Path(job["subject"]["path"])
    subject_sha = _sha(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the named parent")
    plan = json.loads(Path(job["camera_plan"]).read_text(encoding="utf-8"))
    closeups = [p for p in plan if p["name"].startswith("closeup-")]
    mark("bound source %s, appearance %s, parent %s, acceptance %s"
         % (cs["sha256"][:12], app_sha[:12], subject_sha[:12], binding))

    # ---- an isolated scene: the source cuffs and the master's own material --
    bpy.ops.wm.read_homefile(use_empty=True)
    names = list(cs["objects"])
    with bpy.data.libraries.load(str(src_path), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n in names]
    sources = {}
    for o in dst.objects:
        if o is not None:
            bpy.context.scene.collection.objects.link(o)
            sources[o.name] = o
    missing = [n for n in names if n not in sources]
    if missing:
        raise common.JobError("the construction source lacks %s" % missing)
    with bpy.data.libraries.load(str(app_path), link=False) as (msrc, mdst):
        mdst.materials = list(msrc.materials)
    mat = next((m for m in mdst.materials if m is not None and m.node_tree and
                any(getattr(n, "image", None) is not None for n in m.node_tree.nodes)), None)
    if mat is None:
        raise common.JobError("the appearance source carries no image-textured material")
    graph = [[l.from_node.bl_idname, getattr(getattr(l.from_node, "image", None), "name", None),
              l.from_socket.name, l.to_node.bl_idname, l.to_socket.name] for l in mat.node_tree.links]
    base_img = next(l.from_node.image for l in mat.node_tree.links
                    if l.to_socket.name == "Base Color" and getattr(l.from_node, "image", None) is not None)
    normal_used = any(l.to_node.bl_idname == "ShaderNodeNormalMap" for l in mat.node_tree.links)
    mat_name, base_name, atlas_px = mat.name, base_img.name, int(max(base_img.size))
    custom_normals = {n: bool(sources[n].data.has_custom_normals) for n in names}
    for o in sources.values():
        o.data.materials.clear()
        o.data.materials.append(mat)
    mark("isolated scene %s; material %s (normal map in use %s); custom split normals %s"
         % (sorted(sources), mat_name, normal_used, custom_normals))

    rng = np.random.default_rng(SEED)
    report, kept, delivered, proof_objects, frames, side_ctx = {}, {}, {}, {}, {}, {}
    grid = [REFERENCE] + [(s, t) for s in STRATEGIES for t in TARGETS]
    measure_t0, measured = time.time(), 0
    for name in names:
        S = sources[name]
        side = "Left" if name.endswith("Left") else "Right"
        A_s = mesh_arrays(S)
        frames[name] = cuff_frame(A_s["co"])
        tree_s = tree_of(A_s)
        s_pts, _s_uvs, _ = area_samples(A_s, n_interior, rng)
        F = source_features(S, A_s)
        src_topo = topology(S)
        feat = {"topology": src_topo, "source_triangles": int(len(A_s["tv"])), "source_vertices": int(len(A_s["co"])),
                "boundary_vertices": int(F["boundary"].sum()), "uv_seam_vertices": int(F["seam"].sum()),
                "boundary_loops": [len(l) for l in boundary_loops(A_s)],
                "uvjac_protected": int((F["uvjac"] >= np.quantile(F["uvjac"], 1.0 - UVJAC_TOP)).sum()),
                "curvature_protected": int((F["curv"] >= np.quantile(F["curv"], 1.0 - CURV_TOP)).sum())}
        mark("%s source %s" % (side, feat))
        rows = []
        for strategy, target in grid:
            ratio = target if isinstance(target, float) else target / float(len(A_s["tv"]))
            label = "%s-%s" % (strategy, ("%03dpct" % int(round(target * 100))) if isinstance(target, float) else target)
            if measured and (time.time() - measure_t0) / measured * (2 * len(grid)) > MEASURE_BUDGET_S \
                    and (strategy, target) != REFERENCE:
                rows.append({"variant": label, "strategy": strategy, "skipped": "measurement budget"})
                mark("%s %s SKIPPED: projected measurement time over %.0fs" % (side, label, MEASURE_BUDGET_S))
                continue
            t0 = time.time()
            pre_note = None
            if strategy in FEATURELINE:
                base_obj, protect, pre_note = featureline_base(bpy, S, side, strategy, atlas_px)
                n_base = len(mesh_arrays(base_obj)["tv"])
                ratio = (target / float(n_base)) if not isinstance(target, float) else target
                P = decimate_copy(bpy, base_obj, "af_cuff_%s_%s" % (side, label), protect, ratio)
            else:
                protect = protected_set(strategy, F)
                P = decimate_copy(bpy, S, "af_cuff_%s_%s" % (side, label), protect, ratio)
            secs = time.time() - t0
            A_p, smp = measure(A_s, tree_s, s_pts, P, n_interior, rng, atlas_px)
            measured += 1
            verdict = meets(acceptance, smp)
            topo = topology(P)
            topo["preserved"] = (topo["boundary_loops"] == src_topo["boundary_loops"]
                                 and topo["non_manifold_edges"] <= src_topo["non_manifold_edges"]
                                 and topo["non_manifold_vertices"] <= src_topo["non_manifold_vertices"])
            off = smp["uv_offset_texels"]
            rim = smp["source_to_candidate_mm"][:len(A_s["co"])][F["boundary"]]
            row = {"variant": label, "object": P.name, "strategy": strategy, "target_triangles": target,
                   "ratio": round(ratio, 5), "triangles": int(len(A_p["tv"])), "vertices": int(len(A_p["co"])),
                   "protected_vertices": int(protect.sum()), "decimate_seconds": round(secs, 2),
                   "featureline": pre_note,
                   "acceptance": verdict, "topology": topo,
                   "valid": bool(verdict["pass"] and topo["preserved"]),
                   "candidate_to_source": summary(smp["candidate_to_source_mm"]),
                   "source_to_candidate": summary(smp["source_to_candidate_mm"]),
                   "sampling": smp["sampling"],
                   "geometry_sha256": geometry_sha(A_p),
                   "diagnostics": {
                       "status": ("the uv_offset area fraction is BOUND through acceptance.appearance when the "
                                  "plan binds it; every other figure here is DIAGNOSTIC and never selects"),
                       "uv_offset_texels": {"p50": round(float(np.percentile(off, 50)), 3),
                                            "p95": round(float(np.percentile(off, 95)), 3),
                                            "p99": round(float(np.percentile(off, 99)), 3),
                                            "max": round(float(np.max(off)), 3),
                                            "area_fraction_over_2px": round(float(np.mean(off > 2)), 5),
                                            "area_fraction_over_8px": round(float(np.mean(off > 8)), 5),
                                            "area_fraction_over_64px": round(float(np.mean(off > 64)), 5),
                                            "atlas_px": atlas_px},
                       "rim_source_to_candidate_mm": summary(rim) if rim.size else None}}
            rows.append(row)
            kept[P.name] = {"A": A_p, "smp": smp, "row": row, "side": side, "source": name}
            mark("%s %s: %d tris (protected %d), c->s p99 %.3f max %.3f | s->c p99 %.3f max %.3f | %s | uv off p99 %.1f px (%.1fs)"
                 % (side, label, row["triangles"], row["protected_vertices"],
                    verdict["candidate_to_source"]["p99_mm"], verdict["candidate_to_source"]["max_mm"],
                    verdict["source_to_candidate"]["p99_mm"], verdict["source_to_candidate"]["max_mm"],
                    ("MEETS" if verdict["pass"] else "fails") + ("" if topo["preserved"] else " TOPOLOGY-CHANGED %s" % topo),
                    row["diagnostics"]["uv_offset_texels"]["p99"],
                    time.time() - t0))
        ok = [r for r in rows if "skipped" not in r and r["valid"]]
        pick = min(ok, key=lambda r: (r["triangles"], TIE_ORDER.index(r["strategy"]))) if ok else None
        economical = {}
        for strategy in STRATEGIES:
            mine = [r for r in rows if r.get("strategy") == strategy and "skipped" not in r]
            if not mine:
                continue
            passing = [r for r in mine if r["valid"]]
            economical[strategy] = min(passing or mine, key=lambda r: r["triangles"])["object"]
        ref_obj = next(r["object"] for r in rows if r.get("strategy") == REFERENCE[0])
        series = [r["object"] for r in rows if r.get("strategy") == SERIES and "skipped" not in r]
        keep = (set(economical.values()) | {ref_obj} | ({pick["object"]} if pick else set()) | set(series)
                | {r["object"] for r in ok})
        for r in rows:
            if "skipped" in r or r["object"] in keep:
                continue
            o_ = bpy.data.objects[r["object"]]
            me_ = o_.data
            bpy.data.objects.remove(o_, do_unlink=True)
            bpy.data.meshes.remove(me_)
            kept.pop(r["object"], None)
        report[side] = {"source_object": name, "features": feat, "variants": rows,
                        "selected": pick["variant"] if pick else None,
                        "selection_rule": ("the fewest triangles among variants meeting the bound acceptance "
                                           "(both directions, p99 AND max) AND preserving the source topology "
                                           "(same boundary loops, no new non-manifold edge or vertex); ties broken by the declared "
                                           "construction order %s; diagnostics never select; no fallback -- "
                                           "NONE when nothing meets it. The DELIVERED garment is then the fewest "
                                           "TOTAL triangles (outer + closure) among those whose closed garment is "
                                           "valid (see `delivered`)" % (TIE_ORDER,)),
                        "economical": economical, "reference": ref_obj, "series": series}
        side_ctx[side] = {"name": name, "source_vertices": int(len(A_s["co"])), "ok": ok, "ref": ref_obj}
        mark("%s selected %s; economical %s" % (side, report[side]["selected"], economical))

    for o_, _p, _n in list(_FEATURELINE_CACHE.values()):
        me_ = o_.data
        bpy.data.objects.remove(o_, do_unlink=True)
        bpy.data.meshes.remove(me_)
    _FEATURELINE_CACHE.clear()

    # ---- closure for every kept candidate (cost + validity) -----------------
    closure = {}
    need = {r["object"] for c in side_ctx.values() for r in c["ok"]} | {c["ref"] for c in side_ctx.values()}
    for oname, k in list(kept.items()):
        if oname not in need:
            continue
        frame = frames[k["source"]]
        tree_o = tree_of(k["A"])
        tried, best = [], None
        for K, M, inset, lip, lipdir, depth in CLOSURE_GRID:
            cl, why = build_closure(k["A"], frame, K, M, tree_o, inset, lip, lipdir, depth)
            if cl is None:
                tried.append({"K": K, "M": M, "inset_mm": inset, "lip_step": lip, "lip_dir": lipdir, "depth_mm": depth, "refused": why})
                continue
            v = closure_valid(k["A"], cl, tree_o)
            cost = int(len(cl["tris"]))
            tried.append({"K": K, "M": M, "inset_mm": inset, "lip_step": lip, "lip_dir": lipdir, "depth_mm": depth, "triangles": cost, **v})
            if v["valid"] and (best is None or cost < best[0]):
                best = (cost, K, M, cl, inset, lip, lipdir, depth)
        entry = {"grid": tried, "wall_mm": WALL_MM, "rim_inset_mm": RIM_INSET_MM}
        if best is not None:
            o_c, topo = closure_object(bpy, bpy.data.objects[oname], oname + "_closed", k["A"], best[3])
            entry.update({"triangles": best[0], "K": best[1], "M": best[2], "inset_mm": best[4], "lip_step": best[5], "lip_dir": best[6], "depth_mm": best[7], "object": o_c.name, "topology": topo,
                          "closed": topo["boundary_edges"] == 0 and topo["non_manifold_edges"] == 0
                          and topo["faces_refused"] == 0 and topo["self_intersections"] == 0
                          and topo["material_indices"] == [0] and topo["signed_volume_mm3"] > 0
                          and (topo["closure_vertex_placement_max_mm"] or 0) < 0.01
                          and topo["outer_vertex_moved_max_mm"] < 0.01})
            k["closure"] = best[0]
            base_ = len(k["A"]["co"])
            k["inner_wall"] = {"verts": best[3]["verts"],
                               "tris": np.array([t for t in best[3]["tris"].tolist() if min(t) >= base_]) - base_}
        closure[oname] = entry
        mark("closure %s: %s; grid %s" % (oname, {kk: entry.get(kk) for kk in ("triangles", "K", "M", "closed")},
                                          [(g["K"], g["M"], g.get("refused") or (g.get("triangles"), g.get("closure_outer_crossings"), g.get("closure_self_crossings"), g.get("min_wall_clearance_mm"))) for g in tried[:9]]))

    # ---- the DELIVERED garment: the cheapest valid CLOSED one ---------------
    # (run 224906Z: the outer surface chosen first -- Left coarse-1700 -- could
    # not be closed without its lip crossing the rim; the deliverable is the
    # closed garment, so the choice is made over closed garments)
    for side, ctx in side_ctx.items():
        closable = [r for r in ctx["ok"] if closure.get(r["object"], {}).get("closed")]
        if closable:
            best_r = min(closable, key=lambda r: (r["triangles"] + closure[r["object"]]["triangles"],
                                                  TIE_ORDER.index(r["strategy"])))
            dname, status = best_r["object"], "MEETS_ACCEPTANCE_AND_CLOSES"
        elif ctx["ok"]:
            best_r = min(ctx["ok"], key=lambda r: (r["triangles"], TIE_ORDER.index(r["strategy"])))
            dname, status = best_r["object"], "MEETS_ACCEPTANCE_NO_VALID_CLOSURE"
        else:
            best_r, dname, status = None, ctx["ref"], "NOTHING_MEETS_ACCEPTANCE"
        delivered[side] = {"object": dname, "status": status,
                           "total_triangles": (kept[dname]["row"]["triangles"]
                                               + (closure.get(dname, {}).get("triangles") or 0))}
        report[side]["selected"] = best_r["variant"] if best_r else None
        k = kept[dname]
        attr = bpy.data.objects[dname].data.attributes.get("af_master_face")
        proof_objects[ctx["name"]] = {
            "candidate_object": dname, "candidate_vertex_count": int(len(k["A"]["co"])),
            "source_vertex_count": ctx["source_vertices"],
            "source_face_ids": sorted({int(x.value) for x in attr.data}) if attr is not None else [],
            "samples": {"candidate_to_source_mm": [round(float(x), 5) for x in k["smp"]["candidate_to_source_mm"]],
                        "source_to_candidate_mm": [round(float(x), 5) for x in k["smp"]["source_to_candidate_mm"]]},
            "appearance_samples": {"uv_offset_texels": [round(float(x), 3) for x in k["smp"]["uv_offset_texels"]],
                                   "atlas_px": atlas_px},
            "sampling": {kk: v for kk, v in k["smp"]["sampling"].items() if kk != "seed"}}
        mark("%s delivered %s (%s, total %d)" % (side, dname, status, delivered[side]["total_triangles"]))

    # ---- save the isolated pilot -------------------------------------------
    pilot_blend = out_dir / "pilot.blend"
    for side in SIDES:
        if side in delivered:
            bpy.data.objects[delivered[side]["object"]]["af_delivered"] = delivered[side]["status"]
    bpy.ops.wm.save_as_mainfile(filepath=str(pilot_blend), copy=True)
    pilot_sha = _sha(pilot_blend)
    from blender_scripts.authoring import stage_report
    stage_report.write_stage_report(pilot_blend, "lord_z cuff source pilot",
                                    extra={"operation_id": job.get("operation_id"),
                                           "derivation": job["derivation"],
                                           "construction_source_sha256": cs["sha256"]})
    mark("pilot saved %s" % pilot_sha[:12])

    # ---- boards --------------------------------------------------------------
    images, render_error = {}, None
    sets = {"source": list(names), "ref012": [report[s]["reference"] for s in SIDES if s in report]}
    for strategy in STRATEGIES:
        objs = [report[s]["economical"][strategy] for s in SIDES
                if s in report and strategy in report[s]["economical"]]
        if objs:
            sets[strategy] = objs
    for i_ in range(len(TARGETS)):
        objs = [report[s]["series"][i_] for s in SIDES if s in report and len(report[s]["series"]) > i_]
        if objs:
            sets["series-%d" % TARGETS[i_]] = objs
    closed = [closure[delivered[s]["object"]]["object"] for s in SIDES
              if s in delivered and closure.get(delivered[s]["object"], {}).get("object")]
    if closed:
        sets["closed"] = closed
    try:
        for label, allow in sets.items():
            images[label] = W.render_set(plan, out_dir / "boards" / label, label, allow=allow)
            mark("rendered set %s" % label)
        images["diagnostic"] = diagnostic_closeups(bpy, closeups, sets, mat, out_dir / "boards" / "diagnostic")
    except Exception:                                            # pragma: no cover
        import traceback
        render_error = traceback.format_exc()
        mark("render error %s" % render_error[-300:])

    # ---- the parent, opened read-only and never saved: the intended fit ------
    carry = {}
    for side in SIDES:
        if side in delivered:
            n = report[side]["source_object"]
            carry[n] = {"A": kept[delivered[side]["object"]]["A"], "frame": frames[n], "side": side,
                        "inner_wall": kept[delivered[side]["object"]].get("inner_wall")}
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects["af_candidate"]
    CC._rest(next(o for o in bpy.data.objects if o.type == "ARMATURE"))
    bpy.context.view_layer.update()
    B = mesh_arrays(body)
    fit = {}
    for n, cdat in carry.items():
        fit[cdat["side"]] = intended_fit(bpy, B, cdat)
        mark("intended fit %s: %s" % (cdat["side"], {k: fit[cdat["side"]].get(k) for k in
                                                       ("hidden_safe_triangles", "in_shell_vertices",
                                                        "poking_vertices", "safe_saving_triangles")}))
    try:
        images["parent"] = W.render_set(plan, out_dir / "boards" / "parent", "parent")
    except Exception:                                            # pragma: no cover
        import traceback
        render_error = (render_error or "") + traceback.format_exc()

    # ---- budget ----------------------------------------------------------------
    parent_tris = int(len(B["tv"]))
    per_side = {}
    for side in SIDES:
        if side not in delivered:
            continue
        oname = delivered[side]["object"]
        per_side[side] = {"delivered": oname, "delivered_status": delivered[side]["status"],
                          "outer_triangles": kept[oname]["row"]["triangles"],
                          "closure_triangles": closure.get(oname, {}).get("triangles"),
                          "safe_hidden_saving_triangles": fit.get(side, {}).get("safe_saving_triangles", 0)}
    total = parent_tris + sum(v["outer_triangles"] + (v["closure_triangles"] or 0)
                              - v["safe_hidden_saving_triangles"] for v in per_side.values())
    # the same arithmetic for every kept economical candidate, so the tradeoff is visible
    options = {}
    for side in per_side:
        options[side] = {}
        for oname, k in kept.items():
            if k["side"] == side:
                options[side][oname] = {"outer": k["row"]["triangles"], "closure": k.get("closure"),
                                        "meets_acceptance": k["row"]["acceptance"]["pass"]}
    budget = {"parent_triangles": parent_tris, "ceiling": CEILING, "per_side": per_side,
              "integration_total": total, "deficit": total - CEILING,
              "closure_counted": all(v["closure_triangles"] is not None for v in per_side.values()),
              "kept_candidates": options,
              "note": ("hidden saving is the MEASURED saving of a boundary-locked simplification of parent faces "
                       "classified hidden-safe at the intended fit (inside the inner wall by %.1f mm, %.1f mm from "
                       "either rim), evaluated against the DELIVERED outer surface; parent vertices inside the "
                       "garment shell or poking through are counted in `intended_fit` and are NOT savings. No "
                       "visible-body triangle is counted." % (HIDDEN_RADIAL_MARGIN_MM, HIDDEN_AXIAL_MARGIN_MM))}

    # ---- the consumption proof, then the receipt -------------------------------
    proof = {"schema": PROOF_SCHEMA, "operation_id": str(job.get("operation_id") or ""),
             "action": job.get("action"),
             "candidate": {"path": str(pilot_blend), "sha256": pilot_sha},
             "construction_source": {k: cs[k] for k in ("id", "path", "sha256", "objects") if k in cs},
             "appearance_sources": [{"id": app.get("id"), "path": app["path"], "sha256": app_sha}],
             "acceptance_binding": binding,
             "per_object": proof_objects,
             "diagnostics": {"note": "never read by the gate", "delivered": delivered}}
    proof_path = out_dir / "consumption-proof.json"
    common.write_json_lf(proof_path, proof, exclusive=True)
    proof_sha = _sha(proof_path)
    cons_summary = {n: {"candidate_to_source": summary(p["samples"]["candidate_to_source_mm"]),
                        "source_to_candidate": summary(p["samples"]["source_to_candidate_mm"])}
                    for n, p in proof_objects.items()}
    ap = acceptance.get("appearance")
    if ap is not None:
        for n, p in proof_objects.items():
            off = np.asarray(p["appearance_samples"]["uv_offset_texels"], dtype=np.float64)
            cons_summary[n]["appearance"] = {"area_fraction_over": round(float(np.mean(off > ap["uv_offset_texels"])), 6),
                                             "threshold_texels": ap["uv_offset_texels"]}
    all_meet = all(delivered[s]["status"] == "MEETS_ACCEPTANCE_AND_CLOSES" for s in delivered)
    receipt = {
        "schema": SCHEMA, "action": job.get("action"), "operation_id": str(job.get("operation_id") or ""),
        "verdict": ("EXPLORATORY_UNBOUND" if binding != "BOUND_BY_PLAN" else
                    "PILOT_BUILT" if all_meet and not render_error else "PILOT_DIAGNOSTIC"),
        "derivation": job["derivation"], "construction_source": cs, "acceptance": acceptance,
        "acceptance_binding": binding,
        "subject": {"path": str(subject), "sha256": subject_sha, "role": "parent, opened read-only, never saved"},
        "candidate": {"path": str(pilot_blend), "sha256": pilot_sha},
        "pilot": {"path": str(pilot_blend), "sha256": pilot_sha, "isolated": True, "approves": "NOTHING"},
        "source_consumption": {"proof": {"path": str(proof_path), "sha256": proof_sha},
                               "summary": cons_summary},
        "delivered": delivered,
        "material": {"name": mat_name, "graph": graph, "base_image": base_name, "atlas_px": atlas_px,
                     "normal_map_in_use": normal_used, "source_custom_split_normals": custom_normals},
        "sides": report, "closure": closure, "intended_fit": fit, "budget": budget,
        "images": images, "camera_plan": plan, "render_error": render_error,
        "approves": "NOTHING. Gary judges appearance.",
        "timeline": timeline, "seconds": round(time.time() - started, 1),
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def intended_fit(bpy, B, cdat):
    """Classify parent vertices under the cuff; measure the safe hidden-only saving."""
    import bmesh
    frame, A = cdat["frame"], cdat["A"]
    tree = tree_of(A)
    iw = cdat.get("inner_wall")
    if iw is None:
        return {"refused": "the delivered candidate has no valid closure, so no inner wall to fit against",
                "safe_saving_triangles": 0}
    wall_tree = tree_of({"co": iw["verts"], "tv": iw["tris"]})
    loops = boundary_loops(A)
    if len(loops) != 2:
        return {"refused": "the delivered outer surface has %d boundary loops" % len(loops),
                "safe_saving_triangles": 0}
    st = [loop_station(A, l, frame) for l in loops]
    lo, hi = (0, 1) if np.mean(st[0][1]) < np.mean(st[1][1]) else (1, 0)
    s, th, r = cyl(B["co"], frame)
    s_lo = interp_periodic(th, *st[lo])
    s_hi = interp_periodic(th, *st[hi])
    near = np.nonzero((s > s_lo) & (s < s_hi) & (r < 0.09))[0]
    cls = np.zeros(len(B["co"]), dtype=np.int8)            # 0 outside the span, 1 hidden, 2 shell, 3 poking
    miss = 0
    wall, margin = WALL_MM / 1000.0, HIDDEN_RADIAL_MARGIN_MM / 1000.0
    for i in near:
        ro = ray_radius(tree, frame, float(s[i]), float(th[i]))
        ri = ray_radius(wall_tree, frame, float(s[i]), float(th[i]))
        if ro is None:
            miss += 1
            cls[i] = 2
            continue
        axial_ok = ((s[i] - s_lo[i]) * 1000 >= HIDDEN_AXIAL_MARGIN_MM
                    and (s_hi[i] - s[i]) * 1000 >= HIDDEN_AXIAL_MARGIN_MM)
        if r[i] > ro:
            cls[i] = 3
        elif ri is None or r[i] >= ri - margin or not axial_ok:
            cls[i] = 2
        else:
            cls[i] = 1
    hidden_faces = np.nonzero(np.all(cls[B["tv"]] == 1, axis=1))[0]
    out = {"span_vertices": int(len(near)), "ray_misses_counted_as_shell": miss,
           "hidden_safe_vertices": int(np.sum(cls == 1)), "in_shell_vertices": int(np.sum(cls == 2)),
           "poking_vertices": int(np.sum(cls == 3)), "hidden_safe_triangles": int(len(hidden_faces)),
           "span_triangles_touching": int(np.sum(np.any(cls[B["tv"]] > 0, axis=1))),
           "classification": ("hidden: inside the delivered closure's INNER WALL by >= %.1f mm and >= %.1f mm "
                              "from both rims; shell: between that and the outer surface, or too near a rim, or "
                              "no inner wall on its ray; poking: outside the outer surface"
                              % (HIDDEN_RADIAL_MARGIN_MM, HIDDEN_AXIAL_MARGIN_MM))}
    trials = patch_saving(bpy, B["co"], B["tv"][hidden_faces], wall_tree, frame)
    out["hidden_patch_trials"] = trials
    out["safe_saving_triangles"] = max((t["saving"] for t in trials if t["all_vertices_still_hidden"]), default=0)
    # PROJECTION, not performed: the parent's under-cuff surface (shell / poking
    # vertices at least the rim margin inside both rims) conformed radially inside
    # the wall, in memory. It is what the integration step would do to d45's own
    # painted cuff once the garment covers it; the number is what that would free.
    co = B["co"].copy()
    c, axis, ref, ref2 = frame
    moved = 0
    for i in near:
        if cls[i] not in (2, 3):
            continue
        if not ((s[i] - s_lo[i]) * 1000 >= HIDDEN_AXIAL_MARGIN_MM
                and (s_hi[i] - s[i]) * 1000 >= HIDDEN_AXIAL_MARGIN_MM):
            continue
        ri = ray_radius(wall_tree, frame, float(s[i]), float(th[i]))
        if ri is None:
            continue
        rn = ri - 2 * margin
        d = math.cos(th[i]) * ref + math.sin(th[i]) * ref2
        co[i] = c + axis * s[i] + d * rn
        cls[i] = 1
        moved += 1
    conf_faces = np.nonzero(np.all(cls[B["tv"]] == 1, axis=1))[0]
    ctrials = patch_saving(bpy, co, B["tv"][conf_faces], wall_tree, frame)
    out["conform_projection"] = {
        "status": "PROJECTION -- requires the integration step; nothing was moved in the parent",
        "vertices_conformed": moved, "hidden_triangles_after_conform": int(len(conf_faces)),
        "trials": ctrials,
        "saving_triangles": max((t["saving"] for t in ctrials if t["all_vertices_still_hidden"]), default=0)}
    return out


def patch_saving(bpy, co, faces, tree, frame):
    """Simplify exactly these parent triangles (boundary locked) in memory; report
    what each ratio saves and whether every vertex stays hidden."""
    import bmesh
    if len(faces) == 0:
        return []
    margin = HIDDEN_RADIAL_MARGIN_MM / 1000.0
    used = np.unique(faces)
    remap = {int(v): k for k, v in enumerate(used)}
    trials = []
    for ratio in HIDDEN_RATIOS:
        me = bpy.data.meshes.new("_af_hidden_patch")
        me.from_pydata(co[used].tolist(), [], [tuple(remap[int(x)] for x in t) for t in faces])
        me.update()
        o = bpy.data.objects.new("_af_hidden_patch", me)
        bpy.context.scene.collection.objects.link(o)
        bm = bmesh.new()
        bm.from_mesh(me)
        bnd = sorted({v.index for e in bm.edges if e.is_boundary for v in e.verts})
        bm.free()
        vg = o.vertex_groups.new(name="_af_collapse")
        free = sorted(set(range(len(me.vertices))) - set(bnd))
        if free:
            vg.add(free, 1.0, "REPLACE")
        if bnd:
            vg.add(bnd, 0.0, "REPLACE")
        mod = o.modifiers.new("_af_hidden", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.vertex_group = "_af_collapse"
        mod.use_collapse_triangulate = True
        mod.ratio = ratio
        with bpy.context.temp_override(object=o, active_object=o):
            bpy.ops.object.modifier_apply(modifier=mod.name)
        Ap = mesh_arrays(o)
        s2, th2, r2 = cyl(Ap["co"], frame)
        still, worst = 0, -1e9
        for i in range(len(Ap["co"])):
            ri = ray_radius(tree, frame, float(s2[i]), float(th2[i]))
            if ri is None:
                continue
            worst = max(worst, (r2[i] - ri) * 1000.0)
            if r2[i] < ri:
                still += 1
        trials.append({"ratio": ratio, "triangles_before": int(len(faces)), "triangles_after": int(len(Ap["tv"])),
                       "all_vertices_still_hidden": still == len(Ap["co"]),
                       "vertices_outside_inner_wall": int(len(Ap["co"]) - still),
                       "worst_vertex_vs_inner_wall_mm": round(worst, 3),
                       "saving": int(len(faces) - len(Ap["tv"]))})
        bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.meshes.remove(me)
    return trials


def diagnostic_closeups(bpy, closeups, sets, mat, out):
    """UV-checker and no-normal-map renders at the close-up cameras, per set."""
    rows = {}
    if not closeups:
        return rows
    checker = bpy.data.materials.new("af_diag_uvchecker")
    checker.use_nodes = True
    nt = checker.node_tree
    bsdf = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ck = nt.nodes.new("ShaderNodeTexChecker")
    ck.inputs["Scale"].default_value = 256.0
    ck.inputs["Color1"].default_value = (0.9, 0.9, 0.9, 1.0)
    ck.inputs["Color2"].default_value = (0.05, 0.05, 0.05, 1.0)
    nt.links.new(tc.outputs["UV"], ck.inputs["Vector"])
    nt.links.new(ck.outputs["Color"], bsdf.inputs["Base Color"])
    nonorm = mat.copy()
    nonorm.name = "af_diag_no_normal_map"
    for l in list(nonorm.node_tree.links):
        if l.to_socket.name == "Normal" and l.to_node.bl_idname == "ShaderNodeBsdfPrincipled":
            nonorm.node_tree.links.remove(l)
    for treatment, dmat in (("uvchecker", checker), ("nonormalmap", nonorm)):
        render_common.configure_scene(treatment="textured", resolution=render_common.BOARD_RESOLUTION)
        render_common.colour_management(bpy.context.scene)
        for label, allow in sets.items():
            saved = {}
            for n in allow:
                o = bpy.data.objects[n]
                saved[n] = [o.data.materials[i] for i in range(len(o.data.materials))]
                for i in range(len(o.data.materials)):
                    o.data.materials[i] = dmat
            try:
                for p in closeups:
                    aim = np.asarray(p["aim"], dtype=np.float64)
                    eye = np.asarray(p["direction"], dtype=np.float64)
                    eye /= float(np.linalg.norm(eye))
                    cam = render_common.place_camera(
                        "dg_%s_%s_%s" % (label, treatment, p["name"]),
                        {"position_m": (aim + eye * (p["frame_m"] * 85.0 / 36.0)).tolist(),
                         "look_at_m": aim.tolist(), "focal_mm": 85.0})
                    path = Path(out) / label / ("%s-%s-%s.png" % (label, p["name"], treatment))
                    block = render_common.render_to(path, cam, treatment="textured", allow_list=list(allow),
                                                    subject="candidate", tile="whole-character",
                                                    subject_of={n: "candidate" for n in allow})
                    sha, size = common.sha256_file(path)
                    rows[path.name] = {"path": str(path), "sha256": sha, "bytes": size, "view": p["name"],
                                       "treatment": treatment, "set": label, "camera": block}
            finally:
                for n, mats in saved.items():
                    o = bpy.data.objects[n]
                    for i, m in enumerate(mats):
                        o.data.materials[i] = m
    return rows
