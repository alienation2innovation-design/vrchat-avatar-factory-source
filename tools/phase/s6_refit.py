"""S6-T2: least-squares refit of a decimated shell to its source surface.

A quadric collapse followed by a snap onto the source leaves every low-poly vertex ON the surface, so every edge midpoint and face centre sits inside a convex surface by the chord sag (L^2 / 8r): the error is one-sided and as large as it can be.  The best polyhedral approximation
of a given topology puts the vertices slightly proud of convex parts and slightly inside concave ones, centring the error.  `refit` does that: source samples are assigned to the nearest low-poly surface point, the signed offset along the face normal is averaged per vertex
(barycentric weights), and the vertex moves along its normal by a damped share of it, a few rounds.  Fixed vertices (the rim loops, which the rim rules own) do not move.  Read-only on the source; the step is capped so a refit can never pull the shell away from the surface it fits.

    refit(lo_V, lo_F, hi_V, hi_F, fixed=None, rounds=6, damp=0.7, step_cap_m=0.0015, total_cap_m=0.004) -> V, report
    one_way(lo_V, lo_F, hi_V, hi_F) -> mm distances of lo vertices / edge midpoints / face centres to the source (the S5 D3 measure)
    reverse(lo_V, lo_F, hi_V, hi_F) -> mm distances of the source samples to the low-poly surface (guards against a refit that drifts away from parts of the source)
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from tools.phase import s2_garment_derive as D


def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)


def vertex_normals(V, F):
    fn = face_normals(V, F)
    a = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], a)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-18), fn


def lo_samples(V, F, per_face=24, seed=1):
    rng = np.random.default_rng(seed)
    bary = rng.dirichlet([1, 1, 1], size=(len(F), per_face))
    P = np.einsum("nkj,njd->nkd", bary, V[F]).reshape(-1, 3)
    return P, np.repeat(np.arange(len(F)), per_face), bary.reshape(-1, 3)


def one_way(lo_V, lo_F, hi_V, hi_F):
    return D.correspondence(lo_V, lo_F, hi_V, hi_F)


def reverse(lo_V, lo_F, hi_V, hi_F, n=200000, seed=3):
    rng = np.random.default_rng(seed)
    tri = hi_V[hi_F]
    pick = rng.integers(0, len(hi_F), size=min(n, len(hi_F) * 2))
    b = rng.dirichlet([1, 1, 1], size=len(pick))
    S = np.einsum("nj,njd->nd", b, tri[pick])
    P, _, _ = lo_samples(lo_V, lo_F, per_face=24)
    return cKDTree(P).query(S)[0] * 1000.0


def refit(lo_V, lo_F, hi_V, hi_F, fixed=None, rounds=6, damp=0.7, step_cap_m=0.0015, total_cap_m=0.004, n_src=400000, seed=5, snap=None, clamp_mm=1.5):
    V = np.asarray(lo_V, np.float64).copy()
    V0 = V.copy()
    fixed = np.zeros(len(V), bool) if fixed is None else fixed
    rng = np.random.default_rng(seed)
    tri = hi_V[hi_F]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    pick = rng.choice(len(hi_F), size=min(n_src, 4 * len(hi_F)), p=area / area.sum())
    b = rng.dirichlet([1, 1, 1], size=len(pick))
    S = np.einsum("nj,njd->nd", b, tri[pick])
    hist = []
    for r in range(rounds):
        P, fid, bary = lo_samples(V, lo_F)
        _, j = cKDTree(P).query(S)
        vn, fn = vertex_normals(V, lo_F)
        off = np.einsum("nd,nd->n", S - P[j], fn[fid[j]])                       # signed offset of the source sample from the low-poly surface, along that face's normal
        f = fid[j]
        w = bary[j]
        num = np.zeros(len(V))
        den = np.zeros(len(V))
        for k in range(3):
            np.add.at(num, lo_F[f, k], w[:, k] * off)
            np.add.at(den, lo_F[f, k], w[:, k])
        mean = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
        step = np.clip(damp * mean, -step_cap_m, step_cap_m)
        step[fixed] = 0.0
        Vn = V + vn * step[:, None]
        tot = np.linalg.norm(Vn - V0, axis=1)
        over = tot > total_cap_m
        if over.any():
            Vn[over] = V0[over] + (Vn[over] - V0[over]) * (total_cap_m / tot[over])[:, None]
        V = Vn
        if snap is not None:                                     # a vertex that the average pulled off the source (a sharp feature) goes back onto it
            sd, si = snap[0].query(V)
            bad = (sd * 1000.0 > clamp_mm) & ~fixed
            V[bad] = snap[1][si[bad]]
        hist.append(float(np.abs(mean).mean() * 1000.0))
    d = one_way(V, lo_F, hi_V, hi_F)
    return V, {"rounds": rounds, "mean_abs_offset_mm_per_round": hist, "one_way_p95_mm": float(np.percentile(d, 95)), "one_way_max_mm": float(d.max()),
               "moved_p95_mm": float(np.percentile(np.linalg.norm(V - V0, axis=1) * 1000.0, 95)), "fixed_vertices": int(fixed.sum())}


def split_worst(lo_V, lo_F, md, hi_samples_tree, hi_samples, thresh_mm=3.0, rounds=3, max_new=600):
    """Local refinement: every edge whose midpoint is farther than `thresh_mm` from the source is split, the new vertex placed on the nearest source sample.  A few hundred splits repair the worst loci that no
    vertex move can (the budget stays ~15k).  `md` is a surface_distance.MeshDistance of the source; `hi_samples_tree` a cKDTree over `hi_samples` (dense source samples)."""
    V = [v for v in np.asarray(lo_V, np.float64)]
    F = [tuple(int(x) for x in f) for f in lo_F]
    added = 0
    for _ in range(rounds):
        arr = np.asarray(V)
        farr = np.asarray(F, np.int64)
        E = np.vstack([farr[:, [0, 1]], farr[:, [1, 2]], farr[:, [2, 0]]])
        E = np.unique(np.sort(E, axis=1), axis=0)
        mid = 0.5 * (arr[E[:, 0]] + arr[E[:, 1]])
        err = md.distance(mid) * 1000.0
        sel = np.flatnonzero(err > thresh_mm)
        if not len(sel) or added >= max_new:
            break
        sel = sel[np.argsort(-err[sel])][: max_new - added]
        V, F, n = _split_edges(V, F, E[sel], mid[sel], hi_samples_tree, hi_samples)
        added += n
    return np.asarray(V), np.asarray(F, np.int32), added


def _split_edges(V, F, E_sel, mids, hi_samples_tree, hi_samples):
    """Split each listed edge at its midpoint snapped onto the nearest source sample (both faces of an interior edge are split, so the mesh stays conforming).  V, F are python lists; returns (V, F, n)."""
    faces_of = {}
    for fi, f in enumerate(F):
        for k in range(3):
            faces_of.setdefault(frozenset((f[k], f[(k + 1) % 3])), set()).add(fi)
    alive = [True] * len(F)
    n = 0
    taken = {tuple(np.round(np.asarray(v) * 1e6).astype(np.int64)) for v in V}          # a snapped point must not coincide with an existing vertex (two vertices at one spot weld into a non-manifold edge)
    for e in range(len(E_sel)):
        a, b = int(E_sel[e, 0]), int(E_sel[e, 1])
        key = frozenset((a, b))
        fs = [fi for fi in faces_of.get(key, ()) if alive[fi]]
        if not fs:
            continue
        cands = hi_samples[hi_samples_tree.query(mids[e], k=24)[1]]
        p = next((c for c in cands if tuple(np.round(c * 1e6).astype(np.int64)) not in taken), None)
        if p is None:                                                    # every nearby source point already holds a vertex: skip (a vertex left at the midpoint would sit OFF the source)
            continue
        taken.add(tuple(np.round(np.asarray(p) * 1e6).astype(np.int64)))
        m = len(V)
        V.append(p)
        n += 1
        for fi in fs:
            f = F[fi]
            k = next(i for i in range(3) if {f[i], f[(i + 1) % 3]} == {a, b})
            pp, qq, rr = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            alive[fi] = False
            for nf in ((pp, m, rr), (m, qq, rr)):
                F.append(nf)
                alive.append(True)
                ni = len(F) - 1
                for j in range(3):
                    faces_of.setdefault(frozenset((nf[j], nf[(j + 1) % 3])), set()).add(ni)
        faces_of.pop(key, None)
    return V, [f for f, ok in zip(F, alive) if ok], n


def insert_at_worst(lo_V, lo_F, md, hi_samples_tree, hi_samples, thresh_mm=3.0, max_new=300):
    """A face whose CENTRE is farther than `thresh_mm` from the source (a ridge or fold the vertices and edge midpoints both miss) gets a vertex at that centre, snapped onto the nearest source sample (1 -> 3 split).
    split_worst places its vertex at an EDGE midpoint, which cannot reach a peak inside a triangle; this reaches it.  Returns (V, F, added)."""
    V = np.asarray(lo_V, np.float64)
    F = np.asarray(lo_F, np.int64)
    cen = V[F].mean(1)
    err = md.distance(cen) * 1000.0
    sel = np.flatnonzero(err > thresh_mm)
    if not len(sel):
        return V, F.astype(np.int32), 0
    sel = sel[np.argsort(-err[sel])][:max_new]
    taken = {tuple(np.round(v * 1e6).astype(np.int64)) for v in V}
    cands = hi_samples[hi_samples_tree.query(cen[sel], k=24)[1]]
    ok_ = np.zeros(len(sel), bool)
    P = np.empty((len(sel), 3))
    for i_, cs in enumerate(cands):                                       # the nearest source sample no other vertex already holds (a vertex on a vertex welds into a non-manifold edge)
        pick_ = next((c for c in cs if tuple(np.round(c * 1e6).astype(np.int64)) not in taken), None)
        if pick_ is not None:
            P[i_] = pick_
            ok_[i_] = True
            taken.add(tuple(np.round(pick_ * 1e6).astype(np.int64)))
    sel, P = sel[ok_], P[ok_]                                            # a face whose neighbourhood is fully used is left alone rather than given an off-surface vertex
    if not len(sel):
        return V, F.astype(np.int32), 0
    base = len(V)
    keep = np.ones(len(F), bool)
    keep[sel] = False
    new = []
    for k, fi in enumerate(sel):
        a, b, c = F[fi]
        m = base + k
        new += [(a, b, m), (b, c, m), (c, a, m)]
    return np.vstack([V, P]), np.vstack([F[keep], np.asarray(new, np.int64)]).astype(np.int32), int(len(sel))


def refine_worst(lo_V, lo_F, md, hi_samples_tree, hi_samples, limit_mm=3.6, rounds=24, max_new=600, fixed=None):
    """After the LAST refit: take every sample (vertex, edge midpoint, face centre) over `limit_mm` and put a vertex exactly on the source there (an unfixed vertex is snapped onto the source; an edge is split at its
    snapped midpoint; a face centre gets a 1 -> 3 vertex).  Nothing moves afterwards, so the measured maximum is the delivered one.  Returns (V, F, added, history of the maximum)."""
    V = np.asarray(lo_V, np.float64).copy()
    F = np.asarray(lo_F, np.int32)
    fixed = np.zeros(len(V), bool) if fixed is None else np.asarray(fixed, bool)
    hist, added = [], 0
    for _ in range(rounds):
        dv = md.distance(V) * 1000.0
        hist.append(float(max(dv.max(), (md.distance(sample_points(V, F)) * 1000.0).max())))
        if hist[-1] <= limit_mm or added >= max_new:
            break
        bad = np.flatnonzero((dv > limit_mm) & ~fixed)
        if len(bad):
            taken = {tuple(np.round(v * 1e6).astype(np.int64)) for v in V}
            cands = hi_samples[hi_samples_tree.query(V[bad], k=6)[1]]
            for vi, cs in zip(bad, cands):                                    # snap onto the source, never onto a point another vertex already holds (coincident vertices weld into non-manifold edges)
                p = next((c for c in cs if tuple(np.round(c * 1e6).astype(np.int64)) not in taken), None)
                if p is not None:
                    V[vi] = p
                    taken.add(tuple(np.round(p * 1e6).astype(np.int64)))
        V, F, a1 = split_worst(V, F, md, hi_samples_tree, hi_samples, thresh_mm=limit_mm, rounds=1, max_new=max_new - added)
        Fa = np.asarray(F, np.int64)
        cen_err = md.distance(V[Fa].mean(1)) * 1000.0
        worst_faces = np.flatnonzero(cen_err > limit_mm)[: max(1, (max_new - added) // 3)]
        a2 = 0
        if len(worst_faces):
            Ew = np.vstack([Fa[worst_faces][:, [0, 1]], Fa[worst_faces][:, [1, 2]], Fa[worst_faces][:, [2, 0]]])
            Ew = np.unique(np.sort(Ew, axis=1), axis=0)
            Vl, Fl, a2 = _split_edges([v for v in V], [tuple(int(x) for x in f) for f in Fa], Ew, 0.5 * (V[Ew[:, 0]] + V[Ew[:, 1]]), hi_samples_tree, hi_samples)
            V, F = np.asarray(Vl, np.float64), np.asarray(Fl, np.int32)
        fixed = np.concatenate([fixed, np.zeros(len(V) - len(fixed), bool)])
        V, F, a3 = insert_at_worst(V, F, md, hi_samples_tree, hi_samples, thresh_mm=limit_mm, max_new=max(0, max_new - added))
        fixed = np.concatenate([fixed, np.zeros(len(V) - len(fixed), bool)])
        added += a1 + a2 + a3
    return V, F, added, hist


def separate_coincident(V, tol=1e-6, eps=1e-4):
    """Vertices that sit on one point (a snapped refit puts two vertices on the same source sample) weld into non-manifold edges downstream (the garment census welds at `tol`).  The later vertex of each group is nudged
    `eps` metres (0.1 mm) along a fixed pseudo-random direction.  Returns (V', number moved)."""
    V = np.asarray(V, np.float64).copy()
    key = np.round(V / tol).astype(np.int64)
    _, first, inv, cnt = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    rng = np.random.default_rng(7)
    moved = 0
    seen = {}
    for i in range(len(V)):
        g = int(inv[i])
        if cnt[g] > 1:
            if g in seen:
                d = rng.normal(size=3)
                V[i] += eps * d / np.linalg.norm(d)
                moved += 1
            else:
                seen[g] = i
    return V, moved


def collapse_small_loops(V, F, max_edges=4):
    """Close a boundary loop of at most `max_edges` vertices by collapsing it to ONE vertex at its centre (faces that become degenerate are dropped).  A fan fill of a tiny hole whose diagonals are already edges
    elsewhere makes a non-manifold edge; a collapse cannot.  Returns (V', F', number of loops collapsed)."""
    from tools.phase import s6_shell as SH
    V = np.asarray(V, np.float64).copy()
    F = np.asarray(F, np.int64).copy()
    n = 0
    for loop in SH.boundary_loops(F):
        if 3 <= len(loop) <= max_edges:
            l = [int(x) for x in loop]
            V[l[0]] = V[l].mean(0)
            for x in l[1:]:
                F[F == x] = l[0]
            n += 1
    if n:
        keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
        F = F[keep]
    return V, F.astype(np.int32), n


def sample_points(V, F):
    """The S5 D3 sample set: vertices, edge midpoints and face centres of the low-poly shell."""
    return np.vstack([V] + [0.5 * (V[F[:, a]] + V[F[:, b]]) for a, b in ((0, 1), (1, 2), (2, 0))] + [V[F].mean(1)])


def fidelity(V, F, md, exclude=None):
    """garment_source_fidelity with the EXACT point-to-triangle distance to the source (surface_distance.MeshDistance).  The earlier gate measured distance to a point cloud of the source, which overstates by the sample spacing
    (a vertex lying ON the surface read 0.5 to 1.6 mm): p95 1.71 mm there is 1.21 mm exact.  `exclude(points) -> bool mask` removes fit-authored zones from the gated numbers; the excluded numbers are reported beside them."""
    P = sample_points(V, F)
    d = md.distance(P) * 1000.0
    ex = np.zeros(len(P), bool) if exclude is None else np.asarray(exclude(P), bool)
    g = d[~ex]
    out = {"samples": int(len(d)), "p50_mm": float(np.percentile(g, 50)), "p95_mm": float(np.percentile(g, 95)), "max_mm": float(g.max()),
           "all_samples_p95_mm": float(np.percentile(d, 95)), "all_samples_max_mm": float(d.max()), "excluded_samples": int(ex.sum())}
    if ex.any():
        out["excluded_p95_mm"] = float(np.percentile(d[ex], 95))
        out["excluded_max_mm"] = float(d[ex].max())
    return out, P, d


def tri_quality(V, F):
    """4 sqrt(3) A / sum(edge^2): 1 for an equilateral triangle, 0 for a sliver."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e2 = ((b - a) ** 2).sum(1) + ((c - b) ** 2).sum(1) + ((a - c) ** 2).sum(1)
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return 4.0 * np.sqrt(3.0) * area / np.maximum(e2, 1e-18)


def flip_slivers(V, F, passes=12, gain=0.02, max_turn_deg=35.0):
    """Edge flips that raise the worse of the two triangles' quality, never across a rim, never creating a duplicate edge, never turning the surface more than `max_turn_deg` from the faces it replaces.  Returns F, flips."""
    F = np.asarray(F, np.int64).copy()
    cosmax = np.cos(np.radians(max_turn_deg))
    total = 0
    for _ in range(passes):
        q = tri_quality(V, F)
        fn = face_normals(V, F)
        edges = {}
        for fi, f in enumerate(F):
            for k in range(3):
                edges.setdefault((int(f[k]), int(f[(k + 1) % 3])), fi)
        exist = {frozenset(e) for e in edges}
        done = set()
        flips = 0
        for (a, b), f1 in sorted(edges.items(), key=lambda kv: q[kv[1]]):
            f2 = edges.get((b, a))
            if f2 is None or f1 in done or f2 in done:
                continue
            c = [int(x) for x in F[f1] if x != a and x != b][0]
            d = [int(x) for x in F[f2] if x != a and x != b][0]
            if c == d or frozenset((c, d)) in exist:
                continue
            n1 = np.array([[a, d, c], [d, b, c]])
            qn = tri_quality(V, n1)
            if min(qn) < min(q[f1], q[f2]) + gain:
                continue
            nn = face_normals(V, n1)
            if (nn @ fn[f1]).min() < cosmax or (nn @ fn[f2]).min() < cosmax:
                continue
            F[f1], F[f2] = n1[0], n1[1]
            exist.discard(frozenset((a, b)))
            exist.add(frozenset((c, d)))
            done.update((f1, f2))
            flips += 1
        total += flips
        if not flips:
            break
    return F, total


def relax_slivers(V, F, fixed, snap, q_below=0.2, rounds=3, w=0.5):
    """Vertices of sliver triangles move toward their neighbours' centroid, then back onto the source (snap = (tree, points)); rim vertices (fixed) never move."""
    V = V.copy()
    for _ in range(rounds):
        q = tri_quality(V, F)
        bad = np.zeros(len(V), bool)
        bad[F[q < q_below].reshape(-1)] = True
        bad &= ~fixed
        if not bad.any():
            break
        cen = np.zeros_like(V)
        cnt = np.zeros(len(V))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            np.add.at(cen, F[:, a], V[F[:, b]])
            np.add.at(cnt, F[:, a], 1)
            np.add.at(cen, F[:, b], V[F[:, a]])
            np.add.at(cnt, F[:, b], 1)
        tgt = cen / np.maximum(cnt, 1)[:, None]
        V[bad] = V[bad] + w * (tgt[bad] - V[bad])
        V[bad] = snap[1][snap[0].query(V[bad])[1]]
    return V


def coarsen_rims(V, F, min_len_m=0.009, passes=24):
    """The decimation keeps every rim vertex (boundary weight), so a rim has ~2 mm spacing against ~16 mm interior edges and the transition is a fan of slivers.  Boundary edges shorter than `min_len_m` are collapsed to their midpoint
    (link condition: the edge's end vertices share exactly the one third vertex of the boundary face), so rim spacing is ~`min_len_m` to 2x.  Never changes the loop count; returns V, F, collapses."""
    V = np.asarray(V, np.float64).copy()
    F = np.asarray(F, np.int64).copy()
    total = 0
    for _ in range(passes):
        nbr = {}
        for f in F:
            for k in range(3):
                a, b = int(f[k]), int(f[(k + 1) % 3])
                nbr.setdefault(a, set()).add(b)
                nbr.setdefault(b, set()).add(a)
        cnt = {}
        for f in F:
            for k in range(3):
                e = (int(f[k]), int(f[(k + 1) % 3]))
                cnt[e] = cnt.get(e, 0) + 1
        bedges = [(a, b) for (a, b) in cnt if (b, a) not in cnt]
        bverts = {x for e in bedges for x in e}
        order = sorted(bedges, key=lambda e: np.linalg.norm(V[e[0]] - V[e[1]]))
        touched = set()
        remap = {}
        dead = np.zeros(len(F), bool)
        fverts = [set(map(int, f)) for f in F]
        vf = {}
        for fi, f in enumerate(F):
            for x in f:
                vf.setdefault(int(x), []).append(fi)
        n = 0
        for a, b in order:
            if np.linalg.norm(V[a] - V[b]) >= min_len_m:
                break
            if a in touched or b in touched or (nbr[a] & nbr[b]) and len(nbr[a] & nbr[b]) != 1:
                continue
            if any(x in touched for x in nbr[a] | nbr[b]):
                continue
            shared = [fi for fi in vf[a] if b in fverts[fi] and not dead[fi]]
            if len(shared) != 1:
                continue
            for fi in shared:
                dead[fi] = True
            V[b] = 0.5 * (V[a] + V[b])
            remap[a] = b
            touched.update(nbr[a] | nbr[b] | {a, b})
            n += 1
        if not n:
            break
        total += n
        F2 = F[~dead].copy()
        for a, b in remap.items():
            F2[F2 == a] = b
        keep = np.array([len(set(map(int, f))) == 3 for f in F2])
        F = F2[keep]
    used, inv = np.unique(F.reshape(-1), return_inverse=True)
    return V[used], inv.reshape(-1, 3).astype(np.int32), total
