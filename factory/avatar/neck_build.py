"""Neck-shoulders host construction (diagnostic build, opening order A3): source-surface retopology of the exact-cut region, four planned rings, ring-to-interior strips.

Pure functions over arrays; nothing here knows Lord Z's numbers (M8).  The method, in the order it runs:

  1. `inner_region`   : re-cut the exact region `offset` inside every ring plane, so the interior has its own planar boundary rows and the raw cut row (the sawtooth of mid-face slices) is dropped.
  2. interior         : collapse-decimate the interior (inner rows DP-thinned to the planned ring counts) and pin it back onto the source surface (region_derive.collapse_decimate / pin_to_source).
  3. `planned_ring`   : each ring is resampled evenly along the raw exact cut and low-passed in its own plane until the zigzag is under the limit; the INPUT ring is the torso candidate's ring, untouched.
  4. `ring_strip`     : an arclength-paired strip joins every planned ring to its inner row.
  5. `orient_by_source`: one global winding fix so the faces agree with the source surface normals.
"""
from __future__ import annotations

import numpy as np

from factory.avatar import neck_region as N


def outward_normal(report, region_centroid) -> np.ndarray:
    n = np.asarray(report["normal"], float)
    return n if float((np.asarray(report["centre"], float) - region_centroid) @ n) > 0 else -n


def inner_region(master_v, master_f, params, offsets):
    """The region re-cut `offsets[ring]` inside every ring plane (girdle up, shoulders in, head plane down along its normal), from the registered master with the SAME extraction as the region itself, so
    the shoulder/arm stubs below the girdle plane stay attached.  The input and shoulder offsets are small on purpose: the right armpit web joins the trunk to the shoulder stub only 4 mm above the
    girdle plane (z >= 1.270 on the source), so a deeper girdle offset would merge the stub into the trunk component and lose it.  Returns vertices, faces (the raw cut row is not part of it)."""
    cen, nrm = np.asarray(params["head_plane"][0], float), np.asarray(params["head_plane"][1], float)
    out = N.extract_region(master_v, master_f, girdle_z=float(params["girdle_z"]) + offsets["input"], shoulder_x=float(params["shoulder_x"]) - max(offsets["shoulder-left"], offsets["shoulder-right"]),
                           head_plane=(cen - offsets["head"] * nrm, nrm), window_z=params.get("window_z", (None, None)))
    return out["vertices"], out["faces"]


def dp_lock_for_count(points, wanted) -> list:
    """Indices of a closed loop's Douglas-Peucker survivors, with the tolerance bisected until about `wanted` survive."""
    from factory.avatar import c5_derive as D
    lo, hi = 1e-6, 0.05
    best = list(range(len(points)))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        keep = D.simplify_loop(np.asarray(points, float), mid)
        if len(keep) > wanted:
            lo = mid
        else:
            hi = mid
            best = keep
    return list(best)


def smooth_ring(points, normal, *, zigzag_limit_mm=0.3, max_iter=2000, keep_fixed=None):
    """Low-pass a closed ring inside its own plane ((p[i-1] + 2 p[i] + p[i+1]) / 4, circular) until the zigzag amplitude is under the limit.  The height off the plane never changes.  Returns the smoothed points."""
    p = np.asarray(points, float).copy()
    c, _n = N.plane_fit(p)
    n = np.asarray(normal, float)
    h = (p - c) @ n
    for it in range(int(max_iter)):
        if N.ring_zigzag(p, c, n)["amp_max_mm"] <= zigzag_limit_mm:
            break
        q = 0.25 * np.roll(p, 1, axis=0) + 0.5 * p + 0.25 * np.roll(p, -1, axis=0)
        q = q - ((q - c) @ n)[:, None] * n + (c + h[:, None] * n - c)       # stay on the plane at the original height
        p = q
    return p


def planned_ring(raw_points, normal, n_target, *, zigzag_limit_mm=0.3):
    """The ring the strip is built to: even arclength spacing along the raw exact cut, then in-plane low-pass.  Returns (points, drift_mm) with the drift measured against the raw cut."""
    raw = np.asarray(raw_points, float)
    r = N.resample_ring(raw, n_target)
    s = smooth_ring(r, normal, zigzag_limit_mm=zigzag_limit_mm)
    return s, N.ring_source_distance(s, raw)


def ring_strip(outer_pts, inner_pts, normal, reference=(0.0, 1.0, 0.0)):
    """Triangles joining two closed loops in parallel planes.  Returns (outer_order, inner_order, tris) where tris use ('a', i)/('b', j) positions in the REORDERED loops; the caller maps them to ids."""
    from factory.avatar import c007_seamless as C
    def frac(p):
        seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])[:-1]
        return s / seg.sum()
    n = np.asarray(normal, float)
    oo = _loop_order(outer_pts, n, reference)
    io = _loop_order(inner_pts, n, reference)
    ta, tb = frac(np.asarray(outer_pts, float)[oo]), frac(np.asarray(inner_pts, float)[io])
    return oo, io, C.strip_by_arclength(list(ta), list(tb))


def _loop_order(pts, normal, reference):
    p = np.asarray(pts, float)
    c, _ = N.plane_fit(p)
    u, w = N._frame(normal)
    ang = np.arctan2((p - c) @ w, (p - c) @ u)
    # walk order is the loop order given; make it counter-clockwise about the normal from the signed area
    q = np.c_[(p - c) @ u, (p - c) @ w]
    area2 = float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
    order = np.arange(len(p)) if area2 > 0 else np.arange(len(p))[::-1]
    ref = np.asarray(reference, float)
    ref = ref - (ref @ normal) * np.asarray(normal, float)
    start = int(np.argmax((p[order] - c) @ ref))
    return np.roll(order, -start)


def orient_by_source(vertices, faces, source_surface) -> np.ndarray:
    """Make the winding consistent across the whole mesh (breadth-first), then flip it all if the faces mostly disagree with the source surface normals."""
    v = np.asarray(vertices, float)
    f = N._consistent_winding(v, np.asarray(faces, np.int64))       # also fixes the global sign about the centroid; the source check below is authoritative
    tri = v[f]
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-18)[:, None]
    _p, _d, fid = source_surface.closest(tri.mean(axis=1), k=8, normals=None, min_dot=-1.0, retain_if_unmatched=True)
    agree = float(np.mean(np.einsum("ij,ij->i", nrm, source_surface.N[fid])))
    return (f if agree >= 0 else f[:, ::-1].copy()), agree


def flip_for_ratio(vertices, faces, flippable, passes=12):
    """Edge flips inside a constructed strip that lower the worse triangle's edge ratio (vertices never move).  A flip is taken only when both new triangles keep their orientation and the worse of the
    two new ratios is below 0.95 of the worse of the pair it replaces.  Returns (faces, flips)."""
    P = np.asarray(vertices, float)
    T = np.asarray(faces, np.int64).copy()
    ok = np.asarray(flippable, bool)

    def ratio(t):
        e = [float(np.linalg.norm(P[t[i]] - P[t[(i + 1) % 3]])) for i in range(3)]
        return max(e) / max(min(e), 1e-12)

    def nrm(t):
        return np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])

    flips = 0
    for _ in range(int(passes)):
        ef = {}
        for k, t in enumerate(T):
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                ef.setdefault((min(int(a), int(b)), max(int(a), int(b))), []).append(k)
        touched, changed = set(), 0
        for (a, b), fl in ef.items():
            if len(fl) != 2:
                continue
            i, j = fl
            if not (ok[i] and ok[j]) or i in touched or j in touched:
                continue
            ti, tj = T[i], T[j]
            # orient so that face i runs a->b
            if not any((int(ti[k]), int(ti[(k + 1) % 3])) == (a, b) for k in range(3)):
                a, b = b, a
            if not any((int(ti[k]), int(ti[(k + 1) % 3])) == (a, b) for k in range(3)) or not any((int(tj[k]), int(tj[(k + 1) % 3])) == (b, a) for k in range(3)):
                continue
            c = next(int(x) for x in ti if int(x) not in (a, b))
            d = next(int(x) for x in tj if int(x) not in (a, b))
            if c == d or (min(c, d), max(c, d)) in ef:               # the new diagonal must not already be an edge (that would make a non-manifold edge)
                continue
            n1, n2 = np.array([d, b, c]), np.array([c, a, d])
            old = max(ratio(ti), ratio(tj))
            new = max(ratio(n1), ratio(n2))
            if new >= 0.95 * old:
                continue
            o1, o2 = nrm(ti), nrm(tj)
            m1, m2 = nrm(n1), nrm(n2)
            if np.linalg.norm(m1) < 1e-14 or np.linalg.norm(m2) < 1e-14 or (m1 @ o1) <= 0 or (m2 @ o2) <= 0 or (m1 @ o2) <= 0 or (m2 @ o1) <= 0:
                continue
            T[i], T[j] = n1, n2
            touched.update((i, j))
            changed += 1
        flips += changed
        if not changed:
            break
    return T, flips


def weld_near(vertices, faces, protected, tol_m=5e-5, only_with_protected=False):
    """Merge vertices closer than `tol_m` (a strip pairs a ring vertex with an inner vertex that lies on it): the representative is a protected (ring) vertex when there is one, so a planned ring never moves."""
    from scipy.spatial import cKDTree
    v = np.asarray(vertices, float)
    parent = np.arange(len(v))
    prot = np.zeros(len(v), bool)
    prot[np.asarray(sorted(protected), np.int64)] = True
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in sorted(cKDTree(v).query_pairs(tol_m)):
        if only_with_protected and not (prot[a] or prot[b]):
            continue                                           # interior vertices are never welded to each other: that is what doubles faces
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if prot[ra] and prot[rb]:
            continue                                           # two ring vertices are never merged
        keep, drop = (ra, rb) if prot[ra] or not prot[rb] else (rb, ra)
        parent[drop] = keep
    root = np.array([find(i) for i in range(len(v))])
    f = root[np.asarray(faces, np.int64)]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    used = np.unique(f.ravel())
    remap = np.full(len(v), -1, np.int64)
    remap[used] = np.arange(len(used))
    return v[used], remap[f], remap[root], int((root != np.arange(len(v))).sum())          # remap[root]: where every OLD vertex went (a merged vertex goes where its representative went)


# --------------------------------------------------------------------------------------------------------------------------------------------- R2: matched-count loft
def dedupe_faces(faces):
    """Keep one copy of every triangle that appears twice (same vertex triple, either winding): a boundary collapse can leave a flap that doubles a face, which is a non-manifold edge."""
    f = np.asarray(faces, np.int64)
    key = np.sort(f, axis=1)
    _u, first = np.unique(key, axis=0, return_index=True)
    keep = np.zeros(len(f), bool)
    keep[first] = True
    return f[keep], int((~keep).sum())


def fill_small_holes(faces, max_vertices=8):
    """Fan-fill every boundary loop of at most `max_vertices` vertices (the hole make_manifold leaves where it removes a pinch).  Returns (faces, filled_loops)."""
    from factory.avatar import c5_derive as D
    f = np.asarray(faces, np.int64)
    add = []
    filled = 0
    for lp in D.boundary_loops_tri(f):
        if 3 <= len(lp) <= int(max_vertices):
            for i in range(1, len(lp) - 1):
                add.append([lp[i + 1], lp[i], lp[0]])
            filled += 1
    return (np.vstack([f, np.asarray(add, np.int64)]) if add else f), filled


def even_lock_indices(points, n):
    """Indices of `n` vertices of the closed loop `points` (in loop order): the vertices nearest to n arclength-even positions.  Locking them makes the decimated row keep exactly these vertices."""
    p = np.asarray(points, float)
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])[:-1]
    want = np.arange(int(n)) * (seg.sum() / int(n))
    idx = np.searchsorted(cum, want)
    idx = np.clip(idx, 0, len(p) - 1)
    prev = np.clip(idx - 1, 0, len(p) - 1)
    pick = np.where(np.abs(cum[prev] - want) <= np.abs(cum[idx] - want), prev, idx)
    out = []
    for k in pick.tolist():
        if k not in out:
            out.append(k)
    return out


def collapse_boundary_to_locks(vertices, faces, lock, *, max_rounds=60, min_dot=0.2):
    """Collapse every UNLOCKED boundary vertex into a LOCKED boundary neighbour (the locked vertex keeps its position), so a decimated row keeps exactly its locked vertices.  A collapse needs the link
    condition (the two vertices share only the vertex opposite their boundary face) and every other incident face must keep its orientation.  Returns (faces, remaining_unlocked_boundary_vertices, collapses)."""
    from factory.avatar import c5_derive as D
    v = np.asarray(vertices, float)
    f = np.asarray(faces, np.int64).copy()
    lock = np.asarray(lock, bool)
    total = 0
    for _ in range(int(max_rounds)):
        loops = D.boundary_loops_tri(f)
        vf = {}
        for k, t in enumerate(f):
            for a in t:
                vf.setdefault(int(a), set()).add(k)
        touched, dead, repl, changed = set(), set(), {}, 0
        for lp in loops:
            m = len(lp)
            for i, u in enumerate(lp):
                u = int(u)
                if lock[u] or u in touched:
                    continue
                for a in (int(lp[(i - 1) % m]), int(lp[(i + 1) % m])):
                    if not lock[a] or a in touched:
                        continue
                    fu, fa = vf.get(u, set()), vf.get(a, set())
                    shared = fu & fa
                    if len(shared) != 1:
                        continue
                    nu = {int(x) for k in fu for x in f[k] if int(x) not in (u, a)}
                    na = {int(x) for k in fa for x in f[k] if int(x) not in (u, a)}
                    opp = {int(x) for k in shared for x in f[k] if int(x) not in (u, a)}
                    if nu & na != opp:
                        continue
                    ok = True
                    for k in fu - shared:
                        t = f[k]
                        old = v[t]
                        new = old.copy()
                        new[t == u] = v[a]
                        no, nn = np.cross(old[1] - old[0], old[2] - old[0]), np.cross(new[1] - new[0], new[2] - new[0])
                        lo, ln = np.linalg.norm(no), np.linalg.norm(nn)
                        if ln < 1e-14 or lo < 1e-14 or float(no @ nn) / (lo * ln) < min_dot:
                            ok = False
                            break
                    if not ok:
                        continue
                    repl[u] = a
                    dead.update(shared)
                    touched.update(nu | na | {u, a})
                    changed += 1
                    break
        if not changed:
            break
        keep = np.ones(len(f), bool)
        keep[list(dead)] = False
        g = f.copy()
        for u, a in repl.items():
            g[g == u] = a
        g = g[keep[: len(g)]]
        g = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])]
        f = g
        total += changed
    left = sorted({int(x) for lp in D.boundary_loops_tri(f) for x in lp if not lock[int(x)]})
    return f, left, total


def loft_rows(span_m, spacing_m, target_edge_m, *, ratio_cap=4.0, k_min=5):
    """K for the ring-to-interior loft.  The order asks K = max(5, span / edge); a row of height span/K and width `spacing` has edge ratio spacing / (span/K), so the shared ratio limit caps K at
    floor(ratio_cap * span / spacing).  The smaller number wins and both are reported: inside the 2.5 mm armpit-web limit (R5) the cap is 1-2, not 5."""
    wanted = max(int(k_min), int(round(span_m / target_edge_m)))
    cap = max(1, int(np.floor(ratio_cap * span_m / max(spacing_m, 1e-9))))
    return {"K": int(min(wanted, cap)), "wanted_by_order": int(wanted), "ratio_cap": int(cap), "limited_by_ratio": bool(cap < wanted), "span_mm": float(span_m * 1000), "spacing_mm": float(spacing_m * 1000)}


def matched_loft(outer_pts, inner_pts, normal, *, K, project=None):
    """K strips between two closed loops of EQUAL count in parallel planes.  Both are put counter-clockwise about `normal`, then aligned by the shift that minimises the summed squared pairing distance;
    intermediate rows are the straight blend, optionally projected onto the source.  Returns {rows: [outer, row1 .. row(K-1), inner] (as reordered arrays), outer_order, inner_order, faces: (j, i0, i1) quads as
    index tuples into rows}; every quad is split along its shorter diagonal."""
    po, pi = np.asarray(outer_pts, float), np.asarray(inner_pts, float)
    if len(po) != len(pi):
        raise ValueError(f"matched loft needs equal counts, got {len(po)} and {len(pi)}")
    n = np.asarray(normal, float)
    def ccw(p):
        c, _ = N.plane_fit(p)
        u, w = N._frame(n)
        q = np.c_[(p - c) @ u, (p - c) @ w]
        area2 = float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
        return np.arange(len(p)) if area2 > 0 else np.arange(len(p))[::-1]
    oo, io = ccw(po), ccw(pi)
    a, b = po[oo], pi[io]
    best = None
    for s in range(len(a)):
        d = float(((a - np.roll(b, -s, axis=0)) ** 2).sum())
        if best is None or d < best[0]:
            best = (d, s)
    io = np.roll(io, -best[1])
    b = pi[io]
    rows = [a]
    for j in range(1, int(K)):
        r = a + (b - a) * (j / float(K))
        rows.append(project(r) if project else r)
    rows.append(b)
    return {"rows": rows, "outer_order": oo, "inner_order": io, "shift": int(best[1]), "pairing_rms_mm": float(np.sqrt(best[0] / len(a)) * 1000)}


def loft_faces(rows, row_ids):
    """Triangles of the loft; `row_ids[j][i]` is the vertex id of row j, position i.  Each quad is split along its shorter diagonal."""
    P = {}
    tris = []
    n = len(row_ids[0])
    for j in range(len(row_ids) - 1):
        for i in range(n):
            i2 = (i + 1) % n
            a, b, c, d = row_ids[j][i], row_ids[j][i2], row_ids[j + 1][i2], row_ids[j + 1][i]
            ra, rb, rc, rd = rows[j][i], rows[j][i2], rows[j + 1][i2], rows[j + 1][i]
            if np.linalg.norm(ra - rc) <= np.linalg.norm(rb - rd):
                tris += [[a, b, c], [a, c, d]]
            else:
                tris += [[a, b, d], [b, c, d]]
    return np.asarray(tris, np.int64)


def split_boundary_edges(vertices, faces, max_len_by_vertex):
    """Split every boundary edge longer than its limit at its midpoint (the one adjacent triangle becomes two); repeat until none is.  `max_len_by_vertex` maps a boundary vertex id to the limit for the loop it
    belongs to.  A boundary edge of a plane cut lies inside one source triangle, so its midpoint stays on the source surface.  Returns (vertices, faces, splits)."""
    v = [np.asarray(x, float) for x in np.asarray(vertices, float)]
    f = [list(map(int, t)) for t in np.asarray(faces, np.int64)]
    limit = dict(max_len_by_vertex)
    splits = 0
    for _ in range(40):
        owner = {}
        for k, t in enumerate(f):
            for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                owner.setdefault((a, b), []).append(k)
        todo = []
        for (a, b), fl in owner.items():
            if (b, a) in owner or len(fl) != 1:
                continue
            L = float(np.linalg.norm(v[a] - v[b]))
            if L > limit.get(a, float("inf")):
                todo.append((a, b, fl[0]))
        if not todo:
            break
        for a, b, k in todo:
            t = f[k]
            edges_now = [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])]
            if (a, b) not in edges_now:                         # this face was split earlier in the same pass: its edge is picked up by the next pass
                continue
            i = edges_now.index((a, b))
            c = t[(i + 2) % 3]
            m = len(v)
            v.append(0.5 * (v[a] + v[b]))
            limit[m] = limit.get(a, float("inf"))
            f[k] = [a, m, c]
            f.append([m, b, c])
            splits += 1
    return np.asarray(v), np.asarray(f, np.int64), splits


def build_candidate_cut_first(rv, rf, loops, *, master, params, input_ring_points, allocation, zigzag_limit_mm=0.3, strip_method="loft", thin_input_row=False, slide_rows=False):
    """The whole diagnostic construction.  `strip_method` "loft" (rev 1 order R2): the interior row is decimated with exactly the planned ring's vertex count locked, so the ring and the row have MATCHED counts
    and are lofted with K rows; "arclength" keeps the rev 0 strip (mismatched counts) for comparison.  Returns {vertices, faces, ring_ids, derived_ids, report}."""
    from factory.avatar import c5_derive as D
    from factory.avatar import region_derive as R
    rv = np.asarray(rv, float)
    rf = np.asarray(rf, np.int64)
    h = float(allocation["target_edge_m"])
    reports = [N.ring_report(rv, lp, name=str(k)) for k, lp in enumerate(loops)]
    named = N.classify_rings(reports)
    centroid = rv.mean(axis=0)
    planes, raw, planned, drift, nominal = {}, {}, {}, {}, {}
    for nm in N.DECLARED_RINGS:
        r = named[nm]
        planes[nm] = (np.asarray(r["centre"], float), outward_normal(r, centroid))
        raw[nm] = rv[np.asarray(r["ids"])]
        if nm == "input":
            planned[nm] = np.asarray(input_ring_points, float)
            drift[nm] = N.ring_source_distance(planned[nm], raw[nm])
        else:
            per = float(np.linalg.norm(np.roll(raw[nm], -1, axis=0) - raw[nm], axis=1).sum())
            nominal[nm] = max(8, int(round(per / h)))
            planned[nm], drift[nm] = planned_ring(raw[nm], planes[nm][1], nominal[nm], zigzag_limit_mm=zigzag_limit_mm)
    offsets = {"input": 0.0025, "shoulder-left": 0.0025, "shoulder-right": 0.0025, "head": 0.85 * h}      # see inner_region: the armpit web limits the girdle/shoulder offsets (R5)
    vin, fin = inner_region(master[0], master[1], params, offsets)
    in_loops = D.boundary_loops_tri(fin)
    n_split = 0

    def name_of(loop, off):
        pts = vin[np.asarray(loop)]
        return min(planes, key=lambda k: abs(float(((pts.mean(axis=0) - planes[k][0]) @ planes[k][1]) + off[k])) + float(np.abs((pts - planes[k][0]) @ planes[k][1] + off[k]).max()))

    lock = np.zeros(len(vin), bool)
    inner_centroid = {}
    for lp in in_loops:
        nm = name_of(lp, offsets)
        pts = vin[np.asarray(lp)]
        inner_centroid[nm] = pts.mean(axis=0)
        picks = dp_lock_for_count(pts, len(planned[nm]))
        for k in picks:
            lock[lp[k]] = True
    strip_est = 2 * sum(len(p) for p in planned.values())
    interior_target = int(allocation["target_tris"]) - strip_est
    v2, f2, lock2, dec = R.collapse_decimate(vin, fin, lock, interior_target)
    if strip_method == "loft" and slide_rows:                    # slide each boundary vertex along its row to even arclength spacing (they stay on the cut; pinning below puts them back on the source)
        v2 = v2.copy()
        for lp in D.boundary_loops_tri(f2):
            lp = np.asarray(lp, np.int64)
            v2[lp] = N.resample_ring(v2[lp], len(lp))
    collapse_rep = None
    collapse_rep = None
    if strip_method == "loft" and thin_input_row:                # the input ring's count is the torso's 250: thin the decimated row to exactly that many vertices (collapse the others into their locked neighbours)
        kept = {}
        for lp in D.boundary_loops_tri(f2):
            pts = v2[np.asarray(lp)]
            centre = pts.mean(axis=0)
            nm_ = min(inner_centroid, key=lambda k: float(np.linalg.norm(inner_centroid[k] - centre)))
            if nm_ == "input" and len(lp) > len(planned["input"]):
                lk = np.zeros(len(v2), bool)
                for k in even_lock_indices(pts, len(planned["input"])):
                    lk[lp[k]] = True
                f2, left, ncol = collapse_boundary_to_locks(v2, f2, lk)
                collapse_rep = {"input_row_before": int(len(lp)), "collapses": int(ncol), "unlocked_left": len(left)}
                break
    f2, n_dup = dedupe_faces(f2)
    ss = D.SourceSurface(rv, rf)
    vp, f3, _pre, pin = R.pin_to_source(ss, v2, f2, levels=0)
    f3, n_dup2 = dedupe_faces(f3)
    vp, d_final, _fid = ss.closest(vp, k=24)                 # the pin keeps a vertex whose normal disagrees with every nearby source face where it was (retain_if_unmatched): a boundary vertex slid along a chord can be left up to 10 mm off.  Every derived vertex is ON the source, or the receipt refuses.
    pin = {**pin, "final_projection_max_move_mm": float(d_final.max() * 1000)}
    out_loops = D.boundary_loops_tri(f3)
    inner_ids = {}
    for lp in out_loops:                                 # pinning moves the rows off their planes by a fraction of a millimetre: match by centroid to the rows named before decimation
        c = vp[np.asarray(lp)].mean(axis=0)
        inner_ids[min(inner_centroid, key=lambda k: float(np.linalg.norm(inner_centroid[k] - c)))] = list(lp)
    missing = [k for k in planes if k not in inner_ids]
    if missing or len(out_loops) != 4:
        raise RuntimeError(f"interior boundary rows {len(out_loops)} / missing {missing}: the interior did not keep four rows")
    if strip_method == "loft":                                   # head and shoulder rings belong to this region: their count is the inner row's, so the loft is matched.  The input ring is the torso's 250 and cannot move.
        for nm in N.DECLARED_RINGS:
            if nm != "input" and len(inner_ids[nm]) >= 8:
                planned[nm], drift[nm] = planned_ring(raw[nm], planes[nm][1], len(inner_ids[nm]), zigzag_limit_mm=zigzag_limit_mm)
    base = len(vp)
    V = [vp]
    cursor = base
    ring_ids, tris, strip_report = {}, [], {}
    project = lambda q: ss.closest(np.asarray(q, float), k=24)[0]
    for nm in N.DECLARED_RINGS:
        n_out = len(planned[nm])
        ids_outer = np.arange(n_out) + cursor
        V.append(planned[nm])
        cursor += n_out
        inner = np.asarray(inner_ids[nm], np.int64)
        matched = strip_method == "loft" and len(inner) == n_out
        if matched:
            first = matched_loft(planned[nm], vp[inner], planes[nm][1], K=1)
            span = float(np.linalg.norm(first["rows"][0] - first["rows"][1], axis=1).mean())
            spacing = float(np.linalg.norm(np.roll(planned[nm], -1, axis=0) - planned[nm], axis=1).mean())
            kspec = loft_rows(span, spacing, h)
            lf = first if kspec["K"] == 1 else matched_loft(planned[nm], vp[inner], planes[nm][1], K=kspec["K"])      # a straight blend: the chord of a 6 mm span sags 0.08 mm; projecting the rows folds them where the source is steep
            mid_ids = []
            for row in lf["rows"][1:-1]:
                mid_ids.append(np.arange(len(row)) + cursor)
                V.append(row)
                cursor += len(row)
            row_ids = [ids_outer[lf["outer_order"]]] + mid_ids + [inner[lf["inner_order"]]]
            tris.extend(loft_faces(lf["rows"], row_ids).tolist())
            strip_report[nm] = {"method": "loft", **kspec, "pairing_rms_mm": lf["pairing_rms_mm"], "alignment_shift": lf["shift"], "ring_vertices": n_out, "inner_row_vertices": int(len(inner))}
        else:
            oo, io, st = ring_strip(planned[nm], vp[inner], planes[nm][1])
            for (ka, ia), (kb, ib), (kc, ic) in st:
                tri = []
                for kind, idx in ((ka, ia), (kb, ib), (kc, ic)):
                    tri.append(int(ids_outer[oo[idx % len(oo)]]) if kind == "a" else int(inner[io[idx % len(io)]]))
                tris.append(tri)
            strip_report[nm] = {"method": "arclength" if strip_method != "loft" else "arclength (fallback: inner row count differs)", "ring_vertices": n_out, "inner_row_vertices": int(len(inner))}
        ring_ids[nm] = [int(i) for i in ids_outer]
    V = np.vstack(V)
    F = np.vstack([f3, np.asarray(tris, np.int64)])
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    flippable = (np.arange(len(keep)) >= len(f3))[keep]
    F = N._consistent_winding(V, F[keep])           # the strip's winding is arbitrary until the whole mesh agrees
    F, flips = flip_for_ratio(V, F, flippable)           # only strip faces; a matched loft leaves nothing to flip, the input ring's mismatched strip needs it
    protected = {i for ids in ring_ids.values() for i in ids}
    V, F, remap, merged = weld_near(V, F, protected, only_with_protected=(strip_method == "loft"))      # a ring vertex and the row vertex lying on it merge; two interior vertices never do
    ring_ids = {k: [int(remap[i]) for i in ids] for k, ids in ring_ids.items()}
    derived_ids = np.setdiff1d(np.unique(remap[:base][remap[:base] >= 0]), np.unique(np.concatenate([np.asarray(v, np.int64) for v in ring_ids.values()])))      # the pinned interior: derived, not constructed
    F, n_dup3 = dedupe_faces(F)                            # welding two vertices of a sliver can double a face
    nm_before = int(len(F))
    n_filled = 0
    n_removed_manifold = 0
    F, agree = orient_by_source(V, F, ss)
    return {"vertices": V, "faces": F, "ring_ids": ring_ids, "derived_ids": derived_ids, "source_surface": ss, "planned_rings": planned, "strip_face_start": int(len(f3)),
            "report": {"strip_method": strip_method, "strips": strip_report, "boundary_collapse": collapse_rep, "ring_counts": {k: len(v) for k, v in planned.items()}, "ring_drift_from_raw_cut": drift,
                       "offsets_mm": {k: v * 1000 for k, v in offsets.items()}, "inner_region_faces": int(len(fin)), "interior_target": interior_target, "decimation": dec, "pin": pin,
                       "strip_triangles": int(keep.sum() - len(f3)), "orientation_mean_dot_with_source": agree, "faces": int(len(F)), "vertices": int(len(V)), "near_vertices_merged": merged, "duplicate_faces_removed": int(n_dup + n_dup2 + n_dup3), "faces_removed_to_make_manifold": n_removed_manifold, "small_holes_filled": int(n_filled),
                       "strip_edge_flips": flips}}


# ======================================================================================================================================================================================
# Rev 2: DECIMATE FIRST, then cut the declared rings on the decimated mesh, then loft from ring to the first interior row (R2); graded rows from the torso ring along the surface (R3).
# ======================================================================================================================================================================================
def _ccw_order(points, normal):
    p = np.asarray(points, float)
    c, _ = N.plane_fit(p)
    u, w = N._frame(np.asarray(normal, float))
    q = np.c_[(p - c) @ u, (p - c) @ w]
    area2 = float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
    return np.arange(len(p)) if area2 > 0 else np.arange(len(p))[::-1]


def _closed_cumulative(points):
    p = np.asarray(points, float)
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)]), float(seg.sum())


def _sample_closed(points, s):
    """Points at arclength positions `s` (metres, wrapped) along the closed polyline `points`."""
    p = np.asarray(points, float)
    cum, total = _closed_cumulative(p)
    s = np.mod(np.asarray(s, float), total)
    j = np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(p) - 1)
    nxt = np.roll(p, -1, axis=0)
    seg = np.maximum(cum[j + 1] - cum[j], 1e-18)
    return p[j] + ((s - cum[j]) / seg)[:, None] * (nxt[j] - p[j])


def _arclength_of_nearest(points, query):
    """Arclength position (m) along the closed polyline `points` of the point nearest to `query`."""
    p = np.asarray(points, float)
    cum, _t = _closed_cumulative(p)
    a, b = p, np.roll(p, -1, axis=0)
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", np.asarray(query, float) - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-24), 0, 1)
    d = np.linalg.norm(a + t[:, None] * ab - query, axis=1)
    j = int(d.argmin())
    return float(cum[j] + t[j] * np.linalg.norm(ab[j]))


def ring_at_row_fractions(raw_ring, row_points, normal):
    """The ring-owned ring (head, shoulders): the raw exact cut sampled at the SAME arclength fractions as the first interior row's own vertices, starting beside the row's first vertex.  Both are taken
    counter-clockwise about `normal`.  Quads between the two are then perpendicular, however unevenly the decimator spaced the row, and the interior row is never edited (rev 2 R2.2).
    Returns (ring_points aligned with the row order, row order indices)."""
    ro = _ccw_order(raw_ring, normal)
    rw = np.asarray(raw_ring, float)[ro]
    io = _ccw_order(row_points, normal)
    row = np.asarray(row_points, float)[io]
    cum_i, tot_i = _closed_cumulative(row)
    t = cum_i[:-1] / tot_i
    _c, tot_r = _closed_cumulative(rw)
    s0 = _arclength_of_nearest(rw, row[0])
    return _sample_closed(rw, s0 + t * tot_r), io


def graded_rows(ring_pts, inner_pts, normal, schedule):
    """Rows from a FIXED ring (the torso's 250) to the first decimated interior row, count by count along `schedule` (ring count first, row count last; consecutive ratio <= 1.45), laid along the surface
    between the two: row j is the blend (j / strips) of the ring and the interior row, each sampled at the row's even fractions.  The first row IS the ring (its vertices unchanged) and the last row IS the
    interior row (its vertices unchanged).  Returns {rows: [arrays], ring_order, inner_order, fractions: [per-row fraction lists]}."""
    ro = _ccw_order(ring_pts, normal)
    ring = np.asarray(ring_pts, float)[ro]
    io = _ccw_order(inner_pts, normal)
    inner = np.asarray(inner_pts, float)[io]
    s0 = _arclength_of_nearest(ring, inner[0])
    start = int(np.argmin(np.abs(_closed_cumulative(ring)[0][:-1] - s0)))
    ro = np.roll(ro, -start)
    ring = np.asarray(ring_pts, float)[ro]
    cum_r, tot_r = _closed_cumulative(ring)
    cum_i, tot_i = _closed_cumulative(inner)
    steps = len(schedule) - 1
    rows, fracs = [ring.copy()], [cum_r[:-1] / tot_r]
    for j in range(1, steps):
        c = int(schedule[j])
        tq = np.arange(c, dtype=float) / c
        a = _sample_closed(ring, tq * tot_r)
        b = _sample_closed(inner, tq * tot_i)
        al = j / float(steps)
        rows.append((1 - al) * a + al * b)
        fracs.append(tq)
    rows.append(inner.copy())
    fracs.append(cum_i[:-1] / tot_i)
    return {"rows": rows, "ring_order": ro, "inner_order": io, "fractions": fracs}


def graded_faces(rows, row_ids, fractions, force_strip=False):
    """Triangles between consecutive graded rows by arclength fraction (strip_by_arclength); rows of equal count get quads split along the shorter diagonal."""
    from factory.avatar import c007_seamless as C
    out = []
    for j in range(len(rows) - 1):
        ia, ib = row_ids[j], row_ids[j + 1]
        if len(ia) == len(ib) and not force_strip:
            out.extend(loft_faces([rows[j], rows[j + 1]], [ia, ib]).tolist())
            continue
        for (ka, a), (kb, b), (kc, c) in C.strip_by_arclength(list(fractions[j]), list(fractions[j + 1])):
            tri = []
            for kind, idx in ((ka, a), (kb, b), (kc, c)):
                tri.append(int(ia[idx % len(ia)]) if kind == "a" else int(ib[idx % len(ib)]))
            out.append(tri)
    return np.asarray(out, np.int64)


def match_row_count(vertices, faces, row_ids, n, project=None):
    """Make the boundary row `row_ids` carry exactly `n` vertices WITHOUT sliding any vertex: a short row gets its longest boundary edges split at their midpoints (on the cut, hence on the surface; `project`
    puts them on the source), a long row is thinned by collapsing unlocked vertices into locked neighbours (the locks are the n vertices nearest to even arclength positions; a locked vertex keeps its position).
    Returns (vertices, faces, row_ids, report)."""
    from factory.avatar import c5_derive as D
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    rep = {"before": int(len(row_ids)), "target": int(n), "splits": 0, "collapses": 0}
    row = list(map(int, row_ids))
    guard = 0
    while len(row) < n and guard < 8:
        pts = v[np.asarray(row)]
        per = float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())
        lim = {x: 0.5 * per / len(row) * (len(row) / float(n)) * 1.0 for x in row}
        thr = {x: min(lim[x], 1e9) for x in row}
        v2, f2, ns = split_boundary_edges(v, f, {x: 0.95 * per / n for x in row})
        if ns == 0:
            break
        if project is not None:
            v2[len(v):] = project(v2[len(v):])
        v, f = v2, f2
        rep["splits"] += ns
        loops = D.boundary_loops_tri(f)
        old = set(row)
        row = max(loops, key=lambda lp: len(old & set(map(int, lp))))
        row = list(map(int, row))
        guard += 1
    if len(row) > n:
        pts = v[np.asarray(row)]
        m_ = len(row)
        edge = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        local = edge + np.roll(edge, 1)                          # arclength a vertex carries: the shortest-carrying vertices are the ones whose loss changes the row least
        unlock, taken = [], set()
        for k in np.argsort(local, kind="stable"):
            k = int(k)
            if len(unlock) >= m_ - n:
                break
            if k in taken or (k - 1) % m_ in taken or (k + 1) % m_ in taken:
                continue                                         # never two neighbours: each unlocked vertex collapses into a locked one
            unlock.append(k)
            taken.add(k)
        lock = np.ones(len(v), bool)
        for k in unlock:
            lock[row[k]] = False
        f2, left, nc = collapse_boundary_to_locks(v, f, lock)
        f2, _d = dedupe_faces(f2)
        rep["collapses"] = int(nc)
        f = f2
        loops = D.boundary_loops_tri(f)
        old = set(row)
        row = max(loops, key=lambda lp: len(old & set(map(int, lp))))
        row = list(map(int, row))
    rep["after"] = int(len(row))
    return v, f, np.asarray(row, np.int64), rep


def collapse_tiny_faces(vertices, faces, project, *, area_thr_m2=1.2e-7, passes=10):
    """Part D D3: a sliver-free protected band.  Projecting the protected decimation onto a deep groove leaves faces with 0.3-0.6 mm edges beside it (ns5: 26 of them).  Each pass collapses the shortest
    edge of every face under `area_thr_m2` (an edge between two interior vertices that passes the link condition, to its midpoint projected back onto the source with `project`); boundary vertices
    never move, so every open ring survives byte for byte.  Returns {vertices, faces, collapsed, remaining_tiny, passes}."""
    v = np.asarray(vertices, float).copy()
    f = np.asarray(faces, np.int64).copy()
    boundary = set(int(x) for lp in D_boundary_loops(f) for x in lp)
    collapsed = 0
    for p_ in range(int(passes)):
        tri = v[f]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        tiny = np.flatnonzero(area < area_thr_m2)
        if not len(tiny):
            break
        nbr = [set() for _ in range(len(v))]
        for t in f:
            for a_, b_ in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                nbr[int(a_)].add(int(b_))
                nbr[int(b_)].add(int(a_))
        alive = np.ones(len(f), bool)
        moved = set()
        n_done = 0
        for fi in tiny:
            if not alive[fi]:
                continue
            a, b, c = (int(x) for x in f[fi])
            cands = sorted(((float(np.linalg.norm(v[x] - v[y])), x, y) for x, y in ((a, b), (b, c), (c, a))))
            for _l, x, y in cands:
                if x in boundary or y in boundary or x in moved or y in moved or nbr[x] & moved or nbr[y] & moved:
                    continue
                shared = nbr[x] & nbr[y]
                if len(shared) != 2:                                    # link condition: a legal collapse of an interior edge
                    continue
                mid = project(((v[x] + v[y]) / 2.0)[None, :])[0]
                v[x] = mid
                f[f == y] = x
                alive &= ~((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))
                moved.update((x, y))
                moved.update(nbr[x] | nbr[y])
                n_done += 1
                break
        f = f[alive]
        collapsed += n_done
        if not n_done:
            break
    used = np.unique(f.ravel())
    remap = -np.ones(len(v), np.int64)
    remap[used] = np.arange(len(used))
    v, f = v[used], remap[f]
    tri = v[f]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    return {"vertices": v, "faces": f, "collapsed": collapsed, "remaining_tiny": int((area < area_thr_m2).sum()), "passes": p_ + 1}


def D_boundary_loops(f):
    from factory.avatar import c5_derive as D
    return D.boundary_loops_tri(np.asarray(f, np.int64))


def decimate_feature_protected(bv, bf, lock, target_faces, *, rows=2, stage_factor=3.0, angle_deg=None, radius_m=None):
    """Part C step 3: feature-protected decimation.  The source's grooves and ridges (`feature_rows.detect_features`: high-curvature lines) are found first.  Stage A decimates to `stage_factor` x the
    final face count with only the rim locked; the vertices of stage A within `rows` edge lengths of a detected feature are then locked, and stage B decimates the REST to the final window, so a
    band of `rows` rows along every groove or ridge keeps stage A's density and cannot collapse.  If the unlocked part cannot reach the target the band is narrowed one row at a time (reported)."""
    from factory.avatar import c5_derive as D
    from factory.avatar import feature_rows as FR
    from factory.avatar import region_derive as R
    from scipy.spatial import cKDTree
    kw = {}
    if angle_deg is not None:
        kw["angle_deg"] = angle_deg
    if radius_m is not None:
        kw["radius_m"] = radius_m
    feats = FR.detect_features(bv, bf, margin_m=0.0, **kw)
    stage_a_target = int(min(len(bf), max(target_faces, stage_factor * target_faces)))
    va, fa, lock_a, dec_a = R.collapse_decimate(bv, bf, lock, stage_a_target)
    # old lock ids map to the surviving vertices through the collapse; the rim survives by construction, so re-derive it on stage A
    lock_a = np.zeros(len(va), bool)
    for lp in D.boundary_loops_tri(fa):
        lock_a[np.asarray(lp)] = True
    used = np.unique(fa.ravel())
    edge = np.linalg.norm(va[fa[:, 0]] - va[fa[:, 1]], axis=1)
    h_a = float(np.median(edge))
    near_feature = np.zeros(len(va), bool)
    if feats["count"]:
        d = cKDTree(feats["points"]).query(va[used])[0]
        near_feature[used] = d < rows * h_a
    report = {"features": int(feats["count"]), "stage_a_faces": int(len(fa)), "stage_a_median_edge_mm": h_a * 1000, "band_rows": int(rows), "protected_vertices": int(near_feature.sum()), "band_narrowed_to": None}
    r = int(rows)
    while True:
        try:
            lk = lock_a | near_feature
            vb, fb, _l, dec_b = R.collapse_decimate(va, fa, lk, target_faces)
            break
        except RuntimeError:
            if r <= 0:
                vb, fb, _l, dec_b = R.collapse_decimate(va, fa, lock_a, target_faces)
                report["band_narrowed_to"] = 0
                break
            r -= 1
            near_feature = np.zeros(len(va), bool)
            if feats["count"]:
                near_feature[used] = cKDTree(feats["points"]).query(va[used])[0] < r * h_a
            report["band_narrowed_to"] = r
    report["final_faces"] = int(len(fb))
    return vb, fb, {"stage_a": dec_a, "stage_b": dec_b}, report


def build_candidate(rv, rf, loops, *, big, extract, input_ring_points=None, allocation, zigzag_limit_mm=0.3, k_rows=5, inner_offsets=None, margin_m=0.012, match_input=False, ring_names=None, pinned=None, classify=None, default_offset=0.0025, target_scale=1.0, protect_features=False, protect_rows=2, protect_stage_factor=3.0, k_rows_pinned=None, project_strips=False, project_window_m=0.003):
    """Rev 2 R2/R3: decimate FIRST, then cut the declared rings on the decimated mesh, then loft from ring to the first interior row.

      big      = (vertices, faces) of the source region cut `margin_m` OUTSIDE every ring plane (and a band of trunk below the girdle): surface to cut on.
      extract  = callable(vertices, faces, offsets) -> {vertices, faces, loops}: the SAME plane cuts as the region, applied to any mesh, `offsets` moving each plane inward.
      1. decimate `big` to the density window (rim locked by Douglas-Peucker so the outside edge survives), pin to the source; no interior vertex is slid afterwards.
      2. cut the decimated mesh at the inner planes: its boundary rows are the first interior rows (their vertices are mesh vertices and stay put).
      3. head and shoulder rings: the raw exact cut sampled at the first row's own arclength fractions, lofted with K = k_rows (capped by the ratio limit) rows, matched counts.
         input ring: the torso's 250 vertices, graded rows along the surface (count schedule, ratio <= 1.45) down to the first row.
    Returns {vertices, faces, ring_ids, derived_ids, report}."""
    from factory.avatar import c5_derive as D
    from factory.avatar import region_derive as R
    from factory.avatar import region_retopo
    ring_names = tuple(ring_names or N.DECLARED_RINGS)
    pinned = {k: np.asarray(v, float) for k, v in (pinned if pinned is not None else ({} if input_ring_points is None else {"input": input_ring_points})).items()}
    classify = classify or N.classify_rings
    rv, rf = np.asarray(rv, float), np.asarray(rf, np.int64)
    h = float(allocation["target_edge_m"])
    inner_offsets = inner_offsets or {"input": 0.0025, "shoulder": 0.0025, "head": 0.85 * h}
    reports = [N.ring_report(rv, lp, name=str(k)) for k, lp in enumerate(loops)]
    named = classify(reports)
    centroid = rv.mean(axis=0)
    planes, raw = {}, {}
    for nm in ring_names:
        r = named[nm]
        planes[nm] = (np.asarray(r["centre"], float), outward_normal(r, centroid))
        raw[nm] = rv[np.asarray(r["ids"])]
    bv, bf = np.asarray(big[0], float), np.asarray(big[1], np.int64)
    # ---- 1. decimate the whole big region to the density window ------------------------------------------------------------------------------------------------------
    area_big, area_reg = N.mesh_area(bv, bf), N.mesh_area(rv, rf)
    est_loft = 2 * int(k_rows) * int(sum(max(8, round(float(np.linalg.norm(np.roll(raw[k], -1, axis=0) - raw[k], axis=1).sum()) / h)) for k in ring_names if k not in pinned)) + 2 * 2 * int(sum(len(v) for v in pinned.values()))
    target_big = max(int(0.2 * len(bf)), int(target_scale * (allocation["target_tris"] - est_loft) * area_big / area_reg))      # never decimate past a third of the source faces: a window this small is a mis-declared allocation
    lock, _n_rim = R.rim_lock(bv, bf, tol=0.0004)
    protect_report = None
    if protect_features:
        v2, f2, dec, protect_report = decimate_feature_protected(bv, bf, lock, target_big, rows=protect_rows, stage_factor=protect_stage_factor)
    else:
        v2, f2, _lock2, dec = R.collapse_decimate(bv, bf, lock, target_big)
    ss_big = D.SourceSurface(bv, bf)
    vp, f3, _pre, pin = R.pin_to_source(ss_big, v2, f2, levels=0)
    vp, d_final, _fid = ss_big.closest(vp, k=24)
    f3, n_dup = dedupe_faces(f3)
    # ---- 2. cut the decimated mesh at the inner planes ----------------------------------------------------------------------------------------------------------------
    cut = extract(vp, f3, inner_offsets)
    iv, ifc = np.asarray(cut["vertices"], float), np.asarray(cut["faces"], np.int64)
    iv, d_cut, _f2 = ss_big.closest(iv, k=24)                      # the crossing vertices lie on decimated edges; every derived vertex goes onto the source (derived = on the source, or the receipt refuses)
    ifc, n_dup2 = dedupe_faces(ifc)
    if protect_features:
        # the slivers are collapsed AFTER the cut, on the interior only: the first rows (the boundary of the cut mesh) never move, so the rings' neighbourhood is the construction's own
        cl = collapse_tiny_faces(iv, ifc, lambda q: ss_big.closest(np.asarray(q, float), k=24)[0])
        iv, ifc = cl["vertices"], cl["faces"]
        protect_report = {**(protect_report or {}), "sliver_collapse": {k: cl[k] for k in ("collapsed", "remaining_tiny", "passes")}}
    in_loops = D.boundary_loops_tri(ifc)
    if len(in_loops) != len(ring_names):
        raise RuntimeError(f"the decimated mesh cut at the inner planes has {len(in_loops)} boundary rows, need {len(ring_names)} (an inner offset may block the cut)")
    def name_of(loop):
        pts = iv[np.asarray(loop)]
        c = pts.mean(axis=0)
        return min(planes, key=lambda k: float(np.linalg.norm(planes[k][0] - c)))
    rows_by_name = {name_of(lp): list(lp) for lp in in_loops}
    if sorted(rows_by_name) != sorted(planes):
        raise RuntimeError(f"inner rows do not map one-to-one to the four rings: {sorted(rows_by_name)}")
    # ---- 2b. pinned rings: bring the first row to the ring's count BEFORE any vertex is numbered for the assembly (a split adds vertices to the interior) ---------------------------------------
    row_match = {}
    if match_input:
        for nm in ring_names:
            if nm in pinned:
                iv, ifc, new_row, row_match[nm] = match_row_count(iv, ifc, np.asarray(rows_by_name[nm], np.int64), len(pinned[nm]), project=lambda q: ss_big.closest(np.asarray(q, float), k=24)[0])
                rows_by_name[nm] = [int(x) for x in new_row]
    base = len(iv)
    V = [iv]
    cursor = base
    ring_ids, tris, report_rows = {}, [], {}
    mid_ids = []                                                   # Part E E1: the loft rows between a ring and its first row (the vertices loft-then-project may move)
    for nm in ring_names:
        row_ids = np.asarray(rows_by_name[nm], np.int64)
        m = len(row_ids)
        row_pts = iv[row_ids]
        n = planes[nm][1]
        if nm in pinned and match_input:
            ring = pinned[nm]
            mrep = row_match[nm]
            m = len(row_ids)
            row_pts = iv[row_ids]
            if m == len(ring):
                ro_tmp = graded_rows(ring, row_pts, n, [len(ring), m])
                span = float(np.linalg.norm(ro_tmp["rows"][0] - np.asarray(row_pts)[ro_tmp["inner_order"]][np.argmin(np.linalg.norm(np.asarray(row_pts)[ro_tmp["inner_order"]][None] - ro_tmp["rows"][0][:, None], axis=2), axis=1)], axis=1).mean())
                spacing = float(np.percentile(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1), 95))
                kspec = loft_rows(span, spacing, h, k_min=int(k_rows if k_rows_pinned is None else k_rows_pinned), ratio_cap=3.4)
                g = graded_rows(ring, row_pts, n, [len(ring)] * (kspec["K"] + 1))
                ids_ring = np.arange(len(ring)) + cursor
                V.append(ring)
                cursor += len(ring)
                ids_rows = [ids_ring[g["ring_order"]]]
                for r in g["rows"][1:-1]:
                    ids_rows.append(np.arange(len(r)) + cursor)
                    mid_ids.extend(range(cursor, cursor + len(r)))
                    V.append(r)
                    cursor += len(r)
                ids_rows.append(row_ids[g["inner_order"]])
                tris.extend(graded_faces(g["rows"], ids_rows, g["fractions"], force_strip=True).tolist())
                ring_ids[nm] = [int(i) for i in ids_ring]
                report_rows[nm] = {"method": "arclength-paired strips between equal counts (first row resampled to the ring count)", **kspec, "row_match": mrep, "ring_vertices": int(len(ring)), "first_row_vertices": int(m)}
                continue
            report_rows[nm + "_row_match_failed"] = mrep
        if nm in pinned:
            ring = pinned[nm]
            sched = region_retopo.count_schedule(len(ring), m, max_step_ratio=1.45, hold=0)
            g = graded_rows(ring, row_pts, n, sched)
            ids_ring = np.arange(len(ring)) + cursor
            V.append(ring)
            cursor += len(ring)
            ids_rows = [ids_ring[g["ring_order"]]]
            for r in g["rows"][1:-1]:
                ids_rows.append(np.arange(len(r)) + cursor)
                mid_ids.extend(range(cursor, cursor + len(r)))
                V.append(r)
                cursor += len(r)
            ids_rows.append(row_ids[g["inner_order"]])
            tris.extend(graded_faces(g["rows"], ids_rows, g["fractions"]).tolist())
            ring_ids[nm] = [int(i) for i in ids_ring]
            report_rows[nm] = {"method": "graded rows along the surface", "schedule": [int(x) for x in sched], "strips": len(sched) - 1, "ring_vertices": int(len(ring)), "first_row_vertices": int(m)}
            continue
        ring, io = ring_at_row_fractions(raw[nm], row_pts, n)
        ring, _it = _smooth_with_fixed_fractions(ring, n, zigzag_limit_mm)
        ids_ring = np.arange(m) + cursor
        V.append(ring)
        cursor += m
        span = float(np.linalg.norm(ring - row_pts[io], axis=1).mean())
        spacing = float(np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).max())      # the ratio cap is set by the widest quad, not the mean: a decimated row is uneven
        kspec = loft_rows(span, spacing, h, k_min=int(k_rows), ratio_cap=3.4)
        lf = matched_loft(ring, row_pts[io], n, K=kspec["K"])
        mids = []
        for r in lf["rows"][1:-1]:
            mids.append(np.arange(len(r)) + cursor)
            mid_ids.extend(range(cursor, cursor + len(r)))
            V.append(r)
            cursor += len(r)
        ids = [ids_ring[lf["outer_order"]]] + mids + [row_ids[io][lf["inner_order"]]]
        tris.extend(loft_faces(lf["rows"], ids).tolist())
        ring_ids[nm] = [int(i) for i in ids_ring]
        report_rows[nm] = {"method": "matched loft", **kspec, "pairing_rms_mm": lf["pairing_rms_mm"], "ring_vertices": int(m), "first_row_vertices": int(m)}
    V = np.vstack(V)
    strip_projection = None
    if project_strips and mid_ids:
        # Part E E1 loft-then-project: each loft row vertex goes to the nearest point of the registered source when that point is within the window; farther ones stay and are counted.  Rings and first rows never move.
        mi = np.asarray(mid_ids, np.int64)
        qv, qd, _qf = ss_big.closest(V[mi], k=96)
        qd = np.asarray(qd, float)
        okm = qd <= project_window_m
        V[mi[okm]] = np.asarray(qv, float)[okm]
        strip_projection = {"loft_vertices": int(len(mi)), "projected": int(okm.sum()), "left_in_place": int((~okm).sum()), "max_move_mm": float(qd[okm].max() * 1000.0) if okm.any() else 0.0, "window_mm": project_window_m * 1000.0}
    F = np.vstack([ifc, np.asarray(tris, np.int64)])
    keep = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F = N._consistent_winding(V, F[keep])
    F, n_dup3 = dedupe_faces(F)
    ss = D.SourceSurface(rv, rf)
    F, agree = orient_by_source(V, F, ss)
    used_ids = {i for ids in ring_ids.values() for i in ids}
    derived_ids = np.setdiff1d(np.arange(base), np.array([], np.int64))
    derived_ids = np.intersect1d(derived_ids, np.unique(F))
    return {"vertices": V, "faces": F, "ring_ids": ring_ids, "derived_ids": derived_ids, "source_surface": ss, "planned_rings": {k: V[np.asarray(v)] for k, v in ring_ids.items()}, "strip_face_start": int(len(ifc)),
            "report": {"order": "decimate_first", "feature_protection": protect_report, "strip_projection": strip_projection, "rows": report_rows, "big_faces": int(len(bf)), "big_area_m2": area_big, "region_area_m2": area_reg, "decimation_target_big": target_big, "decimation": dec, "pin": pin,
                       "final_projection_max_move_mm": float(max(d_final.max(), d_cut.max()) * 1000), "inner_offsets_mm": {k: v * 1000 for k, v in inner_offsets.items()}, "inner_faces": int(len(ifc)),
                       "duplicate_faces_removed": int(n_dup + n_dup2 + n_dup3), "orientation_mean_dot_with_source": agree, "faces": int(len(F)), "vertices": int(len(V)),
                       "ring_counts": {k: len(v) for k, v in ring_ids.items()}, "ring_drift_from_raw_cut": {k: N.ring_source_distance(V[np.asarray(v)], raw[k]) for k, v in ring_ids.items()}}}


def _smooth_with_fixed_fractions(ring, normal, zigzag_limit_mm):
    """Low-pass a ring sampled at uneven fractions in its plane until the zigzag is under the limit.  A ring sampled at a decimated row's uneven fractions has genuine spacing changes, which the zigzag
    measure (second difference by index) reads as amplitude, so the loop stops at the iteration cap as well."""
    p = np.asarray(ring, float).copy()
    c, _ = N.plane_fit(p)
    h = (p - c) @ np.asarray(normal, float)
    n = np.asarray(normal, float)
    for it in range(40):
        if N.ring_zigzag(p, c, n)["amp_max_mm"] <= zigzag_limit_mm:
            break
        q = 0.25 * np.roll(p, 1, axis=0) + 0.5 * p + 0.25 * np.roll(p, -1, axis=0)
        p = q - ((q - c) @ n)[:, None] * n + (h[:, None] * n)
    return p, it
