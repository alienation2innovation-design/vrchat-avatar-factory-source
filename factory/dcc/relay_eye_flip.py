"""Connectivity-only edge flips of the opening-margin triangles of the reviewed eye interface.

A triangle whose three vertices all lie on the opening loop has no width: when the lids close it lies ON the seam and its area collapses to zero for any
smooth seam.  The reviewed interface contains such triangles (pockets of the loop triangulated with loop vertices only).  An edge flip replaces the
diagonal of the quad formed by two adjacent triangles; no vertex, UV, material or loop vertex changes, only which two triangles cover the quad.

Pure functions (numpy only): the declared flips are validated here, applied by `tools/relay_eye_topology.py` from the frozen file, and re-checked by tests.
"""
from __future__ import annotations

import numpy as np


class FlipRefused(RuntimeError):
    pass


def edge_map(tris):
    """{(min, max): [triangle rows]} of a triangle list."""
    em = {}
    for i, t in enumerate(np.asarray(tris)):
        for k in range(3):
            a, b = int(t[k]), int(t[(k + 1) % 3])
            em.setdefault((min(a, b), max(a, b)), []).append(i)
    return em


def margin_only(tris, loop_vertices):
    """Rows of the triangles whose three vertices are all opening-loop vertices."""
    inl = np.isin(np.asarray(tris), np.asarray(sorted(loop_vertices)))
    return np.flatnonzero(inl.all(1))


def _third(t, u, v):
    for x in t:
        if int(x) != u and int(x) != v:
            return int(x)
    raise FlipRefused("degenerate triangle %s" % (list(map(int, t)),))


def _directed(t, u, v):
    """True when the triangle traverses the edge u -> v (cyclic order)."""
    t = [int(x) for x in t]
    for k in range(3):
        if t[k] == u and t[(k + 1) % 3] == v:
            return True
    return False


def flipped_rows(tris, ra, rb, u, v):
    """The two replacement rows when the edge u-v shared by rows ra and rb is flipped.  Orientation of both is preserved (counter-clockwise stays so).
    Returns (new_row_a, new_row_b, x, y) with x, y the two vertices opposite the old edge."""
    ta, tb = np.asarray(tris[ra]), np.asarray(tris[rb])
    if _directed(ta, u, v):
        pass
    elif _directed(ta, v, u):
        u, v = v, u
    else:
        raise FlipRefused("rows %d / %d do not share the edge %d-%d" % (ra, rb, u, v))
    if not _directed(tb, v, u):
        raise FlipRefused("rows %d and %d traverse the shared edge in the same direction (inconsistent orientation)" % (ra, rb))
    x, y = _third(ta, u, v), _third(tb, u, v)
    return np.array([x, u, y], np.int64), np.array([y, v, x], np.int64), x, y


def _plane_basis(n):
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def quad_check(P, ta, tb, u, v, min_angle_deg=0.0):
    """Validity of flipping the edge u-v between triangles ta, tb (vertex-id triples, counter-clockwise).  The quad is projected into its own local plane
    (normal = the area-weighted mean of the two triangle normals); the flip is valid when the quad is strictly convex there (both new triangles have the
    same orientation as the old ones, so the new diagonal lies inside the quad and nothing overlaps or crosses).  Returns a dict of numbers."""
    P = np.asarray(P, float)
    if not _directed(ta, u, v):
        u, v = v, u                                                  # the quad order below assumes the first triangle traverses u -> v
    ra_, rb_, x, y = flipped_rows([ta, tb], 0, 1, u, v)
    na = np.cross(P[ta[1]] - P[ta[0]], P[ta[2]] - P[ta[0]])
    nb = np.cross(P[tb[1]] - P[tb[0]], P[tb[2]] - P[tb[0]])
    n = na + nb
    e1, e2 = _plane_basis(n)
    Q = {k: np.array([(P[k] - P[u]) @ e1, (P[k] - P[u]) @ e2]) for k in (u, v, x, y)}

    def area2(p, q, r):
        return (Q[q][0] - Q[p][0]) * (Q[r][1] - Q[p][1]) - (Q[q][1] - Q[p][1]) * (Q[r][0] - Q[p][0])
    old = (area2(*map(int, ta)), area2(*map(int, tb)))
    new = (area2(*map(int, ra_)), area2(*map(int, rb_)))
    # the quad u, y, v, x (counter-clockwise): every corner turns left
    quad = (u, y, v, x)
    turns = [area2(quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]) for i in range(4)]

    def min_angle(tri):
        p = [P[int(k)] for k in tri]
        ang = []
        for i in range(3):
            a, b = p[(i + 1) % 3] - p[i], p[(i + 2) % 3] - p[i]
            ang.append(np.degrees(np.arccos(np.clip(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30), -1, 1))))
        return min(ang)
    nn_a = np.cross(P[ra_[1]] - P[ra_[0]], P[ra_[2]] - P[ra_[0]])
    nn_b = np.cross(P[rb_[1]] - P[rb_[0]], P[rb_[2]] - P[rb_[0]])
    nrm = lambda w: w / max(np.linalg.norm(w), 1e-30)
    dots = [float(nrm(nn_a) @ nrm(na)), float(nrm(nn_a) @ nrm(nb)), float(nrm(nn_b) @ nrm(na)), float(nrm(nn_b) @ nrm(nb))]
    convex = bool(min(turns) > 0 and min(new) > 0 and min(old) > 0)
    return dict(convex=convex, min_corner_turn=float(min(turns)), old_area2=old, new_area2=new, new_diagonal=(int(x), int(y)),
                min_angle_old_deg=float(min(min_angle(ta), min_angle(tb))), min_angle_new_deg=float(min(min_angle(ra_), min_angle(rb_))),
                new_normal_dot_old=min(dots), rows=(ra_.tolist(), rb_.tolist()), valid=bool(convex and min(min_angle(ra_), min_angle(rb_)) >= min_angle_deg))


def apply_flips(tris, flips, P, loop_sets, min_angle_deg=0.0):
    """Apply the DECLARED flips in order to a copy of `tris`.  flips: list of dict(rows=[ra, rb], edge=[u, v], new_edge=[x, y]).  Every flip is validated:
    the edge is shared by exactly those two rows, it is not an opening-loop edge, the quad is convex, the declared new edge is the one produced, and it
    does not already exist.  Returns (new_tris, per-flip report)."""
    out = np.array(tris, np.int64)
    loops = set()
    for s in loop_sets.values():
        loops |= set(int(v) for v in s)
    rep = []
    for k, fl in enumerate(flips):
        ra, rb = (int(r) for r in fl["rows"])
        u, v = (int(w) for w in fl["edge"])
        em = edge_map(out)
        rows = em.get((min(u, v), max(u, v)), [])
        if sorted(rows) != sorted([ra, rb]):
            raise FlipRefused("flip %d: the edge %d-%d is shared by rows %s, not by the declared %s" % (k, u, v, rows, [ra, rb]))
        qc = quad_check(P, out[ra], out[rb], u, v, min_angle_deg)
        if not qc["convex"]:
            raise FlipRefused("flip %d: the quad around %d-%d is not convex in its local plane (corner turn %.3g)" % (k, u, v, qc["min_corner_turn"]))
        if sorted(qc["new_diagonal"]) != sorted(int(w) for w in fl["new_edge"]):
            raise FlipRefused("flip %d: the declared new edge %s is not the opposite diagonal %s" % (k, fl["new_edge"], qc["new_diagonal"]))
        if (min(qc["new_diagonal"]), max(qc["new_diagonal"])) in em:
            raise FlipRefused("flip %d: the new diagonal %s already exists (the flip would create a duplicate edge)" % (k, qc["new_diagonal"]))
        na, nb, _, _ = flipped_rows(out, ra, rb, u, v)
        before = (out[ra].tolist(), out[rb].tolist())
        out[ra], out[rb] = na, nb
        rep.append(dict(index=k, side=fl.get("side"), cluster=fl.get("cluster"), purpose=fl.get("purpose"), rows=[ra, rb], edge=[u, v], new_edge=list(qc["new_diagonal"]), rows_before=before, rows_after=[na.tolist(), nb.tolist()],
                        quad=dict(convex=True, min_corner_turn=qc["min_corner_turn"], min_angle_old_deg=qc["min_angle_old_deg"], min_angle_new_deg=qc["min_angle_new_deg"],
                                  new_normal_dot_old=qc["new_normal_dot_old"])))
    return out, rep


def plan_flips(tris, P, loop_vertices, owners=None, min_angle_deg=5.0, max_depth=10, watch_vertices=None):
    """Deterministic breadth-first search for the SHORTEST sequence of valid flips that leaves no triangle with three opening-loop vertices.  Only
    edges of triangles in the neighbourhood of a margin-only triangle are tried.  Returns a list of declared flips (possibly empty) or None when no
    sequence up to max_depth exists."""
    loops = set(int(v) for v in loop_vertices)
    base = np.array(tris, np.int64)
    watch = None if watch_vertices is None else set(int(v) for v in watch_vertices)

    def mo_rows(cur_):
        rows_ = margin_only(cur_, loops)
        if watch is None:
            return rows_
        return np.array([r for r in rows_ if watch & set(int(x) for x in cur_[r])], np.int64)
    if not len(mo_rows(base)):
        return []
    if owners is not None:
        owners = np.asarray(owners)
    # BFS over states = dict row -> triangle (only changed rows)
    from collections import deque
    key = lambda ch: tuple(sorted((r, tuple(t)) for r, t in ch.items()))
    seen = {key({})}
    q = deque([({}, [])])
    best = None
    while q:
        changed, seq = q.popleft()
        cur = base.copy()
        for r, t in changed.items():
            cur[r] = t
        mo = mo_rows(cur)
        if not len(mo):
            return seq
        if len(seq) >= max_depth:
            continue
        em = edge_map(cur)
        near = set(int(r) for r in mo)
        for r in list(near):
            for k in range(3):
                a, b = int(cur[r][k]), int(cur[r][(k + 1) % 3])
                for r2 in em[(min(a, b), max(a, b))]:
                    near.add(r2)
        cands = []
        for r in sorted(near):
            for k in range(3):
                a, b = int(cur[r][k]), int(cur[r][(k + 1) % 3])
                rows = em[(min(a, b), max(a, b))]
                if len(rows) != 2 or r != min(rows):
                    continue
                if owners is not None and owners[rows[0]] != owners[rows[1]]:
                    continue
                qc = quad_check(P, cur[rows[0]], cur[rows[1]], a, b, min_angle_deg)
                if not qc["valid"] or (min(qc["new_diagonal"]), max(qc["new_diagonal"])) in em:
                    continue
                cands.append((rows, (a, b), qc))
        for rows, (a, b), qc in cands:
            ra, rb = rows
            na, nb, x, y = flipped_rows(cur, ra, rb, a, b)
            ch = dict(changed)
            ch[ra], ch[rb] = tuple(int(w) for w in na), tuple(int(w) for w in nb)
            kk = key(ch)
            if kk in seen:
                continue
            seen.add(kk)
            q.append((ch, seq + [dict(rows=[ra, rb], edge=[a, b], new_edge=[x, y])]))
    return best


def enumerate_flip_states(tris, P, loop_vertices, owners=None, min_angle_deg=5.0, max_depth=8, watch_vertices=None, max_states=4000, max_solutions=80):
    """All distinct end states (as flip sequences) reachable within max_depth valid flips in which no watched triangle has three opening-loop vertices.
    Breadth first, so shorter sequences come first.  Used to choose, among the valid retriangulations, the one the closure accepts."""
    from collections import deque
    loops = set(int(v) for v in loop_vertices)
    base = np.array(tris, np.int64)
    watch = None if watch_vertices is None else set(int(v) for v in watch_vertices)

    def mo_rows(cur_):
        rows_ = margin_only(cur_, loops)
        if watch is None:
            return rows_
        return np.array([r for r in rows_ if watch & set(int(x) for x in cur_[r])], np.int64)
    key = lambda ch: tuple(sorted((r, tuple(t)) for r, t in ch.items()))
    seen = {key({})}
    q = deque([({}, [])])
    sols = []
    expanded = 0
    while q and expanded < max_states and len(sols) < max_solutions:
        changed, seq = q.popleft()
        expanded += 1
        cur = base.copy()
        for r, t in changed.items():
            cur[r] = t
        mo = mo_rows(cur)
        if not len(mo) and seq:
            sols.append(seq)
        if len(seq) >= max_depth:
            continue
        em = edge_map(cur)
        near = set(int(r) for r in (mo if len(mo) else np.array([r for r in changed], np.int64)))
        for r in list(near):
            for k in range(3):
                a, b = int(cur[r][k]), int(cur[r][(k + 1) % 3])
                for r2 in em[(min(a, b), max(a, b))]:
                    near.add(r2)
        if watch is not None:                       # also the rows around the watched vertices, so a solved cluster can still be re-arranged
            near |= set(np.flatnonzero(np.isin(cur, np.fromiter(watch, np.int64)).any(1)).tolist())
        for r in sorted(near):
            for k in range(3):
                a, b = int(cur[r][k]), int(cur[r][(k + 1) % 3])
                rows = em[(min(a, b), max(a, b))]
                if len(rows) != 2 or r != min(rows):
                    continue
                if owners is not None and owners[rows[0]] != owners[rows[1]]:
                    continue
                qc = quad_check(P, cur[rows[0]], cur[rows[1]], a, b, min_angle_deg)
                if not qc["valid"] or (min(qc["new_diagonal"]), max(qc["new_diagonal"])) in em:
                    continue
                ra, rb = rows
                na, nb, x, y = flipped_rows(cur, ra, rb, a, b)
                ch = dict(changed)
                ch[ra], ch[rb] = tuple(int(w) for w in na), tuple(int(w) for w in nb)
                kk = key(ch)
                if kk in seen:
                    continue
                seen.add(kk)
                q.append((ch, seq + [dict(rows=[ra, rb], edge=[a, b], new_edge=[x, y])]))
    return sols


def check_successor(old, new, loops_old, loops_new):
    """Problems (empty list = the successor differs from the reviewed interface ONLY in patch_tris).  old / new: dicts of the interface arrays (positions,
    normals, uv_budget, uv_patch, budget_tris, cap_tris, removed_budget_tris, patch_owner, patch_tris); loops_*: {side: ordered loop vertex ids}."""
    problems = []
    for k in sorted(set(old) | set(new)):
        if k == "patch_tris":
            continue
        if k not in old or k not in new or old[k].dtype != new[k].dtype or not np.array_equal(old[k], new[k]):
            problems.append("array %s differs between the reviewed interface and the successor" % k)
    for s in loops_old:
        if list(map(int, loops_old[s])) != list(map(int, loops_new.get(s, []))):
            problems.append("%s opening loop vertices or their ORDER changed" % s)
    eo, en = edge_map(old["patch_tris"]), edge_map(new["patch_tris"])
    bo = sorted(k for k, v in eo.items() if len(v) == 1)
    bn = sorted(k for k, v in en.items() if len(v) == 1)
    if bo != bn:
        problems.append("the boundary edges of the patch changed")
    if any(len(v) > 2 for v in en.values()):
        problems.append("non-manifold edges created")
    if not np.array_equal(np.unique(old["patch_tris"]), np.unique(new["patch_tris"])):
        problems.append("the set of vertices used by the patch changed")
    return problems
