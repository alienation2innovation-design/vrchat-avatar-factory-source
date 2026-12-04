"""Triangle-triangle self-intersection census for an assembled body (Part CR Phase 3 instrument; a HARD BLOCKER from then on).

Every pair of triangles that does not share a vertex is tested exactly (Moller's interval method; coplanar pairs are counted separately and not as intersections).
A uniform grid over triangle bounding boxes keeps it near-linear.  `census` returns the number of crossing pairs, the number of triangles involved and a few sample locations.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
    JIT_AVAILABLE, JIT_ERROR = True, None
except Exception as _e:                                           # e.g. a host Application Control policy blocking numba's DLL (2026-10-22): the module must still IMPORT (the garment writers import it for unrelated helpers)
    JIT_AVAILABLE, JIT_ERROR = False, str(_e)

    def njit(*a, **k):                                            # inert decorator; `census` REFUSES to run without the compiled kernels (a slow interpreted census was never validated, and a silent pass would be a false green)
        return (lambda f: f) if (a and not callable(a[0])) or k else a[0]


class InstrumentUnavailable(RuntimeError):
    pass


@njit(cache=True)
def _sub(a, b):
    return np.array([a[0] - b[0], a[1] - b[1], a[2] - b[2]])


@njit(cache=True)
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def _interval(vv0, vv1, vv2, d0, d1, d2):
    """Interval of the triangle (projected values vv, signed plane distances d) on the intersection line; the lone vertex on one side is the pivot."""
    if d0 * d1 > 0.0:
        a, b, c, da, db, dc = vv2, vv0, vv1, d2, d0, d1
    elif d0 * d2 > 0.0:
        a, b, c, da, db, dc = vv1, vv0, vv2, d1, d0, d2
    elif d1 * d2 > 0.0 or d0 != 0.0:
        a, b, c, da, db, dc = vv0, vv1, vv2, d0, d1, d2
    elif d1 != 0.0:
        a, b, c, da, db, dc = vv1, vv0, vv2, d1, d0, d2
    elif d2 != 0.0:
        a, b, c, da, db, dc = vv2, vv0, vv1, d2, d0, d1
    else:
        return 0.0, 0.0, False
    t1 = b + (a - b) * db / (db - da)
    t2 = c + (a - c) * dc / (dc - da)
    return min(t1, t2), max(t1, t2), True


@njit(cache=True)
def tri_tri(p0, p1, p2, q0, q1, q2, eps):
    """1 = crossing, 0 = not, 2 = coplanar (not counted)."""
    n2 = _cross(_sub(q1, q0), _sub(q2, q0))
    d2 = -_dot(n2, q0)
    dp0, dp1, dp2 = _dot(n2, p0) + d2, _dot(n2, p1) + d2, _dot(n2, p2) + d2
    sc = np.sqrt(_dot(n2, n2)) + 1e-30
    if abs(dp0) < eps * sc:
        dp0 = 0.0
    if abs(dp1) < eps * sc:
        dp1 = 0.0
    if abs(dp2) < eps * sc:
        dp2 = 0.0
    if dp0 * dp1 > 0.0 and dp0 * dp2 > 0.0:
        return 0
    n1 = _cross(_sub(p1, p0), _sub(p2, p0))
    d1 = -_dot(n1, p0)
    dq0, dq1, dq2 = _dot(n1, q0) + d1, _dot(n1, q1) + d1, _dot(n1, q2) + d1
    sc1 = np.sqrt(_dot(n1, n1)) + 1e-30
    if abs(dq0) < eps * sc1:
        dq0 = 0.0
    if abs(dq1) < eps * sc1:
        dq1 = 0.0
    if abs(dq2) < eps * sc1:
        dq2 = 0.0
    if dq0 * dq1 > 0.0 and dq0 * dq2 > 0.0:
        return 0
    if dp0 == 0.0 and dp1 == 0.0 and dp2 == 0.0:
        return 2
    dd = _cross(n1, n2)
    ax = 0
    mx = abs(dd[0])
    if abs(dd[1]) > mx:
        ax, mx = 1, abs(dd[1])
    if abs(dd[2]) > mx:
        ax = 2
    lo1, hi1, ok1 = _interval(p0[ax], p1[ax], p2[ax], dp0, dp1, dp2)
    lo2, hi2, ok2 = _interval(q0[ax], q1[ax], q2[ax], dq0, dq1, dq2)
    if not (ok1 and ok2):
        return 0
    if hi1 < lo2 or hi2 < lo1:
        return 0
    return 1


@njit(cache=True)
def _scan(V, F, lo, hi, cell, order, starts, cells_n, eps, max_report):
    n = len(F)
    count = 0
    coplanar = 0
    hits = np.empty((max_report, 2), np.int64)
    nh = 0
    for i in range(n):
        a0, a1, a2 = F[i, 0], F[i, 1], F[i, 2]
        c0 = (int((lo[i, 0] - 0.0) // cell), int((lo[i, 1]) // cell), int((lo[i, 2]) // cell))
        c1 = (int((hi[i, 0]) // cell), int((hi[i, 1]) // cell), int((hi[i, 2]) // cell))
        seen_dummy = 0
        for cx in range(c0[0], c1[0] + 1):
            for cy in range(c0[1], c1[1] + 1):
                for cz in range(c0[2], c1[2] + 1):
                    key = (cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791)
                    h = key % cells_n
                    if h < 0:
                        h += cells_n
                    for s in range(starts[h], starts[h + 1]):
                        j = order[s]
                        if j <= i:
                            continue
                        # count a pair once: only in the lowest shared cell
                        mxc = max(int(lo[i, 0] // cell), int(lo[j, 0] // cell))
                        myc = max(int(lo[i, 1] // cell), int(lo[j, 1] // cell))
                        mzc = max(int(lo[i, 2] // cell), int(lo[j, 2] // cell))
                        if cx != mxc or cy != myc or cz != mzc:
                            continue
                        b0, b1, b2 = F[j, 0], F[j, 1], F[j, 2]
                        if a0 == b0 or a0 == b1 or a0 == b2 or a1 == b0 or a1 == b1 or a1 == b2 or a2 == b0 or a2 == b1 or a2 == b2:
                            continue
                        if hi[i, 0] < lo[j, 0] or hi[j, 0] < lo[i, 0] or hi[i, 1] < lo[j, 1] or hi[j, 1] < lo[i, 1] or hi[i, 2] < lo[j, 2] or hi[j, 2] < lo[i, 2]:
                            continue
                        r = tri_tri(V[a0], V[a1], V[a2], V[b0], V[b1], V[b2], eps)
                        if r == 1:
                            count += 1
                            if nh < max_report:
                                hits[nh, 0] = i
                                hits[nh, 1] = j
                                nh += 1
                        elif r == 2:
                            coplanar += 1
    return count, coplanar, hits[:nh]


def census(vertices, faces, *, eps=1e-9, max_report=2000) -> dict:
    """Crossing triangle pairs of a mesh (shared-vertex neighbours excluded).  Vertices in metres."""
    if not JIT_AVAILABLE:
        raise InstrumentUnavailable("self-intersection census unavailable: numba could not be loaded (%s); this is a refusal, not a pass" % JIT_ERROR)
    v = np.ascontiguousarray(np.asarray(vertices, np.float64))
    f = np.ascontiguousarray(np.asarray(faces, np.int64).reshape(-1, 3))
    tri = v[f]
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    off = lo.min(axis=0)
    lo, hi = np.ascontiguousarray(lo - off), np.ascontiguousarray(hi - off)
    vv = np.ascontiguousarray(v - off)
    e = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    cell = float(max(2.0 * np.median(e), 1e-4))
    cells_n = int(max(1021, 4 * len(f)) | 1)
    # bucket every triangle into every cell its box touches
    c0 = np.floor(lo / cell).astype(np.int64)
    c1 = np.floor(hi / cell).astype(np.int64)
    span = c1 - c0 + 1
    reps = span.prod(axis=1)
    owner = np.repeat(np.arange(len(f)), reps)
    # enumerate cell offsets per triangle
    idx = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps)
    sx, sy = span[owner, 0], span[owner, 1]
    ix, rem = idx % sx, idx // sx
    iy, iz = rem % sy, rem // sy
    cx, cy, cz = c0[owner, 0] + ix, c0[owner, 1] + iy, c0[owner, 2] + iz
    keys = (cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791)
    h = keys % cells_n
    h[h < 0] += cells_n
    order_idx = np.argsort(h, kind="stable")
    order = np.ascontiguousarray(owner[order_idx])
    starts = np.zeros(cells_n + 1, np.int64)
    np.add.at(starts, h + 1, 1)
    starts = np.cumsum(starts)
    count, coplanar, hits = _scan(vv, f, lo, hi, cell, order, starts, cells_n, eps, max_report)
    involved = np.unique(hits.ravel()) if len(hits) else np.zeros(0, np.int64)
    where = (tri[hits[:8, 0]].mean(axis=1)).round(4).tolist() if len(hits) else []
    return {"crossing_pairs": int(count), "coplanar_pairs_not_counted": int(coplanar), "triangles_involved_reported": int(len(involved)), "sample_locations_m": where, "hits": hits}
