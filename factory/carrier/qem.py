"""Manifold- and UV-seam-preserving half-edge-collapse decimation of a SOURCE-DERIVED triangle mesh (host only: numpy + numba).

Why this and not vertex clustering: clustering merges whatever falls in one cell, so on thin layered garment geometry it leaves open and non-manifold edges and webs no cell size repairs (Phase 5, SUCC1 and SUCC2 build 1).  A
half-edge collapse removes one vertex into a neighbour along an existing edge, so
  * every surviving vertex IS an exact source vertex at its exact source position (no projected or averaged positions),
  * the link condition keeps a closed manifold closed and manifold (a thin sheet can never be welded to its other side),
  * a vertex on a UV seam or hard edge (more than one distinct UV / normal among its face corners), a vertex on a boundary and every vertex the caller locks is never removed, so island borders, material borders and the
    seam to a frozen region are untouched,
  * each surviving corner keeps the UV and normal of an actual source corner, so the source texture and shading are used directly (no bake).
A collapse is refused when it would flip a face normal (more than FLIP_DEG), flip a UV triangle, create a degenerate face, break the link condition, or cost more than the quadric bound.

`decimate` returns the surviving faces (welded vertex ids) with their per-corner UV / normal, and the statistics the preflight needs."""
from __future__ import annotations

# NEUTRAL COPY of tools/relay_qem.py (verbatim apart from this comment; parity-tested). Relay's file is hash-guarded by Phase 5 Amendment 6.

import heapq

import numpy as np
from numba import njit

CAP = 160                 # maximum faces per vertex during decimation (a collapse that would exceed it is refused)
FLIP_DEG = 50.0
MIN_AREA_RATIO = 0.02     # a surviving face may not shrink below this fraction of its previous area
MIN_UV_AREA_RATIO = 0.05


def corner_locks(Fw, cuv, cn, nv, tol_uv=1e-6, tol_n=1e-4) -> np.ndarray:
    """Welded vertices whose face corners disagree in UV or normal (UV seams, hard edges): they are never removed."""
    umin = np.full((nv, 2), np.inf)
    umax = np.full((nv, 2), -np.inf)
    nmin = np.full((nv, 3), np.inf)
    nmax = np.full((nv, 3), -np.inf)
    v = Fw.reshape(-1)
    np.minimum.at(umin, v, cuv.reshape(-1, 2))
    np.maximum.at(umax, v, cuv.reshape(-1, 2))
    np.minimum.at(nmin, v, cn.reshape(-1, 3))
    np.maximum.at(nmax, v, cn.reshape(-1, 3))
    used = np.zeros(nv, bool)
    used[v] = True
    return used & (((umax - umin) > tol_uv).any(axis=1) | ((nmax - nmin) > tol_n).any(axis=1))


def boundary_locks(Fw, nv) -> np.ndarray:
    """Vertices on an edge that does not have exactly two faces (open boundary, non-manifold edge)."""
    e = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    bad = ue[cnt != 2]
    out = np.zeros(nv, bool)
    out[bad.reshape(-1)] = True
    return out


@njit(cache=False)
def _normal(P, a, b, c):
    ux, uy, uz = P[b, 0] - P[a, 0], P[b, 1] - P[a, 1], P[b, 2] - P[a, 2]
    vx, vy, vz = P[c, 0] - P[a, 0], P[c, 1] - P[a, 1], P[c, 2] - P[a, 2]
    return uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx


@njit(cache=False)
def _qeval(Q, v, x, y, z):
    q = Q[v]
    return (q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y + q[7] * z * z + 2 * q[8] * z + q[9])


@njit(cache=False)
def _compact(vf, vfc, alive_f, v):
    n = 0
    for i in range(vfc[v]):
        f = vf[v, i]
        if alive_f[f]:
            vf[v, n] = f
            n += 1
    for i in range(n, vfc[v]):
        vf[v, i] = -1
    vfc[v] = n


@njit(cache=False)
def _mapped_normal(P, F, g, a, b):
    v0, v1, v2 = F[g, 0], F[g, 1], F[g, 2]
    if v0 == a:
        v0 = b
    if v1 == a:
        v1 = b
    if v2 == a:
        v2 = b
    nx, ny, nz = _normal(P, v0, v1, v2)
    ln = np.sqrt(nx * nx + ny * ny + nz * nz)
    if ln < 1e-30:
        return 0.0, 0.0, 0.0, False
    return nx / ln, ny / ln, nz / ln, True


@njit(cache=False)
def _has_vertex(F, g, a, b, w):
    for k in range(3):
        v = F[g, k]
        if v == a:
            v = b
        if v == w:
            return True
    return False


@njit(cache=False)
def _decimate(P, F, cuv, cn, locked, target_faces, eps2, flip_cos, fold_cos, uv_tol, nrm_cos, max_collapses):
    nv, nf = P.shape[0], F.shape[0]
    alive_f = np.ones(nf, np.bool_)
    alive_v = np.ones(nv, np.bool_)
    vf = -np.ones((nv, CAP), np.int64)
    vfc = np.zeros(nv, np.int64)
    for f in range(nf):
        for k in range(3):
            v = F[f, k]
            if vfc[v] >= CAP:
                return F, cuv, cn, alive_f, -1, 0.0, 0
            vf[v, vfc[v]] = f
            vfc[v] += 1
    Q = np.zeros((nv, 10))
    for f in range(nf):
        nx, ny, nz = _normal(P, F[f, 0], F[f, 1], F[f, 2])
        ln = np.sqrt(nx * nx + ny * ny + nz * nz)
        if ln < 1e-30:
            continue
        nx, ny, nz = nx / ln, ny / ln, nz / ln
        d = -(nx * P[F[f, 0], 0] + ny * P[F[f, 0], 1] + nz * P[F[f, 0], 2])
        for k in range(3):
            q = Q[F[f, k]]
            q[0] += nx * nx
            q[1] += nx * ny
            q[2] += nx * nz
            q[3] += nx * d
            q[4] += ny * ny
            q[5] += ny * nz
            q[6] += ny * d
            q[7] += nz * nz
            q[8] += nz * d
            q[9] += d * d
    stamp = np.zeros(nv, np.int64)
    heap = [(0.0, 0, 0, 0)]
    heap.pop()
    for f in range(nf):
        for k in range(3):
            a, b = F[f, k], F[f, (k + 1) % 3]
            if not locked[a]:
                c = _qeval(Q, a, P[b, 0], P[b, 1], P[b, 2])
                if c <= eps2:
                    heapq.heappush(heap, (c, a, b, 0))
            if not locked[b]:
                c = _qeval(Q, b, P[a, 0], P[a, 1], P[a, 2])
                if c <= eps2:
                    heapq.heappush(heap, (c, b, a, 0))
    nalive = nf
    ncollapse = 0
    rejected = 0
    nbr_a = np.empty(CAP * 3, np.int64)
    nbr_b = np.empty(CAP * 3, np.int64)
    fa = np.empty(CAP, np.int64)
    while len(heap) > 0 and nalive > target_faces and ncollapse < max_collapses:
        c, a, b, st = heapq.heappop(heap)
        if (not alive_v[a]) or (not alive_v[b]) or stamp[a] != st or locked[a]:
            continue
        # faces of a, shared faces with b
        nfa = 0
        nshared = 0
        sh0 = -1
        sh1 = -1
        for i in range(vfc[a]):
            f = vf[a, i]
            if not alive_f[f]:
                continue
            fa[nfa] = f
            nfa += 1
            if F[f, 0] == b or F[f, 1] == b or F[f, 2] == b:
                if nshared == 0:
                    sh0 = f
                else:
                    sh1 = f
                nshared += 1
        if nshared != 2:
            continue
        # link condition: the vertices adjacent to both a and b are exactly the two opposite vertices
        na = 0
        for i in range(nfa):
            f = fa[i]
            for k in range(3):
                v = F[f, k]
                if v != a:
                    dup = False
                    for j in range(na):
                        if nbr_a[j] == v:
                            dup = True
                            break
                    if not dup:
                        nbr_a[na] = v
                        na += 1
        nb = 0
        for i in range(vfc[b]):
            f = vf[b, i]
            if not alive_f[f]:
                continue
            for k in range(3):
                v = F[f, k]
                if v != b:
                    dup = False
                    for j in range(nb):
                        if nbr_b[j] == v:
                            dup = True
                            break
                    if not dup:
                        nbr_b[nb] = v
                        nb += 1
        common = 0
        for i in range(na):
            for j in range(nb):
                if nbr_a[i] == nbr_b[j]:
                    common += 1
                    break
        if common != 2:
            rejected += 1
            continue
        # b's corner data from a shared face (b's wedge on this island)
        kb = 0
        for k in range(3):
            if F[sh0, k] == b:
                kb = k
        buv0, buv1 = cuv[sh0, kb, 0], cuv[sh0, kb, 1]
        bn0, bn1, bn2 = cn[sh0, kb, 0], cn[sh0, kb, 1], cn[sh0, kb, 2]
        ok = True
        for i in range(nfa):
            f = fa[i]
            if f == sh0 or f == sh1:
                continue
            ka = 0
            for k in range(3):
                if F[f, k] == a:
                    ka = k
            k1, k2 = (ka + 1) % 3, (ka + 2) % 3
            ox, oy, oz = _normal(P, F[f, ka], F[f, k1], F[f, k2])
            # new: a replaced by b
            ux, uy, uz = P[F[f, k1], 0] - P[b, 0], P[F[f, k1], 1] - P[b, 1], P[F[f, k1], 2] - P[b, 2]
            vx, vy, vz = P[F[f, k2], 0] - P[b, 0], P[F[f, k2], 1] - P[b, 1], P[F[f, k2], 2] - P[b, 2]
            nx_, ny_, nz_ = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
            lo = np.sqrt(ox * ox + oy * oy + oz * oz)
            ln = np.sqrt(nx_ * nx_ + ny_ * ny_ + nz_ * nz_)
            if ln < 1e-14 or lo < 1e-14 or ln < MIN_AREA_RATIO * lo:
                ok = False
                break
            if (ox * nx_ + oy * ny_ + oz * nz_) / (lo * ln) < flip_cos:
                ok = False
                break
            # UV triangle orientation / size
            u0 = cuv[f, ka, 0]
            v0 = cuv[f, ka, 1]
            u1, v1 = cuv[f, k1, 0], cuv[f, k1, 1]
            u2, v2 = cuv[f, k2, 0], cuv[f, k2, 1]
            old_a2 = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
            new_a2 = (u1 - buv0) * (v2 - buv1) - (u2 - buv0) * (v1 - buv1)
            if old_a2 * new_a2 <= 0.0 or abs(new_a2) < MIN_UV_AREA_RATIO * abs(old_a2):
                ok = False
                break
        if ok:
            # FOLD GUARD: no dihedral over 150 degrees may appear across any edge of a modified face (a thin sheet pinched shut)
            for i in range(nfa):
                f = fa[i]
                if f == sh0 or f == sh1:
                    continue
                n0x, n0y, n0z, okn = _mapped_normal(P, F, f, a, b)
                if not okn:
                    ok = False
                    break
                tri = np.empty(3, np.int64)
                for k in range(3):
                    tri[k] = F[f, k] if F[f, k] != a else b
                for e in range(3):
                    u = tri[e]
                    w = tri[(e + 1) % 3]
                    for pass_ in range(2):
                        src = u if pass_ == 0 else w
                        for srcv in range(2):
                            sv = src if srcv == 0 else a
                            if srcv == 1 and src != b:
                                continue
                            for j in range(vfc[sv]):
                                g = vf[sv, j]
                                if g == f or (not alive_f[g]) or g == sh0 or g == sh1:
                                    continue
                                if _has_vertex(F, g, a, b, u) and _has_vertex(F, g, a, b, w):
                                    gx, gy, gz, okg = _mapped_normal(P, F, g, a, b)
                                    if okg and (n0x * gx + n0y * gy + n0z * gz) < fold_cos:
                                        ok = False
                                    break
                            if not ok:
                                break
                        if not ok:
                            break
                    if not ok:
                        break
                if not ok:
                    break
        if ok and (uv_tol > 0.0 or nrm_cos > -1.0):
            # UV GUARD (attribute-aware): the removed vertex must keep its texture position.  Find the new triangle (b, x, y) under a's position and compare its interpolated UV with a's own UV.
            ka0 = 0
            f0 = -1
            for i in range(nfa):
                if fa[i] != sh0 and fa[i] != sh1:
                    f0 = fa[i]
                    break
            if f0 < 0:
                f0 = sh0
            for k in range(3):
                if F[f0, k] == a:
                    ka0 = k
            ua, va = cuv[f0, ka0, 0], cuv[f0, ka0, 1]
            na0, na1, na2 = cn[f0, ka0, 0], cn[f0, ka0, 1], cn[f0, ka0, 2]
            best_min = -1e30
            best_err = 0.0
            best_ncos = 1.0
            for i in range(nfa):
                f = fa[i]
                if f == sh0 or f == sh1:
                    continue
                ka = 0
                for k in range(3):
                    if F[f, k] == a:
                        ka = k
                k1, k2 = (ka + 1) % 3, (ka + 2) % 3
                x, y = F[f, k1], F[f, k2]
                e1x, e1y, e1z = P[x, 0] - P[b, 0], P[x, 1] - P[b, 1], P[x, 2] - P[b, 2]
                e2x, e2y, e2z = P[y, 0] - P[b, 0], P[y, 1] - P[b, 1], P[y, 2] - P[b, 2]
                wx, wy, wz = P[a, 0] - P[b, 0], P[a, 1] - P[b, 1], P[a, 2] - P[b, 2]
                d11 = e1x * e1x + e1y * e1y + e1z * e1z
                d12 = e1x * e2x + e1y * e2y + e1z * e2z
                d22 = e2x * e2x + e2y * e2y + e2z * e2z
                dw1 = wx * e1x + wy * e1y + wz * e1z
                dw2 = wx * e2x + wy * e2y + wz * e2z
                den = d11 * d22 - d12 * d12
                if abs(den) < 1e-30:
                    continue
                l1 = (dw1 * d22 - dw2 * d12) / den
                l2 = (dw2 * d11 - dw1 * d12) / den
                l0 = 1.0 - l1 - l2
                mn = min(l0, min(l1, l2))
                if mn > best_min:
                    best_min = mn
                    pu = l0 * buv0 + l1 * cuv[f, k1, 0] + l2 * cuv[f, k2, 0]
                    pv = l0 * buv1 + l1 * cuv[f, k1, 1] + l2 * cuv[f, k2, 1]
                    best_err = max(abs(pu - ua), abs(pv - va))
                    qx = l0 * bn0 + l1 * cn[f, k1, 0] + l2 * cn[f, k2, 0]
                    qy = l0 * bn1 + l1 * cn[f, k1, 1] + l2 * cn[f, k2, 1]
                    qz = l0 * bn2 + l1 * cn[f, k1, 2] + l2 * cn[f, k2, 2]
                    ql = np.sqrt(qx * qx + qy * qy + qz * qz)
                    best_ncos = (qx * na0 + qy * na1 + qz * na2) / ql if ql > 1e-12 else -1.0
            if uv_tol > 0.0 and best_err > uv_tol:
                ok = False
            if nrm_cos > -1.0 and best_ncos < nrm_cos:
                ok = False
        if not ok:
            rejected += 1
            continue
        if vfc[b] + nfa >= CAP:
            _compact(vf, vfc, alive_f, b)
        if vfc[b] + nfa >= CAP:
            rejected += 1
            continue
        # execute: remove the two shared faces, re-point the others from a to b
        for s in range(2):
            f = sh0 if s == 0 else sh1
            alive_f[f] = False
            nalive -= 1
        for i in range(nfa):
            f = fa[i]
            if not alive_f[f]:
                continue
            for k in range(3):
                if F[f, k] == a:
                    F[f, k] = b
                    cuv[f, k, 0], cuv[f, k, 1] = buv0, buv1
                    cn[f, k, 0], cn[f, k, 1], cn[f, k, 2] = bn0, bn1, bn2
            vf[b, vfc[b]] = f
            vfc[b] += 1
        alive_v[a] = False
        for q in range(10):
            Q[b, q] += Q[a, q]
        stamp[b] += 1
        ncollapse += 1
        # refresh the edges around b
        for i in range(vfc[b]):
            f = vf[b, i]
            if not alive_f[f]:
                continue
            for k in range(3):
                v = F[f, k]
                if v == b:
                    continue
                if not locked[b]:
                    cc = _qeval(Q, b, P[v, 0], P[v, 1], P[v, 2])
                    if cc <= eps2:
                        heapq.heappush(heap, (cc, b, v, stamp[b]))
                if not locked[v]:
                    cc = _qeval(Q, v, P[b, 0], P[b, 1], P[b, 2])
                    if cc <= eps2:
                        heapq.heappush(heap, (cc, v, b, stamp[v]))
    return F, cuv, cn, alive_f, ncollapse, 0.0, rejected


def decimate(P, F, cuv, cn, locked, *, target_faces, eps_mm, flip_deg=FLIP_DEG, fold_deg=150.0, uv_tol=0.0, nrm_deg=0.0, max_collapses=10 ** 9) -> dict:
    """P (n,3) float64 welded positions (metres), F (m,3) int64 welded ids, cuv (m,3,2), cn (m,3,3) per-corner attributes, locked (n,) bool.
    eps_mm bounds the collapse cost: sum over the merged planes of the squared distance from the surviving position (metres^2)."""
    P = np.ascontiguousarray(P, np.float64)
    F = np.ascontiguousarray(F, np.int64).copy()
    cuv = np.ascontiguousarray(cuv, np.float64).copy()
    cn = np.ascontiguousarray(cn, np.float64).copy()
    locked = np.ascontiguousarray(locked, np.bool_)
    F2, cuv2, cn2, alive, ncol, _, rej = _decimate(P, F, cuv, cn, locked, int(target_faces), float((eps_mm * 1e-3) ** 2), float(np.cos(np.radians(flip_deg))), float(np.cos(np.radians(fold_deg))), float(uv_tol), float(np.cos(np.radians(nrm_deg))) if nrm_deg > 0 else -2.0, int(max_collapses))
    if ncol < 0:
        raise RuntimeError("a vertex exceeded the face-capacity during setup")
    return {"F": F2[alive], "cuv": cuv2[alive], "cn": cn2[alive], "collapses": int(ncol), "rejected": int(rej), "faces_in": int(len(F)), "faces_out": int(alive.sum())}
