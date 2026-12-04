"""v5g Part 2 (H1/H2): garment shells over the body of record.  A region of the body is taken as a proxy, decimated, smoothed (a garment follows a smoothed body, not every crease), offset along the smoothed normal by a
base distance and then locally raised by the clearance map until every shell vertex and face centre stands >= `min_clearance_mm` outside the ACTUAL body (cap `max_offset_mm`).  Reports clearance, shell self-crossings and
shell-vs-body crossings (hard blockers)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from factory.avatar import self_intersection as SI
from tools.phase import clearance as CL


def submesh(V, F, face_mask):
    Fm = F[face_mask]
    used = np.unique(Fm)
    mp = -np.ones(len(V), np.int64)
    mp[used] = np.arange(len(used))
    return V[used].copy(), mp[Fm], used


def decimate(V, F, target_faces):
    import pymeshlab
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=F))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=int(target_faces), preserveboundary=True, boundaryweight=3.0, preservenormal=True, preservetopology=True, qualitythr=0.5)
    m = ms.current_mesh()
    return m.vertex_matrix().astype(float), m.face_matrix().astype(np.int64)


def adjacency(V, F):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr()
    return ((a + a.T) > 0).astype(float).tocsr()


def boundary_mask(F, n):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    m = np.zeros(n, bool)
    m[np.unique(u[c == 1].ravel())] = True
    return m


def taubin(V, F, iters=20, hold=None, lam=0.5, mu=-0.53):
    a = adjacency(V, F)
    deg = np.asarray(a.sum(axis=1)).ravel()
    P = V.copy()
    hold = np.zeros(len(V), bool) if hold is None else hold
    for _ in range(iters):
        for f in (lam, mu):
            avg = (a @ P) / np.maximum(deg, 1)[:, None]
            step = f * (avg - P)
            step[hold] = 0
            P = P + step
    return P


def offset_shell(P, F, body_V, body_F, *, base_mm=4.0, min_clearance_mm=2.0, max_offset_mm=8.0, rounds=10):
    n = CL.vertex_normals(P, F, smooth=3)
    a = adjacency(P, F)
    deg = np.asarray(a.sum(axis=1)).ravel()
    d = np.full(len(P), base_mm / 1000.0)
    for r in range(rounds):
        S = P + n * d[:, None]
        cen = S[F].mean(axis=1)
        c_v = CL.signed_clearance(S, body_V, body_F) * 1000.0
        c_f = CL.signed_clearance(cen, body_V, body_F) * 1000.0
        deficit = np.maximum(min_clearance_mm + 0.3 - c_v, 0)
        fd = np.maximum(min_clearance_mm + 0.3 - c_f, 0)
        for k in range(3):
            np.maximum.at(deficit, F[:, k], fd)
        if deficit.max() <= 0:
            break
        d = np.minimum(d + deficit / 1000.0, max_offset_mm / 1000.0)
        d = 0.5 * d + 0.5 * (a @ d) / np.maximum(deg, 1)              # a locally raised offset is spread to its neighbours so it does not pucker
        d = np.maximum(d, base_mm / 1000.0)
    S = P + n * d[:, None]
    return S, d


def verify(S, F, body_V, body_F, min_clearance_mm=2.0):
    cen = S[F].mean(axis=1)
    c = np.concatenate([CL.signed_clearance(S, body_V, body_F), CL.signed_clearance(cen, body_V, body_F)]) * 1000.0
    own = SI.census(S, F)["crossing_pairs"]
    BV = np.vstack([body_V, S])
    BF = np.vstack([body_F, F + len(body_V)])
    both = SI.census(BV, BF)["crossing_pairs"]
    base = SI.census(body_V, body_F)["crossing_pairs"]
    return {"clearance_min_mm": float(c.min()), "clearance_p5_mm": float(np.percentile(c, 5)), "clearance_median_mm": float(np.median(c)), "shell_self_crossings": int(own),
            "shell_vs_body_crossings": int(both - base - own), "body_crossings": int(base), "min_clearance_target_mm": min_clearance_mm}


def repair(S, F, body_V, body_F, *, min_clearance_mm=2.0, rounds=25):
    """Push every shell vertex whose clearance is below target away from the nearest body surface sample (sign-correct), then relax the vertices of any shell self-crossing; repeat.  Returns (S, history)."""
    from factory.avatar.eye_aperture import resolve_crossings
    S = S.copy()
    tri = body_V[body_F]
    rng = np.random.default_rng(1)
    bary = rng.dirichlet([1, 1, 1], size=(len(body_F), 3))
    smp = np.vstack([body_V, np.einsum("nkj,njd->nkd", bary, tri).reshape(-1, 3)])
    tree = cKDTree(smp)
    hist = []
    for r in range(rounds):
        c = CL.signed_clearance(S, body_V, body_F) * 1000.0
        low = c < min_clearance_mm + 0.2
        if low.any():
            dist, idx = tree.query(S[low])
            away = S[low] - smp[idx]
            nrm = np.linalg.norm(away, axis=1)
            sign = np.where(c[low] >= 0, 1.0, -1.0)
            dirn = away / np.maximum(nrm, 1e-9)[:, None] * sign[:, None]
            S[low] += dirn * ((min_clearance_mm + 0.4 - c[low]) / 1000.0)[:, None]
        cen = S[F].mean(axis=1)
        cf = CL.signed_clearance(cen, body_V, body_F) * 1000.0
        lowf = np.flatnonzero(cf < min_clearance_mm + 0.2)
        if len(lowf):                                        # a face whose CENTRE is too close pushes its three vertices out along the away-from-body direction
            dist, idx = tree.query(cen[lowf])
            away = cen[lowf] - smp[idx]
            away /= np.maximum(np.linalg.norm(away, axis=1), 1e-9)[:, None]
            away *= np.where(cf[lowf] >= 0, 1.0, -1.0)[:, None]
            push = ((min_clearance_mm + 0.4 - cf[lowf]) / 1000.0)[:, None] * away
            for k in range(3):
                np.add.at(S, F[lowf, k], push * 0.5)
        S, rem, _ = resolve_crossings(S, F, np.zeros(len(S), bool), rounds=3)
        hist.append((int(low.sum()), int(len(lowf)), int(rem)))
        if not low.any() and not len(lowf) and rem == 0:
            break
    return S, hist


def fair_boundary(P, F, mask, iters=25):
    """Relax boundary vertices (`mask`) along their own boundary loop (neighbour average of the two ring neighbours): a decimated cut edge becomes a smooth rim."""
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(e, axis=1)
    u, inv, c = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    be = u[c == 1]
    nb = {}
    for a, b in be:
        nb.setdefault(int(a), []).append(int(b))
        nb.setdefault(int(b), []).append(int(a))
    P = P.copy()
    ids = [i for i in np.flatnonzero(mask) if i in nb]
    for _ in range(iters):
        Q = P.copy()
        for i in ids:
            q = [j for j in nb[i] if mask[j]]
            if len(q) == 2:
                Q[i] = 0.5 * P[i] + 0.25 * (P[q[0]] + P[q[1]])
        P = Q
    return P
