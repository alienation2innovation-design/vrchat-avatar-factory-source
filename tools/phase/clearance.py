"""Phase 6: clothing-readiness numbers for the assembled body.

For a garment zone (a vertex mask) the body's local principal curvatures (cotangent mean curvature and angle-defect Gaussian curvature) and, for a ladder of offsets d, the OFFSET SHELL
V + d * n (n = area-weighted vertex normals, smoothed): its own triangle-triangle self-crossings (the shell folds where d exceeds a concave radius of curvature) and its minimum distance to the body.
The smallest d >= `CLEARANCE_MM` with no self-crossing and a minimum distance >= CLEARANCE_MM x 0.9 is the offset the garment shells use.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from factory.avatar import self_intersection as SI

CLEARANCE_MM = 2.0
LADDER_MM = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)


def vertex_normals(V, F, smooth=2):
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], cr)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr()
    a = ((a + a.T) > 0).astype(float).tocsr()
    deg = np.asarray(a.sum(axis=1)).ravel()
    for _ in range(smooth):
        n = (a @ n + n * 1.0) / (deg + 1.0)[:, None]
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    return n


def principal_curvatures(V, F):
    """Per-vertex (k1 >= k2) with the sign convention positive = convex (outward normal): mean curvature from the cotangent Laplacian, Gaussian from the angle defect."""
    n = len(V)
    tri = V[F]
    e0, e1, e2 = tri[:, 2] - tri[:, 1], tri[:, 0] - tri[:, 2], tri[:, 1] - tri[:, 0]
    def cot(a, b):
        return (a * b).sum(1) / np.maximum(np.linalg.norm(np.cross(a, b), axis=1), 1e-30)
    c0, c1, c2 = cot(-e1, e2), cot(-e2, e0), cot(-e0, e1)       # cotangents of the angles at vertices 0, 1, 2
    I = np.concatenate([F[:, 1], F[:, 2], F[:, 2], F[:, 0], F[:, 0], F[:, 1]])
    J = np.concatenate([F[:, 2], F[:, 1], F[:, 0], F[:, 2], F[:, 1], F[:, 0]])
    W = np.concatenate([c0, c0, c1, c1, c2, c2]) * 0.5
    L = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr()
    L = L - sp.diags(np.asarray(L.sum(axis=1)).ravel())
    area_t = 0.5 * np.linalg.norm(np.cross(e2, -e1), axis=1)
    A = np.zeros(n)
    for k in range(3):
        np.add.at(A, F[:, k], area_t / 3.0)
    lap = (L @ V) / np.maximum(A, 1e-18)[:, None]                 # = -2 H n (mean curvature normal)
    nrm = vertex_normals(V, F, smooth=0)
    H = -0.5 * (lap * nrm).sum(1)                                 # positive when the surface curves away from n (convex)
    ang = np.zeros(n)
    for k, (a, b) in enumerate(((e1, e2), (e2, e0), (e0, e1))):
        cosv = (-a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
        np.add.at(ang, F[:, k], np.arccos(np.clip(cosv, -1, 1)))
    K = (2 * np.pi - ang) / np.maximum(A, 1e-18)
    disc = np.sqrt(np.maximum(H * H - K, 0.0))
    return H + disc, H - disc, H, K


def zone_report(V, F, zone_mask, name, ladder=LADDER_MM):
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    k1, k2, H, K = principal_curvatures(V, F)
    n = vertex_normals(V, F)
    zone_faces = zone_mask[F].all(axis=1)
    zf = F[zone_faces]
    used = np.unique(zf)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    zF = remap[zf]
    body_tree = cKDTree(V)
    rows = []
    chosen = None
    kmin = k2[used]
    concave = kmin[kmin < 0]
    for d in ladder:
        S = V[used] + (d / 1000.0) * n[used]
        crossings = SI.census(S, zF)["crossing_pairs"]
        # distance of shell vertices to the body surface samples (vertices + face centroids)
        cen = V[F].mean(axis=1)
        tree = cKDTree(np.vstack([V, cen]))
        dist = tree.query(S)[0]
        rows.append({"offset_mm": d, "shell_self_crossings": int(crossings), "min_shell_to_body_mm": round(float(dist.min()) * 1000.0, 3), "p5_shell_to_body_mm": round(float(np.percentile(dist, 5)) * 1000.0, 3)})
        if chosen is None and d >= CLEARANCE_MM and crossings == 0 and dist.min() * 1000.0 >= 0.9 * CLEARANCE_MM:
            chosen = d
    return {"zone": name, "vertices": int(len(used)), "faces": int(zone_faces.sum()),
            "principal_curvature_1_per_m": {"p1": float(np.percentile(k1[used], 1)), "p99": float(np.percentile(k1[used], 99))},
            "principal_curvature_2_per_m": {"p1": float(np.percentile(k2[used], 1)), "p99": float(np.percentile(k2[used], 99)), "min": float(kmin.min())},
            "tightest_concave_radius_mm": float(1000.0 / abs(concave.min())) if len(concave) else None,
            "ladder": rows, "garment_offset_mm": chosen}


def taubin(V, F, iterations, lam=0.5, mu=-0.53):
    """Taubin lambda/mu smoothing of the whole closed body (no shrinkage to first order); returns new vertices."""
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr()
    a = ((a + a.T) > 0).astype(float).tocsr()
    deg = np.asarray(a.sum(axis=1)).ravel()
    P = V.copy()
    for _ in range(iterations):
        for f in (lam, mu):
            P = P + f * ((a @ P) / np.maximum(deg, 1)[:, None] - P)
    return P


def signed_clearance(S, V, F):
    """Signed distance of shell points S to the body surface (positive outside), by the nearest body face's normal; unsigned distance from vertices + face centroids."""
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
    cen = tri.mean(axis=1)
    pts = np.vstack([V, cen])
    # use dense surface samples for a steadier nearest point
    rng = np.random.default_rng(0)
    bary = rng.dirichlet([1, 1, 1], size=(len(F), 2))
    smp = np.einsum("nkj,njd->nkd", bary, tri).reshape(-1, 3)
    sn = np.repeat(nrm, 2, axis=0)
    allp = np.vstack([pts, smp])
    alln = np.vstack([np.zeros((len(pts), 3)), sn])
    # vertex/centroid points carry their face's normal too
    vn = vertex_normals(V, F, smooth=0)
    alln[:len(V)] = vn
    alln[len(V):len(pts)] = nrm
    tr = cKDTree(allp)
    d, i = tr.query(S)
    sign = np.sign(((S - allp[i]) * alln[i]).sum(axis=1))
    return d * np.where(sign >= 0, 1.0, -1.0)


def zone_shell_search(V, F, zone_mask, name, *, smooth_ladder=(0, 10, 30, 80, 160), offsets_mm=(2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0), clearance_mm=CLEARANCE_MM):
    """Smallest (smoothing, offset) whose shell is crossing-free and stays >= clearance outside the ACTUAL body everywhere in the zone.  A garment follows a smoothed body, not every crease."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    zone_faces = zone_mask[F].all(axis=1)
    zf = F[zone_faces]
    used = np.unique(zf)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    zF = remap[zf]
    table, chosen = [], None
    for it in smooth_ladder:
        P = taubin(V, F, it) if it else V
        n = vertex_normals(P, F)
        for d in offsets_mm:
            S = P[used] + (d / 1000.0) * n[used]
            cr = SI.census(S, zF)["crossing_pairs"]
            sc = signed_clearance(S, V, F) * 1000.0
            row = {"taubin_iterations": it, "offset_mm": d, "shell_self_crossings": int(cr), "min_signed_clearance_mm": round(float(sc.min()), 3), "p1_signed_clearance_mm": round(float(np.percentile(sc, 1)), 3), "median_clearance_mm": round(float(np.median(sc)), 3)}
            table.append(row)
            if chosen is None and cr == 0 and sc.min() >= clearance_mm:
                chosen = row
    return {"zone": name, "vertices": int(len(used)), "faces": int(zone_faces.sum()), "required_clearance_mm": clearance_mm, "chosen": chosen, "table": table}
