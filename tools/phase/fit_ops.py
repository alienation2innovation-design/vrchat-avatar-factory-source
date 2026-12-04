"""Garment-agnostic fitting operations (shared avatar factory).  Nothing here knows an avatar, a garment type, a coordinate or a proportion: bodies and shells are plain (V, F) arrays in any rigid pose, every length arrives as an argument
(the caller's intent plan supplies it), and "up" is an argument.  Item-specific rules (which loop is a tail rim, which band a cuff keeps, which heights are a transition) stay in the writer that calls these.

  lift_along_body_normal   push the vertices that are closer to the body than a target out along the smooth outward body normal at their EXACT closest point, by the shortfall only, spread over the shell harmonically.
                           Why not "away from the nearest body sample": that direction is oblique on a curved body, so a 4.1 mm shortfall cost 8.2 mm of travel in one measured case.
  hold_clearance_minimal   move a set of vertices to per-vertex clearance targets along the same normal, by the difference only.  A vertex already on its target does not move (the projection "closest point + normal * target"
                           also slides it in-plane by several mm on a curved body even when its clearance is right).
  outline_match            bring the extent of a shell along chosen horizontal axes, over a chosen height range, onto a reference shell's extent with a capped sub-mm move.  A coarse retopology samples a steep outline with its triangle
                           layout, which changes the measured slope by several hundredths while the surface stays within fidelity.
"""
from __future__ import annotations

import numpy as np

from tools.phase import silhouette as SIL, surface_distance as SD


def _unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def body_normal(points, body_V, body_F, body_vertex_normals, md=None):
    """(closest point, unit smooth outward normal) on the body for each point."""
    md = md or SD.MeshDistance(body_V, body_F)
    Q, N = SD.closest_on_mesh(body_V, body_F, body_vertex_normals, np.asarray(points, float), md)
    return Q, _unit(N)


def lift_along_body_normal(V, F, idx, body_V, body_F, body_vertex_normals, target_mm, clearance_mm, spread, radius_m, rounds=30, tol_mm=0.05):
    """Lift the vertices `idx` of shell (V, F) to at least `target_mm` from the body.  `clearance_mm(P)` is the caller's signed clearance (positive outside, mm); `spread(V, F, seeds, delta, radius_m)` is the caller's smooth spreader
    (a displacement per vertex that attains `delta` at the seeds and vanishes `radius_m` away).  Each round moves the short vertices along the exact outward normal by their own shortfall.  Returns (V', vertices still short)."""
    V = np.asarray(V, float).copy()
    idx = np.asarray(idx, np.int64)
    md = SD.MeshDistance(body_V, body_F)
    for _ in range(int(rounds)):
        need = np.maximum(0.0, float(target_mm) - clearance_mm(V[idx]))
        short = np.flatnonzero(need > tol_mm)
        if not len(short):
            break
        seeds = idx[short]
        _, n = body_normal(V[seeds], body_V, body_F, body_vertex_normals, md)
        V = V + spread(V, F, seeds, n * need[short][:, None] / 1000.0, float(radius_m))
    left = int((np.maximum(0.0, float(target_mm) - clearance_mm(V[idx])) > tol_mm).sum())
    return V, left


def hold_clearance_minimal(X, idx, body_V, body_F, body_vertex_normals, target_mm, md=None, rounds=4):
    """Move X[idx] along the smooth outward body normal at the exact closest point so that their clearance equals `target_mm` (scalar or per vertex); only the difference moves."""
    X = np.asarray(X, float).copy()
    idx = np.asarray(idx, np.int64)
    md = md or SD.MeshDistance(body_V, body_F)
    t = np.broadcast_to(np.asarray(target_mm, float), (len(idx),)) / 1000.0
    for _ in range(int(rounds)):
        Q, N = body_normal(X[idx], body_V, body_F, body_vertex_normals, md)
        c = ((X[idx] - Q) * N).sum(1)
        X[idx] = X[idx] + N * (t - c)[:, None]
    return X


def _frame(up, axis1):
    up = _unit(up)
    a1 = _unit(np.asarray(axis1, float) - up * float(np.dot(axis1, up)))
    return np.stack([a1, np.cross(up, a1), up])               # rows: e1, e2, up


def outline_match(V, F, ref_V, ref_F, up, axis1, z_range_m, step_m=0.005, exclude=None, rounds=8, damp=0.8, cap_m=0.001, per_round_m=0.0007, taper_m=0.02, sharpness=4):
    """Bring the extent of shell (V, F) along +-e1 and +-e2 (horizontal axes of the frame given by `up` and `axis1`) onto the reference shell's extent, for heights in `z_range_m` (distances along `up`, measured from the lowest point of
    the reference), by moving the vertices near each extreme outward or inward along that axis.  Every move is damped, tapers to zero at the ends of the range, and the TOTAL move of a vertex is capped at `cap_m`.
    `exclude(V, F) -> bool per face` (optional) drops faces from the extent measurement (an owned feature judged elsewhere); vertices inside it are not moved either: `exclude_vertices` below.  Equivariant under a rigid motion of
    V, F, ref_V, ref_F together with up and axis1.  Returns V'."""
    R = _frame(up, axis1)
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    P0 = V @ R.T
    Pr = np.asarray(ref_V, float) @ R.T
    zbase = float(Pr[:, 2].min())
    z_lo, z_hi = zbase + float(z_range_m[0]), zbase + float(z_range_m[1])
    zs = np.round(np.arange(z_lo, z_hi + 1e-9, step_m), 6)
    keep_c = np.ones(len(F), bool) if exclude is None else ~np.asarray(exclude(V, F), bool)
    keep_r = np.ones(len(ref_F), bool) if exclude is None else ~np.asarray(exclude(np.asarray(ref_V, float), np.asarray(ref_F, np.int64)), bool)

    def ext(P, Fx):
        e = SIL.slice_extents(P, Fx, zs, x_abs_max=1e9)
        return e

    ref = ext(Pr, np.asarray(ref_F, np.int64)[keep_r])
    cur0 = P0.copy()
    P = P0.copy()
    in_range = (P[:, 2] >= z_lo) & (P[:, 2] <= z_hi)
    tap = np.clip(np.minimum(P[:, 2] - z_lo, z_hi - P[:, 2]) / max(taper_m, 1e-9), 0.0, 1.0)
    tap = tap * tap * (3 - 2 * tap)
    if exclude is not None:
        vmask = np.zeros(len(V), bool)
        vmask[F[np.asarray(exclude(V, F), bool)].reshape(-1)] = True
        tap = np.where(vmask, 0.0, tap)
    for _ in range(int(rounds)):
        cur = ext(P, F[keep_c])
        disp = np.zeros_like(P)
        for ax, (kmin, kmax) in enumerate((("xmin", "xmax"), ("ymin", "ymax"))):
            lo_c, hi_c = np.interp(P[:, 2], zs, np.nan_to_num(cur[kmin])), np.interp(P[:, 2], zs, np.nan_to_num(cur[kmax]))
            e_hi = np.clip(np.nan_to_num(np.interp(P[:, 2], zs, ref[kmax] - cur[kmax])), -per_round_m, per_round_m)
            e_lo = np.clip(np.nan_to_num(np.interp(P[:, 2], zs, ref[kmin] - cur[kmin])), -per_round_m, per_round_m)
            c = 0.5 * (lo_c + hi_c)
            h = np.maximum(0.5 * (hi_c - lo_c), 1e-9)
            w_hi = np.clip((P[:, ax] - c) / h, 0.0, 1.0) ** sharpness
            w_lo = np.clip((c - P[:, ax]) / h, 0.0, 1.0) ** sharpness
            disp[:, ax] = e_hi * w_hi + e_lo * w_lo
        P = P + damp * disp * (tap * in_range)[:, None]
        d = P - cur0
        n = np.linalg.norm(d, axis=1)
        over = n > cap_m
        if over.any():
            P[over] = cur0[over] + d[over] * (cap_m / n[over])[:, None]
    return P @ R + (V - P0 @ R)                                # back to the caller's frame (the part of V outside the frame's span, none for an orthonormal R, is carried unchanged)


def relax_vector_field(V, faces, D, free, length_m, max_iters=400):
    """Relax a per-vertex displacement field `D` over the mesh graph of `faces`: the vertices in `free` become the umbrella average of their neighbours, the others keep their value, for as many rounds as give a smoothing length of `length_m`
    on THIS mesh (rounds = (length / median edge)^2, so the same length means the same thing on a fine and a coarse mesh).  A displacement computed per vertex from a noisy direction field (a normal estimated from a few nearest body points)
    reads as crumpling; relaxing it keeps the broad displacement and removes the vertex-to-vertex noise.  Returns D'."""
    import scipy.sparse as sp
    V = np.asarray(V, float)
    faces = np.asarray(faces, np.int64)
    e = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    h = float(np.median(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)))
    iters = int(min(max_iters, np.ceil((float(length_m) / max(h, 1e-9)) ** 2)))
    n = len(V)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = ((A + A.T) > 0).astype(float).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
    X = np.asarray(D, float).copy()
    free = np.asarray(free, bool)
    for _ in range(iters):
        X = np.where(free[:, None], 0.5 * X + 0.5 * (A @ X) / deg[:, None], X)
    return X


def relax_outliers(V, F, ref_distance_mm, dev_mm=1.0, cap_mm=1.5, ref_cap_mm=2.0, iters=30, lam=0.5, fixed=None):
    """Remove shards from a coarse shell without smoothing the rest.  A vertex is an OUTLIER when it stands off the average of its neighbours by more than `dev_mm` along its own normal, measured against the same offset of its neighbours (a thin spike or notch a few millimetres tall on triangles
    ten millimetres wide); only outliers and their one-ring neighbours are relaxed toward the neighbour average, for `iters` rounds, so a smooth region is byte-identical afterwards.  The total move of any vertex is capped at `cap_mm`, and a vertex
    that would end farther than `ref_cap_mm` from the reference surface (`ref_distance_mm(P)` -> mm, the caller's fidelity reference) is pulled back toward its start until it is not.  `fixed`: vertices that must not move (rims).  Returns (V', info)."""
    import scipy.sparse as sp
    V0 = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    n = len(V0)
    e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = ((A + A.T) > 0).astype(float).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1.0)
    fx = np.zeros(n, bool) if fixed is None else np.asarray(fixed, bool).copy()
    X = V0.copy()
    flagged_ever = np.zeros(n, bool)
    for _ in range(int(iters)):
        tri = X[F]
        fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        vn = np.zeros_like(X)
        for k in range(3):
            np.add.at(vn, F[:, k], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-18)
        avg = (A @ X) / deg[:, None]
        dev = ((X - avg) * vn).sum(1)
        dev = dev - (A @ dev) / deg                                # second difference: the smooth curvature of the surface cancels, a spike or notch does not
        flag = (np.abs(dev) > dev_mm / 1000.0) & ~fx
        if not flag.any():
            break
        flagged_ever |= flag
        act = flag | ((A @ flag.astype(float)) > 0)
        act &= ~fx
        Xn = np.where(act[:, None], X + lam * (avg - X), X)
        d = Xn - V0
        nn = np.linalg.norm(d, axis=1)
        over = nn > cap_mm / 1000.0
        if over.any():
            Xn[over] = V0[over] + d[over] * (cap_mm / 1000.0 / nn[over])[:, None]
        X = Xn
    moved = np.flatnonzero(np.linalg.norm(X - V0, axis=1) > 0)
    if len(moved):
        for _ in range(8):
            dist = ref_distance_mm(X[moved])
            bad = dist > ref_cap_mm
            if not bad.any():
                break
            X[moved[bad]] = 0.5 * (X[moved[bad]] + V0[moved[bad]])
    return X, {"outlier_vertices": int(flagged_ever.sum()), "moved_vertices": int((np.linalg.norm(X - V0, axis=1) > 0).sum()), "max_move_mm": float(np.linalg.norm(X - V0, axis=1).max() * 1000.0)}
