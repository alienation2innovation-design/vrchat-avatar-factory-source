"""v5h I0: resculpt the nose-underside + upper-lip patch to the plates' side profile.  Nothing inside the patch is pinned (the bulb hangs from the nose block's lower edge, so the edge is part of the defect); only the
ring of vertices `margin_m` outside the patch is fixed.  The displacement field d (metres, along y, the muzzle axis) solves the bi-harmonic equation over the patch with d = 0 on the ring and d = target - current on the
midline vertices (a C1 minimal surface between the ring and the midline curve), then a philtrum groove is cut at the plate widths.  Pure functions on (V, F)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg  # noqa: F401


def _adj(F, n):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    return ((a + a.T) > 0).astype(float).tocsr()


def resculpt(V, F, patch_mask, midline_mask, target_y, *, taper=None, margin_m=0.008, smooth_iters=0, groove_depth_m=0.0, groove_halfwidth_fn=None, centre_x=0.0, ring_rows=2):
    """patch_mask: vertices that may move (the patch interior).  midline_mask: subset constrained to y = target_y[i].  The `ring_rows` rings of vertices just outside the patch are fixed (d = 0, zero slope).
    Returns (V2, report)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    n = len(V)
    a = _adj(F, n)
    ring = np.zeros(n, bool)
    fr = patch_mask.copy()
    for _ in range(ring_rows):
        nxt = ((a @ fr.astype(float)) > 0) & ~patch_mask & ~ring
        ring |= nxt
        fr = nxt
    deg = np.asarray(a.sum(axis=1)).ravel()
    L = sp.diags(deg) - a
    Mx = (L @ sp.diags(1.0 / np.maximum(deg, 1)) @ L).tocsr()
    idx = np.flatnonzero(patch_mask | ring)
    d_fix = np.zeros(n)
    fixed = ring.copy()
    mid = midline_mask & patch_mask
    d_fix[mid] = (target_y[mid] - V[mid, 1]) * (1.0 if taper is None else taper[mid])
    fixed |= mid
    f_idx = np.flatnonzero(patch_mask & ~mid)
    c_idx = np.flatnonzero(fixed & (patch_mask | ring))
    A = Mx[f_idx][:, f_idx].tocsc()
    rhs = -(Mx[f_idx][:, c_idx] @ d_fix[c_idx])
    d = d_fix.copy()
    d[f_idx] = sp.linalg.spsolve(A, rhs)
    out = V.copy()
    out[:, 1] += d
    if smooth_iters:                                      # the patch's own vertices relax so the solve leaves no ripple (ring and everything outside stay)
        for _ in range(smooth_iters):
            avg = (a @ out) / np.maximum(deg, 1)[:, None]
            out[patch_mask] = 0.5 * out[patch_mask] + 0.5 * avg[patch_mask]
    ginfo = {}
    if groove_depth_m > 0 and groove_halfwidth_fn is not None:
        hw = groove_halfwidth_fn(out[:, 2])
        w = np.clip(1.0 - ((out[:, 0] - centre_x) / np.maximum(hw, 1e-6)) ** 2, 0.0, 1.0) * patch_mask
        cr = np.cross(out[F[:, 1]] - out[F[:, 0]], out[F[:, 2]] - out[F[:, 0]])
        nn = np.zeros_like(out)
        for k in range(3):
            np.add.at(nn, F[:, k], cr)
        nn /= np.maximum(np.linalg.norm(nn, axis=1), 1e-30)[:, None]
        out -= (groove_depth_m * w)[:, None] * nn
        ginfo = {"groove_vertices": int((w > 0).sum()), "groove_depth_mm": groove_depth_m * 1000}
    moved = np.linalg.norm(out - V, axis=1)
    return out, {"patch_vertices": int(patch_mask.sum()), "ring_vertices": int(ring.sum()), "midline_vertices": int(mid.sum()), "max_move_mm": float(moved.max() * 1000), "ring_max_move_mm": float(moved[ring].max() * 1000) if ring.any() else 0.0, **ginfo}


def membrane_height_mm(V, F, patch_mask, *, ring_rows=3):
    """Positive protrusion above the fitted surface: the surface fitted through the ring just outside the patch (bi-harmonic, ring fixed), height of every patch vertex above it along y, positives only."""
    V = np.asarray(V, float)
    n = len(V)
    a = _adj(F, n)
    ring = np.zeros(n, bool)
    fr = patch_mask.copy()
    for _ in range(ring_rows):
        nxt = ((a @ fr.astype(float)) > 0) & ~patch_mask & ~ring
        ring |= nxt
        fr = nxt
    deg = np.asarray(a.sum(axis=1)).ravel()
    L = sp.diags(deg) - a
    Mx = (L @ sp.diags(1.0 / np.maximum(deg, 1)) @ L).tocsr()
    f_idx = np.flatnonzero(patch_mask)
    c_idx = np.flatnonzero(ring)
    sol = sp.linalg.spsolve(Mx[f_idx][:, f_idx].tocsc(), -(Mx[f_idx][:, c_idx] @ V[c_idx]))
    S = V.copy()
    S[f_idx] = np.asarray(sol).reshape(-1, 3)
    # height along the fitted surface's own normal direction is approximated by the muzzle axis -y (the nose points to -y): positive = proud of the fitted surface toward -y
    h = np.zeros(n)
    h[f_idx] = (S[f_idx, 1] - V[f_idx, 1]) * 1000.0
    return np.maximum(h, 0.0)
