"""supersedes: nothing (first ring-piece writer; the trousers writer is tools/phase/s6t_run.py and stays the lower-body path).

S6 ring pieces: a garment that WRAPS the waist over the body and the trousers (the sash wrap with its knot, hanging drape and gold rope).  The recipe is the trousers recipe (garment-production 2.0.0) with the
waist-ring family only:

  align (piecewise height map, the pack's own proportions are kept horizontally) -> fit BY PROFILE about the waist axis against the body AND the trousers wall (the sash lies over the trousers rim)
  -> tail port -> decimate -> exact fidelity (refit, split worst, rim thinning) -> local clearance (body) and radial clearance (trousers) -> tail rim -> receipt.

The generation is a closed solid; its small floating components (the loose rope ends under 5,000 faces) are dropped and recorded.  Candidate-specific numbers (the height map, the horizontal scale, the clearances)
are parameters of the call, recorded in the receipt, never defaults of the recipe.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from tools.phase import s2_garment_derive as D
from tools.phase import s6_garment_derive as S6
from tools.phase import s6_profile as PR
from tools.phase import s6_refit as RF
from tools.phase import s6_shell as SH
from tools.phase import s6t_run as T

SASH_REG = dict(
    zmap=[(-0.95, 0.60), (-0.05, 0.905), (0.90, 1.015)],        # source z -> body z: the hanging drape (below -0.05), the wrapped band (above)
    s_xy=0.25, band_src_z=(0.05, 0.85), centre_dst=(0.0, 0.011), min_component_faces=5000)
SASH_PARAMS = dict(additive=True, z_lo=0.50, z_drape_hi=0.95, z_band_lo=0.88, z_blend=(0.88, 0.93), z_hi=1.12, clear_m=0.0042, refine_iters=6, fit=dict(z_full=0.93, z_zero=0.89, off_m=0.0035, z_k=0, th_dilate=0, th_smooth=1, corr_smooth=1, h0_m=0.012, h1_m=0.04, eps=0.3, flatten=False), snap=None, snap_eps=0.3, lining=True, lining_z=(0.89, 0.93), lining_over=(0.92, 0.94), lining_over_m=0.0035, lining_reach_m=0.016, refine_max_new=3000, thin_k=0.45, flush=True, flush_clear_m=0.0035, f_min=0.4, f_max=2.2, z_smooth=3, th_dilate=1, th_smooth=2, cuff_m=0.005, z_smooth_cuff=1, th_dilate_cuff=1, th_smooth_cuff=1, cuff_corr_smooth=1)
BAND_FIT_Z = (0.935, 0.945)                                    # the band proper starts above the trousers' rim (top 0.925); below it the sash lies over the trousers wall, not the body
TROUSERS_MIN_MM = 5.0                                         # a face spanning the flap's edge dips below the vertex floor: one millimetre of margin over the 2 mm gate


def register(V, reg):
    zs, zd = zip(*reg["zmap"])
    band = (V[:, 2] > reg["band_src_z"][0]) & (V[:, 2] < reg["band_src_z"][1])
    cx = 0.5 * (V[band, 0].min() + V[band, 0].max())
    cy = 0.5 * (V[band, 1].min() + V[band, 1].max())
    Va = np.stack([(V[:, 0] - cx) * reg["s_xy"] + reg["centre_dst"][0], (V[:, 1] - cy) * reg["s_xy"] + reg["centre_dst"][1], np.interp(V[:, 2], zs, zd)], axis=1)
    return Va, {"centre_src": [float(cx), float(cy)], **{k: reg[k] for k in ("zmap", "s_xy", "centre_dst")}}


PANEL_REG = dict(z_top=0.965, height_m=0.32, centre_xy=(0.065, -0.165), min_component_faces=2000)


def register_hang(V, reg):
    """A flat hanging piece (the front banner): uniform scale to `height_m`, top edge at `z_top`, centred on `centre_xy`.  The shell-aware fit then moves it off the trousers, the sash and the body."""
    s = reg["height_m"] / (V[:, 2].max() - V[:, 2].min())
    cx, cy = 0.5 * (V[:, 0].min() + V[:, 0].max()), 0.5 * (V[:, 1].min() + V[:, 1].max())
    Va = np.stack([(V[:, 0] - cx) * s + reg["centre_xy"][0], (V[:, 1] - cy) * s + reg["centre_xy"][1], (V[:, 2] - V[:, 2].max()) * s + reg["z_top"]], axis=1)
    return Va, {"scale": float(s), "centre_src": [float(cx), float(cy)], **{k: reg[k] for k in ("z_top", "height_m", "centre_xy")}}


def trousers_clearance_repair(V, F, TV, TF, min_mm, rounds=30):
    """The sash lies OVER the trousers.  A vertex within `min_mm` of the trousers wall, or inside the trousers' own ring at its height, is moved radially outward about the waist axis."""
    from tools.phase import surface_distance as SD
    md = SD.MeshDistance(TV, TF)
    X = V.copy()
    ax = np.array([0.0, 0.011])
    hist = []
    zsel = X[:, 2] < TV[:, 2].max() + 0.02
    for _ in range(rounds):
        d = md.distance(X) * 1000.0
        # radial test: is the vertex inside the trousers' ring at its height and sector (it then sits UNDER the wall)?
        low = np.flatnonzero((d < min_mm) & zsel)
        hist.append(int(len(low)))
        if not len(low):
            break
        r = X[low, :2] - ax
        n = np.linalg.norm(r, axis=1)
        X[low, :2] = ax + r * ((n + (min_mm - d[low] + 0.2) / 1000.0) / np.maximum(n, 1e-9))[:, None]
    return X, hist


def _closest_point_tri(P, A, B, C):
    """Closest points on triangles (Ericson, Real-Time Collision Detection 5.1.5), vectorised."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = P - B
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = P - C
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    out = np.empty_like(P)
    done = np.zeros(len(P), bool)

    def put(mask, Q):
        m = mask & ~done
        out[m] = Q[m]
        done[m] = True
    put((d1 <= 0) & (d2 <= 0), A)
    put((d3 >= 0) & (d4 <= d3), B)
    put((d6 >= 0) & (d5 <= d6), C)
    t = d1 / np.where(np.abs(d1 - d3) < 1e-30, 1e-30, d1 - d3)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), A + ab * t[:, None])
    t = d2 / np.where(np.abs(d2 - d6) < 1e-30, 1e-30, d2 - d6)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), A + ac * t[:, None])
    t = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < 1e-30, 1e-30, (d4 - d3) + (d5 - d6))
    put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), B + (C - B) * t[:, None])
    den = np.where(np.abs(va + vb + vc) < 1e-30, 1e-30, va + vb + vc)
    v, w = vb / den, vc / den
    put(np.ones(len(P), bool), A + ab * v[:, None] + ac * w[:, None])
    return out


class ShellSigned:
    """Signed distance to an OPEN, consistently wound shell (the fitted trousers): positive on the side its face normals point to.  The nearest sample names a face; the exact closest point is the best of that face
    and every face sharing one of its vertices."""

    def __init__(self, V, F, per_face=4, body=None):
        """`body=(BV, BF)`: decide in/out by the BODY (a point is outside the shell when it is farther from the body than the shell's nearest point is) instead of by the nearest face's winding, which flips at
        inner-thigh and flattened-lobe faces and made a drape hanging well outside the wall read as 100 mm inside it.  The push direction is then away from the body."""
        from tools.phase import surface_distance as SD
        self.body = None
        if body is not None:
            self.body = SD.MeshDistance(body[0], body[1], per_face=4)
            self.bpts = self.body.S
        self.md = SD.MeshDistance(V, F, per_face=per_face)
        self.V, self.F = self.md.V, self.md.F
        n = np.cross(self.V[self.F[:, 1]] - self.V[self.F[:, 0]], self.V[self.F[:, 2]] - self.V[self.F[:, 0]])
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)

    def query(self, P):
        md = self.md
        _, i = md.tree.query(P)
        f0 = md.owner[i]
        cand = [f0]
        for k in range(3):
            vs = self.F[f0, k]
            cnt = md.vf_start[vs + 1] - md.vf_start[vs]
            for j in range(int(cnt.max())):
                cand.append(np.where(cnt > j, md.vf_face[np.minimum(md.vf_start[vs] + j, len(md.vf_face) - 1)], f0))
        best = np.full(len(P), np.inf)
        bq = np.zeros_like(P)
        bf = np.zeros(len(P), np.int64)
        for f in cand:
            tri = self.V[self.F[f]]
            q = _closest_point_tri(P, tri[:, 0], tri[:, 1], tri[:, 2])
            d = np.linalg.norm(P - q, axis=1)
            d = np.where(np.isfinite(d), d, np.inf)                      # a degenerate triangle yields NaN: it simply loses
            up = d < best
            best = np.where(up, d, best)
            bq[up], bf[up] = q[up], f[up]
        if self.body is not None:
            dbP, dbQ = self.body.distance(P), self.body.distance(bq)
            sign = np.sign(dbP - dbQ)
            sign[sign == 0] = 1.0
            away = P - self.bpts[self.body.tree.query(P)[1]]
            nb = away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-12)
            sd = best * sign
            sd[~np.isfinite(sd)] = 10.0
            return sd, nb
        sign = np.sign(np.einsum("ij,ij->i", P - bq, self.n[bf]))
        sign[sign == 0] = 1.0
        sd = best * sign
        sd[~np.isfinite(sd)] = 10.0                                      # no usable triangle found: treat as far outside
        return sd, np.nan_to_num(self.n[bf])


def lay_over_shell(P, sh, clear_m, cell_m=0.03, radius_m=0.08):
    """Lay a layered hanging piece over a shell as ONE unit: the offset a location needs is read from the INNERMOST layer there (the vertex lowest behind the wall), dilated and smoothed over the wall, and every layer
    at that location moves outward by it along the wall normal.  Layers keep their order and spacing, so the piece is displaced like cloth, not torn by pushing only its inner layer.  Returns (P', info)."""
    sd, n = sh.query(P)
    q = P - sd[:, None] * n                                            # the point of the wall under each vertex
    lo = q.min(0) - cell_m
    ij = np.floor((q - lo) / cell_m).astype(np.int64)
    dims = ij.max(0) + 2
    key = (ij[:, 0] * dims[1] + ij[:, 1]) * dims[2] + ij[:, 2]
    uk, inv = np.unique(key, return_inverse=True)
    inner = np.full(len(uk), np.inf)
    np.minimum.at(inner, inv, sd)
    ncell = np.zeros((len(uk), 3))
    np.add.at(ncell, inv, n)
    ncell /= np.maximum(np.linalg.norm(ncell, axis=1, keepdims=True), 1e-12)
    cen = np.zeros((len(uk), 3))
    np.add.at(cen, inv, q)
    cen /= np.bincount(inv, minlength=len(uk))[:, None]
    need = np.maximum(0.0, clear_m - inner)
    from scipy.spatial import cKDTree as KD
    t = KD(cen)
    nb = t.query_ball_point(cen, radius_m)
    dil = np.array([need[i].max() for i in nb])                          # dilate: never below the requirement of a neighbour
    Dc = dil[:, None] * ncell                                            # one displacement VECTOR per cell
    # every vertex takes a smooth blend of the nearby cell vectors (a piecewise-constant field shears the sheet into plates where the cells meet)
    kk = min(10, len(uk))
    dist, idx = t.query(q, k=kk)
    h = 0.6 * radius_m
    w = np.exp(-(dist / h) ** 2) + 1e-12
    Dv = (Dc[idx] * w[..., None]).sum(1) / w.sum(1)[:, None]
    # the blend can fall short of a cell's own requirement between cells: scale up so each vertex's NORMAL component still meets its need
    nv = n
    got = (Dv * nv).sum(1)
    req = np.maximum(0.0, clear_m - sd)
    short = got < req
    Dv[short] += (req[short] - got[short])[:, None] * nv[short]
    off = np.linalg.norm(Dv, axis=1)
    P2 = P + Dv
    return P2, {"cells": int(len(uk)), "need_mm_p50": float(np.percentile(need * 1000, 50)), "need_mm_max": float(need.max() * 1000), "offset_mm_max": float(off.max() * 1000), "inside_before": float((sd < 0).mean())}


def rigid_place(P, sh, clear_m, n_pts=6000, seed=2):
    """Place a hanging piece on a shell with the fewest degrees of freedom: a horizontal translation (tx, ty) and a uniform scale about the piece's top-centre, chosen to minimise the penetration of the piece into the shell
    plus its mean stand-off beyond a hand's width.  A rigid placement cannot distort the piece; what it cannot clear is left to the per-height slide (lay_over_shell_z)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(P), min(n_pts, len(P)), replace=False)
    Q = P[pick]
    top = np.array([Q[:, 0].mean(), Q[:, 1].mean(), Q[:, 2].max()])

    def place(x, Z):
        return top + (Z - top) * x[2] + np.array([x[0], x[1], 0.0])

    def cost(x):
        sd, _ = sh.query(place(x, Q))
        pen = np.maximum(0.0, clear_m - sd)
        stand = np.maximum(0.0, np.median(sd) - 0.03)
        return float((pen ** 2).mean() * 1e4 + stand ** 2 * 1e3)
    best = None
    for x0 in ([0, 0, 1.0], [-0.03, -0.06, 1.0], [-0.06, -0.10, 1.05]):
        r = minimize(cost, x0, method="Nelder-Mead", options={"xatol": 5e-4, "fatol": 1e-6, "maxiter": 60})
        if best is None or r.fun < best.fun:
            best = r
    x = best.x
    return place(x, P), {"tx": float(x[0]), "ty": float(x[1]), "scale": float(x[2]), "cost": float(best.fun), "evals": int(best.nfev)}


def lay_over_shell_z(P, sh, clear_m, bin_m=0.01, smooth_m=0.03, reach_m=0.16, step_m=0.004, sample=80000, pct=95.0, z_max_m=None):
    """Lay a hanging piece over a shell by a rigid slide per height: all of the piece at one height moves together along ONE horizontal direction (the mean outward wall normal under the piece's violators), by the
    distance its innermost layer needs to clear the wall there, smoothed over height.  Within a height the piece keeps its own shape exactly (no shear, no tearing); between heights it bends like a hanging sheet.
    The distance is found by marching each vertex along the direction until it is `clear_m` outside the wall for good (no feedback, so it cannot run away).  Returns (P', info)."""
    sd0, n0 = sh.query(P)
    viol = sd0 < clear_m
    u = n0[viol].mean(0) if viol.any() else n0.mean(0)
    u[2] = 0.0
    u /= max(np.linalg.norm(u), 1e-9)
    z0 = P[:, 2].min()
    nb = int(np.ceil((P[:, 2].max() - z0) / bin_m)) + 1
    zi = np.minimum(((P[:, 2] - z0) / bin_m).astype(int), nb - 1)
    rng = np.random.default_rng(5)
    pick = np.arange(len(P)) if len(P) <= sample else rng.choice(len(P), sample, replace=False)
    ts = np.arange(0.0, reach_m + 1e-9, step_m)
    last_bad = np.full(len(pick), -1)
    for k, t in enumerate(ts):
        sd, _ = sh.query(P[pick] + t * u[None, :])
        last_bad[sd < clear_m] = k                                    # the LAST marching step still inside the clearance band
    t_need = np.where(last_bad >= 0, ts[np.minimum(last_bad + 1, len(ts) - 1)], 0.0)
    if z_max_m is not None:
        t_need = np.where(P[pick][:, 2] > z_max_m, 0.0, t_need)           # above the shell's top edge there is no wall to clear
    bin_need = np.zeros(nb)
    for b_ in range(nb):                                              # the 95th percentile per height: a few vertices that no slide can free (buried behind the crotch seam) must not drive the whole height out to the reach
        m_ = zi[pick] == b_
        if m_.any():
            bin_need[b_] = np.percentile(t_need[m_], pct)
    k = max(1, int(round(smooth_m / bin_m)))
    dil = np.array([bin_need[max(0, i - k): i + k + 1].max() for i in range(nb)])
    d = np.array([dil[max(0, i - k): i + k + 1].mean() for i in range(nb)])
    d = np.maximum(d, bin_need)
    X = P + d[zi][:, None] * u[None, :]
    sd_f, _ = sh.query(X[pick])
    return X, {"bins": int(nb), "direction": [float(u[0]), float(u[1])], "offset_mm_max": float(d.max() * 1000), "offset_mm_p50": float(np.median(d) * 1000), "min_clearance_mm_after": float(sd_f.min() * 1000),
               "share_still_under_clear": float((sd_f < clear_m - 1e-4).mean())}


def thin_stack(P, sh, k, bin_m=0.01, inner_pct=5.0):
    """Thin a stack of layered pleats lying on a wall: at each height the innermost layer stays where it is and every layer above it is brought toward it, its height above the innermost layer multiplied by `k` (0 < k <= 1),
    along the wall normal.  A sheet of five stacked folds becomes a sheet of fewer, closer ones with the same plan shape and topology.  Returns (P', info)."""
    sd, n = sh.query(P)
    z0 = P[:, 2].min()
    nb = int(np.ceil((P[:, 2].max() - z0) / bin_m)) + 1
    zi = np.minimum(((P[:, 2] - z0) / bin_m).astype(int), nb - 1)
    inner = np.full(nb, np.nan)
    for b_ in range(nb):
        m_ = zi == b_
        if m_.sum() >= 20:
            inner[b_] = np.percentile(sd[m_], inner_pct)
    ok = np.isfinite(inner)
    if not ok.any():
        return P.copy(), {"thinned": False}
    inner = np.interp(np.arange(nb), np.arange(nb)[ok], inner[ok])
    above = np.maximum(sd - inner[zi], 0.0)
    X = P - ((1.0 - k) * above)[:, None] * n
    return X, {"thinned": True, "k": float(k), "stack_mm_p50_before": float(np.median(above) * 1000), "stack_mm_p95_before": float(np.percentile(above, 95) * 1000), "stack_mm_p95_after": float(np.percentile(above * k, 95) * 1000)}


def lay_over_shell_xz(P, sh, clear_m, cell_m=0.02, reach_m=0.16, step_m=0.004, pct=100.0, rounds=5, z_max_m=None, sample=60000):
    """Lay a stiff hanging panel over a shell so it follows the wall FLUSH instead of standing off it: one horizontal direction for the whole panel, a displacement along it that is a SMOOTH FIELD over the panel's own
    (x, z) cells (bilinear between cell centres), so it bends over a groove like cloth instead of riding the highest point of its row.  Marched without feedback (on a sample of the vertices); repeated until clear."""
    from scipy.ndimage import map_coordinates, uniform_filter
    X = P.copy()
    sd0, n0 = sh.query(P[:: max(1, len(P) // sample)])
    viol = sd0 < clear_m
    u = n0[viol].mean(0) if viol.any() else n0.mean(0)
    u[2] = 0.0
    u /= max(np.linalg.norm(u), 1e-9)
    ax = np.array([-u[1], u[0], 0.0])                                    # the panel's width axis (horizontal, across the push direction)
    tot = np.zeros(len(P))
    ts = np.arange(0.0, reach_m + 1e-9, step_m)
    rng = np.random.default_rng(6)
    for _ in range(rounds):
        pick = np.arange(len(P)) if len(P) <= sample else rng.choice(len(P), sample, replace=False)          # a fresh sample each round: what one round misses the next sees
        q = X @ ax
        x0, z0 = q.min(), X[:, 2].min()
        nx, nz = int(np.ceil((q.max() - x0) / cell_m)) + 1, int(np.ceil((X[:, 2].max() - z0) / cell_m)) + 1
        qp, zp = q[pick], X[pick][:, 2]
        ix, iz = np.minimum(((qp - x0) / cell_m).astype(int), nx - 1), np.minimum(((zp - z0) / cell_m).astype(int), nz - 1)
        last_bad = np.full(len(pick), -1)
        for k, t in enumerate(ts):
            d, _ = sh.query(X[pick] + t * u[None, :])
            last_bad[d < clear_m] = k
        need = np.where(last_bad >= 0, ts[np.minimum(last_bad + 1, len(ts) - 1)], 0.0)
        if z_max_m is not None:
            need = np.where(zp > z_max_m, 0.0, need)
        if need.max() < 1e-6:
            break
        H = np.zeros((nx, nz))
        cellid = ix * nz + iz
        order = np.argsort(cellid)
        cs, ne = cellid[order], need[order]
        for c in np.unique(cs):
            lo, hi = np.searchsorted(cs, c), np.searchsorted(cs, c, side="right")
            H[c // nz, c % nz] = np.percentile(ne[lo:hi], pct)
        Hd = np.maximum.reduce([H, np.roll(H, 1, 0), np.roll(H, -1, 0), np.roll(H, 1, 1), np.roll(H, -1, 1)])      # dilate one cell, then smooth: a smooth field that is not below the need anywhere
        Hs = np.maximum(uniform_filter(Hd, size=3, mode="nearest"), H)
        dv = map_coordinates(Hs, [(q - x0) / cell_m, (X[:, 2] - z0) / cell_m], order=1, mode="nearest")
        X = X + dv[:, None] * u[None, :]
        tot += dv
    pick = np.arange(len(P)) if len(P) <= sample else rng.choice(len(P), sample, replace=False)
    d, _ = sh.query(X[pick])
    return X, {"cells_m": cell_m, "direction": [float(u[0]), float(u[1])], "offset_mm_max": float(tot.max() * 1000), "offset_mm_p50": float(np.median(tot) * 1000), "min_clearance_mm_after": float(d.min() * 1000),
               "share_still_under_clear": float((d < clear_m - 1e-4).mean())}

def shell_clearance_fit(V, F, TV, TF, min_mm, rounds=60, smooth_rounds=30, max_move_m=0.04, body=None, z_max_m=None):
    """Lay the piece OVER a shell (the trousers): every vertex ends at least `min_mm` outside the shell's outward side.  The push is along the shell normal and is diffused over the piece's own mesh, so the cloth
    moves as a sheet instead of tearing.  Returns (V', required push mm before smoothing, history)."""
    from tools.phase import s2_garment_derive as D
    sh = ShellSigned(TV, TF, body=body)
    A = D.vertex_adjacency(F, len(V))
    deg = np.asarray(A.sum(1)).ravel()
    X = V.copy()
    Dsp = np.zeros_like(V)
    need0 = None
    hist = []
    for _ in range(rounds):
        sd, n = sh.query(X)
        sd = sd * 1000.0
        if z_max_m is not None:
            sd = np.where(X[:, 2] > z_max_m, 1e3, sd)                      # above the shell's top edge there is no wall to clear (the band lies over the body there)
        need = np.minimum(np.maximum(0.0, min_mm - sd), min_mm + 25.0)      # never ask for more than a floor plus 25 mm in one round (a bad sign must not fling a vertex across the model)
        if need0 is None:
            need0 = need.copy()
        hist.append(int((need > 0.05).sum()))
        if need.max() < 0.05:
            break
        push = need[:, None] / 1000.0 * n
        S = push.copy()
        for _ in range(smooth_rounds):
            S = 0.5 * S + 0.5 * (A @ S) / np.maximum(deg, 1)[:, None]
        S = np.where((need > 0)[:, None], push, S)                   # a violator moves at least its own push; the rest follow smoothly
        X = X + S
        dX = X - V
        nrm = np.linalg.norm(dX, axis=1)
        over = nrm > max_move_m
        if over.any():
            X[over] = V[over] + dX[over] * (max_move_m / nrm[over])[:, None]      # total travel cap: the piece is laid over the wall, not thrown across the model
    return X, need0, hist


def run_ring(piece, out, glb, budget, body_npz, trousers_npz, reg=None, params=None, mode="ring", over=()):
    from tools.phase import writer_gate
    from tools.phase import y4_garments as GAR
    from tools.phase import budget_ledger as BL
    BL.require_allocation(piece, budget)                          # AC-1: no allocation, no triangles
    reg = reg or (SASH_REG if mode == "ring" else PANEL_REG)
    params = {**T.PROFILE_PARAMS, **(params or SASH_PARAMS)}
    src_sha = S6.sha256_file(glb)
    writer_gate.begin("tools/phase/s6_ring.py", region="garments-lower", candidate=str(out), derivation={"kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": src_sha})
    EXP = 1 if mode == "ring" else 0                              # the sash has the tail port; the banner is a closed solid
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    V, F, UV, tex = S6.load_generation(glb)
    bd = np.load(body_npz)
    BV, BF = bd["V"].astype(np.float64), bd["F"]
    tr = np.load(trousers_npz)
    TV, TF = tr["V"].astype(np.float64), tr["F"]
    parts = T.body_parts()
    Va, regrec = register(V, reg) if mode == "ring" else register_hang(V, reg)
    W, inv, G = T.weld_map(Va, F)
    lab = D.components(G, len(W))
    cnt = np.bincount(lab)
    keep = (cnt[lab[G[:, 0]]] >= reg["min_component_faces"])
    regrec["components_dropped_faces"] = int((~keep).sum())
    if mode == "ring":
        # 1. profile about the waist axis against the body (the tail root excluded: its bulge is removed by the port) and the trousers wall
        tp0 = SH.tail_profile(BV, parts["tail"])
        root_mask = np.zeros(len(BV), bool)
        for z, x, y, rad in tp0:
            m_ = (np.abs(BV[:, 2] - z) < 0.06) & (np.hypot(BV[:, 0] - x, BV[:, 1] - y) < rad + T.ROOT_MARGIN_M)
            root_mask |= m_ & (BV[:, 2] > 0.80)
        mir = np.array([-1.0, 1.0, 1.0])
        used0 = np.unique(G[keep].reshape(-1))
        Wu = W[used0]

        def family(z0, z1, extra, side=None):
            sel = (BV[:, 2] > z0 - 0.02) & (BV[:, 2] < z1 + 0.02) & ~root_mask & (np.abs(BV[:, 0]) < 0.30)
            Bb = BV[sel]
            Tb = TV[(TV[:, 2] > z0 - 0.02) & (TV[:, 2] < z1 + 0.02)]
            if side is None:
                B = np.vstack([Bb, Bb * mir, Tb])
                gsel = np.ones(len(Wu), bool)
            else:                                                # one side of the body (the hanging drape lies over the left leg): its own ring about that leg, built from that leg's body and trousers wall only
                B = np.vstack([Bb[Bb[:, 0] * side > 0.003], Bb[Bb[:, 0] * side < -0.003] * mir, Tb[Tb[:, 0] * side > 0.003]])
                gsel = Wu[:, 0] * side > 0.02
            prm = {**params, **extra}
            m = PR.ring_model(Wu[gsel & (Wu[:, 2] >= z0) & (Wu[:, 2] < z1)], B, z0, z1, prm, 0.0)
            Wc = W.copy()
            Wc[:, 2] = np.clip(W[:, 2], z0, z1 - 1e-6)
            out_ = PR._lookup(m, Wc)
            out_[:, 2] = W[:, 2]
            if side is not None:
                w = np.clip((W[:, 0] * side + 0.02) / 0.04, 0.0, 1.0)        # blend over 40 mm at the midline, as the trousers' leg families do
                out_ = w[:, None] * out_ + (1 - w)[:, None] * W
            return out_, m
        # the band is a ring over the body and the trousers rim; the hanging drape lies over the LEFT leg's trousers wall: its own leg-ring family (all layers move together by the same smooth offset), blended into the band across the hem
        zb0, zb1 = params["z_blend"]
        band, mband = family(params["z_band_lo"], params["z_hi"], {"fit": params["fit"]} if params.get("fit") else {})
        dm = (W[:, 2] < zb1 + 0.02) & (W[:, 0] < 0.03) & np.isin(np.arange(len(W)), used0)
        drape = W.copy()
        sh_t = ShellSigned(TV, TF, body=(BV, BF))
        placed, plc = rigid_place(W[dm], sh_t, params.get("drape_clear_m", 0.012))
        drape[dm], lay = lay_over_shell_z(placed, sh_t, params.get("drape_clear_m", 0.012), reach_m=0.04, step_m=0.004, pct=95.0)
        lay["rigid_place"] = plc
        if params.get("thin_k"):                                    # the generation's pleat stack is heavier than the sheet's single tail: thin it toward the innermost layer at each height
            drape[dm], thin = thin_stack(drape[dm], sh_t, params["thin_k"])
            lay["thin_stack"] = thin
        print("drape laid over the trousers wall:", lay, flush=True)
        mdrape = None
        s_ = np.clip((W[:, 2] - zb0) / max(zb1 - zb0, 1e-6), 0.0, 1.0)
        s_ = s_ * s_ * (3 - 2 * s_)
        Ws = (1 - s_)[:, None] * drape + s_[:, None] * band
        if params.get("fit"):                                        # hybrid fit law: the wrapped band is a 4-8 mm offset band over the body; the radial ring model cannot see where the body is not round about the axis, so a local safeguard pushes
            from tools.phase import s6_hybrid as HY                  # those vertices out to the offset and snaps a wall that stands proud of it (the knot and the tails, standing higher, keep their height)
            Ws, enf = HY.enforce_standoff(Ws, BV, BF, params["fit"]["off_m"], params["fit"]["z_full"], params["fit"]["z_zero"], snap=params.get("snap"), eps=params.get("snap_eps", 0.0))
            regrec["hybrid_band"] = {"fit": params["fit"], "snap": params.get("snap"), **enf}
            print("hybrid band safeguard:", enf, flush=True)
            if params.get("lining"):                                  # the closed solid's lining (faces that look at the body) goes to the offset; the outer wall, the knot and the tails stay
                tl0 = BV[parts["tail"]]
                lo_, hi_ = params["lining_over"]                       # (z where the trousers' rim ends, z where the band is on the body alone): over the rim the lining keeps the trousers' offset plus the 5 mm layer clearance
                Ws, lin = HY.collapse_lining(Ws, G, BV, BF, lambda z: params["fit"]["off_m"] + (params["lining_over_m"] - params["fit"]["off_m"]) * (1.0 - np.clip((z - lo_) / (hi_ - lo_), 0.0, 1.0) ** 2 * (3 - 2 * np.clip((z - lo_) / (hi_ - lo_), 0.0, 1.0))), params["lining_z"][1], params["lining_z"][0], reach_m=params.get("lining_reach_m", 0.016), skip_xy=tl0[tl0[:, 2] > tl0[:, 2].max() - 0.03].mean(0)[:2], skip_r=0.12)
                regrec["hybrid_band"]["lining"] = lin
                print("hybrid band lining:", lin, flush=True)
        model = mband
        Vs = Ws[inv]
    else:                                                        # a stiff hanging piece (the banner): one slide per height per obstacle (trousers, then the sash), smoothed over 50 mm of height: the banner bends like hanging cloth, each height stays rigid, nothing tears
        Ws, model, slide = W.copy(), None, []
        for OV, OF in [(TV, TF)] + [tuple(o) for o in over]:
            if params.get("flush"):                                  # hybrid fit law: the banner follows the wall flush (a smooth displacement field over its own cells), it does not ride the highest point of its row
                Ws, inf_ = lay_over_shell_xz(Ws, ShellSigned(OV, OF, body=(BV, BF)), params.get("flush_clear_m", 0.0035), z_max_m=float(OV[:, 2].max()) + 0.01 if OV is TV else None)
            else:
                Ws, inf_ = lay_over_shell_z(Ws, ShellSigned(OV, OF, body=(BV, BF)), 0.008, bin_m=0.01, smooth_m=0.06, reach_m=0.16, step_m=0.004, pct=98.0, z_max_m=float(OV[:, 2].max()) + 0.01 if OV is TV else None)
            slide.append(inf_)
        regrec["rigid_slides"] = slide
        Vs = Ws[inv]
    # 2. the tail port (same rule as the trousers): faces round the tail axis, and the root bulge the wall cannot clear
    if mode == "ring":
        tp = SH.tail_profile(BV, parts["tail"])
        C = Ws[G].mean(1)
        d_port = np.full(len(G), np.inf)
        for z, x, y, rad in tp:
            m = np.abs(C[:, 2] - z) < 0.006
            if m.any():
                d_port[m] = np.minimum(d_port[m], np.linalg.norm(C[m, :2] - np.array([x, y]), axis=1) - (rad + 0.003))
        port = d_port < 0
        ci_ = D.ColumnInside(BV, BF)
        tree_ = cKDTree(D.surface_samples(BV, BF, per_face=4))
        near = np.zeros(len(G), bool)
        for z, x, y, rad in tp:
            near |= (np.abs(C[:, 2] - z) < 0.006) & (np.linalg.norm(C[:, :2] - np.array([x, y]), axis=1) < T.PROFILE_PARAMS.get("root_r", 0.10))
        near &= (C[:, 2] > 0.80) & (C[:, 2] < 0.97) & keep
        ni = np.flatnonzero(near)
        root = np.zeros(len(G), bool)
        root[ni] = ci_.inside(C[ni]) | (tree_.query(C[ni])[0] * 1000.0 < (2.4 if params.get("fit") else 6.0))      # a hugging band is inside 6 mm everywhere: only the faces on the root bulge join the port
        port |= root
    else:
        port = np.zeros(len(G), bool)
    keep &= ~port
    keep = SH.prune_peninsulas(G, keep) if SH.boundary_edges(G[keep])[0].size else keep
    Fh = G[keep]
    Fh, filled = SH.fill_small_holes(Fh, 40)
    print("opened: tail port faces %d; kept %d of %d faces  %.0fs" % (int(port.sum()), len(Fh), len(G), time.time() - t0), flush=True)
    np.savez(out / (piece + ".source.npz"), V=Vs.astype(np.float32), F=F[keep].astype(np.int32), UV=UV.astype(np.float32))
    tex.convert("RGB").save(out / (piece + "_source_albedo.png"))
    if params.get("stop_after_source"):                           # a tuning aid: the fitted source shell only (no retopology, no receipt)
        return {"stopped": "source"}
    used, inv2 = np.unique(Fh.reshape(-1), return_inverse=True)
    hV, hF = Ws[used], inv2.reshape(-1, 3)
    # 3. retopologise, exact fidelity (same chain as the trousers)
    loV, loF = D.decimate(hV, hF, budget)
    src_pts = D.surface_samples(hV, hF, per_face=6)
    loV = src_pts[cKDTree(src_pts).query(loV)[1]]
    loV, loF, topo = SH.clean_topology(loV, loF, hole_edges=12)
    for _ in range(3):
        if SH.census(loF, expected=EXP)["nonmanifold_edges"] == 0:
            break
        loV, loF, _t = SH.clean_topology(loV, loF, hole_edges=12)
    from tools.phase import surface_distance as SD
    md_hi = SD.MeshDistance(hV, hF, per_face=6)

    def fixed_rims(Vx, Fx):
        f = np.zeros(len(Vx), bool)
        for lp in SH.boundary_loops(Fx):
            f[lp] = True
        return f
    loV, refit1 = RF.refit(loV, loF, hV, hF, fixed=fixed_rims(loV, loF), rounds=8, snap=(md_hi.tree, md_hi.S))
    loV, loF, n_split = RF.split_worst(loV, loF, md_hi, md_hi.tree, md_hi.S, thresh_mm=T.SPLIT_MM, rounds=6, max_new=1500)
    for _ in range(4):
        loV, loF, _t = SH.clean_topology(loV, loF, hole_edges=12)
        if SH.census(loF, expected=EXP)["nonmanifold_edges"] == 0:
            break
    loV, loF, n_rim = RF.coarsen_rims(loV, loF)
    loF, n_flips = RF.flip_slivers(loV, loF)
    loV = RF.relax_slivers(loV, loF, fixed_rims(loV, loF), (md_hi.tree, md_hi.S))
    loF, n_flips2 = RF.flip_slivers(loV, loF)
    for _ in range(4):
        if SH.census(loF, expected=EXP)["nonmanifold_edges"] == 0:
            break
        loV, loF, _t = SH.clean_topology(loV, loF, hole_edges=12)
    loV, refit2 = RF.refit(loV, loF, hV, hF, fixed=fixed_rims(loV, loF), rounds=6, snap=(md_hi.tree, md_hi.S))
    loV, loF, n_ref, ref_hist = RF.refine_worst(loV, loF, md_hi, md_hi.tree, md_hi.S, limit_mm=3.6, fixed=fixed_rims(loV, loF), max_new=params.get("refine_max_new", 600))
    n_split += n_ref
    print("refine_worst: +%d vertices, max history %s" % (n_ref, [round(x, 2) for x in ref_hist]), flush=True)
    loV, loF, n_col = RF.collapse_small_loops(loV, loF, 4)                                           # a 3-4 vertex pinhole collapses to a point (a fan could make a non-manifold edge)
    loF, filled_end = SH.fill_small_holes(loF, 12)                                                   # a pinhole the decimation leaves (4 edges at the band's front-left) is closed; the tail port (20+ edges) stays
    for _ in range(3):                                                                                  # the fill or a collapse can leave one non-manifold edge: remove its extra faces until the WELDED census is clean
        W_, inv_, G_ = T.weld_map(loV, loF)
        if SH.census(G_, expected=EXP)["nonmanifold_edges"] == 0 and SH.census(loF, expected=EXP)["nonmanifold_edges"] == 0:
            break
        loV, loF, _t = SH.clean_topology(loV, loF, hole_edges=12)
    loV, n_sep = RF.separate_coincident(loV)
    if n_sep:
        print("coincident vertices separated:", n_sep, flush=True)
    for _ in range(4):                                                                                  # a fold or a pinhole the index-space clean-up cannot see in the WELDED mesh: remove it, no hole fill
        W_, _i_, G_ = T.weld_map(loV, loF)
        c_ = SH.census(G_, expected=EXP)
        if c_["nonmanifold_edges"] == 0 and not c_["pinholes"] and SH.census(loF, expected=EXP)["nonmanifold_edges"] == 0:
            break
        loV, loF, _rm = SH.drop_nonmanifold(W_, G_)
        loF, _fl = SH.fill_small_holes(loF, 12)                                                         # the removal leaves a hole: close what is small (the tail port, 20+ edges, stays), then collapse what is left of it
        loV, loF, _nc = RF.collapse_small_loops(loV, loF, 4)
        used_, inv_ = np.unique(loF.reshape(-1), return_inverse=True)
        loV, loF = loV[used_], inv_.reshape(-1, 3).astype(np.int32)
    cen0 = SH.census(loF, expected=EXP)
    corr, _P, _d = RF.fidelity(loV, loF, md_hi)
    corr.update({"tolerance_mm": S6.FIDELITY["p95_mm"], "max_tolerance_mm": S6.FIDELITY["max_mm"], "splits": int(n_split), "rim_collapses": int(n_rim), "sliver_flips": [int(n_flips), int(n_flips2)], "refit": {"first": refit1, "second": refit2}})
    corr["pass"] = bool(corr["p95_mm"] <= S6.FIDELITY["p95_mm"] and corr["max_mm"] <= S6.FIDELITY["max_mm"])
    print("fidelity", {k: round(v, 2) if isinstance(v, float) else v for k, v in corr.items() if k not in ("refit",)}, flush=True)
    np.savez(out / (piece + ".prefit.npz"), V=loV.astype(np.float32), F=loF.astype(np.int32))
    # 4. local clearance: body (signed, exact) then trousers (radial), then the tail rim
    from tools.phase import displacement as DP
    led = DP.Ledger(loV)                                                  # AC-2.4: every stage's applied displacement counts, from the PREFIT bytes to the delivered ones
    thist = []
    for OV, OF in ([(TV, TF)] + [tuple(o) for o in over] if mode == "ring" else []):      # over the trousers (the sash's drape lies on their wall); the stiff banner was slid rigidly above, before the retopology
        loV, t_need, h_ = shell_clearance_fit(loV, loF, OV, OF, TROUSERS_MIN_MM, body=(BV, BF), z_max_m=float(OV[:, 2].max()) + 0.01)
        thist.append(h_)
        led.step("shell_clearance_fit", loV)
    if mode == "ring" and params.get("fit"):                          # hybrid fit law, the wrapped band proper (above the trousers' rim): the retopology leaves the wall up to 15 mm proud in places; bring it to its offset (the tail disc keeps its own rim rule)
        from tools.phase import s6_hybrid as HY
        tl_ = BV[parts["tail"]]
        root_xy = tl_[tl_[:, 2] > tl_[:, 2].max() - 0.03].mean(0)[:2]
        loV, enf_end = HY.enforce_standoff(loV, BV, BF, params["fit"]["off_m"], BAND_FIT_Z[1], BAND_FIT_Z[0], snap=params.get("snap"), skip_xy=root_xy, skip_r=0.15, eps=params.get("snap_eps", 0.0))
        regrec["hybrid_band_final"] = enf_end
        led.step("enforce_standoff", loV)
    V2, need0 = D.fit_smooth(loV, loF, BV, BF)
    led.step("fit_smooth", V2)
    V2, hist = GAR.exact_repair(V2, loF, BV, BF, min_mm=2.4, rounds=40)
    led.step("exact_repair_2.4", V2)
    V2 = S6.despike(V2, loV, loF)
    led.step("despike", V2)
    V2, ffr, ffl = D.face_floor(V2, loF, BV, BF)
    led.step("face_floor", V2)
    rim = None
    if mode == "ring":
        V2, rim = T.tail_rim(V2, loF, BV, BF, parts)
        led.step("tail_rim", V2)
    V2, ffr3, ffl3 = D.face_floor(V2, loF, BV, BF, min_mm=3.0, rounds=40, per_face=48)
    led.step("face_floor_3.0", V2)
    V2, hist_final = GAR.exact_repair(V2, loF, BV, BF, min_mm=2.2, rounds=40)
    led.step("exact_repair_2.2", V2)                      # the EXACT floor last (the sampled floor reads a rim lying 3 mm off the body as clear)
    if mode == "ring" and rim is not None:                                                         # the later floors push the port rim off its 2.8 mm: hold it again, then the exact floor once more
        V2 = T.hold_rim(V2, loF, np.asarray(rim["loop_index_vertices"]), BV, BF, 2.8)
        V2, hist_final = GAR.exact_repair(V2, loF, BV, BF, min_mm=2.2, rounds=20)
        led.step("hold_rim+exact_repair", V2)
    disp = np.linalg.norm(V2 - loV, axis=1) * 1000.0
    td = SD.MeshDistance(TV, TF).distance(V2) * 1000.0
    fit = {"tail_rim": rim, "required_push_p95_mm": float(np.percentile(need0[need0 > 0], 95)) if (need0 > 0).any() else 0.0, "required_push_max_mm": float(need0.max()), "violating_vertices_before": int((need0 > 0).sum()),
           "applied_displacement_p95_mm": float(np.percentile(disp, 95)), "applied_displacement_max_mm": float(disp.max()), "push_cap_mm": T.PUSH_CAP_MM, "within_cap": bool(need0.max() <= T.PUSH_CAP_MM),
           "trousers_clearance_min_mm": float(td.min()), "trousers_repair_history": thist, "face_floor_rounds": ffr, "face_floor_left": ffl,
           "displacement": led.report(DP.zones_for(V2, SH.boundary_loops(loF), BAND_FIT_Z[0]), cap_mm=T.PUSH_CAP_MM)}
    print("fit", {k: round(v, 2) if isinstance(v, float) else v for k, v in fit.items() if k not in ("tail_rim", "trousers_repair_history")}, flush=True)
    npz = out / (piece + ".npz")
    np.savez(npz, V=V2.astype(np.float32), F=loF.astype(np.int32), UV=np.zeros((len(V2), 2), np.float32))
    rec = json.loads(S6.BINDING.read_text(encoding="utf-8"))["garments"].get(piece, {}) if S6.BINDING.is_file() else {}
    receipt = {"schema": "af-derivation-receipt/1", "piece": piece, "kind": "SOURCE_SURFACE_RETOPOLOGY", "chronicle": "lord-z seq 47 (derive), seq 55 (final target governs), seq 395 (Beeruz master is not a source), seq 413 (S6-T), seq 470 (T6 split)",
               "source_path": str(glb).replace("\\", "/"), "source_sha256": src_sha, "source_task": rec.get("meshy_task"), "design_authority_sheet": rec.get("design_authority_sheet"), "sheet_sha256": rec.get("sheet_sha256"),
               "registration": {**regrec, "tail_port_faces": int(port.sum()), "filled_pinholes": filled, "trousers_envelope": str(trousers_npz).replace("\\", "/"), "trousers_envelope_sha256": S6.sha256_file(trousers_npz)},
               "profile": ({"params": params, "f_range": [float(model["f"].min()), float(model["f"].max())]} if model else {"mode": mode}),
               "budget_tris": int(budget), "allocation_tris": BL.allocation_for(piece)["delivery_tris"], "triangles": int(len(loF)), "correspondence": corr, "rim_census": cen0, "fit": fit, "npz_sha256": S6.sha256_file(npz), "elapsed_s": round(time.time() - t0, 1)}
    (out / (piece + ".derivation.json")).write_text(json.dumps(receipt, indent=1, default=float), encoding="utf-8", newline="\n")
    return receipt


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("piece", choices=["sash", "panel"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--trousers", required=True, help="the fitted trousers npz the sash lies over")
    ap.add_argument("--budget", type=int, default=None, help="decimation target (default 70% of the piece allocation)")
    ap.add_argument("--over", action="append", default=[], help="panel: another fitted piece (npz) the banner lies over (the sash)")
    ap.add_argument("--body", default="C:/s/z1/lod-z2.npz")
    ap.add_argument("--params", default=None, help="JSON object merged over the piece's parameters (a candidate-specific number is a parameter of the call, recorded in the receipt)")
    ap.add_argument("--stop-after-source", action="store_true")
    a = ap.parse_args(argv)
    glb = json.loads(S6.BINDING.read_text(encoding="utf-8"))["garments"][a.piece]["vault"] + "/model.glb"
    over = []
    for o in a.over:
        z = np.load(o)
        over.append((z["V"].astype(np.float64), z["F"]))
    extra = json.loads(a.params) if a.params else {}
    if a.stop_after_source:
        extra["stop_after_source"] = True
    prm = {**SASH_PARAMS, **extra} if extra else None
    from tools.phase import budget_ledger as BL
    budget = a.budget or int(0.70 * BL.allocation_for(a.piece)["delivery_tris"])
    r = run_ring(a.piece, a.out, glb, budget, a.body, a.trousers, params=prm, mode="ring" if a.piece == "sash" else "hang", over=over)
    print({k: r[k] for k in ("triangles", "elapsed_s")} if "triangles" in r else r)


if __name__ == "__main__":
    main()
