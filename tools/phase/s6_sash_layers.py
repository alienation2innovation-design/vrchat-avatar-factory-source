"""supersedes: nothing (the AC-3 PILOT writer; the ring route in tools/phase/s6_ring.py stays the "current route" it is compared against).

AC-3 (Astra review pkg 5): ONE sash built with EXPLICIT semantic ownership instead of repairing one opaque generated solid.

  owners (per face of the fitted source):
    band support + outer   the wrapped band's inner/outer cloth: REPLACED by a constructed closed solid whose inner surface is the body's offset surface (3.5 mm; 8.8 mm over the trousers' rim), whose outer surface stands a
                           controlled thickness (4-16 mm, taken from the source's own low-frequency outer wall) above it, with rounded hems.  The band's appearance is baked from the source; its folds are not geometry.
    knot / rope / tails / drape   OWNED DRAPE: the generation's own detail, kept (placed over the trousers by the existing route), closed, and retopologised to its own budget.
  one object, one allocation (contracts/budget/lord-z-allocation.json), validated on the FINAL bytes by ONE function (validate_final) that evaluates every gate at once, with the rim checked at vertices, edge midpoints
  and face interiors, and a single simultaneous constraint solver instead of sequential repair stages.

    python -m tools.phase.s6_sash_layers --src C:/s/t4/pilot/src --trousers <npz> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from tools.phase import budget_ledger as BL
from tools.phase import displacement as DP
from tools.phase import s2_garment_derive as D
from tools.phase import s6_hybrid as HY
from tools.phase import s6_refit as RF
from tools.phase import s6_shell as SH
from tools.phase import s6t_run as T
from tools.phase import surface_distance as SD

BODY = "C:/s/z1/lod-z2.npz"
P = dict(z_lo=0.885, z_hi=1.012, z_drape=0.905, off_m=0.0035, off_over_m=0.0088, trousers_top=0.898, ramp_m=0.02, t_min=0.004, t_max=0.016, hem_t=0.0015, sag_mm=1.2, th0=48, th_max=160, rows0=8, rows_max=20,
         lining_depth_m=0.008, sector_sd_m=0.045, sector_margin_deg=8.0, knot_min_faces=400, owned_budget=2200, rim_band_mm=(2.0, 6.0), lift_m=0.04, lift_sigma_deg=30.0)
TOP_RIM_Z = 0.985                                                     # the top hem's inner ring lies at the highest rows: the "rim" validated at vertices, edges and faces


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ ownership
def face_adjacency(G):
    """Faces sharing an edge (sparse, symmetric)."""
    nf = len(G)
    E = np.sort(np.vstack([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), axis=1)
    fid = np.tile(np.arange(nf), 3)
    order = np.lexsort((E[:, 1], E[:, 0]))
    Es, fs = E[order], fid[order]
    same = np.all(Es[1:] == Es[:-1], axis=1)
    a, b = fs[:-1][same], fs[1:][same]
    return coo_matrix((np.ones(len(a) * 2, np.int8), (np.r_[a, b], np.r_[b, a])), shape=(nf, nf)).tocsr()


def classify(W, G, BV, BF, p=P):
    """Per-face owner: 0 band lining, 1 band outer cloth, 2 owned drape (ALL cloth, outer and lining, in the drape sector), 4 rope.  Ownership is by component (the ropes are their own components) and by REGION (the
    drape sector: the angular range about the waist axis that holds the hanging cloth and the protruding knot/pleat mass), not by a per-face normal test, so the owned region has clean cut edges."""
    lab_v = D.components(G, len(W))
    fcomp = lab_v[G[:, 0]]
    cnt = np.bincount(fcomp)
    main = int(np.argmax(cnt))
    C = W[G].mean(1)
    own = np.full(len(G), -1, np.int8)
    own[fcomp != main] = 4
    cloth = fcomp == main
    bo = HY.BodyOffset(BV, BF, per_face=6)
    _, i = bo.tree.query(C)
    sd = ((C - bo.S[i]) * bo.N[i]).sum(1)
    th = np.degrees(np.arctan2(C[:, 1], C[:, 0]))
    thr = (th + 100.0 + 180.0) % 360.0 - 180.0                              # angle measured from -100 deg (the drape side): the owned sector does not straddle the +-180 seam in this frame
    band_zone = cloth & (C[:, 2] >= p["z_drape"])
    ti = ((th + 180.0) % 360.0).astype(int)
    zi = np.clip(((C[:, 2] - 0.90) / 0.004).astype(int), 0, 40)
    cell = ti * 41 + zi
    inner_sd = np.full(360 * 41, np.inf)
    np.minimum.at(inner_sd, cell[band_zone], sd[band_zone])
    is_lining = band_zone & ((sd - inner_sd[cell]) < p["lining_depth_m"])
    outer = band_zone & ~is_lining
    prot = outer & (sd > p["sector_sd_m"])
    seed = prot | (cloth & ~band_zone)                                       # the protruding mass and the hanging cloth define the sector
    lo, hi = np.percentile(thr[seed], [0.5, 99.5]) if seed.sum() >= p["knot_min_faces"] else (0.0, 0.0)
    lo, hi = float(lo - p["sector_margin_deg"]), float(hi + p["sector_margin_deg"])
    in_sec = cloth & (thr >= lo) & (thr <= hi)
    own[in_sec] = 2
    own[cloth & ~in_sec & is_lining] = 0
    own[cloth & ~in_sec & ~is_lining] = 1
    sector_deg = (lo - 100.0, hi - 100.0)                                    # back to the world frame (degrees from +x)
    return own, {"components": int(len(cnt)), "main_faces": int(cnt[main]), "rope_faces": int((own == 4).sum()), "owned_sector_faces": int((own == 2).sum()), "band_outer_faces": int((own == 1).sum()),
                 "band_lining_faces": int((own == 0).sum()), "sector_deg": sector_deg, "sector_frame_deg": (lo, hi)}, sd


# ------------------------------------------------------------------ the constructed band
class BodyRing:
    """The body's outer radius by (angle, height) about the waist axis, from the dense outer samples (arms excluded); used only to start the projection onto the offset surface."""

    def __init__(self, BV, BF, z0, z1):
        bo = HY.BodyOffset(BV, BF, per_face=10)
        self.BV, self.BF, self.md, self.vn = BV, BF, SD.MeshDistance(BV, BF), HY.vertex_normals(BV, BF)
        m = (bo.S[:, 2] >= z0 - 0.02) & (bo.S[:, 2] <= z1 + 0.02) & (np.abs(bo.S[:, 0]) < 0.24)
        S = bo.S[m]
        S = S[HY.outer_surface(S, nsec=72, bin_m=0.01, depth_m=0.006)]
        self.bo = bo
        self.zc = np.linspace(z0 - 0.02, z1 + 0.02, int((z1 - z0 + 0.04) / 0.004) + 1)
        self.ax = np.zeros((len(self.zc), 2))
        for k, z in enumerate(self.zc):
            q = S[np.abs(S[:, 2] - z) < 0.006]
            self.ax[k] = 0.5 * (q[:, :2].min(0) + q[:, :2].max(0)) if len(q) > 20 else (self.ax[k - 1] if k else (0.0, 0.0))
        self.S = S
        self.tree = cKDTree(S)

    def axis(self, z):
        return np.stack([np.interp(z, self.zc, self.ax[:, 0]), np.interp(z, self.zc, self.ax[:, 1])], axis=-1)

    def _table(self):
        if getattr(self, "_R", None) is not None:
            return
        zc = self.zc
        dz = zc[1] - zc[0]
        ax = self.axis(self.S[:, 2])
        d = self.S[:, :2] - ax
        th = np.arctan2(d[:, 1], d[:, 0])
        r = np.hypot(d[:, 0], d[:, 1])
        nt = 360
        ti = ((th + np.pi) / (2 * np.pi) * nt).astype(int) % nt
        zi = np.clip(((self.S[:, 2] - zc[0]) / dz).astype(int), 0, len(zc) - 1)
        R = np.zeros((len(zc), nt))
        np.maximum.at(R, (zi, ti), r)
        for _ in range(3):                                             # fill gaps and make the radius a safe envelope (max over the 3x3 neighbourhood)
            Rn = R.copy()
            for dz_ in (-1, 0, 1):
                for dt_ in (-1, 0, 1):
                    Rn = np.maximum(Rn, np.roll(np.roll(R, dz_, 0), dt_, 1))
            R = Rn
        self._R, self._dz, self._nt = R, dz, nt

    def _segments(self, z):
        """The body's cross-section polyline segments (2D) at height z, restricted to the torso/pelvis (|x| < 0.24), cached per 0.5 mm."""
        key = int(round(z / 0.0005))
        c = getattr(self, "_seg", None)
        if c is None:
            c = self._seg = {}
        if key in c:
            return c[key]
        zq = key * 0.0005
        tri = self.BV[self.BF]
        zmin, zmax = tri[:, :, 2].min(1), tri[:, :, 2].max(1)
        sel = (zmin <= zq) & (zmax >= zq) & (np.abs(tri[:, :, 0]).min(1) < 0.24)
        T3 = tri[sel]
        pts = []
        for (i, j) in ((0, 1), (1, 2), (2, 0)):
            a, b = T3[:, i], T3[:, j]
            cr = (a[:, 2] - zq) * (b[:, 2] - zq) < 0
            t = (zq - a[cr, 2]) / (b[cr, 2] - a[cr, 2])
            pts.append((np.flatnonzero(cr), a[cr, :2] + (b[cr, :2] - a[cr, :2]) * t[:, None]))
        n = len(T3)
        P0, P1 = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
        cnt = np.zeros(n, int)
        for idx, pt in pts:
            for k, q in zip(idx, pt):
                if cnt[k] == 0:
                    P0[k] = q
                elif cnt[k] == 1:
                    P1[k] = q
                cnt[k] += 1
        ok = cnt >= 2
        c[key] = (P0[ok], P1[ok])
        return c[key]

    def hit_radius(self, th, z):
        """Outermost intersection of the horizontal ray from the waist axis at angle th, height z with the body's cross-section (exact, from the triangles)."""
        th = np.asarray(th, float)
        z = np.broadcast_to(np.asarray(z, float), th.shape)
        out = np.zeros(th.shape)
        for key in np.unique(np.round(z / 0.0005).astype(int)):
            m = np.round(z / 0.0005).astype(int) == key
            P0, P1 = self._segments(key * 0.0005)
            ax = self.axis(np.full(int(m.sum()), key * 0.0005))
            d = np.stack([np.cos(th[m]), np.sin(th[m])], axis=-1)
            e = P1 - P0
            # ray o + r d meets segment P0 + u e:  solve o + r d = P0 + u e
            den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
            w = P0[None, :, :] - ax[:, None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                r = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / den
                u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / den
            ok = np.isfinite(r) & (r > 0) & (u >= -1e-9) & (u <= 1 + 1e-9)
            out[m] = np.where(ok, r, 0.0).max(axis=1)
        return out

    def far_point(self, th, z):
        """The point on the body surface where the ray from the waist axis (angle th, height z) leaves it: the starting point of the exact offset projection."""
        th = np.asarray(th, float)
        z = np.broadcast_to(np.asarray(z, float), th.shape).astype(float)
        r = self.hit_radius(th, z)
        ax = self.axis(z)
        d = np.stack([np.cos(th), np.sin(th)], axis=-1)
        return np.concatenate([ax + d * (r[..., None] + 0.0005), z[..., None]], axis=-1)


def hem_lift(th, p=P, tail_th=None):
    """The band's lower hem rises over the tail root: the root protrudes up to 7 cm beyond the waist near z 0.87-0.90, which an offset band cannot follow, so the hem passes ABOVE it (a smooth U) instead of a hole being cut."""
    if tail_th is None:
        return np.zeros_like(np.asarray(th, float))
    d = np.angle(np.exp(1j * (np.asarray(th, float) - tail_th)))
    return p["lift_m"] * np.exp(-(d / np.radians(p["lift_sigma_deg"])) ** 2)


def z_of(th, s, p=P, tail_th=None):
    lo = p["z_lo"] + hem_lift(th, p, tail_th)
    return lo + np.asarray(s) * (p["z_hi"] - lo)


def offset_at(z, p=P):
    s = np.clip((np.asarray(z) - p["trousers_top"]) / p["ramp_m"], 0.0, 1.0)
    s = s * s * (3 - 2 * s)
    return p["off_over_m"] + (p["off_m"] - p["off_over_m"]) * s


def project(ring, th, z, p=P):
    """Inner support point and the body's smooth outward normal at (angle, height): the body offset surface, from the EXACT closest point on the body triangles (continuous, unlike a nearest-sample snap)."""
    F0 = ring.far_point(th, z)
    flat = F0.reshape(-1, 3)
    Q, N = SD.closest_on_mesh(ring.BV, ring.BF, ring.vn, flat, ring.md)
    off = offset_at(np.asarray(z).reshape(-1) if np.ndim(z) else np.full(len(flat), float(z)), p)
    inner = Q + N * off[:, None]
    return inner.reshape(F0.shape), N.reshape(F0.shape)


def adaptive_axes(ring, th_range, p=P, tail_th=None):
    """Curvature-aware sampling over the band's angular range (the complement of the owned drape sector): columns (angles) and rows (normalised height s between the lifted lower hem and the top hem) are inserted wherever
    the chord between two neighbours leaves the offset surface by more than `sag_mm`."""
    th = list(np.linspace(th_range[0], th_range[1], p["th0"]))
    hs = 0.004 / (p["z_hi"] - p["z_lo"])
    ss = sorted(set(list(np.linspace(hs, 1 - hs, p["rows0"] - 2)) + [0.0, 1.0]))
    dev = devz = np.zeros(1)
    for it in range(8):
        T_, S_ = np.array(th), np.array(ss)
        TT, SS = np.meshgrid(T_, S_)
        I, _ = project(ring, TT, z_of(TT, SS, p, tail_th), p)
        mid_th = 0.5 * (T_[:-1] + T_[1:])
        TM, SM = np.meshgrid(mid_th, S_)
        Im, _ = project(ring, TM, z_of(TM, SM, p, tail_th), p)
        dev = np.linalg.norm(0.5 * (I[:, :-1] + I[:, 1:]) - Im, axis=2) * 1000.0
        bad_c = np.flatnonzero((dev > p["sag_mm"]).any(axis=0))
        mid_s = 0.5 * (S_[:-1] + S_[1:])
        TM2, SM2 = np.meshgrid(T_, mid_s)
        Iz, _ = project(ring, TM2, z_of(TM2, SM2, p, tail_th), p)
        devz = np.linalg.norm(0.5 * (I[:-1] + I[1:]) - Iz, axis=2) * 1000.0
        bad_r = np.flatnonzero((devz > p["sag_mm"]).any(axis=1))
        if not len(bad_c) and not len(bad_r):
            break
        if len(bad_c) and len(th) < p["th_max"]:
            th = sorted(th + [float(mid_th[k]) for k in bad_c][: p["th_max"] - len(th)])
        if len(bad_r) and len(ss) < p["rows_max"]:
            ss = sorted(ss + [float(mid_s[k]) for k in bad_r][: p["rows_max"] - len(ss)])
    return np.array(th), np.array(ss), {"columns": int(len(th)), "rows": int(len(ss)), "sag_mm_max_columns": float(dev.max()), "sag_mm_max_rows": float(devz.max()), "iterations": it + 1}


def source_thickness(inner, nrm, outer_pts_tree, outer_pts, reach=0.06, tube=0.004):
    """Outer wall standoff above each inner point, along the body normal, from the source's band-outer samples (the outermost hit)."""
    out = np.full(len(inner), np.nan)
    for k, (q, n) in enumerate(zip(inner, nrm)):
        idx = outer_pts_tree.query_ball_point(q + n * (reach / 2), reach / 2 + tube)
        if not idx:
            continue
        d = outer_pts[idx] - q
        t = d @ n
        perp = np.linalg.norm(d - t[:, None] * n[None, :], axis=1)
        ok = (perp <= tube) & (t >= 0.0) & (t <= reach)
        if ok.any():
            out[k] = t[ok].max()
    return out


def build_band(ring, outer_pts, th_range, p=P, tail_th=None):
    """The constructed band: a closed C-shaped solid over `th_range` (inner support surface at the body offset, outer cloth at a controlled thickness, rounded hems, two end walls where the owned drape begins)."""
    th, ss, ax_info = adaptive_axes(ring, th_range, p, tail_th)
    TT, SS = np.meshgrid(th, ss)
    ZZ = z_of(TT, SS, p, tail_th)
    I, N = project(ring, TT, ZZ, p)
    nz, nth = len(ss), len(th)
    tree = cKDTree(outer_pts)
    t_src = source_thickness(I.reshape(-1, 3), N.reshape(-1, 3), tree, outer_pts).reshape(nz, nth)
    t = np.where(np.isfinite(t_src), t_src, p["t_min"])
    for _ in range(2):                                                 # the source's low-frequency thickness only (3x3 mean): its crinkles are the normal map's
        pad = np.pad(t, ((1, 1), (1, 1)), mode="edge")
        t = sum(pad[1 + a_:nz + 1 + a_, 1 + b_:nth + 1 + b_] for a_ in (-1, 0, 1) for b_ in (-1, 0, 1)) / 9.0
    t = np.clip(t, p["t_min"], p["t_max"])
    taper = np.ones(nz)                                                # rounded hems: the outer sheet meets the inner one at the first and last rows
    taper[0] = taper[-1] = p["hem_t"] / p["t_max"]
    taper[1] = taper[-2] = 0.55
    t = np.maximum(t * taper[:, None], np.minimum(p["hem_t"], t))
    O = I + N * t[..., None]
    inner_idx = np.arange(nz * nth).reshape(nz, nth)
    outer_idx = inner_idx + nz * nth
    Fq = []
    for j in range(nz - 1):
        for i in range(nth - 1):
            i2 = i + 1
            a, b, c, d = inner_idx[j, i], inner_idx[j, i2], inner_idx[j + 1, i2], inner_idx[j + 1, i]
            Fq += [[a, c, b], [a, d, c]]                              # inner sheet faces the body
            a, b, c, d = outer_idx[j, i], outer_idx[j, i2], outer_idx[j + 1, i2], outer_idx[j + 1, i]
            Fq += [[a, b, c], [a, c, d]]                              # outer sheet faces away
    for j, up in ((0, False), (nz - 1, True)):                         # the hem strips close the solid along the lower and upper edge
        for i in range(nth - 1):
            a, b, c, d = inner_idx[j, i], inner_idx[j, i + 1], outer_idx[j, i + 1], outer_idx[j, i]
            Fq += ([[a, b, c], [a, c, d]] if up else [[a, c, b], [a, d, c]])
    for i, first in ((0, True), (nth - 1, False)):                     # the two end walls (where the owned drape sector begins)
        for j in range(nz - 1):
            a, b, c, d = inner_idx[j, i], inner_idx[j + 1, i], outer_idx[j + 1, i], outer_idx[j, i]
            Fq += ([[a, b, c], [a, c, d]] if first else [[a, c, b], [a, d, c]])
    V = np.vstack([I.reshape(-1, 3), O.reshape(-1, 3)])
    F = np.array(Fq, np.int32)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0
    if vol < 0:                                                        # outward orientation
        F = F[:, ::-1].copy()
    rim_top = np.concatenate([inner_idx[nz - 1, 2:-2], inner_idx[nz - 2, 2:-2]])   # the top hem's inner rows (the two columns at each end belong to the seam with the owned drape): validated at vertices, edges and faces
    return V, F, {"grid": ax_info, "inner_vertices": int(nz * nth), "t_src_covered": float(np.isfinite(t_src).mean()), "t_mm_p50": float(np.median(t) * 1000), "t_mm_max": float(t.max() * 1000)}, rim_top


def nonmanifold_face_ids(V, F):
    """Faces to drop so that the WELDED mesh has no non-manifold edge (the two largest faces on an edge stay).  Operates on the faces of the final mesh, so no vertex index changes."""
    W, inv, G = T.weld_map(V, F)
    keep = np.ones(len(F), bool)
    for _ in range(6):
        Gk = G[keep]
        idx = np.flatnonzero(keep)
        e = np.sort(np.vstack([Gk[:, [0, 1]], Gk[:, [1, 2]], Gk[:, [2, 0]]]), axis=1)
        fid = np.tile(np.arange(len(Gk)), 3)
        u, inv_e, c = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        bad = np.flatnonzero(c > 2)
        if not len(bad):
            break
        tri = W[Gk]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        for be in bad:
            fs = fid[inv_e == be]
            for f in fs[np.argsort(-area[fs])][2:]:
                keep[idx[f]] = False
    return np.flatnonzero(~keep)


def cap_loops(hV, hF):
    """Close every boundary loop of the owned region with a centroid fan (the cut edges of the sector and the generation's own small holes); returns the closed (V, F) and the number of loops."""
    loops = SH.boundary_loops(hF)
    be, _ = SH.boundary_edges(hF)
    directed = {(int(a), int(b)) for a, b in be}
    V = [np.asarray(hV, float)]
    F = [np.asarray(hF, np.int64)]
    nv = len(hV)
    for lp in loops:
        lp = [int(x) for x in lp]
        k = len(lp)
        if k < 3:
            continue
        fwd = sum(1 for i in range(k) if (lp[i], lp[(i + 1) % k]) in directed)
        seq = lp if fwd >= k - fwd else lp[::-1]
        V.append(np.asarray(hV)[seq].mean(0, keepdims=True))
        F.append(np.array([[seq[(i + 1) % k], seq[i], nv] for i in range(k)], np.int64))
        nv += 1
    return np.vstack(V), np.vstack(F), len(loops)


# ------------------------------------------------------------------ owned detail
def close_on_band(hV, hF, bandV, bandF_outer):
    """Close the owned shell ON the constructed band: every boundary loop of the owned faces gets a skirt down to the band's outer surface (closest points, so the seam lies on it) and a fan over the seam loop.  A loop
    that is nowhere near the band (a free hem, median distance over 30 mm) is closed by a plain fan instead.  Returns the closed (V, F) and a record per loop."""
    md = SD.MeshDistance(bandV, bandF_outer)
    vn = HY.vertex_normals(bandV, np.vstack([bandF_outer]))
    V = [np.asarray(hV, float)]
    F = [np.asarray(hF, np.int64)]
    nv = len(hV)
    recs = []
    be, _nm = SH.boundary_edges(hF)
    loops = SH.boundary_loops(hF)
    directed = {(int(a), int(b)) for a, b in be}
    for lp in loops:
        lp = [int(x) for x in lp]
        P = np.asarray(hV)[lp]
        Q, _N = SD.closest_on_mesh(bandV, bandF_outer, vn, P, md)
        dist = np.linalg.norm(P - Q, axis=1)
        k = len(lp)
        # direction of the loop as stored vs the owned faces' winding: an edge (a, b) of the loop is boundary when ONE owned face uses (a, b) in this order
        fwd = sum(1 for i in range(k) if (lp[i], lp[(i + 1) % k]) in directed)
        order = range(k) if fwd >= k - fwd else range(k - 1, -1, -1)
        seq = [lp[i] for i in order]
        Pq = [Q[lp.index(x)] for x in seq]
        c_idx = nv
        if np.median(dist) > 0.03:                                       # a free hem: fan only
            V.append(np.asarray(P).mean(0, keepdims=True))
            nv += 1
            F.append(np.array([[seq[(i + 1) % k], seq[i], c_idx] for i in range(k)], np.int64))
            recs.append({"edges": k, "closed_by": "fan", "median_gap_mm": float(np.median(dist) * 1000)})
            continue
        base = nv
        V.append(np.asarray(Pq))
        nv += k
        sk = []
        for i in range(k):
            a, b = seq[i], seq[(i + 1) % k]
            ba, bb = base + i, base + (i + 1) % k
            sk += [[b, a, ba], [b, ba, bb]]
        c = np.mean(Pq, axis=0, keepdims=True)
        V.append(c)
        c_idx = nv
        nv += 1
        for i in range(k):
            sk.append([base + (i + 1) % k, base + i, c_idx])
        F.append(np.array(sk, np.int64))
        recs.append({"edges": k, "closed_by": "skirt+fan", "median_gap_mm": float(np.median(dist) * 1000), "max_gap_mm": float(dist.max() * 1000)})
    return np.vstack(V), np.vstack(F), recs


def retopo_owned(hV, hF, budget):
    """The existing retopology chain on a CLOSED owned shell (no rims to hold): decimate, snap to the source, refit, split the worst, relax slivers, refine the worst, clean."""
    md = SD.MeshDistance(hV, hF, per_face=6)
    loV, loF = D.decimate(hV, hF, budget)
    pts = D.surface_samples(hV, hF, per_face=6)
    loV = pts[cKDTree(pts).query(loV)[1]]
    loV, loF, topo = SH.clean_topology(loV, loF, hole_edges=12)
    none = lambda V_: np.zeros(len(V_), bool)
    loV, r1 = RF.refit(loV, loF, hV, hF, fixed=none(loV), rounds=8, snap=(md.tree, md.S))
    loV, loF, n_split = RF.split_worst(loV, loF, md, md.tree, md.S, thresh_mm=2.0, rounds=6, max_new=1200)
    loV, loF, _ = SH.clean_topology(loV, loF, hole_edges=12)
    loF, f1 = RF.flip_slivers(loV, loF)
    loV = RF.relax_slivers(loV, loF, none(loV), (md.tree, md.S))
    loF, f2 = RF.flip_slivers(loV, loF)
    loV, r2 = RF.refit(loV, loF, hV, hF, fixed=none(loV), rounds=6, snap=(md.tree, md.S))
    loV, loF, n_ref, hist = RF.refine_worst(loV, loF, md, md.tree, md.S, limit_mm=3.6, fixed=none(loV), max_new=600)
    loV, _ = RF.separate_coincident(loV)
    for _ in range(4):
        W_, _i, G_ = T.weld_map(loV, loF)
        if SH.census(G_, expected=0)["nonmanifold_edges"] == 0:
            break
        loV, loF, _rm = SH.drop_nonmanifold(W_, G_)
        loF, _ = SH.fill_small_holes(loF, 12)
        used, inv = np.unique(loF.reshape(-1), return_inverse=True)
        loV, loF = loV[used], inv.reshape(-1, 3).astype(np.int32)
    fid, _, _ = RF.fidelity(loV, loF, md)
    return loV, loF, {"splits": int(n_split + n_ref), "refine_history": hist[:6], "fidelity": fid}


# ------------------------------------------------------------------ simultaneous final-state validation
def _samples(V, F, per_face=8, seed=99):
    rng = np.random.default_rng(seed)
    bary = rng.dirichlet([1.5, 1.5, 1.5], size=(len(F), per_face))
    face = np.einsum("fkj,fjd->fkd", bary, V[F]).reshape(-1, 3)
    E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    mids = np.vstack([V[E[:, 0]] + (V[E[:, 1]] - V[E[:, 0]]) * s for s in (0.25, 0.5, 0.75)])
    return V, mids, face


def tail_clearance(V, F, BV, BF, parts, per_face=8):
    """Exact distance from the final garment (vertices, edge midpoints, face interiors) to the TAIL part of the body (faces whose three vertices are tail vertices): the pilot has no tail port, so the opening is judged by this and by a tail-region exposure view."""
    tf = parts["tail"][BF].all(axis=1)
    vs, mids, face = _samples(V, F, per_face=per_face)
    pts = np.vstack([vs, mids, face])
    d = SD.MeshDistance(BV, BF[tf]).distance(pts) * 1000.0
    return {"samples": int(len(pts)), "min_mm": float(d.min()), "samples_under_2mm": int((d < 2.0).sum()), "pass": bool((d >= 2.0).all())}


def validate_final(V, F, owner_face, rim_vertices, BV, BF, TV, TF, alloc_tris, parts, source_outer=None, ledger_report=None, tail_xy=None, owned_sector=None):
    """EVERY gate on the FINAL bytes, at once.  Returns the record; `loci` lists where each failing gate fails (sample positions), so a conflict between constraints is visible as one list, not discovered stage by stage."""
    from tools.phase import s6_ring as RG
    from tools.phase import s6_ring_checks as RC
    W, inv, G = T.weld_map(V, F)
    rec, loci = {}, {}
    cen = SH.census(G, expected=0)
    rec["R1_closed_solids"] = {**cen, "note": "the pilot's pieces are closed solids: 0 boundary loops, no non-manifold edge, no pinhole; the tail passes BELOW the band (the band's lowest hem is above the tail root) so there is no port"}
    rec["R1_closed_solids"]["pass"] = bool(cen["pass"])
    vs, mids, face = _samples(V, F)
    allp = np.vstack([vs, mids, face])
    bmd = SD.MeshDistance(BV, BF)
    db = bmd.distance(allp) * 1000.0
    inside = D.ColumnInside(BV, BF).inside(allp)
    rec["R2_body_clearance"] = {"samples": int(len(allp)), "vertices_edges_faces": [int(len(vs)), int(len(mids)), int(len(face))], "min_clearance_mm": float(db.min()), "samples_inside_body": int(inside.sum()), "samples_under_2mm": int((db < 2.0).sum()),
                                "pass": bool(inside.sum() == 0 and (db < 2.0).sum() == 0)}
    loci["R2"] = allp[(db < 2.0) | inside][:20].tolist()
    lay = RC.layer_clearance(V, F, "trousers", TV, TF, BV, BF, tail_xy=tail_xy)
    rec["R3_layer_clearance"] = lay
    # R4: the top rim (the highest inner ring): vertices, edge midpoints AND face interiors of the faces that touch it, all inside the rim band
    rf = np.flatnonzero(np.isin(F, rim_vertices).any(axis=1))
    rv, rmid, rface = _samples(V, F[rf], per_face=16)
    rim_pts = np.vstack([V[np.unique(F[rf])], rmid, rface])
    inner_pts = rim_pts[bmd.distance(rim_pts) * 1000.0 < 14.0]            # the inner hem ring and its faces (the outer sheet of the same hem is farther)
    dr = bmd.distance(inner_pts) * 1000.0
    lo, hi = P["rim_band_mm"]
    rec["R4_upper_hem_rim"] = {"what": "the band's UPPER hem inner rows (a closed rounded edge hugging the waist): NOT the original tail-port requirement", "points": int(len(inner_pts)), "vertices_edges_faces_checked": True, "min_mm": float(dr.min()) if len(dr) else None, "max_mm": float(dr.max()) if len(dr) else None, "band_mm": [lo, hi],
                     "pass": bool(len(dr) and dr.min() >= lo and dr.max() <= hi)}
    loci["R4_upper_hem_rim"] = inner_pts[(dr < lo) | (dr > hi)][:20].tolist()
    rec["R4b_tail_clearance"] = tail_clearance(V, F, BV, BF, parts)
    rec["R4_tail_port"] = {"pass": False, "status": "NOT_DEMONSTRATED", "note": "the ORIGINAL requirement is a tail-port rim 2.0-3.5 mm off the body (or the 5 mm layer clearance over the trousers) and no skin showing at the tail opening in an exposure view; the pilot has no port (the band's lower hem is lifted over the tail root), so the port rim does not exist to be measured and no tail-region exposure view was rendered; whether a lifted hem satisfies the opening requirement is a ruling, not a measurement"}
    rec["R5_cumulative_displacement"] = ledger_report or {"pass": True, "note": "the construction places every vertex once (no repair stage); nothing was displaced"}
    rec["R7_allocation"] = {"triangles": int(len(F)), "allocation": int(alloc_tris), "pass": bool(len(F) <= alloc_tris)}
    st = HY.fitted_standoff(V, F, BV, BF, 0.955, 1.0, exclude_xy=tail_xy, top_margin_m=0.02, exclude_sector_deg=owned_sector)
    rec["R8_fitted_standoff"] = st
    el = HY.ENVELOPE_LIMITS["sash"]
    rec["R9_outer_envelope"] = HY.outer_envelope(V, F, BV, BF, 0.955, 1.0, el["outer_max_mm"], el["thickness_max_mm"], exclude_xy=tail_xy, top_margin_m=0.02, exclude_faces=(owner_face == 3), exclude_sector_deg=owned_sector)
    if source_outer is not None:
        sv, sf = source_outer
        smd = SD.MeshDistance(sv, sf, per_face=6)
        bf = np.flatnonzero(owner_face == 1)
        _, _, fp = _samples(V, F[bf], per_face=4)
        dd = smd.distance(fp) * 1000.0
        rec["design_preservation_band"] = {"note": "constructed band surface vs the source's own band cloth (not a gate: the band is constructed, its folds live in the normal map)", "p50_mm": float(np.median(dd)), "p95_mm": float(np.percentile(dd, 95)), "max_mm": float(dd.max())}
    rec["gates"] = {k: bool(rec[k]["pass"]) for k in ("R1_closed_solids", "R2_body_clearance", "R3_layer_clearance", "R4_upper_hem_rim", "R4b_tail_clearance", "R4_tail_port", "R5_cumulative_displacement", "R7_allocation", "R8_fitted_standoff", "R9_outer_envelope")}
    rec["green_so_far"] = bool(all(rec["gates"].values()))
    rec["loci"] = loci
    return rec


def violating_samples(V, F, BV, BF, TV, TF, min_body_mm=2.2, min_trousers_mm=5.0, per_face=8, seed=7):
    """Where the floors are violated at the EDGE MIDPOINTS and FACE INTERIORS (the vertices alone are not the surface): returns the faces to split and the sample points."""
    from tools.phase import s6_ring as RG
    rng = np.random.default_rng(seed)
    bary = rng.dirichlet([1.5, 1.5, 1.5], size=(len(F), per_face))
    pts = np.einsum("fkj,fjd->fkd", bary, V[F]).reshape(-1, 3)
    fid = np.repeat(np.arange(len(F)), per_face)
    db = SD.MeshDistance(BV, BF).distance(pts) * 1000.0
    sh = RG.ShellSigned(TV, TF, body=(BV, BF))
    sdt, _ = sh.query(pts)
    near = pts[:, 2] < float(TV[:, 2].max()) + 0.005
    bad = (db < min_body_mm) | (near & (sdt * 1000.0 < min_trousers_mm - 0.5) & (sdt * 1000.0 > -60.0))
    return np.unique(fid[bad]), pts[bad]


def split_faces(V, F, face_ids):
    """1 -> 3 split of each listed face at its centroid (a new vertex the solver can then move)."""
    V = [np.asarray(V, float)]
    F = np.asarray(F, np.int64)
    keep = np.ones(len(F), bool)
    keep[face_ids] = False
    new_v, new_f = [], []
    n0 = len(V[0])
    for k, f in enumerate(face_ids):
        a, b, c = F[f]
        new_v.append(V[0][[a, b, c]].mean(0))
        v = n0 + k
        new_f += [[a, b, v], [b, c, v], [c, a, v]]
    return np.vstack([V[0], np.array(new_v)]), np.vstack([F[keep], np.array(new_f, np.int64)]), np.r_[np.flatnonzero(keep), np.repeat(np.asarray(face_ids), 3)]


def solve_constraints(V, F, BV, BF, TV, TF, min_body_mm=2.2, min_trousers_mm=5.0, rounds=30, frozen=None, split_rounds=4):
    """ONE simultaneous solution instead of repair stages.  Every round evaluates ALL floors on the current vertices and moves each violator by the SUM of what its constraints ask (outward from the body, outward from the
    trousers); when the vertices are clear, the floors are re-evaluated at EDGE MIDPOINTS and FACE INTERIORS, the faces that fail there are split (a vertex where the surface actually violates) and the solver runs again.  Every
    move is a ledger step; the violated counts per round are returned (a conflict shows as a count that does not fall), and the remaining violating samples are the conflict loci."""
    from tools.phase import s6_ring as RG
    bo = HY.BodyOffset(BV, BF, per_face=6)
    sh = RG.ShellSigned(TV, TF, body=(BV, BF))
    X, Fc = V.copy(), np.asarray(F, np.int64)
    parent = np.arange(len(Fc))
    # the ledger follows the ORIGINAL vertices (new split vertices are recorded as moved from their creation point)
    total_path = np.zeros(len(X))
    net0 = X.copy()
    hist, splits = [], 0
    for sr in range(split_rounds + 1):
        for r in range(rounds):
            _, i = bo.tree.query(X)
            sdb = ((X - bo.S[i]) * bo.N[i]).sum(1) * 1000.0
            push = np.maximum(0.0, min_body_mm - sdb)[:, None] / 1000.0 * bo.N[i]
            sdt, nt = sh.query(X)
            sdt = sdt * 1000.0
            near = X[:, 2] < float(TV[:, 2].max()) + 0.005
            pt = np.where(near & (sdt > -60.0), np.maximum(0.0, min_trousers_mm - sdt), 0.0)[:, None] / 1000.0 * nt
            step = push + pt
            if frozen is not None:
                step[frozen[: len(step)]] = 0.0
            viol = np.linalg.norm(step, axis=1) > 1e-7
            hist.append(int(viol.sum()))
            if not viol.any():
                break
            X = X + step
            total_path[: len(step)] += np.linalg.norm(step, axis=1)
        bad_faces, pts = violating_samples(X, Fc, BV, BF, TV, TF, min_body_mm, min_trousers_mm)
        hist.append(("samples_violating", int(len(pts))))
        if not len(bad_faces) or sr == split_rounds:
            break
        X, Fc, par = split_faces(X, Fc, bad_faces[:4000])
        parent = parent[par]
        net0 = np.vstack([net0, X[len(net0):]])
        total_path = np.r_[total_path, np.zeros(len(X) - len(total_path))]
        splits += int(min(len(bad_faces), 4000))
    class _L:
        pass
    net = np.linalg.norm(X - net0, axis=1) * 1000.0
    return X, Fc, {"net_mm": net, "path_mm": total_path * 1000.0, "history": hist, "splits": splits, "remaining_violating_samples": pts[:20].tolist() if len(pts) else [], "parent": parent}


# ------------------------------------------------------------------ the pilot
def run(src, trousers_npz, out, p=P):
    from tools.phase import writer_gate
    t0 = time.time()
    src, out = Path(src), Path(out)
    writer_gate.begin("tools/phase/s6_sash_layers.py", region="garments-lower", candidate=str(out), derivation={"kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": sha256_file(Path(src) / "sash.source.npz")})
    out.mkdir(parents=True, exist_ok=True)
    alloc = BL.require_allocation("sash", BL.allocation_for("sash")["delivery_tris"])
    z = np.load(src / "sash.source.npz")
    sV, sF, sUV = z["V"].astype(np.float64), z["F"], z["UV"]
    b = np.load(BODY)
    BV, BF = b["V"].astype(np.float64), b["F"]
    tr = np.load(trousers_npz)
    TV, TF = tr["V"].astype(np.float64), tr["F"]
    parts = T.body_parts()
    tail = BV[parts["tail"]]
    tail_xy = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)[:2]
    W, inv, G = T.weld_map(sV, sF)
    own, oinfo, sd = classify(W, G, BV, BF, p)
    print("ownership", oinfo, "%.0fs" % (time.time() - t0), flush=True)
    # the band's outer wall samples from the source (band outer faces only: not the knot, not the drape, not the ropes)
    bf = np.flatnonzero(own == 1)
    tri = W[G[bf]]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    cnt = np.clip(np.ceil(area / (0.0015 ** 2)).astype(int), 1, 30)
    fi = np.repeat(np.arange(len(bf)), cnt)
    rng = np.random.default_rng(5)
    bary = rng.dirichlet([1, 1, 1], size=len(fi))
    outer_pts = np.einsum("nj,njd->nd", bary, tri[fi])
    ring = BodyRing(BV, BF, p["z_lo"], p["z_hi"])
    sec = oinfo["sector_deg"]
    th_range = (np.radians(sec[1]), np.radians(sec[0] + 360.0))          # the band covers the complement of the owned sector
    tail_th = float(np.arctan2(tail_xy[1] - ring.axis(0.88)[1], tail_xy[0] - ring.axis(0.88)[0]))
    bandV, bandF, binfo, rim_top = build_band(ring, outer_pts, th_range, p, tail_th)
    binfo["tail_direction_deg"] = float(np.degrees(tail_th))
    binfo["band_range_deg"] = [float(np.degrees(th_range[0])), float(np.degrees(th_range[1]))]
    print("band", binfo, "%d tris" % len(bandF), "%.0fs" % (time.time() - t0), flush=True)
    # owned drape: the generation's own cloth in the drape sector plus the rope components, closed (cut edges capped) and retopologised to its own budget
    of = np.flatnonzero(np.isin(own, (2, 4)))
    used, inv2 = np.unique(G[of].reshape(-1), return_inverse=True)
    hV, hF = W[used], inv2.reshape(-1, 3)
    hV, hF, nloops = cap_loops(hV, hF)
    print("owned region capped:", nloops, "loops;", len(hF), "faces", "%.0fs" % (time.time() - t0), flush=True)
    allowed = BL.allocation_for("sash")["delivery_tris"] - len(bandF)
    budget = int(min(p["owned_budget"], max(400, 0.7 * allowed)))
    oV, oF, oinfo2 = retopo_owned(hV, hF, budget)
    for _ in range(3):                                                 # the owned detail is a CLOSED solid: any loop the decimation left is capped, any fold removed, until the welded census is clean
        oV, oF, nl = cap_loops(oV, oF)
        Wo, _io, Go = T.weld_map(oV, oF)
        if SH.census(Go, expected=0)["pass"]:
            break
        oV, oF, _rm = SH.drop_nonmanifold(Wo, Go)
        oF, _fl = SH.fill_small_holes(oF, 12)
        oV, oF, _nc = RF.collapse_small_loops(oV, oF, 4)
        u_, i_ = np.unique(oF.reshape(-1), return_inverse=True)
        oV, oF = oV[u_], i_.reshape(-1, 3).astype(np.int32)
    print("owned detail: %d tris (allocation left %d)  %.0fs" % (len(oF), allowed, time.time() - t0), flush=True)
    # one object
    V = np.vstack([bandV, oV])
    F = np.vstack([bandF, oF + len(bandV)]).astype(np.int32)
    owner_face = np.r_[np.zeros(len(bandF), np.int8), np.full(len(oF), 3, np.int8)]
    owner_face[:len(bandF)] = 0                                        # 0 band (support+outer), 3 owned drape/knot/rope
    owner_face_env = np.where(owner_face == 0, 1, 3)                   # in the envelope gate the band is owner 1 (counted), the owned detail is excluded by ownership
    # simultaneous constraint solution (ONE solver: every floor at vertices, edge midpoints and face interiors, splitting where the surface itself violates)
    V1, F, sol = solve_constraints(V, F, BV, BF, TV, TF)
    owner_face = owner_face[sol["parent"]]
    nF0 = len(bandF) + len(oF)
    drop = nonmanifold_face_ids(V1, F)                                  # a fold or a doubled face the welded census sees: removed from the final faces (no vertex moves)
    if len(drop):
        keepf = np.ones(len(F), bool)
        keepf[drop] = False
        F, owner_face = F[keepf], owner_face[keepf]
    sol["dropped_nonmanifold_faces"] = int(len(drop))
    print("constraint history", sol["history"][:24], "splits", sol["splits"], "dropped non-manifold faces", len(drop), "%.0fs" % (time.time() - t0), flush=True)
    zones = DP.zones_for(V1, SH.boundary_loops(F), 0.935)
    net, path = sol["net_mm"], sol["path_mm"]
    lrep = {"cap_mm": T.PUSH_CAP_MM, "zones": {k: ({"vertices": int(m.sum()), "max_net_mm": float(net[m].max()), "max_path_mm": float(path[m].max()), "pass": bool(net[m].max() <= T.PUSH_CAP_MM and path[m].max() <= T.PUSH_CAP_MM)} if m.any() else {"vertices": 0, "pass": True})
                                                       for k, m in ((k, np.asarray(m)[: len(net)] if len(np.asarray(m)) >= len(net) else np.r_[np.asarray(m), np.zeros(len(net) - len(m), bool)]) for k, m in zones.items())}}
    lrep["pass"] = bool(all(z["pass"] for z in lrep["zones"].values()))
    lrep["steps"] = [{"stage": "simultaneous_solver", "history_head": [h for h in sol["history"][:12] if isinstance(h, int)]}]
    owner_face_env = np.where(owner_face == 0, 1, 3)
    rec = validate_final(V1, F, owner_face_env, rim_top, BV, BF, TV, TF, alloc["delivery_tris"], parts, source_outer=(W, G[bf]), ledger_report=lrep, tail_xy=tail_xy, owned_sector=oinfo["sector_deg"])
    # fidelity of the owned detail against its own source (the same exact instrument as R6)
    ofid = oinfo2["fidelity"]
    rec["R6_owned_fidelity"] = {**{k: ofid[k] for k in ("p95_mm", "max_mm") if k in ofid}, "pass": bool(ofid["p95_mm"] <= 1.5 and ofid["max_mm"] <= 4.0), "note": "owned drape/knot/rope retopology error vs its fitted source"}
    rec["gates"]["R6_owned_fidelity"] = rec["R6_owned_fidelity"]["pass"]
    rec["green"] = bool(all(rec["gates"].values()))
    # the standard piece layout, so the existing bake/finalize/board verbs run unchanged
    npz = out / "sash.npz"
    np.savez(npz, V=V1.astype(np.float32), F=F, UV=np.zeros((len(V1), 2), np.float32))
    np.savez(out / "sash.prefit.npz", V=V1.astype(np.float32), F=F)
    np.savez(out / "sash.source.npz", V=sV.astype(np.float32), F=sF, UV=sUV)
    (out / "sash_source_albedo.png").write_bytes((src / "sash_source_albedo.png").read_bytes())
    receipt = {"schema": "af-derivation-receipt/1", "piece": "sash", "kind": "SOURCE_SURFACE_RETOPOLOGY", "route": "AC-3 semantic-layer pilot (tools/phase/s6_sash_layers.py)", "source_dir": str(src).replace("\\", "/"),
               "source_sha256": sha256_file(src / "sash.source.npz"), "trousers_envelope": str(trousers_npz).replace("\\", "/"), "trousers_envelope_sha256": sha256_file(trousers_npz), "ownership": oinfo, "band": binfo, "owned": {k: v for k, v in oinfo2.items() if k != "fidelity"},
               "params": p, "triangles": int(len(F)), "triangles_band": int(len(bandF)), "triangles_owned": int(len(oF)), "allocation": alloc["delivery_tris"], "correspondence": {**ofid, "tolerance_mm": 1.5, "max_tolerance_mm": 4.0, "pass": rec["R6_owned_fidelity"]["pass"]},
               "fit": {"displacement": lrep, "constraint_history": sol["history"][:40], "splits": sol["splits"], "required_push_max_mm": 0.0, "applied_displacement_max_mm": float(sol["net_mm"].max())}, "rim_census": rec["R1_closed_solids"],
               "npz_sha256": sha256_file(npz), "elapsed_s": round(time.time() - t0, 1)}
    (out / "sash.derivation.json").write_text(json.dumps(receipt, indent=1, default=float), encoding="utf-8", newline="\n")
    (out / "sash.pilot-detectors.json").write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8", newline="\n")
    np.save(out / "owner_face.npy", owner_face)
    print(json.dumps({"gates": rec["gates"], "green": rec["green"], "triangles": int(len(F))}, indent=1), flush=True)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="a ring-route source directory (sash.source.npz, sash_source_albedo.png) with the drape already placed over the trousers")
    ap.add_argument("--trousers", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return run(a.src, a.trousers, a.out)


if __name__ == "__main__":
    main()
