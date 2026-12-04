"""S6-T f3: CONSTRUCTED waistband extension of the trousers (provisional).

The generation's own trouser rim is hidden under its sash wrap, and the wrap is a separate toggleable piece (the sash).  The trousers must reach the waistband landmark on their own, so between the cut rim (the lowest
point of the wrap) and `z_rim` the surface is BUILT here: rows extruded from the rim loop, each held at the body offset (3.8 mm) by a HORIZONTAL projection (the rim stays planar), the rows smoothed along themselves, UVs pointing
at one plain-green patch of the generation's own albedo (a plain waistband, no lattice, no sash fabric, no rope).  Every constructed face is labelled PROVISIONAL in the receipt (provisional_faces) and is an appearance
decision for Gary.

Assumptions/limits: the rim loop is one simple cycle above z 0.9; the body is star-shaped enough about the vertical that a horizontal projection finds the offset (checked: residual reported); the waist plateau
(1.02-1.14 on this body) is near-vertical, so a vertical extrusion is a fair first guess.  The plain patch is chosen by colour statistics of the removed wrap and must be re-chosen per generation.
"""
from __future__ import annotations

import numpy as np

from tools.phase import s6_shell as SH


def _taubin(p, iters, lam=0.5, mu=-0.53):
    for _ in range(iters):
        for k in (lam, mu):
            p = p + k * (0.5 * (np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)) - p)
    return p


def _project_horizontal(P, bo, off_m, passes=4):
    """Move each point along the horizontal part of the body normal until its signed standoff is off_m (z untouched)."""
    P = P.copy()
    for _ in range(passes):
        _, i = bo.tree.query(P)
        N = bo.N[i]
        sd = ((P - bo.S[i]) * N).sum(1)
        nh = np.hypot(N[:, 0], N[:, 1])
        ok = nh > 0.3
        t = np.where(ok, np.clip((off_m - sd) / np.maximum(nh, 1e-6), -0.015, 0.015), 0.0)
        P[:, 0] += t * N[:, 0] / np.maximum(nh, 1e-6)
        P[:, 1] += t * N[:, 1] / np.maximum(nh, 1e-6)
    _, i = bo.tree.query(P)
    sd = ((P - bo.S[i]) * bo.N[i]).sum(1)
    return P, sd


def plain_uv(UV, F, C, tex, z_lo, z_hi, patch=9):
    """UV (u, v) of a plain patch of the generation's albedo: among faces whose centroid lies in [z_lo, z_hi] (the removed wrap), the lowest-variance patches; the one nearest the median colour of those wins."""
    a = np.asarray(tex.convert("RGB"), np.float32) / 255.0
    H, W = a.shape[:2]
    sel = np.flatnonzero((C[:, 2] >= z_lo) & (C[:, 2] <= z_hi))
    if len(sel) == 0:
        raise RuntimeError("no wrap faces between %.3f and %.3f to take a plain patch from" % (z_lo, z_hi))
    sel = sel[:: max(1, len(sel) // 3000)]
    uv = UV[F[sel]].mean(1)
    px = np.clip((uv[:, 0] * (W - 1)).astype(int), patch, W - 1 - patch)
    py = np.clip(((1.0 - uv[:, 1]) * (H - 1)).astype(int), patch, H - 1 - patch)
    sd, mean = np.zeros(len(sel)), np.zeros((len(sel), 3))
    for k in range(len(sel)):
        w = a[py[k] - patch:py[k] + patch + 1, px[k] - patch:px[k] + patch + 1].reshape(-1, 3)
        sd[k], mean[k] = float(w.std(0).mean()), w.mean(0)
    good = sd <= np.percentile(sd, 20)
    med = np.median(mean[good], axis=0)
    j = np.flatnonzero(good)[np.argmin(np.linalg.norm(mean[good] - med, axis=1))]
    return uv[j], {"patch_rgb": [float(x) for x in mean[j]], "patch_std": float(sd[j]), "wrap_faces_sampled": int(len(sel))}


def build_strip(Ws, Fh, bo, z_rim, off_m, row_m=0.008, z_min_loop=0.9):
    """Rows from the top rim loop of the welded open shell (Ws, Fh) up to z_rim.  Returns (Ws', Fh', info, strip) where strip = {rows: (n+1, L, 3) positions (row 0 = the existing rim), tris: (T, 3) indices
    into rows.reshape(-1, 3)} (the source-npz domain)."""
    loops = [l for l in SH.boundary_loops(Fh) if len(l) >= 8 and Ws[l][:, 2].mean() > z_min_loop]
    if not loops:
        raise RuntimeError("waist extension: no rim loop above z %.2f" % z_min_loop)
    loops.sort(key=len, reverse=True)
    others = [{"n": len(l), "z": float(Ws[l][:, 2].mean())} for l in loops[1:]]      # a closed hole above 0.9 (tail port) is not the waist rim; reported, not extended
    loop = np.asarray(loops[0], np.int64)
    L = len(loop)
    directed = set()
    for f in Fh:
        directed.update(((int(f[0]), int(f[1])), (int(f[1]), int(f[2])), (int(f[2]), int(f[0]))))
    rev = (int(loop[0]), int(loop[1])) in directed
    p0 = Ws[loop].astype(float)
    ext = float(z_rim - p0[:, 2].min())
    n = max(2, int(np.ceil(ext / row_m)))
    rows = [p0]
    for k in range(1, n + 1):
        t = k / n
        P = p0.copy()
        P[:, 2] = p0[:, 2] + (z_rim - p0[:, 2]) * t
        P, _ = _project_horizontal(P, bo, off_m)
        P[:, :2] = _taubin(P[:, :2].copy(), int(round(60 * t)))               # rows smooth toward the top; the top row is the planar, smooth waist rim
        P, sd = _project_horizontal(P, bo, off_m)
        rows.append(P)
    rows = np.stack(rows)                                                      # (n+1, L, 3)
    idx = np.arange((n + 1) * L).reshape(n + 1, L)
    tris = []
    for k in range(n):
        a0, b0 = idx[k], np.roll(idx[k], -1)
        a1, b1 = idx[k + 1], np.roll(idx[k + 1], -1)
        if rev:
            tris += [np.stack([b0, a0, a1], 1), np.stack([b0, a1, b1], 1)]
        else:
            tris += [np.stack([a0, b0, b1], 1), np.stack([a0, b1, a1], 1)]
    tris = np.concatenate(tris)
    # welded domain: row 0 is the existing loop, rows 1..n are new vertices appended to Ws
    base = len(Ws)
    wid = np.concatenate([loop, base + np.arange(n * L)])
    Ws2 = np.vstack([Ws, rows[1:].reshape(-1, 3)])
    Fh2 = np.vstack([Fh, wid[tris].astype(Fh.dtype)])
    _, i = bo.tree.query(rows[-1])
    sd_top = ((rows[-1] - bo.S[i]) * bo.N[i]).sum(1) * 1000.0
    info = {"rim_loop_vertices": int(L), "rows": int(n), "row_m": row_m, "z_rim": float(z_rim), "z_cut_min": float(p0[:, 2].min()), "z_cut_max": float(p0[:, 2].max()), "faces_added": int(len(tris)),
            "top_row_z": [float(rows[-1][:, 2].min()), float(rows[-1][:, 2].max())], "top_row_standoff_mm": [float(sd_top.min()), float(np.median(sd_top)), float(sd_top.max())], "other_loops_above_zmin": others, "label": "PROVISIONAL (constructed, not generated)"}
    return Ws2, Fh2, info, {"rows": rows, "tris": tris}


def fill_high_holes(Ws, Fh, max_edges=64, z_min=0.95):
    """Close an island hole just under the waist rim (a remnant of the band cut, 42 edges on this generation) by a triangle fan.  Only loops with 40 < n <= max_edges and mean z above z_min: the tail port (a designed hole,
    z about 0.90) and the pinholes the ordinary fill already closed are not touched.  Returns (Fh', [{n, z}])."""
    directed = set()
    for f in Fh:
        directed.update(((int(f[0]), int(f[1])), (int(f[1]), int(f[2])), (int(f[2]), int(f[0]))))
    add, done = [], []
    for l in SH.boundary_loops(Fh):
        if 40 < len(l) <= max_edges and Ws[l][:, 2].mean() > z_min:
            l = list(l)
            if (l[0], l[1]) in directed:
                l = l[::-1]
            for i in range(1, len(l) - 1):
                add.append([l[0], l[i], l[i + 1]])
            done.append({"n": len(l), "z": float(Ws[l][:, 2].mean())})
    if add:
        Fh = np.vstack([Fh, np.array(add, Fh.dtype)])
    return Fh, done


# ---- f4: the strip CONTINUES THE LATTICE -------------------------------------------------------------------------------------------------------------------------------------------------------------------
# (Sculpt Master order 2026-10-24: the PROVISIONAL strip must be textured to continue the diamond lattice, continuous at the seam; no sash fabric, rope or gold sash geometry.)
# The generation's atlas is a patchwork of tiny islands (no island continues above the cut: above it the surface is the removed sash wrap), so the UVs cannot be extrapolated.  Instead the strip gets its OWN texture patch,
# appended below the atlas (the atlas canvas grows downward; existing UVs are rescaled, no texel of the generation is changed or overwritten), and each texel of the patch takes the colour of the generation's surface exactly
# m*h BELOW it, h being the lattice's vertical period (the lattice is invariant under a vertical shift by one period) and m the smallest integer that puts the sampled point under the cut.  Nothing above the cut is read, so no sash
# fabric can enter.  h is chosen by the seam itself: the period at which the colour just above the cut (shifted down by h) best matches the colour just below it, over all columns.
# Assumptions/limits: the lattice is locally vertical-translation-periodic (true of a diamond lattice with vertical node rows, measured plateau 0.041-0.049 m on this generation, nodes ~46 mm apart); a column over a trim flap
# continues the TRIM (it is texture on the wall), not the lattice; the sampled colour is the nearest source face's centroid UV (faces are ~1 mm).  The strip stays PROVISIONAL (constructed, not generated).
def _sample_tex(arr, uv):
    H, W = arr.shape[:2]
    x = np.clip(uv[:, 0] * (W - 1), 0, W - 1.001)
    y = np.clip((1.0 - uv[:, 1]) * (H - 1), 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return (arr[y0, x0] * (1 - fx) * (1 - fy) + arr[y0, x0 + 1] * fx * (1 - fy) + arr[y0 + 1, x0] * (1 - fx) * fy + arr[y0 + 1, x0 + 1] * fx * fy)


class _Lookup:
    """Colour of the generation's surface at 3D points (nearest face centroid, barycentric of the projected point)."""

    def __init__(self, V, F, UV, tex_arr, z_min=0.80):
        from scipy.spatial import cKDTree
        C = V[F].mean(1)
        sel = np.flatnonzero(C[:, 2] > z_min)
        self.F, self.V, self.UV, self.arr, self.sel = F[sel], V, UV, tex_arr, sel
        self.tree = cKDTree(C[sel])

    def colour(self, Q):
        d, i = self.tree.query(Q)
        f = self.F[i]
        a, b, c = self.V[f[:, 0]], self.V[f[:, 1]], self.V[f[:, 2]]
        v0, v1, v2 = b - a, c - a, Q - a
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
        d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
        v = (d11 * d20 - d01 * d21) / den
        w = (d00 * d21 - d01 * d20) / den
        u = 1.0 - v - w
        bary = np.clip(np.stack([u, v, w], 1), 0.0, 1.0)
        bary /= np.maximum(bary.sum(1, keepdims=True), 1e-9)
        uv = (self.UV[f] * bary[:, :, None]).sum(1)
        return _sample_tex(self.arr, uv), d


def lattice_strip(strip, V, F, UV, tex, h_range=(0.040, 0.052), h_step=0.0005, texel_rows_per_row=16, pad=4):
    """strip: {rows (n+1, L, 3), tris (T, 3) into rows.reshape(-1, 3)}; V, F, UV the generation faces' source arrays (orig vertex domain); tex a PIL image.
    Returns dict: V (strip vertices incl. the duplicate seam column), F (strip tris, source-domain indices starting at 0), UV (for the strip vertices, in the EXTENDED atlas), UV_gen (the generation UV rescaled to the extended atlas),
    tex (PIL, extended), info."""
    from PIL import Image
    rows, tris = strip["rows"], strip["tris"]
    n1, L, _ = rows.shape
    n = n1 - 1
    arr = np.asarray(tex.convert("RGB"), np.float32)
    H0, W0 = arr.shape[:2]
    lk = _Lookup(V, F, UV, arr)
    # seam column: the loop closes, the texture must not wrap inside one quad
    rows2 = np.concatenate([rows, rows[:, :1]], axis=1)
    old_k, old_j = np.divmod(tris.reshape(-1), L)
    tj = old_j.reshape(-1, 3)
    wrap = (tj.min(1) == 0) & (tj.max(1) == L - 1)
    nj = np.where(wrap[:, None] & (tj == 0), L, tj)
    new_tris = (old_k.reshape(-1, 3) * (L + 1) + nj).astype(np.int64)
    # period from the seam
    z_cut = rows[0][:, 2]
    cols = np.arange(0, L, 2)
    P0 = rows[0][cols]
    below = lk.colour(P0 - np.array([0, 0, 0.0015]))[0]
    best = None
    costs = []
    for h in np.arange(h_range[0], h_range[1] + 1e-9, h_step):
        above = lk.colour(P0 - np.array([0, 0, h - 0.0015]))[0]
        c = float(np.abs(above - below).mean())
        costs.append((round(float(h), 4), round(c, 2)))
        if best is None or c < best[1]:
            best = (float(h), c)
    h = best[0]
    # the patch
    Hp = n * texel_rows_per_row
    Hn = H0 + pad + Hp + pad
    out = np.zeros((Hn, W0, 3), np.float32)
    out[:H0] = arr
    xs = (np.arange(W0) + 0.5) / W0 * L                     # column coordinate
    j0 = np.clip(np.floor(xs).astype(int), 0, L - 1)
    fj = (xs - j0)[:, None]
    ys = (np.arange(Hp) + 0.5) / Hp * n                     # row coordinate (0 = z_cut, n = rim); image row 0 of the patch is the TOP of the strip
    cont_cost = []
    for r_img in range(Hp):
        kk = n - ys[r_img]
        k0 = int(np.clip(np.floor(kk), 0, n - 1))
        fk = kk - k0
        a = rows2[k0][j0] * (1 - fj) + rows2[k0][j0 + 1] * fj
        b = rows2[k0 + 1][j0] * (1 - fj) + rows2[k0 + 1][j0 + 1] * fj
        P = a * (1 - fk) + b * fk
        zc = z_cut[j0] * (1 - fj[:, 0]) + z_cut[np.minimum(j0 + 1, L - 1)] * fj[:, 0]
        m = np.maximum(np.ceil((P[:, 2] - zc + 0.004) / h), 1.0)
        Q = P.copy()
        Q[:, 2] = P[:, 2] - m * h
        col, dist = lk.colour(Q)
        out[H0 + pad + r_img] = col
    out[H0:H0 + pad] = out[H0 + pad]
    out[H0 + pad + Hp:] = out[H0 + pad + Hp - 1]
    tex2 = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    # UVs: strip vertex (k, j): u = j/L, image row of the strip row k (k = n at the top of the patch)
    kk_, jj_ = np.divmod(np.arange(n1 * (L + 1)), L + 1)
    u = jj_ / L
    yv = H0 + pad + (n - kk_) / n * Hp
    uv_strip = np.stack([u, 1.0 - yv / Hn], 1).astype(np.float32)
    uv_gen = UV.copy()
    uv_gen[:, 1] = 1.0 - (1.0 - UV[:, 1]) * H0 / Hn
    info = {"period_m": h, "period_cost": best[1], "period_scan": costs, "patch_px": [int(W0), int(Hp)], "atlas_px": [int(W0), int(Hn)], "colour_source": "generation surface m*period below each texel (nothing above the cut is read)",
            "label": "PROVISIONAL (constructed, not generated); lattice continued by periodic extension"}
    return {"V": rows2.reshape(-1, 3), "F": new_tris, "UV": uv_strip, "UV_gen": uv_gen, "tex": tex2, "info": info}
