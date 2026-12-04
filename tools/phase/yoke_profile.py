"""Pure-numpy construction of a rigid, rolled-rim, tiered YOKE collar (a gorget that is a solid plate with rolled rims and ridge rings, not a drape laid on the body).  No bpy, no scipy, no avatar names or coordinates: every
proportion comes from `params` (product-bound; for Lord Z `avatar-projects/lord-z/ship/finish-inputs.json`, measured from the Gary-approved pack sheets B1_collar / C_collar_fitted / D_collar_closeup).

    build_yoke(BV, BF, neck_origin, params) -> {"shell": (V, F), "bezels": (V, F), "gems": (V, F), "report": {...}}

WHY (the delivered collar failed the pack in three measurable ways): it was a 1.6 mm height-field SHEET (no volume, so the pack's thick rolled rims could not exist), its inner rim followed a body search at the neck-base HEIGHT (so it dipped to the chest in a V at the front instead of ringing the neck base all round), and
its bezels were flat.  Here the inner rim sits on the neck COLUMN (the per-azimuth neck radius measured in a slab above the neck-base height, so the chest cannot pull it outward), the plate is a smooth rigid support surface (dilated body height field, smoothed, then lifted to keep the clearance), the cross-section is a CLOSED OUTLINE
(rolled inner rim, flat plate with raised ridge rings between tiers, rolled outer rim, underside), swept around the neck, and the gems are raised pyramids in diamond bezels.

Geometry conventions: z up; azimuth phi = atan2(y - cy, x - cx); `params["front_azimuth"]` is the azimuth of the front (default -pi/2, i.e. -y).  Lengths in `params` are millimetres; V is returned in the units of BV (metres)."""
from __future__ import annotations

import math

import numpy as np

DEFAULTS = {
    "segments": 64,                 # steps around the neck
    "front_azimuth": -math.pi / 2,
    "neck_slab_mm": [12.0, 45.0],   # slab above the neck-base height in which the neck column radius is measured
    "neck_percentile": 20.0,        # the neck column is the NEAR (innermost) skin in the slab: a low percentile of radius
    "rim_wall_window_mm": 28.0,     # how far outside the slab radius the neck wall is searched at the rim height
    "support_mask_margin_mm": 4.0,  # cells within the neck column radius plus this are not support
    "neck_gap_mm": 3.0,             # inner edge of the rolled rim stands this far off the neck column
    "width_front_mm": 86.0,         # band width (radial, across the tiers) at the front and over the shoulders
    "width_side_mm": 104.0,
    "width_smooth_passes": 1,       # circular smoothing of the band width around the neck
    "plate_mm": 3.0,                # plate thickness
    "rim_diameter_mm": 8.0,         # rolled rim tube diameter
    "ridge_height_mm": 2.4,         # ridge rings stand this far above the plate
    "ridge_radius_mm": 2.6,
    "tiers": 3,
    "clearance_mm": 3.0,            # underside clearance above the body support surface
    "support_smooth_passes": 16,
    "support_dilate_cells": 5,
    "cell_mm": 4.0,
    "r0_mm": 30.0,
    "zmax_offset_mm": 18.0,         # body surface above neck-base + this is the jaw/neck: excluded from the support field
    "rim_arc_points": 7,
    "ridge_arc_points": 4,
    # opt-in (absent = previous behaviour): "rigid_fit": {...} (see _rigid_fit), "rim_fourier_order": K, gems["half_diagonal_across_mm"]
    "gems": {"count": 13, "arc": 1.45, "half_diagonal_mm": 8.5, "rim_mm": 1.5, "bezel_height_mm": 2.4, "gem_height_mm": 3.2},
}


def _merged(params):
    p = dict(DEFAULTS)
    p.update(params or {})
    g = dict(DEFAULTS["gems"])
    g.update((params or {}).get("gems", {}))
    p["gems"] = g
    return p


def _sample_surface(BV, BF, per_face=4, seed=5):
    rng = np.random.default_rng(seed)
    bary = rng.dirichlet([1, 1, 1], size=(len(BF), per_face))
    return np.vstack([BV, np.einsum("nkj,njd->nkd", bary, BV[BF]).reshape(-1, 3)])


def support_field(BV, BF, c, p):
    """Polar height field of the body around the neck axis, below the jaw: H[az, r] = highest surface point in the cell (NaN where none), plus the radial axis."""
    segs = p["segments"]
    cell, r0 = p["cell_mm"] / 1000.0, p["r0_mm"] / 1000.0
    r_max = r0 + cell * 80
    P = _sample_surface(BV, BF)
    zmax = c[2] + p["zmax_offset_mm"] / 1000.0
    P = P[(P[:, 2] < zmax) & (P[:, 2] > c[2] - 0.25)]
    rel = P[:, :2] - c[:2]
    r = np.linalg.norm(rel, axis=1)
    a = np.arctan2(rel[:, 1], rel[:, 0]) % (2 * math.pi)
    ai = (a / (2 * math.pi) * segs).astype(int) % segs
    ri = ((r - r0) / cell).astype(int)
    nr = int((r_max - r0) / cell)
    ok = (ri >= 0) & (ri < nr)
    H = np.full((segs, nr), -9.0)
    np.maximum.at(H, (ai[ok], ri[ok]), P[ok, 2])
    H = np.where(H < c[2] - 0.25, np.nan, H)
    rs = r0 + cell * (np.arange(nr) + 0.5)
    return H, rs


def refine_centre(BV, BF, c, p):
    """The neck axis is not where the anchor says (the neck cross-section is offset and elliptical): iterate the xy centre to the mean of the nearest-skin contour points of the slab (16 azimuth bins), so the polar frame, the inner rim and the support field are centred on the real neck column."""
    c = np.asarray(c, float).copy()
    lo, hi = p["neck_slab_mm"][0] / 1000.0, p["neck_slab_mm"][1] / 1000.0
    P = _sample_surface(BV, BF, per_face=6)
    z0 = c[2]
    P = P[(P[:, 2] > z0 + lo) & (P[:, 2] < z0 + hi)]
    for _ in range(8):
        rel = P[:, :2] - c[:2]
        r = np.linalg.norm(rel, axis=1)
        keep = r < 1.6 * np.median(r)
        a = np.arctan2(rel[:, 1], rel[:, 0]) % (2 * math.pi)
        bins = (a / (2 * math.pi) * 16).astype(int) % 16
        pts = []
        for b in range(16):
            sel = keep & (bins == b)
            if sel.any():
                q = np.flatnonzero(sel)
                j = q[np.argsort(r[q])[: max(1, len(q) // 10)]]
                pts.append(P[j, :2].mean(axis=0))
        c[:2] = np.mean(pts, axis=0)
    return c


def neck_radius(BV, BF, c, p):
    """Per-azimuth radius of the neck COLUMN: the near-surface radius of the body inside the slab, circularly smoothed.  The chest cannot enter this slab, so the inner rim rings the neck all round."""
    segs = p["segments"]
    lo, hi = p["neck_slab_mm"][0] / 1000.0, p["neck_slab_mm"][1] / 1000.0
    P = _sample_surface(BV, BF, per_face=6)
    P = P[(P[:, 2] > c[2] + lo) & (P[:, 2] < c[2] + hi)]
    rel = P[:, :2] - c[:2]
    r = np.linalg.norm(rel, axis=1)
    a = np.arctan2(rel[:, 1], rel[:, 0]) % (2 * math.pi)
    ai = (a / (2 * math.pi) * segs).astype(int) % segs
    # the neck column is the NEAR surface: a low percentile of radius (a cap at 1.6x the median radius removes chest/shoulder points)
    cap = 1.6 * np.median(r)
    keep = r < cap
    out = np.zeros(segs)
    for i in range(segs):
        sel = keep & (ai == i)
        out[i] = np.percentile(r[sel], float(p["neck_percentile"])) if sel.any() else np.nan
    if np.isnan(out).any():
        idx = np.flatnonzero(~np.isnan(out))
        out = np.interp(np.arange(segs), idx, out[idx], period=segs)
    for _ in range(4):
        out = 0.25 * np.roll(out, 1) + 0.5 * out + 0.25 * np.roll(out, -1)
    return out


def _support_surface(BV, BF, c, p):
    H, rs = support_field(BV, BF, c, p)
    segs, nr = H.shape
    # the neck COLUMN is not a support for the plate (it would make the rim ride up the neck like a choker): mask every cell inside the neck radius (+ a small margin) so the support under the inner rim is the shoulder/neck-base surface just outside it
    r_col = neck_radius(BV, BF, c, p)
    for i in range(segs):
        H[i, rs < r_col[i] + p["support_mask_margin_mm"] / 1000.0] = np.nan
    for i in range(segs):
        ok = np.isfinite(H[i])
        if ok.sum() >= 2:
            H[i] = np.interp(np.arange(nr), np.flatnonzero(ok), H[i, ok])
    bad = np.flatnonzero(~np.isfinite(H).all(axis=1))
    for i in bad:
        for d in range(1, segs):
            j = (i + d) % segs
            if j not in bad:
                H[i] = H[j]
                break
    k = int(p["support_dilate_cells"])
    Hd = H.copy()
    for j in range(nr):
        Hd[:, j] = H[:, max(0, j - k):j + k + 1].max(axis=1)
    Hs = Hd.copy()
    for _ in range(int(p["support_smooth_passes"])):
        Hs = (np.roll(Hs, 1, axis=0) + 2 * Hs + np.roll(Hs, -1, axis=0)) / 4.0
    for _ in range(3):
        Hs = np.stack([np.convolve(np.r_[Hs[i, :2][::-1], Hs[i], Hs[i, -2:][::-1]], np.ones(5) / 5, mode="valid") for i in range(segs)])
    # lift so the smooth plate never dips under the dilated body: the support is the larger of the two, then lightly smoothed again and re-floored
    S = np.maximum(Hs, Hd)
    for _ in range(4):
        S = (np.roll(S, 1, axis=0) + 2 * S + np.roll(S, -1, axis=0)) / 4.0
        S = np.maximum(S, Hd)
    if p.get("rigid_fit"):
        kr = int(p["rigid_fit"].get("dilate_cells", k))     # a rigid plate does not need the wide dilation that keeps a body-following one off steep walls
        Hr = H.copy()
        for j in range(nr):
            Hr[:, j] = H[:, max(0, j - kr):j + kr + 1].max(axis=1)
        S = _rigid_fit(Hr, rs, r_col, p)
    return S + p["clearance_mm"] / 1000.0, rs, H


def _rigid_fit(Hd, rs, r_col, p):
    """OPT-IN (`params["rigid_fit"] = {"fourier_order": K, "radial_degree": D, "band_margin_mm": m, "envelope_iterations": n}`): replace the smoothed body-following support by a RIGID one -- a low-order surface (Fourier order K around the
    neck, polynomial degree D across the band) fitted to the dilated body height field inside the band and then lifted as a whole until it is nowhere under that field.  A metal collar is one stiff plate: it rests on the high points
    (trapezius, clavicles) and stands off the hollows; the default support follows every bump of the chest, which is what makes the plate, its rims and its ridge rings wavy.  The envelope iterations weight cells where the body is above
    the fit more heavily, so the plate settles onto the high points instead of floating at the mean.  Clearance is still proved afterwards by the writer against the body's triangles; this only chooses the shape."""
    rf = dict(p["rigid_fit"])
    K, D = int(rf.get("fourier_order", 2)), int(rf.get("radial_degree", 2))
    segs, nr = Hd.shape
    az = 2 * math.pi * np.arange(segs) / segs
    lo = r_col + p["support_mask_margin_mm"] / 1000.0
    hi = lo + (max(p["width_front_mm"], p["width_side_mm"]) + float(rf.get("band_margin_mm", 15.0))) / 1000.0
    band = (rs[None, :] >= lo[:, None]) & (rs[None, :] <= hi[:, None]) & np.isfinite(Hd)
    rr = (rs - rs[band.any(axis=0)].mean()) / 0.1
    cols = []
    for d in range(D + 1):
        for k in range(K + 1):
            cols.append(np.cos(k * az)[:, None] * (rr ** d)[None, :])
            if k:
                cols.append(np.sin(k * az)[:, None] * (rr ** d)[None, :])
    A = np.stack([c_.ravel() for c_ in cols], axis=1)
    m = band.ravel()
    y = np.where(np.isfinite(Hd), Hd, 0.0).ravel()
    w = np.ones(int(m.sum()))
    for _ in range(1 + int(rf.get("envelope_iterations", 6))):
        coef, *_ = np.linalg.lstsq(A[m] * w[:, None], y[m] * w, rcond=None)
        res = y[m] - A[m] @ coef
        w = np.where(res > 0, float(rf.get("envelope_weight", 4.0)), 1.0)
    fit = (A @ coef).reshape(segs, nr)
    # lift the whole plate until `lift_percentile` of the band is clear; where the body still stands above it (a few high points), the plate yields locally and smoothly instead of the whole collar floating
    S = fit + float(np.percentile((Hd - fit)[band], float(rf.get("lift_percentile", 100.0))))
    floor = np.where(np.isfinite(Hd), Hd, -9.0)
    S = np.maximum(S, floor)
    for _ in range(int(rf.get("yield_smooth_passes", 6))):
        S = (np.roll(S, 1, axis=0) + 2 * S + np.roll(S, -1, axis=0)) / 4.0
        S[:, 1:-1] = (S[:, :-2] + 2 * S[:, 1:-1] + S[:, 2:]) / 4.0
        S = np.maximum(S, floor)
    return S


def outline(width_mm, p):
    """Closed cross-section (w, h) in millimetres, w across the band from the inner edge (0) to the outer edge (width), h up from the plate underside (0); counter-clockwise: underside inner -> around the inner rim -> top with ridge rings
    -> around the outer rim -> underside outer -> back along the underside."""
    W, t = float(width_mm), float(p["plate_mm"])
    rr = p["rim_diameter_mm"] / 2.0
    gr, gh = float(p["ridge_radius_mm"]), float(p["ridge_height_mm"])
    na, nb = int(p["rim_arc_points"]), int(p["ridge_arc_points"])
    pts = []
    # inner rim: tube centre (rr, rr); from the bottom (angle -90) round the OUTER-facing left side (180) to the top (90)
    for a in np.linspace(-math.pi / 2, -math.pi * 1.5, na):
        pts.append((rr + rr * math.cos(a), rr + rr * math.sin(a)))
    # from the top of the rim down onto the plate
    pts.append((2 * rr + 1.0, t + 0.6))
    # ridge rings between tiers (half circles standing on the plate top)
    tiers = int(p["tiers"])
    for k in range(1, tiers):
        w0 = W * k / tiers
        pts.append((w0 - gr - 1.0, t))
        for a in np.linspace(math.pi, 0.0, nb):
            pts.append((w0 + gr * math.cos(a), t + gh * math.sin(a)))
        pts.append((w0 + gr + 1.0, t))
    pts.append((W - 2 * rr - 1.0, t + 0.6))
    # outer rim: tube centre (W - rr, rr); from the top (90) round the outside (0) to the bottom (-90)
    for a in np.linspace(math.pi / 2, -math.pi / 2, na):
        pts.append((W - rr + rr * math.cos(a), rr + rr * math.sin(a)))
    # underside back to the start: two interior points
    pts.append((W - rr - (W - 2 * rr) / 3.0, 0.0))
    pts.append((rr + (W - 2 * rr) / 3.0, 0.0))
    return np.array(pts)


def _interp_polar(S, rs, az_i, r, segs):
    nr = S.shape[1]
    jf = np.clip((r - rs[0]) / (rs[1] - rs[0]), 0, nr - 1.001)
    j0 = int(jf)
    f = jf - j0
    return (1 - f) * S[az_i, j0] + f * S[az_i, j0 + 1]


def neck_radius_at_rim(BV, BF, c, S, rs, r0_neck, p):
    """Refine the per-azimuth neck radius where the rim ACTUALLY stands: the rolled rim is `rim_diameter_mm` tall above the support surface, and the neck skin is wider at its top than in the measuring slab.  For each azimuth take the body skin in the height band of the rim and
    in a radial window just outside the slab radius, and widen the radius to the farthest such skin point (the neck's outer wall at that height); the rim then stands `neck_gap_mm` outside it."""
    segs = len(r0_neck)
    P = _sample_surface(BV, BF, per_face=6)
    rel = P[:, :2] - c[:2]
    r = np.linalg.norm(rel, axis=1)
    a = np.arctan2(rel[:, 1], rel[:, 0]) % (2 * math.pi)
    ai = (a / (2 * math.pi) * segs).astype(int) % segs
    # use a +-1 azimuth-bin neighbourhood so a thin gap in the vertex sampling does not hide the wall
    out = r0_neck.copy()
    rim_h = (p["rim_diameter_mm"] + p["plate_mm"]) / 1000.0
    win = p["rim_wall_window_mm"] / 1000.0
    for i in range(segs):
        z_s = _interp_polar(S, rs, i, r0_neck[i], segs)
        z_lo, z_hi = z_s - 0.004, z_s + rim_h + 0.004
        sel = ((ai == i) | (ai == (i + 1) % segs) | (ai == (i - 1) % segs)) & (P[:, 2] >= z_lo) & (P[:, 2] <= z_hi) & (r >= r0_neck[i] - 0.01) & (r <= r0_neck[i] + win)
        if sel.any():
            out[i] = max(out[i], float(np.percentile(r[sel], 98)))
    for _ in range(2):
        out = np.maximum(out, 0.25 * np.roll(out, 1) + 0.5 * out + 0.25 * np.roll(out, -1))
    return out


def build_yoke(BV, BF, neck_origin, params=None):
    p = _merged(params)
    c = refine_centre(np.asarray(BV, float), np.asarray(BF, int), np.asarray(neck_origin, float), p)
    segs = p["segments"]
    S, rs, H = _support_surface(np.asarray(BV, float), np.asarray(BF, int), c, p)
    r_neck = neck_radius(BV, BF, c, p)
    r_neck = neck_radius_at_rim(np.asarray(BV, float), np.asarray(BF, int), c, S, rs, r_neck, p)
    if p.get("rim_fourier_order") is not None:
        # a rigid ring has a smooth opening: low-order Fourier fit of the measured wall radius, pushed OUT until it is nowhere inside the wall
        kk = int(p["rim_fourier_order"])
        az_ = 2 * math.pi * np.arange(segs) / segs
        Af = np.stack([np.ones(segs)] + [f(k * az_) for k in range(1, kk + 1) for f in (np.cos, np.sin)], axis=1)
        cf, *_ = np.linalg.lstsq(Af, r_neck, rcond=None)
        fitr = Af @ cf
        r_neck = fitr + float((r_neck - fitr).max())
    az = 2 * math.pi * np.arange(segs) / segs
    front = np.exp(-((np.angle(np.exp(1j * (az - p["front_azimuth"])))) / 0.9) ** 2)
    width_mm = p["width_side_mm"] - (p["width_side_mm"] - p["width_front_mm"]) * front
    for _ in range(int(p["width_smooth_passes"])):
        width_mm = 0.25 * np.roll(width_mm, 1) + 0.5 * width_mm + 0.25 * np.roll(width_mm, -1)
    r_in = r_neck + p["neck_gap_mm"] / 1000.0
    M = len(outline(width_mm[0], p))
    V = np.zeros((segs, M, 3))
    d_r = 0.003
    for i in range(segs):
        o = outline(width_mm[i], p) / 1000.0
        for m in range(M):
            w, h = o[m]
            r = r_in[i] + w
            z = _interp_polar(S, rs, i, r, segs)
            dz_dr = (_interp_polar(S, rs, i, r + d_r, segs) - _interp_polar(S, rs, i, max(r - d_r, rs[0]), segs)) / (2 * d_r)
            ip, im = (i + 1) % segs, (i - 1) % segs
            dz_da = (_interp_polar(S, rs, ip, r, segs) - _interp_polar(S, rs, im, r, segs)) / (2 * (2 * math.pi / segs) * r)
            nrm = np.array([-dz_dr * math.cos(az[i]) + dz_da * math.sin(az[i]), -dz_dr * math.sin(az[i]) - dz_da * math.cos(az[i]), 1.0])
            nrm /= np.linalg.norm(nrm)
            base = np.array([c[0] + r * math.cos(az[i]), c[1] + r * math.sin(az[i]), z])
            V[i, m] = base + nrm * h
    Vf = V.reshape(-1, 3)
    F = []
    for i in range(segs):
        j = (i + 1) % segs
        for m in range(M):
            n2 = (m + 1) % M
            a, b, cc, d = i * M + m, j * M + m, j * M + n2, i * M + n2
            F += [(a, b, cc), (a, cc, d)]
    F = np.asarray(F, np.int64)
    # outward orientation: the signed volume must be positive (flip every face otherwise)
    vol = _signed_volume(Vf, F)
    if vol < 0:
        F = F[:, ::-1].copy()
        vol = -vol
    # gems: raised pyramids in diamond bezels, even pitch on the middle tier around the front and shoulders
    g = p["gems"]
    GV_b, GF_b, GV_g, GF_g = [], [], [], []
    nb_, ng_ = 0, 0
    centre_mid = np.zeros((segs, 3))
    tier_mid = None
    for i in range(segs):
        o = outline(width_mm[i], p) / 1000.0
        w = width_mm[i] / 2000.0
        r = r_in[i] + w
        z = _interp_polar(S, rs, i, r, segs)
        centre_mid[i] = [c[0] + r * math.cos(az[i]), c[1] + r * math.sin(az[i]), z + p["plate_mm"] / 1000.0]
    count = int(g["count"])
    offs = np.linspace(-g["arc"], g["arc"], count)
    for off in offs:
        a = p["front_azimuth"] + off
        i = int(round((a % (2 * math.pi)) / (2 * math.pi) * segs)) % segs
        P = centre_mid[i]
        im, ip = (i - 1) % segs, (i + 1) % segs
        t_u = centre_mid[ip] - centre_mid[im]
        t_u /= np.linalg.norm(t_u)
        rad_dir = np.array([math.cos(az[i]), math.sin(az[i]), 0.0])
        if g.get("follow_plate"):
            # opt-in (2026-11-05): seat the gem ON the plate.  The default frame is horizontal across the band, so on a plate that slopes toward the neck the inner tip digs in and the outer tip floats (tilted, half-sunk gems; and the
            # one predicted clearance failure of the rigid collar was a gem's inner tip, not the shell).  Use the plate's own radial slope at the gem.
            r_g = r_in[i] + width_mm[i] / 2000.0
            rad_dir[2] = (_interp_polar(S, rs, i, r_g + d_r, segs) - _interp_polar(S, rs, i, max(r_g - d_r, rs[0]), segs)) / (2 * d_r)
            rad_dir /= np.linalg.norm(rad_dir)
        n_u = np.cross(t_u, rad_dir)
        n_u = np.array([0.0, 0.0, 1.0]) if np.linalg.norm(n_u) < 1e-9 else n_u / np.linalg.norm(n_u)
        n_u = n_u if n_u[2] >= 0 else -n_u
        t_u = t_u - n_u * (t_u @ n_u)
        t_u /= np.linalg.norm(t_u)
        b_u = np.cross(n_u, t_u)
        (vb, fb), (vg, fg) = _gem(P, n_u, t_u, b_u, g)
        GF_b.append(fb + nb_)
        GV_b.append(vb)
        nb_ += len(vb)
        GF_g.append(fg + ng_)
        GV_g.append(vg)
        ng_ += len(vg)
    rep = {"segments": segs, "outline_points": M, "shell_triangles": int(len(F)), "gems": count, "bezel_triangles": int(sum(len(f) for f in GF_b)), "gem_triangles": int(sum(len(f) for f in GF_g)),
           "signed_volume_m3": float(vol), "neck_centre_refined": [float(x) for x in c], "neck_centre_anchor": [float(x) for x in neck_origin], "band_width_mm_min_max": [float(width_mm.min()), float(width_mm.max())], "neck_radius_mm_min_max": [float(r_neck.min() * 1000), float(r_neck.max() * 1000)]}
    return {"shell": (Vf, F), "bezels": (np.vstack(GV_b), np.vstack(GF_b)), "gems": (np.vstack(GV_g), np.vstack(GF_g)), "report": rep}


def _signed_volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _gem(P, n, t, b, g):
    """A diamond bezel (outer wall, rim top, inner wall: gold) with a raised pyramid gem inside it, in the local frame (t along the band, b across it, n up)."""
    a = g["half_diagonal_mm"] / 1000.0
    rim = g["rim_mm"] / 1000.0
    bh = g["bezel_height_mm"] / 1000.0
    gh = g["gem_height_mm"] / 1000.0
    ratio = float(g.get("half_diagonal_across_mm", g["half_diagonal_mm"])) / float(g["half_diagonal_mm"])   # > 1: a lozenge longer across the band than along it
    dirs = [t, b * ratio, -t, -b * ratio]

    def ring(radius, height):
        return [P + d * radius + n * height for d in dirs]
    ob, ot, it, ib = ring(a, -0.0008), ring(a - 0.0004, bh), ring(a - rim, bh), ring(a - rim - 0.0003, bh - 0.0010)
    apex = P + n * (bh + gh)
    V = np.array(ob + ot + it + ib + [apex])
    # bezel quads: outer wall (ob->ot), rim top (ot->it), inner wall (it->ib)
    Fb = []
    for k in range(4):
        k2 = (k + 1) % 4
        for lo, hi in ((0, 4), (4, 8), (8, 12)):
            a0, a1, b0, b1 = lo + k, lo + k2, hi + k, hi + k2
            Fb += [(a0, a1, b1), (a0, b1, b0)]
    Fg = [(12 + k, 12 + (k + 1) % 4, 16) for k in range(4)]
    Fb, Fg = np.asarray(Fb, np.int64), np.asarray(Fg, np.int64)

    def orient(Fx, outward):
        Fx = Fx.copy()
        for q in range(len(Fx)):
            a0, b0, c0 = V[Fx[q]]
            nn = np.cross(b0 - a0, c0 - a0)
            ctr = (a0 + b0 + c0) / 3.0
            if nn @ outward(ctr) < 0:
                Fx[q] = Fx[q][::-1]
        return Fx
    # bezel: outer wall faces away from the gem axis, rim faces up, inner wall faces toward the axis; gem faces away from the axis and up
    def out_b(ctr):
        radial = ctr - (P + n * ((ctr - P) @ n))
        return radial / max(np.linalg.norm(radial), 1e-9) + n * 0.0
    Fb = orient(Fb, lambda ctr: n + 0.0 * ctr)  # placeholder, refined below
    for q in range(len(Fb)):
        a0, b0, c0 = V[Fb[q]]
        nn = np.cross(b0 - a0, c0 - a0)
        ctr = (a0 + b0 + c0) / 3.0
        h = (ctr - P) @ n
        radial = ctr - P - n * h
        rl = np.linalg.norm(radial)
        # which wall? by radius and height bands
        if h < bh * 0.55 and rl > a - 0.0006:
            want = radial / max(rl, 1e-9)                      # outer wall: outward
        elif h > bh - 1e-4:
            want = n                                           # rim top: up
        else:
            want = -radial / max(rl, 1e-9)                     # inner wall: toward the axis
        if nn @ want < 0:
            Fb[q] = Fb[q][::-1]
    for q in range(len(Fg)):
        a0, b0, c0 = V[Fg[q]]
        nn = np.cross(b0 - a0, c0 - a0)
        ctr = (a0 + b0 + c0) / 3.0
        want = n + (ctr - (P + n * ((ctr - P) @ n))) / max(np.linalg.norm(ctr - (P + n * ((ctr - P) @ n))), 1e-9)
        if nn @ want < 0:
            Fg[q] = Fg[q][::-1]
    return (V, Fb), (V, Fg)
