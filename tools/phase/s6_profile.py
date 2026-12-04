"""S6-T4: fit a generated garment to the ship body BY PROFILE, not by push.

The generation is a normalised, closed solid in its own proportions.  The ship body is wider at the pelvis and slimmer at the ankle than the pack's trousers are drawn.  Instead of pushing vertices along their normals
until they clear the body (which needed up to 37 mm), the garment's SHAPE is re-proportioned by height: every vertex is scaled radially, about the leg axis (or the pelvis axis above the crotch), by a factor f(theta, z)
read from a smooth table, so that the garment's nearest surface to the body clears it by `clear_m` at every height and sector, and rings the ankle at `cuff_m` in the cuff zone (a SHRINK there is allowed: the cuff
closes around the ankle).  The remaining local clearance repair afterwards must stay within the 8 mm push cap.

  build_tables(...)   body ring radius and garment ring radius per (side, z-bin, sector) -> factor table f
  apply(V, tables)    the displaced vertices (a function of position: seam-split duplicates move identically)
"""
from __future__ import annotations

import numpy as np

NSEC = 48
BIN = 0.01


def _sector(dx, dy):
    th = np.arctan2(dy, dx)
    return ((th + np.pi) / (2 * np.pi) * NSEC).astype(int) % NSEC, th


def _smooth_circ(a, w=1):
    out = a.copy()
    for k in range(1, w + 1):
        out = out + np.roll(a, k, axis=-1) + np.roll(a, -k, axis=-1)
    return out / (2 * w + 1)


def _fill_nan(a):
    """Interpolate internal gaps only; absent/end data remains unsupported."""
    out = a.copy()
    z = np.arange(a.shape[0])
    for j in range(a.shape[1]):
        ok = np.isfinite(out[:, j])
        if ok.any() and (~ok).any():
            out[:, j] = np.interp(z, z[ok], out[ok, j], left=np.nan, right=np.nan)
    return out


MAX_BRIDGE_SECTORS = 8                      # 60 degrees: the widest gap in one ring row that may be spanned between two measured neighbours


def bridge_circular(a, max_gap=MAX_BRIDGE_SECTORS):
    """Span a run of unmeasured sectors in ONE ring row only when measured sectors lie on BOTH sides of it and the run is at most `max_gap` sectors: the cloth bridges the opening between two measured surfaces (the gap between
    the legs below the crotch, the excluded tail root).  A longer run, or a row with fewer than two measured sectors, stays unmeasured (-> ProfileSupportError); nothing is extended past a measurement along z.
    Returns (table, bridged_mask)."""
    out = a.copy()
    bridged = np.zeros(a.shape, bool)
    n = a.shape[1]
    for i in range(a.shape[0]):
        ok = np.isfinite(a[i])
        if ok.sum() < 2 or ok.all():
            continue
        idx = np.where(ok)[0]
        for k, lo in enumerate(idx):
            hi = idx[(k + 1) % len(idx)]
            run = (hi - lo - 1) % n if hi != lo else n - 1
            if run == 0 or run > max_gap:
                continue
            t = (np.arange(1, run + 1)) / (run + 1)
            cols = (lo + np.arange(1, run + 1)) % n
            out[i, cols] = (1 - t) * a[i, lo] + t * a[i, hi]
            bridged[i, cols] = True
    return out, bridged


def _fill_garment(a):
    """The GARMENT's own inner radius table: gaps are filled from the nearest garment rows (the garment is the thing being moved; this is not body evidence, and rows the garment does not occupy are masked by `support` downstream).
    The body-evidence table uses _fill_nan, which never extends past a measurement."""
    out = a.copy()
    z = np.arange(a.shape[0])
    for j in range(a.shape[1]):
        ok = np.isfinite(out[:, j])
        if ok.sum() == 0:
            out[:, j] = 1.0
        elif (~ok).any():
            out[:, j] = np.interp(z, z[ok], out[ok, j])
    return out


class ProfileSupportError(ValueError):
    """A ring family was asked to fit cloth outside its measured support."""

    def __init__(self, message, support):
        super().__init__(message)
        self.support = support


def ring_table(P, side_mask, axis_fn, z_edges, stat):
    """Per (z-bin, sector) statistic of the radius of points P (masked) about axis_fn(z) -> (x, y).  stat is 'max' or 'near' (smallest radius >= r_floor, given as a per-cell floor array via closure)."""
    nz = len(z_edges) - 1
    zi = np.clip(((P[:, 2] - z_edges[0]) / BIN).astype(int), 0, nz - 1)
    ax = np.array([axis_fn(z_edges[0] + (i + 0.5) * BIN) for i in range(nz)])
    dx, dy = P[:, 0] - ax[zi, 0], P[:, 1] - ax[zi, 1]
    sec, th = _sector(dx, dy)
    r = np.hypot(dx, dy)
    return zi, sec, r, ax


def ring_model(G, B, z0, z1, params, zc_cuff_top):
    """Factor table for ONE ring family: garment vertices G and body vertices B over [z0, z1)."""
    axis_policy = params.get("axis_policy", "body")
    if axis_policy not in ("body", "preserve_garment"):
        raise ValueError("unknown axis_policy: " + str(axis_policy))
    preserve_axis = axis_policy == "preserve_garment"
    nz = int(round((z1 - z0) / BIN))
    zc = z0 + (np.arange(nz) + 0.5) * BIN
    B = np.asarray(B, float)
    G = np.asarray(G, float)
    B = B[(B[:, 2] >= z0) & (B[:, 2] < z1)]
    G = G[(G[:, 2] >= z0) & (G[:, 2] < z1)]
    zi = np.clip(((B[:, 2] - z0) / BIN).astype(int), 0, nz - 1)
    gz = np.clip(((G[:, 2] - z0) / BIN).astype(int), 0, nz - 1)
    active_rows = np.bincount(gz, minlength=nz) > 0
    ax_b = np.full((nz, 2), np.nan)
    for i in range(nz):
        s = B[zi == i]
        if len(s) >= 6:
            ax_b[i] = 0.5 * (s[:, :2].min(0) + s[:, :2].max(0))
    measured_rows = np.isfinite(ax_b).all(1)
    ax_b = _fill_nan(ax_b)
    supported_rows = np.isfinite(ax_b).all(1)
    support_info = {"z_centres": zc, "measured_rows": measured_rows,
                    "interpolated_rows": supported_rows & ~measured_rows,
                    "active_rows": active_rows}
    missing_rows = active_rows & ~supported_rows
    if missing_rows.any():
        missing_z = zc[missing_rows]
        raise ProfileSupportError(
            f"unsupported body rows in active ring fit: z {missing_z.min():.3f}..{missing_z.max():.3f}; "
            "endpoint extrapolation is not body evidence", support_info)
    dxb, dyb = B[:, 0] - ax_b[zi, 0], B[:, 1] - ax_b[zi, 1]
    good_b = np.isfinite(dxb) & np.isfinite(dyb)
    sb, _ = _sector(dxb[good_b], dyb[good_b])
    rr = np.hypot(dxb, dyb)
    rb = np.full((nz, NSEC), np.nan)
    cell_b = zi[good_b] * NSEC + sb
    np.maximum.at(np.nan_to_num(rb, nan=0.0).ravel(), cell_b, rr) if False else None
    flat = np.zeros(nz * NSEC)
    np.maximum.at(flat, cell_b, rr[good_b])
    flat[flat == 0] = np.nan
    measured_cells = np.isfinite(flat.reshape(nz, NSEC))
    spanned, bridged_cells = bridge_circular(flat.reshape(nz, NSEC))
    rb = _fill_nan(spanned)
    supported_cells = np.isfinite(rb)
    support_info.update(measured_cells=measured_cells, bridged_cells=bridged_cells,
                        interpolated_cells=supported_cells & ~measured_cells,
                        supported_cells=supported_cells)
    if (active_rows[:, None] & ~supported_cells).any():
        raise ProfileSupportError("unsupported body sectors in active ring fit; no radius may be fabricated", support_info)
    rb = np.maximum(rb, _smooth_circ(rb, 1))
    ax_g = np.full((nz, 2), np.nan)
    for i in range(nz):
        s = G[gz == i]
        if len(s) >= 50:
            ax_g[i] = 0.5 * (s[:, :2].min(0) + s[:, :2].max(0))
    for k in range(2):
        ok = np.isfinite(ax_g[:, k])
        ax_g[:, k] = np.interp(np.arange(nz), np.arange(nz)[ok], ax_g[ok, k])
    ax_g = np.apply_along_axis(lambda c: np.convolve(np.pad(c, 3, mode="edge"), np.ones(7) / 7, mode="valid"), 0, ax_g)
    centre = np.arange(NSEC) * 2 * np.pi / NSEC - np.pi + np.pi / NSEC
    for it in range(4):
        dxg, dyg = G[:, 0] - ax_g[gz, 0], G[:, 1] - ax_g[gz, 1]
        sg, _ = _sector(dxg, dyg)
        rg = np.hypot(dxg, dyg)
        ok = rg > 1e-9 if preserve_axis else rg >= 0.5 * rb[gz, sg]  # the preserved garment and body radii have different origins; comparing them would discard real cloth
        cell = (gz * NSEC + sg)[ok]
        flat = np.full(nz * NSEC, np.inf)
        np.minimum.at(flat, cell, rg[ok])
        flat[~np.isfinite(flat)] = np.nan
        raw = flat.reshape(nz, NSEC)
        if it == 3 or not params.get("recentre", False):
            break
        # re-centre on the innermost layer (a flap or drape only adds outer layers): the mean of the innermost points is half the offset of the true centre
        fin = np.isfinite(raw)
        ok_rows = fin.sum(1) >= 10
        off = np.zeros((nz, 2))
        offx = np.where(fin, raw * np.cos(centre)[None, :], 0.0).sum(1) / np.maximum(fin.sum(1), 1)
        offy = np.where(fin, raw * np.sin(centre)[None, :], 0.0).sum(1) / np.maximum(fin.sum(1), 1)
        off[:, 0], off[:, 1] = 2 * offx, 2 * offy
        off[~ok_rows] = 0.0
        off = np.clip(off, -0.02, 0.02)
        ax_g = ax_g + np.apply_along_axis(lambda c: np.convolve(np.pad(c, 3, mode="edge"), np.ones(7) / 7, mode="valid"), 0, off)
    valid = np.isfinite(raw)
    rgin = _smooth_circ(_fill_garment(raw), 1)
    cuff = zc[:, None] < zc_cuff_top
    # HYBRID FIT LAW (garment-production 2.2.0): rows the sheet shows hugging (`fit`) are BODY-DERIVED: the innermost layer is brought to `off_m` from the body, and may SHRINK to get there (the draped rows may only grow).
    # The outer layers move by the same distance (additive), so a flap or a pleat keeps its own thickness instead of collapsing onto the wall.
    fit = params.get("fit")
    wz = None
    clear = params["clear_m"]
    ramp = params.get("clear_ramp")                  # f3: the constant clear_m inflated the leg family by the same 20 mm at every height.  `clear_ramp` = knots ((z, clear_m), ...), linear between knots, held outside: the
    if ramp:                                         # leg-family clearance falls from the billow's 20 mm to the hugging offset toward the hip.  Assumption: the pelvis family / enforce_standoff take over at the hug
        kz, km = zip(*ramp)                          # zone, so the last knot should be the offset (3.8 mm) at a height where the garment is one tube; a different body or design re-tunes the knots.
        clear = np.interp(zc[:, None], kz, km)
    off = np.where(cuff, params["cuff_m"], clear)
    if fit:
        s_ = np.clip((zc - fit["z_zero"]) / max(fit["z_full"] - fit["z_zero"], 1e-9), 0.0, 1.0)
        wz = (s_ * s_ * (3 - 2 * s_))[:, None]
        off = (1 - wz) * off + wz * fit["off_m"]
    target = rb + off
    ax_fit = ax_b
    if preserve_axis:
        # Use the existing cuff blend and fitted-zone ramp only at attachments.
        # A loose row retains its own centre, even when that centre is outside
        # the body. Re-express clearance in this frame before computing a gain.
        anchor = (1.0 - _smooth(zc, zc_cuff_top - .03, zc_cuff_top + .03)) if zc_cuff_top > 0 else np.zeros(nz)
        if wz is not None:
            anchor = np.maximum(anchor, wz[:, 0])
        ax_fit = (1 - anchor[:, None]) * ax_g + anchor[:, None] * ax_b
        translated = _clearance_radii(rb, ax_b, ax_fit, off)
        target = np.where((anchor >= 1.0)[:, None], target, translated)

    def _env(f, k, kth_d, kth_s):
        pad = np.pad(f, ((k, k), (0, 0)), mode="edge")
        fd = np.max(np.stack([pad[s:s + nz] for s in range(0, 2 * k + 1)]), axis=0)
        for s in range(1, kth_d + 1):
            fd = np.maximum(fd, np.maximum(np.roll(fd, s, axis=1), np.roll(fd, -s, axis=1)))
        fz = np.apply_along_axis(lambda c: np.convolve(np.pad(c, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid"), 0, fd)
        return _smooth_circ(fz, kth_s)

    def finish(f_raw):
        f = np.where(cuff, f_raw, np.maximum(f_raw, 1.0))
        f[~support] = params["f_min"]          # above the cuff the garment may only grow; in the cuff zone it must close around the ankle
        f = np.clip(f, params["f_min"], params["f_max"])
        # dilate-then-average: the smoothed factor is never below the required factor at any height or sector (a plain average lets a tight cuff be washed out by the leg above it).  The leg uses a wide window
        # (smooth cloth), the cuff a narrow one (it must not be over-expanded: any sector more than 6 mm off the ankle fails the cuff detector).
        wide = _env(f, params["z_smooth"], params.get("th_dilate", 2), params.get("th_smooth", 3))
        narrow = _env(f, params.get("z_smooth_cuff", 2), params.get("th_dilate_cuff", 0), params.get("th_smooth_cuff", 0))
        w = np.clip((zc - (zc_cuff_top - 0.03)) / 0.06, 0.0, 1.0)[:, None]      # blend narrow -> wide across the top of the cuff zone
        fz = (1 - w) * narrow + w * wide
        out = np.where(cuff, fz, np.maximum(fz, 1.0))
        if fit:
            ff = np.clip(np.where(support[:, None], f_raw, params["f_min"]), params["f_min"], params["f_max"])
            ffz = _env(ff, fit.get("z_k", 1), fit.get("th_dilate", 1), fit.get("th_smooth", 1))
            out = (1 - wz) * out + wz * ffz
        return out

    f_raw = target / np.maximum(rgin, 1e-6)
    support = np.bincount(gz, minlength=nz) >= 50                       # rows the garment does not occupy (below the cuff bottom) must not drive the dilation of rows that it does
    f_raw[~support] = params["f_min"]
    model = {"f": finish(f_raw), "ax_b": ax_b, "ax_fit": ax_fit, "ax_g": ax_g, "axis_policy": axis_policy, "rb": rb, "rg": rgin, "z0": z0, "nz": nz, "additive": bool(params.get("additive", False)), "body_support": support_info}
    if fit and fit.get("flatten", True):
        # the fitted zone is a body-derived SURFACE, not the sheet's gathers shifted inward: every vertex within h0 of the innermost layer (the wall, with its fold crests) is flattened onto the offset surface, a layer standing more
        # than h1 above it (a flap, a tail) keeps its full height above it, and the heights between are blended
        rgf = rgin
        for _ in range(fit.get("rg_z_smooth", 0)):                   # a smoother inner-layer reference: the gathers of the wall must not pass into the layers above it
            pad = np.pad(rgf, ((1, 1), (0, 0)), mode="edge")
            rgf = (pad[:-2] + pad[1:-1] + pad[2:]) / 3.0
        rgf = _smooth_circ(rgf, fit.get("rg_th_smooth", 0)) if fit.get("rg_th_smooth", 0) else rgf
        model["flat"] = {"target": target, "rg": rgf, "wz": wz[:, 0], "h0": fit.get("h0_m", 0.006), "h1": fit.get("h1_m", 0.018), "eps": fit.get("eps", 0.0)}
    if params.get("mask_empty", False):
        # a piece that covers only part of the ring (a hanging drape): cells it does not occupy must not take a factor extrapolated from other heights
        w = valid.astype(float)
        for _ in range(params.get("mask_grow", 2)):
            w = np.maximum(w, np.maximum(np.roll(w, 1, axis=1), np.roll(w, -1, axis=1)))
        model["w"] = _smooth_circ(w, 1)
    # closed loop: measure the garment's actual nearest-surface radius about the body axis after the mapping, and raise f where it still falls short of the target
    for _ in range(params.get("refine_iters", 3)):
        Gm = _lookup(model, np.stack([G[:, 0], G[:, 1], np.clip(G[:, 2], z0, z1 - 1e-6)], axis=1))
        gzm = np.clip(((G[:, 2] - z0) / BIN).astype(int), 0, nz - 1)
        dxm, dym = Gm[:, 0] - ax_fit[gzm, 0], Gm[:, 1] - ax_fit[gzm, 1]
        sm, _ = _sector(dxm, dym)
        rm = np.hypot(dxm, dym)
        okm = rm > 1e-9 if preserve_axis else rm >= 0.5 * rb[gzm, sm]
        flat = np.full(nz * NSEC, np.inf)
        np.minimum.at(flat, (gzm * NSEC + sm)[okm], rm[okm])
        flat[~np.isfinite(flat)] = np.nan
        r_after = flat.reshape(nz, NSEC)
        ratio = np.where(np.isfinite(r_after), target / np.maximum(r_after, 1e-6), 1.0)
        # above the cuff only grow; in the cuff zone correct BOTH ways so the ring closes on the ankle (no sector left standing off it)
        corr = np.where(cuff, np.clip(ratio, 0.7, 1.6), np.where(ratio > 1.0, np.clip(ratio, 1.0, 1.6), 1.0))
        corr = np.where(cuff, np.exp(_smooth_circ(np.log(corr), params.get("cuff_corr_smooth", 3))), corr)
        if fit:
            cf = np.exp(_smooth_circ(np.log(np.clip(ratio, 0.7, 1.6)), fit.get("corr_smooth", 2)))
            corr = np.exp((1 - wz) * np.log(corr) + wz * np.log(cf))      # smooth the cuff correction around the ring (an exact per-sector fit makes the ring a star)
        if np.abs(corr - 1.0).max() <= 0.002:
            break
        f_raw = f_raw * corr
        model["f"] = finish(f_raw)
    if "w" in model:
        model["f"] = 1.0 + (model["f"] - 1.0) * model["w"]
    return model


def _clearance_radii(rb, body_axis, fit_axis, offset):
    """Outer intersections of rays with the supported body's offset envelope.

    Body support is validated before this call. A closed convex envelope of
    that ring plus the clearance is expressed as half-planes. Rays from a
    garment centre outside the body may miss it: zero then means a measured
    empty ray, never missing body evidence. Exact mesh clearance remains a
    separate final-candidate check.
    """
    theta = (np.arange(NSEC) + .5) * 2 * np.pi / NSEC - np.pi
    directions = np.column_stack((np.cos(theta), np.sin(theta)))
    points = body_axis[:, None, :] + rb[:, :, None] * directions[None, :, :]
    support = np.max(points @ directions.T, axis=1) + offset
    relative = support - fit_axis @ directions.T
    denom = directions @ directions.T  # ray, half-plane normal
    safe = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    bounds = relative[:, None, :] / safe[None, :, :]
    exit_r = np.min(np.where(denom[None, :, :] > 1e-12, bounds, np.inf), axis=2)
    enter_r = np.maximum(0., np.max(np.where(denom[None, :, :] < -1e-12, bounds, -np.inf), axis=2))
    parallel_miss = np.any((np.abs(denom)[None, :, :] <= 1e-12) & (relative[:, None, :] < -1e-12), axis=2)
    hit = (exit_r >= enter_r) & ~parallel_miss
    radius = np.where(hit, np.maximum(exit_r, 0.), 0.)
    # Lookup interpolates between angular knots. A tangent hit next to an
    # empty ray must not be averaged below the envelope. Bound each interval
    # by its endpoint rays and polygon vertices; a line segment's radial
    # maximum occurs at an endpoint. Both knots must carry that interval bound.
    following = np.roll(directions, -1, axis=0)
    next_h = np.roll(relative, -1, axis=1)
    determinant = directions[:, 0] * following[:, 1] - directions[:, 1] * following[:, 0]
    vx = (relative * following[:, 1] - next_h * directions[:, 1]) / determinant
    vy = (next_h * directions[:, 0] - relative * following[:, 0]) / determinant
    valid = np.isfinite(vx) & np.isfinite(vy)
    angles = np.arctan2(np.where(valid, vy, 0.), np.where(valid, vx, 0.))
    interval = np.floor((angles + np.pi) * NSEC / (2 * np.pi) - .5).astype(int) % NSEC
    bound = np.maximum(radius, np.roll(radius, -1, axis=1))
    row = np.broadcast_to(np.arange(len(rb))[:, None], interval.shape)
    np.maximum.at(bound, (row[valid], interval[valid]), np.hypot(vx[valid], vy[valid]))
    return np.maximum(bound, np.roll(bound, 1, axis=1))


def build(V, BV, body_parts, params, BF=None):
    """V: garment vertices (aligned, metres).  BV: ship body vertices.  body_parts: dict name -> bool mask over BV.  Two ring families: one per leg below the crotch, one pelvis above it, blended over z_blend."""
    from tools.phase.garment_support import surface_points, trousers_support
    body_parts = trousers_support(BV, body_parts)
    models = {}
    z0, z1 = params["z_lo"], params["z_leg_hi"]
    legb = body_parts["thighs"] | body_parts["lower-legs"] | body_parts.get("upper-legs", np.zeros(len(BV), bool))      # upper-legs: the geometric legs below the measured crotch that the labels call torso (garment_support.with_upper_legs)
    mir = np.array([-1.0, 1.0, 1.0])
    # with the body's faces the rings are read from points ON its surface (garment_support.surface_points), not from its sparse vertices
    LP = surface_points(BV, BF, legb) if BF is not None else BV[legb]
    for name, sgn in (("L", 1), ("R", -1)):
        zsel = (LP[:, 2] > z0 - 0.02) & (LP[:, 2] < z1 + 0.02)
        # the ship body is left-right symmetric; its low-poly vertices are not exactly, so each leg's ring is read from that leg plus the mirror of the other (a denser, symmetric sample)
        B = np.vstack([LP[(LP[:, 0] * sgn > 0.003) & zsel], LP[(LP[:, 0] * sgn < -0.003) & zsel] * mir])
        G = V[(V[:, 0] * sgn > 0.02) & (V[:, 2] >= z0) & (V[:, 2] < z1)]
        models[name] = ring_model(G, B, z0, z1, params, params["cuff_top"])
    pz0, pz1 = params["z_pel_lo"], params["z_hi"]
    PP = surface_points(BV, BF, body_parts["torso"] | body_parts["thighs"] | body_parts.get("upper-legs", np.zeros(len(BV), bool))) if BF is not None else BV[body_parts["torso"] | body_parts["thighs"]]
    Bp0 = PP[(PP[:, 2] > pz0 - 0.02) & (PP[:, 2] < pz1 + 0.02)]
    Bp = np.vstack([Bp0, Bp0 * mir])
    Gp = V[(V[:, 2] >= pz0) & (V[:, 2] < pz1)]
    models["P"] = ring_model(Gp, Bp, pz0, pz1, {**params, **params.get("pelvis", {})}, 0.0)      # the pelvis family may carry its own smoothing (a wide window turns the hip into a barrel)
    return {"models": models, "params": params}


def _lookup(m, V):
    if not len(V):
        return np.asarray(V, float).copy()
    nz, z0 = m["nz"], m["z0"]
    evidence = m.get("body_support")
    if evidence is None:
        raise ProfileSupportError("unsupported body: ring model has no sample support", {})
    if ((V[:, 2] < z0) | (V[:, 2] >= z0 + nz * BIN)).any():
        raise ProfileSupportError("unsupported body: lookup is outside the ring family's measured interval", evidence)
    zf = np.clip((V[:, 2] - z0) / BIN - 0.5, 0, nz - 1.001)
    i0 = np.floor(zf).astype(int)
    t = zf - i0
    i1 = np.where(t > 1e-12, i0 + 1, i0)
    supported = evidence["supported_cells"].all(1)
    if ((~supported[i0]) | (~supported[i1])).any():
        raise ProfileSupportError("unsupported body: lookup needs an unmeasured or extrapolated row", evidence)
    a = (1 - t)[:, None] * m["ax_g"][i0] + t[:, None] * m["ax_g"][i1]
    fit_axis = m.get("ax_fit", m["ax_b"])
    b = (1 - t)[:, None] * fit_axis[i0] + t[:, None] * fit_axis[i1]
    dx, dy = V[:, 0] - a[:, 0], V[:, 1] - a[:, 1]
    sf = (np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * NSEC - 0.5
    s0 = np.floor(sf).astype(int)
    u = sf - s0
    s0 %= NSEC
    s1 = (s0 + 1) % NSEC
    f = m["f"]
    fv = (1 - t) * ((1 - u) * f[i0, s0] + u * f[i0, s1]) + t * ((1 - u) * f[i1, s0] + u * f[i1, s1])
    if m.get("additive"):
        # an ADDITIVE radial offset (f - 1) * r_inner(z, theta) instead of a multiplicative scale: the innermost layer lands exactly where the scale put it (the clearance is unchanged), but the outer layers (folds, flaps, the
        # balloon) are moved out by the same distance rather than inflated by the same ratio, so the garment keeps its own silhouette instead of becoming a barrel
        rg = m["rg"]
        rgv = (1 - t) * ((1 - u) * rg[i0, s0] + u * rg[i0, s1]) + t * ((1 - u) * rg[i1, s0] + u * rg[i1, s1])
        r = np.hypot(dx, dy)
        r2 = np.maximum(r + (fv - 1.0) * rgv, 0.3 * r)
        fl = m.get("flat")
        if fl is not None:
            tg, rgf = fl["target"], fl["rg"]
            rtv = (1 - t) * ((1 - u) * tg[i0, s0] + u * tg[i0, s1]) + t * ((1 - u) * tg[i1, s0] + u * tg[i1, s1])
            rgi = (1 - t) * ((1 - u) * rgf[i0, s0] + u * rgf[i0, s1]) + t * ((1 - u) * rgf[i1, s0] + u * rgf[i1, s1])
            wzv = (1 - t) * fl["wz"][i0] + t * fl["wz"][i1]
            h = r - rgi
            q = np.clip((h - fl["h0"]) / max(fl["h1"] - fl["h0"], 1e-9), 0.0, 1.0)
            eps = fl.get("eps", 0.0)                                       # layers are COMPRESSED (slope eps), never collapsed: two layers must not land on one surface
            g = np.where(h > 0, h * (eps + (1 - eps) * q * q * (3 - 2 * q)), 0.0)                      # a recess below the inner reference lies on the offset surface (never inside it)
            r2 = (1 - wzv) * r2 + wzv * np.maximum(rtv + g, 0.3 * r)
        fv = r2 / np.maximum(r, 1e-9)
    out = np.stack([b[:, 0] + fv * dx, b[:, 1] + fv * dy, V[:, 2]], axis=1)
    if not np.isfinite(out).all():
        raise ProfileSupportError("unsupported ring table: lookup would produce nonfinite geometry", evidence)
    return out


def _smooth(z, z0, z1):
    s = np.clip((z - z0) / max(z1 - z0, 1e-6), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def fade_windows(P):
    """(leg_fade, pel_fade): the leg families' weight falls from 1 to 0 over leg_fade, the pelvis family's rises from 0 to 1 over pel_fade.  By default both are the one window [z_pel_lo, z_leg_hi] (the weights sum to 1, the original blend).
    They may be set apart so that the two families do NOT overlap where one of them has no valid body evidence or garment topology: between the windows the displacement is zero and the standoff stages own the surface.
    Each fade must lie inside its family's own interval ([z_lo, z_leg_hi] for the legs, [z_pel_lo, z_hi] for the pelvis)."""
    lf = tuple(P.get("leg_fade", (P["z_pel_lo"], P["z_leg_hi"])))
    pf = tuple(P.get("pel_fade", (P["z_pel_lo"], P["z_leg_hi"])))
    if lf[1] > P["z_leg_hi"] + 1e-9 or pf[0] < P["z_pel_lo"] - 1e-9:
        raise ValueError("a family fade window lies outside the interval that family was built for")
    return lf, pf


def apply(V, model):
    """Displace V by the profile model: the leg families (side-blended over 40 mm at the midline) fade out over `leg_fade`, the pelvis family fades in over `pel_fade` (both default to [z_pel_lo, z_leg_hi]: the original blend)."""
    P = model["params"]
    ms = model["models"]
    lf, pf = fade_windows(P)
    a = 1.0 - _smooth(V[:, 2], *lf)                  # leg weight
    b = _smooth(V[:, 2], *pf)                        # pelvis weight
    # Evaluate only families that contribute. Clamping every point into every family's last row hid missing support and made inactive families matter.
    lo, hi = a > 0.0, b > 0.0
    out = V.copy()
    if lo.any():
        w = np.clip((V[lo, 0] + 0.02) / 0.04, 0.0, 1.0)
        L, R = np.zeros_like(V[lo]), np.zeros_like(V[lo])
        L[w > 0] = _lookup(ms["L"], V[lo][w > 0])
        R[w < 1] = _lookup(ms["R"], V[lo][w < 1])
        legs = w[:, None] * L + (1 - w)[:, None] * R
        out[lo] += a[lo][:, None] * (legs - V[lo])
    if hi.any():
        pel = _lookup(ms["P"], V[hi])
        out[hi] += b[hi][:, None] * (pel - V[hi])
    return out
