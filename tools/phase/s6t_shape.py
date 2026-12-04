"""S6-T f4: SILHOUETTE SHAPING of the billow to the approved target profile (Sculpt Master ruling 2026-10-24: billow zones are gated by the B2 sheet's per-height profile, not by the body and not by the raw-source distance).

Why: f3 capped the standoff from the body (s6t_envelope), which made the trousers 8-24 mm slimmer than the sheet between z 0.55 and 0.80 (231/224/223/216/215/210/204 mm against 255/246/236/228/232/229/221) and left the side view a straight
tube.  The envelope remains the tool that stops a hoop; THIS stage is the one that decides how wide the billow is.

  shape_to_profile(P, shell_V, targets, ...)   a pure function of position (seam-split duplicates move identically): at every height the garment's four outer extents (+x, -x, front -y, back +y) are moved to the target extents,
                                               each side by a smooth, outward-weighted shift (zero at the leg axis, the full difference at the outermost point), faded in below `z_in` (the cuff and the ankle gather are not touched) and out over
                                               `z_out` (the fitted waistband zone keeps the body-offset fit).
  targets: lateral = max(sheet half-width, body + hug) on each side (the sheet is symmetric); front/back = max(body + hug, raw source extent) (the sheet shows no side view; the raw source agrees with the sheet front view
           within 1-3 % and is the design's own depth).

Assumptions/limits: extents are measured from VERTICES within +-4 mm of each height (the source shell is dense: 1.4 M faces); the axis of a leg is the mean x of that body leg's vertices in the slice, blended to the midline over the
crotch (z_crotch-0.05 .. z_crotch+0.03); y axis = the leg centre y.  The shift moves vertices only horizontally, never creates a hole, and can move a vertex into the body where the body is narrower than the garment's own fold
(the clearance repair of source_fit and the floors after the retopology push such vertices out again, and are counted by the displacement ledger).  The sheet profile is a silhouette of ONE front view (perspective not removed).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

HUG_M = 0.0038
TOL_FRAC_LOW = 0.45              # inside the billow zone near its top the garment sits this fraction of the sheet's tolerance BELOW the sheet (see lateral_target)
Z_TOL_RAMP = (0.66, 0.76)        # ... faded in over these heights: the cinch into the fitted waistband (body + 8 mm at z >= z_zero) is then the smallest step the two gates allow
KEEP_PARTS = ("thighs", "lower-legs", "torso")


def lateral_target(zs, z_cuff, leg):
    """Half-width (m) the billow aims at per height: the approved sheet (contracts/pipeline/b2-sheet-profile.json, the instrument lane's measured profile, leg-unit scaled to THIS body), lowered toward the lower edge of its
    tolerance (TOL_FRAC_LOW x tolerance) over Z_TOL_RAMP.  Why lowered: T14 allows sheet +- tolerance, and the fitted-waistband zone that starts at z_zero must stand within 8 mm of the body (T7); the gap between
    the sheet's lower tolerance edge and body + 8 mm is only ~10 mm at z 0.77-0.85, so the garment approaches the zone on the lower edge and the cinch is as small as the gates allow.  Returns (target, sheet, tolerance)."""
    from tools.phase import b2_sheet_profile as SH
    c = SH.load_contract()
    R = (np.asarray(zs, float) - z_cuff) / leg
    hw, u = SH.sheet_at(c, R)
    sheet = hw * leg
    tol = SH.tolerance_leg(c, hw, u) * leg
    ramp = _smooth(None, (np.asarray(zs, float) - Z_TOL_RAMP[0]) / (Z_TOL_RAMP[1] - Z_TOL_RAMP[0]))
    return sheet - TOL_FRAC_LOW * tol * ramp, sheet, tol


def _smooth(x, t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def window_extents(P, zs, win=0.004):
    """Per height: (xmax, xmin, ymax, ymin, n) of the vertices within +-win of z (nan where empty)."""
    out = np.full((len(zs), 5), np.nan)
    order = np.argsort(P[:, 2])
    zsorted = P[order, 2]
    for i, z in enumerate(zs):
        a, b = np.searchsorted(zsorted, [z - win, z + win])
        if b - a < 3:
            continue
        q = P[order[a:b]]
        out[i] = (q[:, 0].max(), q[:, 0].min(), q[:, 1].max(), q[:, 1].min(), b - a)
    return out


def _fill(a):
    a = np.asarray(a, float).copy()
    ok = np.isfinite(a)
    if ok.all():
        return a
    idx = np.arange(len(a))
    a[~ok] = np.interp(idx[~ok], idx[ok], a[ok])
    return a


def ease_weight(zs, ease):
    """w(z) = smoothstep((z - z0) / (z1 - z0)): 0 at and below the gather corridor's start, 1 at and above its end (the intent's zone B, factory/components + contracts/components/lord-z/intent/trousers.json)."""
    return _smooth(None, (np.asarray(zs, float) - ease["z0"]) / (ease["z1"] - ease["z0"]))


DEPTH_REF_WINDOW_M = 0.06


def _moving_mean(x, zs, window_m):
    """Centred moving mean of x over `window_m` of height (edges: the available part of the window)."""
    x = np.asarray(x, float)
    step = float(np.median(np.diff(zs))) if len(zs) > 1 else window_m
    k = max(1, int(round(window_m / step / 2)))
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.nanmean(x[max(0, i - k):i + k + 1])
    return out


def build_targets(zs, shell_V, BV, parts, raw_V, z_crotch, z_cuff, hug_m=HUG_M, ease=None, BF=None, shell_F=None):
    """Return dict of per-height arrays: cur (xmax,xmin,ymax,ymin) of the shell, tgt (same), axis x of the left leg, y axis.
    ease (intent-bound, 2026-10-24): {'z0', 'z1', 'hug_m'}: over the gather corridor [z0, z1] the lateral target is (1 - w) * max(sheet_lowered, body + hug) + w * (body + hug) and the front/back target ramps from
    max(body + hug, raw) to body + hug with the SAME w, w = smoothstep((z - z0) / (z1 - z0)); above z1 it is the body offset.  Below z0 nothing changes (zone A stays sheet-governed)."""
    from tools.phase.garment_support import trousers_support_mask
    keep = trousers_support_mask(BV, parts)
    body = window_extents(BV[keep], zs)
    win = float(ease.get("window_m", 0.004)) if ease else 0.004
    if ease and BF is not None:                                   # intent-bound: the body's EXACT plane-section extents (the vertex window of the low-poly body jumps 20-25 mm between neighbouring heights, which the ease would copy into the target)
        from tools.phase import silhouette as SIL
        e = SIL.slice_extents(np.asarray(BV, float), np.asarray(BF)[keep[np.asarray(BF)].all(1)], zs)
        body = np.stack([e["xmax"], e["xmin"], e["ymax"], e["ymin"], np.full(len(zs), 99.0)], 1)
    raw = window_extents(raw_V, zs, win=win)
    cur = window_extents(shell_V, zs, win=win)
    if ease and shell_F is not None:                              # intent-bound: the shell's EXACT plane-section extents too (a vertex window reads the wide side of a steep step: 14 mm too wide on a 5.8 mm/mm step at +-2.5 mm, which under-corrects exactly where the correction matters)
        from tools.phase import silhouette as SIL
        e = SIL.slice_extents(np.asarray(shell_V, float), np.asarray(shell_F, np.int64), zs)
        cur = np.stack([e["xmax"], e["xmin"], e["ymax"], e["ymin"], np.full(len(zs), 99.0)], 1)
    sheet, sheet_raw, tol = lateral_target(zs, z_cuff, z_crotch - z_cuff)
    t_xmax = np.fmax(sheet, body[:, 0] + hug_m)
    t_xmin = -np.fmax(sheet, -body[:, 1] + hug_m)
    t_ymax = np.fmax(body[:, 2] + hug_m, raw[:, 2])               # back (+y)
    t_ymin = np.fmin(body[:, 3] - hug_m, raw[:, 3])               # front (-y)
    if ease:
        hug = float(ease.get("hug_m", hug_m))
        w = ease_weight(zs, ease)
        bx, bn = body[:, 0] + hug, -body[:, 1] + hug
        t_xmax = (1.0 - w) * np.fmax(sheet, bx) + w * bx
        t_xmin = -((1.0 - w) * np.fmax(sheet, bn) + w * bn)
        yb, yf = body[:, 2] + hug, body[:, 3] - hug
        # the depth the garment RAMPS FROM is the shell's own depth (the generation as KEPT after the lobe cut), never the raw generation: the raw still holds the cut-away drape and rear flaps, and a target read from it
        # (230 mm at z 0.87 against the shell's 125 mm, attempt a1) throws the back out 100 mm as a flange (evidence: visual-observations vo-0022..25, receipt shape.table_mm)
        ref_b = _moving_mean(np.where(np.isfinite(cur[:, 2]), cur[:, 2], yb), zs, DEPTH_REF_WINDOW_M)           # smoothed over 60 mm: the ramp starts from the shell's depth as a SURFACE, not from a step the earlier stages left in it
        ref_f = _moving_mean(np.where(np.isfinite(cur[:, 3]), cur[:, 3], yf), zs, DEPTH_REF_WINDOW_M)
        t_ymax = (1.0 - w) * np.fmax(yb, ref_b) + w * yb
        t_ymin = (1.0 - w) * np.fmin(yf, ref_f) + w * yf
        t_xmax = np.where(zs >= ease["z0"], t_xmax, np.fmax(sheet, body[:, 0] + hug_m))                  # below the corridor: exactly the f4 target
        t_xmin = np.where(zs >= ease["z0"], t_xmin, -np.fmax(sheet, -body[:, 1] + hug_m))
        t_ymax_in, t_ymin_in = t_ymax, t_ymin                     # the corridor's own depth targets (the shell's depth easing to the body)
        t_ymax = np.where(zs >= ease["z0"], t_ymax, np.fmax(body[:, 2] + hug_m, raw[:, 2]))
        t_ymin = np.where(zs >= ease["z0"], t_ymin, np.fmin(body[:, 3] - hug_m, raw[:, 3]))
        blend = float(ease.get("depth_blend_m", 0.0))
        if blend > 0:                                             # cycle 3: below the corridor the depth is aimed at the RAW generation, inside it at the shell's own; with nothing between them the target stepped 27 mm at z0 (raw back
            s = _smooth(None, (zs - (ease["z0"] - blend)) / blend)        # 133.0 mm, shell 106.5 mm) and the first pass tore a 5 mm band at the back.  The raw target is blended into the corridor's over `depth_blend_m` below z0.
            below = zs < ease["z0"]
            t_ymax = np.where(below, (1.0 - s) * t_ymax + s * t_ymax_in, t_ymax)
            t_ymin = np.where(below, (1.0 - s) * t_ymin + s * t_ymin_in, t_ymin)
    tgt = np.stack([t_xmax, t_xmin, t_ymax, t_ymin], 1)
    # leg axis: mean x of each body leg's vertices in the slice (blended to the midline over the crotch)
    ax = np.zeros(len(zs))
    for i, z in enumerate(zs):
        m = keep & (np.abs(BV[:, 2] - z) < 0.01) & (BV[:, 0] > 0.01)
        ax[i] = BV[m][:, 0].mean() if m.sum() > 5 else 0.0
    ax = _fill(ax)
    blend = _smooth(None, (zs - (z_crotch - 0.05)) / 0.08)
    ax = ax * (1.0 - blend)
    return {"zs": zs, "cur": cur[:, :4], "tgt": tgt, "axis_x": ax, "body": body[:, :4], "raw": raw[:, :4]}


def limit_fall(u, zs, s, z_lo, z_hi):
    """Smallest upper envelope of the outward extent `u` (per height `zs`) whose slope never exceeds `s` in either direction inside [z_lo, z_hi]: u2 = max over z' of (u(z') - s |z - z'|), evaluated by a forward and a backward
    sweep on the window.  It only RAISES the extent (never less outward than the shaping asked), and leaves everything outside the window as it was."""
    u = np.asarray(u, float)
    w = (zs >= z_lo - 1e-9) & (zs <= z_hi + 1e-9)
    idx = np.flatnonzero(w)
    if len(idx) < 2:
        return u.copy()
    v = u[idx].copy()
    dz = np.diff(zs[idx])
    for i in range(1, len(v)):
        v[i] = max(v[i], v[i - 1] - s * dz[i - 1])
    for i in range(len(v) - 2, -1, -1):
        v[i] = max(v[i], v[i + 1] - s * dz[i])
    out = u.copy()
    out[idx] = v
    return out


def shape_to_profile(P, T, y_axis, z_in=(0.235, 0.25), z_in_depth=(0.45, 0.55), z_out=(0.785, 0.80), smooth_sigma=1.5, depth_outward_only=True, ease=None):
    """Apply the shaping to the points P (n, 3).  T from build_targets.
    ease (intent-bound): the same dict build_targets got.  The shape target then CONTINUES through the gather corridor (z_out is the END of the ease: z1 .. z1 + end blend, no fade inside the corridor), the front/back
    shift may move inward inside the corridor (the depth ramps from the raw generation to the body offset), and the per-height shift is not blurred (`smooth_sigma` 0 unless the dict gives one): blurring a shift that
    must undo a step in the shell would leave a fraction of the step standing."""
    zs = T["zs"]
    d = np.stack([_fill(T["tgt"][:, k]) - _fill(T["cur"][:, k]) for k in range(4)], 1)       # signed shift of each extreme (coordinate units)
    if ease:
        smooth_sigma = float(ease.get("smooth_sigma", 0.0))
    if smooth_sigma > 0:
        d = ndi.gaussian_filter1d(d, smooth_sigma, axis=0, mode="nearest")
    if ease and ease.get("depth_smooth"):                    # intent-bound: the front/back depth shift is smoothed along z from the corridor start up (a rigid per-row shift of noisy extremes leaves horizontal ridges); lateral columns and the billow are untouched
        ds = ease["depth_smooth"]
        wz = ndi.gaussian_filter1d((zs >= float(ds["z_lo"]) - 1e-9).astype(float), float(ds["blend_bins"]))
        d[:, 2:4] = (1.0 - wz[:, None]) * d[:, 2:4] + wz[:, None] * ndi.gaussian_filter1d(d[:, 2:4], float(ds["sigma_bins"]), axis=0, mode="nearest")
    fade_out = 1.0 - _smooth(None, (zs - z_out[0]) / (z_out[1] - z_out[0]))
    w_lat = _smooth(None, (zs - z_in[0]) / (z_in[1] - z_in[0])) * fade_out
    w_dep = _smooth(None, (zs - z_in_depth[0]) / (z_in_depth[1] - z_in_depth[0])) * fade_out
    if depth_outward_only:                                   # front/back: the sheet gives no depth and the raw source is only a reference; pulling the front in would put the shell inside the thigh (T4), so depth only grows
        free = (zs >= ease["z0"] - 1e-9) & (zs <= ease.get("z_free_hi", ease["z1"]) + 1e-9) if ease else np.zeros(len(zs), bool)           # inside the intent's gather corridor the depth target is the ramp to the body offset: inward moves are the point;
        # cycle 3: `z_free_hi` carries that through the fitted waistband (to the rim), whose target is the body hug: above the corridor end the back was forbidden to move IN, so a shell standing 25 mm off the body at the back was
        # shifted 25 mm below z1 and not at all above it: a step that tore a band at z1 (preflight p5/p8)
        d[:, 2] = np.where(free, d[:, 2], np.maximum(d[:, 2], 0.0))                   # +y extreme moves outward = positive
        d[:, 3] = np.where(free, d[:, 3], np.minimum(d[:, 3], 0.0))                   # -y extreme moves outward = negative
    d = d * np.stack([w_lat, w_lat, w_dep, w_dep], 1)
    cur = np.stack([_fill(T["cur"][:, k]) for k in range(4)], 1)
    if ease and ease.get("depth_slope"):                     # intent-bound: the shaped back/front extent may not fall faster than `s` per unit height inside [z_lo, z_hi] (the gather from the billow's depth to the body hug is otherwise a 0.66 slope step at z 0.765: T15 on the B outline)
        ds_ = ease["depth_slope"]
        for k, sign in ((2, 1.0), (3, -1.0)):
            u = sign * (cur[:, k] + d[:, k])
            u2 = limit_fall(u, zs, float(ds_["s"]), float(ds_["z_lo"]), float(ds_["z_hi"]))
            d[:, k] = d[:, k] + sign * (u2 - u)

    P = np.asarray(P, float)
    z = P[:, 2]
    di = [np.interp(z, zs, d[:, k]) for k in range(4)]
    ci = [np.interp(z, zs, cur[:, k]) for k in range(4)]
    ax = np.interp(z, zs, T["axis_x"])
    out = P.copy()
    x = P[:, 0]
    side = np.where(x >= 0, 1.0, -1.0)
    ca = side * np.abs(ax)                                                      # the axis of the leg the vertex belongs to (the midline above the crotch)
    # +x side: t = 0 at the axis, 1 at the extreme
    th = _smooth(None, (x - ca) / np.maximum(ci[0] - ca, 1e-3))
    tl = _smooth(None, (ca - x) / np.maximum(ca - ci[1], 1e-3))
    out[:, 0] = x + np.where((side > 0) & (x >= ca), di[0] * th, 0.0) + np.where((side < 0) & (x <= ca), di[1] * tl, 0.0)      # only the OUTER half of each leg moves (the inner halves would collide at the midline)
    y = P[:, 1]
    yh = _smooth(None, (y - y_axis) / np.maximum(ci[2] - y_axis, 1e-3))
    yl = _smooth(None, (y_axis - y) / np.maximum(y_axis - ci[3], 1e-3))
    out[:, 1] = y + np.where(y >= y_axis, di[2] * yh, di[3] * yl)
    info = {"z_in": list(z_in), "z_in_depth": list(z_in_depth), "z_out": list(z_out), "ease": dict(ease) if ease else None, "smooth_sigma": smooth_sigma, "max_shift_mm": float(np.abs(out - P).max() * 1000.0),
            "table_mm": {"z": [float(a) for a in zs[::5]], "cur": [[round(float(c) * 1000, 1) for c in row] for row in T["cur"][::5]], "target": [[round(float(c) * 1000, 1) for c in row] for row in T["tgt"][::5]]}}
    return out, info


def limit_to_clearance(P_old, P_new, BV, BF, shell_F, cfg):
    """Body-aware limit on one shaping pass (intent-bound `ease.clearance_limit`).  The shaping moves each row by the shift of its four extremes, so vertices between the extremes (front/back diagonals, where the body bulges) are
    carried INTO the body: 23,800 shell vertices of z 0.84-0.94 end up inside it (min -20 mm) and the source-fit clearance repair later lifts them as a smooth field, which bumps the lateral outline (right side, z 0.88: +4.5 mm)
    and pushes cloth (T4).  Here each moved vertex keeps the largest fraction `s` of its own shift that holds clearance >= min(cfg floor_mm, the clearance it had); `s` is then relaxed over the mesh `smooth_iters` times
    (never above a vertex's own limit), so the limit leaves no ridge.  Vertices outside [z_lo, z_hi] and unmoved vertices are untouched.  Returns (P, number of vertices that needed a limit)."""
    from scipy.sparse import coo_matrix
    from tools.phase import clearance as CL
    from tools.phase import s2_garment_derive as D_
    D_.install_robust_sign()
    P_old, P_new = np.asarray(P_old, float), np.asarray(P_new, float)
    floor = float(cfg["floor_mm"])
    F = np.asarray(shell_F, np.int64)
    used = np.zeros(len(P_old), bool)
    used[F.reshape(-1)] = True
    mv = np.flatnonzero(used & (np.linalg.norm(P_new - P_old, axis=1) > 1e-6) & (P_old[:, 2] > float(cfg["z_lo"])) & (P_old[:, 2] < float(cfg["z_hi"])))
    if not len(mv):
        return P_new, 0
    c_old = CL.signed_clearance(P_old[mv], BV, BF) * 1000.0
    c_new = CL.signed_clearance(P_new[mv], BV, BF) * 1000.0
    need = c_new < np.minimum(floor, c_old)
    if not need.any():
        return P_new, 0
    sel, lim = mv[need], np.minimum(floor, c_old[need])
    lo, hi = np.zeros(len(sel)), np.ones(len(sel))
    for _ in range(int(cfg.get("bisect_steps", 8))):
        mid = 0.5 * (lo + hi)
        good = CL.signed_clearance(P_old[sel] + (P_new[sel] - P_old[sel]) * mid[:, None], BV, BF) * 1000.0 >= lim
        lo, hi = np.where(good, mid, lo), np.where(good, hi, mid)
    s_ = np.ones(len(P_old))
    s_[sel] = lo
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    ln = np.linalg.norm(P_old[e[:, 0]] - P_old[e[:, 1]], axis=1)
    w = np.clip((np.median(ln) / np.maximum(ln, 1e-6)) ** 2, 0.1, 50.0)       # EDGE-LENGTH weights: a sub-millimetre edge (the dense shell has them at the tail root) ties its two ends together, so two vertices 0.2 mm apart never hold fractions that differ enough to stretch the edge 5x
    A = coo_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(len(P_old), len(P_old))).tocsr()
    wsum = np.asarray(A.sum(1)).ravel()
    deg = np.asarray((A > 0).sum(1)).ravel()
    w_self = wsum / np.maximum(deg, 1)
    for _ in range(int(cfg["smooth_iters"])):
        s_ = np.minimum(s_, (A @ s_ + w_self * s_) / (wsum + w_self + 1e-12))
    s_[(P_old[:, 2] <= float(cfg["z_lo"])) | (P_old[:, 2] >= float(cfg["z_hi"]))] = 1.0          # the relaxation does not leak out of the declared height range
    out = P_new.copy()
    held = np.flatnonzero(s_ < 1.0)                         # every other vertex stays byte-identical to the shaping's own result
    out[held] = P_old[held] + (P_new[held] - P_old[held]) * s_[held, None]
    return out, int(need.sum())


def midline_clamp(V, BV, BF, x_min=0.0103, z_hi=0.8255, fade_m=0.006, min_clear_mm=2.2):
    """T12 (crotch profile): below the body's crotch apex no garment surface may cross the midline slab |x| <= 10 mm.  Between the legs the body's own gap is only 13-14 mm half-width at z 0.78-0.81, so a wall that
    hugs the inner thigh (3.8 mm standoff) sits at |x| ~ 9.4 mm, 0.6 mm inside the slab; the window that clears both the slab and the body's 2.2 mm floor is 10.0-10.8 mm.  Vertices with z < z_hi and |x| < x_min are
    moved horizontally to |x| = x_min (smoothly over `fade_m` below z_hi) when that keeps the exact body clearance >= `min_clear_mm`; others stay.  Applied LAST, once (its displacement is counted by the ledger).
    The sign of x decides the leg: a vertex that crossed the midline would be mirrored (not seen in practice: the walls are >= 20 mm apart below the crotch).  Returns (V', n_moved)."""
    from tools.phase import surface_distance as SD
    V = np.asarray(V, float).copy()
    z = V[:, 2]
    w = np.clip((z_hi - z) / fade_m, 0.0, 1.0)
    cand = np.flatnonzero((w > 0) & (np.abs(V[:, 0]) < x_min) & (z > 0.30))
    if not len(cand):
        return V, 0
    s = np.where(V[cand, 0] >= 0, 1.0, -1.0)
    x_new = s * (np.abs(V[cand, 0]) + (x_min - np.abs(V[cand, 0])) * w[cand])
    P = V[cand].copy()
    P[:, 0] = x_new
    md = SD.MeshDistance(np.asarray(BV, float), BF)
    ok = md.distance(P) * 1000.0 >= min_clear_mm
    V[cand[ok], 0] = P[ok, 0]
    return V, int(ok.sum())


def separate_legs(Ws, G, keep, BV, z_hi=0.8255, x_min=0.0103, fade_m=0.02, z_split=0.80):
    """f4 / T12.  Below the body's crotch apex the two legs must not touch: the sheet shows a slit between them to R ~ 1.07, and the generation's thigh billow fills it (28,000 source vertices inside |x| < 10 mm at z 0.49-0.82,
    337 faces crossing the midline), which after the retopology becomes cloth webs across the gap (the lowest midline point of D / f3 / this lineage was at z 0.27-0.52).  Steps: (1) drop the faces that cross the midline
    below z_hi (a membrane between the legs); (2) label the two legs by connectivity of the faces below z_split (the two largest components, side = sign of their mean x), the rest by the nearest labelled vertex;
    (3) move each leg's vertices to its own side of |x| = x_min (smoothly over `fade_m` below z_hi).  Returns (Ws', keep', info).  Assumption: the legs are the two largest components below z_split."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    Ws = np.asarray(Ws, float).copy()
    W0 = Ws.copy()
    tri = Ws[G]
    cross = keep & (tri[:, :, 0].min(1) < -0.002) & (tri[:, :, 0].max(1) > 0.002) & (tri[:, :, 2].max(1) < z_hi)
    keep2 = keep & ~cross
    cen_z = tri[:, :, 2].mean(1)
    low = keep2 & (cen_z < z_split)
    Fl = G[low]
    n = len(Ws)
    e = np.vstack([Fl[:, [0, 1]], Fl[:, [1, 2]], Fl[:, [2, 0]]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    nc, lab = connected_components(A, directed=False)
    used = np.zeros(n, bool)
    used[Fl.reshape(-1)] = True
    cnt = np.bincount(lab[used], minlength=nc)
    top = np.argsort(-cnt)[:2]
    side = np.zeros(n)
    for c in top:
        m = used & (lab == c)
        side[m] = 1.0 if Ws[m, 0].mean() > 0 else -1.0
    info = {"cross_faces_dropped": int(cross.sum()), "components_below_split": int(len(cnt[cnt > 0])), "leg_sizes": [int(cnt[c]) for c in top], "leg_sides": [float(side[used & (lab == c)][0]) for c in top]}
    lab_idx = np.flatnonzero(side != 0)
    other = np.flatnonzero((side == 0) & (Ws[:, 2] < z_hi + 0.01))
    if len(other) and len(lab_idx):
        d, j = cKDTree(Ws[lab_idx]).query(Ws[other])
        near = d < 0.06
        side[other[near]] = side[lab_idx[j[near]]]
        side[other[~near]] = np.where(Ws[other[~near], 0] >= 0, 1.0, -1.0)
    w = np.clip((z_hi - Ws[:, 2]) / fade_m, 0.0, 1.0) * (Ws[:, 2] > 0.30)
    xt = side * np.maximum(side * Ws[:, 0], x_min)
    moved = (side != 0) & (w > 0) & (np.abs(xt - Ws[:, 0]) > 1e-9)
    Ws[moved, 0] = Ws[moved, 0] + (xt[moved] - Ws[moved, 0]) * w[moved]
    info["vertices_moved"] = int(moved.sum())
    info["max_shift_mm"] = float(np.abs(Ws[moved, 0] - W0[moved, 0]).max() * 1000.0) if moved.any() else 0.0
    return Ws, keep2, info
