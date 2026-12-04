"""Landmark CUES for the arm, each an independent reading of the surface (pure numpy).

Companion of `landmarks.py` (isolation, stations, rulers). Every cue here
returns a `Cue`; `Cue.status == UNDEFINED` (value None) is the cue's own
refusal, with the reason. The rules the module holds:

  * a straight tube or a monotone taper returns UNDEFINED, never a number;
  * the MINIMUM ITSELF is quoted, never the middle of an asymmetric band;
  * a garment rim band may be EXCLUDED so it cannot create the feature, and
    the exclusion is counted in the result;
  * `compare_cues` groups agreeing cues and reports disagreement; it never
    averages.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

UNDEFINED = "UNDEFINED"
MEASURED = "MEASURED"

#: 1/mm. A crest with a radius of curvature above 2 m is a straight line to this
#: module; without a floor a perfectly straight run (noise 0) admits float dust.
ABS_CURVATURE_FLOOR = 5e-4


@dataclass
class Cue:
    name: str
    status: str                       # MEASURED | UNDEFINED
    value: float | None = None        # station on the caller's coordinate
    spread: tuple | None = None       # (lo, hi) admissible range on the same coordinate
    reason: str = ""                  # why UNDEFINED (or a caveat when MEASURED)
    detail: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        def conv(v):
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.floating, np.integer)):
                return v.item()
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [conv(x) for x in v]
            return v
        return {"name": self.name, "status": self.status, "value": conv(self.value),
                "spread": conv(self.spread), "reason": self.reason,
                "detail": conv(self.detail)}


def undefined(name, reason, **detail) -> Cue:
    return Cue(name, UNDEFINED, None, None, reason, dict(detail))


def _moving_mean(y, w):
    """Centred moving mean, NaN-aware, edge windows shrink (need >= half a window)."""
    y = np.asarray(y, float)
    n = len(y)
    out = np.full(n, np.nan)
    h = w // 2
    for i in range(n):
        seg = y[max(0, i - h):min(n, i + h + 1)]
        seg = seg[np.isfinite(seg)]
        if seg.size >= max(1, w // 2 + 1) and np.isfinite(y[i]):
            out[i] = seg.mean()
    return out


def resample_profile(x, y, ok, step):
    """A gappy profile on a uniform grid. Invalid samples stay NaN and a gap
    wider than 2.5 steps is never interpolated across."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.asarray(ok, bool) & np.isfinite(y)
    grid = np.arange(x.min(), x.max() + 1e-9, step)
    out = np.full(len(grid), np.nan)
    xv, yv = x[ok], y[ok]
    if xv.size < 2:
        return grid, out
    o = np.argsort(xv)
    xv, yv = xv[o], yv[o]
    for i, g in enumerate(grid):
        j = int(np.searchsorted(xv, g))
        if j == 0:
            if abs(xv[0] - g) < 1e-6:
                out[i] = yv[0]
            continue
        if j == len(xv):
            continue
        if xv[j] - xv[j - 1] > 2.5 * step:
            continue
        w = (g - xv[j - 1]) / (xv[j] - xv[j - 1])
        out[i] = yv[j - 1] * (1 - w) + yv[j] * w
    return grid, out


def _extremum_runs(ys, sign, idx, allow_edge=False):
    """Local extrema (sign=-1 minima, +1 maxima) of a smoothed profile with the
    walk-out bounds (lo, hi) to the monotone shoulders on each side."""
    out = []
    n = len(ys)
    for i in idx[1:-1]:
        if not (np.isfinite(ys[i - 1]) and np.isfinite(ys[i + 1])):
            continue
        a, b, c = sign * ys[i - 1], sign * ys[i], sign * ys[i + 1]
        if (b >= a and b > c) or (b > a and b >= c):
            lo = i
            while lo - 1 >= 0 and np.isfinite(ys[lo - 1]) and sign * ys[lo - 1] <= sign * ys[lo]:
                lo -= 1
            hi = i
            while hi + 1 < n and np.isfinite(ys[hi + 1]) and sign * ys[hi + 1] <= sign * ys[hi]:
                hi += 1
            if lo == i or hi == i:
                continue
            if not allow_edge and (lo <= idx[0] or hi >= idx[-1]):
                continue        # a data wall is not a belly
            out.append((i, lo, hi))
    return out


def waist_minimum(x, y, ok, *, name="girth-waist", smooth_mm=12.0, step=2.0,
                  min_prominence_rel=0.015, band_fraction=0.5, exclude=None, allow_edge=False):
    """The local MINIMUM of a girth profile that has a larger girth on BOTH sides.

    `x` station coordinate, `y` girth (perimeter), `ok` validity; `exclude` a
    boolean array of stations that are not eligible (a garment rim band): they
    are neither minima nor bellies. A monotone taper, a straight cylinder and a
    profile whose only minimum sits at an exclusion boundary are UNDEFINED.

    The value is the station of the SMALLEST valid girth within one smoothing
    window of the smoothed minimum, never the middle of the band. `detail`
    reports the band over which the smoothed girth stays within
    `band_fraction` of the waist depth, whether the band is ASYMMETRIC about
    the minimum, the bellies, and every other prominent minimum (`others`).
    """
    x = np.asarray(x, float)
    use = np.asarray(ok, bool).copy()
    ex = np.zeros(len(x), bool) if exclude is None else np.asarray(exclude, bool)
    use &= ~ex
    grid, yg = resample_profile(x, y, use, step)
    w = max(3, int(round(smooth_mm / step)) | 1)
    ys = _moving_mean(yg, w)
    idx = np.flatnonzero(np.isfinite(ys))
    if idx.size < 5:
        return undefined(name, "too few valid, non-excluded stations",
                         excluded=int(ex.sum()), eligible=int(use.sum()))
    minima = []
    for i, lo, hi in _extremum_runs(ys, -1, idx, allow_edge):
        depth = min(ys[lo], ys[hi]) - ys[i]
        if depth >= min_prominence_rel * ys[i]:
            minima.append((float(depth), i, lo, hi))
    if not minima:
        return undefined(name, "no minimum with a larger girth on both sides "
                         "(monotone taper or straight tube in the eligible stations)",
                         excluded=int(ex.sum()), eligible=int(use.sum()))
    minima.sort(reverse=True)
    depth, i, lo, hi = minima[0]
    win = np.flatnonzero(np.isfinite(yg) & (np.abs(grid - grid[i]) <= smooth_mm))
    j = int(win[int(np.argmin(yg[win]))])
    thr = ys[i] + band_fraction * depth
    a = i
    while a - 1 >= 0 and np.isfinite(ys[a - 1]) and ys[a - 1] <= thr:
        a -= 1
    b = i
    while b + 1 < len(ys) and np.isfinite(ys[b + 1]) and ys[b + 1] <= thr:
        b += 1
    left, right = float(grid[i] - grid[a]), float(grid[b] - grid[i])
    asym = abs(left - right) > max(2 * step, 0.25 * (left + right))
    return Cue(name, MEASURED, float(grid[j]), (float(grid[a]), float(grid[b])),
               "band ASYMMETRIC about the minimum: the minimum itself is quoted, not the band middle"
               if asym else "",
               {"girth_at_min": float(yg[j]), "smoothed_min_station": float(grid[i]),
                "depth": depth, "depth_rel": float(depth / ys[i]),
                "proximal_belly_station": float(grid[lo]), "distal_belly_station": float(grid[hi]),
                "band": [float(grid[a]), float(grid[b])], "band_half_widths": [left, right],
                "band_asymmetric": bool(asym),
                "edge_truncated": bool(lo <= idx[0] or hi >= idx[-1]),
                "others": [{"station": float(grid[m[1]]), "depth": m[0]} for m in minima[1:]],
                "excluded_stations": int(ex.sum())})


def _line_fit(u, v):
    A = np.stack([u, np.ones_like(u)], axis=1)
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    res = v - A @ coef
    return coef, float((res ** 2).sum())


def corner_two_line(u, v, *, name="corner", guard=10.0, min_side=30.0,
                    min_angle_deg=4.0, min_gain=0.5, tol_rel=1.5, boundary_slack=3.0, min_gain_vs_curve=0.6):
    """Corner of a curve v(u) as the break of a two-line least-squares fit.

    Every break at least `min_side` from either end is tried; each line is fitted
    only to samples at least `guard` from the break (a rounded corner biases a
    fit that includes it). UNDEFINED when
      * the best two-line error is not below `min_gain` x the one-line error
        (a corner is not distinguishable from a straight or smoothly curved run), or
      * the angle between the two lines is below `min_angle_deg`.
    `spread` is the range of breaks whose error is within `tol_rel` x the best
    (the admissible-break spread); a broad spread is reported, not hidden. A best
    break within `boundary_slack` of the edge of the searched range is also
    UNDEFINED (the fit is choosing one line, not finding a corner).
    """
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    o = np.argsort(u)
    u, v = u[o], v[o]
    if len(u) < 8 or (u[-1] - u[0]) < 2 * min_side + 2 * guard:
        return undefined(name, "curve too short for a guarded two-line fit")
    _, e1 = _line_fit(u, v)
    fits = []
    for b in np.arange(u[0] + min_side, u[-1] - min_side, max(1.0, (u[-1] - u[0]) / 400.0)):
        Lm, Rm = u <= b - guard, u >= b + guard
        if Lm.sum() < 4 or Rm.sum() < 4:
            continue
        (a1, _), eL = _line_fit(u[Lm], v[Lm])
        (a2, _), eR = _line_fit(u[Rm], v[Rm])
        fits.append((eL + eR, float(b), math.degrees(abs(math.atan(a2) - math.atan(a1)))))
    if not fits:
        return undefined(name, "no admissible break")
    best = min(fits, key=lambda f: f[0])
    near = [f for f in fits if f[0] <= tol_rel * best[0] + 1e-12]
    # the guard band makes the error of a SHARP kink flat over +-guard: the corner is the
    # middle of that plateau (errors within 10% of the best), not its first sample
    plateau = sorted(f[1] for f in fits if f[0] <= 1.1 * best[0] + 1e-9 * max(e1, 1.0))
    best = (best[0], float(np.median(plateau)), best[2])
    detail = {"one_line_error": e1, "two_line_error": best[0], "angle_deg": best[2],
              "breaks_tested": len(fits), "admissible": len(near)}
    b_lo, b_hi = u[0] + min_side, u[-1] - min_side
    detail["search_range"] = [float(b_lo), float(b_hi)]
    if best[1] <= b_lo + boundary_slack or best[1] >= b_hi - boundary_slack:
        return undefined(name, f"the best break ({best[1]:.1f}) is pinned to the edge of the search range "
                         f"[{b_lo:.1f}, {b_hi:.1f}]: a break at the boundary is the fit preferring one "
                         "straight line over a corner", **detail)
    if e1 <= 0 or best[0] > min_gain * e1:
        ratio = best[0] / e1 if e1 > 0 else float("nan")
        return undefined(name, f"two lines do not beat one line (error ratio {ratio:.2f} > "
                         f"{min_gain}): no corner is distinguishable", **detail)
    # a CORNER must beat a SMOOTH CURVE, not only a straight line: two lines fit any
    # circular arc far better than one line does and would report a corner at its middle
    A2 = np.stack([u * u, u, np.ones_like(u)], axis=1)
    cq, *_ = np.linalg.lstsq(A2, v, rcond=None)
    e_quad = float(((v - A2 @ cq) ** 2).sum())
    detail["quadratic_error"] = e_quad
    if best[0] > min_gain_vs_curve * e_quad:
        ratio_q = best[0] / e_quad if e_quad > 0 else float("inf")
        return undefined(name, f"two lines do not beat a smooth quadratic (error ratio "
                         f"{ratio_q:.2f} > {min_gain_vs_curve}): a smooth arc, not a corner", **detail)
    if best[2] < min_angle_deg:
        return undefined(name, f"break angle {best[2]:.1f} deg < {min_angle_deg} deg", **detail)
    return Cue(name, MEASURED, best[1], (min(f[1] for f in near), max(f[1] for f in near)), "", detail)


def breadth_peak(x, y, ok, *, name="epicondylar-breadth", smooth_mm=10.0, step=2.0,
                 min_prominence_mm=2.0, exclude=None, allow_edge=False):
    """Peak of a per-station breadth (extent along the hinge direction).

    A peak needs `min_prominence_mm` of drop on BOTH sides among the eligible
    stations; a breadth that only rises or only falls (a taper) is UNDEFINED.
    The value is the highest smoothed sample; the spread is the width at half
    prominence (reported alongside, never substituted for the peak).
    """
    x = np.asarray(x, float)
    use = np.asarray(ok, bool).copy()
    ex = np.zeros(len(x), bool) if exclude is None else np.asarray(exclude, bool)
    use &= ~ex
    grid, yg = resample_profile(x, y, use, step)
    w = max(3, int(round(smooth_mm / step)) | 1)
    ys = _moving_mean(yg, w)
    idx = np.flatnonzero(np.isfinite(ys))
    if idx.size < 5:
        return undefined(name, "too few valid, non-excluded stations")
    cands = []
    for i, lo, hi in _extremum_runs(ys, +1, idx, allow_edge):
        prom = float(min(ys[i] - ys[lo], ys[i] - ys[hi]))
        if prom >= min_prominence_mm:
            cands.append((prom, i, bool(lo <= idx[0] or hi >= idx[-1])))
    if not cands:
        return undefined(name, f"no peak with >= {min_prominence_mm} mm drop on both sides "
                         "(breadth only rises or only falls)")
    cands.sort(reverse=True)
    prom, i, edge = cands[0]
    half = ys[i] - 0.5 * prom
    a = i
    while a - 1 >= 0 and np.isfinite(ys[a - 1]) and ys[a - 1] >= half:
        a -= 1
    b = i
    while b + 1 < len(ys) and np.isfinite(ys[b + 1]) and ys[b + 1] >= half:
        b += 1
    return Cue(name, MEASURED, float(grid[i]), (float(grid[a]), float(grid[b])),
               "one flank runs to the edge of the data: the prominence is a lower bound" if edge else "",
               {"peak_breadth": float(ys[i]), "prominence": prom, "edge_truncated": edge,
                "others": [{"station": float(grid[c[1]]), "prominence": c[0]} for c in cands[1:]]})


def curvature_extremum(u, v, *, name="curvature", smooth_mm=20.0, sign=+1,
                       min_prominence=None, guard=15.0):
    """Station of the largest signed curvature of a silhouette v(u): sign=+1 a
    crest (convex outward for an upper curve), -1 a trough. UNDEFINED unless the
    extremum stands clear (`min_prominence`, default 3x the run's median absolute
    curvature) of the run's own curvature noise."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    o = np.argsort(u)
    u, v = u[o], v[o]
    grid = np.arange(u[0], u[-1] + 1e-9, 1.0)
    vg = np.interp(grid, u, v)
    vs = _moving_mean(vg, max(3, int(smooth_mm) | 1))
    d1 = np.gradient(vs, grid)
    d2 = np.gradient(d1, grid)
    k = -d2 / (1 + d1 ** 2) ** 1.5 * sign
    m = (grid > grid[0] + guard) & (grid < grid[-1] - guard) & np.isfinite(k)
    if m.sum() < 10:
        return undefined(name, "curve too short")
    i = int(np.argmax(np.where(m, k, -np.inf)))
    noise = float(np.median(np.abs(k[m])))
    thr = max(3.0 * noise, ABS_CURVATURE_FLOOR) if min_prominence is None else min_prominence
    if k[i] <= 0 or k[i] < thr:
        return undefined(name, "no curvature extremum stands clear of the run's own curvature",
                         peak=float(k[i]), noise=noise)
    half = 0.5 * k[i]
    a = i
    while a - 1 >= 0 and m[a - 1] and k[a - 1] >= half:
        a -= 1
    b = i
    while b + 1 < len(k) and m[b + 1] and k[b + 1] >= half:
        b += 1
    return Cue(name, MEASURED, float(grid[i]), (float(grid[a]), float(grid[b])), "",
               {"peak_curvature": float(k[i]), "noise": noise})


def compare_cues(cues, tolerance):
    """Group MEASURED cues whose values lie within `tolerance` of a neighbour
    (single link on the sorted values). No mean is computed anywhere:
    disagreement is a result."""
    meas = sorted((c for c in cues if c.status == MEASURED and c.value is not None),
                  key=lambda c: c.value)
    groups = []
    for c in meas:
        if groups and c.value - groups[-1][-1].value <= tolerance:
            groups[-1].append(c)
        else:
            groups.append([c])
    return {"groups": [[c.name for c in g] for g in groups],
            "agree": len(groups) == 1 and len(meas) >= 2,
            "undefined": [c.name for c in cues if c.status != MEASURED],
            "values": {c.name: c.value for c in meas}}
