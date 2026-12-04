"""Fit diagnostics for iris / pupil ellipses: angular coverage, conditioning, residuals, bootstrap stability (UNCONSTRAINED fits).

The fits carry NO priors (axis ratio / radius are validity checks in `factory.qa.eye_observability`, never constraints), so a short
arc cannot be rescued into a plausible-looking number.  Thresholds come from the frozen-parameters file, never from this module.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.optimize import least_squares


def _residual_fn(P):
    def resid(q):
        cx, cy, a, b, th = q
        c, s = math.cos(th), math.sin(th)
        x, y = P[:, 0] - cx, P[:, 1] - cy
        u, v = c * x + s * y, -s * x + c * y
        return (np.sqrt((u / a) ** 2 + (v / b) ** 2) - 1.0) * math.sqrt(abs(a * b))
    return resid


def _start(P):
    c0 = P.mean(0)
    w_, v_ = np.linalg.eigh(np.cov((P - c0).T))
    return [c0[0], c0[1], 2 * math.sqrt(max(w_[1], 1e-6)), 2 * math.sqrt(max(w_[0], 1e-6)), math.atan2(v_[1, 1], v_[0, 1])]


def geometric_fit(P, start=None, loss="soft_l1"):
    """Unconstrained geometric ellipse fit (only a > b > 0 and finite)."""
    q0 = start or _start(P)
    lo = [-1e5, -1e5, 0.5, 0.5, -10.0]
    hi = [1e5, 1e5, 1e4, 1e4, 10.0]
    sol = least_squares(_residual_fn(P), np.clip(q0, lo, hi), loss=loss, f_scale=1.5, bounds=(lo, hi))
    return sol


def _angles(P, q):
    cx, cy, a, b, th = q
    c, s = math.cos(th), math.sin(th)
    x, y = P[:, 0] - cx, P[:, 1] - cy
    return np.degrees(np.arctan2((-s * x + c * y) / b, (c * x + s * y) / a))


def coverage(P, q, bin_deg):
    """Occupied fraction of `bin_deg` angular bins around the fitted ellipse and the largest angular gap (degrees)."""
    ph = np.sort(_angles(P, q) % 360.0)
    nb = int(round(360.0 / bin_deg))
    occ = np.zeros(nb, bool)
    occ[np.minimum((ph / bin_deg).astype(int), nb - 1)] = True
    gaps = np.diff(np.concatenate([ph, [ph[0] + 360.0]]))
    return float(occ.mean()), float(gaps.max())


def diagnostics(pts_px, chart, aperture_mask, res_mm, params, seed_offset=0):
    """Metrics of one boundary-point set (see `factory.qa.eye_observability.judge_fit`); None when there is nothing to fit."""
    if pts_px is None or len(pts_px) < 8:
        return None
    P = pts_px.astype(float)
    n = len(P)
    try:
        sol = geometric_fit(P)
    except Exception:
        return dict(points=n, finite=False)
    q = sol.x
    cx, cy, a, b, th = q
    if b > a:
        a, b, th = b, a, th + math.pi / 2
        q = np.array([cx, cy, a, b, th])
    r = _residual_fn(P)(q)
    dof = max(n - 5, 1)
    s2 = float((r ** 2).sum() / dof)
    J = sol.jac
    jn = J / np.maximum(np.linalg.norm(J, axis=0, keepdims=True), 1e-12)
    sv = np.linalg.svd(jn, compute_uv=False)
    ratio = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.0
    try:
        cov = s2 * np.linalg.pinv(J.T @ J)
        c_sig = math.sqrt(max(cov[0, 0] + cov[1, 1], 0.0)) * res_mm
        r_sig = math.sqrt(max(cov[2, 2], cov[3, 3], 0.0)) * res_mm
    except np.linalg.LinAlgError:
        c_sig = r_sig = float("inf")
    cov_frac, gap = coverage(P, q, params["angular_bin_deg"])
    # block bootstrap over 30-degree arcs of the boundary
    ph = _angles(P, q) % 360.0
    blk = (ph // params["bootstrap_block_deg"]).astype(int)
    blocks = [np.flatnonzero(blk == k) for k in np.unique(blk)]
    rng = np.random.default_rng(params["bootstrap_seed"] + seed_offset)
    cs = []
    for _ in range(params["bootstrap_resamples"]):
        pick = rng.integers(0, len(blocks), len(blocks))
        idx = np.concatenate([blocks[k] for k in pick])
        try:
            sb = geometric_fit(P[idx], start=list(q))
            cs.append(sb.x[:2])
        except Exception:
            cs.append(np.array([np.nan, np.nan]))
    cs = np.array(cs)
    ok = np.isfinite(cs).all(1)
    boot = float(math.sqrt(np.var(cs[ok, 0]) + np.var(cs[ok, 1])) * res_mm) if ok.sum() >= 10 else float("inf")
    half, res = chart["half"], chart["res"]
    nn = chart["n"]
    em = np.zeros((nn, nn), np.uint8)
    cv2.ellipse(em, ((float(q[0]), float(q[1])), (2 * float(q[2]), 2 * float(q[3])), math.degrees(float(q[4]))), 1, -1)
    em = em.astype(bool)
    return dict(points=n, finite=bool(np.isfinite(q).all() and np.isfinite(r).all()),
                centre_local_mm=[(-half + (float(q[0]) + 0.5) * res) * 1000.0, (-half + (float(q[1]) + 0.5) * res) * 1000.0],
                semi_axes_mm=[float(q[2]) * res_mm, float(q[3]) * res_mm], mean_radius_mm=0.5 * (float(q[2]) + float(q[3])) * res_mm,
                angle_deg=math.degrees(float(q[4])), coverage_fraction=cov_frac, max_gap_deg=gap, centre_sigma_mm=c_sig, radius_sigma_mm=r_sig,
                singular_ratio=ratio, rms_residual_mm=float(math.sqrt(np.mean(r ** 2))) * res_mm, bootstrap_centre_std_mm=boot,
                occluded_fraction=float((em & ~aperture_mask).sum() / max(em.sum(), 1)))


def direct_centre(pts_px, chart):
    """Independent direct least-squares (Fitzgibbon) centre of the same points, in local mm; None if it cannot be fitted."""
    if pts_px is None or len(pts_px) < 8:
        return None
    try:
        (cx, cy), _, _ = cv2.fitEllipse(pts_px.astype(np.float32))
    except cv2.error:
        return None
    half, res = chart["half"], chart["res"]
    return [(-half + (cx + 0.5) * res) * 1000.0, (-half + (cy + 0.5) * res) * 1000.0]
