"""Z2b trouser silhouette: per-height ring radius from the approved pack sheet B2, round rings, waviness detector.

Why: the billow shell was the body's own surface offset along its normals, so the thigh muscles and the glutes came through as three broad lobes per leg.  The pack's B2 sheet is a tight, even balloon: every
horizontal section of a leg is a CIRCLE whose radius follows one smooth profile and which is gathered only at the cuff.

  R_PROFILE        ring radius (m) against height, read from refined/B2_trousers.jpg (front view; leg width at each height x the sheet's metres-per-pixel from the waist-to-cuff height, 0.855 m waist-to-cuff over the 790 px between the sash line and the cuff top):
                   widest (about 138 mm) near the knee, 125 mm at mid thigh, pulled in to the 60 mm ankle gather over the last 10 cm.
  roundify         moves every shell vertex below the hip onto a circle about its leg axis: radius = max(profile, the body ring's maximum + clearance), smoothed over height, blended in over the hip.
  ring_stats       per ring (bin of 12 mm), per leg: mean radius, waviness = std of the radius about the ring's mean / mean (the low-frequency lobes), deviation of the mean from the profile.
  GATHER_Z         the cuff zone (and only it) may carry folds; the detector reads rings OUTSIDE it.
"""
from __future__ import annotations

import numpy as np

R_Z = np.array([0.19, 0.21, 0.23, 0.255, 0.29, 0.34, 0.43, 0.52, 0.62, 0.71, 0.80])
R_M = np.array([0.060, 0.068, 0.080, 0.103, 0.119, 0.133, 0.138, 0.134, 0.131, 0.117, 0.108])   # outer edge from B2: 0.268 m from the mid-plane at z 0.62, 0.24 at 0.71, 0.22 at 0.79 (inner edge held at the mid-plane gap)
GATHER_Z = (0.19, 0.28)
RING_Z = (0.28, 0.50)                    # the rings the detector reads: outside the cuff gather, below mid thigh (above it the thighs are close together and elliptical, the glutes and inner thighs govern the section, and the shell stays body-fitted)
HIP_BLEND = (0.50, 0.68)                 # roundify weight 1 below 0.50, 0 above 0.68: the balloon eases into the body-fitted hip shell


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def profile(z):
    return np.interp(z, R_Z, R_M)


def leg_axis(P, z, side, half=0.012):
    m = (np.abs(P[:, 2] - z) < half) & ((P[:, 0] > 0.0) if side > 0 else (P[:, 0] < 0.0))
    return P[m, :2].mean(axis=0) if m.sum() > 3 else None


def ring_stats(P, sides=(1, -1), z_lo=RING_Z[0], z_hi=RING_Z[1], step=0.012):
    """Per ring and leg: dict(z, side, mean_r, waviness, dev_to_profile_mm).  Vertices of a leg are those on its side of the mid-plane; its ring centre is the circle fit (least squares) of the ring."""
    rows = []
    for side in sides:
        sel = (P[:, 0] > 0.0) if side > 0 else (P[:, 0] < 0.0)
        for z in np.arange(z_lo, z_hi + 1e-9, step):
            m = sel & (np.abs(P[:, 2] - z) < step / 2)
            if m.sum() < 12:
                continue
            xy = P[m, :2]
            A = np.c_[2 * xy, np.ones(len(xy))]
            b = (xy ** 2).sum(axis=1)
            c, *_ = np.linalg.lstsq(A, b, rcond=None)
            ctr = c[:2]
            r = np.linalg.norm(xy - ctr, axis=1)
            rows.append({"z": float(z), "side": int(side), "mean_r": float(r.mean()), "waviness": float(r.std() / r.mean()),
                         "dev_to_profile_mm": float(1000 * (r.mean() - profile(z)))})
    return rows


def waviness_gate(P, max_waviness=0.05, max_dev_mm=6.0):
    rows = ring_stats(P)
    worst_w = max(r["waviness"] for r in rows)
    worst_d = max(abs(r["dev_to_profile_mm"]) for r in rows)
    return {"rings": len(rows), "worst_waviness": worst_w, "worst_dev_mm": worst_d, "max_waviness": max_waviness, "max_dev_mm": max_dev_mm,
            "pass": bool(worst_w <= max_waviness and worst_d <= max_dev_mm), "rows": rows}


def LEGMASK(V):
    return (np.abs(V[:, 0]) < 0.30) & (V[:, 1] < 0.12)


def leg_centres_clean(body_V, zg):
    """Axis (x, y) of each leg per height: the centre of the ring's bounding box over the leg vertices (tail and hands excluded)."""
    out = []
    for side in (1, -1):
        c = []
        for z in zg:
            m = (np.abs(body_V[:, 2] - z) < 0.012) & ((body_V[:, 0] > 0.02) if side > 0 else (body_V[:, 0] < -0.02)) & LEGMASK(body_V)
            xy = body_V[m, :2]
            c.append(0.5 * (xy.min(axis=0) + xy.max(axis=0)) if len(xy) > 3 else [np.nan, np.nan])
        c = np.array(c)
        for k in range(2):
            ok = np.isfinite(c[:, k])
            c[:, k] = np.interp(zg, zg[ok], c[ok, k])
        out.append(c)
    return out[0], out[1]


def roundify(P, body_V, centres, clearance=0.012, smooth=0.05, mid_gap=0.012):
    """P: shell vertices.  centres: (zs, cl, cr) leg axis (x, y) per height (tools.phase.y4_garments.leg_centres).  Returns the shell with every vertex below the hip moved onto its leg's circle.

    The circle is centred on the leg axis shifted outward just far enough that the two legs' circles keep `mid_gap` between them (the character stands with its thighs closer than the pack's trousers are wide);
    its radius is max(profile, the body ring's maximum about THAT centre + clearance), both smoothed over height so every ring is a circle and the rings stack into one smooth balloon."""
    P = P.copy()
    out = P.copy()
    zg = np.arange(0.18, 0.86, 0.01)
    zs = zg
    cl, cr = leg_centres_clean(body_V, zg)
    k = max(1, int(round(smooth / 0.01)))

    def box(a):
        pad = np.pad(a, k, mode="edge")
        return np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    ring = {}
    for side, cen in ((1, cl), (-1, cr)):
        cx = np.interp(zg, zs, cen[:, 0])
        cy = np.interp(zg, zs, cen[:, 1])
        R = profile(zg)
        for _ in range(3):
            delta = np.maximum(0.0, R + 0.5 * mid_gap - np.abs(cx))              # outward shift keeping the gap to the mid-plane
            cxn = cx + side * delta
            need = np.zeros(len(zg))
            for i, z in enumerate(zg):
                m = (np.abs(body_V[:, 2] - z) < 0.01) & ((body_V[:, 0] > 0.005) if side > 0 else (body_V[:, 0] < -0.005)) & LEGMASK(body_V)      # the legs and pelvis, not the hands or the tail
                if m.sum() > 3:
                    need[i] = np.linalg.norm(body_V[m, :2] - np.array([cxn[i], cy[i]]), axis=1).max() + clearance
            kd = int(round(0.08 / 0.01))
            need_d = np.array([need[max(0, i - kd):i + kd + 1].max() for i in range(len(need))])      # dilate: a smooth envelope that stays above the body everywhere
            R = np.maximum(profile(zg), box(need_d))
            R = np.maximum(box(R), need)
        cxn = box(cxn)
        ring[side] = (cxn, cy, R)
    for side in (1, -1):
        m = ((P[:, 0] > 0.0) if side > 0 else (P[:, 0] < 0.0)) & (P[:, 2] < HIP_BLEND[1])
        z = P[m, 2]
        cxn, cy, R = ring[side]
        c = np.stack([np.interp(z, zg, cxn), np.interp(z, zg, cy)], axis=1)
        orig = np.stack([np.interp(z, zs, (cl if side > 0 else cr)[:, 0]), np.interp(z, zs, (cl if side > 0 else cr)[:, 1])], axis=1)
        d = P[m, :2] - orig                                                     # direction about the body's own leg axis keeps the azimuth of each vertex
        rho = np.linalg.norm(d, axis=1)
        ang = d / np.maximum(rho, 1e-9)[:, None]
        w = 1.0 - sm((z - HIP_BLEND[0]) / (HIP_BLEND[1] - HIP_BLEND[0]))
        # target point on the circle about the shifted centre along the same azimuth direction as seen from the shifted centre
        e = P[m, :2] - c
        er = np.linalg.norm(e, axis=1)
        eang = e / np.maximum(er, 1e-9)[:, None]
        r_new = (1 - w) * er + w * np.interp(z, zg, R)
        out[np.flatnonzero(m), :2] = c + eang * r_new[:, None]
    return out
