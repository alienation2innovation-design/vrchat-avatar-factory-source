"""Damaged-opening check: crumple around the tail port (order 2026-10-24; stage-trace/tail_rough.json measured it on f4).

The statistic is the LOCAL PLANE-FIT RESIDUAL of the final surface within the port zone (plan radius `RADIUS_M` of the tail root, z 0.78 to the rim): the surface is sampled uniformly by area (2 mm spacing), each sample's
neighbours within `R_NEIGH_M` are fitted with a plane, and the residual (sqrt of the smallest eigenvalue of the neighbourhood covariance) is the roughness at that sample.  p90 and the share of samples over 1 mm are the
results; a smooth cloth wall reads near the source's own value, a crumpled flap edge does not.  The reference is the generation's OWN surface in the same zone (registered the same way), because the flaps are folded in
the source by design: the gate says the port is not rougher than the source it was derived from by more than `RATIO_MAX`, it does not ask for a smooth wall the design does not have.  UNMEASURED without the reference.
Measured on the saved candidates (tools above): see tests/unit/pipeline/test_opening_defects.py for the calibration values."""
from __future__ import annotations

import numpy as np

RADIUS_M = 0.12
R_NEIGH_M = 0.008
SPACING_M = 0.002
Z_LO = 0.78
RATIO_MAX = 1.20           # final p90 / source p90: f4 reads 1.40; the source-faithful intent allows 20 percent for the retopology
OVER_MM = 1.0
SHARE_MAX_OVER = 0.045     # share of samples rougher than 1 mm: source 2.4 percent, f4 6.7 percent
MIN_SAMPLES = 1500


def _samples(V, F, root_xy, z_hi, rng):
    tri = V[F]
    c = tri.mean(1)
    sel = (np.hypot(c[:, 0] - root_xy[0], c[:, 1] - root_xy[1]) < RADIUS_M + 0.03) & (c[:, 2] > Z_LO) & (c[:, 2] < z_hi)
    tri = tri[sel]
    if not len(tri):
        return np.zeros((0, 3))
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = np.maximum(1, np.round(a / SPACING_M ** 2).astype(int))
    idx = np.repeat(np.arange(len(tri)), n)
    r1, r2 = rng.random(len(idx)), rng.random(len(idx))
    f = r1 + r2 > 1
    r1[f], r2[f] = 1 - r1[f], 1 - r2[f]
    return tri[idx, 0] + r1[:, None] * (tri[idx, 1] - tri[idx, 0]) + r2[:, None] * (tri[idx, 2] - tri[idx, 0])


def roughness(V, F, root_xy, z_hi=1.07, seed=1, max_query=4000):
    """{n, median_mm, p90_mm, p99_mm, share_over_1mm} of the plane-fit residual within the port zone; None when the zone has too few samples."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    P = _samples(np.asarray(V, float), np.asarray(F, np.int64), root_xy, z_hi, rng)
    if len(P) < MIN_SAMPLES:
        return None
    tr = cKDTree(P)
    q = np.flatnonzero(np.hypot(P[:, 0] - root_xy[0], P[:, 1] - root_xy[1]) < RADIUS_M)
    q = q[::max(1, len(q) // max_query)]
    res = []
    for i, ix in zip(q, tr.query_ball_point(P[q], R_NEIGH_M)):
        if len(ix) < 12:
            continue
        X = P[ix] - P[ix].mean(0)
        w = np.linalg.eigvalsh(X.T @ X / len(ix))
        res.append(np.sqrt(max(w[0], 0.0)) * 1000.0)
    if len(res) < 200:
        return None
    res = np.array(res)
    return {"n": int(len(res)), "median_mm": float(np.median(res)), "p90_mm": float(np.percentile(res, 90)), "p99_mm": float(np.percentile(res, 99)), "share_over_1mm": float((res > OVER_MM).mean())}


def tail_port_roughness(V, F, root_xy, reference, z_hi=1.07, ratio_max=RATIO_MAX, share_max=SHARE_MAX_OVER):
    """The gate.  `reference` = (V, F) of the source surface registered like the candidate (the stage-trace's `source.npz` or the aligned raw source).  PASS needs p90 <= ratio_max * the reference's p90 AND the share over
    1 mm <= share_max.  UNMEASURED (never a pass) when either surface has too few samples in the zone or the reference is absent."""
    if reference is None:
        return {"pass": False, "status": "UNMEASURED", "problem": "no source reference surface for the port zone"}
    me = roughness(V, F, root_xy, z_hi)
    ref = roughness(reference[0], reference[1], root_xy, z_hi)
    if me is None or ref is None:
        return {"pass": False, "status": "UNMEASURED", "problem": "too few surface samples in the port zone (%s)" % ("candidate" if me is None else "reference")}
    ratio = me["p90_mm"] / max(ref["p90_mm"], 1e-9)
    ok = bool(ratio <= ratio_max and me["share_over_1mm"] <= share_max)
    return {"pass": ok, "status": "PASS" if ok else "FAIL", "p90_mm": me["p90_mm"], "reference_p90_mm": ref["p90_mm"], "p90_ratio": float(ratio), "ratio_max": ratio_max, "share_over_1mm": me["share_over_1mm"],
            "reference_share_over_1mm": ref["share_over_1mm"], "share_max": share_max, "zone": {"radius_m": RADIUS_M, "z_range": [Z_LO, z_hi], "root_xy": [float(root_xy[0]), float(root_xy[1])]},
            "measure": "local plane-fit residual of the final surface around the tail root vs the generation's own surface"}
