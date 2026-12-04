"""hand_proportion instrument (v5e order E6): the design hand and the built hand measured with the same definitions, per side, in world mm.

Design = the rigged hand of the blueprint body b328e382 (the body the calibrated plates were rendered from; per-finger vertex groups LeftIndexProximal ... LeftHand).  Built = the reused hand's vertices, labelled by
transferring those groups through a rigid + scale registration (the plates' hands ARE the reused hands: the two meshes agree to a fraction of a millimetre).
L_hand = wrist -> farthest vertex of the hand; L_palm = wrist -> base of the middle finger (centroid of the 10 % of MiddleProximal nearest the wrist); L_finger = base (same rule) -> farthest vertex of that finger's
three groups; W_palm = width of the Hand group in a 10 mm slab at the knuckle line, across the hand.  Wrist = the plate's wrist landmark for the design; for the built hand, the wrist ring centre (the forearm's).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")


def _groups(side, names):
    p = side.capitalize()
    return {f: np.isin(names, [f"{p}{f}Proximal", f"{p}{f}Intermediate", f"{p}{f}Distal"]) for f in FINGERS}, np.isin(names, [f"{p}Hand"])


def measure(points, labels, wrist, side):
    """points (N,3) m; labels (N,) group names; wrist (3,) m.  Returns the table in mm."""
    fingers, palm = _groups(side, labels)
    p = side.capitalize()
    hand = points[np.isin(labels, [x for x in set(labels)])]
    d_all = np.linalg.norm(points - wrist, axis=1)
    tip_i = np.argmax(d_all)
    axis = points[tip_i] - wrist
    axis /= np.linalg.norm(axis)

    def base(f):
        m = np.isin(labels, [f"{p}{f}Proximal"])
        pts = points[m]
        d = np.linalg.norm(pts - wrist, axis=1)
        return pts[np.argsort(d)[: max(5, int(len(pts) * 0.1))]].mean(axis=0)
    out = {"L_hand_mm": float(d_all[tip_i] * 1000)}
    out["L_palm_mm"] = float(np.linalg.norm(base("Middle") - wrist) * 1000)
    for f in FINGERS:
        m = fingers[f]
        out[f"L_{f.lower()}_mm"] = float(np.linalg.norm(points[m] - base(f), axis=1).max() * 1000)
    kn = (points - wrist) @ axis
    k0 = float((base("Middle") - wrist) @ axis)
    slab = palm & (np.abs(kn - k0) < 0.005)
    if slab.sum() < 5:
        slab = (np.abs(kn - k0) < 0.007)
    q = points[slab] - points[slab].mean(axis=0)
    q -= np.outer(q @ axis, axis)
    _u, _s, vt = np.linalg.svd(q, full_matrices=False)
    out["W_palm_mm"] = float(np.ptp(q @ vt[0]) * 1000)
    return out


def register(src, dst, iterations=40, with_scale=True):
    """Similarity registration of src onto dst (point-to-point ICP with trimming).  Returns (s, R, t, residual median mm)."""
    s, R, t = 1.0, np.eye(3), np.zeros(3)
    tree = cKDTree(dst)

    def umeyama(A, B):
        ca, cb = A.mean(0), B.mean(0)
        a, b = A - ca, B - cb
        U, S, Vt = np.linalg.svd(b.T @ a)
        D = np.eye(3)
        D[2, 2] = np.sign(np.linalg.det(U @ Vt))
        Rr = U @ D @ Vt
        ss = (S * np.diag(D)).sum() / (a ** 2).sum() if with_scale else 1.0
        return ss, Rr, cb - ss * Rr @ ca
    # coarse start: centroids and principal axes (try 4 sign flips)
    best = None
    for flip in range(4):
        ca, cb = src.mean(0), dst.mean(0)
        ua = np.linalg.svd(src - ca)[2]
        ub = np.linalg.svd(dst - cb)[2]
        Dm = np.diag([1, (-1) ** (flip & 1), (-1) ** (flip >> 1)])
        R0 = ub.T @ Dm @ ua
        if np.linalg.det(R0) < 0:
            R0[:, 2] *= -1
        s0 = float(np.sqrt(((dst - cb) ** 2).sum() / ((src - ca) ** 2).sum()))
        s_, R_, t_ = s0, R0, cb - s0 * R0 @ ca
        for _ in range(iterations):
            X = (s_ * (R_ @ src.T)).T + t_
            d, i = tree.query(X)
            keep = d < np.percentile(d, 85)
            s_, R_, t_ = umeyama(src[keep], dst[i[keep]])
        X = (s_ * (R_ @ src.T)).T + t_
        d, _ = tree.query(X)
        if best is None or np.median(d) < best[0]:
            best = (np.median(d), s_, R_, t_)
    return best[1], best[2], best[3], float(best[0] * 1000)
