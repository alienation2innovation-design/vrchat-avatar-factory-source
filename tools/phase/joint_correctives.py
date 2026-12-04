"""Zero-at-rest corrective shapes for a garment over a bending joint (avatar-agnostic, numpy + scipy).

Measured cause (docs/r14/evidence/ship-unity/trouser-bend-analysis.json): the garment's skin weights are transferred from the body, so at every pose the cloth keeps the body's rest STANDOFF (clearance ratio 1.00) around BOTH folded limbs, and on a
wide garment that is a pair of full-radius tubes meeting at the joint: a balloon, with the inner bend clipping into the body.  No weight change slackens it (helper bones and a weight optimiser were measured and did not).  What is missing is slack:
the cloth should draw in toward the limb where the joint closes.

A corrective is a shape key (rest-space displacement field, ZERO at rest) built so that the SKINNED result at its pose equals a target shape:

    posed   = LBS(V0, W, bone matrices of the pose)
    sd      = signed distance of each posed vertex to the posed body along the nearest body vertex normal (outside > 0)
    target  = sd' = max(min_clear, sd * (1 - alpha * zone))     (deflate toward the limb by alpha inside the joint zone; never closer than min_clear, which also lifts a clipped vertex out of the body)
    delta_p = (sd' - sd) * normal, smoothed over the mesh
    delta_r = (sum_b w_b R_b)^-1 delta_p                         (so LBS(V0 + delta_r) at that pose is posed + delta_p exactly, the skinning being linear in the rest position)

The keys are driven in the avatar by a joint-angle signal (VRChat contact proximity between two markers, the project's elbow mechanism): Knee/hip keys at two poses each, blended piecewise-linearly between the measured proximities.
Inputs are the product's: rest vertices/faces, weights, per-pose bone matrices, posed body, the zone and side masks, alpha, min_clear.  Nothing here names an avatar, a bone or an angle."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from tools.phase import skin_opt as SO


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def laplacian_smooth(V_delta, F, iters=3, lam=0.5, fixed=None):
    n = len(V_delta)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    deg = np.bincount(np.concatenate([e[:, 0], e[:, 1]]), minlength=n).astype(float)
    X = V_delta.copy()
    for _ in range(iters):
        acc = np.zeros_like(X)
        np.add.at(acc, e[:, 0], X[e[:, 1]])
        np.add.at(acc, e[:, 1], X[e[:, 0]])
        avg = acc / np.maximum(deg, 1)[:, None]
        Xn = X + lam * (avg - X)
        if fixed is not None:
            Xn[fixed] = X[fixed]
        X = Xn
    return X


def corrective(V0, F, W, mats, body_posed, body_F, zone, *, alpha=0.5, min_clear=0.006, cap=0.040, smooth_iters=3):
    """mats: (B, 4, 4) for ONE pose; body_posed (M, 3); zone (N,) in [0, 1].  Returns (delta_rest (N, 3), info)."""
    Pos, _ = SO.lbs(V0, W, mats[None])
    P = Pos[0]
    tree = cKDTree(body_posed)
    bn = SO.vertex_normals(body_posed, body_F)
    _, idx = tree.query(P)
    n = bn[idx]
    sd = np.einsum("ij,ij->i", P - body_posed[idx], n)
    sd_t = np.where(zone > 0, np.maximum(min_clear, sd * (1.0 - alpha * zone)), sd)
    sd_t = np.where((sd < min_clear) & (zone > 0), np.maximum(sd_t, min_clear), sd_t)
    dp = ((sd_t - sd)[:, None]) * n
    dp = laplacian_smooth(dp, F, iters=smooth_iters)
    dp *= (zone > 0)[:, None]
    mag = np.linalg.norm(dp, axis=1)
    dp = np.where((mag > cap)[:, None], dp * (cap / np.maximum(mag, 1e-12))[:, None], dp)
    for _ in range(3):                                                                  # residual violators (nearest-normal noise, smoothing, the cap): lift them to min_clear
        sd2 = np.einsum("ij,ij->i", P + dp - body_posed[idx], n)
        bad = (sd2 < min_clear) & (zone > 0)
        if not bad.any():
            break
        dp[bad] += ((min_clear - sd2[bad])[:, None]) * n[bad]
    R = np.einsum("nb,bij->nij", W, mats[:, :3, :3])                                     # blended linear part per vertex
    dr = np.linalg.solve(R, dp[:, :, None])[:, :, 0]
    return dr, {"moved_vertices": int((np.linalg.norm(dr, axis=1) > 1e-6).sum()), "max_posed_mm": float(np.linalg.norm(dp, axis=1).max() * 1000), "max_rest_mm": float(np.linalg.norm(dr, axis=1).max() * 1000),
                "clip_before_frac": float(((sd < 0) & (zone > 0)).sum() / max((zone > 0).sum(), 1))}


def _seg_nearest(P, chain):
    best = np.full(len(P), 1e9)
    near = np.zeros_like(P)
    for a, b in zip(chain[:-1], chain[1:]):
        ab = b - a
        t = np.clip(((P - a) @ ab) / (ab @ ab), 0.0, 1.0)
        q = a + t[:, None] * ab
        d = np.linalg.norm(P - q, axis=1)
        m = d < best
        best[m] = d[m]
        near[m] = q[m]
    return near


def corrective_radial(V0, F, W, mats, body_posed, body_F, zone, chain_posed, *, alpha=0.5, min_clear=0.006, cap=0.040, smooth_iters=2):
    """The same zero-at-rest corrective, with the deflation defined as a smooth RADIAL draw-in toward the posed limb axis (a polyline of joint positions, from the caller): P' = A + (P - A) (1 - alpha * zone), then residual violators are lifted to
    min_clear.  Smoother than the nearest-normal form (no noisy normals), so no face is stretched by a steep gradient."""
    Pos, _ = SO.lbs(V0, W, mats[None])
    P = Pos[0]
    A = _seg_nearest(P, np.asarray(chain_posed, float))
    dp = -(P - A) * (alpha * zone)[:, None]
    dp = laplacian_smooth(dp, F, iters=smooth_iters)
    mag = np.linalg.norm(dp, axis=1)
    dp = np.where((mag > cap)[:, None], dp * (cap / np.maximum(mag, 1e-12))[:, None], dp)
    tree = cKDTree(body_posed)
    bn = SO.vertex_normals(body_posed, body_F)
    _, idx = tree.query(P)
    n = bn[idx]
    for _ in range(3):
        sd2 = np.einsum("ij,ij->i", P + dp - body_posed[idx], n)
        bad = (sd2 < min_clear) & (zone > 0)
        if not bad.any():
            break
        dp[bad] += ((min_clear - sd2[bad])[:, None]) * n[bad]
    dp *= (zone > 0)[:, None]
    R = np.einsum("nb,bij->nij", W, mats[:, :3, :3])
    dr = np.linalg.solve(R, dp[:, :, None])[:, :, 0]
    sd0 = np.einsum("ij,ij->i", P - body_posed[idx], n)
    return dr, {"moved_vertices": int((np.linalg.norm(dr, axis=1) > 1e-6).sum()), "max_posed_mm": float(np.linalg.norm(dp, axis=1).max() * 1000), "max_rest_mm": float(np.linalg.norm(dr, axis=1).max() * 1000),
                "clip_before_frac": float(((sd0 < 0) & (zone > 0)).sum() / max((zone > 0).sum(), 1))}


def slim_key(V0, F, body_rest, body_F, zone, *, alpha, rest_floor=0.006, smooth_iters=4):
    """Rest-space slimming: draw the garment toward the REST body surface by alpha of its standoff inside the zone (never closer than rest_floor): delta_rest = -alpha * zone * max(standoff - floor, 0) * normal.  Pose independent and smooth by
    construction (the rest body is clean), so it adds no face stretch of its own; the skinning then carries the slimmer cloth through the bend.  Used for the joints where the pose-space form above is unstable (the cloth lies between two limbs)."""
    tree = cKDTree(body_rest)
    bn = SO.vertex_normals(body_rest, body_F)
    _, idx = tree.query(V0)
    n = bn[idx]
    sd = np.einsum("ij,ij->i", V0 - body_rest[idx], n)
    d = -(alpha * zone * np.maximum(sd - rest_floor, 0.0))[:, None] * n
    d = laplacian_smooth(d, F, iters=smooth_iters)
    return d * (zone > 0)[:, None]


def lift_violators(V0, F, W, mats, body_posed, body_F, delta_rest, zone, *, min_clear=0.004, smooth_iters=3, cap=0.030):
    """Residual clipping at one pose, after `delta_rest` (e.g. a slim key) is applied: every vertex of the zone still closer than min_clear to the posed body is lifted out along the body normal (smoothed so no face is torn), expressed back in rest
    space through the blended linear part.  Returns the total rest-space displacement (delta_rest + lift) and the number of lifted vertices."""
    Pos, _ = SO.lbs(V0 + delta_rest, W, mats[None])
    P = Pos[0]
    tree = cKDTree(body_posed)
    bn = SO.vertex_normals(body_posed, body_F)
    _, idx = tree.query(P)
    n = bn[idx]
    lift = np.zeros_like(P)
    for _ in range(3):
        sd = np.einsum("ij,ij->i", P + lift - body_posed[idx], n)
        bad = (sd < min_clear) & (zone > 0)
        if not bad.any():
            break
        lift[bad] += ((min_clear - sd[bad])[:, None]) * n[bad]
        lift = laplacian_smooth(lift, F, iters=smooth_iters, lam=0.4)
        mag = np.linalg.norm(lift, axis=1)
        lift = np.where((mag > cap)[:, None], lift * (cap / np.maximum(mag, 1e-12))[:, None], lift)
    R = np.einsum("nb,bij->nij", W, mats[:, :3, :3])
    lr = np.linalg.solve(R, lift[:, :, None])[:, :, 0]
    return delta_rest + lr, int((np.linalg.norm(lift, axis=1) > 1e-6).sum())


def clearance(P, body_posed, body_F):
    tree = cKDTree(body_posed)
    bn = SO.vertex_normals(body_posed, body_F)
    _, idx = tree.query(P)
    return np.einsum("ij,ij->i", P - body_posed[idx], bn[idx])
