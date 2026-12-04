"""Drape a hanging garment piece over what rises under it: a pose-specific target that lies over the raised thighs, hangs straight down past them, and is exactly the standing piece when nothing is in front of
it, and the rest-space displacement that makes the SKINNED piece equal it (avatar-agnostic, numpy + scipy).

Measured (docs/r14/evidence/ship-unity/banner-motion-analysis.json): a flat piece hanging across a hinge (a front banner over two thighs) cannot follow linear-blend skinning without stretching (edges up to 12x at a
105 degree hip flexion).  Skinned rigidly to the pelvis it is buried by the thighs and the trousers that swell in front of it (a quarter to a third of it inside the surface).  Per-vertex push-out re-introduces
stretch (4-5x).  A rigid swing leaves a flat sheet standing out past the knees, and a straight plank at a scanned angle cannot clear a thigh whose trousers swell in the middle (10% still inside when sitting).
A cloth lying over a raised thigh follows the thigh's top profile and then hangs.

    posed    = LBS(V0 + host correctives, W, bone matrices of the pose)     the piece skinned rigidly to the body part it hangs from
    path     = in the sagittal plane (forward f, height h): from the top edge straight down to the TOP PROFILE of the posed host points that stand in front of the hanging line (inflated by rho), along that profile
               (dips narrower than 10 cm bridged), then straight down (gravity) where the profile ends; (mode "hull": a taut string over the upper convex hull instead); with no point in front of the hanging line the path is the straight hang and the piece does not move at all
    target   = every vertex placed by its ARC LENGTH s from the top, its depth d (about the mid-surface) and its lateral offset l:   C(s) + d N(s) + l e_lat      (a bend of a flat sheet: lengths along s are preserved)
    rho      = the smallest inflation (scanned) for which all but `tolerance` of the piece has clearance >= margin from the posed host and body surfaces
    delta_r  = A^-1 (target - posed),  A = sum_b w_b R_b                      so LBS(V0 + delta_r) at that pose is the target exactly, the skinning being linear in the rest position

Inputs are the product's: rest vertices, weights, one pose's bone matrices, the host corrective displacement at that pose, the piece and host masks (read from the mesh's own toggle keys, never from vertex numbers),
the directions of up / front / lateral in rest, the posed body.  Nothing here names an avatar, a bone or an angle."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from tools.phase import skin_opt as SO


def skin_matrix(W, mats):
    """per-vertex linear part A = sum_b w_b R_b  (N, 3, 3)"""
    return np.einsum("nb,bij->nij", W, mats[:, :3, :3])


def _surface(P, F, mask):
    idx = np.flatnonzero(mask)
    remap = -np.ones(len(P), np.int64); remap[idx] = np.arange(len(idx))
    f = F[np.all(mask[F], axis=1)]
    Q = P[idx]
    return Q, SO.vertex_normals(Q, remap[f]), cKDTree(Q)


def clearance_fraction(X, surfaces, margin):
    """fraction of points closer than `margin` to (or behind) any surface; each surface = (Q, N, tree, margin_scale)"""
    bad = np.zeros(len(X), bool)
    for Q, N, T, scale in surfaces:
        j = T.query(X)[1]
        bad |= np.einsum("ij,ij->i", X - Q[j], N[j]) < margin * scale
    return float(bad.mean())


def place(s, d, l, grid, C, N, e_lat):
    """3D position of every vertex from its arc length s, depth d and lateral offset l on the path C(grid), normal N(grid)"""
    return np.stack([np.interp(s, grid, C[:, k]) + d * np.interp(s, grid, N[:, k]) for k in range(3)], 1) + l[:, None] * e_lat


def upper_hull(pts):
    """the upper convex hull chain of 2D points, ascending in the first coordinate (monotone chain)"""
    hull = []
    for p in sorted(map(tuple, pts)):
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0]) >= 0:
            hull.pop()
        hull.append(p)
    return np.array(hull)


def chaikin(poly, rounds=3):
    """corner cutting that keeps both end points"""
    for _ in range(rounds):
        q = [poly[0]]
        for a, b in zip(poly[:-1], poly[1:]):
            q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        q.append(poly[-1])
        poly = np.array(q)
    return poly


def smooth_path(poly, radius_m, step=0.01):
    """resample a polyline at `step` and smooth it so no turn is tighter than about `radius_m` (a moving average over the path: a right angle becomes a bend of that radius); the two ends stay where they are"""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    u = np.arange(0.0, cum[-1] + step, step)
    P = np.stack([np.interp(u, cum, poly[:, 0]), np.interp(u, cum, poly[:, 1])], 1)
    k = max(1, int(round(radius_m / step)))
    pad = np.vstack([np.repeat(P[:1], k, axis=0) + (P[0] - P[1]) * np.arange(k, 0, -1)[:, None] / np.linalg.norm(P[1] - P[0]) * step, P,
                     np.repeat(P[-1:], k, axis=0) + (P[-1] - P[-2]) * np.arange(1, k + 1)[:, None] / np.linalg.norm(P[-1] - P[-2]) * step])
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    return np.stack([np.convolve(pad[:, 0], ker, mode="valid"), np.convolve(pad[:, 1], ker, mode="valid")], 1)


def lying_path(front_pts, rho, length, ds=0.002, bin_m=0.01, bridge_m=0.10, mode="lie", radius_m=0.08):
    """C(s) in (f, h) and its outward normal, from the hinge at (0, 0).

    mode "lie": the cloth drops straight from the hinge to the top profile of `front_pts` (inflated by rho), follows that profile (small dips narrower than `bridge_m` are bridged: cloth is not a liquid), and hangs
    straight down where the profile ends.  mode "hull": the same over the upper convex hull (a taut string).  With no point in front of the hanging line the path is the straight hang.
    Returns (grid, C (n,2), N (n,2), chain)."""
    chain = np.zeros((1, 2))
    if len(front_pts):
        pts = front_pts[front_pts[:, 0] > 0.0]
        if len(pts):
            if mode == "hull":
                infl = np.vstack([pts + np.array([rho, 0.0]), pts + np.array([0.7 * rho, 0.7 * rho]), pts + np.array([0.0, rho])])
                chain = upper_hull(np.vstack([[0.0, 0.0], infl[infl[:, 0] > 0.0]]))
            else:
                nb = int(np.ceil(pts[:, 0].max() / bin_m)) + 1
                env = np.full(nb, -np.inf)
                idx = np.minimum((pts[:, 0] / bin_m).astype(int), nb - 1)
                np.maximum.at(env, idx, pts[:, 1])
                ok = np.isfinite(env)
                env = np.interp(np.arange(nb), np.flatnonzero(ok), env[ok])              # empty bins take their neighbours
                w = max(1, int(round(bridge_m / bin_m)))
                pad = np.pad(env, w, mode="edge")
                dil = np.array([pad[i:i + 2 * w + 1].max() for i in range(nb)])           # closing = dilate then erode: dips narrower than the window are bridged
                pad2 = np.pad(dil, w, mode="edge")
                clo = np.array([pad2[i:i + 2 * w + 1].min() for i in range(nb)])
                clo = np.maximum(clo, env)
                clo = np.convolve(np.pad(clo, 1, mode="edge"), np.ones(3) / 3.0, mode="valid") + rho
                fs = (np.arange(nb) + 0.5) * bin_m
                top = float(min(clo[0], 0.0))
                chain = np.vstack([[0.0, 0.0], [0.0, top], np.stack([fs, np.minimum(clo, 0.0)], 1)])
    last = chain[-1]
    poly = np.vstack([[0.0, 0.25], chain, [last[0], last[1] - 2.0 * length - 1.0]])          # a virtual vertical lead-in above the hinge keeps the start of the path vertical
    poly = smooth_path(poly, radius_m)
    poly = poly[int(np.argmin(np.linalg.norm(poly, axis=1))):]                                    # the path starts where the smoothed path passes the hinge (cut, never translated: the top edge stays on the belt)
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    grid = np.arange(0.0, length + ds, ds)
    C = np.stack([np.interp(grid, cum, poly[:, 0]), np.interp(grid, cum, poly[:, 1])], 1)
    t = np.gradient(C, ds, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    N = np.stack([-t[:, 1], t[:, 0]], 1)                           # (f, h) of the outward normal: front when hanging, up when lying forward
    return grid, C, N, chain


def drape(V0, F, W, mats, host_disp, piece, host, body_posed, body_F, *, up=(0.0, 0.0, 1.0), front=(0.0, -1.0, 0.0), lateral=(1.0, 0.0, 0.0), margin=0.006, body_margin=0.003, hinge_band=0.02,
          rho_min=0.006, rho_max=0.08, rho_step=0.004, tolerance=0.05, reach_m=0.9, collide_body=False, mode="lie", bend_radius_m=0.08):
    """Returns (delta_rest (N,3), info).  delta_rest is zero outside `piece`."""
    V0 = np.asarray(V0, float)
    piece, host = np.asarray(piece, bool), np.asarray(host, bool)
    if (piece & host).any():
        raise ValueError("the piece and the host share vertices")
    up, front, lateral = (np.asarray(v, float) / np.linalg.norm(v) for v in (up, front, lateral))
    Pos, _ = SO.lbs(V0 + np.asarray(host_disp, float), W, mats[None])
    P = Pos[0]
    A = skin_matrix(W, mats)
    pi = np.flatnonzero(piece)
    height = V0[pi] @ up
    top = pi[height >= height.max() - hinge_band]
    hinge_rest, hinge = V0[top].mean(0), P[top].mean(0)
    U, _, Vt = np.linalg.svd(A[top].mean(0))
    R = U @ Vt                                                      # the rotation the piece is skinned with (rigid on its parent)
    lift = float(height.max() - hinge_rest @ up)                    # the hinge is the piece's true top edge, not the middle of the band that finds it
    hinge_rest, hinge = hinge_rest + up * lift, hinge + R @ (up * lift)
    e_lat = R @ lateral
    gravity = up                                                    # it hangs by gravity: world up is the rest up (the root does not tilt)
    f_dir = R @ front
    f_dir = f_dir - (f_dir @ gravity) * gravity
    f_dir /= np.linalg.norm(f_dir)                                  # horizontal front of the pelvis
    rel = V0[pi] - hinge_rest
    s, d, l = -(rel @ up), rel @ front, rel @ lateral
    s = np.maximum(s, 0.0)
    d_mid = float(d.mean())                                         # the sheet bends about its MID-surface: a panel curved across its width stretches on the outer side if it is bent about its front
    d = d - d_mid
    hinge = hinge + (R @ front) * d_mid
    length = float(s.max())
    hostQ, hostN, hostT = _surface(P, F, host)
    bodyQ = np.asarray(body_posed, float)
    surfaces = [(hostQ, hostN, hostT, 1.0)]
    if collide_body:        # off by default: a piece that hangs over a garment is held off by the GARMENT; the body also holds the hands and forearms, which rest on the thighs and would lift the piece clear of them
        surfaces.append((bodyQ, SO.vertex_normals(bodyQ, body_F), cKDTree(bodyQ), body_margin / margin))
    half = float(np.abs(l).max()) + 0.05
    rc = (np.vstack([hostQ, bodyQ]) if collide_body else hostQ) - hinge
    f_c, h_c, l_c = rc @ f_dir, rc @ gravity, rc @ e_lat
    near = (np.abs(l_c) <= half) & (f_c > 0.0) & (h_c < 0.0) & (h_c > -reach_m) & (f_c < reach_m)
    pts = np.stack([f_c[near], h_c[near]], 1)

    def place_path(rho):
        grid, C2, N2, chain = lying_path(pts, rho, length, mode=mode, radius_m=bend_radius_m)
        C = hinge + C2[:, :1] * f_dir + C2[:, 1:] * gravity
        N = N2[:, :1] * f_dir + N2[:, 1:] * gravity
        return place(s, d, l, grid, C, N, e_lat), chain

    chosen, frac_at, best = None, {}, None
    for rho in np.arange(rho_min, rho_max + 1e-9, rho_step):
        X, chain = place_path(rho)
        f = clearance_fraction(X, surfaces, margin)
        key = round(float(rho), 4)
        frac_at[key] = f
        if best is None or f < frac_at[best[0]]:
            best = (key, X, chain)
        if f <= tolerance:
            chosen = (key, X, chain)
            break
    if chosen is None:                                              # nothing clears within the range: report the best, flagged
        chosen = best
    rho, X, chain = chosen
    delta = np.zeros_like(V0)
    delta[pi] = np.linalg.solve(A[pi], (X - P[pi])[..., None])[..., 0]
    f2 = F[np.all(piece[F], axis=1)]
    e = np.unique(np.sort(np.vstack([f2[:, [0, 1]], f2[:, [1, 2]], f2[:, [2, 0]]]), axis=1), axis=0)
    rest_len = np.linalg.norm(V0[e[:, 1]] - V0[e[:, 0]], axis=1)
    pos = -np.ones(len(V0), np.int64); pos[pi] = np.arange(len(pi))
    ratio = np.linalg.norm(X[pos[e[:, 1]]] - X[pos[e[:, 0]]], axis=1) / np.maximum(rest_len, 1e-9)
    info = {"rho_m": rho, "clears": bool(frac_at[rho] <= tolerance), "inside_fraction_before": clearance_fraction(P[pi], surfaces, margin), "inside_fraction_after": frac_at[rho],
            "hull_chain": [[round(float(a), 3), round(float(b), 3)] for a, b in chain], "panel_length_m": length, "hinge_height_m": float(hinge @ up),
            "edge_stretch_max": float(ratio.max()), "edge_stretch_min": float(ratio.min()), "rest_delta_max_mm": float(np.linalg.norm(delta[pi], axis=1).max() * 1000)}
    return delta, info
