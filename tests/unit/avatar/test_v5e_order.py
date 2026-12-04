import numpy as np

from factory.avatar import self_intersection as SI, source_defect as SD
from tools.phase import hands_fit as HF


def _grid_plane(n=41, size=0.08):
    xs = np.linspace(-size / 2, size / 2, n)
    X, Y = np.meshgrid(xs, xs)
    V = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    F = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    return V, F


def test_crease_aware_flatten_removes_a_bump_and_never_moves_the_hard_edge():
    V, F = _grid_plane()
    V = V.copy()
    # a 3 mm bump at the origin and a hard edge 20 mm away along x
    r = np.linalg.norm(V[:, :2], axis=1)
    V[:, 2] += 0.003 * np.exp(-(r / 0.004) ** 2)
    fold = V[:, 0] > 0.020
    V[fold, 2] += 3.0 * (V[fold, 0] - 0.020)                 # ~72 degree rise beyond x = 20 mm: a hard edge
    edge = np.flatnonzero(np.abs(V[:, 0] - 0.020) < 1e-4)
    before_edge = V[edge].copy()
    out, patch, rep = SD.crease_aware_flatten(V, F, [[0.0, 0.0, 0.003]], radius_m=0.016, crease_deg=60.0, groove_depth_m=0.0, boundary_rings=3)
    assert out[patch][:, 2].max() < 0.0003                   # the bump is gone (< 0.3 mm)
    assert np.abs(out[edge] - before_edge).max() == 0.0     # the hard edge did not move


def test_crease_aware_flatten_cuts_the_groove_on_the_midline_only():
    V, F = _grid_plane()
    out, patch, _ = SD.crease_aware_flatten(V, F, [[0.0, -0.004, 0.0], [0.0, 0.004, 0.0]], radius_m=0.006, groove_depth_m=0.001, groove_half_width_m=0.002, midline_x=0.0)
    mid = patch[np.abs(V[patch, 0]) < 1e-6]
    off = patch[np.abs(V[patch, 0]) > 0.003]
    assert (out[mid][:, 2].min() <= -0.00099) and np.abs(out[off][:, 2]).max() < 1e-9


def test_wrist_fuse_is_smooth_where_a_scaled_hand_block_meets_a_forearm_cylinder():
    # forearm: a cylinder (radius 25 mm) along +x ending in a planar ring; hand: a wider block cylinder (radius 30 mm) that morphs onto the forearm ring over the blend band
    n, m = 48, 14
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.column_stack([np.zeros(n), 0.025 * np.cos(th), 0.025 * np.sin(th)])
    fa = ring.copy()
    def tube(x0, x1, r0, r1):
        xs = np.linspace(x0, x1, m)
        V = np.vstack([np.column_stack([np.full(n, x), (r0 + (r1 - r0) * (x - x0) / (x1 - x0)) * np.cos(th), (r0 + (r1 - r0) * (x - x0) / (x1 - x0)) * np.sin(th)]) for x in xs])
        F = []
        for k in range(m - 1):
            for i in range(n):
                j = (i + 1) % n
                a, b, c, d = k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i
                F += [[a, b, c], [a, c, d]]
        return V, np.asarray(F, np.int64)
    hv, hf = tube(0.0, 0.09, 0.030, 0.030)                       # the hand block: wider than the forearm
    # morph its first 45 mm onto the forearm ring exactly as hands_fit.fit_hand_v2 does (shared ring)
    a = hv[:, 0]
    w = np.where(a < 0.045, 1.0 - HF._smoothstep(a / 0.045), 0.0)
    ringidx = np.arange(n)
    disp = fa - hv[ringidx]
    nearest = np.tile(np.arange(n), m)
    out = hv + w[:, None] * disp[nearest]
    out[ringidx] = fa
    # dihedral across the join between the forearm's last band and the hand's first band
    fv, ff = tube(-0.09, 0.0, 0.025, 0.025)
    V = np.vstack([fv, out[n:]])
    F = np.vstack([ff, hf[hf.min(axis=1) >= n] + len(fv) - n, ])
    # hand faces touching the ring reuse the forearm ring vertices (the last n of fv)
    ring_fv = np.arange(len(fv) - n, len(fv))
    touching = hf[hf.min(axis=1) < n]
    remap = lambda i: ring_fv[i] if i < n else i + len(fv) - n
    F = np.vstack([ff, hf[hf.min(axis=1) >= n] + len(fv) - n, np.vectorize(remap)(touching)])
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    un = cr / np.maximum(np.linalg.norm(cr, axis=1), 1e-30)[:, None]
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    fid = np.tile(np.arange(len(F)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    ks, fs = e[order], fid[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    a_, b_ = fs[:-1][same], fs[1:][same]
    ring_edge = np.isin(ks[:-1][same], ring_fv).all(axis=1)
    ang = np.degrees(np.arccos(np.clip((un[a_[ring_edge]] * un[b_[ring_edge]]).sum(axis=1), -1, 1)))
    assert len(ang) >= n and np.percentile(ang, 95) < 15.0
    assert SI.census(V, F)["crossing_pairs"] == 0


def test_remove_bulb_hanging_from_a_hard_edge_leaves_the_edge_untouched_and_no_positive_protrusion():
    V, F = _grid_plane(n=81, size=0.08)
    V = V.copy()
    r = np.linalg.norm(V[:, :2] - np.array([0.015, 0.0]), axis=1)
    V[:, 2] += 0.005 * np.exp(-(r / 0.004) ** 2)             # a 5 mm bulb 5 mm from the edge
    fold = V[:, 0] > 0.020
    V[fold, 2] += 3.0 * (V[fold, 0] - 0.020)
    edge = np.flatnonzero(np.abs(V[:, 0] - 0.020) < 1e-4)
    before = V[edge].copy()
    out, free, pin, rep = SD.remove_bulb(V, F, [[0.015, 0.0, 0.005]], patch_m=0.010)
    assert rep["positive_protrusion_max_mm"]["after"] < 0.5
    assert np.abs(out[edge] - before).max() == 0.0 and rep["pinned_max_displacement_mm"] == 0.0


def test_nose_resculpt_removes_a_bulb_hanging_from_a_hard_edge_to_the_target_profile():
    from factory.avatar import nose_resculpt as NR
    V, F = _grid_plane(n=81, size=0.08)
    V = V[:, [0, 2, 1]].copy()                                   # the muzzle surface is the plane y = 0 here; z is the height, y the depth
    # a block with a hard lower edge at z = 0.02: below it the surface is flat at y = 0; the block above it is proud by 6 mm; a 5 mm bulb hangs from the edge
    block = V[:, 2] > 0.020
    V[block, 1] -= 0.006
    r = np.hypot(V[:, 0], V[:, 2] - 0.012)
    V[:, 1] -= 0.005 * np.exp(-(r / 0.004) ** 2)
    patch = (np.abs(V[:, 0]) < 0.02) & (V[:, 2] > 0.0) & (V[:, 2] < 0.03)
    mid = patch & (np.abs(V[:, 0]) < 0.0011)
    target = np.where(V[:, 2] > 0.020, -0.006, 0.0)
    out, rep = NR.resculpt(V, F, patch, mid, target)
    prof = np.abs(out[mid, 1] - target[mid])
    assert prof.max() < 0.0005                                   # midline within 0.5 mm of the target profile
    bulb = patch & (V[:, 2] < 0.019) & (V[:, 2] > 0.004)
    assert (out[bulb & (np.abs(V[:, 0]) < 0.002), 1] > -0.0015).all()   # the bulb (was up to 5 mm proud) is gone near the midline
