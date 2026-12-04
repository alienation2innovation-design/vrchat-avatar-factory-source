"""Shared fitting operations (tools/phase/fit_ops.py) on SYNTHETIC fixtures: differently proportioned ellipsoid / lathe bodies, each in several rigid poses (identity, translated, rotated about the up axis, rotated about a skew axis for the
operations that take no up axis).  This is synthetic coverage of the operations, not a demonstration on another avatar: no second avatar's garment has been run through them."""
import numpy as np
import pytest

from tools.phase import clearance as CL, fit_ops as FO, s2_garment_derive as D, s6t_run as T

PROPORTIONS = {"slim_tall": (0.10, 0.07, 0.55), "wide_short": (0.22, 0.16, 0.30), "near_sphere": (0.15, 0.15, 0.17)}


def ellipsoid(a, b, c, nu=40, nv=24):
    V, F = [], []
    V.append([0, 0, c])
    for j in range(1, nv):
        th = np.pi * j / nv
        for i in range(nu):
            ph = 2 * np.pi * i / nu
            V.append([a * np.sin(th) * np.cos(ph), b * np.sin(th) * np.sin(ph), c * np.cos(th)])
    V.append([0, 0, -c])
    V = np.array(V, float)
    ring = lambda j, i: 1 + (j - 1) * nu + (i % nu)
    for i in range(nu):
        F.append([0, ring(1, i), ring(1, i + 1)])
    for j in range(1, nv - 1):
        for i in range(nu):
            F.append([ring(j, i), ring(j + 1, i), ring(j + 1, i + 1)])
            F.append([ring(j, i), ring(j + 1, i + 1), ring(j, i + 1)])
    last = len(V) - 1
    for i in range(nu):
        F.append([last, ring(nv - 1, i + 1), ring(nv - 1, i)])
    return V, np.array(F, np.int64)


def rot(axis, deg):
    a = np.asarray(axis, float)
    a /= np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


POSES = {"identity": (np.eye(3), np.zeros(3)), "translated": (np.eye(3), np.array([0.7, -1.3, 0.4])), "rotated_skew": (rot([1, 2, 3], 37.0), np.array([0.2, 0.1, -0.5]))}


def pose(P, name):
    R, t = POSES[name]
    return P @ R.T + t


@pytest.fixture(autouse=True)
def _orig_sign(monkeypatch):
    monkeypatch.setattr(D, "_ORIG_SIGNED", CL.signed_clearance)         # robust_signed_clearance wraps the original estimator; restored afterwards


def spread(V, F, seeds, delta, radius_m):
    return T.harmonic_spread(V, F, seeds, delta, radius_m)


def clearance_fn(BV, BF):
    return lambda P: D.robust_signed_clearance(P, BV, BF) * 1000.0


@pytest.mark.parametrize("prop", PROPORTIONS)
@pytest.mark.parametrize("pz", POSES)
def test_lift_moves_a_short_patch_by_its_shortfall_along_the_normal_and_leaves_the_rest(prop, pz):
    a, b, c = PROPORTIONS[prop]
    BV, BF = ellipsoid(a, b, c)
    SV, SF = ellipsoid(a + 0.006, b + 0.006, c + 0.006, nu=48, nv=30)              # a shell about 6 mm off the body everywhere
    patch = np.flatnonzero(np.linalg.norm(SV - SV[np.argmax(SV[:, 0])], axis=1) < 0.012)
    dent = SV.copy()
    n_out = SV[patch] - 0.0
    d = BV.mean(0)
    dent[patch] = SV[patch] - (SV[patch] - d) / np.linalg.norm(SV[patch] - d, axis=1)[:, None] * 0.005     # pushed 5 mm inward: ~1 mm off the body
    BVp, SVp = pose(BV, pz), pose(dent, pz)
    vn = CL.vertex_normals(BVp, BF, smooth=1)
    clr = clearance_fn(BVp, BF)
    before = clr(SVp)
    out, left = FO.lift_along_body_normal(SVp, SF, np.arange(len(SVp)), BVp, BF, vn, 3.0, clr, spread, 0.02)
    after = clr(out)
    moved = np.linalg.norm(out - SVp, axis=1) * 1000
    short = before < 3.0
    assert left == 0 and after.min() >= 2.9
    shortfall = np.maximum(0, 3.0 - before)
    assert moved[short].max() <= 1.6 * shortfall.max() + 0.2          # the seeds travel about their shortfall (the sample-direction version travelled 2x)
    assert moved[~short & (before > 3.0 + 0.5)].max() < shortfall.max() + 0.5     # no vertex moves further than the largest shortfall


@pytest.mark.parametrize("prop", PROPORTIONS)
def test_lift_is_rigid_motion_equivariant(prop):
    a, b, c = PROPORTIONS[prop]
    BV, BF = ellipsoid(a, b, c)
    SV, SF = ellipsoid(a + 0.004, b + 0.004, c + 0.004, nu=40, nv=24)
    SV = SV.copy()
    i = np.argmax(SV[:, 1])
    SV[i] -= (SV[i] - BV.mean(0)) / np.linalg.norm(SV[i] - BV.mean(0)) * 0.003
    res = {}
    for pz in ("identity", "rotated_skew"):
        BVp, SVp = pose(BV, pz), pose(SV, pz)
        out, _ = FO.lift_along_body_normal(SVp, SF, np.arange(len(SVp)), BVp, BF, CL.vertex_normals(BVp, BF, smooth=1), 3.0, clearance_fn(BVp, BF), spread, 0.02)
        R, t = POSES[pz]
        res[pz] = (out - t) @ R                                       # back into the unposed frame
    assert np.abs(res["identity"] - res["rotated_skew"]).max() < 3e-4


@pytest.mark.parametrize("prop", PROPORTIONS)
@pytest.mark.parametrize("pz", POSES)
def test_minimal_hold_does_not_move_a_vertex_already_on_target_and_moves_the_rest_along_the_normal(prop, pz):
    a, b, c = PROPORTIONS[prop]
    BV, BF = ellipsoid(a, b, c)
    SV, SF = ellipsoid(a + 0.0035, b + 0.0035, c + 0.0035, nu=48, nv=30)
    rng = np.random.default_rng(2)
    idx = rng.choice(len(SV), 60, replace=False)
    SV = SV.copy()
    SV[idx[:30]] += (SV[idx[:30]] - BV.mean(0)) / 1.0 * 0.06           # 30 of them pushed out about 6 % radially
    BVp, SVp = pose(BV, pz), pose(SV, pz)
    vn = CL.vertex_normals(BVp, BF, smooth=1)
    clr = clearance_fn(BVp, BF)
    base = clr(SVp)
    target = np.where(np.abs(base[idx] - 3.5) < 100, 3.5, 3.5)
    on_target = idx[30:]
    SVp2 = SVp.copy()
    SVp2 = FO.hold_clearance_minimal(SVp2, on_target, BVp, BF, vn, clr(SVp)[on_target])     # target = their own clearance
    assert np.abs(SVp2[on_target] - SVp[on_target]).max() < 2e-4       # already on target: no slide beyond solver tolerance
    out = FO.hold_clearance_minimal(SVp, idx[:30], BVp, BF, vn, 3.5)
    assert np.abs(clr(out)[idx[:30]] - 3.5).max() < 0.35
    d = out[idx[:30]] - SVp[idx[:30]]
    _, N = FO.body_normal(SVp[idx[:30]], BVp, BF, vn)
    along = np.abs((d * N).sum(1))
    assert (np.linalg.norm(d, axis=1) - along).max() < 0.35 * np.linalg.norm(d, axis=1).max() + 1e-4        # moves are along the normal


def lathe(profile, z0, z1, nz, a, b, nseg=48):
    zs = np.linspace(z0, z1, nz)
    V = np.array([[profile(z) * a * np.cos(2 * np.pi * i / nseg), profile(z) * b * np.sin(2 * np.pi * i / nseg), z] for z in zs for i in range(nseg)])
    F = []
    for j in range(nz - 1):
        for i in range(nseg):
            p, q, r, s = j * nseg + i, j * nseg + (i + 1) % nseg, (j + 1) * nseg + i, (j + 1) * nseg + (i + 1) % nseg
            F += [[p, r, q], [q, r, s]]
    return V, np.array(F, np.int64)


def sag(prof, amp=0.0008, period=0.12):
    """A coarse shell's outline error as a retopology leaves it: a smooth, sub-mm departure from the true outline that varies slowly relative to the vertex spacing."""
    return lambda z: prof(z) - amp * np.sin(2 * np.pi * z / period)


def extent_error(V, F, RV, RF, up, axis1, zr):
    R = FO._frame(up, axis1)
    zb = float((np.asarray(RV) @ R.T)[:, 2].min())
    zs = np.round(np.arange(zb + zr[0] + 0.005, zb + zr[1] - 0.005, 0.005), 6)
    from tools.phase import silhouette as SIL
    e1 = SIL.slice_extents(V @ R.T, F, zs, x_abs_max=1e9)
    e2 = SIL.slice_extents(RV @ R.T, RF, zs, x_abs_max=1e9)
    return max(np.nanmax(np.abs(e1[k] - e2[k])) for k in ("xmin", "xmax", "ymin", "ymax"))


@pytest.mark.parametrize("a,b", [(1.0, 1.0), (1.0, 0.6), (0.7, 1.0)])
@pytest.mark.parametrize("pz", ("identity", "translated"))
@pytest.mark.parametrize("yaw", (0.0, 63.0))
def test_outline_match_reduces_the_extent_error_with_a_capped_move_in_any_pose_about_up(a, b, pz, yaw):
    prof = lambda z: 0.16 - 0.08 * (1 / (1 + np.exp(-(z - 0.5) * 40)))       # a steep S-shaped narrowing
    RV, RF = lathe(prof, 0.0, 1.0, 120, a, b)
    V, F = lathe(sag(prof), 0.0, 1.0, 45, a, b)
    Ry = rot([0, 0, 1], yaw)
    t = POSES[pz][1]
    RVp, Vp = RV @ Ry.T + t, V @ Ry.T + t
    up = np.array([0, 0, 1.0])
    ax1 = Ry @ np.array([1.0, 0, 0])
    zr = (0.35, 0.65)
    e0 = extent_error(Vp, F, RVp, RF, up, ax1, zr)
    out = FO.outline_match(Vp, F, RVp, RF, up, ax1, zr, cap_m=0.0015, per_round_m=0.001)
    e1 = extent_error(out, F, RVp, RF, up, ax1, zr)
    assert np.linalg.norm(out - Vp, axis=1).max() <= 0.0015 + 1e-9
    floor = extent_error(lathe(prof, 0.0, 1.0, 45, a, b)[0] @ Ry.T + t, F, RVp, RF, up, ax1, zr)     # what a coarse mesh of the TRUE outline still misses between its rings (vertex moves cannot remove that)
    assert e1 < 0.7 * e0 and e1 <= floor + 1e-4
    outside = (Vp[:, 2] - Vp[:, 2].min() < zr[0] - 0.03) | (Vp[:, 2] - Vp[:, 2].min() > zr[1] + 0.03)
    assert np.abs(out - Vp)[outside].max() < 1e-12                  # nothing outside the declared height range moves


def test_outline_match_is_equivariant_when_the_up_axis_is_not_z():
    prof = lambda z: 0.16 - 0.08 * (1 / (1 + np.exp(-(z - 0.5) * 40)))
    RV, RF = lathe(prof, 0.0, 1.0, 120, 1.0, 0.7)
    V, F = lathe(sag(prof), 0.0, 1.0, 45, 1.0, 0.7)
    R = rot([1, 1, 0], 90.0)                                          # up becomes -y-ish; the operation must not assume z
    up, ax1 = R @ np.array([0, 0, 1.0]), R @ np.array([1.0, 0, 0])
    o0 = FO.outline_match(V, F, RV, RF, [0, 0, 1], [1, 0, 0], (0.35, 0.65), cap_m=0.0015, per_round_m=0.001)
    o1 = FO.outline_match(V @ R.T, F, RV @ R.T, RF, up, ax1, (0.35, 0.65), cap_m=0.0015, per_round_m=0.001)
    assert np.abs(o0 @ R.T - o1).max() < 1e-6
