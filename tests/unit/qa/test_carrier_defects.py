"""Must-fail / must-pass tests for the Phase 5 successor acceptance checks (factory.qa.face_carrier_defects) on a synthetic collar patch placed at the declared collar centre."""
import numpy as np
import pytest

from factory.qa import face_carrier_bake as CB
from factory.qa import face_carrier_defects as D

C0 = np.array(D.COLLAR_CENTRES[0])


def grid(n=15, half=0.02, z=None):
    xs = np.linspace(-half, half, n)
    X, Y = np.meshgrid(xs, xs)
    Z = np.zeros_like(X) if z is None else z(X, Y)
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1) + C0
    F = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1
            F += [(a, b, d), (a, d, c)]
    return P, np.array(F, np.int64)


def surface(P, F):
    N = np.tile(np.array([0.0, 0.0, 1.0]), (len(P), 1))
    return CB.SourceSurface(P, F, N, np.zeros((len(P), 2)))


def run(cP, cF, sP, sF):
    return D.geometry_report(surface(sP, sF), cP, cF, sP, sF)


def test_the_source_itself_passes_every_geometry_check():
    P, F = grid()
    r = run(P, F, P, F)
    assert D.violated(r["keys"]) == [], r["keys"]
    assert r["keys"]["faces_over_tau"] == 0 and r["keys"]["neck_new_boundary_edges"] == 0


def test_a_spike_standing_off_the_surface_fails_deviation_and_the_neck_deviation():
    P, F = grid()
    c = P.copy()
    c[7 * 15 + 7, 2] += 0.004                                           # one vertex 4 mm above the surface: every incident face bridges off it
    r = run(c, F, P, F)
    v = D.violated(r["keys"])
    assert "deviation_max_mm" in v and "faces_over_tau" in v and "neck_deviation_max_mm" in v


def test_a_gap_in_the_collar_boundary_adds_boundary_edges():
    P, F = grid()
    r = run(P, F[np.r_[0:200, 204:len(F)]], P, F)                       # four faces removed from the middle of the patch
    assert r["keys"]["neck_new_boundary_edges"] > 0 and "neck_new_boundary_edges" in D.violated(r["keys"])


def test_a_fold_over_adds_fold_edges():
    P, F = grid()
    c = P.copy()
    c[7 * 15 + 7, 0] += 0.006                                           # one vertex pushed two cells sideways: the sheet doubles back over itself, neighbouring normals turn ~180 degrees
    r = run(c, F, P, F)
    assert r["keys"]["neck_new_fold_edges"] > 0 and "neck_new_fold_edges" in D.violated(r["keys"])


def test_a_disconnected_shard_is_a_new_component():
    P, F = grid()
    shard = np.array([[0.0, 0.0, 0.0], [0.003, 0.0, 0.0], [0.0, 0.003, 0.0]]) + C0 + np.array([0.0, 0.0, 0.0005])
    cP = np.vstack([P, shard])
    cF = np.vstack([F, [[len(P), len(P) + 1, len(P) + 2]]])
    r = run(cP, cF, P, F)
    assert r["keys"]["components_added"] == 1 and "components_added" in D.violated(r["keys"])


def test_a_thin_sliver_that_stands_off_the_surface_is_flagged_but_a_flat_one_is_not():
    P, F = grid()
    o = P[0]
    flat = np.vstack([P, o + [0.006, 0.0, 0.0], o + [0.012, 0.0003, 0.0]])
    cF = np.vstack([F, [[0, len(P), len(P) + 1]]])
    assert D.shape_quality(flat, cF[-1:])[0] < D.SLIVER_Q
    assert run(flat, cF, P, F)["keys"]["sliver_off_surface_faces"] == 0
    up = np.vstack([P, o + [0.006, 0.0, 0.002], o + [0.012, 0.0003, 0.004]])
    assert D.shape_quality(up, cF[-1:])[0] < D.SLIVER_Q
    assert run(up, cF, P, F)["keys"]["sliver_off_surface_faces"] >= 1


def test_bake_patches_need_a_connected_bad_area_of_at_least_the_declared_size():
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 0.04, (80000, 3)) * np.array([1, 1, 0.0001])        # a dense flat surface patch
    bad = np.zeros(len(pos), bool)
    sq = (pos[:, 0] > 0.010) & (pos[:, 0] < 0.017) & (pos[:, 1] > 0.010) & (pos[:, 1] < 0.017)        # 7 x 7 mm = 49 mm2
    r = D.bake_patches(pos, sq)
    assert r["bake_bad_patches"] == 1 and r["patches"][0]["area_mm2"] >= D.PATCH_MM2
    small = (pos[:, 0] > 0.010) & (pos[:, 0] < 0.013) & (pos[:, 1] > 0.010) & (pos[:, 1] < 0.013)     # 3 x 3 mm
    assert D.bake_patches(pos, small)["bake_bad_patches"] == 0
    speckle = rng.random(len(pos)) < 0.2
    assert D.bake_patches(pos, speckle)["bake_bad_patches"] == 0 and D.bake_patches(pos, bad)["bake_bad_patches"] == 0


def test_declared_limits_cover_exactly_the_reported_keys():
    P, F = grid()
    keys = set(run(P, F, P, F)["keys"]) | {"bake_bad_patches"}
    assert keys == set(D.LIMITS)
