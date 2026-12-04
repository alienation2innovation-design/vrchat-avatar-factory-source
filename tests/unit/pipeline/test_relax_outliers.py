"""fit_ops.relax_outliers on the actual retopology failure (thin shards on a coarse shell): synthetic coarse ellipsoid shells with injected spikes, differently proportioned, rigid poses.  Controls: a clean shell is returned unchanged; the move and the
distance to the reference stay inside their caps; fixed (rim) vertices never move.  SYNTHETIC coverage; no other avatar has been run through it."""
import numpy as np
import pytest

from tests.unit.pipeline.test_fit_ops import POSES, ellipsoid, pose, rot
from tools.phase import fit_ops as FO


def make(prop, spikes, seed=0):
    a, b, c = prop
    V, F = ellipsoid(a, b, c, nu=90, nv=60)
    rng = np.random.default_rng(seed)
    idx = rng.choice(np.arange(60, len(V) - 60), spikes, replace=False)
    d = V[idx] / np.array([a * a, b * b, c * c])                       # the true outward normal of the ellipsoid
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    S = V.copy()
    S[idx] += d * 0.003                                              # 3 mm spikes
    return V, S, F, idx


def spike_height(V, F, idx):
    import scipy.sparse as sp
    e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V)))
    A = ((A + A.T) > 0).astype(float).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    return np.linalg.norm(V[idx] - (A @ V)[idx] / deg[idx, None], axis=1)


@pytest.mark.parametrize("prop", [(0.10, 0.07, 0.55), (0.22, 0.16, 0.30), (0.15, 0.15, 0.17)])
@pytest.mark.parametrize("pz", POSES)
def test_spikes_are_removed_the_rest_is_untouched_and_the_caps_hold(prop, pz):
    V, S, F, idx = make(prop, 12)
    Sp, Vp = pose(S, pz), pose(V, pz)
    from tools.phase import surface_distance as SD
    md = SD.MeshDistance(Vp, F, per_face=4)
    X, info = FO.relax_outliers(Sp, F, lambda P: md.distance(P) * 1000.0, dev_mm=1.0, cap_mm=3.5, ref_cap_mm=3.2, iters=40)
    base = spike_height(Vp, F, idx).mean()                          # what a clean shell reads there (the surface's own sag on coarse triangles)
    assert spike_height(X, F, idx).mean() - base < 0.5 * (spike_height(Sp, F, idx).mean() - base)
    far = np.ones(len(V), bool)
    far[[0, len(V) - 1]] = False                                    # the two poles of the fixture are valence-90 singularities, not surface
    near = np.unique(F[np.isin(F, idx).any(1)].reshape(-1))
    far[near] = False
    ring2 = np.unique(F[np.isin(F, near).any(1)].reshape(-1))
    far[ring2] = False
    far[np.unique(F[np.isin(F, ring2).any(1)].reshape(-1))] = False
    assert np.abs(X - Sp)[far].max() == 0.0                        # a vertex away from every spike is byte-identical
    assert np.linalg.norm(X - Sp, axis=1).max() <= 0.0035 + 1e-12   # the cap


def test_a_clean_shell_is_returned_unchanged_and_fixed_vertices_never_move():
    V, S, F, idx = make((0.15, 0.1, 0.3), 0)
    from tools.phase import surface_distance as SD
    md = SD.MeshDistance(V, F, per_face=4)
    X, info = FO.relax_outliers(S, F, lambda P: md.distance(P) * 1000.0, dev_mm=1.5)
    assert np.array_equal(X, S) and info["moved_vertices"] == 0
    V2, S2, F2, idx2 = make((0.15, 0.1, 0.3), 12)
    fixed = np.zeros(len(S2), bool)
    fixed[idx2[:4]] = True
    md2 = SD.MeshDistance(V2, F2, per_face=4)
    X2, _ = FO.relax_outliers(S2, F2, lambda P: md2.distance(P) * 1000.0, dev_mm=1.5, fixed=fixed)
    assert np.array_equal(X2[fixed], S2[fixed])


def test_equivariant_under_a_rigid_motion():
    V, S, F, idx = make((0.15, 0.1, 0.3), 12)
    from tools.phase import surface_distance as SD
    R = rot([1, 2, 3], 37.0)
    t = np.array([0.4, -0.2, 0.1])
    md0, md1 = SD.MeshDistance(V, F, per_face=4), SD.MeshDistance(V @ R.T + t, F, per_face=4)
    a, _ = FO.relax_outliers(S, F, lambda P: md0.distance(P) * 1000.0, dev_mm=1.5)
    b, _ = FO.relax_outliers(S @ R.T + t, F, lambda P: md1.distance(P) * 1000.0, dev_mm=1.5)
    assert np.abs((b - t) @ R - a).max() < 1e-9
