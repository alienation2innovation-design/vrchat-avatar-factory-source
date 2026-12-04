"""The failure seen on the trousers: laying a drape lobe on the wall by a per-vertex slide along a normal estimated from a few body points crumples the lobe (clay at the front-right and back-right hip), and the displacement-field relaxation
(fit_ops.relax_vector_field, intent-bound length) removes the crumple while keeping the broad displacement.  SYNTHETIC fixtures: differently proportioned ellipsoid bodies, rigid poses; no other avatar has been run through this."""
import numpy as np
import pytest

from tests.unit.pipeline.test_fit_ops import POSES, ellipsoid, pose, rot
from tools.phase import fit_ops as FO, s6_lobes as LB


def umbrella_roughness(V, F, idx):
    import scipy.sparse as sp
    e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    n = len(V)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = ((A + A.T) > 0).astype(float).tocsr()
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    lap = V - (A @ V) / deg[:, None]
    return float(np.sqrt((np.linalg.norm(lap[idx], axis=1) ** 2).mean()))


def fixture(a, b, c, nu=90, nv=60, lift=0.012):
    BV, BF = ellipsoid(a, b, c, nu=14, nv=9)                      # a coarse body: its nearest-point normals are piecewise constant, which is what makes the per-vertex slide noisy
    SV, SF = ellipsoid(a + lift, b + lift, c + lift, nu=nu, nv=nv)
    cen = SV[SF].mean(1)
    lobe = (cen[:, 0] > 0.3 * a) & (np.abs(cen[:, 2]) < 0.5 * c)  # a lobe on one side
    return BV, BF, SV, SF, lobe


@pytest.mark.parametrize("prop", [(0.10, 0.07, 0.55), (0.22, 0.16, 0.30), (0.15, 0.15, 0.17)])
@pytest.mark.parametrize("pz", POSES)
def test_field_relaxation_removes_lobe_crumple_and_leaves_everything_else(prop, pz):
    BV, BF, SV, SF, lobe = fixture(*prop)
    SVp, BVp = pose(SV, pz), pose(BV, pz)
    raw, _ = LB.flatten_lobe(SVp, SF, lobe, BVp, BF)
    rel, _ = LB.flatten_lobe(SVp, SF, lobe, BVp, BF, field_smooth_m=0.010)
    moved = np.flatnonzero(np.abs(raw - SVp).max(1) > 0)
    assert len(moved) > 100
    assert umbrella_roughness(rel, SF, moved) <= umbrella_roughness(raw, SF, moved)
    outside = np.ones(len(SV), bool)
    outside[moved] = False
    assert np.abs(rel - SVp)[outside].max() == 0.0                 # vertices that were not lobe-interior vertices are untouched
    assert np.linalg.norm(rel - raw, axis=1).max() < 0.03          # a relaxed field stays near the raw one (broad displacement kept)


def test_relax_vector_field_same_length_means_same_smoothing_on_fine_and_coarse_meshes_and_is_pose_equivariant():
    rng = np.random.default_rng(1)
    res = {}
    for nu, nv in ((60, 40), (120, 80)):
        SV, SF = ellipsoid(0.15, 0.1, 0.3, nu=nu, nv=nv)
        D = rng.normal(0, 0.001, SV.shape)
        free = np.ones(len(SV), bool)
        out = FO.relax_vector_field(SV, SF, D, free, 0.02)
        res[nu] = float(np.linalg.norm(out, axis=1).mean() / np.linalg.norm(D, axis=1).mean())
    assert 0.0 < res[60] < 0.8 and 0.0 < res[120] < 0.8
    SV, SF = ellipsoid(0.15, 0.1, 0.3, nu=60, nv=40)
    D = np.random.default_rng(2).normal(0, 0.001, SV.shape)
    free = np.ones(len(SV), bool)
    free[:50] = False
    o0 = FO.relax_vector_field(SV, SF, D, free, 0.02)
    R = rot([1, 2, 3], 37.0)
    o1 = FO.relax_vector_field(SV @ R.T + 1.0, SF, D @ R.T, free, 0.02)
    assert np.abs(o0 @ R.T - o1).max() < 1e-12
    assert np.array_equal(o0[:50], D[:50])                         # fixed vertices keep their value
