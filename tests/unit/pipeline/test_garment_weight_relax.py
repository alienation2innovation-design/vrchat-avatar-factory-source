"""garment_weight_relax: a synthetic host strip (no avatar) with a sharp weight step stretches at the step; the relaxation softens it, never touches the frozen symmetry band, never lets a leg bone cross to the
other half, keeps <= 4 influences with normalised rows, and leaves the rest form alone."""
import numpy as np
import scipy.sparse as sp

from tools.phase import garment_weight_relax as GR
from tools.phase import skin_opt as SO


class FakeModel(GR.Model):
    def __init__(self, nx=21, ny=21):
        xs, ys = np.meshgrid(np.linspace(-0.2, 0.2, nx), np.linspace(0.0, 0.4, ny), indexing="ij")
        self.V0 = np.c_[xs.ravel(), ys.ravel(), np.zeros(nx * ny)]
        idx = np.arange(nx * ny).reshape(nx, ny)
        F = []
        for i in range(nx - 1):
            for j in range(ny - 1):
                a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
                F += [[a, b, c], [a, c, d]]
        self.F = np.array(F)
        self.host = np.ones(len(self.V0), bool)
        self.bone_names = ["Hips", "LeftUpperLeg", "RightUpperLeg"]
        # a sharp step at y = 0.2: below it the cloth follows the upper leg of its own half, above it the hips
        W = np.zeros((len(self.V0), 3))
        left = self.V0[:, 0] > 0
        low = self.V0[:, 1] < 0.2
        W[~low, 0] = 1
        W[low & left, 1] = 1
        W[low & ~left, 2] = 1
        self.W0 = W
        e = np.unique(np.sort(np.vstack([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]), axis=1), axis=0)
        self.E = e
        self.rest_len = np.linalg.norm(self.V0[e[:, 0]] - self.V0[e[:, 1]], axis=1)
        self.keep = self.rest_len > 0.005
        n = len(self.V0)
        self.A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        self.pose_weights = {"p": {}}
        self.pose_names = ["p"]
        th = np.radians(60)
        R = np.eye(4)
        R[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
        R[:3, 3] = [0.0, 0.2 - 0.2 * np.cos(th), -0.2 * np.sin(th)]
        self.mats = np.stack([np.eye(4), R, R])[None]               # the hips stay, both legs rotate about the step line
        self.corr = {}

    def posed(self, W, pose, keys=None):
        P, _ = SO.lbs(self.V0, W, self.mats[0][None])
        return P[0]


def test_the_relaxation_softens_the_step_and_keeps_the_rules():
    m = FakeModel()
    s0 = m.stretch(m.posed(m.W0, "p"))
    bad = GR.defect_vertices(m, m.W0, 1.05)
    assert bad.any()
    W1, zone = GR.relax_weights(m, m.W0, bad, frozen_band_m=0.03, rings=3, iterations=10, lam=0.5, left_bone="LeftUpperLeg")
    s1 = m.stretch(m.posed(W1, "p"))
    assert s1.max() < s0.max()                                                     # the transition is softer
    assert np.allclose(W1.sum(1), 1.0) and ((W1 > 1e-4).sum(1) <= 4).all()          # normalised, <= 4 influences
    frozen = np.abs(m.V0[:, 0]) <= 0.03
    assert np.array_equal(W1[frozen], m.W0[frozen]) and not zone[frozen].any()       # the symmetry band keeps its weights exactly
    left = m.V0[:, 0] > 0
    assert (W1[~left, 1] <= m.W0[~left, 1] + 1e-12).all() and (W1[left, 2] <= m.W0[left, 2] + 1e-12).all()   # no leg bone gains weight on the other half


def test_rest_form_is_untouched_by_any_weights():
    m = FakeModel()
    bad = GR.defect_vertices(m, m.W0, 1.05)
    W1, _ = GR.relax_weights(m, m.W0, bad)
    P, _ = SO.lbs(m.V0, W1, np.stack([np.eye(4)] * 3)[None])
    assert np.allclose(P[0], m.V0)


def test_nothing_is_changed_where_nothing_stretches():
    m = FakeModel()
    bad = GR.defect_vertices(m, m.W0, 50.0)
    assert not bad.any()
    W1, zone = GR.relax_weights(m, m.W0, bad)
    assert not zone.any() and np.array_equal(W1, m.W0)


def test_a_residual_is_split_over_the_active_keys_so_their_weighted_sum_reproduces_it():
    rng = np.random.default_rng(1)
    r = rng.normal(size=(6, 3))
    w = {"a": 1.0, "b": 0.78, "c": 0.0}
    masks = {"a": np.array([1, 1, 1, 0, 1, 0.0]), "b": np.array([1, 1, 0, 1, 1, 0.0]), "c": np.ones(6)}
    d = GR.distribute_residual(r, w, masks)
    got = sum(w[k] * d[k] for k in w)
    covered = (masks["a"] + masks["b"]) > 0
    assert np.allclose(got[covered], r[covered]) and np.allclose(got[~covered], 0)      # exact where a key reaches, nothing invented where none does
    assert not d["c"].any()                                                              # an inactive key (weight 0) takes no share
