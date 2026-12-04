"""G3 synthetic: the cross-section area gate on a two-bone cylinder.  Linear blend skinning loses area as cos(angle/2) at the exact joint, for ANY blend width: 0.866 at 60 degrees (passes the 15 percent gate marginally),
0.707 at 90 (fails): the gate is real and the limit is recorded (L-35), not hidden."""
import numpy as np
from scipy.spatial import ConvexHull

from tests.unit.pipeline.test_garment_independence import cylinder
from tools.phase import s4_weights as W


def area(Q):
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c)
    return ConvexHull((Q - c) @ vt[:2].T).volume


def bend_ratio(deg, power, iters, monkeypatch):
    monkeypatch.setattr(W, "allowed_bones", lambda p: ("Lower", "Upper"))
    V, F = cylinder(lambda t, z: 0.05, 48, 160, 0, 0.6)
    bones = {"Lower": ((0, 0, 0), (0, 0, 0.3)), "Upper": ((0, 0, 0.3), (0, 0, 0.6))}
    idx, w, names = W.compute(V, F, [{"x"}] * len(V), bones, power=power, smooth_iters=iters)
    a = np.deg2rad(deg)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    P = np.zeros_like(V)
    for k in range(idx.shape[1]):
        moved = np.where(np.array([names[i] == "Upper" for i in idx[:, k]])[:, None], (V - [0, 0, 0.3]) @ R.T + [0, 0, 0.3], V)
        P += w[:, k:k + 1] * moved
    ring = np.flatnonzero(np.abs(V[:, 2] - 0.3) < 0.006)
    return area(P[ring]) / area(V[ring])


def test_lbs_area_limit_is_cos_half_angle_for_any_weights(monkeypatch):
    for power, iters in ((3, 40), (1, 0)):
        assert abs(bend_ratio(60, power, iters, monkeypatch) - np.cos(np.deg2rad(30))) < 0.01
        assert bend_ratio(90, power, iters, monkeypatch) < 0.85
