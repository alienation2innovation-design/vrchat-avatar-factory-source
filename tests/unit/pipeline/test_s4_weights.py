"""S4 synthetic: a rigged cylinder bends without candy-wrapper collapse at the gate angle (60 deg), weights are a partition of unity, <= 4 influences, and a part's vertices only take their part's bones."""
import numpy as np

from tests.unit.pipeline.test_garment_independence import cylinder
from tools.phase import s4_weights as W


def lbs_bend(V, idx, w, names, bones, joint, angle_deg):
    """Rotate the second bone about the joint (x axis) and skin."""
    a = np.deg2rad(angle_deg)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    out = np.zeros_like(V)
    for k in range(idx.shape[1]):
        moved = np.where(np.array([names[i] == "Upper" for i in idx[:, k]])[:, None], (V - joint) @ R.T + joint, V)
        out += w[:, k:k + 1] * moved
    return out


def test_cylinder_bend_has_no_collapse_and_weights_are_valid(monkeypatch):
    monkeypatch.setattr(W, "allowed_bones", lambda part: ("Lower", "Upper"))
    V, F = cylinder(lambda t, z: 0.05, 32, 120, 0.0, 0.6)
    bones = {"Lower": ((0, 0, 0.0), (0, 0, 0.3)), "Upper": ((0, 0, 0.3), (0, 0, 0.6))}
    pov = [{"limb"} for _ in V]
    idx, w, names = W.compute(V, F, pov, bones, power=3.0, smooth_iters=40)
    assert np.allclose(w.sum(axis=1), 1.0) and idx.shape[1] <= 4
    # smooth blend: adjacent vertices differ by < 0.35 in the Upper weight
    up = np.zeros(len(V))
    for k in range(idx.shape[1]):
        up += w[:, k] * np.array([names[i] == "Upper" for i in idx[:, k]])
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    assert np.abs(up[e[:, 0]] - up[e[:, 1]]).max() < 0.35
    P = lbs_bend(V, idx, w, names, bones, np.array([0, 0, 0.3]), 60)
    ring = np.flatnonzero(np.abs(V[:, 2] - 0.3) < 0.004)
    def area(Q):
        c = Q.mean(axis=0)
        _, s, _ = np.linalg.svd(Q - c)
        return s[0] * s[1]
    assert area(P[ring]) > 0.5 * area(V[ring])              # no candy-wrapper pinch at the joint


def test_part_restriction_blocks_foreign_bones():
    V, F = cylinder(lambda t, z: 0.05, 16, 20, 0.0, 0.6)
    bones = {"LeftLowerArm": ((0, 0, 0.0), (0, 0, 0.3)), "LeftUpperLeg": ((0, 0, 0.0), (0, 0, 0.3)), "LeftUpperArm": ((0, 0, 0.3), (0, 0, 0.6))}
    idx, w, names = W.compute(V, F, [{"forearms"} for _ in V], bones)
    used = {names[i] for i in np.unique(idx[w > 0])}
    assert "LeftUpperLeg" not in used
