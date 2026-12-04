"""`qa/unity_pose_replay.py` pure cores: the Unity->Blender mapping is FITTED
(signed axis permutation, uniform scale, translation) and its residual
reported, and the rotation mapping keeps a proper rotation proper."""
import numpy as np

from blender_scripts.qa.unity_pose_replay import fit_mapping, quat_to_mat


def test_a_mirrored_y_up_rig_is_recovered_exactly():
    rng = np.random.default_rng(3)
    unity = rng.normal(0, 0.4, (40, 3))
    P_true = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])   # x mirrored, y<->z
    blender = 1.0 * unity @ P_true.T + np.array([0.0, 0.12, 0.95])
    P, s, t, res = fit_mapping(unity, blender)
    assert np.allclose(P, P_true) and abs(s - 1.0) < 1e-9 and res.max() < 1e-9


def test_a_wrong_rig_leaves_a_residual_the_replay_can_refuse_on():
    rng = np.random.default_rng(4)
    unity = rng.normal(0, 0.4, (40, 3))
    blender = unity @ np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]]).T
    blender[5] += [0.02, 0, 0]                       # one bone 20 mm off
    _P, _s, _t, res = fit_mapping(unity, blender)
    assert res.max() > 1.0                           # mm


def test_the_mapped_delta_of_a_rotation_is_a_proper_rotation():
    P = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])       # det -1
    q = np.array([0.2, 0.3, -0.1, 0.927])
    D = P @ quat_to_mat(q) @ P.T
    assert np.allclose(D @ D.T, np.eye(3), atol=1e-9) and abs(np.linalg.det(D) - 1.0) < 1e-9
