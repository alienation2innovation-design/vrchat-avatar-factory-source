# tests/unit/preserve/test_skinning.py
import numpy as np
import pytest


def test_rigid_rotation_about_a_bone_head():
    from factory.preserve import skinning
    bones = {"root": {"head": [0, 0, 0], "axis": [0, 0, 1], "parent": None},
             "arm": {"head": [0, 0, 1], "axis": [1, 0, 0], "parent": "root"}}
    V = np.array([[0, 0, 1.5], [0, 0, 2.0]], dtype=float)
    W = np.array([[0, 1], [0, 1]], dtype=float)
    M = skinning.pose_matrices(bones, {"arm": [1, 0, 0, 90.0]})
    P = skinning.skin(V, W, ["root", "arm"], M)
    assert np.allclose(P[0], [0, -0.5, 1.0], atol=1e-9)
    assert np.allclose(P[1], [0, -1.0, 1.0], atol=1e-9)


def test_non_convex_weights_are_not_final():
    from factory.preserve import skinning, refusals
    bones = {"root": {"head": [0, 0, 0], "axis": [0, 0, 1], "parent": None}}
    with pytest.raises(refusals.Refused) as info:
        skinning.skin(np.zeros((1, 3)), np.array([[0.5]]), ["root"], skinning.pose_matrices(bones, {}))
    assert info.value.code == "CANDIDATE_NOT_FINAL"
