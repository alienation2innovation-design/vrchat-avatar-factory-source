# tests/unit/preserve/test_probe_directions.py
import numpy as np


def test_direction_set_is_unit_deterministic_and_covers_both_hemispheres():
    from blender_scripts.authoring.preserve import probe
    d = probe.direction_set(64)
    assert d.shape == (64, 3)
    assert np.allclose(np.linalg.norm(d, axis=1), 1.0)
    assert np.array_equal(d, probe.direction_set(64))
    assert (d[:, 2] > 0).sum() >= 28 and (d[:, 2] < 0).sum() >= 28


def test_majority_face_class():
    from blender_scripts.authoring.preserve import probe
    vertex_class = np.array([0, 0, 1, 1])
    F = np.array([[0, 1, 2], [1, 2, 3]])
    assert probe.majority_face_class(F, vertex_class).tolist() == [0, 1]
