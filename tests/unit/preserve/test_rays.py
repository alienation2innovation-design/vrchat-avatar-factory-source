# tests/unit/preserve/test_rays.py
import numpy as np


def test_first_hit_on_a_square_and_miss_beside_it():
    from factory.preserve import rays
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    F = np.array([[0, 1, 2], [0, 2, 3]])
    t, f = rays.first_hit(np.array([[0.5, 0.5, 1.0], [2.0, 2.0, 1.0]]), np.array([[0, 0, -1.0], [0, 0, -1.0]]), V, F)
    assert np.isclose(t[0], 1.0) and f[0] in (0, 1)
    assert np.isinf(t[1]) and f[1] == -1


def test_candidate_faces_restrict_the_hit():
    from factory.preserve import rays
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0.5], [1, 0, 0.5], [1, 1, 0.5], [0, 1, 0.5]], dtype=float)
    F = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    t, f = rays.first_hit(np.array([[0.5, 0.5, 1.0]]), np.array([[0, 0, -1.0]]), V, F)
    assert np.isclose(t[0], 0.5)
    t2, f2 = rays.first_hit(np.array([[0.5, 0.5, 1.0]]), np.array([[0, 0, -1.0]]), V, F, candidate_faces=np.array([0, 1]))
    assert np.isclose(t2[0], 1.0)
