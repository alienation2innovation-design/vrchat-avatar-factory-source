"""eye_texture helpers: the tangent basis is orthonormal and the sphere fit recovers a known sphere (the eye bone pivots at its centre)."""
import numpy as np

from tools.phase import eye_texture as ET


def test_tangent_basis_is_orthonormal_to_the_normal():
    for n in (np.array([0.0, -1.0, 0.0]), np.array([0.3, -0.8, 0.5]), np.array([0.0, 0.0, 1.0])):
        e1, e2 = ET.tangent_basis(n)
        n = n / np.linalg.norm(n)
        assert abs(e1 @ n) < 1e-9 and abs(e2 @ n) < 1e-9 and abs(e1 @ e2) < 1e-9
        assert abs(np.linalg.norm(e1) - 1) < 1e-9 and abs(np.linalg.norm(e2) - 1) < 1e-9


def test_sphere_fit_recovers_a_known_sphere():
    rng = np.random.default_rng(4)
    c, r = np.array([0.05, -0.13, 1.6]), 0.0165
    d = rng.normal(size=(60, 3))
    d[:, 1] = -np.abs(d[:, 1]) - 0.5                      # a cap facing -y, like a face surface
    P = c + r * d / np.linalg.norm(d, axis=1, keepdims=True)
    fc, fr = ET.fit_sphere(P)
    assert np.allclose(fc, c, atol=1e-6) and abs(fr - r) < 1e-6
