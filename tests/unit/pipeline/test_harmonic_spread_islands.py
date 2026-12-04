"""harmonic_spread: a surface patch within the radius of a seed that is not connected to any seed along the surface (a second layer, the far side of a gap) must stay still and must not make the solve singular.  Synthetic grids, any pose."""
import warnings

import numpy as np

from tools.phase import s6t_run as T


def grid(n, origin):
    V = np.array([[i * 0.002, j * 0.002, 0.0] for j in range(n) for i in range(n)]) + origin
    F = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i, (j + 1) * n + i + 1
            F += [[a, b, c], [b, d, c]]
    return V, np.array(F)


def test_an_unreached_patch_inside_the_radius_does_not_move_and_does_not_warn():
    V1, F1 = grid(12, np.zeros(3))
    V2, F2 = grid(12, np.array([0.0, 0.0, 0.004]))                 # a second sheet 4 mm above, not connected to the first
    V = np.vstack([V1, V2])
    F = np.vstack([F1, F2 + len(V1)])
    for R in (np.eye(3), np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])):
        Vp = V @ R.T
        seeds = np.array([5 * 12 + 5])
        with warnings.catch_warnings():
            warnings.simplefilter("error")                         # a MatrixRankWarning would fail here
            out = T.harmonic_spread(Vp, F, seeds, np.array([[0.0, 0.0, 0.003]]) @ R.T, 0.02)
        assert np.isfinite(out).all()
        assert np.abs(out[len(V1):]).max() == 0.0                  # the other sheet is untouched
        assert np.linalg.norm(out[seeds[0]] - np.array([0, 0, 0.003]) @ R.T) < 1e-12
