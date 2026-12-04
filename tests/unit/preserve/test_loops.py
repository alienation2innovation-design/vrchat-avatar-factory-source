# tests/unit/preserve/test_loops.py
import numpy as np


def test_arclength_samples_open_and_closed():
    from factory.preserve import loops
    P = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=float)
    s = loops.arclength_samples(P, 5, closed=False)
    assert np.allclose(s[0], [0, 0, 0]) and np.allclose(s[-1], [1, 1, 0])
    assert np.allclose(s[2], [1, 0, 0])
    sq = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
    c = loops.arclength_samples(sq, 4, closed=True)
    assert np.allclose(c, sq)


def test_boundary_ring_of_a_grid_is_one_closed_chain():
    from factory.preserve import loops
    from tests.unit.preserve.test_mesh import _grid
    V, F = _grid(4, 4)
    rings = loops.boundary_ring(F)
    assert len(rings) == 1 and len(rings[0]) == 12


def test_match_ring_to_loop_is_monotone():
    from factory.preserve import loops
    loop = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=float)
    ring = np.array([[0.1, 0.02, 0], [0.9, -0.02, 0], [1.4, 0.01, 0], [1.9, 0.0, 0]])
    t = loops.match_ring_to_loop(ring, loop, closed=False)
    assert np.all(np.diff(t) > 0) and t[0] < 0.2 and t[-1] > 1.8


def test_resample_count():
    from factory.preserve import loops
    assert loops.resample_count(1.0, 0.1) == 10
    assert loops.resample_count(0.05, 0.1) == 2
