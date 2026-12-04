# tests/unit/preserve/test_distance.py
import numpy as np
import pytest


def test_closest_point_on_one_triangle_regions():
    from factory.preserve import distance
    tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=np.float64)
    pts = np.array([[0.2, 0.2, 1.0],     # interior, above
                    [-1.0, -1.0, 0.0],   # vertex A region
                    [0.5, -1.0, 0.0],    # edge AB region
                    [2.0, 2.0, 0.0]])    # edge BC region
    tri4 = np.repeat(tri, 4, axis=0)
    closest, bary = distance.closest_point_on_triangles(pts, tri4)
    assert np.allclose(closest[0], [0.2, 0.2, 0.0])
    assert np.allclose(closest[1], [0, 0, 0])
    assert np.allclose(closest[2], [0.5, 0, 0])
    assert np.allclose(closest[3], [0.5, 0.5, 0])
    assert np.allclose(bary.sum(axis=1), 1.0)


def test_index_finds_exact_nearest_face_and_respects_a_subset():
    from factory.preserve import distance
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1]],
                 dtype=np.float64)
    F = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)     # two parallel triangles
    idx = distance.TriangleIndex(V, F)
    d, f, b, c = idx.closest(np.array([[0.2, 0.2, 0.1]]))
    assert f[0] == 0 and np.isclose(d[0], 0.1)
    d, f, b, c = idx.closest(np.array([[0.2, 0.2, 0.1]]), candidate_faces=np.array([1]))
    assert f[0] == 1 and np.isclose(d[0], 0.9)


def test_no_subsampling_a_brute_force_check_agrees():
    from factory.preserve import distance
    rng = np.random.default_rng(0)
    V = rng.random((300, 3))
    F = rng.integers(0, 300, size=(400, 3))
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    pts = rng.random((50, 3))
    idx = distance.TriangleIndex(V, F)
    d, f, _, _ = idx.closest(pts)
    tri = V[F]
    brute = np.stack([np.linalg.norm(
        distance.closest_point_on_triangles(np.repeat(p[None], len(F), 0), tri)[0] - p,
        axis=1) for p in pts])
    assert np.allclose(d, brute.min(axis=1), atol=1e-12)


def test_a_bounded_search_returns_inf_beyond_the_bound_and_the_exact_answer_within():
    """B0 run 10: nearest_other_domain from a vertex deep inside one carrier
    grew its search cube radius by radius until it found the other carrier
    (525 of 533 s on a 9k-face level). The ambiguity test only needs the
    other domain when it is nearer than own + margin, so the search takes a
    per-point bound and stops there."""
    from factory.preserve import distance
    from tests.unit.preserve.test_mesh import _grid
    V, F = _grid(21, 21)                                        # unit square, 800 faces
    idx = distance.TriangleIndex(V, F)
    pts = np.array([[0.5, 0.5, 0.3], [0.5, 0.5, 0.01], [0.9, 0.9, 0.5]])
    full = idx.closest(pts)[0]
    d, face, bary, cp = idx.closest(pts, max_m=np.array([0.1, 0.1, 1.0]))
    assert np.isinf(d[0]) and face[0] == -1                     # 0.3 m off, bound 0.1: not searched further
    assert d[1] == full[1] and face[1] == idx.closest(pts[1:2])[1][0]
    assert d[2] == full[2]
    d2 = idx.closest(pts, max_m=0.05)[0]
    assert np.isinf(d2[0]) and d2[1] == full[1] and np.isinf(d2[2])
