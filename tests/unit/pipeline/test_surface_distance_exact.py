"""AC-2.2: MeshDistance is globally correct by default. Astra P3 (a small disconnected sheet capturing the candidate search over a large triangle) is a PERMANENT failing fixture for the old search."""
import numpy as np

from tools.phase import surface_distance as SD


def p3_mesh():
    V = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0], [-.01, -.01, .001], [.01, -.01, .001], [0, .01, .001]], float)
    return V, np.array([[0, 1, 2], [3, 4, 5]])


def test_P3_the_candidate_search_alone_is_wrong_and_the_default_is_exact():
    V, F = p3_mesh()
    q = np.array([[0.0, 0.0, 0.0]])                                    # on the large triangle: the true distance is zero
    assert abs(SD.MeshDistance(V, F, exact=False).distance(q)[0] * 1000 - 1.0) < 1e-6          # the documented failure of the old search (an UPPER bound)
    assert SD.MeshDistance(V, F).distance(q)[0] == 0.0                                          # the default search is exact
    assert SD.brute_force_distance(V, F, q)[0] == 0.0


def test_exact_search_matches_the_exhaustive_reference_on_a_mesh_with_unequal_triangles():
    rng = np.random.default_rng(3)
    # a big flat sheet of 2 triangles with many tiny triangles floating just above it, and a curved patch of medium ones
    big = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], float)
    parts_v, parts_f, n = [big], [np.array([[0, 1, 2], [0, 2, 3]])], 4
    for _ in range(60):
        c = rng.uniform(-1.5, 1.5, 3) * np.array([1, 1, 0.01]) + np.array([0, 0, 0.002])
        t = c + rng.normal(scale=0.02, size=(3, 3))
        parts_v.append(t)
        parts_f.append(np.array([[n, n + 1, n + 2]]))
        n += 3
    V, F = np.vstack(parts_v), np.vstack(parts_f)
    P = rng.uniform(-1.8, 1.8, (300, 3)) * np.array([1, 1, 0.05])
    md = SD.MeshDistance(V, F)
    exact = md.distance(P)
    ref = SD.brute_force_distance(V, F, P)
    assert np.allclose(exact, ref, atol=1e-12)
    assert (md.distance(P, exact=False) >= ref - 1e-12).all()          # the fast search is only ever an upper bound
    assert (md.distance(P, exact=False) - ref).max() > 1e-4            # and on this mesh it IS wrong somewhere
