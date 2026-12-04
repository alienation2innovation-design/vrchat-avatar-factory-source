# tests/unit/preserve/test_mesh.py
import numpy as np
import pytest


def _grid(nx=4, ny=4, z=0.0):
    """A unit-square triangle grid; returns V (N,3), F (M,3)."""
    xs, ys = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny), indexing="ij")
    V = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], axis=1)
    F = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1
            F += [[a, b, c], [a, c, d]]
    return V, np.array(F, dtype=np.int64)


def test_normals_areas_centroids():
    from factory.preserve import mesh
    V, F = _grid(3, 3)
    n = mesh.face_normals(V, F)
    assert np.allclose(n, [0, 0, 1])
    assert np.isclose(mesh.face_areas(V, F).sum(), 1.0)
    assert mesh.face_centroids(V, F).shape == (8, 3)


def test_boundary_edges_of_a_grid_are_its_perimeter():
    from factory.preserve import mesh
    V, F = _grid(3, 3)
    e = mesh.boundary_edges(F)
    assert len(e) == 8


def test_domain_edges_and_a_single_chain_loop():
    from factory.preserve import mesh
    V, F = _grid(5, 5)                     # 32 triangles, x in {0,.25,.5,.75,1}
    owner = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    edges = mesh.domain_edges(F, owner)
    assert (owner[edges[:, 2]] != owner[edges[:, 3]]).all()
    loops = mesh.boundary_loops_between(F, owner)
    assert len(loops) == 1
    loop = loops[0]
    assert {loop["domain_a"], loop["domain_b"]} == {0, 1}
    assert loop["closed"] is False
    assert np.allclose(V[loop["vertices"], 0], 0.5)    # the column edge at x=0.5
    assert len(loop["vertices"]) == 5


def test_a_checkerboard_of_quadrants_is_two_chains_per_domain_side_not_a_branch():
    """Four quadrants meeting at the centre vertex: the fan walk yields one
    L-shaped chain per region (two per pair here), never a 'branching' error.
    (The plan's first walker raised here; the Lord Z probe's colour boundaries
    carry such bow-ties everywhere, so the walker follows the face fan.)"""
    from factory.preserve import mesh
    V, F = _grid(5, 5)
    c = mesh.face_centroids(V, F)
    owner = np.where((c[:, 0] < 0.5) ^ (c[:, 1] < 0.5), 0, 1)   # checkerboard quadrants
    loops = mesh.boundary_loops_between(F, owner)
    assert len(loops) == 2 and all(not l["closed"] for l in loops)


def test_geodesic_faces_is_bounded_by_path_length():
    from factory.preserve import mesh
    V, F = _grid(6, 6)
    indptr, indices = mesh.face_adjacency(F)
    c = mesh.face_centroids(V, F)
    near = mesh.geodesic_faces(indptr, indices, c, seed_face=0, radius_m=0.25)
    assert 0 in near
    far = np.linalg.norm(c[near] - c[0], axis=1)
    assert far.max() <= 0.25 + 1e-9          # Euclidean ≤ path length
    assert len(near) < len(F)


def test_boundary_loops_walk_through_a_bow_tie_vertex_by_the_face_fan():
    """Two vest regions touching at one vertex (a 'bow-tie') are two loops,
    resolved by rotating through the vertex's face fan on the vest side; the
    old adjacency walk raised 'branching boundary' here."""
    from factory.preserve import mesh
    V, F = _grid(5, 5)
    c = mesh.face_centroids(V, F)
    # vest = the top-left and bottom-right quadrants; skin = the other two;
    # the quadrants meet at the grid's centre vertex
    owner = np.where(((c[:, 0] < 0.5) & (c[:, 1] >= 0.5)) | ((c[:, 0] >= 0.5) & (c[:, 1] < 0.5)), 1, 0)
    loops = mesh.boundary_loops_between(F, owner)
    assert len(loops) == 2
    assert all(l["domain_a"] == 0 and l["domain_b"] == 1 for l in loops)
    centre = int(np.flatnonzero(np.all(np.isclose(V, [0.5, 0.5, 0.0]), axis=1))[0])
    assert all(centre in l["vertices"].tolist() for l in loops)     # both chains pass through it
    total = sum(len(l["vertices"]) for l in loops)
    assert total == 2 * 4 + 2                                       # an L of 4 edges each side, the centre counted twice, both open


def test_split_nonmanifold_duplicates_a_bow_tie_vertex_per_fan_and_moves_nothing():
    """Two triangles touching only at one vertex are two fans: the shared vertex
    is duplicated for the second fan; coordinates are unchanged; a manifold
    mesh is returned untouched. (QuadriFlow refuses a non-manifold input, so
    every patch is fan-split before it is remeshed.)"""
    from factory.preserve import mesh
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
    F = np.array([[0, 1, 2], [0, 3, 4]])              # bow-tie at vertex 0
    V2, F2, origin = mesh.split_nonmanifold(V, F)
    assert len(V2) == 6 and origin.tolist() == [0, 1, 2, 3, 4, 0]
    assert np.array_equal(V2[origin], V[origin]) and np.array_equal(V2, V[origin])
    assert len(np.unique(F2)) == 6 and mesh.boundary_edges(F2).shape[0] == 6
    V3, F3, origin3 = mesh.split_nonmanifold(*_grid(4, 4))
    assert len(V3) == 16 and np.array_equal(F3, _grid(4, 4)[1]) and origin3.tolist() == list(range(16))
    # an edge shared by three faces is split so that no edge has more than two faces
    V4 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float64)
    F4 = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    V5, F5, _ = mesh.split_nonmanifold(V4, F4)
    from collections import Counter
    counts = Counter(tuple(sorted(e)) for f in F5.tolist() for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])))
    assert max(counts.values()) <= 2
