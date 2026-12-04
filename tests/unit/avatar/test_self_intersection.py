import numpy as np
import trimesh

from factory.avatar import self_intersection as SI


def test_two_crossing_triangles_are_counted_and_neighbours_are_not():
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.5], [0.4, 0.2, 0.5], [0.3, 0.6, 0.5]], float)
    assert SI.census(v, np.array([[0, 1, 2], [3, 4, 5]]))["crossing_pairs"] == 1
    far = v.copy()
    far[3:, 2] += 2.0
    assert SI.census(far, np.array([[0, 1, 2], [3, 4, 5]]))["crossing_pairs"] == 0


def test_a_closed_sphere_has_none_and_two_overlapping_spheres_have_many():
    a = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
    assert SI.census(a.vertices, a.faces)["crossing_pairs"] == 0
    b = a.copy()
    b.apply_translation([0.1, 0, 0])
    both = trimesh.util.concatenate([a, b])
    assert SI.census(both.vertices, both.faces)["crossing_pairs"] > 20
