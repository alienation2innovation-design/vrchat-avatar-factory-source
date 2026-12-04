"""The transfer rule of a subdivision (`factory.limbs.subdivision`): a new
vertex's coordinates, shape-key offsets and weights are the mean of its
parents' (weights normalised), and a new face's UV centroid lies inside
its parent's UV polygon. Each rule is checked on numbers whose answer is
known in closed form, and each proof figure is shown to catch a
deviation of the size the stage would refuse on."""
from __future__ import annotations

import numpy as np
import pytest

from factory.limbs import subdivision as sd


def test_parent_mean_is_the_midpoint_for_two_parents_and_the_centre_for_four():
    V = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 2.0, 0.0], [0.0, 2.0, 0.0]])
    out = sd.parent_mean(V, [(0, 1), (1, 2), (0, 1, 2, 3)])
    assert np.allclose(out, [[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    # a 1-D value array (one scalar per vertex) is accepted and returns (m, 1)
    assert sd.parent_mean(np.array([1.0, 3.0]), [(0, 1)]).tolist() == [[2.0]]


def test_shape_key_offsets_of_new_vertices_are_the_mean_of_the_parents_offsets():
    basis = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    key = basis + np.array([[0.0, 0.0, 0.01], [0.0, 0.0, 0.03], [0.0, 0.0, 0.0]])
    offsets = key - basis
    parents = [(0, 1), (1, 2), (0, 2)]
    expect = sd.parent_mean(offsets, parents)
    assert np.allclose(expect[:, 2], [0.02, 0.015, 0.005])
    # what a host produced: exact -> zero error; one vertex off by 1e-4 -> that error
    produced = expect.copy()
    assert sd.max_abs_error(produced, expect) == 0.0
    produced[1, 2] += 1e-4
    assert sd.max_abs_error(produced, expect) == pytest.approx(1e-4)
    with pytest.raises(sd.SubdivisionError):
        sd.max_abs_error(produced[:2], expect)


def test_parent_mean_refuses_missing_or_foreign_parents():
    V = np.zeros((3, 3))
    with pytest.raises(sd.SubdivisionError, match="no parents"):
        sd.parent_mean(V, [()])
    with pytest.raises(sd.SubdivisionError, match="outside"):
        sd.parent_mean(V, [(0, 3)])


def test_weight_mean_of_normalised_parents_is_normalised_and_unions_the_groups():
    a = {"Hand": 0.75, "Index": 0.25}
    b = {"Hand": 0.5, "Middle": 0.5}
    w = sd.normalised_weight_mean([a, b])
    assert w == pytest.approx({"Hand": 0.625, "Index": 0.125, "Middle": 0.25})
    assert sum(w.values()) == pytest.approx(1.0)


def test_weight_mean_normalises_when_a_parent_did_not_sum_to_one():
    a = {"Hand": 0.5}                       # sums to 0.5
    b = {"Hand": 1.0}
    w = sd.normalised_weight_mean([a, b])
    assert w == {"Hand": 1.0}               # mean 0.75, normalised to 1
    assert sd.normalised_weight_mean([{}, {}]) == {}
    assert sd.normalised_weight_mean([{"Hand": 0.0}]) == {}
    with pytest.raises(sd.SubdivisionError):
        sd.normalised_weight_mean([])


def test_uv_centroid_of_a_child_lies_inside_its_parent_triangle_and_not_a_foreign_one():
    parent = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]
    m01, m02, m12 = (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)
    corner = [parent[0], m01, m02]
    centre = [m01, m12, m02]
    assert sd.centroid_inside_parent(corner, parent)
    assert sd.centroid_inside_parent(centre, parent)
    other = [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0)]
    assert not sd.centroid_inside_parent(corner, other)
    # a child drawn from a neighbouring face is outside by a margin the test sees
    shifted = [(u + 0.6, v + 0.6) for u, v in corner]
    assert not sd.centroid_inside_parent(shifted, parent)


def test_point_on_an_edge_counts_inside_only_within_the_stated_tolerance():
    square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    assert sd.point_in_polygon((0.5, 0.5), square)
    assert not sd.point_in_polygon((1.5, 0.5), square)
    # on the top edge: the even-odd rule alone is a coin toss; the tolerance decides
    assert sd.point_in_polygon((0.5, 1.0), square, tol=1e-9)
    assert sd.point_in_polygon((0.5, 1.0 + 5e-10), square, tol=1e-9)
    assert not sd.point_in_polygon((0.5, 1.0 + 1e-6), square, tol=1e-9)
    with pytest.raises(sd.SubdivisionError):
        sd.point_in_polygon((0.0, 0.0), [(0.0, 0.0), (1.0, 0.0)])
