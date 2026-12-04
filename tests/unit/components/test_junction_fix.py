"""A rim is orderable exactly when every boundary vertex has degree two.

The fixtures are small grids where the answer can be counted by hand, so
the search is checked against arithmetic rather than against itself.
"""
from __future__ import annotations

import pytest

from factory.components import junctionfix as J


def grid(width, height):
    """A quad grid. Face (col,row) -> the four corner vertex ids."""
    def vid(x, y):
        return y * (width + 1) + x

    return {y * width + x: (vid(x, y), vid(x + 1, y),
                            vid(x + 1, y + 1), vid(x, y + 1))
            for y in range(height) for x in range(width)}


G = grid(4, 4)


def face(x, y, width=4):
    return y * width + x


# --- the boundary -------------------------------------------------------

def test_one_face_removed_leaves_its_own_four_edges():
    edges = J.boundary_edges(G, {face(1, 1)})
    assert len(edges) == 4
    assert all(n == 2 for n in J.vertex_degrees(edges).values())
    assert J.is_orderable(G, {face(1, 1)})


def test_two_faces_sharing_an_edge_leave_six():
    mask = {face(1, 1), face(2, 1)}
    edges = J.boundary_edges(G, mask)
    assert len(edges) == 6
    assert J.is_orderable(G, mask)


def test_an_interior_edge_does_not_survive_the_removal():
    shared = frozenset((G[face(1, 1)][1], G[face(1, 1)][2]))
    assert shared not in J.boundary_edges(G, {face(1, 1), face(2, 1)})


# --- the pinch ----------------------------------------------------------

def test_two_faces_meeting_at_ONE_CORNER_pinch_the_rim():
    """THE REAL SHAPE of the defect: the rim crosses itself at a single
    vertex, every loop walk terminates early, and 'open loop' is the
    symptom rather than the fault."""
    mask = {face(1, 1), face(2, 2)}
    found = J.junctions(G, mask)
    assert len(found) == 1
    assert not J.is_orderable(G, mask)


def test_the_pinch_vertex_is_the_shared_corner():
    corner = set(G[face(1, 1)]) & set(G[face(2, 2)])
    assert J.junctions(G, {face(1, 1), face(2, 2)}) == sorted(corner)


def test_a_clean_mask_reports_no_junctions_and_no_loose_ends():
    mask = {face(1, 1), face(2, 1)}
    assert J.junctions(G, mask) == []
    assert J.loose_ends(G, mask) == []


# --- the smallest fix ---------------------------------------------------

def test_the_fix_is_one_face_and_it_is_the_one_that_bridges():
    mask = {face(1, 1), face(2, 2)}
    result = J.smallest_fix(G, mask, neighbourhood=list(G))
    assert result is not None
    assert result["size"] == 1
    assert J.is_orderable(G, mask | set(result["added"]))


def test_it_prefers_one_face_over_two():
    mask = {face(1, 1), face(2, 2)}
    result = J.smallest_fix(G, mask, neighbourhood=list(G))
    assert len(result["added"]) == 1


def test_it_is_deterministic():
    mask = {face(1, 1), face(2, 2)}
    first = J.smallest_fix(G, mask, neighbourhood=list(G))
    second = J.smallest_fix(G, mask, neighbourhood=list(reversed(list(G))))
    assert first["added"] == second["added"]


def test_an_already_orderable_rim_needs_nothing():
    result = J.smallest_fix(G, {face(1, 1)}, neighbourhood=list(G))
    assert result["added"] == [] and result["size"] == 0


# --- the refusal --------------------------------------------------------

def test_it_returns_NOTHING_when_the_neighbourhood_cannot_fix_it():
    """THE REFUSAL. Consuming healthy surface to satisfy a boundary rule
    would be repairing the measurement instead of the geometry."""
    mask = {face(1, 1), face(2, 2)}
    barren = [face(0, 0)]
    assert J.smallest_fix(G, mask, neighbourhood=barren) is None


def test_it_will_not_search_past_its_limit():
    mask = {face(0, 0), face(1, 1), face(2, 2), face(3, 3)}
    assert not J.is_orderable(G, mask)
    assert J.smallest_fix(G, mask, neighbourhood=list(G),
                          max_added=1) is None


def test_the_falsifier_a_permissive_search_would_fail():
    """Without this, `smallest_fix` returning anything at all would pass
    the tests above. The fix must actually make the rim orderable."""
    mask = {face(1, 1), face(2, 2)}
    result = J.smallest_fix(G, mask, neighbourhood=list(G))
    assert J.junctions(G, mask | set(result["added"])) == []
    assert J.loose_ends(G, mask | set(result["added"])) == []


# --- the record ---------------------------------------------------------

def test_describe_says_why_each_face_is_required():
    mask = {face(1, 1), face(2, 2)}
    result = J.smallest_fix(G, mask, neighbourhood=list(G))
    record = J.describe(G, mask, result["added"],
                        junction_vertices=J.junctions(G, mask))
    assert record["orderable_after"] is True
    assert record["junctions_before"] and record["junctions_after"] == []
    assert record["moves_vertices"] is False
    assert record["changes_uvs_materials_or_normals"] is False
    for row in record["added_faces"]:
        assert row["why"]


def test_describe_records_no_face_removals():
    """v2 ADDS to v1. Nothing frozen is taken back out silently."""
    mask = {face(1, 1), face(2, 2)}
    result = J.smallest_fix(G, mask, neighbourhood=list(G))
    record = J.describe(G, mask, result["added"],
                        junction_vertices=J.junctions(G, mask))
    assert record["removed_faces"] == []


def test_incident_faces_can_be_restricted_to_a_neighbourhood():
    corner = J.junctions(G, {face(1, 1), face(2, 2)})[0]
    everywhere = J.incident_faces(G, corner)
    narrowed = J.incident_faces(G, corner, within=[face(1, 1), face(2, 2)])
    assert set(narrowed) < set(everywhere)
