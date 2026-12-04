# -*- coding: utf-8 -*-
"""The mask-v2 repair, on synthetic meshes. No Blender, no production data.

The interesting cases are the ones where the repair must REFUSE: when
the only arithmetic that works would take a protected face, when nothing
small enough exists, and when there is no defect to repair at all.
"""
from __future__ import annotations

import pytest

from factory.components import earmaskv2 as M


def grid(rows, cols):
    vertices = [[float(c), float(r), 0.0]
                for r in range(rows + 1) for c in range(cols + 1)]

    def v(r, c):
        return r * (cols + 1) + c

    polygons = [[v(r, c), v(r, c + 1), v(r + 1, c + 1), v(r + 1, c)]
                for r in range(rows) for c in range(cols)]
    return vertices, polygons


def test_two_holes_meeting_at_a_point_are_found_as_one_junction():
    vertices, polygons = grid(3, 3)
    points = M.junction_points(vertices, polygons, {0, 4})
    assert points == [(1.0, 1.0, 0.0)]


def test_a_clean_removal_has_no_junction_to_repair():
    vertices, polygons = grid(3, 3)
    assert M.junction_points(vertices, polygons, {0, 1}) == []
    with pytest.raises(M.MaskRefusal) as caught:
        M.repair(vertices, polygons, {0, 1}, {})
    assert "already clean" in str(caught.value)


def test_the_incident_fan_is_complete_and_ordered():
    vertices, polygons = grid(3, 3)
    fan = M.incident_fan(vertices, polygons, (1.0, 1.0, 0.0))
    assert sorted(fan["faces"]) == [0, 1, 3, 4]
    assert len(fan["ordered"]) == 1
    chain = fan["ordered"][0]
    assert sorted(chain) == [0, 1, 3, 4]
    # consecutive faces in the order really do share an incident edge
    for a, b in zip(chain, chain[1:]):
        assert b in fan["adjacency"][a]


def test_the_repair_fixes_the_junction_with_one_face():
    vertices, polygons = grid(3, 3)
    best = M.repair(vertices, polygons, {0, 4}, {})
    assert best["faces_changed"] == 1
    assert best["result"]["junctions"] == 0
    assert best["result"]["components"] == 1
    assert best["result"]["all_boundaries_closed"] is True


def test_a_protected_face_may_never_be_added_to_the_mask():
    """The constraint that outranks every preference.

    Both unmasked faces in the fan are protected, so the only admissible
    repairs are removals -- which is exactly the situation at Lord Z's
    Right ear, where 531 and 628 are both ear-blade-right.
    """
    vertices, polygons = grid(3, 3)
    protected = {1: "blade", 3: "blade"}
    best = M.repair(vertices, polygons, {0, 4}, protected)
    kinds = {kind for kind, _ in best["changes"]}
    assert kinds == {"remove"}
    for _, face in best["changes"]:
        assert face not in protected


def test_every_admissible_candidate_is_a_removal_when_all_adds_protected():
    vertices, polygons = grid(3, 3)
    best = M.repair(vertices, polygons, {0, 4}, {1: "blade", 3: "blade"})
    considered = [best["changes"]] + [r["changes"] for r in best["rejected"]]
    assert all(k == "remove" for row in considered for k, _ in row)
    assert len(considered) == 2                # remove 0, or remove 4


def test_the_repair_refuses_rather_than_widening_without_limit():
    vertices, polygons = grid(3, 3)
    with pytest.raises(M.MaskRefusal) as caught:
        M.repair(vertices, polygons, {0, 4},
                 {1: "blade", 3: "blade", 0: "x", 4: "x"}, max_faces=0)
    assert "REFUSE" in str(caught.value).upper() or \
        "no membership change" in str(caught.value)


def test_ranking_is_fewest_faces_then_least_area_then_lowest_index():
    """Two equal-size repairs are separated by measured area."""
    # Same topology, uneven spacing: face 0 covers 1x1 and face 4 covers
    # 2x2, so the two equal-size repairs differ only by measured area.
    xs = [0.0, 1.0, 3.0, 4.0]
    vertices, polygons = grid(3, 3)
    vertices = [[xs[i % 4], xs[i // 4], 0.0] for i in range(len(vertices))]
    assert M.face_area_mm2(vertices, polygons, 0) < \
        M.face_area_mm2(vertices, polygons, 4)

    best = M.repair(vertices, polygons, {0, 4}, {1: "blade", 3: "blade"})
    chosen = best["changes"][0][1]
    other = best["rejected"][0]["changes"][0][1]
    assert best["area_mm2"] <= best["rejected"][0]["area_mm2"]
    assert chosen == 0 and other == 4


def test_boundary_loops_reports_closed_loops_and_open_chains():
    vertices, polygons = grid(3, 3)
    whole = M.boundary_loops(vertices, polygons)
    assert whole["closed_loops"] == 1
    assert whole["open_chains"] == 0
    assert whole["all_closed"] is True

    holed = [p for i, p in enumerate(polygons) if i != 4]
    two = M.boundary_loops(vertices, holed)
    assert two["closed_loops"] == 2
    assert two["all_closed"] is True


def test_closed_loops_are_implied_by_clean_boundary_degrees():
    """Why `all_closed` cannot be made to fail on its own.

    A boundary vertex of degree two has exactly one way in and one way
    out, so a boundary with no junction is a set of cycles. The
    `all_closed` term in `evaluate` is therefore redundant, and mutation
    testing shows removing it changes no verdict. This test records that
    implication rather than leaving a survivor unexplained: an OPEN
    chain requires a degree-one vertex, which is already a junction.
    """
    vertices, polygons = grid(3, 3)
    for selection in ({0, 1}, {0, 4}, {4}, {0, 2, 6, 8}, set()):
        kept = [p for i, p in enumerate(polygons) if i not in selection]
        degrees = M.boundary_degrees(vertices, kept)
        loops = M.boundary_loops(vertices, kept)
        all_two = all(d == M.CLEAN_BOUNDARY_DEGREE
                      for d in degrees.values())
        if all_two:
            assert loops["all_closed"] is True, selection
        if not loops["all_closed"]:
            assert not all_two, selection


def test_a_repair_that_splits_the_mesh_is_not_clean():
    """Zero junctions is not enough; the component count is checked too."""
    vertices, polygons = grid(3, 3)
    result = M.evaluate(vertices, polygons, {3, 4, 5})
    assert result["junctions"] == 0
    assert result["components"] == 2
    assert result["clean"] is False


def test_the_digest_formula_is_order_and_winding_sensitive():
    vertices, polygons = grid(2, 2)
    base = M.coordinate_digest(vertices, polygons, [0, 1])
    assert base == M.coordinate_digest(vertices, polygons, [1, 0])
    flipped = [list(reversed(polygons[0]))] + polygons[1:]
    assert M.coordinate_digest(vertices, flipped, [0, 1]) != base


def test_face_area_is_in_square_millimetres():
    vertices, polygons = grid(1, 1)          # one 1 m x 1 m quad
    assert M.face_area_mm2(vertices, polygons, 0) == pytest.approx(1e6)


def test_the_module_imports_no_blender():
    import ast
    import pathlib

    source = pathlib.Path(M.__file__).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"bpy", "bmesh", "mathutils"}, sorted(imported)
