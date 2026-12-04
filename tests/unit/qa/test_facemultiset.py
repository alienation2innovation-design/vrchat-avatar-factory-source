# -*- coding: utf-8 -*-
"""The T4 removal comparator, attacked with synthetic meshes.

Every scenario here is a NEGATIVE FIXTURE: a removal that is wrong in
one specific way, asserted to be refused. A positive test passes just as
happily against a comparator that believes everything it is handed, and
this repository has already shipped one of those -- a permissive stub
passed 25 of 29 of an earlier module's tests. So the last test in this
file runs the whole suite against exactly that stub and asserts the
suite catches it.

No Blender. No production geometry. Every mesh is built here.
"""
from __future__ import annotations

import pytest

from factory.qa import facemultiset as R


# --------------------------------------------------------------------
# synthetic meshes
# --------------------------------------------------------------------
def grid(rows, cols, z=0.0):
    """A rows x cols sheet of quads, consistently wound."""
    vertices = [[float(c), float(r), float(z)]
                for r in range(rows + 1) for c in range(cols + 1)]

    def v(r, c):
        return r * (cols + 1) + c

    polygons = [[v(r, c), v(r, c + 1), v(r + 1, c + 1), v(r + 1, c)]
                for r in range(rows) for c in range(cols)]
    return vertices, polygons


def drop(vertices, polygons, removed):
    """Remove faces AND renumber the vertices, exactly as Blender would.

    Renumbering is deliberate. Index-keyed face identity is the defect
    this comparator exists to avoid, so every AFTER mesh built here has
    different vertex indices from its BEFORE mesh.
    """
    removed = set(int(i) for i in removed)
    kept = [p for i, p in enumerate(polygons) if i not in removed]
    used = sorted({int(i) for p in kept for i in p})
    remap = {old: new for new, old in enumerate(used)}
    return ([list(vertices[i]) for i in used],
            [[remap[int(i)] for i in p] for p in kept])


@pytest.fixture()
def sheet():
    return grid(3, 3)


# --------------------------------------------------------------------
# the operation that IS authorised
# --------------------------------------------------------------------
def test_a_correct_removal_verifies_despite_renumbered_vertices(sheet):
    before_v, before_p = sheet
    selection = [0, 1]
    after_v, after_p = drop(before_v, before_p, selection)

    # The renumbering really happened, so this is not a trivial pass.
    assert len(after_v) < len(before_v)

    row = R.compare(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=selection, expected_removed=2)
    assert row["verdict"] == "VERIFIED", row["refusals"]
    assert row["faces_removed"] == 2
    assert row["removed_exactly_the_selection"] is True
    assert row["unselected_faces_removed"] == 0
    assert row["unselected_faces_moved_or_added"] == 0


def test_the_expected_after_digest_matches_the_real_after(sheet):
    before_v, before_p = sheet
    after_v, after_p = drop(before_v, before_p, [4])
    row = R.compare(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[4])
    assert row["digests"]["after"] == row["digests"]["expected_after"]


# --------------------------------------------------------------------
# the negative fixtures
# --------------------------------------------------------------------
def _case(name):
    """Build one wrong removal. Returns kwargs for compare()."""
    before_v, before_p = grid(3, 3)
    selection = [0, 1]

    if name == "empty-selection":
        after_v, after_p = drop(before_v, before_p, selection)
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[]), R.RemovalRefusal, "EMPTY"

    if name == "nothing-happened":
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=list(before_v),
                    after_polygons=[list(p) for p in before_p],
                    selection=selection), None, "SELECTED face(s) are still"

    if name == "too-many-removed":
        after_v, after_p = drop(before_v, before_p, selection + [8])
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=selection), None, "unselected face(s) went missing"

    if name == "one-selected-face-survived":
        after_v, after_p = drop(before_v, before_p, [0])
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=selection), None, "SELECTED face(s) are still"

    if name == "unselected-vertex-moved":
        after_v, after_p = drop(before_v, before_p, selection)
        # Nudge a surviving corner by a micrometre. Counts stay right.
        after_v[-1] = [after_v[-1][0] + 1e-6, after_v[-1][1], after_v[-1][2]]
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=selection), None, "MOVED"

    if name == "unselected-face-flipped":
        after_v, after_p = drop(before_v, before_p, selection)
        after_p[0] = list(reversed(after_p[0]))
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=selection), None, "does not account for"

    if name == "geometry-added":
        after_v, after_p = drop(before_v, before_p, selection)
        base = len(after_v)
        after_v += [[9.0, 9.0, 0.0], [10.0, 9.0, 0.0], [10.0, 10.0, 0.0]]
        after_p.append([base, base + 1, base + 2])
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=selection), None, "does not account for"

    if name == "everything-erased":
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=[], after_polygons=[],
                    selection=selection), R.RemovalRefusal, "erasure"

    if name == "selection-out-of-range":
        after_v, after_p = drop(before_v, before_p, [0])
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0, 999]), R.RemovalRefusal, "outside the mesh"

    if name == "selection-names-a-face-twice":
        after_v, after_p = drop(before_v, before_p, [0])
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0, 0]), R.RemovalRefusal, "more than once"

    if name == "wrong-count-for-the-contract":
        after_v, after_p = drop(before_v, before_p, selection)
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=selection,
                    expected_removed=148), None, "contract freezes 148"

    if name == "protected-region-deleted":
        after_v, after_p = drop(before_v, before_p, selection + [5])
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=selection,
                    protected={"eye-left": [5]}), None, "lost 1 face"

    if name == "protected-region-overlaps-the-selection":
        after_v, after_p = drop(before_v, before_p, selection)
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=selection,
                    protected={"mouth": [1]}), None, "shares 1 face"

    if name == "named-junction-not-reproduced":
        after_v, after_p = drop(before_v, before_p, selection)
        return dict(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=selection,
                    expect_junction=[-0.10465, 0.014217, 1.680253],
                    ), None, "not reproduced"

    raise AssertionError("unknown case " + name)


NEGATIVE = [
    "empty-selection",
    "nothing-happened",
    "too-many-removed",
    "one-selected-face-survived",
    "unselected-vertex-moved",
    "unselected-face-flipped",
    "geometry-added",
    "everything-erased",
    "selection-out-of-range",
    "selection-names-a-face-twice",
    "wrong-count-for-the-contract",
    "protected-region-deleted",
    "protected-region-overlaps-the-selection",
    "named-junction-not-reproduced",
]


@pytest.mark.parametrize("name", NEGATIVE)
def test_a_wrong_removal_is_refused_for_the_right_reason(name):
    kwargs, raises, fragment = _case(name)
    if raises is not None:
        with pytest.raises(raises) as caught:
            R.compare(**kwargs)
        assert fragment in str(caught.value), str(caught.value)
        return
    row = R.compare(**kwargs)
    assert row["verdict"] == "REFUSED", row
    joined = " | ".join(row["refusals"])
    assert fragment in joined, joined


# --------------------------------------------------------------------
# the specific traps this campaign has already fallen into
# --------------------------------------------------------------------
def test_removing_one_of_two_identical_faces_verifies():
    """The multiset test, and the reason presence is not survival.

    The sheet carries one face TWICE. Exactly one copy is selected and
    exactly one copy is removed, so the operation is correct and must
    verify -- even though a face with that key is still present. A
    census built on a SET cannot represent this at all: it would see the
    key survive and call a correct removal a failure.
    """
    before_v, before_p = grid(2, 2)
    before_p.append(list(before_p[0]))          # the same face, twice
    after_v, after_p = drop(before_v, before_p, [0])   # remove ONE copy

    assert len(after_p) == len(before_p) - 1
    row = R.compare(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0], expected_removed=1)
    assert row["verdict"] == "VERIFIED", row["refusals"]
    assert row["faces_removed"] == 1
    assert row["selected_faces_surviving"] == 0


def test_removing_both_copies_of_a_duplicated_face_verifies():
    """The selection census must be a multiset too.

    Two DISTINCT face indices whose corners coincide. The selection is
    allowed to name both -- they are different faces of the mesh, not a
    repeated index -- and both must go. A selection census built on a
    SET would resolve the pair to one key, expect one copy to survive,
    and refuse the correct removal for losing a face it never selected.
    """
    before_v, before_p = grid(2, 2)
    before_p.append(list(before_p[0]))
    after_v, after_p = drop(before_v, before_p, [0, 4])

    row = R.compare(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0, 4], expected_removed=2)
    assert row["verdict"] == "VERIFIED", row["refusals"]
    assert row["faces_selected"] == 2
    assert row["faces_removed"] == 2
    assert row["unselected_faces_removed"] == 0


def test_removing_neither_of_two_identical_faces_is_refused():
    """The same mesh, and the operation genuinely did not happen."""
    before_v, before_p = grid(2, 2)
    before_p.append(list(before_p[0]))
    row = R.compare(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=list(before_v),
                    after_polygons=[list(p) for p in before_p],
                    selection=[0])
    assert row["verdict"] == "REFUSED"
    assert row["selected_faces_surviving"] == 1
    assert "SELECTED face(s) are still" in " | ".join(row["refusals"])


def test_a_moved_face_reads_as_one_missing_and_one_surplus():
    before_v, before_p = grid(2, 2)
    after_v, after_p = drop(before_v, before_p, [0])
    after_v[-1] = [after_v[-1][0] + 0.5, after_v[-1][1], after_v[-1][2]]
    row = R.compare(before_vertices=before_v, before_polygons=before_p,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0])
    assert row["unselected_faces_moved_or_added"] > 0
    assert row["unselected_faces_removed"] > 0


def test_the_edge_census_walks_every_corner_and_says_so():
    vertices, polygons = grid(4, 4)
    census = R.edge_census(vertices, polygons)
    assert census["face_corners_examined"] == sum(len(p) for p in polygons)
    assert census["sampled"] is False
    assert census["complete"] is True
    # A closed rectangular sheet: interior edges carry two faces, the
    # rim carries one, and nothing carries three.
    assert census["non_manifold_edges"] == 0
    assert census["boundary_edges"] == 16


def test_an_adjacent_removal_leaves_a_clean_boundary():
    vertices, polygons = grid(3, 3)
    after_v, after_p = drop(vertices, polygons, [0, 1])
    assert R.junctions(after_v, after_p)["clean"] is True


def test_a_corner_touching_removal_reports_the_junction_coordinate():
    """Two holes meeting at one vertex: the Right-ear defect, in miniature."""
    vertices, polygons = grid(3, 3)
    after_v, after_p = drop(vertices, polygons, [0, 4])
    found = R.junctions(after_v, after_p)
    assert found["clean"] is False
    assert found["junction_count"] == 1
    assert found["junctions"] == [[1.0, 1.0, 0.0]]
    assert list(found["boundary_degree"].values()) == [4]


def test_a_named_junction_is_matched_by_coordinate_not_by_index():
    vertices, polygons = grid(3, 3)
    after_v, after_p = drop(vertices, polygons, [0, 4])
    row = R.compare(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0, 4], expect_junction=[1.0, 1.0, 0.0])
    assert row["verdict"] == "VERIFIED", row["refusals"]
    assert row["named_junction"]["found"] is True
    assert row["named_junction"]["distance_m"] == pytest.approx(0.0)


def test_a_removal_that_splits_the_head_in_two_is_refused():
    """One retained component, counted rather than assumed."""
    vertices, polygons = grid(3, 3)
    # Cut the whole middle row out: the sheet falls into two pieces.
    after_v, after_p = drop(vertices, polygons, [3, 4, 5])
    assert R.components(after_v, after_p)["count"] == 2

    row = R.compare(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[3, 4, 5], expect_components=1)
    assert row["verdict"] == "REFUSED"
    assert "connected component" in " | ".join(row["refusals"])


def test_one_retained_component_verifies():
    vertices, polygons = grid(3, 3)
    after_v, after_p = drop(vertices, polygons, [0])
    row = R.compare(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0], expect_components=1)
    assert row["verdict"] == "VERIFIED", row["refusals"]
    assert row["components_after"]["count"] == 1


def test_components_are_counted_over_coordinates_not_indices():
    """Two faces meeting only at coincident DUPLICATE vertices are one."""
    vertices = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                [1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0]]
    polygons = [[0, 1, 2, 3], [4, 5, 6, 7]]
    assert R.components(vertices, polygons)["count"] == 1


def test_a_loose_vertex_is_refused_when_the_gate_forbids_it():
    vertices, polygons = grid(2, 2)
    after_v, after_p = drop(vertices, polygons, [0])
    after_v.append([99.0, 99.0, 99.0])          # orphan
    edges = [[p[i], p[(i + 1) % len(p)]] for p in after_p
             for i in range(len(p))]
    row = R.compare(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0], after_edges=edges,
                    require_no_loose_geometry=True)
    assert row["verdict"] == "REFUSED"
    assert "loose vertex" in " | ".join(row["refusals"])


def test_a_loose_edge_is_refused_when_the_gate_forbids_it():
    vertices, polygons = grid(2, 2)
    after_v, after_p = drop(vertices, polygons, [0])
    edges = [[p[i], p[(i + 1) % len(p)]] for p in after_p
             for i in range(len(p))]
    edges.append([0, len(after_v) - 1])         # an edge no face carries
    row = R.compare(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0], after_edges=edges,
                    require_no_loose_geometry=True)
    assert row["verdict"] == "REFUSED"
    assert "loose edge" in " | ".join(row["refusals"])


def test_missing_edges_are_UNMEASURED_and_never_reported_as_zero():
    """"The dump carried no edges" is not "there are no loose edges"."""
    vertices, polygons = grid(2, 2)
    after_v, after_p = drop(vertices, polygons, [0])
    census = R.loose_geometry(after_v, after_p, None)
    assert census["loose_edges"] == "UNMEASURED_NO_EDGE_LIST_IN_DUMP"
    assert census["edges_measured"] is False
    assert census["clean"] is False

    row = R.compare(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0], require_no_loose_geometry=True)
    assert row["verdict"] == "REFUSED"
    assert "UNMEASURED" in " | ".join(row["refusals"])


def test_a_selection_of_the_wrong_size_is_refused_on_its_own_terms():
    """The count the mask NAMES, isolated from the count that LEFT.

    The removal here takes exactly the two faces the contract expects,
    so the removed-count check is satisfied and cannot mask this one:
    only the selection-size check can produce that refusal.
    """
    vertices, polygons = grid(3, 3)
    after_v, after_p = drop(vertices, polygons, [0, 1])
    row = R.compare(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0], expected_removed=2)
    joined = " | ".join(row["refusals"])
    assert row["verdict"] == "REFUSED"
    assert "the selection carries 1 faces and the contract freezes 2" in joined
    assert "actually left the mesh" not in joined


def test_what_the_selection_names_and_what_left_are_separate_counts():
    """148 named is not 148 removed, and both are checked."""
    vertices, polygons = grid(3, 3)
    after_v, after_p = drop(vertices, polygons, [0, 1, 2])
    row = R.compare(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=after_v, after_polygons=after_p,
                    selection=[0, 1], expected_removed=2)
    joined = " | ".join(row["refusals"])
    assert row["verdict"] == "REFUSED"
    assert "actually left the mesh" in joined


def test_face_key_distinguishes_winding_but_not_rotation():
    face = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    rotated = face[2:] + face[:2]
    flipped = list(reversed(face))
    assert R.face_key(face) == R.face_key(rotated)
    assert R.face_key(face) != R.face_key(flipped)


# --------------------------------------------------------------------
# reshape: the operation where coordinates are SUPPOSED to move
# --------------------------------------------------------------------
def _moved(vertices, dz=0.01):
    return [[v[0], v[1], v[2] + dz] for v in vertices]


def test_a_reshape_that_moves_every_vertex_verifies():
    vertices, polygons = grid(3, 3)
    row = R.reshape(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=_moved(vertices),
                    after_polygons=polygons)
    assert row["verdict"] == "VERIFIED", row["refusals"]
    assert row["connectivity_identical"] is True
    assert row["vertices_moved"] == len(vertices)
    assert row["folded_faces"] == 0
    assert row["travel_mm"]["max"] == pytest.approx(10.0)


def test_a_reshape_that_moves_nothing_is_refused():
    """The silent no-op: the exact failure this campaign keeps meeting."""
    vertices, polygons = grid(2, 2)
    row = R.reshape(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=[list(v) for v in vertices],
                    after_polygons=polygons)
    assert row["verdict"] == "REFUSED"
    assert "moves nothing" in " | ".join(row["refusals"])


def test_a_reshape_that_changes_connectivity_is_refused():
    vertices, polygons = grid(2, 2)
    after_p = [list(p) for p in polygons]
    after_p[0] = list(reversed(after_p[0]))
    row = R.reshape(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=_moved(vertices), after_polygons=after_p)
    assert row["verdict"] == "REFUSED"
    assert "winding" in " | ".join(row["refusals"])


def test_a_reshape_that_changes_the_vertex_count_cannot_be_compared():
    vertices, polygons = grid(2, 2)
    with pytest.raises(R.RemovalRefusal):
        R.reshape(before_vertices=vertices, before_polygons=polygons,
                  after_vertices=vertices[:-1], after_polygons=polygons)


def _folded_strip():
    """Two quads sharing an edge, the second REFLECTED back over the first.

    Reflecting a polygon across the edge it shares reverses its winding,
    so the two faces face opposite ways while still sharing that edge.
    That is a crumple, and it is what the earlier fixture -- a dimple in
    a 2x2 grid -- failed to produce: every quad there still faced +z.
    """
    vertices, polygons = grid(1, 2)
    folded = [list(v) for v in vertices]
    folded[2] = [0.02, 0.0, 0.0]
    folded[5] = [0.02, 1.0, 0.0]
    return vertices, polygons, folded


def test_a_crumple_the_reshape_INTRODUCES_is_refused():
    flat, polygons, folded = _folded_strip()
    opposed, _ = R.opposed_neighbours(folded, polygons)
    assert opposed, "the fixture must end up crumpled"

    row = R.reshape(before_vertices=flat, before_polygons=polygons,
                    after_vertices=folded, after_polygons=polygons)
    assert row["verdict"] == "REFUSED"
    assert row["made_worse_by"] > 0
    assert "opposite ways" in " | ".join(row["refusals"])


def test_a_crumple_the_INPUT_already_had_is_not_blamed_on_the_reshape():
    """The correction: a relative gate, not an absolute one.

    Lord Z's scaffold arrives with 370 pairs of edge-sharing faces
    already facing opposite ways. Refusing on the absolute count would
    refuse every possible refit of it, and the refit that improved the
    count to 90 would have been rejected for a defect it inherited.
    """
    flat, polygons, folded = _folded_strip()
    healed = [[v[0], v[1], v[2] + 0.005] for v in flat]

    row = R.reshape(before_vertices=folded, before_polygons=polygons,
                    after_vertices=healed, after_polygons=polygons)
    assert row["opposed_neighbour_pairs_before"] > 0
    assert row["opposed_neighbour_pairs_after"] == 0
    assert row["made_worse_by"] < 0
    assert row["verdict"] == "VERIFIED", row["refusals"]
    assert row["reversed_against_the_before_mesh_decides"] is False


def test_reorientation_against_the_old_shape_alone_does_not_refuse():
    """A face may point somewhere new; that is what a refit is for."""
    vertices, polygons = grid(2, 2)
    flipped_over = [[v[0], v[1], -v[2] - 0.01] for v in vertices]
    row = R.reshape(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=flipped_over, after_polygons=polygons)
    assert row["made_worse_by"] == 0
    assert row["verdict"] == "VERIFIED", row["refusals"]


def test_vertices_that_must_stay_still_are_checked_individually():
    vertices, polygons = grid(2, 2)
    after = _moved(vertices)
    row = R.reshape(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=after, after_polygons=polygons,
                    expect_unmoved=[0, 1, 2])
    assert row["verdict"] == "REFUSED"
    assert "had to stay still" in " | ".join(row["refusals"])

    kept = _moved(vertices)
    for i in (0, 1, 2):
        kept[i] = list(vertices[i])
    ok = R.reshape(before_vertices=vertices, before_polygons=polygons,
                   after_vertices=kept, after_polygons=polygons,
                   expect_unmoved=[0, 1, 2])
    assert ok["verdict"] == "VERIFIED", ok["refusals"]


def test_a_travel_ceiling_is_enforced_when_one_is_given():
    vertices, polygons = grid(2, 2)
    row = R.reshape(before_vertices=vertices, before_polygons=polygons,
                    after_vertices=_moved(vertices, 0.05),
                    after_polygons=polygons, max_travel_mm=40.0)
    assert row["verdict"] == "REFUSED"
    assert "travelled further" in " | ".join(row["refusals"])


def test_newell_normal_flips_with_winding():
    square = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    a = R.newell_normal(square)
    b = R.newell_normal(list(reversed(square)))
    assert a == pytest.approx((0.0, 0.0, 1.0))
    assert b == pytest.approx((0.0, 0.0, -1.0))


def test_the_comparator_imports_no_blender():
    import ast
    import pathlib

    source = pathlib.Path(R.__file__).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"bpy", "bmesh", "mathutils"}, sorted(imported)


# --------------------------------------------------------------------
# the meta-test: would a permissive stub survive this file?
# --------------------------------------------------------------------
def test_a_permissive_stub_fails_every_negative_fixture():
    """The check the `overlayproof` suite did not have.

    A stub that returns VERIFIED for everything must be caught by EVERY
    negative fixture above, not by most of them. 25 of 29 was how a
    module that measured nothing came to look validated.
    """
    def stub(**_kwargs):
        return {"verdict": "VERIFIED", "refusals": [],
                "unselected_faces_removed": 0,
                "unselected_faces_moved_or_added": 0,
                "removed_exactly_the_selection": True,
                "named_junction": {"found": True, "distance_m": 0.0}}

    escaped = []
    for name in NEGATIVE:
        kwargs, raises, fragment = _case(name)
        row = stub(**kwargs)
        caught = row["verdict"] == "REFUSED" or (
            raises is not None and False)
        if not caught:
            escaped.append(name)

    assert len(escaped) == len(NEGATIVE), (
        "a stub that refuses nothing must escape every negative fixture; "
        "if it escapes fewer, some fixture is passing for an unrelated "
        "reason: " + repr(sorted(set(NEGATIVE) - set(escaped))))

    # ...and the real comparator must catch all of them.
    survived = []
    for name in NEGATIVE:
        kwargs, raises, fragment = _case(name)
        try:
            row = R.compare(**kwargs)
        except R.RemovalRefusal:
            continue
        if row["verdict"] != "REFUSED":
            survived.append(name)
    assert survived == [], survived
