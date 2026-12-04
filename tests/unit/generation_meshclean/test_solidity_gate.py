"""The generation-time gate must not move a single measured number.

Every N1 and N2 figure this wave rests on was taken with
`meshclean`'s primitives. `solidity_gate` is a new SHAPE around those
primitives, not a new measurement, and the first test here is the one
that proves it: the gate's answers are asserted to be the identical
floats the underlying functions return.
"""
from __future__ import annotations

import numpy as np
import pytest

from factory.generation import meshclean as mc

from .conftest import FIXTURE_COMPONENTS, join, unit_box


def test_gate_reproduces_the_primitive_measurements(fixture_verts_faces):
    """The gate reports what `thin_sheet_report` reports. Exactly."""
    verts, faces = fixture_verts_faces
    extent = float((verts.max(axis=0) - verts.min(axis=0)).max())
    direct = mc.thin_sheet_report(
        verts, faces, max_thickness=mc.DEFAULT_WALL_FRACTION * extent)
    gate = mc.solidity_gate(verts=verts, faces=faces)

    assert gate["thin_area_fraction"] == direct["thin_area_fraction"]
    assert gate["thin_area"] == direct["thin_area"]
    assert gate["median_thickness"] == direct["median_thickness"]
    assert gate["min_thickness"] == direct["min_thickness"]
    assert gate["mean_wall_from_volume"] == \
        direct["mean_wall_from_volume"]
    assert gate["signed_volume"] == direct["signed_volume"]
    assert gate["total_area"] == direct["total_area"]


def test_gate_from_a_path_matches_the_gate_from_arrays(
        fixture_path, fixture_verts_faces):
    verts, faces = fixture_verts_faces
    from_path = mc.solidity_gate(fixture_path)
    from_arrays = mc.solidity_gate(verts=verts, faces=faces)
    for key in ("mean_wall_from_volume", "thin_area_fraction",
                "signed_volume", "total_area", "degenerate_faces",
                "boundary_edges", "non_manifold_edges"):
        assert from_path[key] == from_arrays[key], key
    assert from_path["source_sha256"] is not None
    assert from_arrays["source_sha256"] is None


def test_without_thickness_nothing_searches_and_nothing_is_zero(
        fixture_verts_faces):
    """`None` with a reason, never a convenient 0.0."""
    verts, faces = fixture_verts_faces
    gate = mc.solidity_gate(verts=verts, faces=faces,
                            measure_thickness=False)
    assert gate["neighbour_search_ran"] is False
    for key in mc.NEIGHBOUR_SEARCH_MEASURES:
        assert gate[key] is None, key
    assert "thickness_not_measured_because" in gate
    # ...while every free measure is still present and real.
    assert gate["mean_wall_from_volume"] > 0
    assert gate["total_area"] > 0
    assert gate["connectivity"]["VERTEX_CONNECTIVITY"]["count"] == \
        FIXTURE_COMPONENTS


def test_agreement_is_unknown_when_one_estimate_is_missing(
        fixture_verts_faces):
    verts, faces = fixture_verts_faces
    gate = mc.solidity_gate(verts=verts, faces=faces,
                            measure_thickness=False)
    assert gate["agreement"]["verdict"] == "UNKNOWN"
    assert gate["agreement"]["ratio"] is None


def test_a_mostly_solid_mesh_reports_the_two_estimates_as_NOT_COMPARABLE():
    """The N1-B case. `median_thickness` is a CONDITIONAL median over
    the faces that found a partner inside the search radius, so it
    cannot exceed that radius. On a solid only the thin patches
    qualify, the ratio is large by construction, and calling that
    DISAGREE would read as evidence against the one solid this project
    has ever produced."""
    agreement = mc._gate_agreement(0.0385, 0.00284, 0.1592)
    assert agreement["verdict"] == "NOT_COMPARABLE"
    assert agreement["ratio"] == pytest.approx(13.56, rel=1e-3)
    assert "expected consequence of a mostly SOLID mesh" in \
        agreement["why"]


def test_a_membrane_reports_the_two_estimates_as_AGREE():
    agreement = mc._gate_agreement(0.003197, 0.002880, 0.8985)
    assert agreement["verdict"] == "AGREE"
    assert agreement["ratio"] == pytest.approx(1.110, rel=1e-3)


def test_a_real_disagreement_on_a_membrane_is_still_reported():
    agreement = mc._gate_agreement(0.05, 0.002, 0.99)
    assert agreement["verdict"] == "DISAGREE"
    assert "silently wrong on an open surface" in agreement["why"]


def test_both_component_counts_carry_their_definition(
        fixture_verts_faces):
    """A count quoted without its definition is not a measurement."""
    verts, faces = fixture_verts_faces
    gate = mc.solidity_gate(verts=verts, faces=faces,
                            measure_thickness=False)
    connectivity = gate["connectivity"]
    assert set(connectivity) >= {"VERTEX_CONNECTIVITY",
                                 "MANIFOLD_EDGE_ADJACENCY",
                                 "definitions_differ"}
    for key in ("VERTEX_CONNECTIVITY", "MANIFOLD_EDGE_ADJACENCY"):
        entry = connectivity[key]
        assert isinstance(entry["count"], int)
        assert len(entry["definition"]) > 80
    # Only ONE of them governs the cull, and it is the vertex one.
    assert connectivity["VERTEX_CONNECTIVITY"]["governs_the_cull"]
    assert not connectivity["MANIFOLD_EDGE_ADJACENCY"][
        "governs_the_cull"]


def test_watertight_and_component_count_are_separate_facts(
        fixture_verts_faces):
    """The fixture exists to catch exactly this conflation."""
    verts, faces = fixture_verts_faces
    gate = mc.solidity_gate(verts=verts, faces=faces,
                            measure_thickness=False)
    assert gate["is_watertight"] is True
    assert gate["connectivity"]["VERTEX_CONNECTIVITY"]["count"] == 4
    assert gate["connectivity"]["definitions_differ"] is False


def test_2VA_separates_a_solid_from_a_membrane():
    """The free separator, on two shapes whose answer is arithmetic.

    A unit cube has 2V/A = 1/3 of its side. A plate one hundredth as
    thick has 2V/A ~ its thickness. No neighbour search is involved in
    either, which is the whole point of carrying this number.
    """
    solid = mc.solidity_gate(*(), verts=unit_box((0, 0, 0), (1, 1, 1))[0],
                             faces=unit_box((0, 0, 0), (1, 1, 1))[1],
                             measure_thickness=False)
    plate_verts, plate_faces = unit_box((0, 0, 0), (1, 1, 0.01))
    membrane = mc.solidity_gate(verts=plate_verts, faces=plate_faces,
                                measure_thickness=False)
    assert solid["mean_wall_from_volume"] == pytest.approx(1 / 3)
    assert membrane["mean_wall_from_volume"] == pytest.approx(
        2 * 0.01 / (2 * 1.0 + 4 * 0.01))
    assert (solid["mean_wall_from_volume"]
            / membrane["mean_wall_from_volume"]) > 30


def test_2VA_validity_is_reported_beside_the_number():
    """2V/A on an open surface is not absent, it is WRONG. Say so."""
    verts, faces = unit_box((0, 0, 0), (1, 1, 1))
    open_faces = faces[:-2]           # remove the +z cap
    gate = mc.solidity_gate(verts=verts, faces=open_faces,
                            measure_thickness=False)
    validity = gate["mean_wall_from_volume_validity"]
    assert validity["is_watertight"] is False
    assert validity["boundary_edges"] > 0
    assert "WRONG" in validity["note"]


def test_gate_refuses_a_thin_report_from_another_mesh(
        fixture_verts_faces):
    verts, faces = fixture_verts_faces
    other_verts, other_faces = unit_box((0, 0, 0), (1, 1, 1))
    foreign = mc.thin_sheet_report(other_verts, other_faces,
                                   max_thickness=0.5)
    with pytest.raises(mc.MeshCleanError, match="Refusing to attach"):
        mc.solidity_gate(verts=verts, faces=faces, thin_report=foreign)


def test_a_supplied_thin_report_gives_the_same_answer(
        fixture_verts_faces):
    verts, faces = fixture_verts_faces
    extent = float((verts.max(axis=0) - verts.min(axis=0)).max())
    shared = mc.thin_sheet_report(
        verts, faces, max_thickness=mc.DEFAULT_WALL_FRACTION * extent)
    supplied = mc.solidity_gate(verts=verts, faces=faces,
                                thin_report=shared)
    recomputed = mc.solidity_gate(verts=verts, faces=faces)
    assert supplied["thin_area_fraction"] == \
        recomputed["thin_area_fraction"]
    assert supplied["thin_report_supplied_by_caller"] is True


def test_mm_is_unknown_without_a_resolved_frame(fixture_verts_faces):
    """The fixture measures its own axes; stating contradicting ones is
    refused by the importer, and the gate then reports no mm at all
    rather than inventing a scale."""
    verts, faces = fixture_verts_faces
    gate = mc.solidity_gate(verts=verts, faces=faces,
                            measure_thickness=False,
                            stated_front="-Y", stated_up="+Z")
    assert gate["world_frame"]["resolved"] is False
    assert gate["world_frame"]["refused"]
    assert gate["mean_wall_from_volume_mm"] is None
    assert "UNKNOWN" in gate["mm_are"]


def test_mm_carries_the_scale_assumption_when_a_frame_resolves(
        fixture_verts_faces):
    verts, faces = fixture_verts_faces
    gate = mc.solidity_gate(verts=verts, faces=faces,
                            measure_thickness=False)
    assert gate["world_frame"]["resolved"] is True
    assert gate["mean_wall_from_volume_mm"] == pytest.approx(
        gate["mean_wall_from_volume"]
        * gate["world_frame"]["scale"] * 1000.0)
    assert gate["world_frame"]["scale_basis"]
    assert "ASSUMPTION" in gate["mm_are"]


def test_degenerate_faces_are_counted_not_hidden():
    verts, faces = unit_box((0, 0, 0), (1, 1, 1))
    degenerate = np.array([[0, 0, 1]], dtype=np.int64)
    faces = np.concatenate([faces, degenerate], axis=0)
    gate = mc.solidity_gate(verts=verts, faces=faces,
                            measure_thickness=False)
    assert gate["degenerate_faces"] == 1


def test_gate_refuses_an_empty_mesh():
    verts, _faces = unit_box((0, 0, 0), (1, 1, 1))
    with pytest.raises(mc.MeshCleanError):
        mc.solidity_gate(verts=verts,
                         faces=np.zeros((0, 3), dtype=np.int64))


def test_gate_needs_geometry_from_somewhere():
    with pytest.raises(mc.MeshCleanError, match="either a source path"):
        mc.solidity_gate()


def test_gate_approves_nothing_and_emits_no_aggregate(
        fixture_verts_faces):
    verts, faces = fixture_verts_faces
    gate = mc.solidity_gate(verts=verts, faces=faces)
    assert gate["approves"].startswith("NOTHING")
    assert "not_an_aggregate" in gate["agreement"]
    blob = repr(gate).lower()
    # `champion` on its own is legitimate: the frame's scale basis
    # names the procedural champion's head height, which is the
    # assumption every mm figure inherits. What must not appear is a
    # produced score, ranking or pick.
    for banned in ("similarity_score", "similarity score", "ranking",
                   "champion_pick", "overall_score"):
        assert banned not in blob, banned
    assert "pass" not in {key.lower() for key in gate}


def test_gate_does_not_move_a_vertex(fixture_verts_faces):
    verts, faces = fixture_verts_faces
    before = verts.copy(), faces.copy()
    mc.solidity_gate(verts=verts, faces=faces)
    assert np.array_equal(verts, before[0])
    assert np.array_equal(faces, before[1])


def test_two_disjoint_boxes_are_two_components_under_both_definitions():
    verts, faces = join(unit_box((0, 0, 0), (1, 1, 1)),
                        unit_box((4, 0, 0), (1, 1, 1)))
    gate = mc.solidity_gate(verts=verts, faces=faces,
                            measure_thickness=False)
    assert gate["connectivity"]["VERTEX_CONNECTIVITY"]["count"] == 2
    assert gate["connectivity"][
        "MANIFOLD_EDGE_ADJACENCY"]["count"] == 2
    assert gate["connectivity"]["definitions_differ"] is False
