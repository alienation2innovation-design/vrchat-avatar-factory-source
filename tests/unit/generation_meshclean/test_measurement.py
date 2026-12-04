"""Measurement first: components, the two connectivity definitions,
boundary loops, and wall thickness."""
from __future__ import annotations

import hashlib

import numpy as np
import pytest

from factory.generation import meshclean as mc

from .conftest import (FIXTURE_COMPONENTS, FIXTURE_EAR_PLATE_M,
                       FIXTURE_FACES, FIXTURE_SHA256, FIXTURE_VERTICES,
                       join, unit_box)


# ---------------------------------------------------------------------
# The fixture is the thing we think it is
# ---------------------------------------------------------------------

def test_fixture_identity_is_pinned(fixture_path):
    digest = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
    assert digest == FIXTURE_SHA256


def test_component_measurement_on_the_known_four(fixture_verts_faces):
    verts, faces = fixture_verts_faces
    assert len(verts) == FIXTURE_VERTICES
    assert len(faces) == FIXTURE_FACES

    records = mc.component_report(verts, faces)
    assert len(records) == FIXTURE_COMPONENTS

    # every field the brief asks for, per component
    for record in records:
        for field in ("faces", "vertices", "surface_area", "bounds",
                      "extents", "centroid", "is_closed"):
            assert field in record

    assert sum(r["faces"] for r in records) == FIXTURE_FACES
    assert sum(r["vertices"] for r in records) == FIXTURE_VERTICES
    total = float(mc.face_areas(verts, faces).sum())
    assert sum(r["surface_area"] for r in records) == pytest.approx(total)

    # ordered by area, descending, so index 0 is the protected one
    areas = [r["surface_area"] for r in records]
    assert areas == sorted(areas, reverse=True)
    assert [r["area_rank"] for r in records] == [0, 1, 2, 3]

    # each fixture part is individually closed -- that is what makes
    # the whole mesh watertight while being four components
    assert all(r["is_closed"] for r in records)


def test_watertight_is_not_one_solid(fixture_verts_faces):
    """The trap this lane exists not to fall into."""
    verts, faces = fixture_verts_faces
    import afgen_candidate_render as acr
    inspection = acr.inspect_mesh(verts, faces)

    assert inspection["is_watertight"] is True
    assert inspection["component_count"] == FIXTURE_COMPONENTS
    # both statements are true at once; neither implies the other
    assert len(mc.component_report(verts, faces)) == FIXTURE_COMPONENTS
    assert mc.manifold_shells(faces)["shell_count"] == FIXTURE_COMPONENTS


def test_the_two_connectivity_definitions_are_reported_separately():
    """Two boxes pinched at ONE shared vertex.

    Vertex connectivity says one component. Manifold-edge adjacency
    says two. Both are correct answers to different questions, and the
    cull must use the first, because a piece attached by even a single
    vertex is not loose.
    """
    left = unit_box((0.0, 0.0, 0.0), (0.1, 0.1, 0.1))
    right = unit_box((0.1, 0.1, 0.1), (0.1, 0.1, 0.1))
    verts, faces = join(left, right)
    # weld the touching corner: box A's (+,+,+) is box B's (-,-,-)
    faces = np.where(faces == 8, 7, faces)

    assert len(mc.component_report(verts, faces)) == 1
    assert mc.manifold_shells(faces)["shell_count"] == 2


def test_degenerate_faces_do_not_create_shells():
    """A zero-area triangle raises the manifold-edge count without
    there being any additional shell. This is exactly what a real
    neural candidate's quoted component count turned out to be."""
    verts, faces = unit_box((0.0, 0.0, 0.0), (0.1, 0.1, 0.1))
    extra = np.array([[0, 0, 0]], dtype=np.int64)      # all one vertex
    faces = np.concatenate([faces, extra], axis=0)

    degenerate = mc.degenerate_faces(verts, faces)
    assert degenerate.tolist() == [12]
    assert float(mc.face_areas(verts, faces)[degenerate].sum()) == 0.0
    # it is its own manifold piece, but contributes no area at all
    assert mc.manifold_shells(faces)["shell_count"] == 2
    assert len(mc.component_report(verts, faces)) == 1


# ---------------------------------------------------------------------
# Boundary loops
# ---------------------------------------------------------------------

def test_closed_mesh_has_no_boundary_loops(fixture_verts_faces):
    verts, faces = fixture_verts_faces
    loops = mc.boundary_loops(verts, faces)
    assert loops["loop_count"] == 0
    assert loops["boundary_edges"] == 0
    # and it says what that does NOT mean
    assert "not the same as having no" in loops["note"]


def test_boundary_loop_found_and_measured():
    """Remove one face from a closed box: a single 3-edge loop whose
    length is the removed triangle's perimeter, exactly."""
    verts, faces = unit_box((0.0, 0.0, 0.0), (0.1, 0.1, 0.1))
    removed = faces[0]
    opened = faces[1:]

    loops = mc.boundary_loops(verts, opened)
    assert loops["loop_count"] == 1
    loop = loops["loops"][0]
    assert loop["edges"] == 3
    assert loop["closed"] is True
    assert loop["simple"] is True

    ring = verts[np.array([removed[0], removed[1], removed[2],
                           removed[0]])]
    perimeter = float(np.linalg.norm(np.diff(ring, axis=0),
                                     axis=1).sum())
    assert loop["length"] == pytest.approx(perimeter)


def test_two_holes_are_two_loops():
    verts, faces = unit_box((0.0, 0.0, 0.0), (0.1, 0.1, 0.1))
    opened = faces[[1, 2, 3, 4, 5, 6, 7, 8, 9, 11]]   # drop 0 and 10
    loops = mc.boundary_loops(verts, opened)
    assert loops["loop_count"] == 2
    assert loops["boundary_edges"] == 6
    assert loops["total_length"] == pytest.approx(
        sum(loop["length"] for loop in loops["loops"]))


# ---------------------------------------------------------------------
# Wall thickness
# ---------------------------------------------------------------------

def test_wall_thickness_recovers_a_known_plate():
    """A 4 mm slab, measured. The answer must be the slab's thickness,
    not its width and not its diagonal."""
    verts, faces = unit_box((0.0, 0.0, 0.0), (0.1, 0.1, 0.004))
    thickness = mc.wall_thickness(verts, faces, max_thickness=0.02)
    finite = thickness[np.isfinite(thickness)]
    assert finite.size > 0
    # the two big z faces see each other across 4 mm
    assert float(np.median(finite)) == pytest.approx(0.004, abs=5e-4)


def test_wall_thickness_reports_inf_rather_than_guessing():
    """A cube far thicker than the search radius has NO measurable
    wall. The honest value is inf, never a filled-in number."""
    verts, faces = unit_box((0.0, 0.0, 0.0), (0.1, 0.1, 0.1))
    thickness = mc.wall_thickness(verts, faces, max_thickness=0.005)
    assert not np.isfinite(thickness).any()

    report = mc.thin_sheet_report(verts, faces, max_thickness=0.005)
    assert report["thin_area"] == 0.0
    assert report["median_thickness"] is None


def test_wall_thickness_recovers_the_fixture_ear_plate(
        fixture_verts_faces):
    """The tracked fixture's ears are 12 mm plates by construction."""
    verts, faces = fixture_verts_faces
    thickness = mc.wall_thickness(verts, faces, max_thickness=0.02)
    finite = thickness[np.isfinite(thickness)]
    assert finite.size > 0
    assert float(finite.min()) <= FIXTURE_EAR_PLATE_M + 2e-3
    assert float(np.median(finite)) == pytest.approx(
        FIXTURE_EAR_PLATE_M, abs=3e-3)


def test_thickness_is_deterministic(fixture_verts_faces):
    verts, faces = fixture_verts_faces
    first = mc.wall_thickness(verts, faces, max_thickness=0.02)
    second = mc.wall_thickness(verts, faces, max_thickness=0.02)
    assert np.array_equal(first, second, equal_nan=True)


def test_chunk_size_changes_runtime_not_results(fixture_verts_faces):
    verts, faces = fixture_verts_faces
    big = mc.wall_thickness(verts, faces, max_thickness=0.02,
                            chunk=100000)
    small = mc.wall_thickness(verts, faces, max_thickness=0.02, chunk=7)
    assert np.array_equal(big, small, equal_nan=True)


def test_global_proxy_corroborates_the_per_face_measure():
    """2V/A on a closed thin shell IS its wall thickness. The two
    methods are independent; they must agree on a slab."""
    verts, faces = unit_box((0.0, 0.0, 0.0), (0.2, 0.2, 0.004))
    report = mc.thin_sheet_report(verts, faces, max_thickness=0.02)
    assert report["mean_wall_from_volume"] == pytest.approx(0.004,
                                                            abs=3e-4)
    assert report["median_thickness"] == pytest.approx(0.004, abs=5e-4)
    assert report["thin_area_fraction"] > 0.9


def test_thin_sheet_report_states_its_own_upper_bound():
    verts, faces = unit_box((0.0, 0.0, 0.0), (0.2, 0.2, 0.004))
    report = mc.thin_sheet_report(verts, faces, max_thickness=0.02)
    assert "UPPER BOUND" in report["upper_bound_note"]
    assert "ear pinna" in report["upper_bound_note"]


def test_wall_thickness_refuses_a_nonpositive_radius(fixture_verts_faces):
    verts, faces = fixture_verts_faces
    with pytest.raises(mc.MeshCleanError):
        mc.wall_thickness(verts, faces, max_thickness=0.0)
