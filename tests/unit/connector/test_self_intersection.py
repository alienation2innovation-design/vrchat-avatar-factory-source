"""The self-intersection count, which was a literal `0` in both writers.

`self_intersections` is one of the eight `REQUIRED_PROOF` keys, under a
contract that says every one of them "is MEASURED on the assembled
candidate. None may be asserted." Both writers asserted it:
`factory/connector/assemble.py:52` and
`blender_scripts/authoring/connector/assemble_region.py:1693`, each a
bare `report["self_intersections"] = 0` beside seven counts that are
genuinely taken.

A literal that reads as a pass is the false-green shape this repo
names. These tests hold the measurement to the two things that make a
count evidence: it FINDS a real crossing, and it does not invent one on
a surface that merely touches itself along its own welded seam.
"""
from __future__ import annotations

import pytest

from factory.connector import assemble as A
from factory.connector import canonical as C
from factory.connector.mesh import Mesh


def test_two_crossing_triangles_are_counted():
    """The minimal transversal crossing. Nothing else in the proof sees it."""
    mesh = Mesh(
        [(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
         (0.0, 0.5, -1.0), (0.0, 0.5, 1.0), (0.9, 0.5, 0.0)],
        [(0, 1, 2), (3, 4, 5)])
    probe = mesh.self_intersections()
    assert probe["count"] == 1
    assert probe["pairs_tested"] >= 1
    assert probe["faces_tested"] == 2


def test_two_separated_triangles_are_not_counted():
    mesh = Mesh(
        [(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
         (-1.0, 0.0, 5.0), (1.0, 0.0, 5.0), (0.0, 1.0, 5.0)],
        [(0, 1, 2), (3, 4, 5)])
    assert mesh.self_intersections()["count"] == 0


def test_faces_that_share_an_edge_are_not_an_intersection():
    """Two faces of one quad meet along their diagonal by construction.

    A test that counted shared-vertex pairs would report every mesh in
    the factory as riddled, which is the fastest way for a real number
    to be dismissed as noise.
    """
    mesh = Mesh([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                 (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)],
                [(0, 1, 2), (0, 2, 3)])
    assert mesh.self_intersections()["count"] == 0


def test_a_quad_is_triangulated_before_it_is_tested():
    mesh = Mesh([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
                 (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)],
                [(0, 1, 2, 3)])
    probe = mesh.self_intersections()
    assert probe["faces_tested"] == 1
    assert probe["triangles_tested"] == 2
    assert probe["count"] == 0


def test_the_probe_says_what_it_cannot_see():
    """Coplanar overlap is NOT detected, and the probe says so.

    An instrument that reports more than it measured is the failure
    named four times over in this repo's own record. Stating the gap is
    what keeps a 0 from being read as "no surface passes through any
    other, by any mechanism".
    """
    probe = Mesh([(0.0, 0.0, 0.0)], []).self_intersections()
    assert probe["coplanar_overlap_detected"] is False
    assert probe["method"].strip()
    assert "coplanar" in Mesh.self_intersections.__doc__.lower()


def test_an_empty_mesh_reports_zero_over_zero_faces():
    """And the gate refuses that 0, because nothing was examined."""
    probe = Mesh([], []).self_intersections()
    assert probe["count"] == 0
    assert probe["faces_tested"] == 0

    proof = {"shells": 1, "boundary_edges_at_attachment": 0,
             "true_non_manifold_edges": 0, "internal_cap_faces": 0,
             "self_intersections": probe["count"],
             "self_intersection_probe": probe,
             "max_deviation_outside_mask_mm": 0.0,
             "preservation_probe": {"distal_vertices": 4,
                                    "source_vertices": 4},
             "correspondence_exact": True, "seam_welded": True}
    joined = " | ".join(C.assembly_refusals(proof))
    assert "faces_tested is 0" in joined


# --------------------------------------------------------------------
# the writer no longer asserts it
# --------------------------------------------------------------------

@pytest.mark.connector_control
def test_the_positive_control_measures_its_own_self_intersections():
    _mesh, proof = A.positive_control()
    probe = proof["self_intersection_probe"]
    assert proof["self_intersections"] == 0
    assert probe["faces_tested"] > 0
    # THE NUMBER THAT MAKES THE ZERO MEAN SOMETHING. A clean surface and
    # a surface nobody looked at both report 0; only the pair count
    # separates them.
    assert probe["pairs_tested"] > 0
    assert C.assembly_refusals(proof) == []


@pytest.mark.connector_control
def test_a_part_driven_through_the_body_is_caught():
    """A real crossing in the control geometry, found by the probe.

    The synthetic part is displaced back through the socket so the two
    tubes pass through one another. Every topology count stays clean --
    one shell, no boundary at the seam, no multiplicity-3 edge -- which
    is exactly why this field is in REQUIRED_PROOF and exactly why a
    literal 0 there was worth nothing.
    """
    mesh, proof = A.positive_control()
    verts = list(mesh.verts)
    lo = min(v[2] for v in verts)
    hi = max(v[2] for v in verts)
    mid = 0.5 * (lo + hi)
    # Fold everything distal of the midpoint back through the proximal
    # half AND shift it sideways, so the two walls genuinely cross.
    # Folding it straight back only NESTS one tube inside the other,
    # and a nested surface does not intersect anything -- which is
    # itself worth knowing about this instrument.
    folded = [(v[0] + 0.02, v[1], 2.0 * mid - v[2]) if v[2] > mid else v
              for v in verts]
    crossed = Mesh(folded, mesh.faces)

    before = mesh.self_intersections()
    after = crossed.self_intersections()
    assert before["count"] == 0
    assert after["count"] > 0, "the fold did not actually cross anything"

    topology = crossed.measure(seam=())
    assert topology["shells"] == 1
    assert topology["true_non_manifold_edges"] == 0


@pytest.mark.connector_control
def test_a_nested_surface_is_not_reported_as_an_intersection():
    """A limitation found while writing the test above, recorded here.

    Folding the distal half back and SHRINKING it puts one tube wholly
    inside the other. Nothing crosses, so this instrument correctly
    reports 0 -- and a reader who wanted "does any surface lie inside
    another" has not been answered. Two different questions.
    """
    mesh, _proof = A.positive_control()
    verts = list(mesh.verts)
    mid = 0.5 * (min(v[2] for v in verts) + max(v[2] for v in verts))
    nested = [(v[0] * 0.6, v[1] * 0.6, 2.0 * mid - v[2]) if v[2] > mid else v
              for v in verts]
    assert Mesh(nested, mesh.faces).self_intersections()["count"] == 0
