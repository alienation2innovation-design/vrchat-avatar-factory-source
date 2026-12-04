"""A seam is cut, not sampled.

Every fixture here is a surface whose plane section has a known answer,
so the module's claims are checkable without Blender. The negative ones
are the conditions Gary named as refusals: zero loops, unresolved
multiples, self-intersection, discontinuity, and a loop that lies on the
cuff ornament instead of on the limb beneath it.
"""
from __future__ import annotations

import math

import pytest

from factory.qa import seamloop as S


def _tube(radius, z0, z1, segments=24, *, cx=0.0, cy=0.0):
    """A closed-sided cylinder wall as triangles. No caps: the section
    of interest is the wall."""
    ring0 = [(cx + radius * math.cos(2 * math.pi * i / segments),
              cy + radius * math.sin(2 * math.pi * i / segments), z0)
             for i in range(segments)]
    ring1 = [(x, y, z1) for x, y, _z in ring0]
    tris = []
    for i in range(segments):
        j = (i + 1) % segments
        tris.append((ring0[i], ring0[j], ring1[j]))
        tris.append((ring0[i], ring1[j], ring1[i]))
    return tris


UP = (0.0, 0.0, 1.0)


# --- the plane section ---------------------------------------------------

def test_a_tube_cut_across_gives_one_closed_curve():
    curves = S.stitch(S.plane_segments(_tube(0.05, 0.0, 0.2),
                                       (0.0, 0.0, 0.1), UP))
    assert len(curves) == 1 and curves[0]["closed"]
    # 48, not 24: each wall quad is two triangles and the diagonal
    # crosses the plane as well, so a 24-sided tube sections to 48
    # points. That is the real count, and a resample is what turns it
    # into a planned one.
    assert len(curves[0]["points"]) == 48


def test_a_plane_that_misses_the_surface_produces_nothing():
    assert S.plane_segments(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.9), UP) == []


def test_every_segment_carries_its_source_triangle():
    segs = S.plane_segments(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP)
    assert segs and all("triangle" in s for s in segs)
    assert len({s["triangle"] for s in segs}) == len(segs)


def test_the_stitched_curve_records_its_triangle_lineage():
    curve = S.stitch(S.plane_segments(_tube(0.05, 0.0, 0.2),
                                      (0.0, 0.0, 0.1), UP))[0]
    assert len(curve["triangles"]) == 48


def test_a_coplanar_face_does_not_fork_the_stitch():
    """A triangle lying IN the plane has no single crossing; including
    its edges would put three segments on one vertex."""
    tris = _tube(0.05, 0.0, 0.2) + [((0.0, 0.0, 0.1), (0.3, 0.0, 0.1),
                                     (0.0, 0.3, 0.1))]
    curves = S.stitch(S.plane_segments(tris, (0.0, 0.0, 0.1), UP))
    assert len(curves) == 1 and curves[0]["closed"]


# --- refusals ------------------------------------------------------------

def test_zero_loops_is_refused():
    with pytest.raises(S.SeamError, match="intersects no triangle"):
        S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.9), UP, count=16)


def test_an_open_chain_is_refused_as_a_seam():
    """Half a tube sections to an arc. An arc has an end."""
    half = _tube(0.05, 0.0, 0.2)[:24]
    with pytest.raises(S.SeamError, match="not a seam"):
        S.build_seam(half, (0.0, 0.0, 0.1), UP, count=16)


def test_two_equally_plausible_loops_are_UNRESOLVED():
    """Two separate tubes either side of the anchor, neither containing
    it. Choosing by a hair is how a seam lands on an ornament."""
    tris = (_tube(0.02, 0.0, 0.2, cx=-0.10)
            + _tube(0.02, 0.0, 0.2, cx=+0.10))
    with pytest.raises(S.SeamError, match="UNRESOLVED"):
        S.build_seam(tris, (0.0, 0.0, 0.1), UP, count=16)


def test_a_clearly_nearer_loop_is_chosen_without_complaint():
    """Neither tube contains the anchor, and one is 8x closer."""
    tris = (_tube(0.02, 0.0, 0.2, cx=-0.05)
            + _tube(0.02, 0.0, 0.2, cx=+0.40))
    seam = S.build_seam(tris, (0.0, 0.0, 0.1), UP, count=16)
    assert seam["vertex_count"] == 16
    assert "nearest centroid" in seam["selection"]


def test_a_plane_section_is_planar_by_construction():
    """Which is why the planarity guard bounds ARITHMETIC, not a
    modelling choice: the intersection points lie ON the plane, so a
    real section can never trip it. Asserting that is the honest test;
    forcing a raise here would have needed a fake."""
    seam = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=24)
    assert seam["planarity_error_mm"] < 1e-6


def test_the_planarity_measurement_itself_reports_a_real_deviation():
    tilted = [(0.05, 0.0, 0.1), (0.0, 0.05, 0.1), (-0.05, 0.0, 0.1),
              (0.0, -0.05, 0.1032)]
    measured = S.planarity_error_mm(tilted, (0.0, 0.0, 0.1), UP)
    assert measured == pytest.approx(3.2, abs=1e-6)


def test_a_fork_is_refused_rather_than_resolved():
    segs = [{"a": (0.0, 0.0, 0.0), "b": (1.0, 0.0, 0.0), "triangle": 0},
            {"a": (0.0, 0.0, 0.0), "b": (0.0, 1.0, 0.0), "triangle": 1},
            {"a": (0.0, 0.0, 0.0), "b": (0.0, 0.0, 1.0), "triangle": 2}]
    with pytest.raises(S.SeamError, match="fork"):
        S.stitch(segs)


# --- THE GARMENT RULE ----------------------------------------------------

def test_the_inner_of_two_concentric_loops_is_the_attachment_surface():
    """The master is one fused shell: at a wrist the plane cuts the cuff
    ornament AND the arm beneath it. Picking the outer curve puts the
    seam on a decoration."""
    tris = _tube(0.038, 0.0, 0.2) + _tube(0.052, 0.0, 0.2)   # arm + cuff
    seam = S.build_seam(tris, (0.0, 0.0, 0.1), UP, count=24)
    radius = max(math.hypot(p[0], p[1]) for p in seam["ordered_points_m"])
    assert radius == pytest.approx(0.038, abs=1e-6)
    assert "innermost" in seam["selection"]
    assert seam["rejected_curves"], "the cuff must be recorded as rejected"


def test_the_rejected_outer_curve_says_why_it_was_rejected():
    tris = _tube(0.038, 0.0, 0.2) + _tube(0.052, 0.0, 0.2)
    seam = S.build_seam(tris, (0.0, 0.0, 0.1), UP, count=24)
    assert any("ornament" in row["why"] for row in seam["rejected_curves"])


def test_a_single_loop_containing_the_anchor_is_not_called_innermost():
    seam = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=16)
    assert seam["selection"] == "the only curve containing the anchor"
    assert seam["rejected_curves"] == []


# --- self-intersection ---------------------------------------------------

def test_a_self_crossing_curve_is_detected():
    figure_eight = [(0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0)]
    assert S.self_intersects(figure_eight, (0.5, 0.5, 0.0), UP)


def test_a_convex_ring_does_not_self_cross():
    square = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0),
              (0.0, 1.0, 0.0)]
    assert not S.self_intersects(square, (0.5, 0.5, 0.0), UP)


# --- resampling is deterministic -----------------------------------------

def test_resampling_hits_the_planned_vertex_count_exactly():
    for count in (8, 16, 24, 32):
        seam = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP,
                            count=count)
        assert seam["vertex_count"] == count
        assert len(seam["ordered_points_m"]) == count


def test_resampling_the_same_curve_twice_gives_the_same_digest():
    a = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=24)
    b = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=24)
    assert a["digest"] == b["digest"]


def test_the_resampled_points_are_evenly_spaced():
    seam = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=32)
    pts = seam["ordered_points_m"]
    gaps = [math.dist(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    # Equal ARC length along the polyline, which is what determinism
    # needs. The straight-line gaps differ slightly because the source
    # polyline has alternating segment lengths; 1% bounds that and would
    # still catch a resample that clustered.
    assert (max(gaps) - min(gaps)) / max(gaps) < 0.01


def test_the_perimeter_is_close_to_the_true_circumference():
    seam = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=64)
    assert seam["perimeter_mm"] == pytest.approx(2 * math.pi * 50, rel=0.01)


def test_a_seam_of_fewer_than_three_points_is_refused():
    with pytest.raises(S.SeamError):
        S.resample([(0, 0, 0), (1, 0, 0), (1, 1, 0)], 2)


# --- the digest is the seam's identity -----------------------------------

def test_reversing_the_winding_changes_the_digest():
    seam = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=16)
    pts = seam["ordered_points_m"]
    assert S.loop_digest(pts) != S.loop_digest(list(reversed(pts)))


def test_a_different_vertex_count_is_a_different_seam():
    a = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=16)
    b = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=24)
    assert a["digest"] != b["digest"]


# --- reconciliation preserves order --------------------------------------

def test_reconciling_into_the_other_frame_preserves_order_and_shape():
    seam = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=16)
    moved = S.reconcile(seam, (0.000426, 0.134623, 0.950155))
    assert moved["vertex_count"] == seam["vertex_count"]
    assert moved["perimeter_mm"] == seam["perimeter_mm"]
    assert moved["digest"] != seam["digest"]
    assert moved["reconciled_from_digest"] == seam["digest"]
    for a, b in zip(seam["ordered_points_m"], moved["ordered_points_m"]):
        assert b[2] == pytest.approx(a[2] + 0.950155, abs=1e-9)


def test_the_reconciled_digest_is_the_digest_of_the_moved_points():
    seam = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=16)
    moved = S.reconcile(seam, (0.0, 0.0, 1.0))
    assert moved["digest"] == S.loop_digest(moved["ordered_points_m"])


# --- what the seam carries -----------------------------------------------

def test_a_seam_carries_everything_the_contract_requires():
    from factory.components import interfacecontract as IC

    seam = S.build_seam(_tube(0.05, 0.0, 0.2), (0.0, 0.0, 0.1), UP, count=24)
    for field in IC.LOOP_FIELDS:
        assert field in seam, field
    assert IC.loop_refusals("neck", {"loop": seam}) == []


# --- an oblique cut is not a seam ----------------------------------------

def test_an_oblique_cut_through_a_limb_is_refused():
    """MEASURED, not hypothetical: the first wrist seams came out at
    eccentricity 5.06 because the plane normal was the HAND bone's own
    direction, which in this rig points 45 degrees down and outward. The
    picture showed it at once; this is so the next one need not."""
    # 70 degrees off the axis: the section is 1/cos(70) = 2.92 times
    # longer one way. A 45-degree cut is only 1.41 and PASSES, which is
    # the right behaviour -- a seam is allowed to be a little oval.
    tilted = (0.0, math.sin(math.radians(70)), math.cos(math.radians(70)))
    with pytest.raises(S.SeamError, match="OBLIQUE"):
        S.build_seam(_tube(0.05, -2.0, 2.0), (0.0, 0.0, 0.0), tilted,
                     count=24)


def test_a_mildly_oval_section_is_allowed():
    tilted = (0.0, math.sin(math.radians(45)), math.cos(math.radians(45)))
    seam = S.build_seam(_tube(0.05, -2.0, 2.0), (0.0, 0.0, 0.0), tilted,
                        count=24)
    assert 1.3 < seam["eccentricity"] < 1.6


def test_a_perpendicular_cut_through_the_same_limb_passes():
    seam = S.build_seam(_tube(0.05, -0.4, 0.4), (0.0, 0.0, 0.0), UP, count=24)
    assert seam["eccentricity"] < 1.05


def test_the_seam_records_its_radial_extremes():
    seam = S.build_seam(_tube(0.05, -0.4, 0.4), (0.0, 0.0, 0.0), UP, count=24)
    assert seam["radius_min_m"] == pytest.approx(0.05, abs=2e-4)
    assert seam["radius_max_m"] == pytest.approx(0.05, abs=2e-4)


def test_eccentricity_is_measured_about_the_axis_not_in_the_plane():
    square = [(0.10, 0.0, 0.0), (0.0, 0.10, 0.0), (-0.10, 0.0, 0.0),
              (0.0, -0.10, 0.0)]
    assert S.eccentricity(square, (0.0, 0.0, 0.0), UP) == pytest.approx(1.0)
