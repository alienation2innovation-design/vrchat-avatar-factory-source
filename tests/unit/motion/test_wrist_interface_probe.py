# -*- coding: utf-8 -*-
"""Tests for the W1 wrist-interface probe's pure-geometry layer.

The probe itself needs Blender. Everything that DECIDES anything in it
does not: the station binning, the girth of a contour, the ring
selection rule, and the two refusals the brief asks for by name.

THE TWO NEGATIVE FIXTURES ARE THE POINT OF THIS FILE.

  * A subject whose cuff and forearm minimum COINCIDE must not make the
    probe report agreement it did not measure. `find_limb_joint` falls
    back to a plain minimum when it finds no adequate drop, and on that
    path the two quantities are the same construction -- a zero
    distance is an identity, not corroboration.
  * A side that could not be measured must FAIL and say why. It must
    never take its partner's numbers. The 49.34 mm substituted thumb is
    the failure this factory is still paying for.

A positive test passes just as happily against a reader that believes
everything it sees, which is why both of those are asserted as
refusals.
"""

import importlib.util
import math
import pathlib
import sys

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[3]

# Imported by path. The module's bpy imports are all inside functions,
# so the geometry half loads off-Blender.
_spec = importlib.util.spec_from_file_location(
    "wrist_interface_probe",
    REPO / "blender_scripts" / "qa" / "wrist_interface_probe.py")
W = importlib.util.module_from_spec(_spec)
sys.modules["wrist_interface_probe"] = W
_spec.loader.exec_module(W)


# ---------------------------------------------------------------------
# station binning
# ---------------------------------------------------------------------

def test_station_bins_centres_are_the_midpoints_of_uniform_edges():
    edges, centres, _index = W.station_bins([0.0], 0.0, 1.0, 4)
    assert list(edges) == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
    assert list(centres) == pytest.approx([0.125, 0.375, 0.625, 0.875])


def test_station_bins_puts_a_value_in_the_bin_that_contains_it():
    _edges, _centres, index = W.station_bins(
        [0.05, 0.30, 0.60, 0.90], 0.0, 1.0, 4)
    assert list(index) == [0, 1, 2, 3]


def test_the_high_edge_is_inside_the_last_bin_and_not_a_bin_of_its_own():
    _edges, _centres, index = W.station_bins([1.0], 0.0, 1.0, 4)
    assert list(index) == [3]


def test_outside_the_window_is_minus_one_and_is_never_clamped_inward():
    # THE DEFECT THIS PINS. `np.digitize(...) - 1` then `np.clip(0, n-1)`
    # is the obvious spelling, and it loads the first station with the
    # entire torso and the last with the far arm -- every vertex in the
    # body would land in a station and every costume fraction would be
    # a measurement of the whole character.
    _edges, _centres, index = W.station_bins(
        [-5.0, -0.001, 1.001, 99.0], 0.0, 1.0, 4)
    assert list(index) == [-1, -1, -1, -1]


def test_station_bins_refuses_a_window_that_is_not_a_window():
    with pytest.raises(ValueError):
        W.station_bins([0.0], 1.0, 1.0, 4)
    with pytest.raises(ValueError):
        W.station_bins([0.0], 0.0, 1.0, 0)


def test_station_of_is_signed_distance_along_the_axis():
    values = W.station_of([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
                          [1.0, 0.0, 0.0], [5.0, 0.0, 0.0])
    assert list(values) == pytest.approx([-1.0, 1.0])


def test_station_of_normalises_the_direction_it_is_given():
    # A caller that hands over an un-normalised axis must not get
    # stations scaled by its length -- every distance downstream is
    # quoted in millimetres.
    unit = W.station_of([[3.0, 4.0, 0.0]], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
    long = W.station_of([[3.0, 4.0, 0.0]], [0.0, 0.0, 0.0], [7.0, 0.0, 0.0])
    assert float(long[0]) == pytest.approx(float(unit[0]))


def test_station_of_refuses_a_zero_direction():
    with pytest.raises(ValueError):
        W.station_of([[0.0, 0.0, 0.0]], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])


# ---------------------------------------------------------------------
# girth from a contour
# ---------------------------------------------------------------------

def _square(size=2.0, z=0.0):
    h = size / 2.0
    return np.array([[-h, -h, z], [h, -h, z], [h, h, z], [-h, h, z]])


def test_girth_of_a_unit_square_is_its_perimeter_and_its_area():
    girth = W.contour_girth(_square(2.0), [0.0, 0.0, 1.0], closed=True)
    assert girth["perimeter_m"] == pytest.approx(8.0)
    assert girth["area_m2"] == pytest.approx(4.0)
    assert girth["closed"] is True


def test_girth_of_a_circle_approaches_two_pi_r():
    theta = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    ring = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], 1)
    girth = W.contour_girth(ring, [0.0, 0.0, 1.0], closed=True)
    assert girth["perimeter_m"] == pytest.approx(2.0 * math.pi, rel=1e-4)
    assert girth["area_m2"] == pytest.approx(math.pi, rel=1e-4)


def test_a_girth_is_measured_in_the_contours_own_plane_not_in_world_xy():
    # The forearm axis on this subject is 12 degrees off global X, so a
    # shoelace done in world XY would under-report every wrist section.
    normal = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    seed = np.array([1.0, 0.0, 0.0])
    u = np.cross(normal, seed)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    ring = np.array([-u - v, u - v, u + v, -u + v])
    girth = W.contour_girth(ring, normal, closed=True)
    assert girth["perimeter_m"] == pytest.approx(8.0)
    assert girth["area_m2"] == pytest.approx(4.0)


def test_an_open_contour_has_no_area_and_does_not_get_one_estimated():
    girth = W.contour_girth(_square(2.0), [0.0, 0.0, 1.0], closed=False)
    assert girth["area_m2"] is None
    assert girth["perimeter_m"] == pytest.approx(6.0)   # three sides


def test_a_degenerate_contour_reports_zero_rather_than_raising():
    girth = W.contour_girth(np.zeros((1, 3)), [0.0, 0.0, 1.0])
    assert girth["perimeter_m"] == 0.0
    assert girth["area_m2"] is None


# ---------------------------------------------------------------------
# ordering, which is what makes an area meaningful at all
# ---------------------------------------------------------------------

def test_order_contour_walks_a_shuffled_square_back_into_a_loop():
    pts = _square(2.0)
    segments = [(pts[1], pts[2]), (pts[3], pts[0]),
                (pts[0], pts[1]), (pts[2], pts[3])]
    ordered, closed = W.order_contour(segments)
    assert closed is True
    assert len(ordered) == 4
    girth = W.contour_girth(ordered, [0.0, 0.0, 1.0], closed=closed)
    assert girth["area_m2"] == pytest.approx(4.0)


def test_an_arc_is_not_reported_closed():
    pts = _square(2.0)
    ordered, closed = W.order_contour(
        [(pts[0], pts[1]), (pts[1], pts[2]), (pts[2], pts[3])])
    assert closed is False
    assert len(ordered) == 4


def test_two_disjoint_loops_are_not_reported_as_one_closed_contour():
    # An area over this would be a number with no meaning. The union-find
    # in `cross_section_components` separates them, but a caller that
    # merges groups by mistake must not get a plausible-looking area.
    a, b = _square(2.0, z=0.0), _square(2.0, z=5.0) + [20.0, 0.0, 0.0]
    segments = [(a[i], a[(i + 1) % 4]) for i in range(4)]
    segments += [(b[i], b[(i + 1) % 4]) for i in range(4)]
    _ordered, closed = W.order_contour(segments)
    assert closed is False


def test_ordering_nothing_is_an_empty_open_contour():
    ordered, closed = W.order_contour([])
    assert len(ordered) == 0
    assert closed is False


# ---------------------------------------------------------------------
# the weld, and its index map
# ---------------------------------------------------------------------

def test_the_weld_merges_coincident_vertices_and_keeps_the_map():
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    inverse, welded, first, merged = W.weld_indices(pts, 1e-6)
    assert merged == 1
    assert len(welded) == 3
    assert inverse[0] == inverse[2]
    # The map has to point back at ORIGINAL indices, because a ring is
    # only actionable as mesh identities.
    assert sorted(int(v) for v in first) == [0, 1, 3]


def test_the_weld_keeps_the_lowest_original_index_of_each_group():
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    _inverse, _welded, first, merged = W.weld_indices(pts, 1e-6)
    assert merged == 2
    assert list(first) == [0]


def test_welding_triangles_drops_the_ones_that_collapsed():
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    inverse, _welded, _first, _merged = W.weld_indices(pts, 1e-6)
    tris, dropped = W.weld_triangles(np.array([[0, 1, 2]]), inverse)
    assert dropped == 1
    assert len(tris) == 0


def test_weld_refuses_a_non_positive_epsilon():
    with pytest.raises(ValueError):
        W.weld_indices(np.zeros((2, 3)), 0.0)


# ---------------------------------------------------------------------
# the cuff band
# ---------------------------------------------------------------------

def _rows(spec):
    """spec: (station_mm, costume_fraction, skin_fraction, perimeter,
    contours). `None` costume means an empty station."""
    out = []
    for station, costume, skin, perimeter, contours in spec:
        out.append({
            "station_m": station / 1000.0,
            "costume_fraction": (float("nan") if costume is None
                                 else costume),
            "skin_fraction": skin,
            "perimeter_m": perimeter,
            "contours": contours,
            "closed": perimeter is not None,
        })
    return out


def test_the_cuff_band_is_the_transition_and_is_reported_as_a_band():
    rows = _rows([(-40, 1.0, 0.0, 0.30, 1),
                  (-30, 1.0, 0.0, 0.29, 1),
                  (-20, 0.6, 0.2, 0.28, 1),
                  (-10, 0.0, 1.0, 0.27, 1),
                  (0, 0.0, 1.0, 0.28, 1)])
    band = W.locate_cuff_band(rows)
    assert band["measured"] is True
    assert band["band_proximal_station_m"] == pytest.approx(-0.020)
    assert band["band_distal_station_m"] == pytest.approx(-0.010)
    assert band["band_width_mm"] == pytest.approx(10.0)


def test_an_empty_station_is_skipped_and_is_not_read_as_bare_skin():
    # A station the plane happened to miss carries no vertices. Treating
    # its costume fraction as 0.0 would put the hem there.
    rows = _rows([(-40, 1.0, 0.0, 0.30, 1),
                  (-30, None, None, 0.29, 1),
                  (-20, 1.0, 0.0, 0.28, 1),
                  (-10, 0.0, 1.0, 0.27, 1)])
    band = W.locate_cuff_band(rows)
    assert band["band_proximal_station_m"] == pytest.approx(-0.020)
    assert band["band_distal_station_m"] == pytest.approx(-0.010)


def test_hysteresis_survives_one_bare_station_inside_the_cuff():
    # Measured on the real subject's RIGHT arm: isolated stations inside
    # the cuff hold one or two vertices that are not costume. A rule
    # that took the FIRST fall would put the hem 13 mm too proximal.
    rows = _rows([(-40, 1.0, 0.0, 0.30, 1),
                  (-30, 0.0, 0.0, 0.29, 1),
                  (-20, 1.0, 0.0, 0.28, 1),
                  (-10, 0.0, 1.0, 0.27, 1)])
    band = W.locate_cuff_band(rows)
    assert band["band_proximal_station_m"] == pytest.approx(-0.020)


def test_an_arm_that_is_dressed_to_the_end_has_no_measured_hem():
    rows = _rows([(-40, 1.0, 0.0, 0.30, 1), (-30, 1.0, 0.0, 0.29, 1)])
    band = W.locate_cuff_band(rows)
    assert band["measured"] is False
    assert "never fell" in band["why"]


def test_an_arm_with_no_costume_at_all_has_no_measured_hem():
    rows = _rows([(-40, 0.0, 1.0, 0.30, 1), (-30, 0.0, 1.0, 0.29, 1)])
    band = W.locate_cuff_band(rows)
    assert band["measured"] is False
    assert "no station reached" in band["why"]


def test_costume_fraction_of_an_empty_set_is_nan_and_not_zero():
    assert math.isnan(W.costume_fraction(np.array([], dtype=int)))
    assert W.costume_fraction(np.array([1, 1, 0, 0])) == pytest.approx(0.5)


# ---------------------------------------------------------------------
# the forearm minimum and the ring selection rule
# ---------------------------------------------------------------------

def test_the_forearm_minimum_is_the_least_perimeter_not_the_least_bbox():
    rows = _rows([(-40, 1.0, 0.0, 0.30, 1),
                  (-30, 1.0, 0.0, 0.26, 1),
                  (-20, 0.0, 1.0, 0.28, 1)])
    minimum = W.forearm_minimum(rows)
    assert minimum["measured"] is True
    assert minimum["station_m"] == pytest.approx(-0.030)
    assert minimum["perimeter_m"] == pytest.approx(0.26)


def test_a_station_the_plane_cut_twice_cannot_be_the_girth_minimum():
    # Two contours means the plane is through a flared sleeve or the
    # thumb as well as the arm. Measured on the subject's RIGHT wrist:
    # five consecutive stations cut 2 or 3 contours, and the smallest
    # perimeter in the whole window sits among them.
    rows = _rows([(-40, 1.0, 0.0, 0.30, 1),
                  (-30, 1.0, 0.0, 0.20, 2),
                  (-20, 0.0, 1.0, 0.28, 1)])
    minimum = W.forearm_minimum(rows)
    assert minimum["station_m"] == pytest.approx(-0.020)


def test_a_window_with_no_single_closed_contour_reports_no_minimum():
    rows = _rows([(-40, 1.0, 0.0, 0.30, 3), (-30, 1.0, 0.0, 0.26, 2)])
    minimum = W.forearm_minimum(rows)
    assert minimum["measured"] is False
    assert "single closed contour" in minimum["why"]


def test_the_ring_rule_refuses_a_station_that_is_still_in_the_sleeve():
    rows = _rows([(-40, 1.0, 0.0, 0.20, 1),      # narrowest, but cloth
                  (-10, 0.0, 1.0, 0.27, 1),
                  (0, 0.0, 1.0, 0.28, 1)])
    ring = W.select_ring_station(rows, min_skin_fraction=0.9)
    assert ring["measured"] is True
    assert ring["station_m"] == pytest.approx(-0.010)


def test_the_ring_rule_honours_the_distal_of_constraint():
    rows = _rows([(-40, 0.0, 1.0, 0.20, 1),
                  (-10, 0.0, 1.0, 0.27, 1)])
    ring = W.select_ring_station(rows, min_skin_fraction=0.9,
                                 distal_of=-0.02)
    assert ring["station_m"] == pytest.approx(-0.010)


def test_the_ring_rule_refuses_rather_than_falling_back():
    # A fallback here is exactly how the historical rule ended up on a
    # sleeve. No eligible station must mean NO ANSWER, with a reason.
    rows = _rows([(-40, 1.0, 0.0, 0.20, 2), (-30, 1.0, 0.0, 0.26, 2)])
    ring = W.select_ring_station(rows, min_skin_fraction=0.9)
    assert ring["measured"] is False
    assert "station_m" not in ring
    assert "one closed contour" in ring["why"]


def test_the_ring_rule_says_which_constraint_refused_it():
    rows = _rows([(-40, 1.0, 0.0, 0.20, 1), (-30, 1.0, 0.0, 0.26, 1)])
    ring = W.select_ring_station(rows, min_skin_fraction=0.9)
    assert ring["measured"] is False
    assert "skin" in ring["why"]


# ---------------------------------------------------------------------
# NEGATIVE FIXTURE 1 -- coincidence is not agreement
# ---------------------------------------------------------------------

def _at(station_m):
    return {"measured": True, "station_m": station_m}


def test_two_independently_measured_boundaries_that_coincide_do_agree():
    verdict = W.compare_boundaries(_at(-0.0600), _at(-0.0600),
                                   label="control", independent=True)
    assert verdict["verdict"] == "AGREE"
    assert verdict["distance_mm"] == pytest.approx(0.0)


def test_a_cuff_that_fell_back_to_a_minimum_can_never_read_as_agreement():
    # THE FIXTURE THE BRIEF ASKS FOR BY NAME. `find_limb_joint` falls
    # back to a plain minimum when no adequate drop exists. On that path
    # the "cuff" and the "forearm minimum" are the SAME CONSTRUCTION, so
    # a zero distance is an identity. Reporting AGREE here would
    # manufacture corroboration out of a fallback.
    verdict = W.compare_boundaries(
        _at(-0.0600), _at(-0.0600), label="fallback",
        independent=False,
        why_not_independent="no adequate drop; fell back to the minimum")
    assert verdict["verdict"] == "NOT_INDEPENDENT"
    assert verdict["verdict"] != "AGREE"
    assert verdict["independent"] is False
    assert "fell back" in verdict["why_not_independent"]
    # and the distance is still reported, so nothing is hidden either
    assert verdict["distance_mm"] == pytest.approx(0.0)


def test_a_dependent_pair_stays_not_independent_even_when_far_apart():
    verdict = W.compare_boundaries(_at(0.10), _at(-0.06), label="fallback",
                                   independent=False)
    assert verdict["verdict"] == "NOT_INDEPENDENT"
    assert verdict["abs_distance_mm"] == pytest.approx(160.0)


def test_the_distance_sign_says_which_side_of_the_cuff_the_wrist_is_on():
    verdict = W.compare_boundaries(_at(-0.0685), _at(-0.0584),
                                   label="real left")
    assert verdict["distance_mm"] == pytest.approx(10.1, abs=0.05)
    assert verdict["verdict"] == "DISAGREE"


def test_an_unmeasured_boundary_yields_no_distance_at_all():
    for cuff, minimum in (({"measured": False}, _at(0.0)),
                          (_at(0.0), {"measured": False}),
                          (None, None)):
        verdict = W.compare_boundaries(cuff, minimum, label="x")
        assert verdict["measured"] is False
        assert "distance_mm" not in verdict


# ---------------------------------------------------------------------
# NEGATIVE FIXTURE 2 -- a missing side FAILS, it does not mirror
# ---------------------------------------------------------------------

def test_both_sides_measured_is_the_only_way_to_pass():
    combined = W.combine_sides({"measured": True, "value": 1.0},
                               {"measured": True, "value": 2.0})
    assert combined["status"] == "PASS"
    assert combined["mirrored"] is False
    assert combined["failed_sides"] == {}


def test_a_missing_side_fails_and_is_never_filled_in_from_its_partner():
    # THE OTHER FIXTURE THE BRIEF ASKS FOR BY NAME. The 49.34 mm
    # substituted thumb is what this refusal is for.
    left = {"measured": True, "perimeter_m": 0.272}
    right = {"measured": False, "why": "the rig has no RightHand bone"}
    combined = W.combine_sides(left, right)
    assert combined["status"] == "FAIL"
    assert combined["right"]["measured"] is False
    assert "perimeter_m" not in combined["right"]
    assert combined["right"] != combined["left"]
    assert combined["failed_sides"]["right"] == "the rig has no RightHand bone"


def test_a_side_that_produced_no_record_at_all_still_fails_loudly():
    combined = W.combine_sides({"measured": True}, None)
    assert combined["status"] == "FAIL"
    assert combined["failed_sides"]["right"] == "no record produced"


# ---------------------------------------------------------------------
# protected neighbours, in the three names region_contract consumes
# ---------------------------------------------------------------------

def test_protected_bounds_splits_at_the_ring_with_a_graded_buffer():
    stations = np.array([-0.20, -0.065, -0.0600, -0.0500, 0.10])
    classes, record = W.protected_bounds(stations, -0.0584, buffer_mm=10.0)
    assert list(classes) == [W.IMMUTABLE, W.BUFFER, W.BUFFER,
                             W.MUTABLE, W.MUTABLE]
    assert record["counts"][W.MUTABLE] == 2
    assert record["counts"][W.BUFFER] == 2
    assert record["counts"][W.IMMUTABLE] == 1


def test_the_three_class_names_are_the_ones_region_contract_uses():
    # region_contract.verify_freeze indexes a per-vertex list by these
    # exact strings. A renamed class is silently every vertex immutable.
    contract = importlib.util.spec_from_file_location(
        "region_contract",
        REPO / "blender_scripts" / "authoring" / "motion"
        / "region_contract.py")
    module = importlib.util.module_from_spec(contract)
    sys.modules["region_contract"] = module
    contract.loader.exec_module(module)
    assert W.MUTABLE == module.MUTABLE
    assert W.BUFFER == module.BUFFER
    assert W.IMMUTABLE == module.IMMUTABLE


def test_a_vertex_exactly_on_the_ring_is_writable_not_buffer():
    classes, _record = W.protected_bounds([-0.0584], -0.0584)
    assert list(classes) == [W.MUTABLE]


# ---------------------------------------------------------------------
# putting abs(X) and a station on one number line
# ---------------------------------------------------------------------

def test_the_axis_crossing_converts_an_abs_x_cut_into_a_station():
    origin = np.array([0.7649438381195068, -0.06688791513442993,
                       1.1962385177612305])
    direction = np.array([0.977939924804879, -0.2088863410389194, 0.0])
    station = W.axis_crossing_station(origin, direction, 0, 0.87774)
    # 12.057 degrees off X, so the station is the abs(X) gap divided by
    # the cosine -- not the gap itself.
    assert station == pytest.approx((0.87774 - origin[0]) / direction[0])
    assert station == pytest.approx(0.115340, abs=1e-5)


def test_an_axis_parallel_to_the_plane_returns_none_not_a_huge_number():
    station = W.axis_crossing_station([0.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                                      0, 0.5)
    assert station is None


def test_the_crossing_is_indifferent_to_the_directions_length():
    a = W.axis_crossing_station([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0, 0.5)
    b = W.axis_crossing_station([0.0, 0.0, 0.0], [9.0, 0.0, 0.0], 0, 0.5)
    assert a == pytest.approx(b)


# ---------------------------------------------------------------------
# the hem read without bins
# ---------------------------------------------------------------------

def test_the_quantile_hem_is_restricted_to_the_search_window():
    # THE DEFECT THIS PINS, found on the real subject. Over the whole
    # limb the costume cloud reaches the shoulder and the skin cloud
    # reaches the deltoid, and the "overlap" came out at 623 mm -- true
    # about the arm, and nothing at all about a hem.
    stations = np.array([-0.50, -0.08, -0.06, 0.30])
    matclass = np.array([W.COSTUME_CLASSES[0], W.COSTUME_CLASSES[0],
                         W.SKIN_CLASS, W.SKIN_CLASS])
    belongs = np.ones(4, dtype=bool)
    record = W.cuff_extremes(stations, matclass, belongs, (-0.15, 0.05))
    assert record["measured"] is True
    assert record["costume_vertices"] == 1
    assert record["skin_vertices"] == 1


def test_the_quantile_hem_counts_the_strays_distal_of_the_banded_hem():
    stations = np.array([-0.08, -0.075, -0.06, 0.02])
    matclass = np.array([W.COSTUME_CLASSES[0], W.COSTUME_CLASSES[1],
                         W.SKIN_CLASS, W.COSTUME_CLASSES[1]])
    belongs = np.ones(4, dtype=bool)
    record = W.cuff_extremes(stations, matclass, belongs, (-0.15, 0.05),
                             hem_station=-0.0685)
    strays = record["strays_distal_of_hem"]
    assert strays["costume_labelled_vertices_distal_of_it"] == 1
    assert strays["share_of_costume"] == pytest.approx(1.0 / 3.0)


def test_a_side_with_no_skin_in_the_window_has_no_quantile_hem():
    stations = np.array([-0.08, -0.07])
    matclass = np.array([W.COSTUME_CLASSES[0], W.COSTUME_CLASSES[0]])
    record = W.cuff_extremes(stations, matclass, np.ones(2, dtype=bool),
                             (-0.15, 0.05))
    assert record["measured"] is False
    assert "needs both" in record["why"]


# ---------------------------------------------------------------------
# cross sections, against the shared union-find
# ---------------------------------------------------------------------

def _box(centre=(0.0, 0.0, 0.0), size=(1.0, 1.0, 1.0)):
    cx, cy, cz = centre
    sx, sy, sz = (v / 2.0 for v in size)
    verts = np.array([[cx - sx, cy - sy, cz - sz], [cx + sx, cy - sy, cz - sz],
                      [cx + sx, cy + sy, cz - sz], [cx - sx, cy + sy, cz - sz],
                      [cx - sx, cy - sy, cz + sz], [cx + sx, cy - sy, cz + sz],
                      [cx + sx, cy + sy, cz + sz], [cx - sx, cy + sy, cz + sz]])
    tris = np.array([[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
                     [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2],
                     [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]])
    return verts, tris


def test_a_plane_through_one_box_finds_one_closed_contour():
    verts, tris = _box(size=(2.0, 2.0, 2.0))
    sections = W.section_at(verts, tris, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    assert len(sections) == 1
    assert sections[0]["closed"] is True
    assert sections[0]["perimeter_m"] == pytest.approx(8.0)
    assert sections[0]["area_m2"] == pytest.approx(4.0)


def test_a_plane_through_two_boxes_finds_two_contours_sorted_by_size():
    big, big_tris = _box(size=(2.0, 2.0, 2.0))
    small, small_tris = _box(centre=(9.0, 0.0, 0.0), size=(1.0, 1.0, 2.0))
    verts = np.vstack([big, small])
    tris = np.vstack([big_tris, small_tris + len(big)])
    sections = W.section_at(verts, tris, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    assert len(sections) == 2
    assert sections[0]["perimeter_m"] > sections[1]["perimeter_m"]
    assert sections[1]["perimeter_m"] == pytest.approx(4.0)


def test_a_section_names_the_vertices_its_contour_passes_between():
    verts, tris = _box(size=(2.0, 2.0, 2.0))
    sections = W.section_at(verts, tris, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    assert sections[0]["vertices"] == list(range(8))


def test_a_plane_that_misses_everything_returns_nothing():
    verts, tris = _box(size=(2.0, 2.0, 2.0))
    assert W.section_at(verts, tris, [0.0, 0.0, 50.0],
                        [0.0, 0.0, 1.0]) == []


def test_the_probe_reads_its_components_from_the_shared_union_find():
    # ONE union-find in the repository. If this probe ever grows its own
    # copy, two instruments start disagreeing about the same mesh.
    source = (REPO / "blender_scripts" / "qa"
              / "wrist_interface_probe.py").read_text(encoding="utf-8")
    assert "from authoring.lb_retopo.anatomy import" in source
    assert "cross_section_components" in source
    assert "def cross_section_components" not in source
