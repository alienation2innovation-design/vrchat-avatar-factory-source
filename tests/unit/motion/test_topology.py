"""Hand topology and skinning: five rules, five mistakes behind them.

Each test constructs the exact hand that breaks the rule, which is the
whole reason this analysis is pure Python over a mesh description
rather than Blender code.
"""
from __future__ import annotations

import math

import pytest

from factory.motion import topology
from factory.motion.gates import FAIL, GATE_LIBRARY, PASS

#: A bone table as the anatomy contract resolves it: bone -> side:digit.
DIGIT_BONES = {
    "LeftIndexProximal": "Left:Index",
    "LeftIndexDistal": "Left:Index",
    "LeftMiddleProximal": "Left:Middle",
    "LeftMiddleDistal": "Left:Middle",
    "RightIndexProximal": "Right:Index",
}
PALM = ("LeftHand", "RightHand")


# --------------------------------------------------------------------
# Palm vertices carry no digit label
# --------------------------------------------------------------------

def test_a_palm_vertex_belongs_to_no_digit():
    """q10's insight, and what makes the cross-digit measurement
    usable: a palm vertex touched by two digits is a palm vertex."""
    assert topology.owner_of(
        {"LeftHand": 0.8, "LeftIndexProximal": 0.1,
         "LeftMiddleProximal": 0.1}, DIGIT_BONES, PALM) is None


def test_a_palm_vertex_cannot_raise_a_cross_digit_finding():
    weights = {0: {"LeftHand": 0.6, "LeftIndexProximal": 0.2,
                   "LeftMiddleProximal": 0.2}}
    facts = topology.analyse_skinning([0], weights, DIGIT_BONES, PALM)
    assert facts["max_cross_digit_weight"] == 0.0


def test_a_finger_vertex_dragged_by_its_neighbour_is_caught():
    weights = {0: {"LeftIndexProximal": 0.52,
                   "LeftMiddleProximal": 0.48}}
    facts = topology.analyse_skinning([0], weights, DIGIT_BONES, PALM)
    assert facts["max_cross_digit_weight"] == pytest.approx(0.48)
    assert GATE_LIBRARY["no_cross_digit_weights"].evaluate(
        {"hands": facts})["status"] == FAIL


def test_a_finger_vertex_carried_wholly_by_its_neighbour_needs_independent_membership_to_be_seen():
    """The audit's control (2026-11-05): the owner used to be the vertex's
    own dominant bone, so a Middle-finger vertex weighted 100% to the
    Index bone WAS an Index vertex and scored nothing."""
    weights = {0: {"LeftIndexProximal": 1.0}}
    blind = topology.analyse_skinning([0], weights, DIGIT_BONES, PALM)
    assert blind["max_cross_digit_weight"] == 0.0
    assert blind["owner_from"] == "candidate_weights"
    facts = topology.analyse_skinning([0], weights, DIGIT_BONES, PALM,
                                      vertex_digit={0: "Left:Middle"})
    assert facts["max_cross_digit_weight"] == pytest.approx(1.0)
    assert facts["owner_from"] == "independent_membership"
    assert GATE_LIBRARY["no_cross_digit_weights"].evaluate(
        {"hands": facts})["status"] == FAIL
    # a palm / web vertex stays out of it, as before
    assert topology.analyse_skinning(
        [0], weights, DIGIT_BONES, PALM,
        vertex_digit={0: None})["max_cross_digit_weight"] == 0.0


def test_a_weight_from_the_other_hand_is_its_own_finding():
    """Rarer than cross-digit weighting and far more visible: it moves
    one hand when the wearer moves the other."""
    weights = {0: {"LeftIndexProximal": 0.69, "RightIndexProximal": 0.31}}
    facts = topology.analyse_skinning([0], weights, DIGIT_BONES, PALM)
    assert facts["worst_cross_hand_weight"] == pytest.approx(0.31)
    # And it did NOT also read as cross-DIGIT: it is a different fault
    # with a different fix.
    assert facts["max_cross_digit_weight"] == 0.0
    assert GATE_LIBRARY["no_cross_hand_weights"].evaluate(
        {"hands": facts})["status"] == FAIL


def test_a_dusting_below_the_floor_is_not_an_influence():
    weights = {0: {"LeftIndexProximal": 0.98,
                   "LeftMiddleProximal": 0.02}}
    facts = topology.analyse_skinning([0], weights, DIGIT_BONES, PALM)
    assert facts["max_cross_digit_weight"] == 0.0


# --------------------------------------------------------------------
# The webbing fraction is SIGNED
# --------------------------------------------------------------------

def _web_mesh(fraction):
    """A bridging face placed at a chosen fraction along the digit."""
    root = [0.0, 0.0, 0.0]
    axis = [0.0, 0.0, 1.0]
    length = 0.05
    z = fraction * length
    positions = {0: [0.0, 0.0, z], 1: [0.01, 0.0, z],
                 2: [0.005, 0.001, z]}
    return {
        "faces": [[0, 1, 2]],
        "positions": positions,
        "vertex_digit": {0: "Index", 1: "Middle", 2: "Index"},
        "digit_axis": {"Index": axis, "Middle": axis},
        "digit_root": {"Index": root, "Middle": root},
        "digit_length": {"Index": length, "Middle": length},
    }


def test_a_bridge_behind_the_root_is_a_hand_not_a_web():
    mesh = _web_mesh(-0.0258)
    facts = topology.analyse_bridges(
        mesh["faces"], mesh["positions"], mesh["vertex_digit"],
        mesh["digit_axis"], mesh["digit_root"], mesh["digit_length"])
    assert facts["bridge_faces"] == 1
    assert facts["worst_bridge_signed_fraction"] < 0
    assert GATE_LIBRARY["no_webbing"].evaluate({"hands": {
        "worst_bridge_signed_fraction":
            facts["worst_bridge_signed_fraction"]}})["status"] == PASS


def test_a_sheet_up_the_finger_is_a_web():
    mesh = _web_mesh(0.4279)
    facts = topology.analyse_bridges(
        mesh["faces"], mesh["positions"], mesh["vertex_digit"],
        mesh["digit_axis"], mesh["digit_root"], mesh["digit_length"])
    assert facts["worst_bridge_signed_fraction"] == pytest.approx(
        0.4279, abs=1e-3)
    assert GATE_LIBRARY["no_webbing"].evaluate({"hands": {
        "worst_bridge_signed_fraction":
            facts["worst_bridge_signed_fraction"]}})["status"] == FAIL


def test_a_face_inside_one_digit_is_not_a_bridge_at_all():
    mesh = _web_mesh(0.5)
    mesh["vertex_digit"] = {0: "Index", 1: "Index", 2: "Index"}
    facts = topology.analyse_bridges(
        mesh["faces"], mesh["positions"], mesh["vertex_digit"],
        mesh["digit_axis"], mesh["digit_root"], mesh["digit_length"])
    assert facts["bridge_faces"] == 0
    assert facts["worst_bridge_signed_fraction"] is None


def test_posing_that_creates_a_bridge_is_its_own_finding():
    rest = [{"between": ["Index", "Middle"], "face": [0, 1, 2]}]
    posed = [{"between": ["Index", "Middle"], "face": [0, 1, 2]},
             {"between": ["Middle", "Little"], "face": [7, 8, 9]}]
    assert topology.unexpected_bridges(rest, posed) == 1
    assert topology.unexpected_bridges(rest, rest) == 0


# --------------------------------------------------------------------
# The distal gap is measured ABOVE the crotch
# --------------------------------------------------------------------

def _two_digits(gap_m, at_fraction):
    length = 0.05
    z = at_fraction * length
    return {
        "positions": {0: [0.0, 0.0, z], 1: [gap_m, 0.0, z]},
        "digit_vertices": {"Index": [0], "Middle": [1]},
        "digit_axis": {"Index": [0, 0, 1], "Middle": [0, 0, 1]},
        "digit_root": {"Index": [0.0, 0.0, 0.0],
                       "Middle": [gap_m, 0.0, 0.0]},
        "digit_length": {"Index": length, "Middle": length},
    }


def test_fingers_touching_at_the_crotch_do_not_read_as_welded():
    """Measured THROUGH the crotch, every hand ever modelled reads as
    welded, because that is where fingers are joined."""
    mesh = _two_digits(0.0002, at_fraction=0.05)
    facts = topology.distal_gap(
        mesh["positions"], mesh["digit_vertices"], mesh["digit_axis"],
        mesh["digit_root"], mesh["digit_length"])
    # Both vertices are BELOW the cut, so nothing is eligible.
    assert facts["min_distal_gap_mm"] is None


def test_fingers_welded_above_the_crotch_do_read_as_welded():
    mesh = _two_digits(0.0002, at_fraction=0.8)
    facts = topology.distal_gap(
        mesh["positions"], mesh["digit_vertices"], mesh["digit_axis"],
        mesh["digit_root"], mesh["digit_length"])
    assert facts["min_distal_gap_mm"] == pytest.approx(0.2)
    assert GATE_LIBRARY["distal_digit_gap"].evaluate(
        {"hands": facts})["status"] == FAIL


def test_properly_separated_digits_pass():
    mesh = _two_digits(0.0063, at_fraction=0.8)
    facts = topology.distal_gap(
        mesh["positions"], mesh["digit_vertices"], mesh["digit_axis"],
        mesh["digit_root"], mesh["digit_length"])
    assert facts["min_distal_gap_mm"] == pytest.approx(6.3)
    assert GATE_LIBRARY["distal_digit_gap"].evaluate(
        {"hands": facts})["status"] == PASS


# --------------------------------------------------------------------
# Slivers, degeneracy, manifoldness
# --------------------------------------------------------------------

def test_aspect_is_longest_edge_over_shortest_altitude():
    aspect, area = topology.triangle_aspect(
        [0, 0, 0], [10, 0, 0], [5, 0.4, 0])
    assert area == pytest.approx(2.0)
    assert aspect == pytest.approx(10.0 / (2 * 2.0 / 10.0))


def test_a_zero_area_face_is_the_worst_sliver_not_the_best():
    """Reporting a degenerate face as aspect 0.0 would make it the
    best-shaped triangle in the mesh."""
    aspect, area = topology.triangle_aspect(
        [0, 0, 0], [1, 0, 0], [2, 0, 0])
    assert area == 0.0
    assert aspect == math.inf


def test_degenerate_faces_are_counted_and_not_ranked():
    facts = topology.analyse_faces(
        [[0, 1, 2], [0, 1, 3]],
        {0: [0, 0, 0], 1: [1, 0, 0], 2: [2, 0, 0], 3: [0.5, 0.5, 0]})
    assert facts["degenerate_faces"] == 1
    assert facts["worst_aspect"] < math.inf


def test_a_boundary_edge_is_not_non_manifold():
    """An open mesh has boundary edges by construction, and
    conflating the two would fail every hand."""
    facts = topology.analyse_manifold([[0, 1, 2]])
    assert facts["boundary_edges"] == 3
    assert facts["non_manifold_edges"] == 0
    assert GATE_LIBRARY["hand_is_manifold"].evaluate(
        {"hands": {"non_manifold_edges":
                   facts["non_manifold_edges"]}})["status"] == PASS


def test_three_faces_on_one_edge_is_non_manifold():
    facts = topology.analyse_manifold(
        [[0, 1, 2], [0, 1, 3], [0, 1, 4]])
    assert facts["non_manifold_edges"] == 1
    assert GATE_LIBRARY["hand_is_manifold"].evaluate(
        {"hands": {"non_manifold_edges":
                   facts["non_manifold_edges"]}})["status"] == FAIL


# --------------------------------------------------------------------
# A spike is a vertex far from ITS OWN neighbours
# --------------------------------------------------------------------

def test_a_spike_is_measured_against_neighbours_not_the_origin():
    """v19908 was weighted 1.000 to LeftUpperArm -- a stranger to
    every mesh neighbour it has -- and it sat perfectly still in the
    A-posed master, because nothing deforms at rest."""
    positions = {0: [0, 0, 0], 1: [0.001, 0, 0],
                 2: [0.1835, 0, 0]}
    neighbours = {0: [1], 1: [0, 2], 2: [1]}
    facts = topology.analyse_spikes(positions, neighbours)
    assert facts["worst_incident_edge_mm"] == pytest.approx(182.5, abs=1)
    assert facts["spike_vertices"] == 2
    assert GATE_LIBRARY["no_spike_edge"].evaluate(
        {"hands": {"stray_worst_incident_edge_mm":
                   facts["worst_incident_edge_mm"]}})["status"] == FAIL


def test_a_far_away_but_well_connected_vertex_is_not_a_spike():
    """Distance from the origin is not the measurement."""
    positions = {0: [5.0, 0, 0], 1: [5.001, 0, 0]}
    neighbours = {0: [1], 1: [0]}
    facts = topology.analyse_spikes(positions, neighbours)
    assert facts["worst_incident_edge_mm"] == pytest.approx(1.0)
    assert facts["spike_vertices"] == 0


# --------------------------------------------------------------------
# Absent evidence stays absent
# --------------------------------------------------------------------

def test_a_block_that_was_not_measured_produces_no_fact():
    """Never a zeroed one: a gate reading a fact nobody measured must
    report UNMEASURED, not PASS."""
    facts = topology.analyse_hand({"positions": {}, "faces": []})
    assert "max_cross_digit_weight" not in facts
    assert "non_manifold_edges" not in facts
    assert "min_distal_gap_mm" not in facts


# --------------------------------------------------------------------
# The surface passing through itself
#
# Every mesh below is typed out by hand, which is the whole reason
# this arithmetic lives in `factory.motion` and not in the Blender
# module that supplies its broad phase.
# --------------------------------------------------------------------

def _two_sheets(z_of_second, tilt=1.0):
    """Two triangles, the second standing across the first.

    Vertices 0-2 lie flat in z=0; 3-5 form a blade whose base sits at
    `z_of_second` and which leans through the flat sheet when that is
    negative.
    """
    positions = {
        0: [0.0, 0.0, 0.0], 1: [0.02, 0.0, 0.0], 2: [0.0, 0.02, 0.0],
        3: [0.004, 0.004, z_of_second],
        4: [0.008, 0.004, z_of_second + tilt * 0.02],
        5: [0.006, 0.010, z_of_second + tilt * 0.02],
    }
    return {"faces": [[0, 1, 2], [3, 4, 5]], "positions": positions}


def test_two_triangles_that_cross_are_a_crossing():
    mesh = _two_sheets(-0.005)
    facts = topology.analyse_self_intersections(mesh["faces"],
                                                mesh["positions"])
    assert facts["self_intersections"] == 1
    assert facts["self_intersecting_faces"] == 2


def test_two_triangles_that_miss_are_not():
    mesh = _two_sheets(0.005)
    facts = topology.analyse_self_intersections(mesh["faces"],
                                                mesh["positions"])
    assert facts["self_intersections"] == 0


def test_a_pair_sharing_a_vertex_is_never_a_crossing():
    """Two triangles either share an index or they do not, and every
    welded seam on every hand shares one. Excluding them by distance
    instead would put a tolerance on a fact that has none."""
    positions = {0: [0.0, 0.0, 0.0], 1: [0.02, 0.0, 0.0],
                 2: [0.0, 0.02, 0.0], 3: [0.0, 0.0, 0.02]}
    facts = topology.analyse_self_intersections(
        [[0, 1, 2], [0, 1, 3]], positions)
    assert facts["self_intersections"] == 0


def test_the_overlap_is_how_deep_the_crossing_is():
    """A graze and a penetration are both crossings, and the depth is
    what tells a seam apart from a digit inside another digit."""
    shallow = _two_sheets(-0.0002)
    deep = _two_sheets(-0.01)
    a = topology.analyse_self_intersections(
        shallow["faces"], shallow["positions"])
    b = topology.analyse_self_intersections(
        deep["faces"], deep["positions"])
    assert a["self_intersections"] == b["self_intersections"] == 1
    assert (b["worst_self_intersection_overlap_mm"]
            > a["worst_self_intersection_overlap_mm"])


def test_a_coplanar_pair_is_the_named_blind_spot():
    """Two sheets lying exactly flat on one another overlap in AREA,
    and the interval test has nothing to measure. Answered 'no' on
    purpose, and said out loud rather than hidden."""
    positions = {0: [0.0, 0.0, 0.0], 1: [0.02, 0.0, 0.0],
                 2: [0.0, 0.02, 0.0],
                 3: [0.002, 0.002, 0.0], 4: [0.018, 0.002, 0.0],
                 5: [0.002, 0.018, 0.0]}
    assert topology.analyse_self_intersections(
        [[0, 1, 2], [3, 4, 5]], positions)["self_intersections"] == 0


# --------------------------------------------------------------------
# Two digits in the same space, and the crotch that is not one
# --------------------------------------------------------------------

def _digit_pair(z_of_second, fraction_a, fraction_b):
    """Two triangles owned by two different digits, each placed at a
    chosen fraction along its own digit."""
    mesh = _two_sheets(z_of_second)
    mesh["vertex_digit"] = {0: "Left:Index", 1: "Left:Index",
                            2: "Left:Index",
                            3: "Left:Middle", 4: "Left:Middle",
                            5: "Left:Middle"}
    mesh["vertex_fraction"] = {0: fraction_a, 1: fraction_a,
                               2: fraction_a,
                               3: fraction_b, 4: fraction_b,
                               5: fraction_b}
    return mesh


def test_two_digits_crossing_above_the_crotch_is_the_defect():
    mesh = _digit_pair(-0.005, 0.6, 0.6)
    facts = topology.analyse_self_intersections(
        mesh["faces"], mesh["positions"], mesh["vertex_digit"],
        vertex_fraction=mesh["vertex_fraction"])
    assert facts["cross_digit_self_intersections"] == 1
    assert facts["distal_cross_digit_self_intersections"] == 1
    assert facts["worst_distal_cross_digit_overlap_mm"] > 0
    assert GATE_LIBRARY["no_digit_interpenetration"].evaluate(
        {"hands": {"distal_cross_digit_self_intersections":
                   facts["distal_cross_digit_self_intersections"]}}
    )["status"] == FAIL


def test_the_same_crossing_through_the_crotch_is_a_hand():
    """Measured through the crotch, where digits are joined by
    construction, every hand ever modelled reads as welded -- and as
    self-intersecting, for exactly the same reason. Same cut
    `distal_gap` argues, same fraction."""
    mesh = _digit_pair(-0.005, 0.05, 0.05)
    facts = topology.analyse_self_intersections(
        mesh["faces"], mesh["positions"], mesh["vertex_digit"],
        vertex_fraction=mesh["vertex_fraction"])
    assert facts["cross_digit_self_intersections"] == 1
    assert facts["distal_cross_digit_self_intersections"] == 0
    assert GATE_LIBRARY["no_digit_interpenetration"].evaluate(
        {"hands": {"distal_cross_digit_self_intersections":
                   facts["distal_cross_digit_self_intersections"]}}
    )["status"] == PASS


def test_one_digit_folding_into_itself_is_not_interpenetration():
    """A crossing inside ONE digit is a crease, not two digits in the
    same space. The repaired master makes 21 of them at a fist; the
    gate that refused those would refuse every correct hand."""
    mesh = _two_sheets(-0.005)
    facts = topology.analyse_self_intersections(
        mesh["faces"], mesh["positions"],
        {index: "Left:Index" for index in range(6)},
        vertex_fraction={index: 0.6 for index in range(6)})
    assert facts["self_intersections"] == 1
    assert facts["cross_digit_self_intersections"] == 0
    assert facts["distal_cross_digit_self_intersections"] == 0


def test_the_gate_reads_zero_and_the_contract_requires_it():
    gate = GATE_LIBRARY["no_digit_interpenetration"]
    assert gate.kind == "eq" and gate.equals == 0
    assert gate.absolute and gate.absolute_why
    # A gate that names no build it fails proves nothing. This one
    # names the build that was promoted and rolled back.
    assert gate.fails_on == {"pc_wave3_c15_solved": 2}
    assert gate.evaluate({"hands": {}})["status"] == "UNMEASURED"


# --------------------------------------------------------------------
# Folding and losing volume without crossing anything
# --------------------------------------------------------------------

def _hinge(fold_deg):
    """Two triangles hinged on a shared edge, opened to `fold_deg`."""
    angle = math.radians(fold_deg)
    positions = {
        0: [0.0, 0.0, 0.0], 1: [0.0, 0.01, 0.0],
        2: [0.01, 0.0, 0.0],
        3: [0.01 * math.cos(angle), 0.0, 0.01 * math.sin(angle)],
    }
    return {"faces": [[0, 1, 2], [0, 3, 1]], "positions": positions}


def test_a_fold_is_measured_as_growth_from_rest():
    """The subtraction is what makes it usable, exactly as it is for
    the spike: a knuckle is a crease at rest and stays one."""
    rest = _hinge(180.0)
    posed = _hinge(2.0)
    facts = topology.analyse_creases(rest["faces"], rest["positions"],
                                     posed["positions"])
    assert facts["interior_edges_measured"] == 1
    assert facts["worst_crease_growth_deg"] > 120.0
    assert facts["creased_edges"] == 1


def test_a_surface_that_did_not_move_has_no_crease_growth():
    rest = _hinge(140.0)
    facts = topology.analyse_creases(rest["faces"], rest["positions"],
                                     rest["positions"])
    assert facts["worst_crease_growth_deg"] == pytest.approx(0.0,
                                                             abs=1e-6)
    assert facts["creased_edges"] == 0


def test_local_area_collapse_is_local():
    """A hand keeps its total area almost exactly while one digit is
    crushed flat, so the minimum per face is the measurement and a
    whole-mesh ratio is not."""
    rest = {0: [0.0, 0.0, 0.0], 1: [0.01, 0.0, 0.0],
            2: [0.0, 0.01, 0.0], 3: [0.02, 0.0, 0.0],
            4: [0.02, 0.01, 0.0]}
    posed = dict(rest)
    posed[2] = [0.0, 0.0002, 0.0]
    facts = topology.analyse_area_collapse(
        [[0, 1, 2], [1, 3, 4]], rest, posed)
    assert facts["faces_area_measured"] == 2
    assert facts["worst_face_area_ratio"] == pytest.approx(0.02,
                                                           abs=1e-6)
    assert facts["collapsed_faces"] == 1
    assert facts["worst_area_face"] == 0
