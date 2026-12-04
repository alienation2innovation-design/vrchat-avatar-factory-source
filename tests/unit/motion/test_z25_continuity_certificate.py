"""Clearance between evaluated frames, and what it is allowed to claim.

`analyse_collisions` measures triangle crossings at the instants that were
actually evaluated. Between two instants it says nothing, and no finite
set of samples ever will -- which is why `continuous_swept_proof` has
always been false and stays false.

What CAN be argued from the frames that exist is narrower and honest: if
two triangles are further apart at the start of an interval than the
furthest either can travel during it, they cannot meet inside it. That
needs three things this file pins:

* a triangle-to-triangle MINIMUM DISTANCE, which the repository did not
  have. `topology.triangle_overlap` answers how far a crossing extends and
  returns None for triangles that miss, so it carries no distance for
  exactly the pairs a clearance argument is about;
* the PIVOTS the pose actually turned about, reconstructed host-side and
  falsified against the probe's own recorded bone endpoints. The first
  reconstruction attempted here was wrong by tens of millimetres in a way
  that looked entirely plausible, so the check is not optional;
* a TRAVEL BOUND that is never smaller than the movement actually
  measured. A bound already violated at the sampled ends is not a bound.

The bound is where this certificate meets its limit, and the limit is
recorded rather than tuned away. `SUM_OVER_ALL_JOINTS` is the rule as
written into the z25 decisions; `MAX_OVER_CHAINS` is what the same
convexity premise implies and is never larger. Neither is close to the
movement actually measured, because the probe records no per-vertex bone
weights and so every vertex must be charged against every digit's chain.
"""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from factory.motion import pinchcontinuity as cont
from factory.motion import topology

REPO = pathlib.Path(__file__).resolve().parents[3]
CERTIFICATE = (REPO / "docs" / "r14" / "evidence" /
               "z25-evaluated-refinement" / "continuity-certificate.json")

UNIT = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]


def _shift(triangle, offset):
    return [tuple(point[i] + offset[i] for i in range(3))
            for point in triangle]


# ------------------------------------------------------------------
# DISTANCE, WHICH THE REPOSITORY DID NOT HAVE
# ------------------------------------------------------------------


def test_two_parallel_triangles_are_their_separation_apart():
    assert cont.triangle_distance(
        UNIT, _shift(UNIT, (0.0, 0.0, 4.0))) == pytest.approx(4.0)


def test_triangles_that_meet_are_zero_apart_not_none():
    """`triangle_overlap` returns None for a miss, so a clearance
    argument cannot be built on it."""
    crossing = [(0.5, 0.5, -1.0), (0.5, 0.5, 1.0), (2.0, 2.0, 0.0)]

    assert cont.triangle_distance(UNIT, crossing) == 0.0
    assert topology.triangle_overlap(
        UNIT, _shift(UNIT, (0.0, 0.0, 4.0))) is None


def test_the_closest_approach_can_be_edge_to_edge_not_vertex_to_vertex():
    """Vertex-only sampling under-reports; the edge pair is the answer."""
    left = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    right = [(5.0, -5.0, 3.0), (5.0, 5.0, 3.0), (5.0, 5.0, 9.0)]

    measured = cont.triangle_distance(left, right)
    vertex_only = min(
        math.dist(a, b) for a in left for b in right)

    assert measured == pytest.approx(3.0)
    assert vertex_only > measured


def test_a_coplanar_slide_is_zero_apart_where_the_crossing_test_is_blind():
    """The declared coplanar blind spot is the intersection method's; a
    distance does not share it."""
    coplanar = [(0.5, 0.1, 0.0), (1.5, 0.1, 0.0), (0.5, 0.6, 0.0)]

    assert cont.triangle_distance(UNIT, coplanar) == 0.0


def test_segment_distance_clamps_at_both_ends():
    # Parallel, offset by one.
    assert cont.segment_distance(
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)) == pytest.approx(1.0)
    # Skew, closest approach off both midpoints.
    assert cont.segment_distance(
        (0, 0, 0), (1, 0, 0),
        (0.5, -1, 2), (0.5, 1, 2)) == pytest.approx(2.0)
    # Beyond the end: the answer is an endpoint, not the infinite line.
    assert cont.segment_distance(
        (0, 0, 0), (1, 0, 0), (5, 0, 0), (6, 0, 0)) == pytest.approx(4.0)


def test_point_triangle_distance_uses_the_face_then_the_edge():
    assert cont.point_triangle_distance(
        (0.25, 0.25, 3.0), UNIT) == pytest.approx(3.0)
    assert cont.point_triangle_distance(
        (5.0, 0.0, 0.0), UNIT) == pytest.approx(4.0)


# ------------------------------------------------------------------
# THE PIVOTS THE POSE ACTUALLY TURNED ABOUT
# ------------------------------------------------------------------

_CHAIN = [
    ((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 90.0),
    ((10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 90.0),
]


def test_a_child_pivot_travels_with_its_parent():
    """The parent transform is AFFINE. Treating it as a rotation about
    the root gives a plausible answer tens of millimetres out, which is
    what the first attempt at this did."""
    pose = cont.chain_pose(_CHAIN, 1.0)

    assert pose["pivots"][0] == pytest.approx((0.0, 0.0, 0.0))
    # The first 90 degrees carries the second pivot from +x to +y.
    assert pose["pivots"][1] == pytest.approx((0.0, 10.0, 0.0), abs=1e-9)


def test_two_stacked_right_angles_fold_the_tip_back_on_itself():
    pose = cont.chain_pose(_CHAIN, 1.0)

    # (20,0,0) is 10 beyond the second pivot; after 90 + 90 it points -x.
    assert cont.place(pose, (20.0, 0.0, 0.0)) == pytest.approx(
        (-10.0, 10.0, 0.0), abs=1e-9)


def test_a_zero_axis_is_refused_rather_than_normalised_to_something():
    with pytest.raises(ValueError, match="finite and non-zero"):
        cont.rotation_about((0.0, 0.0, 0.0), 30.0)


def test_the_reconstruction_is_falsified_against_recorded_endpoints():
    chains = {"Thumb": [
        {"head_palm": {"F": 0.0, "S": 0.0, "N": 0.0}, "length_mm": 10.0,
         "tail_palm": {"F": 10.0, "S": 0.0, "N": 0.0}},
    ]}
    joints = {"Thumb": [((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 90.0)]}
    frames = [
        {"frac": 0.0, "controls": {
            "thumb_distal_tail_palm_mm": {"F": 10.0, "S": 0.0, "N": 0.0}}},
        {"frac": 1.0, "controls": {
            "thumb_distal_tail_palm_mm": {"F": 0.0, "S": 10.0, "N": 0.0}}},
    ]

    good = cont.verify_pivot_reconstruction(
        joints, frames, tolerance_mm=1e-6, rest_chains=chains)
    assert good["status"] == cont.PASS
    assert good["comparisons"] == 2

    frames[1]["controls"]["thumb_distal_tail_palm_mm"] = {
        "F": 0.0, "S": 9.0, "N": 0.0}
    bad = cont.verify_pivot_reconstruction(
        joints, frames, tolerance_mm=1e-6, rest_chains=chains)
    assert bad["status"] == cont.FAIL
    assert bad["worst_error_mm"] == pytest.approx(1.0)


def test_a_reconstruction_with_nothing_to_compare_against_stops():
    """Absence of a control is not agreement with it."""
    chains = {"Thumb": [
        {"head_palm": {"F": 0.0, "S": 0.0, "N": 0.0}, "length_mm": 10.0,
         "tail_palm": {"F": 10.0, "S": 0.0, "N": 0.0}}]}
    joints = {"Thumb": [((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 90.0)]}

    result = cont.verify_pivot_reconstruction(
        joints, [{"frac": 0.0, "controls": {}}], tolerance_mm=1e-6,
        rest_chains=chains)

    assert result["status"] == cont.STOP
    assert result["comparisons"] == 0


# ------------------------------------------------------------------
# THE TRAVEL BOUND
# ------------------------------------------------------------------


def _two_joint_hand():
    joints = {
        "Thumb": [((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 90.0)],
        "Index": [((0.0, 50.0, 0.0), (0.0, 0.0, 1.0), 90.0)],
    }
    start = {1: (10.0, 0.0, 0.0)}
    pose = cont.chain_pose(joints["Thumb"], 0.1)
    end = {1: cont.place(pose, (10.0, 0.0, 0.0))}
    return joints, start, end


def test_the_max_over_chains_bound_is_never_larger_than_the_declared_sum():
    joints, start, end = _two_joint_hand()

    summed = cont.vertex_displacement_bounds(
        joints, start, end, 0.0, 0.1, model=cont.SUM_OVER_ALL_JOINTS)
    chained = cont.vertex_displacement_bounds(
        joints, start, end, 0.0, 0.1, model=cont.MAX_OVER_CHAINS)

    assert chained[1] < summed[1]
    assert chained[1] > 0.0


def test_an_unknown_bound_model_is_refused_rather_than_defaulted():
    joints, start, end = _two_joint_hand()

    with pytest.raises(ValueError, match="unknown displacement bound"):
        cont.vertex_displacement_bounds(
            joints, start, end, 0.0, 0.1, model="whatever_certifies")


def test_the_bound_covers_the_movement_that_was_actually_measured():
    joints, start, end = _two_joint_hand()
    bounds = cont.vertex_displacement_bounds(joints, start, end, 0.0, 0.1)

    result = cont.falsify_displacement_bound(bounds, start, end)

    assert result["status"] == cont.PASS
    assert 0.0 < result["worst_measured_over_bound"] <= 1.0


def test_a_teleport_the_bound_cannot_explain_is_caught():
    """The falsifier's whole job: a bound already violated at the sampled
    ends is not a bound."""
    joints, start, _end = _two_joint_hand()
    teleported = {1: (10.0, 40.0, 0.0)}
    bounds = cont.vertex_displacement_bounds(
        joints, start, teleported, 0.0, 0.1)

    result = cont.falsify_displacement_bound(bounds, start, teleported)

    assert result["status"] == cont.FAIL
    assert result["violating_vertex_count"] == 1
    assert result["worst_measured_over_bound"] > 1.0


# ------------------------------------------------------------------
# THE INTERVAL VERDICT
# ------------------------------------------------------------------


def _sheet(offset, base=0):
    """Two triangles forming one flat quad, offset from the origin."""
    return [[base + 1, base + 2, base + 3], [base + 2, base + 3, base + 4]], {
        base + 1: (0.0 + offset[0], 0.0 + offset[1], offset[2]),
        base + 2: (4.0 + offset[0], 0.0 + offset[1], offset[2]),
        base + 3: (0.0 + offset[0], 4.0 + offset[1], offset[2]),
        base + 4: (4.0 + offset[0], 4.0 + offset[1], offset[2]),
    }


def _interval(separation_mm):
    lower_faces, lower = _sheet((0.0, 0.0, 0.0), base=0)
    upper_faces, upper = _sheet((0.0, 0.0, separation_mm), base=10)
    positions = {**lower, **upper}
    faces = lower_faces + upper_faces
    triangles = topology.triangulate(faces)
    joints = {"Thumb": [((0.0, 0.0, -100.0), (0.0, 0.0, 1.0), 1.0)]}
    return triangles, positions, joints


def test_a_pair_further_apart_than_either_can_travel_is_certified():
    triangles, positions, joints = _interval(60.0)

    row = cont.certify_interval(
        triangles, positions, positions, joints,
        frac_start=0.0, frac_end=1.0, allowed=lambda a, b: False)

    assert row["verdict"] == cont.CERTIFIED
    assert row["uncertified_pair_count"] == 0
    assert row["max_travel_bound_mm"] < 60.0


def test_a_pair_within_reach_of_each_other_is_uncertified_with_its_numbers():
    triangles, positions, joints = _interval(0.5)

    row = cont.certify_interval(
        triangles, positions, positions, joints,
        frac_start=0.0, frac_end=1.0, allowed=lambda a, b: False)

    assert row["verdict"] == cont.UNCERTIFIED
    assert row["uncertified_pair_count"] >= 1
    worst = row["uncertified_pairs"][0]
    assert worst["clearance_mm"] == pytest.approx(0.5)
    assert worst["travel_bound_mm"] > worst["clearance_mm"]


def test_an_exempt_pair_is_never_reported_as_uncertified():
    """The pads are MEANT to meet; a certificate that stopped on the
    intended contact would stop on success."""
    triangles, positions, joints = _interval(0.5)

    row = cont.certify_interval(
        triangles, positions, positions, joints,
        frac_start=0.0, frac_end=1.0, allowed=lambda a, b: True)

    assert row["verdict"] == cont.CERTIFIED
    assert row["forbidden_pairs_tested"] == 0


def test_a_trajectory_with_one_frame_stops_instead_of_passing_vacuously():
    subject = {"frames": [{"frac": 0.0, "positions_mm": {}}], "faces": []}

    result = cont.certify_trajectory(subject, {}, None)

    assert result["status"] == cont.STOP
    assert result["intervals"] == []


def test_a_failed_pivot_check_stops_the_whole_certificate():
    triangles, positions, joints = _interval(60.0)
    subject = {
        "faces": [[1, 2, 3], [2, 3, 4], [11, 12, 13], [12, 13, 14]],
        "vertex_region": {},
        "frames": [{"frac": 0.0, "positions_mm": positions},
                   {"frac": 1.0, "positions_mm": positions}],
    }
    del triangles

    result = cont.certify_trajectory(
        subject, joints, None,
        pivot_check={"status": cont.FAIL, "worst_error_mm": 39.6})

    assert result["status"] == cont.STOP


def test_the_pad_pair_and_the_collar_are_the_only_contacts_allowed():
    faces = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]]
    triangles = topology.triangulate(faces)
    regions = {}
    for vertex in (1, 2, 3):
        regions[vertex] = "thumb_pad"
    for vertex in (4, 5, 6):
        regions[vertex] = "index_pad"
    for vertex in (7, 8, 9):
        regions[vertex] = "palm"
    for vertex in (10, 11, 12):
        regions[vertex] = "thumb_body"
    allowance = {"collars": {"thumb": {"triangle_keys": [[7, 8, 9],
                                                         [10, 11, 12]]}}}

    allowed = cont.forbidden_pair_filter(triangles, regions, allowance)

    assert allowed(0, 1) is True      # thumb pad against index pad
    assert allowed(2, 3) is True      # both inside the thumb collar
    assert allowed(0, 2) is False     # a pad against the palm
    assert allowed(0, 3) is False     # a pad against thumb body


# ------------------------------------------------------------------
# THE COMMITTED CERTIFICATE
# ------------------------------------------------------------------


def test_the_committed_certificate_carries_its_premise_and_its_limit():
    document = json.loads(CERTIFICATE.read_bytes())

    assert document["schema"] == "af-z25-continuity-certificate/1"
    assert document["candidate_sha256"] == (
        "6071c3ee54837bc4c3b43c78d696280b20041b594b7884215dd66841a7b6bec1")
    assert document["bilateral_derivation"] == "INDEPENDENT"
    assert document["coplanar_blind_spot"] is False
    assert "not produced" in document["not_a_swept_proof"]
    # R3 CLOSED THE RECORDING GAP, so the certificate no longer reports
    # one: the modifier settings, the whole stack and the per-vertex
    # weights are recorded, and the re-skinner that uses them is
    # falsified frame by frame before any bound rests on it.
    assert any("are now RECORDED" in row for row in document["assumptions"])
    assert document["bound_model"] == "weighted_max_over_carrying_chains"
    assert len(document["deform_probe_sha256"]) == 64
    facts = document["deformation_facts"]
    assert facts["use_deform_preserve_volume"] is False
    assert facts["use_bone_envelopes"] is False
    assert facts["use_vertex_groups"] is True
    assert facts["modifiers_after_armature"] == []

    # MEASURED, and the certificate does not hide it: not one interval
    # certifies. The bound is valid on every one of them -- no measured
    # displacement violates it -- and still far too loose to be worth
    # anything, because the probe records no per-vertex bone weights so
    # every vertex must be charged against every digit's chain.
    assert document["status"] == cont.FAIL
    for side in ("Left", "Right"):
        row = document["sides"][side]
        # STILL zero, and now for ONE reason rather than two: the
        # candidate interpenetrates in the forbidden class at the collar.
        # No bound and no subdivision separates a pair already meeting.
        assert row["certified"] == 0
        assert row["bound_source"] == "measured per-vertex deform weights"
        assert row["reskin_falsifier"]["status"] == cont.PASS
        assert row["reskin_falsifier"]["disagreeing_vertex_count"] == 0
        assert row["reskin_falsifier"]["worst_error_mm"] <= 0.001418
        assert row["pivot_reconstruction"]["status"] == cont.PASS
        assert row["pivot_reconstruction"]["worst_error_mm"] <= 0.001418
        assert row["interval_count"] == row["certified"] + row["uncertified"]
        for interval in row["intervals"]:
            falsifier = interval["displacement_bound_falsifier"]
            assert falsifier["status"] == cont.PASS
            assert falsifier["violating_vertex_count"] == 0
            # The bound is valid and LOOSE, and the record says by how
            # much rather than leaving a reader to assume it was tight.
            assert (interval["max_measured_movement_mm"] <
                    interval["max_travel_bound_mm"])
            assert (interval["max_travel_bound_mm"] <=
                    interval["max_travel_bound_declared_sum_mm"])


# ------------------------------------------------------------------
# HOST-SIDE SUBDIVISION -- WHAT THE RECORDED WEIGHTS BOUGHT
# ------------------------------------------------------------------
# Measured on the 8.4.0 Left hand at the rest frame: narrowing the
# interval 16x took the bound from 6.1631 mm to 0.3843 mm and the
# bound-limited pairs from 11,206 to 82, with zero interpenetrating pairs
# throughout. Depth now costs arithmetic instead of a Blender lease.


def _subdiv_world(separation_mm, *, travel_mm):
    """Two sheets `separation_mm` apart, on a hinge that moves them
    `travel_mm` over the whole interval."""
    triangles, positions, _ = _interval(separation_mm)
    joints = {"Thumb": [((0.0, 0.0, -1000.0), (0.0, 0.0, 1.0),
                         math.degrees(travel_mm / 1000.0))]}
    return triangles, positions, joints


def test_subdivision_certifies_an_interval_a_single_step_could_not():
    triangles, positions, joints = _subdiv_world(2.0, travel_mm=3.0)

    def bounds(pos, start, end):
        return cont.vertex_displacement_bounds(joints, pos, pos, start, end)

    coarse = cont.certify_by_subdivision(
        triangles, [{"frac": 0.0, "positions_mm": positions},
                    {"frac": 1.0, "positions_mm": positions}],
        joints, allowed=lambda a, b: False, bounds_provider=bounds,
        reskin=lambda frac: positions, max_depth=0)
    deep = cont.certify_by_subdivision(
        triangles, [{"frac": 0.0, "positions_mm": positions},
                    {"frac": 1.0, "positions_mm": positions}],
        joints, allowed=lambda a, b: False, bounds_provider=bounds,
        reskin=lambda frac: positions, max_depth=5)

    assert coarse["status"] == cont.FAIL
    assert deep["status"] == cont.PASS
    assert deep["intervals_certified"] == 1
    assert deep["intervals"][0]["depth_used"] > 0
    assert coarse["bound_limited_remaining"] > 0
    assert deep["bound_limited_remaining"] == 0


def test_subdivision_never_separates_a_pair_that_already_meets():
    """Depth narrows a bound. It cannot un-intersect two triangles, and
    saying otherwise would certify a candidate that interpenetrates."""
    triangles, positions, joints = _subdiv_world(0.0, travel_mm=3.0)

    def bounds(pos, start, end):
        return cont.vertex_displacement_bounds(joints, pos, pos, start, end)

    result = cont.certify_by_subdivision(
        triangles, [{"frac": 0.0, "positions_mm": positions},
                    {"frac": 1.0, "positions_mm": positions}],
        joints, allowed=lambda a, b: False, bounds_provider=bounds,
        reskin=lambda frac: positions, max_depth=8)

    assert result["status"] == cont.FAIL
    assert result["interpenetrating_remaining"] > 0
    assert result["bound_limited_remaining"] == 0


def test_subdivision_reports_that_its_frames_came_from_the_host():
    triangles, positions, joints = _subdiv_world(60.0, travel_mm=1.0)

    def bounds(pos, start, end):
        return cont.vertex_displacement_bounds(joints, pos, pos, start, end)

    result = cont.certify_by_subdivision(
        triangles, [{"frac": 0.0, "positions_mm": positions},
                    {"frac": 1.0, "positions_mm": positions}],
        joints, allowed=lambda a, b: False, bounds_provider=bounds,
        reskin=lambda frac: positions, max_depth=2)

    assert result["frames_are_host_generated"] is True
    assert result["status"] == cont.PASS
