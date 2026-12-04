"""Z3 — the shoulder-candidate operator, proved off Blender.

Everything here runs without `bpy`. The point is that the operator's
arithmetic — which candidate moves what, by how much, and what it
refuses — is established before a single frame is rendered, and that
each refusal is exercised by an instrument that can also say yes.
"""
from __future__ import annotations

import math

import pytest

from blender_scripts.authoring.motion import region_contract as rc
from blender_scripts.authoring.motion import shoulder_candidates as sc


# ---------------------------------------------------------------------
# The forbidden operations, refused by name rather than by prose.
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(sc.FORBIDDEN_OPERATIONS))
def test_every_forbidden_operation_is_refused_by_name(name):
    with pytest.raises(sc.ShoulderCandidateError) as excinfo:
        sc.refuse_forbidden_operation(name)
    assert name in str(excinfo.value)


def test_the_operator_this_lane_actually_uses_is_not_refused():
    """A gate that refuses everything has not been tested."""
    assert sc.refuse_forbidden_operation(
        "shoulder_girdle_coronal_rotation_about_root") == (
        "shoulder_girdle_coronal_rotation_about_root")


def test_the_negative_control_is_named_in_the_refusal():
    message = sc.FORBIDDEN_OPERATIONS["uniform_radial_redistribution"]
    assert "s3_armvolume.py:226-227" in message


def test_the_generic_humanoid_deficit_is_refused_as_a_translation():
    with pytest.raises(sc.ShoulderCandidateError) as excinfo:
        sc.refuse_translation_magnitude(sc.GENERIC_HUMANOID_DEFICIT_MM)
    assert "243.427" in str(excinfo.value)


def test_a_candidate_sized_move_is_allowed():
    assert sc.refuse_translation_magnitude(24.0) == 24.0


def test_the_deficit_is_unreachable_by_the_mechanism_not_merely_large():
    """A 126.6 mm coronal lever cannot lift a joint 243.427 mm at any
    angle. The generic humanoid number is not an aggressive instruction;
    it is not an instruction this mechanism can carry out at all."""
    with pytest.raises(sc.ShoulderCandidateError) as excinfo:
        sc.elevation_deg_for_rise(sc.GENERIC_HUMANOID_DEFICIT_MM,
                                  sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    assert "unreachable" in str(excinfo.value)
    assert sc.max_rise_for_lever(
        sc.CLAVICLE_ROOT_MM, sc.JOINT_MM) < sc.GENERIC_HUMANOID_DEFICIT_MM


def test_the_lever_is_the_coronal_projection_not_the_bone_length():
    """Using the 3D length and assuming a horizontal start is wrong by a
    measurable amount, and the build job would have reported the
    discrepancy without being able to explain it."""
    radius, start = sc.lever(sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    assert radius < sc.CLAVICLE_LENGTH_MM
    assert radius == pytest.approx(126.6459, abs=1e-3)
    # the clavicle does not start horizontal: it sits 1.4265 mm low,
    # which is the Shoulder/UpperArm separation seen from the side
    assert start < 0.0
    naive = math.degrees(math.asin(24.0 / sc.CLAVICLE_LENGTH_MM))
    exact = sc.elevation_deg_for_rise(24.0, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    assert abs(exact - naive) > 0.05


# ---------------------------------------------------------------------
# The rotation. Sign, pivot, and the identity at zero.
# ---------------------------------------------------------------------


def test_zero_rotation_is_exactly_the_identity():
    assert sc.coronal_rotation(0.0, 1) == sc.identity4()


def test_the_left_shoulder_goes_UP_and_the_right_one_does_too():
    """A sign error here lowers the shoulder it was asked to raise."""
    pivot = (0.0788, 0.0390, 1.1977)
    for side_sign, joint_x in ((1, 0.2055), (-1, -0.2055)):
        rot = sc.about_pivot(sc.coronal_rotation(10.0, side_sign), pivot)
        joint = (joint_x, 0.0526, 1.1962)
        moved = sc.apply4(rot, joint)
        assert moved[2] > joint[2], (side_sign, moved)
        # and it draws very slightly medial, never lateral
        assert abs(moved[0]) < abs(joint[0])


def test_the_pivot_itself_never_moves():
    pivot = (0.0788, 0.0390, 1.1977)
    rot = sc.about_pivot(sc.coronal_rotation(17.0, 1), pivot)
    moved = sc.apply4(rot, pivot)
    assert moved == pytest.approx(pivot, abs=1e-12)


def test_the_rotation_preserves_length_from_the_pivot():
    pivot = (0.0, 0.0, 1.2)
    point = (0.25, 0.05, 1.31)
    rot = sc.about_pivot(sc.coronal_rotation(13.0, 1), pivot)
    moved = sc.apply4(rot, point)
    before = math.dist(point, pivot)
    after = math.dist(moved, pivot)
    assert after == pytest.approx(before, abs=1e-12)


def test_elevation_angle_and_rise_are_inverses():
    radius, start = sc.lever(sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    for rise in (0.0, 5.0, 12.0, 24.0, 34.0, 120.0):
        theta = sc.elevation_deg_for_rise(rise, sc.CLAVICLE_ROOT_MM,
                                          sc.JOINT_MM)
        got = radius * (math.sin(start + math.radians(theta))
                        - math.sin(start))
        assert got == pytest.approx(rise, abs=1e-9)


@pytest.mark.parametrize("side_sign", (1, -1))
@pytest.mark.parametrize("rise", (12.0, 24.0, 34.0))
def test_the_measured_clavicle_really_does_lift_the_joint_by_the_ask(
        side_sign, rise):
    """The angle is applied about the measured root and MEASURED BACK.

    Both sides, because a mirrored sign error raises one shoulder and
    lowers the other and a front view of a symmetric board is exactly
    where that would hide.
    """
    pivot = tuple(c * side_sign if i == 0 else c
                  for i, c in enumerate(sc.CLAVICLE_ROOT_MM))
    joint = tuple(c * side_sign if i == 0 else c
                  for i, c in enumerate(sc.JOINT_MM))
    theta = sc.elevation_deg_for_rise(rise, pivot, joint)
    rot = sc.about_pivot(sc.coronal_rotation(theta, side_sign), pivot)
    moved = sc.apply4(rot, joint)
    assert moved[2] - joint[2] == pytest.approx(rise, abs=1e-9)


# ---------------------------------------------------------------------
# Counter-translation: the reason `c4-swing` exists.
# ---------------------------------------------------------------------


def test_counter_translation_keeps_the_arm_direction_but_moves_the_joint():
    pivot = (0.0788, 0.0390, 1.1977)
    joint = (0.2055, 0.0526, 1.1962)
    wrist = (0.7649, -0.0669, 1.1962)
    pair = sc.girdle_transforms(11.0, pivot, joint, 1,
                                counter_translate=True)
    joint_after = sc.apply4(pair["shoulder"], joint)
    wrist_after = sc.apply4(pair["arm"], wrist)
    joint_via_arm = sc.apply4(pair["arm"], joint)
    # the joint arrives at the same place either way
    assert joint_via_arm == pytest.approx(joint_after, abs=1e-12)
    # and the arm's direction is untouched, because it is a translation
    before = [wrist[i] - joint[i] for i in range(3)]
    after = [wrist_after[i] - joint_after[i] for i in range(3)]
    assert after == pytest.approx(before, abs=1e-12)


def test_without_counter_translation_the_arm_swings_and_the_rest_pose_tilts():
    pivot = (0.0788, 0.0390, 1.1977)
    joint = (0.2055, 0.0526, 1.1962)
    wrist = (0.7649, -0.0669, 1.1962)
    pair = sc.girdle_transforms(11.0, pivot, joint, 1,
                                counter_translate=False)
    joint_after = sc.apply4(pair["shoulder"], joint)
    wrist_after = sc.apply4(pair["arm"], wrist)
    direction = [wrist_after[i] - joint_after[i] for i in range(3)]
    elevation = math.degrees(math.asin(
        direction[2] / math.dist(wrist_after, joint_after)))
    # NOT exactly 11 deg, and the difference is real rather than
    # numerical: the arm is not purely lateral, it carries a -0.1195 m
    # anterior component that a coronal rotation does not lift, so the
    # arm's ELEVATION rises by slightly less than the girdle turns.
    before = [wrist[i] - joint[i] for i in range(3)]
    expected = math.degrees(math.asin(
        before[0] * math.sin(math.radians(11.0)) / math.dist(wrist, joint)))
    assert elevation == pytest.approx(expected, abs=1e-9)
    assert elevation < 11.0
    # THIS IS THE COST c4-swing exists to show: the rest pose is no
    # longer a T-pose.
    assert elevation > 10.0


# ---------------------------------------------------------------------
# Linear blend skinning and the freeze gate.
# ---------------------------------------------------------------------


def test_lbs_with_no_limb_weight_is_the_identity():
    rot = sc.about_pivot(sc.coronal_rotation(20.0, 1), (0.0, 0.0, 1.2))
    blended = sc.lbs_blend({"LeftShoulder": rot}, {})
    assert blended == sc.identity4()


def test_lbs_fully_weighted_to_one_bone_is_that_bone_exactly():
    rot = sc.about_pivot(sc.coronal_rotation(20.0, 1), (0.0, 0.0, 1.2))
    blended = sc.lbs_blend({"LeftShoulder": rot}, {"LeftShoulder": 1.0})
    for row_a, row_b in zip(blended, rot):
        assert row_a == pytest.approx(row_b, abs=1e-12)


def test_a_partial_weight_is_completed_with_the_identity_not_renormalised():
    """Renormalising would move a vertex that only PARTLY belongs."""
    rot = sc.about_pivot(sc.coronal_rotation(20.0, 1), (0.0, 0.0, 1.2))
    blended = sc.lbs_blend({"LeftShoulder": rot}, {"LeftShoulder": 0.5})
    point = (0.3, 0.0, 1.35)
    half = sc.apply4(blended, point)
    full = sc.apply4(rot, point)
    for i in range(3):
        assert half[i] == pytest.approx(
            0.5 * full[i] + 0.5 * point[i], abs=1e-12)


def test_the_gate_is_exactly_zero_at_and_below_the_contract_floor():
    assert sc.gate_factor(0.0) == 0.0
    assert sc.gate_factor(rc.BUFFER_LIMB_WEIGHT_FLOOR) == 0.0
    assert sc.gate_factor(rc.BUFFER_LIMB_WEIGHT_FLOOR - 1e-9) == 0.0


def test_the_gate_is_exactly_one_at_and_above_the_mutable_line():
    assert sc.gate_factor(rc.MUTABLE_LIMB_WEIGHT) == 1.0
    assert sc.gate_factor(1.0) == 1.0


def test_the_gate_is_monotone():
    values = [sc.gate_factor(i / 200.0) for i in range(201)]
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_the_gate_is_flat_to_second_order_at_the_floor():
    """This is what keeps a frozen vertex's NORMAL inside tolerance.

    The freeze checks immutable-region normals against a 1e-6 dot
    tolerance, and a frozen vertex sharing a face with a moved one has
    its normal changed however small the move is. A LINEAR ramp would
    give the first moving vertices a first-order displacement; the
    smootherstep gives them a fifth-order one.
    """
    just_inside = rc.BUFFER_LIMB_WEIGHT_FLOOR + 0.001
    linear = (just_inside - rc.BUFFER_LIMB_WEIGHT_FLOOR) / (
        rc.MUTABLE_LIMB_WEIGHT - rc.BUFFER_LIMB_WEIGHT_FLOOR)
    assert sc.gate_factor(just_inside) < linear / 1000.0


def test_a_vertex_the_contract_freezes_is_not_moved_by_the_gate():
    """Z2-A measured 85 immutable vertices moving up to 0.285 mm on limb
    weights of 0.0197 and below, while the weaker explainability test
    reported zero unexplained. Plain LBS does that; this gate does not.
    """
    rot = sc.about_pivot(sc.coronal_rotation(11.0, 1), (0.0788, 0.039, 1.1977))
    blended = sc.lbs_blend({"LeftShoulder": rot}, {"LeftShoulder": 0.0197})
    point = (0.25, 0.05, 1.30)
    plain = math.dist(sc.apply4(blended, point), point) * 1000.0
    gated = math.dist(
        sc.gated_displacement(blended, point, 0.0197), (0.0, 0.0, 0.0)) * 1000.0
    assert plain > rc.IMMUTABLE_MAX_DISPLACEMENT_MM
    assert gated == 0.0


def test_a_mutable_vertex_gets_the_whole_rigid_move():
    rot = sc.about_pivot(sc.coronal_rotation(11.0, 1), (0.0788, 0.039, 1.1977))
    blended = sc.lbs_blend({"LeftShoulder": rot}, {"LeftShoulder": 1.0})
    point = (0.25, 0.05, 1.30)
    gated = sc.gated_displacement(blended, point, 1.0)
    expected = [sc.apply4(rot, point)[i] - point[i] for i in range(3)]
    assert list(gated) == pytest.approx(expected, abs=1e-12)


def test_the_gate_alone_overruns_the_contract_in_the_middle_of_the_buffer():
    """THE REASON THE CLAMP EXISTS, kept as a test rather than a memory.

    Smootherstep runs ABOVE the contract's linear grading through the
    middle of the buffer, so the gate on its own is not enough. This was
    found here, before any mesh was touched.
    """
    theta = sc.elevation_deg_for_rise(24.0, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    pair = sc.girdle_transforms(theta, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM, 1)
    point = (280.0, 50.0, 1330.0)
    share = 0.66
    blended = sc.lbs_blend({"LeftShoulder": pair["shoulder"]},
                           {"LeftShoulder": share})
    ungated = math.dist(sc.gated_displacement(blended, point, share),
                        (0.0, 0.0, 0.0))
    assert ungated > rc.allowed_displacement_mm(rc.BUFFER, share)


def test_a_buffer_vertex_stays_inside_its_graded_allowance():
    """The contract grades the buffer allowance by limb weight; the
    displacement has to fit under it at every share, not only at the
    ends, and for a point far enough out to be able to break it."""
    theta = sc.elevation_deg_for_rise(24.0, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    pair = sc.girdle_transforms(theta, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM, 1)
    for point in ((280.0, 50.0, 1330.0), (200.0, 40.0, 1250.0),
                  (400.0, 20.0, 1300.0)):
        for i in range(1, 99):
            share = i / 100.0
            if share < rc.BUFFER_LIMB_WEIGHT_FLOOR:
                continue
            blended = sc.lbs_blend(
                {"LeftShoulder": pair["shoulder"]}, {"LeftShoulder": share})
            allowed = rc.allowed_displacement_mm(rc.BUFFER, share)
            moved = math.dist(
                sc.gated_displacement(blended, point, share, allowed),
                (0.0, 0.0, 0.0))
            assert moved <= allowed + 1e-9, (point, share, moved, allowed)


def test_an_immutable_allowance_is_treated_as_no_movement_at_all():
    """0.01 mm of licence is not a licence; the gate is already zero
    there and the clamp must not reintroduce a move."""
    theta = sc.elevation_deg_for_rise(24.0, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    pair = sc.girdle_transforms(theta, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM, 1)
    blended = sc.lbs_blend({"LeftShoulder": pair["shoulder"]},
                           {"LeftShoulder": 0.0197})
    moved = sc.gated_displacement(
        blended, (280.0, 50.0, 1330.0), 0.0197,
        rc.allowed_displacement_mm(rc.IMMUTABLE, 0.0197))
    assert moved == (0.0, 0.0, 0.0)


def test_the_contract_cap_is_derived_from_the_contract():
    cap = sc.max_rise_under_contract(sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    theta = sc.elevation_deg_for_rise(cap, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    chord = sc.arm_chord_mm(theta, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    assert chord == pytest.approx(rc.BUFFER_MAX_DISPLACEMENT_MM, abs=1e-6)


def test_the_contract_cap_is_far_below_the_generic_humanoid_deficit():
    assert sc.max_rise_under_contract(
        sc.CLAVICLE_ROOT_MM, sc.JOINT_MM) < 40.0
    assert sc.GENERIC_HUMANOID_DEFICIT_MM > 240.0


# ---------------------------------------------------------------------
# The clavicle's measured hip reach, and the guard that answers it.
# ---------------------------------------------------------------------


def test_the_guard_is_zero_at_the_hips_and_one_at_the_spine_root():
    lo, hi = 1047.007, 1163.571                     # measured landmarks
    assert sc.shoulder_guard_factor(984.4, lo, hi) == 0.0
    assert sc.shoulder_guard_factor(lo, lo, hi) == 0.0
    assert sc.shoulder_guard_factor(hi, lo, hi) == 1.0
    assert sc.shoulder_guard_factor(1319.4, lo, hi) == 1.0


def test_the_guard_leaves_the_whole_arm_band_at_full_strength():
    """The arm occupies z 1131-1240 at rest. If the guard reached it, the
    axilla would tear away from the limb above it."""
    lo, hi = 1047.007, 1163.571
    for z in (1180.0, 1196.2385, 1240.0, 1300.0):
        assert sc.shoulder_guard_factor(z, lo, hi) == 1.0


def test_the_guard_is_monotone_and_smooth():
    lo, hi = 1047.007, 1163.571
    values = [sc.shoulder_guard_factor(lo + i * (hi - lo) / 100.0, lo, hi)
              for i in range(101)]
    assert all(b >= a for a, b in zip(values, values[1:]))
    assert values[1] < 0.01 and values[-2] > 0.99


def test_the_guard_kills_the_hip_move_and_keeps_the_shoulder_move():
    """The whole point, as arithmetic: same rotation, same weight, two
    heights, and only the wrong one is stopped."""
    lo, hi = 1047.007, 1163.571
    theta = sc.elevation_deg_for_rise(24.0, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM)
    pair = sc.girdle_transforms(theta, sc.CLAVICLE_ROOT_MM, sc.JOINT_MM, 1)
    hip = (239.54, 150.273, 986.394)                # measured, weight 0.825
    cap = (274.138, 20.0, 1331.509)                 # the crest station
    for point, expected_move in ((hip, False), (cap, True)):
        share = 0.825
        factor = sc.shoulder_guard_factor(point[2], lo, hi)
        weights = {"LeftShoulder": share * factor}
        blended = sc.lbs_blend({"LeftShoulder": pair["shoulder"]}, weights)
        moved = math.dist(
            sc.gated_displacement(blended, point, share), (0.0, 0.0, 0.0))
        assert (moved > 1.0) is expected_move, (point, moved)


def test_the_guarded_candidates_pair_with_unguarded_twins():
    """The board attributes a difference only when exactly one thing
    differs between two columns."""
    guarded = [c["id"] for c in sc.candidates() if c.get("shoulder_guard")]
    assert guarded == ["c5-guarded", "c6-guarded-cap"]
    for guarded_id, twin_id in (("c5-guarded", "c2-crest"),
                                ("c6-guarded-cap", "c3-contract-cap")):
        a = sc.candidate_by_id(guarded_id)
        b = sc.candidate_by_id(twin_id)
        assert a["rise_mm"] == b["rise_mm"]
        assert a["theta_deg"] == b["theta_deg"]
        assert a["counter_translate"] == b["counter_translate"]
        assert b.get("shoulder_guard") is None


def test_the_guarded_candidate_is_c2_with_exactly_one_difference():
    c2 = sc.candidate_by_id("c2-crest")
    c5 = sc.candidate_by_id("c5-guarded")
    assert c5["rise_mm"] == c2["rise_mm"]
    assert c5["theta_deg"] == c2["theta_deg"]
    assert c5["counter_translate"] == c2["counter_translate"]
    assert c2.get("shoulder_guard") is None


# ---------------------------------------------------------------------
# Bideltoid: a band, and deliberately no midpoint.
# ---------------------------------------------------------------------


def test_bideltoid_bands():
    assert sc.bideltoid_verdict(598.646)["band"] == "ABOVE_PRIMARY"
    assert sc.bideltoid_verdict(530.0)["band"] == "IN_BAND"
    assert sc.bideltoid_verdict(534.2)["band"] == "IN_BAND"
    assert sc.bideltoid_verdict(523.5)["band"] == "IN_BAND"
    assert sc.bideltoid_verdict(500.0)["band"] == "BELOW_LOWER_BOUNDARY"


def test_an_absent_bideltoid_is_UNMEASURED_and_not_a_pass():
    verdict = sc.bideltoid_verdict(None)
    assert verdict["band"] == "UNMEASURED"
    assert verdict["value_mm"] is None


def test_no_midpoint_is_ever_reported():
    verdict = sc.bideltoid_verdict(528.85)          # the forbidden midpoint
    assert "no_midpoint" in verdict
    assert verdict["primary_mm"] == 534.2
    assert verdict["lower_boundary_mm"] == 523.5


def test_the_shipped_master_is_ABOVE_the_primary_target_not_below_it():
    """The campaign's stated failure mode is 'too narrow'. On the width
    axis, in the pose the target is defined in, it is not."""
    verdict = sc.bideltoid_verdict(598.646)
    assert verdict["band"] == "ABOVE_PRIMARY"
    assert verdict["delta_to_primary_mm"] == pytest.approx(64.446)


# ---------------------------------------------------------------------
# The candidates themselves.
# ---------------------------------------------------------------------


def test_there_is_a_null_candidate_and_exactly_one():
    nulls = [c for c in sc.candidates() if c.get("is_null")]
    assert len(nulls) == 1
    assert nulls[0]["rise_mm"] == 0.0
    assert nulls[0]["theta_deg"] == 0.0


def test_every_candidate_states_a_value_for_all_eight_elements():
    for candidate in sc.candidates():
        document = sc.candidate_document(candidate)
        assert tuple(document["moves"]) == sc.ELEMENTS


def test_a_candidate_that_omits_an_element_is_refused():
    broken = dict(sc.candidate_by_id("c2-crest"))
    broken["moves"] = {k: v for k, v in broken["moves"].items()
                       if k != "axilla_construction"}
    with pytest.raises(sc.ShoulderCandidateError) as excinfo:
        sc.candidate_document(broken)
    assert "axilla_construction" in str(excinfo.value)


def test_no_candidate_moves_the_clavicle_root():
    """Z2-A's operational consequence, asserted rather than remembered:
    'the authoring stages after this lane must not spend themselves
    re-rooting the clavicle.'"""
    for candidate in sc.candidates():
        assert candidate["moves"]["clavicle_root_placement"]["dz_mm"] == 0.0


def test_no_candidate_touches_the_weights():
    for candidate in sc.candidates():
        move = candidate["moves"]["shoulder_upper_arm_weights"]
        assert move.get("amount_mm", 0.0) == 0.0
        assert move.get("dz_mm", 0.0) == 0.0


def test_no_candidate_exceeds_the_translation_bound():
    for candidate in sc.candidates():
        sc.refuse_translation_magnitude(candidate["rise_mm"])


def test_every_candidate_says_what_it_deliberately_did_not_move():
    for candidate in sc.candidates():
        assert candidate["deliberately_unchanged"]


def test_every_candidate_carries_evidence_with_a_source():
    for candidate in sc.candidates():
        evidence = candidate["evidence"]
        assert evidence["kind"]
        assert evidence["statement"]
        assert evidence["sources"]


def test_it_looked_better_is_not_evidence():
    kinds = {c["evidence"]["kind"] for c in sc.candidates()}
    assert "PREFERENCE" not in kinds
    for candidate in sc.candidates():
        assert "looked better" not in candidate["evidence"]["statement"]


def test_the_candidates_are_distinguishable_by_digest():
    digests = {sc.digest_document(sc.candidate_document(c))
               for c in sc.candidates()}
    assert len(digests) == len(sc.candidates())


def test_two_candidates_differ_only_in_the_counter_translation():
    """c2 and c4 are the same magnitude and a different mechanism, which
    is what makes the board able to attribute the difference."""
    c2 = sc.candidate_by_id("c2-crest")
    c4 = sc.candidate_by_id("c4-swing")
    assert c2["rise_mm"] == c4["rise_mm"]
    assert c2["counter_translate"] is True
    assert c4["counter_translate"] is False


def test_the_contract_cap_candidate_really_sits_at_the_cap():
    c3 = sc.candidate_by_id("c3-contract-cap")
    assert c3["rise_mm"] == pytest.approx(
        sc.max_rise_under_contract(sc.CLAVICLE_ROOT_MM, sc.JOINT_MM),
        abs=5e-4)


def test_candidates_are_ordered_smallest_first_after_the_null():
    rises = [c["rise_mm"] for c in sc.candidates()[1:4]]
    assert rises == sorted(rises)


# ---------------------------------------------------------------------
# Poses and frames.
# ---------------------------------------------------------------------


def test_five_poses_are_rendered():
    assert len(sc.POSE_ORDER) == 5
    for pose_id in sc.POSE_ORDER:
        assert pose_id in sc.POSE_LIBRARY


def test_the_pose_substitution_is_declared_not_quiet():
    substitution = sc.POSE_SUBSTITUTION
    assert "90-degree abduction" in substitution["asked_for"]
    assert "abduction_90" not in substitution["rendered"]
    assert "abduction_45" in substitution["rendered"]
    assert "REST IS THE T-POSE" in substitution["change"]


def test_the_tpose_is_the_rest_pose_and_strikes_nothing():
    assert sc.POSE_LIBRARY["tpose"]["moves"] == ()


def test_the_hang_pose_is_the_committed_one_verbatim():
    """Every committed `sil_*` record is this pose. If these angles drift
    the lane stops being comparable with its own campaign's evidence."""
    moves = dict((m[0], m[2]) for m in sc.POSE_LIBRARY["arms_down"]["moves"])
    assert moves == {"UpperArm": 75.0, "LowerArm": 6.0}
    for move in sc.POSE_LIBRARY["arms_down"]["moves"]:
        assert move[1] == (0.0, 1.0, 0.0)


def test_every_pose_carries_its_provenance():
    for pose_id in sc.POSE_ORDER:
        assert sc.POSE_LIBRARY[pose_id]["provenance"]


def test_render_keys_are_unique_and_complete():
    cids = [c["id"] for c in sc.candidates()]
    frames = sc.expected_frames(cids)
    assert len(frames) == len(set(frames))
    assert len(frames) == len(cids) * len(sc.POSE_ORDER) * len(sc.VIEW_ORDER)


def test_an_unknown_pose_or_view_cannot_be_named_in_a_frame():
    with pytest.raises(sc.ShoulderCandidateError):
        sc.render_key("c2-crest", "arm.overhead", "body_front")
    with pytest.raises(sc.ShoulderCandidateError):
        sc.render_key("c2-crest", "tpose", "three_quarter")


def test_every_view_has_one_camera_and_they_are_shared_by_all_columns():
    assert set(sc.VIEW_ORDER) == set(sc.VIEWS)
    for view in sc.VIEW_ORDER:
        yaw, span, target = sc.VIEWS[view]
        assert span > 0.0 and target > 0.0
        assert yaw in (0.0, 90.0, 180.0)


def test_criterion_ten_has_a_frame_that_actually_shows_the_hips():
    """It is measured at the hips, so it has to be LOOKED AT there. The
    first render pass framed it on the upper back, where a 30 mm hem
    flare is not in shot."""
    pose_id, view = sc.CRITERION_FRAME["C10"]
    yaw, span, target_z = sc.VIEWS[view]
    hem_z = 0.9844                                  # the measured hem
    assert target_z - span / 2.0 <= hem_z <= target_z + span / 2.0


# ---------------------------------------------------------------------
# The eleven criteria.
# ---------------------------------------------------------------------


def test_there_are_eleven_criteria_and_none_of_them_is_a_distance():
    assert len(sc.CRITERIA) == 11
    for code, text, kind in sc.CRITERIA:
        assert kind in ("VISUAL", "DEFORMATION", "FREEZE")
        assert "mm" not in text


def test_every_criterion_names_the_frame_that_shows_it():
    codes = [code for code, _text, _kind in sc.CRITERIA]
    assert sorted(sc.CRITERION_FRAME) == sorted(codes)
    for code, (pose_id, view) in sc.CRITERION_FRAME.items():
        assert pose_id in sc.POSE_ORDER, code
        assert view in sc.VIEW_ORDER, code


def test_criterion_eight_is_assessed_on_a_pose_that_can_fail_it():
    """On a T-rest rig, 90-degree abduction IS the rest pose, and a rest
    pose cannot fail 'preserves volume'."""
    pose_id, _view = sc.CRITERION_FRAME["C8"]
    assert pose_id == "abduction_45"
    assert sc.POSE_LIBRARY[pose_id]["moves"] != ()
