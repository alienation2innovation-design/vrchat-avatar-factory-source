"""Pose sweeps: the four measurements that exist because of a mistake.

Each of these is a rule that would have been written differently, or
not at all, if somebody had not measured the wrong thing first. The
tests carry the wrong measurement beside the right one, because a
threshold with no counter-example is a threshold nobody can check.
"""
from __future__ import annotations

import pytest

from factory.motion import sweep
from factory.motion.gates import FAIL, GATE_LIBRARY, PASS, UNMEASURED


def arm(pose, side, wrist, **extra):
    row = {"pose": pose, "side": side, "wrist": list(wrist)}
    row.update(extra)
    return row


# --------------------------------------------------------------------
# Elbow bend is a SIGN
# --------------------------------------------------------------------

def test_a_deep_forward_bend_is_not_a_finding():
    facts = sweep.analyse_arm_sweep([
        arm("arm.elbow_135", "Left", [0.4, 0, 1.2],
            elbow_bend_deg=135.0, elbow_bend_sign=1)])
    assert facts["worst_backward_elbow_deg"] == 0.0
    assert GATE_LIBRARY["elbow_bend_direction"].evaluate(
        {"arms": facts})["status"] == PASS


def test_a_shallow_backward_bend_is_a_finding():
    """A tolerance on |angle| cannot tell these two apart, and only
    one of them is a defect."""
    facts = sweep.analyse_arm_sweep([
        arm("arm.elbow_45", "Left", [0.4, 0, 1.2],
            elbow_bend_deg=41.2, elbow_bend_sign=-1)])
    assert facts["worst_backward_elbow_deg"] == 41.2
    assert facts["backward_elbow_poses"] == ["arm.elbow_45:Left"]
    assert GATE_LIBRARY["elbow_bend_direction"].evaluate(
        {"arms": facts})["status"] == FAIL


def test_an_undeclared_flexion_axis_is_unmeasured_not_guessed():
    """A guessed flexion axis makes the gate a coin toss, which is
    worse than not having it."""
    facts = sweep.analyse_arm_sweep([
        arm("arm.elbow_45", "Left", [0.4, 0, 1.2],
            elbow_bend_deg=41.2, elbow_bend_sign=None)])
    assert "worst_backward_elbow_deg" not in facts
    assert GATE_LIBRARY["elbow_bend_direction"].evaluate(
        {"arms": facts})["status"] == UNMEASURED


# --------------------------------------------------------------------
# Rest twist is consumed budget
# --------------------------------------------------------------------

def test_twist_spent_at_rest_is_twist_no_animation_can_reach():
    facts = sweep.analyse_arm_sweep([
        arm("arm.rest", "Left", [0.4, 0, 1.2], twist_fraction=0.5268),
        arm("arm.forward", "Left", [0.4, 0, 1.2],
            twist_fraction=0.61)])
    assert facts["rest_twist_consumed_fraction"] == 0.5268
    assert facts["worst_twist_consumed_fraction"] == 0.61
    assert GATE_LIBRARY["twist_consumed_at_rest"].evaluate(
        {"arms": facts})["status"] == FAIL


def test_a_t_posed_arm_has_spent_none_of_it():
    facts = sweep.analyse_arm_sweep([
        arm("arm.tpose", "Left", [0.4, 0, 1.2], twist_fraction=0.0)])
    assert facts["rest_twist_consumed_fraction"] == 0.0
    assert GATE_LIBRARY["twist_consumed_at_rest"].evaluate(
        {"arms": facts})["status"] == PASS


# --------------------------------------------------------------------
# Symmetry UNDER LOAD
# --------------------------------------------------------------------

def test_a_rig_that_mirrors_at_rest_can_still_diverge_when_posed():
    """The rest-pose mirror check has always passed at 0.00000 on this
    rig -- which is what proved the asymmetric spike could not be the
    skeleton -- and proves nothing about what happens under load."""
    samples = [
        arm("arm.rest", "Left", [0.4, 0.0, 1.2]),
        arm("arm.rest", "Right", [-0.4, 0.0, 1.2]),
        arm("arm.overhead", "Left", [0.1, 0.0, 1.9]),
        arm("arm.overhead", "Right", [-0.1, 0.0, 1.853]),
    ]
    facts = sweep.analyse_arm_sweep(samples, side_axis_index=0)
    assert facts["sweep_mirror_worst_mm"] == pytest.approx(47.0, abs=0.1)
    assert GATE_LIBRARY["sweep_symmetry"].evaluate(
        {"arms": facts})["status"] == FAIL

    rest_only = sweep.analyse_arm_sweep(samples[:2], 0)
    assert rest_only["sweep_mirror_worst_mm"] == 0.0
    assert GATE_LIBRARY["sweep_symmetry"].evaluate(
        {"arms": rest_only})["status"] == PASS


def test_mirroring_is_compared_pose_by_pose():
    """Mirroring across the whole sweep would score a left forward
    reach against a right overhead one."""
    facts = sweep.analyse_arm_sweep([
        arm("arm.forward", "Left", [0.0, 0.5, 1.2]),
        arm("arm.overhead", "Right", [0.0, 0.0, 1.9]),
    ], 0)
    # Neither pose has both sides, so there is nothing to mirror.
    assert "sweep_mirror_worst_mm" not in facts


# --------------------------------------------------------------------
# Reach, per direction and never pooled
# --------------------------------------------------------------------

def test_reach_is_scored_per_direction():
    """A pooled score is exactly how 25%-wide shoulders hid a short
    arm chain: lateral passes by 3mm while everything else fails."""
    samples = [
        arm("arm.lateral", "Left", [0.67838, 0.0, 1.4],
            shoulder=[0.0, 0.0, 1.4]),
        arm("arm.forward", "Left", [0.0, 0.431, 1.4],
            shoulder=[0.0, 0.0, 1.4]),
    ]
    facts = sweep.analyse_arm_sweep(samples, 0, eye_height_m=1.6127)
    reach = facts["reach"]
    assert reach["lateral"]["achieved_m"] == pytest.approx(0.67838)
    assert reach["forward"]["achieved_m"] == pytest.approx(0.431)
    assert reach["lateral"]["over_eye_height"] > \
        reach["forward"]["over_eye_height"]
    # And they are separate keys, so nothing can average them.
    assert set(reach) == {"lateral", "forward"}


def test_reach_is_normalised_against_eye_height_not_skeleton_height():
    """VRChat scales a wearer from the VIEWPOINT."""
    samples = [arm("arm.lateral", "Left", [0.5, 0, 1.4],
                   shoulder=[0.0, 0.0, 1.4])]
    facts = sweep.analyse_arm_sweep(samples, 0, eye_height_m=1.6127)
    assert facts["reach"]["lateral"]["over_eye_height"] == \
        pytest.approx(0.5 / 1.6127, abs=1e-5)


# --------------------------------------------------------------------
# The graded curl, and its return leg
# --------------------------------------------------------------------

def test_the_graded_plan_goes_out_and_comes_back():
    plan = sweep.graded_plan(["Index"], ["Left"])
    grades = [(step["grade"], step["leg"]) for step in plan]
    assert grades[:5] == [(0.0, "out"), (0.25, "out"), (0.5, "out"),
                          (0.75, "out"), (1.0, "out")]
    assert grades[5:] == [(0.75, "back"), (0.5, "back"),
                          (0.25, "back"), (0.0, "back")]


def test_the_plan_has_no_idea_how_many_digits_a_hand_has():
    assert len(sweep.graded_plan(["A", "B", "C"], ["Left"])) == 27
    assert len(sweep.graded_plan(["A"], ["Left", "Right"])) == 18
    assert sweep.graded_plan([], ["Left"]) == []


def test_a_digit_that_does_not_restore_is_caught_by_the_return_leg():
    """No still frame at full curl could show this."""
    samples = [
        {"side": "Left", "digit": "Index", "grade": 0.5, "leg": "out",
         "fingertip": [0.10, 0.0, 1.0]},
        {"side": "Left", "digit": "Index", "grade": 0.5, "leg": "back",
         "fingertip": [0.1064, 0.0, 1.0]},
    ]
    facts = sweep.analyse_hand_sweep(samples, ["Index"])
    assert facts["curl_hysteresis_mm"] == pytest.approx(6.4, abs=0.01)
    assert GATE_LIBRARY["curl_restores"].evaluate(
        {"hands": facts})["status"] == FAIL


def test_a_digit_that_restores_passes():
    samples = [
        {"side": "Left", "digit": "Index", "grade": 0.5, "leg": "out",
         "fingertip": [0.10, 0.0, 1.0]},
        {"side": "Left", "digit": "Index", "grade": 0.5, "leg": "back",
         "fingertip": [0.10, 0.0, 1.0]},
    ]
    facts = sweep.analyse_hand_sweep(samples, ["Index"])
    assert facts["curl_hysteresis_mm"] == 0.0
    assert GATE_LIBRARY["curl_restores"].evaluate(
        {"hands": facts})["status"] == PASS


def test_legs_are_compared_only_at_matching_grade():
    """A 25% out-leg against a 75% return leg would be nonsense."""
    samples = [
        {"side": "Left", "digit": "Index", "grade": 0.25, "leg": "out",
         "fingertip": [0.10, 0.0, 1.0]},
        {"side": "Left", "digit": "Index", "grade": 0.75, "leg": "back",
         "fingertip": [0.30, 0.0, 1.0]},
    ]
    facts = sweep.analyse_hand_sweep(samples, ["Index"])
    assert "curl_hysteresis_mm" not in facts


# --------------------------------------------------------------------
# The hand sweep reads its digits from the contract
# --------------------------------------------------------------------

def test_a_digit_the_contract_does_not_declare_is_reported_loudly():
    """The harness and the contract disagreeing about the body has to
    be loud, not averaged in."""
    samples = [{"side": "Left", "digit": "Ring", "grade": 1.0,
                "leg": "out", "fingertip": [0, 0, 0]}]
    facts = sweep.analyse_hand_sweep(
        samples, ["Thumb", "Index", "Middle", "Little"])
    assert facts["undeclared_digits_measured"] == ["Ring"]
    assert facts["declared_digits_not_measured"] == [
        "Index", "Little", "Middle", "Thumb"]


def test_the_bridge_fraction_keeps_its_sign():
    """Unsigned, this rig read as webbed at 0.428 when every bridging
    face is BEHIND the finger roots."""
    behind = sweep.analyse_hand_sweep(
        [{"digit": "Index", "bridge_signed_fraction": -0.0258}])
    assert behind["worst_bridge_signed_fraction"] == -0.0258
    assert GATE_LIBRARY["no_webbing"].evaluate(
        {"hands": behind})["status"] == PASS

    web = sweep.analyse_hand_sweep(
        [{"digit": "Index", "bridge_signed_fraction": 0.4279}])
    assert GATE_LIBRARY["no_webbing"].evaluate(
        {"hands": web})["status"] == FAIL


# --------------------------------------------------------------------
# The viewpoint, which is a motion input
# --------------------------------------------------------------------

def test_the_blender_triple_is_an_eye_below_the_floor_read_as_unity():
    """The defect, measured rather than narrated."""
    raw = [0.0, -0.106327, 1.613712]
    unconverted = sweep.analyse_viewpoint(raw, "unity")
    assert unconverted["eye_height_m"] == pytest.approx(-0.106327)
    assert unconverted["plausible"] is False
    assert GATE_LIBRARY["viewpoint_plausible"].evaluate(
        {"viewpoint": unconverted})["status"] == FAIL


def test_converted_from_blender_the_same_triple_is_a_real_eye():
    raw = [0.0, -0.106327, 1.613712]
    converted = sweep.analyse_viewpoint(raw, "blender",
                                        skull_top_m=1.90031)
    assert converted["eye_height_m"] == pytest.approx(1.613712)
    assert converted["plausible"] is True
    assert converted["unity_view_position"] == [0.0, 1.613712, 0.106327]
    assert GATE_LIBRARY["viewpoint_plausible"].evaluate(
        {"viewpoint": converted})["status"] == PASS
    # The number that would have shipped is carried, so the negative
    # control is measurable rather than narrative.
    assert converted["unconverted_eye_height_m"] == pytest.approx(
        -0.106327)
    assert converted["unconverted_plausible"] is False
    assert converted["eye_over_skull_top"] == pytest.approx(
        1.613712 / 1.90031, abs=1e-5)


def test_a_viewpoint_with_no_declared_space_fails_its_own_gate():
    """Nothing about three numbers says which space they are in."""
    facts = sweep.analyse_viewpoint([0.0, -0.106327, 1.613712], None)
    assert facts["space_declared"] is False
    assert GATE_LIBRARY["viewpoint_space_declared"].evaluate(
        {"viewpoint": facts})["status"] == FAIL
    # And nothing was converted, so plausibility is UNMEASURED rather
    # than assumed either way.
    assert GATE_LIBRARY["viewpoint_plausible"].evaluate(
        {"viewpoint": facts})["status"] == UNMEASURED


# --------------------------------------------------------------------
# Which sweeps ran
# --------------------------------------------------------------------

def test_a_sweep_that_did_not_run_is_never_a_pass():
    reports = [sweep.sweep_report("arm.rest", [{"pose": "arm.rest"}])]
    ran = sweep.which_ran(reports, ["arm.rest", "arm.overhead"])
    assert ran["missing"] == ["arm.overhead"]
    assert ran["complete"] is False


def test_a_sweep_that_ran_and_measured_nothing_is_not_a_pass_either():
    reports = [sweep.sweep_report("arm.rest", [])]
    ran = sweep.which_ran(reports, ["arm.rest"])
    assert ran["ran_but_empty"] == ["arm.rest"]
    assert ran["complete"] is False


def test_a_report_hash_moves_when_a_sample_moves():
    a = sweep.sweep_report("arm.rest", [{"pose": "arm.rest", "x": 1}])
    b = sweep.sweep_report("arm.rest", [{"pose": "arm.rest", "x": 2}])
    assert a["report_sha256"] != b["report_sha256"]
    again = sweep.sweep_report("arm.rest",
                               [{"pose": "arm.rest", "x": 1}])
    assert a["report_sha256"] == again["report_sha256"]
