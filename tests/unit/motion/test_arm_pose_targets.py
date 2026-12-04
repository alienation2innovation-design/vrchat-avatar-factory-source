"""The arm poses are what their names say, and reach is measured.

Found 2026-09-29 on arm-v4: `arm.tpose` and `arm.lateral` were EMPTY
move lists (= rest, the arm ~49 degrees BELOW horizontal), `arm.overhead`
stopped at wrist z 1.673 under a crown at 1.741, and `arm.forward`
rotated the wrist to y +0.525 on a character whose forward axis is -Y --
BEHIND him. "Achieved" reach was then just shoulder-to-wrist length for
three directions, and the lateral figure an A-pose artefact.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from blender_scripts.authoring.motion import arm_sweep  # noqa: E402
from factory.motion import sweep  # noqa: E402

FORWARD, UP = [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]


def dist(a, b):
    return math.dist(a, b)


# ------------------------------------------------------ the pose table

@pytest.mark.parametrize("pose", sorted(sweep.AIM_POSES))
def test_no_aimed_pose_is_an_empty_rest_pose(pose):
    moves = arm_sweep.POSES[pose]
    assert moves == [("chain", "AIM", sweep.AIM_POSES[pose])]


def test_rest_is_still_rest():
    assert arm_sweep.POSES["arm.rest"] == []


# --------------------------------------------------------- directions

def test_axis_tokens():
    assert sweep.axis_vector("-Y") == [0.0, -1.0, 0.0]
    assert sweep.axis_vector("Z") == [0.0, 0.0, 1.0]
    with pytest.raises(sweep.SweepConfigError):
        sweep.axis_vector("W")


def test_side_signs_are_measured_from_the_shoulders():
    # Off-origin rig: the midline is 5.0, not 0.
    signs = sweep.side_signs({"Left": [5.2, 0, 1], "Right": [4.8, 0, 1]}, 0)
    assert signs == {"Left": 1.0, "Right": -1.0}
    # A rig built the other way round is not mislabelled by its names.
    flipped = sweep.side_signs({"Left": [-0.2, 0, 1], "Right": [0.2, 0, 1]}, 0)
    assert flipped == {"Left": -1.0, "Right": 1.0}


def test_lateral_is_horizontal_and_outward_on_both_sides():
    for sign in (1.0, -1.0):
        d = sweep.aim_direction("lateral", sign, 0, FORWARD, UP)
        assert d == [sign, 0.0, 0.0]


def test_forward_follows_the_contract_not_plus_y():
    d = sweep.aim_direction("forward", 1.0, 0, FORWARD, UP)
    assert d == [0.0, -1.0, 0.0]


def test_overhead_is_true_vertical():
    assert sweep.aim_direction("overhead", -1.0, 0, FORWARD, UP) == [0, 0, 1]


def test_cross_body_points_at_the_opposite_side():
    assert sweep.aim_direction("cross_body", 1.0, 0, FORWARD, UP) == [
        -1.0, 0.0, 0.0]
    assert sweep.aim_direction("cross_body", -1.0, 0, FORWARD, UP) == [
        1.0, 0.0, 0.0]


def test_unknown_aim_is_refused():
    with pytest.raises(sweep.SweepConfigError):
        sweep.aim_direction("sideways", 1.0, 0, FORWARD, UP)


# ------------------------------------------------- straight-chain reach

def straight_samples(pose, direction_for, chain=0.4938):
    """What an aimed straight arm measures: wrist = shoulder + chain*d."""
    shoulders = {"Left": [0.2172, 0.0374, 1.357],
                 "Right": [-0.2261, 0.0383, 1.365]}
    signs = sweep.side_signs(shoulders, 0)
    out = []
    for side, shoulder in shoulders.items():
        d = direction_for(signs[side])
        wrist = [s + chain * v for s, v in zip(shoulder, d)]
        out.append({"pose": pose, "side": side, "shoulder": shoulder,
                    "wrist": wrist,
                    "digit_tip": [s + (chain + 0.19) * v
                                  for s, v in zip(shoulder, d)]})
    return out


def test_true_lateral_wrist_is_level_and_far_from_centre():
    samples = straight_samples(
        "arm.lateral",
        lambda sign: sweep.aim_direction("lateral", sign, 0, FORWARD, UP))
    assert all(abs(s["wrist"][2] - s["shoulder"][2]) < 1e-12
               for s in samples)
    reach = sweep.directional_reach(samples, 1.6127, 0, 1.74138)
    lateral = reach["lateral"]
    # A-pose "lateral" was 0.540 m from centre; a level arm is ~0.71.
    assert lateral["from_centre_m"] > 0.70
    assert lateral["from_centre_over_eye_height"] == pytest.approx(
        lateral["from_centre_m"] / 1.6127, abs=1e-4)
    assert lateral["from_centre_over_crown"] == pytest.approx(
        lateral["from_centre_m"] / 1.74138, abs=1e-4)
    assert lateral["tip_from_centre_m"] > lateral["from_centre_m"]


def test_true_overhead_wrist_is_above_the_shoulder_by_the_chain():
    samples = straight_samples(
        "arm.overhead",
        lambda sign: sweep.aim_direction("overhead", sign, 0, FORWARD, UP))
    for s in samples:
        assert s["wrist"][2] - s["shoulder"][2] == pytest.approx(0.4938)
    row = sweep.directional_reach(samples, 1.6127, 0, 1.74138)["overhead"]
    assert row["per_side"]["Left"]["tip_z_m"] > 1.74138  # past the crown


def test_forward_wrist_is_in_front_not_behind():
    samples = straight_samples(
        "arm.forward",
        lambda sign: sweep.aim_direction("forward", sign, 0, FORWARD, UP))
    for s in samples:
        assert s["wrist"][1] < s["shoulder"][1] - 0.4  # -Y is forward


# --------------------------------------------- both sides, worst counts

def test_reach_is_scored_on_the_worse_side_with_both_visible():
    shoulders = {"Left": [0.2, 0, 1.4], "Right": [-0.2, 0, 1.4]}
    samples = [
        {"pose": "arm.forward", "side": "Left", "shoulder": shoulders["Left"],
         "wrist": [0.2, -0.4914, 1.4]},
        {"pose": "arm.forward", "side": "Right",
         "shoulder": shoulders["Right"], "wrist": [-0.2, -0.4938, 1.4]},
    ]
    row = sweep.directional_reach(samples, 1.6127, 0)["forward"]
    assert row["basis"] == "worst_side"
    assert row["achieved_m"] == pytest.approx(0.4914)
    assert row["best_side_shoulder_m"] == pytest.approx(0.4938)
    assert set(row["per_side"]) == {"Left", "Right"}
    assert row["over_eye_height"] == pytest.approx(0.4914 / 1.6127, abs=1e-5)


def test_a_missing_tip_leaves_tip_fields_absent_not_zero():
    samples = [{"pose": "arm.lateral", "side": s, "shoulder": sh,
                "wrist": [sh[0] * 3, sh[1], sh[2]]}
               for s, sh in (("Left", [0.2, 0, 1]), ("Right", [-0.2, 0, 1]))]
    row = sweep.directional_reach(samples, 1.6, 0)["lateral"]
    assert "tip_achieved_m" not in row


# --------------------------------------------------------- IK solving

U, LW, H = 0.192, 0.3026, 0.19


def test_reachable_target_is_hit_exactly_and_elbow_lengths_hold():
    shoulder, target = [0.0, 0.0, 0.0], [0.30, -0.25, -0.10]
    solved = sweep.solve_reach(shoulder, target, U, LW + H, [0, 0, -1])
    assert solved["reachable"] and solved["gap_m"] == 0.0
    assert dist(shoulder, solved["elbow"]) == pytest.approx(U)
    assert dist(solved["elbow"], solved["end"]) == pytest.approx(LW + H)
    assert dist(solved["end"], target) == pytest.approx(0.0, abs=1e-12)


def test_gap_does_not_depend_on_the_pole():
    a = sweep.solve_reach([0, 0, 0], [0.9, 0, 0], U, LW, [0, 0, -1])
    b = sweep.solve_reach([0, 0, 0], [0.9, 0, 0], U, LW, [0, 1, 0])
    assert a["gap_m"] == pytest.approx(b["gap_m"])
    assert a["gap_m"] == pytest.approx(0.9 - (U + LW))


def test_too_near_reports_the_fold_gap():
    solved = sweep.solve_reach([0, 0, 0], [0.05, 0, 0], U, LW + H, None)
    assert not solved["reachable"]
    assert solved["gap_m"] == pytest.approx((LW + H - U) - 0.05)
    assert solved["why"] == "inside the minimum fold"


def test_beyond_reach_reports_how_short():
    solved = sweep.solve_reach([0, 0, 0], [0, 0, 1.2], U, LW + H, None)
    assert solved["gap_m"] == pytest.approx(1.2 - (U + LW + H))
    assert solved["end"][2] == pytest.approx(U + LW + H)


def test_target_at_the_shoulder_is_a_config_error():
    with pytest.raises(sweep.SweepConfigError):
        sweep.solve_reach([0, 0, 0], [0, 0, 0], U, LW, None)


# ------------------------------------------------- target measurements

def test_targets_are_reported_per_side_per_mode_and_never_pooled():
    rows = []
    for side, gap in (("Left", 0.004), ("Right", 0.030)):
        rows.append(dict(sweep.target_row(
            "chest", [0, 0, 1.2], [0.2, 0, 1.36], [0.1, 0, 1.2],
            [0, gap, 1.2], 0.49, 0.0, 1.6127, 1.74138, "tip"), side=side))
    facts = sweep.analyse_targets(rows)["chest"]
    tip = facts["modes"]["tip"]
    assert tip["worst_gap_mm"] == pytest.approx(30.0)
    assert tip["reached_on_all_sides"] is False
    assert set(tip["sides"]) == {"Left", "Right"}
    assert tip["sides"]["Left"]["tip_gap_over_eye_height"] == pytest.approx(
        0.004 / 1.6127, abs=1e-5)
    assert tip["sides"]["Left"]["tip_gap_over_crown"] == pytest.approx(
        0.004 / 1.74138, abs=1e-5)


def test_a_gap_inside_the_contact_tolerance_reads_reached():
    row = dict(sweep.target_row(
        "face", [0, -0.08, 1.61], [0.2, 0, 1.36], [0.1, 0, 1.4],
        [0, -0.08, 1.615], 0.49, 0.0, 1.6127, 1.74138, "tip"), side="Left")
    assert sweep.analyse_targets([row])["face"]["modes"]["tip"][
        "reached_on_all_sides"] is True


def test_measured_gap_is_read_from_the_posed_bones_not_the_plan():
    row = sweep.target_row("head_top", [0, 0, 1.74], [0.2, 0, 1.36],
                           [0.2, 0, 1.6], [0.2, 0, 1.7], 0.49,
                           planned_gap_m=0.0, mode="tip")
    assert row["planned_gap_m"] == 0.0
    assert row["tip_gap_m"] == pytest.approx(math.dist([0.2, 0, 1.7],
                                                       [0, 0, 1.74]), abs=1e-6)
