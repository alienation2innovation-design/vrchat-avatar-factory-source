"""The wrist-worn placement contract's poses as humanoid muscle requests (tools/phase/pose_spec.placement_poses): every contract pose is covered, both sides
are driven, muscle names are Unity's own, and the chain's arm-reference pose list is untouched by the addition."""
import json

from tools.phase import pose_spec


def test_every_contract_pose_is_requested_on_both_sides():
    contract = json.load(open("avatar-projects/lord-z/placement-contract.json", encoding="utf-8"))
    names = [p["name"] for p in pose_spec.placement_poses()]
    assert names[0] == "rest"
    for want in contract["poses"]:
        if want == "rest":
            continue
        base = want.replace("wrist_deviation_radial_20", "wrist_deviation").replace("wrist_deviation_ulnar_20", "wrist_deviation").replace("forearm_twist_50", "forearm_twist")
        assert any(n.startswith(base) for n in names), (want, names)
    for p in pose_spec.placement_poses():
        if p["name"] in ("rest", "rest_cuffs_off"):
            assert p["muscles"] == {}
            continue
        sides = {k.split(" ")[0] for k in p["muscles"]}
        assert sides == {"Left", "Right"}, (p["name"], sides)


def test_muscle_values_are_within_unity_range_and_names_are_unitys():
    allowed = {"Hand Down-Up", "Hand In-Out", "Forearm Twist In-Out", "Arm Down-Up", "Arm Front-Back", "Arm Twist In-Out", "Forearm Stretch"}
    for p in pose_spec.placement_poses():
        for k, v in p["muscles"].items():
            assert -1.0 <= v <= 1.0, (p["name"], k, v)
            tail = k.split(" ", 1)[1]
            assert tail in allowed or tail.endswith(" Stretched") or tail.endswith(" Spread"), k


def test_fist_closes_and_spread_opens_every_digit():
    by = {p["name"]: p["muscles"] for p in pose_spec.placement_poses()}
    for side in ("Left", "Right"):
        for f in ("Thumb", "Index", "Middle", "Ring", "Little"):
            for j in ("1", "2", "3"):
                assert by["fist"][f"{side} {f} {j} Stretched"] == -1.0
                assert by["finger_spread"][f"{side} {f} {j} Stretched"] == 1.0
            assert by["finger_spread"][f"{side} {f} Spread"] == 1.0


def test_the_chain_arm_reference_poses_are_unchanged_by_the_addition():
    names = [p["name"] for p in pose_spec.poses()]
    assert names[:4] == ["rest", "elbow60", "elbow90", "elbow120"] and "overhead_clav" in names and "wrist_flexion_30" not in names


def test_the_review_list_adds_wrist_and_leg_poses_to_the_arm_poses_with_real_muscle_names():
    """2026-11-22: the interactive review window had arm poses only; a wrist or a leg could not be looked at live."""
    names = [p["name"] for p in pose_spec.review_poses()]
    assert len(names) == len(set(names)) and names[:len(pose_spec.poses())] == [p["name"] for p in pose_spec.poses()]
    for want in ("arms_forward_wrist_neutral", "arms_forward_wrist_down_full", "arms_forward_wrist_up_full", "arms_forward_wrist_in_full", "wrist_flexion_55",
                 "left_leg_sideways", "right_leg_sideways", "left_leg_forward_deep", "right_leg_forward_deep", "crouch_fixture"):
        assert want in names
    by = {p["name"]: p["muscles"] for p in pose_spec.review_poses()}
    assert by["left_leg_sideways"] == {"Left Upper Leg In-Out": 1.0} and by["arms_forward_wrist_down_full"]["Right Hand Down-Up"] == -1.0
    known = {"Arm Down-Up", "Arm Front-Back", "Arm Twist In-Out", "Forearm Stretch", "Forearm Twist In-Out", "Hand Down-Up", "Hand In-Out", "Shoulder Down-Up",
             "Upper Leg Front-Back", "Upper Leg In-Out", "Lower Leg Stretch", "Spread", "Stretched"}
    for m in by.values():
        for k in m:
            assert k.split(" ", 1)[0] in ("Left", "Right") and any(k.endswith(x) for x in known), k
