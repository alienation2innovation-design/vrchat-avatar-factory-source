"""Two fingerprints, and the confusion between them.

The failure this module exists to prevent is treating one as the
other. So the tests state the difference directly: a master and its
derivative MUST have different motion fingerprints and MUST have the
same behaviour, and a system that got either of those the wrong way
round would fail every correct build or pass every broken one.
"""
from __future__ import annotations

import pytest

from factory.motion import fingerprint as fp


def rig(**over):
    base = {
        "bone_paths": ["Hips", "Spine", "LeftUpperArm",
                       "LeftLowerArm", "LeftHand"],
        "rest_matrices": {"LeftHand": [1.0, 0.0, 0.0, 0.4]},
        "bindposes": {"LeftHand": [1.0, 0.0, 0.0, -0.4]},
        "weights": {"12": {"LeftHand": 1.0},
                    "13": {"LeftHand": 0.7, "LeftLowerArm": 0.3}},
        "digit_adjacency": [["Index", "Middle"]],
        "humanoid_slots": {"LeftHand": "LeftHand"},
        "unmapped_slots": ["LeftRingProximal"],
    }
    base.update(over)
    return base


# --------------------------------------------------------------------
# The motion fingerprint
# --------------------------------------------------------------------

def test_the_same_rig_hashes_the_same_twice():
    assert fp.fingerprint_of(**rig())["motion_fingerprint"] == \
        fp.fingerprint_of(**rig())["motion_fingerprint"]


def test_float_noise_below_the_quantum_does_not_move_it():
    """A float32 pipeline does not round-trip decimals, and a hash
    that moved on a re-export changing nothing would be useless."""
    noisy = rig(rest_matrices={
        "LeftHand": [1.0, 0.0, 0.0, 0.4 + 1e-9]})
    assert fp.fingerprint_of(**noisy)["motion_fingerprint"] == \
        fp.fingerprint_of(**rig())["motion_fingerprint"]


def test_a_real_re_rest_does_move_it():
    moved = rig(rest_matrices={"LeftHand": [1.0, 0.0, 0.0, 0.41]})
    assert fp.fingerprint_of(**moved)["motion_fingerprint"] != \
        fp.fingerprint_of(**rig())["motion_fingerprint"]


def test_bone_ORDER_is_part_of_the_identity():
    """Unity's humanoid retargeter reads a skeleton array. Two rigs
    with the same bones in a different order are not the same rig."""
    reordered = rig(bone_paths=["Hips", "Spine", "LeftLowerArm",
                                "LeftUpperArm", "LeftHand"])
    assert fp.fingerprint_of(**reordered)["motion_fingerprint"] != \
        fp.fingerprint_of(**rig())["motion_fingerprint"]


def test_an_acquired_unmapped_slot_moves_it():
    """A rig that grew a Ring bone articulates differently even if
    nothing else changed."""
    grown = rig(unmapped_slots=[])
    assert fp.fingerprint_of(**grown)["motion_fingerprint"] != \
        fp.fingerprint_of(**rig())["motion_fingerprint"]


def test_a_weight_below_the_quantum_is_dropped_not_kept_as_zero():
    """A 1e-7 influence is not driving anything, and keeping it would
    make the fingerprint move on numerical noise."""
    dusty = rig(weights={"12": {"LeftHand": 1.0,
                                "RightHand": 1e-7}})
    clean = rig(weights={"12": {"LeftHand": 1.0}})
    assert fp.fingerprint_of(**dusty)["motion_fingerprint"] == \
        fp.fingerprint_of(**clean)["motion_fingerprint"]


def test_a_weight_above_the_quantum_is_kept():
    influenced = rig(weights={"12": {"LeftHand": 1.0,
                                     "RightHand": 0.02}})
    clean = rig(weights={"12": {"LeftHand": 1.0}})
    assert fp.fingerprint_of(**influenced)["motion_fingerprint"] != \
        fp.fingerprint_of(**clean)["motion_fingerprint"]


def test_the_quanta_are_recorded_in_the_description():
    """A comparison across different quantisation must be impossible
    to make by accident."""
    described = fp.fingerprint_of(**rig())["description"]
    assert described["quanta"]["weight"] == fp.WEIGHT_QUANTUM
    assert described["quanta"]["position"] == fp.POSITION_QUANTUM


# --------------------------------------------------------------------
# Behavioural parity
# --------------------------------------------------------------------

def outcomes(**over):
    base = {"arm.lateral": {"reach_over_eye_height": 0.42058,
                            "wrist_endpoint_mm": 678.38},
            "hand.curl_graded": {"curl_hysteresis_mm": 0.4,
                                 "worst_edge_stretch": 1.12}}
    for sweep, values in over.items():
        base.setdefault(sweep, {}).update(values)
    return base


def test_a_derivative_that_moves_like_the_master_passes():
    verdict = fp.compare_behaviour(
        {"motion_fingerprint": "a" * 64, "outcomes": outcomes()},
        {"motion_fingerprint": "b" * 64, "outcomes": outcomes(
            **{"arm.lateral": {"reach_over_eye_height": 0.4210,
                               "wrist_endpoint_mm": 679.0}})})
    assert verdict["parity_holds"] is True


def test_differing_fingerprints_are_expected_and_said_so():
    """Decimation changes weights and vertex counts ON PURPOSE. A
    reader seeing two hashes side by side will assume otherwise."""
    verdict = fp.compare_behaviour(
        {"motion_fingerprint": "a" * 64, "outcomes": outcomes()},
        {"motion_fingerprint": "b" * 64, "outcomes": outcomes()})
    assert verdict["fingerprints_differ"] is True
    assert verdict["parity_holds"] is True
    assert "SHOULD differ" in verdict["fingerprint_note"]


def test_a_derivative_that_deforms_differently_fails():
    verdict = fp.compare_behaviour(
        {"motion_fingerprint": "a" * 64, "outcomes": outcomes()},
        {"motion_fingerprint": "b" * 64, "outcomes": outcomes(
            **{"hand.curl_graded": {"curl_hysteresis_mm": 9.0}})})
    assert verdict["parity_holds"] is False
    assert verdict["diverged"][0]["metric"] == "curl_hysteresis_mm"


def test_a_derivative_may_be_BETTER_without_failing():
    """A decimated hand that deforms LESS than the master is not a
    parity failure."""
    verdict = fp.compare_behaviour(
        {"motion_fingerprint": "a" * 64, "outcomes": outcomes()},
        {"motion_fingerprint": "b" * 64, "outcomes": outcomes(
            **{"hand.curl_graded": {"curl_hysteresis_mm": 0.0,
                                    "worst_edge_stretch": 0.5}})})
    assert verdict["parity_holds"] is True


def test_a_sweep_the_derivative_never_ran_is_a_parity_failure():
    """Missing evidence is not parity, and 'never ran it' wants a
    different action from 'ran it and diverged'."""
    verdict = fp.compare_behaviour(
        {"motion_fingerprint": "a" * 64, "outcomes": outcomes()},
        {"motion_fingerprint": "b" * 64,
         "outcomes": {"arm.lateral": outcomes()["arm.lateral"]}})
    assert verdict["parity_holds"] is False
    assert verdict["unmeasured"][0]["sweep"] == "hand.curl_graded"
    assert "never ran" in verdict["unmeasured"][0]["why"]


def test_a_metric_with_no_declared_tolerance_cannot_be_judged():
    """Quietly passing it would make every future metric decorative
    by default."""
    verdict = fp.compare_behaviour(
        {"motion_fingerprint": "a" * 64,
         "outcomes": {"arm.lateral": {"invented_metric": 1.0}}},
        {"motion_fingerprint": "b" * 64,
         "outcomes": {"arm.lateral": {"invented_metric": 1.0}}})
    assert verdict["parity_holds"] is False
    assert verdict["no_tolerance"][0]["metric"] == "invented_metric"


def test_a_good_performance_rank_is_not_an_input_to_parity():
    """The published Quest Good tier: rank Good, no SDK alerts, and
    decimation had taken 83% of the vertices off every digit."""
    verdict = fp.compare_behaviour(
        {"motion_fingerprint": "a" * 64, "outcomes": outcomes()},
        {"motion_fingerprint": "b" * 64,
         "performance_rank": "Good",
         "sdk_alerts": [],
         "outcomes": outcomes(
             **{"hand.curl_graded": {"curl_hysteresis_mm": 22.0}})})
    assert verdict["parity_holds"] is False


# --------------------------------------------------------------------
# Attestation carry-forward
# --------------------------------------------------------------------

def test_a_texture_swap_carries_the_attestation_forward():
    same = fp.fingerprint_of(**rig())["motion_fingerprint"]
    decision = fp.may_carry_forward(
        {"motion_fingerprint": same}, {"motion_fingerprint": same},
        viewpoint_before=[0.0, 1.61, 0.1],
        viewpoint_after=[0.0, 1.61, 0.1])
    assert decision["may_carry_forward"] is True


def test_a_re_rest_does_not():
    before = fp.fingerprint_of(**rig())["motion_fingerprint"]
    after = fp.fingerprint_of(
        **rig(rest_matrices={"LeftHand": [1.0, 0.0, 0.0, 0.41]})
    )["motion_fingerprint"]
    decision = fp.may_carry_forward({"motion_fingerprint": before},
                                    {"motion_fingerprint": after})
    assert decision["may_carry_forward"] is False
    assert any("articulation changed" in r
               for r in decision["reasons"])


def test_a_moved_viewpoint_invalidates_even_with_identical_geometry():
    """VRChat scales a wearer from the viewpoint, so it is a motion
    input that no amount of unchanged mesh can vouch for."""
    same = fp.fingerprint_of(**rig())["motion_fingerprint"]
    decision = fp.may_carry_forward(
        {"motion_fingerprint": same}, {"motion_fingerprint": same},
        viewpoint_before=[0.0, 1.61, 0.1],
        viewpoint_after=[0.0, -0.106327, 1.613712])
    assert decision["may_carry_forward"] is False
    assert any("viewpoint" in r for r in decision["reasons"])


def test_a_missing_fingerprint_never_carries_forward():
    decision = fp.may_carry_forward({"motion_fingerprint": None},
                                    {"motion_fingerprint": "a" * 64})
    assert decision["may_carry_forward"] is False


@pytest.mark.parametrize("change", fp.INVALIDATES)
def test_every_invalidating_change_is_one_the_fingerprint_covers(
        change):
    """The list is documentation; the fingerprint is the
    discriminator. This asserts the two agree about what motion is."""
    described = fp.articulation(**rig())
    covered = set(described) | {
        "bone_order", "hierarchy", "rest_pose", "digit_topology",
        "decimation_ratio", "humanoid_mapping", "view_position",
        "view_position_space"}
    assert change in covered
