"""A provisional gate, and the scalars parity is decided on.

Both of these were half-implemented in a way that only shows up when
a real artefact produces a real number, which is how they were found.
"""
from __future__ import annotations

import pytest

from factory.motion import gates as gates_mod
from factory.motion import sweep as sweep_mod
from factory.motion.gates import FAIL, GateSet, ThresholdError

PROVISIONAL_ROW = {
    "gate": "posed_cross_digit_aspect",
    "provisional": True,
    "why": "the threshold was chosen without a reference for what a "
           "well-decimated crotch measures, and no build passes it",
    "expires_when": "a physical attestation records whether the "
                    "sliver is visible at the values measured",
}


def _contract(required=(), tolerated=()):
    return {"contract_id": "test", "version": "1.0.0",
            "required_gates": list(required),
            "tolerated_unmeasured": list(tolerated)}


# --------------------------------------------------------------------
# A provisional gate is observational, INCLUDING when it fails
# --------------------------------------------------------------------

def test_a_provisional_gate_that_fails_does_not_refuse():
    """The contract says it "must not falsely block a build and must
    not falsely certify one". Only the second half was implemented:
    `tolerated` excused it when UNMEASURED, and a provisional gate
    that produced a NUMBER refused the certificate."""
    gate_set = GateSet.from_contract(
        _contract(required=["no_stray_weights"],
                  tolerated=[PROVISIONAL_ROW]))
    results = gate_set.evaluate({
        "hands": {"stray_weight_vertices": 0,
                  "fist_worst_cross_digit_aspect": 33.96158}})
    assert results["posed_cross_digit_aspect"]["status"] == FAIL

    verdict = gate_set.verdict(results)
    assert verdict["satisfied"] is True
    assert verdict["non_required_failed"] == []
    assert verdict["provisional_findings"] == [
        "posed_cross_digit_aspect"]


def test_a_non_provisional_gate_that_fails_still_refuses():
    """The exemption is the argument, not the tolerance. A gate merely
    listed as tolerated -- without `provisional` -- is excused when
    UNMEASURED and refuses when it FAILS, exactly as before."""
    row = dict(PROVISIONAL_ROW)
    row.pop("provisional")
    gate_set = GateSet.from_contract(
        _contract(required=["no_stray_weights"], tolerated=[row]))
    verdict = gate_set.verdict(gate_set.evaluate({
        "hands": {"stray_weight_vertices": 0,
                  "fist_worst_cross_digit_aspect": 33.96158}}))
    assert verdict["satisfied"] is False
    assert verdict["non_required_failed"] == [
        "posed_cross_digit_aspect"]


def test_a_provisional_gate_may_not_be_a_release_requirement():
    """Requiring one would gate a release on a number the contract
    itself says is not justified -- and, because a provisional FAIL is
    deliberately not a refusal, would also be silently ineffective."""
    with pytest.raises(ThresholdError) as raised:
        GateSet.from_contract(
            _contract(required=["posed_cross_digit_aspect"],
                      tolerated=[PROVISIONAL_ROW]))
    assert "PROVISIONAL" in str(raised.value)


def test_the_shipped_contract_still_certifies_nothing_on_a_red_gate():
    """The exemption is narrow: a REQUIRED gate that fails still
    refuses, which is every gate this avatar is actually red on."""
    gate_set = GateSet.from_contract(
        _contract(required=["elbow_fraction"],
                  tolerated=[PROVISIONAL_ROW]))
    verdict = gate_set.verdict(gate_set.evaluate(
        {"arms": {"elbow_fraction": 0.40612}}))
    assert verdict["satisfied"] is False
    assert verdict["required_failed"] == ["elbow_fraction"]


def test_the_live_contract_declares_its_provisional_gate():
    """And the library still defines it, so the exemption is not
    protecting a gate nobody wrote."""
    assert "posed_cross_digit_aspect" in gates_mod.GATE_LIBRARY


# --------------------------------------------------------------------
# The outcomes parity is decided on
# --------------------------------------------------------------------

def _arm_report():
    return {
        "sweep": "arm.forward",
        "samples": [
            {"pose": "arm.forward", "side": "Left",
             "shoulder": [0.0, 0.0, 0.0], "wrist": [0.4, 0.0, 0.0],
             "elbow_bend_deg": 12.5, "twist_fraction": 0.0},
            {"pose": "arm.forward", "side": "Right",
             "shoulder": [0.0, 0.0, 0.0], "wrist": [0.5, 0.0, 0.0],
             "elbow_bend_deg": 8.0, "twist_fraction": 0.02},
        ],
        "facts": {"arms": {"reach_over_eye_height": 0.26731}},
    }


def _hand_report():
    return {
        "sweep": "hand.curl_graded",
        "samples": [
            {"pose": "hand.curl_graded", "side": "Left",
             "palm": [0.0, 0.0, 0.0], "fingertip": [0.09, 0.0, 0.0]},
            {"pose": "hand.curl_graded", "side": "Left",
             "palm": [0.0, 0.0, 0.0], "fingertip": [0.10, 0.0, 0.0]},
        ],
        "facts": {"hands": {"curl_hysteresis_mm": 0.0,
                            "worst_posed_edge_stretch": 6.07256}},
    }


def test_outcomes_are_distances_and_angles_never_coordinates():
    """A world position is not comparable across two artefacts in any
    way a tolerance can express. The distance from the joint that
    drives it is, and it is what a decimation moves."""
    out = sweep_mod.outcomes([_arm_report(), _hand_report()])
    assert out["arm.forward"]["wrist_endpoint_mm"] == 500.0
    assert out["hand.curl_graded"]["fingertip_endpoint_mm"] == 100.0
    for row in out.values():
        for value in row.values():
            assert isinstance(value, (int, float))


def test_outcomes_take_the_worst_across_sides():
    out = sweep_mod.outcomes([_arm_report()])
    assert out["arm.forward"]["elbow_bend_deg"] == 12.5
    assert out["arm.forward"]["twist_consumed_fraction"] == 0.02


def test_outcomes_carry_the_facts_a_tolerance_is_declared_for():
    out = sweep_mod.outcomes([_arm_report(), _hand_report()])
    assert out["arm.forward"]["reach_over_eye_height"] == 0.26731
    assert out["hand.curl_graded"]["worst_edge_stretch"] == 6.07256
    assert out["hand.curl_graded"]["curl_hysteresis_mm"] == 0.0


def test_every_outcome_metric_has_a_declared_tolerance():
    """An outcome nobody declared a tolerance for is reported by
    `compare_behaviour` as NO_TOLERANCE and refuses parity, so
    emitting one would break parity rather than measure it."""
    from factory.motion import fingerprint as fingerprint_mod

    out = sweep_mod.outcomes([_arm_report(), _hand_report()])
    for row in out.values():
        for metric in row:
            assert metric in fingerprint_mod.DEFAULT_TOLERANCES, metric


def test_a_gesture_counts_every_digit_it_closed():
    """A fist closes four digits and a sample can only name one in
    `digit`. Read from that alone, this hand's gestures reported
    Thumb, Index and Middle as measured and Little as NOT -- on a pose
    that closes all four."""
    facts = sweep_mod.analyse_hand_sweep(
        [{"pose": "hand.gestures", "side": "Left", "gesture": "fist",
          "digit": "Thumb",
          "digits": ["Thumb", "Index", "Middle", "Little"]}],
        digits=["Thumb", "Index", "Middle", "Little"])
    assert facts["digits_measured"] == ["Index", "Little", "Middle",
                                        "Thumb"]
    assert facts["declared_digits_not_measured"] == []


def test_a_digit_the_contract_declares_and_nothing_drove_is_named():
    facts = sweep_mod.analyse_hand_sweep(
        [{"pose": "hand.gestures", "side": "Left", "digit": "Thumb",
          "digits": ["Thumb"]}],
        digits=["Thumb", "Index"])
    assert facts["declared_digits_not_measured"] == ["Index"]


def test_a_sweep_that_measured_nothing_comparable_is_omitted():
    """Not emitted as an empty row: `compare_behaviour` reads a
    missing sweep as UNMEASURED, which is a refusal, and an empty row
    would silently be agreement about nothing."""
    out = sweep_mod.outcomes([{"sweep": "eye.rest_and_limits",
                               "samples": [{"pose": "eye", "side": "L"}],
                               "facts": {"eyes": {"shell": "Body"}}}])
    assert out == {}


def test_parity_holds_when_a_derivative_deforms_LESS():
    """A decimated hand that stretches less than the master is not a
    parity failure, and this is the case the Quest derivative actually
    is: 4.22989 against the master's 6.07256."""
    from factory.motion import fingerprint as fingerprint_mod

    verdict = fingerprint_mod.compare_behaviour(
        {"motion_fingerprint": "a" * 64,
         "outcomes": {"hand.curl_graded":
                      {"worst_edge_stretch": 6.07256}}},
        {"motion_fingerprint": "b" * 64,
         "outcomes": {"hand.curl_graded":
                      {"worst_edge_stretch": 4.22989}}})
    assert verdict["parity_holds"] is True
    assert verdict["fingerprints_differ"] is True
