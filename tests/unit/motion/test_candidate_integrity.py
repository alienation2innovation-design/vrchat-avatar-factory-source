"""What the flesh candidate actually does at the pinch and gesture poses.

WHY THIS FILE EXISTS. `certify-motion` reported `thumb_opposition` and
`no_digit_interpenetration` as **UNMEASURED**, and the contract does not
tolerate either being unmeasured. UNMEASURED is not FAIL and it is not
PASS -- it is an absence, and an absence is what a campaign argues past.

The `hand.opposition` sweep was run on the exact candidate, under the
pinned Blender, with the reconciled driver. Both gates are now MEASURED,
and both FAIL. **A measured FAIL is worth more than an absence**, and
pinning it here is what stops it drifting back into an absence.

These tests assert the DEFECT. They are written to fail loudly when it
is fixed, with a message saying so -- the same shape `z15-unity-gaps`
used, which worked: three of its assertions failed within the hour
because the Lead fixed what it had documented.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = (REPO_ROOT / "docs" / "r14" / "evidence" / "z15-integrity"
            / "hand-opposition.json")

#: Gary's ruling 5. No waiver, and this file may not move it.
PINCH_LIMIT_MM = 5.0


@pytest.fixture(scope="module")
def evidence():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_the_pinch_is_measured_and_fails(evidence):
    """59.8451 mm against a mandatory 5.0 mm."""
    gap = evidence["hand_opposition"]["thumb_pinch_gap_mm"]
    assert gap == pytest.approx(59.8451, abs=1e-4), gap
    assert gap > PINCH_LIMIT_MM, (
        f"the pinch now measures {gap} mm, within the {PINCH_LIMIT_MM} mm "
        "limit. If that is real, this test has done its job -- replace it "
        "with one asserting the limit is MET, and update "
        "docs/r14/CHECKPOINT-2026-09-04-OVERNIGHT.md")


def test_the_pinch_agrees_with_two_other_producers(evidence):
    """Three producers, one number, and that is the point.

    The same 59.845 mm came out of the thumb geometry probe, the
    two-lane chain rebuild and this integrity sweep. The campaign has
    already been burned by a 'control' that turned out to be one
    instrument at two call sites, so agreement is only worth quoting
    when the producers are genuinely different -- these are.
    """
    gap = evidence["hand_opposition"]["thumb_pinch_gap_mm"]
    assert round(gap, 3) == 59.845
    assert "integrity_probe.py" in evidence["producer"]
    assert "reconciliation was applied" in evidence["subject"]["driver_state"]


def test_the_digits_interpenetrate_at_grip_and_not_at_pinch(evidence):
    """THE SECOND DEFECT, and it is not where it first looked.

    `no_digit_interpenetration` is on the contract's NOT TOLERATED list
    and `certify-motion` reported it UNMEASURED. It is now measured --
    and the pose it fails at is **not** the one the campaign is trying
    to reach.

    | gesture | distal cross-digit intersections | worst overlap |
    |---|---:|---:|
    | pinch | **0** L / **0** R | 0.0 / 0.0 |
    | grip | 33 L / 32 R | 4.67978 / 3.38679 |
    | object_hold | 33 L / 32 R | 4.67978 / 3.38679 |

    **The pinch pose is clean.** The two holding poses are not. That
    changes what a hinge fix must preserve: a fix aimed at the pinch
    need not undo a collision that only appears when the hand closes on
    an object -- and a fix that closes the pinch by curling further
    could easily make grip worse.

    `facts.hands` is the WORST across the whole sweep, not the value at
    any one pose. Reading it as a pinch figure is the mistake this test
    exists to prevent.
    """
    per = evidence["per_gesture"]
    for side in ("Left", "Right"):
        assert per[side]["pinch"]["distal_cross_digit_self_intersections"] == 0
        assert per[side]["pinch"][
            "worst_distal_cross_digit_overlap_mm"] == 0.0
        assert per[side]["grip"][
            "distal_cross_digit_self_intersections"] > 0, (
            f"{side} grip no longer interpenetrates. Replace this test "
            "with one asserting zero, and say what fixed it")
        # grip and object_hold pose the hand identically on this
        # candidate; they differ only in that grip reports an aperture.
        for field in ("distal_cross_digit_self_intersections",
                      "worst_distal_cross_digit_overlap_mm",
                      "posed_digit_gap_mm"):
            assert per[side]["grip"][field] == per[side]["object_hold"][
                field], (side, field)

    assert per["Left"]["grip"]["distal_cross_digit_self_intersections"] == 33
    assert per["Right"]["grip"]["distal_cross_digit_self_intersections"] == 32
    assert evidence["hand_opposition"][
        "distal_cross_digit_self_intersections"] == 33


def test_the_rolled_up_facts_are_labelled_as_worst_not_as_a_pose(evidence):
    """The Lead read a swept worst-case as a single pose's value once.

    The record must say which it is, in the file, beside the numbers.
    """
    assert "WORST value across every sample" in evidence[
        "metric_definitions"]["facts_hands_scope"]


def test_the_candidate_is_identified_by_a_full_digest(evidence):
    """No basename-only identity, and no truncated hash as identity.

    Two committed files still name this candidate by sixteen characters.
    This one does not, and the guard keeps it that way.
    """
    sha = evidence["subject"]["candidate_sha256"]
    assert len(sha) == 64, f"a candidate digest must be full, got {len(sha)}"
    assert sha.startswith("6071c3ee54837bc4")
    assert evidence["subject"]["candidate"].endswith(
        "8.4.0-pc-thumb-flesh/f2-tight.blend")


def test_every_measurement_says_what_it_measures(evidence):
    """A bare number is what gets merged with another number.

    In particular `thumb_pinch_gap_mm` must say it is a surface distance
    and not a bone-tail one -- the campaign has a bone-tail figure in
    circulation from the Unity side and the two must never be quoted as
    each other.
    """
    defs = evidence["metric_definitions"]
    assert "not a bone-tail distance" in defs["thumb_pinch_gap_mm"]
    assert "measured FAIL rather than an absence" in defs[
        "distal_cross_digit_self_intersections"]


# --- the same defect on a joint nobody was looking at -----------------

ARM_SUMMARY = (REPO_ROOT / "docs" / "r14" / "evidence" / "z15-sweeps"
               / "arm_sweep_summary.json")


@pytest.fixture(scope="module")
def arms():
    doc = json.loads(ARM_SUMMARY.read_text(encoding="utf-8"))
    return doc["facts"]["arms"]


def test_the_elbow_declaration_disagrees_with_the_armature_on_both_sides(arms):
    """The thumb was not special.

    `elbow_flexion_declaration` scores the contract's declaration against
    the armature -- its own `why` records that reading back the rotation
    the harness applied "could only ever agree", which is what makes it a
    measurement rather than a tautology.

    It has been reporting `false` on both sides the whole time, on a
    joint nobody was checking. The axis disagrees on both sides; on the
    right the SIGN disagrees too.

    This test asserts the defect. When it is reconciled this fails, and
    the message says what to do.
    """
    rows = arms["elbow_flexion_declaration"]["rows"]
    for side in ("Left", "Right"):
        assert rows[side]["agrees"] is False, (
            f"the {side} elbow declaration now agrees with the armature. "
            "If that was reconciled deliberately, replace this test with "
            "one asserting agreement and record what changed.")
        assert rows[side]["declared"]["local_axis"] == "Z"
        assert rows[side]["measured"]["local_axis"] == "X"

    # And on the right, the sign disagrees as well -- a strictly worse
    # disagreement than the left's, which is axis-only.
    assert rows["Right"]["declared"]["positive_is_flexion"] is True
    assert rows["Right"]["measured"]["positive_is_flexion"] is False
    assert (rows["Left"]["declared"]["positive_is_flexion"]
            == rows["Left"]["measured"]["positive_is_flexion"])


def test_the_probe_and_the_declaration_are_different_questions(arms):
    """`elbow_flexion_probe.agree` is True while the declaration is False.

    They are not contradicting each other. The probe asks whether the two
    SIDES agree with each other; the declaration asks whether the rig
    agrees with the CONTRACT. A reader who conflates them sees a green
    `agree: true` and concludes the elbow is fine.
    """
    assert arms["elbow_flexion_probe"]["agree"] is True
    assert arms["elbow_flexion_declaration"]["per_side"] == {
        "Left": False, "Right": False}


def test_the_biacromial_measurement_agrees_with_the_parity_lane(arms):
    """410.9 from this producer, 410.9003 from z14-parity-130's reader.

    Two producers, one number, on a figure the contract bands at
    [339.5, 340.5]. The agreement is worth pinning because the parity
    reader emits it TWICE under two names for one measurement.
    """
    assert arms["biacromial_mm"] == pytest.approx(410.9, abs=0.01)
    assert arms["chain_breaks"] == 0
    assert arms["chain_mm"] == pytest.approx(572.115, abs=0.001)


# --- a hypothesis from the pictures, refuted by the sweep -------------

CURL_TRAVEL = (REPO_ROOT / "docs" / "r14" / "evidence" / "z15-sweeps"
               / "curl-travel.json")


@pytest.fixture(scope="module")
def curl():
    return json.loads(CURL_TRAVEL.read_text(encoding="utf-8"))


def test_the_thumb_travels_further_than_any_finger_and_still_misses(curl):
    """THE NEGATIVE RESULT, kept so it is not re-derived.

    The diagnostic renders make the pinch and grip poses look nearly
    open, which suggests the digits are barely being driven. Measured
    over a full graded curl they are driven hard -- and **the thumb
    travels furthest of all of them**:

        Thumb 144.36 mm   Middle 92.84   Little 79.11   Index 68.47

    So the thumb is not stuck, not under-driven and not immobile. It
    moves further than any finger and still misses the index by
    59.845 mm. That is a TRAJECTORY problem, which is what the hinge
    diagnosis says, and it rules out any reading in which the joint
    fails to move.
    """
    t = curl["tip_travel_mm"]
    for side in ("Left", "Right"):
        assert t[side]["Thumb"] == pytest.approx(144.36, abs=0.01)
        assert t[side]["Thumb"] > t[side]["Middle"] > t[side]["Little"] > t[
            side]["Index"]
        assert t[side]["Index"] > 50.0, (
            "the fingers have stopped curling meaningfully; the pose "
            "table or the driver has changed")


def test_the_two_hands_curl_identically(curl):
    """A mirror control on the curl itself.

    If the two sides ever stop matching to the millimetre, the curl
    table or the per-side axis election has drifted -- and this campaign
    has already been bitten by a per-side axis flip once.
    """
    assert curl["left_right_identical"] is True
    assert curl["tip_travel_mm"]["Left"] == curl["tip_travel_mm"]["Right"]
