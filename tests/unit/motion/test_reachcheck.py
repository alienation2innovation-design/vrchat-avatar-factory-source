"""The second opinion on the missing arm, and the traps it exists to catch.

`reachcheck` solves each direction in closed form. The Wave-1 figure came
from bisection over `ik_matrix.build`. The two share no code path, which
is the only reason their agreement is worth anything -- so the tests
below check the ARITHMETIC of the closed form directly, and then check
the agreement as a separate, stated measurement.

Every rule is driven to FIRE. A datum handled wrongly, an inverted
direction folded into the maximum, or an unmeasured direction read as
satisfied would each produce a plausible number, and a suite that only
asserted "it returns roughly 141" would pass through all three.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from factory.motion import envelope as env
from factory.motion import reachcheck as rc

REPO = Path(__file__).resolve().parents[3]
CANDIDATE_SWEEP = (REPO / "builds/_work/lord-beeruz/1.1.0-pc-wave1"
                   / "sweeps/arm_sweep_summary.json")

EYE_MM = 1612.7


def profile_stub(profile_id, directions):
    """A minimal stand-in with the one attribute reachcheck reads."""
    class _P:
        def __init__(self, data):
            self.data = data
    return {profile_id: _P({"directions": directions})}


def arms(reach, **over):
    base = {
        "eye_height_m": EYE_MM / 1000.0,
        "shoulder_to_wrist_mm": 400.0,
        "biacromial_mm": 410.9,
        "chain_mm": 400.0,
        "reach": reach,
    }
    base.update(over)
    return base


# ---------------------------------------------------------------------
# The datum, which is where a naive check goes wrong
# ---------------------------------------------------------------------

def test_a_shoulder_datum_direction_is_measured_from_the_shoulder():
    profiles = profile_stub("p", {
        "forward": {"required_over_eye_height": 0.30, "datum": "shoulder"}})
    facts = arms({"forward": {"over_eye_height": 0.25,
                              "from_centre_over_eye_height": 0.10}})
    need = rc.direction_needs(profiles, facts)[0]
    assert need.datum == "shoulder"
    # It must read over_eye_height (0.25), NOT from_centre (0.10).
    assert need.achieved_mm == pytest.approx(0.25 * EYE_MM)
    assert need.extension_needed_mm == pytest.approx(0.05 * EYE_MM)


def test_a_centre_datum_direction_is_measured_from_the_midline():
    """Reading the wrong field here silently understates lateral reach by
    the whole half-biacromial, which is the exact quantity Wave 1
    changed."""
    profiles = profile_stub("p", {
        "lateral": {"required_over_eye_height": 0.42, "datum": "centre"}})
    facts = arms({"lateral": {"over_eye_height": 0.26,
                              "from_centre_over_eye_height": 0.39}})
    need = rc.direction_needs(profiles, facts)[0]
    assert need.datum == "centre"
    assert need.achieved_mm == pytest.approx(0.39 * EYE_MM)
    assert need.extension_needed_mm == pytest.approx(0.03 * EYE_MM)


# ---------------------------------------------------------------------
# The inverted direction, which lengthening cannot fix
# ---------------------------------------------------------------------

def test_an_inverted_direction_never_asks_for_extension():
    """`to_chest` is a MINIMUM reach -- an upper bound. Folding it into
    the maximum would make the search either never converge or converge
    on nonsense."""
    profiles = profile_stub("p", {
        "to_chest": {"required_over_eye_height": 0.04025,
                     "datum": "shoulder", "inverted": True}})
    facts = arms({"to_chest": {"over_eye_height": 0.02673}})
    need = rc.direction_needs(profiles, facts)[0]
    assert need.inverted is True
    assert need.extension_needed_mm is None
    assert need.satisfied is True
    assert "cannot fix" in need.why


def test_an_inverted_direction_can_fail_and_still_asks_for_nothing():
    profiles = profile_stub("p", {
        "to_chest": {"required_over_eye_height": 0.02,
                     "datum": "shoulder", "inverted": True}})
    facts = arms({"to_chest": {"over_eye_height": 0.05}})
    need = rc.direction_needs(profiles, facts)[0]
    assert need.satisfied is False
    assert need.extension_needed_mm is None


def test_the_maximum_excludes_inverted_directions():
    profiles = profile_stub("p", {
        "forward": {"required_over_eye_height": 0.30, "datum": "shoulder"},
        "to_chest": {"required_over_eye_height": 0.01,
                     "datum": "shoulder", "inverted": True}})
    facts = arms({"forward": {"over_eye_height": 0.28},
                  "to_chest": {"over_eye_height": 0.05}})
    result = rc.required_extension(profiles, facts)
    assert result["extension_needed_mm"] == pytest.approx(0.02 * EYE_MM, abs=0.01)
    assert result["binding_constraint"]["direction"] == "forward"


# ---------------------------------------------------------------------
# Unmeasured is not satisfied
# ---------------------------------------------------------------------

def test_an_unmeasured_direction_is_reported_not_silently_passed():
    """A sweep run without --eye-height omits every normalised field.
    The matrix then reads UNMEASURED rather than failing, which is the
    quieter defect -- so it must be named."""
    profiles = profile_stub("p", {
        "forward": {"required_over_eye_height": 0.30, "datum": "shoulder"}})
    facts = arms({"forward": {"achieved_m": 0.43}})   # no normalised keys
    result = rc.required_extension(profiles, facts)
    assert result["unmeasured_directions"] == ["p/forward"]
    need = rc.direction_needs(profiles, facts)[0]
    assert need.satisfied is False
    assert math.isnan(need.achieved_mm)


def test_a_missing_eye_height_refuses_rather_than_guessing():
    profiles = profile_stub("p", {
        "forward": {"required_over_eye_height": 0.30, "datum": "shoulder"}})
    facts = arms({"forward": {"over_eye_height": 0.25}})
    facts.pop("eye_height_m")
    with pytest.raises(ValueError) as exc:
        rc.required_extension(profiles, facts)
    assert "eye_height_m" in str(exc.value)


# ---------------------------------------------------------------------
# The envelope is the UNION of two conventions that disagree on purpose
# ---------------------------------------------------------------------

def test_the_answer_is_the_max_across_both_conventions():
    """Quoting one convention's number alone is how +65.11mm came to be
    cited for a requirement it does not satisfy."""
    profiles = {}
    profiles.update(profile_stub("lenient", {
        "forward": {"required_over_eye_height": 0.31, "datum": "shoulder"}}))
    profiles.update(profile_stub("strict", {
        "forward": {"required_over_eye_height": 0.36, "datum": "shoulder"}}))
    facts = arms({"forward": {"over_eye_height": 0.267}})
    result = rc.required_extension(profiles, facts)
    per = result["per_profile_extension_mm"]
    assert per["lenient"] < per["strict"]
    assert result["extension_needed_mm"] == pytest.approx(per["strict"])
    assert result["binding_constraint"]["profile_id"] == "strict"


# ---------------------------------------------------------------------
# Segment targets
# ---------------------------------------------------------------------

def test_segment_targets_hold_the_declared_elbow_fraction():
    t = rc.segment_targets(572.115, 0.55)
    assert t["upper_arm_mm"] + t["lower_arm_mm"] == pytest.approx(572.115)
    assert t["upper_arm_mm"] / 572.115 == pytest.approx(0.55)
    # 0.55 keeps min_reach at 0.10 of the chain, inside the 0.15 gate.
    assert t["segment_difference_fraction"] == pytest.approx(0.10)


def test_the_humerus_is_the_longer_bone_at_the_target_fraction():
    """The intuition is backwards on this rig and it matters: Zyvrax's
    humerus is currently the SHORT bone (175.587 against 256.761), which
    is why elbow_fraction measured 0.40612. At 0.55 the relationship
    inverts, and a wave that got the sign wrong would move the elbow the
    wrong way."""
    t = rc.segment_targets(572.115, 0.55)
    assert t["upper_arm_mm"] > t["lower_arm_mm"]


def test_the_band_edge_is_not_the_target():
    """0.50 makes the two segments identical and sits on the gate
    boundary with zero margin; 0.55 is what both profiles declare."""
    edge = rc.segment_targets(572.115, 0.50)
    target = rc.segment_targets(572.115, 0.55)
    assert edge["segment_difference_fraction"] == pytest.approx(0.0)
    assert target["segment_difference_fraction"] > 0.0


# ---------------------------------------------------------------------
# THE LIVE CROSS-CHECK: two implementations, one number
# ---------------------------------------------------------------------

@pytest.mark.live_evidence
@pytest.mark.skipif(not CANDIDATE_SWEEP.is_file(),
                    reason="the Wave-1 candidate sweep is gitignored and "
                           "absent from this checkout")
def test_the_analytic_answer_matches_the_wave1_bisection():
    """THE POINT OF THE WHOLE MODULE.

    The Wave-1 Lead reported +141.04mm from bisection over
    `ik_matrix.build`. This module reaches the same question by closed
    form, touching neither `ik_matrix` nor a search. They agree to well
    under a millimetre, which is evidence about the number rather than
    about either implementation's self-confidence.
    """
    profiles = env.load_all(REPO)
    facts = json.loads(CANDIDATE_SWEEP.read_text(
        encoding="utf-8"))["facts"]["arms"]
    result = rc.required_extension(profiles, facts)
    agreement = rc.compare(result, 141.04, tolerance_mm=1.0)
    assert agreement["agree"], agreement
    assert abs(agreement["difference_mm"]) < 0.5, agreement


@pytest.mark.live_evidence
@pytest.mark.skipif(not CANDIDATE_SWEEP.is_file(),
                    reason="the Wave-1 candidate sweep is absent")
def test_the_binding_constraint_is_the_stricter_convention():
    """Named, so a later change that quietly makes the lenient
    convention binding is visible rather than absorbed."""
    profiles = env.load_all(REPO)
    facts = json.loads(CANDIDATE_SWEEP.read_text(
        encoding="utf-8"))["facts"]["arms"]
    result = rc.required_extension(profiles, facts)
    binding = result["binding_constraint"]
    assert binding["profile_id"] == "segment-sum-convention"
    assert binding["datum"] == "shoulder"
    per = result["per_profile_extension_mm"]
    assert per["arm-span-convention"] < per["segment-sum-convention"]


@pytest.mark.live_evidence
@pytest.mark.skipif(not CANDIDATE_SWEEP.is_file(),
                    reason="the Wave-1 candidate sweep is absent")
def test_wave1_already_satisfied_the_minimum_reach_direction():
    """`to_chest` was the direction the elbow correction fixed, and it is
    the one lengthening could never have fixed."""
    profiles = env.load_all(REPO)
    facts = json.loads(CANDIDATE_SWEEP.read_text(
        encoding="utf-8"))["facts"]["arms"]
    result = rc.required_extension(profiles, facts)
    assert result["inverted_directions"]
    for row in result["inverted_directions"]:
        assert row["satisfied"] is True, row
