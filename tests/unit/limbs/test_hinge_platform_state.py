"""Scoring the elbow hinge from a DECLARED platform twist state (achieved.hinge_verdict_platform).

Evidence for the proposal: builds/_work/arm-v4-lanes/hinge-state/run1 (Unity, lord-z-arm-v4-audit): the Mecanim
elbow axis is a function of the Arm Twist muscle alone, so a ladder driven from the bind muscle readback measures
the bind twist. Every fixture here is a NEGATIVE one: a state, a report or a tolerance that would have let a
weaker gate pass (or hidden a failure) is asserted to still fail or stay unmeasured."""
import pytest

from factory.motion import achieved as A
from test_armprocess_hinge import hinge_record, make_dump

ZERO = {"Left": {"Arm Twist In-Out": 0.0, "Forearm Twist In-Out": 0.0},
        "Right": {"Arm Twist In-Out": 0.0, "Forearm Twist In-Out": 0.0}}
BIND = {"Left": {"Arm Twist In-Out": 0.558}, "Right": {"Arm Twist In-Out": 0.666}}


def report(**kw):
    return A.hinge_report(make_dump(**kw), hinge_record())


def test_planar_hinge_on_the_authored_axis_from_the_twist_zero_state_passes_and_reports_the_carrying_floor():
    rep = report(planar=True)
    old = A.hinge_verdict(rep)
    assert old["class"] == "FAIL_CARRYING_LIMITED"           # the existing gate is untouched: still a FAIL
    v = A.hinge_verdict_platform(rep, platform_state=ZERO)
    assert v["status"] == "PASS" and v["class"] == "PASS"
    for side in ("Left", "Right"):
        assert v["structural_component"][side]["bind_carrying_offset_mm"] > A.HINGE_WRIST_TOL_MM   # reported, not hidden
        assert v["structural_component"][side]["worst_hinge_only_floor_mm"] > A.HINGE_WRIST_TOL_MM
    assert v["worst_beyond_floor_mm"] < 0.5


def test_the_same_axis_error_that_the_bind_state_shows_still_fails_when_the_state_claims_twist_zero():
    """A genuinely wrong axis is not excused by the platform state: 26.24 deg at Arm Twist 0 is FAIL_AXIS."""
    v = A.hinge_verdict_platform(report(planar=True, hinge_error_deg=26.24), platform_state=ZERO)
    assert v["status"] == "FAIL" and v["class"] == "FAIL_AXIS"


def test_axis_tolerance_is_the_existing_two_degrees_and_is_not_widened():
    assert A.hinge_verdict_platform(report(planar=True, hinge_error_deg=1.9), platform_state=ZERO)["status"] == "PASS"
    assert A.hinge_verdict_platform(report(planar=True, hinge_error_deg=2.5), platform_state=ZERO)["class"] == "FAIL_AXIS"


def test_a_state_that_is_not_twist_zero_is_unmeasured_never_scored():
    """The bind muscle state (Arm Twist 0.558 / 0.666) cannot masquerade as the platform state, in either direction."""
    for rep in (report(planar=True), report(planar=True, hinge_error_deg=26.24)):
        v = A.hinge_verdict_platform(rep, platform_state=BIND)
        # axis and path are never scored from a non-zero-twist state (the inherited neutral check, which does not depend on the
        # ladder's starting state, may still fail on its own evidence)
        assert not [f for f in v["failures"] if f["kind"] in ("axis", "path")]
        assert v["status"] in ("UNMEASURED", "FAIL") and (v["status"] == "UNMEASURED" or all(f["kind"] == "neutral" for f in v["failures"]))
        assert any("not the twist-zero platform state" in m for m in v["unmeasured"])


def test_a_missing_state_declaration_is_refused():
    with pytest.raises(A.AchievedError):
        A.hinge_verdict_platform(report(planar=True), platform_state={"Left": {"Arm Twist In-Out": 0.0}})
    with pytest.raises(A.AchievedError):
        A.hinge_verdict_platform(report(planar=True), platform_state=None)


def test_the_neutral_requirement_is_inherited_unchanged():
    """A ladder that passes from twist zero still fails when the bind-reproducing rest has moved the UpperArm."""
    v = A.hinge_verdict_platform(report(planar=True, neutral_roll_deg=34.0), platform_state=ZERO)
    assert v["status"] == "FAIL" and v["class"] == "FAIL_NEUTRAL"
    v2 = A.hinge_verdict_platform(report(planar=True, neutral_wrist_shift=15.0), platform_state=ZERO)
    assert v2["class"] == "FAIL_NEUTRAL"


def test_a_non_planar_elbow_is_a_path_failure_beyond_the_floor():
    """The authored (carrying-including) motion is NOT what a planar-hinge scorer should accept as 'beyond floor':
    an elbow that leaves the best planar hinge by more than the tolerance fails the path requirement."""
    rep = report(planar=False)          # forearm keeps its carrying component: it sits far from the planar best
    v = A.hinge_verdict_platform(rep, platform_state=ZERO)
    assert v["worst_beyond_floor_mm"] > A.HINGE_BEYOND_FLOOR_TOL_MM
    assert v["status"] == "FAIL" and v["class"] == "FAIL_PATH"


def test_the_bind_state_result_is_retained_as_a_diagnostic_not_dropped():
    v = A.hinge_verdict_platform(report(planar=True), platform_state=ZERO,
                                 bind_report=report(planar=True, hinge_error_deg=26.24))
    d = v["bind_state_diagnostic"]
    assert v["status"] == "PASS" and d["class"] == "FAIL_AXIS"
    assert abs(abs(d["ladder_axis_roll_to_hinge_deg"]["Left"]) - 26.24) < 0.2


def test_the_beyond_floor_tolerance_is_a_parameter_and_the_wrist_tolerance_is_not_reused():
    assert A.HINGE_BEYOND_FLOOR_TOL_MM > A.HINGE_WRIST_TOL_MM        # 5.8 mm was measured against a 6.0 mm line
    tight = A.hinge_verdict_platform(report(planar=True, hinge_error_deg=1.1), platform_state=ZERO, beyond_floor_tol_mm=1.0)
    assert tight["class"] == "FAIL_PATH"


def test_axis_gap_from_twist_reproduces_the_measured_values():
    # measured on lord-z-arm-v4-audit: roll -1.126 - 45*AT (Left), +1.157 + 45*AT (Right)
    assert A.hinge_axis_gap_from_twist(-1.126, 0.558, -1.0) == pytest.approx(-26.24, abs=0.05)
    assert A.hinge_axis_gap_from_twist(1.157, 0.666, +1.0) == pytest.approx(31.14, abs=0.05)
    assert A.hinge_axis_gap_from_twist(-1.126, 0.0, -1.0) == pytest.approx(-1.126)
