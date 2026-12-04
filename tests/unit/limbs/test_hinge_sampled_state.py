"""EXPERIMENTAL sampled-state scoring of the elbow hinge (achieved.hinge_verdict_sampled and helpers).

Evidence: builds/_work/arm-v4-lanes/platform-clips (Unity, lord-z-arm-v4-audit): the SDK's clips set Arm Twist far from zero
(proxy_tpose / proxy_ikpose read 0.112), the Mecanim elbow axis follows `base +- 45 * ArmTwist` on all 674 sampled side-frames,
and a state at 0.112 puts the wrist 32 mm off the authored hinge at 90 deg. The scorer must therefore neither accept 0.112
silently nor treat a small or unmeasured twist as zero. Every fixture is NEGATIVE: a state, a tolerance or a coverage gap that a
weaker scorer would have passed is asserted to still fail or stay unmeasured. The revised gate is EXPERIMENTAL until independently
reviewed; that label is asserted too."""
import math

import pytest

from factory.motion import achieved as A
from test_armprocess_hinge import hinge_record, make_dump

BASE = {"Left": -1.1257, "Right": 1.1571}       # measured axis roll at Arm Twist 0 (deg)
L_MM = {"Left": 302.6, "Right": 297.8}


def full_combined(axis=0.0001, wrist=0.001):
    row = {"max_d_axis_roll_deg": axis, "max_d_wrist_mm": wrist}
    return {st: {c: dict(row) for c in A.SAMPLED_REQUIRED_COMBINED} for st in ("twist_zero", "sampled")}


def state(side, twist, *, label="s", family="fam", flex=90.0, roll=None, sign_law=True):
    """A sampled state whose measured axis follows the law (the measured behaviour) unless `roll` overrides it."""
    sign = -1.0 if side == "Left" else 1.0
    r = A.hinge_axis_gap_from_twist(BASE[side], twist, sign) if roll is None else roll
    return {"label": label, "family": family, "side": side, "arm_twist": twist, "flex_deg": flex,
            "roll_to_hinge_deg": r, "forearm_len_mm": L_MM[side]}


def verdict(samples, **kw):
    kw.setdefault("combined", full_combined())
    return A.hinge_verdict_sampled(samples, base_roll_deg=BASE, **kw)


# ---- the tolerance: derived, not chosen ------------------------------------------------------------

def test_wrist_bound_is_the_contact_tolerance_over_the_fingertip_lever():
    assert A.sampled_wrist_bound_mm(10.0, 1.69) == 6.0
    assert A.sampled_wrist_bound_mm(10.0, 1.62) == 6.0          # the median lever gives the same rounded bound
    assert A.SAMPLED_WRIST_BOUND_MM == A.sampled_wrist_bound_mm()
    assert A.sampled_wrist_bound_mm(10.0, 1.25) == 8.0          # 8 mm needs a lever of 1.25: a hand shorter than any measured (min 1.15 is a curled fist)


def test_eight_millimetres_is_not_defensible_against_the_ten_millimetre_contact_tolerance():
    assert 8.0 * A.SAMPLED_FINGERTIP_LEVER_P95 > A.SAMPLED_CONTACT_TOL_MM
    assert A.SAMPLED_WRIST_BOUND_MM * A.SAMPLED_FINGERTIP_LEVER_P95 <= A.SAMPLED_CONTACT_TOL_MM + 0.2


def test_bound_derivation_refuses_nonsense():
    with pytest.raises(A.AchievedError):
        A.sampled_wrist_bound_mm(0.0, 1.6)
    with pytest.raises(A.AchievedError):
        A.sampled_wrist_bound_mm(10.0, 0.9)                     # a fingertip nearer the elbow than the wrist


def test_axis_deviation_formula_matches_the_measured_numbers():
    assert A.hinge_axis_wrist_deviation_mm(302.6, 90.0, 0.0) == 0.0
    assert A.hinge_axis_wrist_deviation_mm(302.6, 90.0, 6.156) == pytest.approx(32.5, abs=0.1)     # the SDK tpose/ikpose state
    assert A.hinge_axis_wrist_deviation_mm(302.6, 90.0, -6.156) == A.hinge_axis_wrist_deviation_mm(302.6, 90.0, 6.156)
    assert A.hinge_axis_wrist_deviation_mm(302.6, 0.0, 30.0) == pytest.approx(0.0, abs=1e-9)       # a straight arm has not bent yet
    assert A.hinge_axis_wrist_deviation_mm(302.6, 90.0, 1.1257) == pytest.approx(5.94, abs=0.02)   # twist zero sits ON the 6 mm bound


# ---- the resolution of the 0.02 / 0.112 conflict ---------------------------------------------------------

def test_the_sdk_tpose_twist_of_0_112_is_rejected_not_silently_accepted():
    """0.112 is the twist the platform's own proxy clips read. It is scored (not UNMEASURED) and it FAILS."""
    v = verdict([state("Left", 0.1118, label="proxy_tpose", flex=2.8), state("Right", 0.1118, label="proxy_tpose", flex=2.8)])
    assert v["status"] == "FAIL" and v["class"] == "FAIL_SAMPLED_DEVIATION"
    assert v["scored_samples"] == 2
    assert all(f["kind"] == "deviation" for f in v["failures"])
    # low own-flexion does not excuse it: a straight arm has ~2 mm only because nothing has bent yet
    assert v["per_family"]["fam"]["worst_deviation_at_own_flexion_mm"] < A.SAMPLED_WRIST_BOUND_MM < v["per_family"]["fam"]["worst_deviation_mm"]


def test_no_twist_that_a_defensible_bound_would_accept_includes_0_112():
    for bound in (A.SAMPLED_WRIST_BOUND_MM, 8.0, 10.0):
        v = verdict([state("Left", 0.1118), state("Right", 0.1118)], wrist_bound_mm=bound)
        assert v["status"] == "FAIL", bound


def test_twist_near_the_compensating_value_passes_and_the_window_is_narrow():
    # the law puts the axis on the authored hinge at Arm Twist -0.025 (Left) / -0.0257 (Right), not at zero
    assert verdict([state("Left", -0.025), state("Right", -0.0257)])["status"] == "PASS"
    assert verdict([state("Left", 0.0), state("Right", 0.0)])["status"] == "PASS"      # twist zero: on the bound, inside the 0.1 mm resolution
    assert verdict([state("Left", 0.03), state("Right", -0.08)])["status"] == "FAIL"   # 0.03 pushes the Left axis 2.5 deg off, -0.08 the Right 2.5 deg


def test_an_arm_twist_state_over_the_bound_is_rejected_per_family():
    ok = state("Left", -0.02, family="pose")
    bad = state("Left", 0.43, family="locomotion")
    v = verdict([ok, bad])
    assert v["status"] == "FAIL"
    assert v["per_family"]["pose"]["within_bound"] == 1 and v["per_family"]["locomotion"]["within_bound"] == 0
    assert v["per_family"]["locomotion"]["worst_deviation_mm"] > 100.0


# ---- unmeasured input is never zero ------------------------------------------------------------------------

@pytest.mark.parametrize("twist", [None, float("nan"), float("inf"), True, "0.0"])
def test_an_unmeasured_twist_is_unmeasured_never_zero(twist):
    s = state("Left", 0.0)
    s["arm_twist"] = twist
    v = verdict([s, state("Right", 0.0)])
    assert v["status"] == "UNMEASURED"
    assert v["scored_samples"] == 1 and any("Arm Twist was not measured" in m for m in v["unmeasured"])


@pytest.mark.parametrize("key", ["roll_to_hinge_deg", "flex_deg", "forearm_len_mm"])
def test_a_state_without_its_own_measured_axis_is_unmeasured(key):
    s = state("Right", 0.0)
    s[key] = None
    assert verdict([s])["status"] == "UNMEASURED"


def test_no_samples_is_unmeasured_and_a_missing_base_is_refused():
    assert verdict([])["status"] == "UNMEASURED"
    with pytest.raises(A.AchievedError):
        A.hinge_verdict_sampled([state("Left", 0.0)], base_roll_deg={"Left": -1.1}, combined=full_combined())


# ---- the per-frame law is verified, not assumed -----------------------------------------------------------------

def test_a_small_deviation_that_the_twist_law_does_not_explain_still_fails():
    """Arm Twist 0 with the axis 0.9 deg off would be within the 6 mm bound, but it is not what the law says a
    twist-zero state gives (-1.126): the state or the model is not what was assumed."""
    v = verdict([state("Left", 0.0, roll=-0.2)])
    assert v["status"] == "FAIL" and v["class"] == "FAIL_LAW"
    assert not [f for f in v["failures"] if f["kind"] == "deviation"]


def test_law_prediction_helper_is_the_documented_law():
    assert A.hinge_axis_gap_from_twist(BASE["Left"], 0.1118, -1.0) == pytest.approx(-6.157, abs=0.005)
    assert A.hinge_axis_gap_from_twist(BASE["Right"], 0.1118, 1.0) == pytest.approx(6.188, abs=0.005)


# ---- combined-motion coverage is required ---------------------------------------------------------------------------

def test_combined_coverage_is_required_in_both_states():
    v = verdict([state("Left", 0.0)], combined=None)
    assert v["status"] == "UNMEASURED" and len(v["unmeasured"]) == 2 * len(A.SAMPLED_REQUIRED_COMBINED)
    only_zero = full_combined()
    del only_zero["sampled"]
    v = verdict([state("Left", 0.0)], combined=only_zero)
    assert v["status"] == "UNMEASURED" and all("sampled state" in m for m in v["unmeasured"])
    missing_one = full_combined()
    del missing_one["twist_zero"]["cross"]
    v = verdict([state("Left", 0.0)], combined=missing_one)
    assert v["status"] == "UNMEASURED" and any("cross" in m and "twist_zero" in m for m in v["unmeasured"])


def test_an_elbow_that_depends_on_a_combined_motion_fails():
    bad = full_combined()
    bad["sampled"]["pronate"] = {"max_d_axis_roll_deg": 1.4, "max_d_wrist_mm": 0.0}
    v = verdict([state("Left", 0.0)], combined=bad)
    assert v["status"] == "FAIL" and v["class"] == "FAIL_COMBINED"
    bad2 = full_combined()
    bad2["twist_zero"]["raise"] = {"max_d_axis_roll_deg": 0.0, "max_d_wrist_mm": 3.0}
    assert verdict([state("Left", 0.0)], combined=bad2)["class"] == "FAIL_COMBINED"


def test_summarize_combined_takes_the_worst_case_over_bases_and_sides():
    rows = [{"state": "sampled", "combo": "raise", "d_axis_roll_deg": 0.01, "d_wrist_mm": 0.2},
            {"state": "sampled", "combo": "raise", "d_axis_roll_deg": -0.09, "d_wrist_mm": 0.1},
            {"state": "twist_zero", "combo": "cross", "d_axis_roll_deg": 0.0, "d_wrist_mm": 0.0}]
    s = A.summarize_combined(rows)
    assert s["sampled"]["raise"] == {"max_d_axis_roll_deg": 0.09, "max_d_wrist_mm": 0.2}
    assert set(s) == {"sampled", "twist_zero"}


# ---- the three states stay separate; runtime is never simulated ----------------------------------------------------------

def test_three_states_are_labelled_and_runtime_is_never_certified():
    v = verdict([state("Left", 0.0), state("Right", 0.0)])
    assert v["status"] == "PASS" and v["experimental"] is True and v["label"] == A.EXPERIMENTAL_LABEL
    tw = v["three_way"]
    assert set(tw) == {A.STATE_ZERO_TWIST_DIAGNOSTIC, A.STATE_SAMPLED_CLIP, A.STATE_RUNTIME_IK}
    assert tw[A.STATE_RUNTIME_IK]["status"] == "UNMEASURED_RUNTIME_ONLY" and len(tw[A.STATE_RUNTIME_IK]["unknowable_locally"]) >= 4
    assert v["runtime_certified"] is False                      # PASS is about the sampled clips only


def test_a_sampled_pass_cannot_be_read_as_a_runtime_pass_even_with_a_passing_diagnostic():
    diag = {"status": "PASS", "class": "PASS"}
    v = verdict([state("Left", -0.025)], twist_zero_verdict=diag)
    assert v["three_way"][A.STATE_ZERO_TWIST_DIAGNOSTIC]["status"] == "PASS"
    assert v["three_way"][A.STATE_RUNTIME_IK]["status"] != "PASS" and v["runtime_certified"] is False


# ---- hinge_verdict_platform: additive, the strict verdict is untouched -----------------------------------------------------

ZERO = {"Left": {"Arm Twist In-Out": 0.0, "Forearm Twist In-Out": 0.0}, "Right": {"Arm Twist In-Out": 0.0, "Forearm Twist In-Out": 0.0}}


def test_platform_verdict_is_unchanged_without_sampled_states_and_only_extended_with_them():
    rep = A.hinge_report(make_dump(planar=True), hinge_record())
    plain = A.hinge_verdict_platform(rep, platform_state=ZERO)
    assert "sampled_state" not in plain and "experimental" not in plain
    bad_samples = [state("Left", 0.1118, family="pose"), state("Right", 0.1118, family="pose")]
    ext = A.hinge_verdict_platform(rep, platform_state=ZERO, sampled_states=bad_samples, sampled_combined=full_combined(), sampled_base_roll_deg=BASE)
    for k in ("status", "class", "failures", "unmeasured", "tolerances", "structural_component", "worst_beyond_floor_mm"):
        assert ext[k] == plain[k], k                            # the strict twist-zero verdict is byte-for-byte the same
    assert ext["sampled_state"]["status"] == "FAIL" and ext["experimental"] == A.EXPERIMENTAL_LABEL
    assert ext["status"] == "PASS"                              # not merged: the diagnostic and the sampled verdict are reported apart
    assert ext["sampled_state"]["three_way"][A.STATE_ZERO_TWIST_DIAGNOSTIC]["status"] == "PASS"


def test_platform_verdict_still_refuses_a_missing_state_declaration_with_sampled_states():
    rep = A.hinge_report(make_dump(planar=True), hinge_record())
    with pytest.raises(A.AchievedError):
        A.hinge_verdict_platform(rep, platform_state={"Left": {"Arm Twist In-Out": 0.0}}, sampled_states=[state("Left", 0.0)],
                                 sampled_combined=full_combined(), sampled_base_roll_deg=BASE)


# ---- ladder axis helper and the authored frame ---------------------------------------------------------------------------------

def frame_side(side="Left"):
    return A.hinge_bind_local_frame(make_dump(planar=True), hinge_record())[side]


def test_hinge_bind_local_frame_is_a_perpendicular_authored_hinge_and_predicts_the_requested_flexion():
    fr = frame_side()
    assert A._dot(fr["h"], fr["u"]) == pytest.approx(0.0, abs=1e-6)
    f, reachable = A.predict_authored_forearm(fr, 90.0)
    assert reachable and A._angle_deg(fr["u"], f) == pytest.approx(90.0, abs=1e-4)


@pytest.mark.parametrize("roll", [0.0, 6.2, -6.2, 25.0])
def test_ladder_axis_roll_recovers_a_known_roll(roll):
    fr = frame_side()
    u, h = fr["u"], fr["h"]
    axis = A._rodrigues(h, u, math.radians(roll))
    rungs = [A._rodrigues(u, axis, math.radians(phi)) for phi in (30, 60, 90, 120)]
    got = A.ladder_axis_roll_deg(fr, rungs)
    assert abs(abs(got) - abs(roll)) < 1e-6
    if roll:
        other = A.ladder_axis_roll_deg(fr, [A._rodrigues(u, A._rodrigues(h, u, math.radians(-roll)), math.radians(p)) for p in (30, 60, 90, 120)])
        assert got * other < 0                                   # the sign is the direction of the roll


def test_ladder_axis_roll_refuses_to_fit_from_fewer_than_three_bent_rungs():
    fr = frame_side()
    u, h = fr["u"], fr["h"]
    assert A.ladder_axis_roll_deg(fr, [A._rodrigues(u, h, math.radians(p)) for p in (30, 60)]) is None
    assert A.ladder_axis_roll_deg(fr, [A._rodrigues(u, h, math.radians(p)) for p in (2, 4, 6, 8)]) is None    # all below the minimum flexion
