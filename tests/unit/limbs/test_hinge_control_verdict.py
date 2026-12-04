"""Control-relative hinge verdict (EXPERIMENTAL_UNREVIEWED).

Evidence behind it (builds/_work/arm-v4-lanes/robot-control/run1): the stock VRChat robot fails the sampled-state
deviation bound on 99.3% of the same sampled clip frames as Lord Z (94.2%) with the identical law slope, so the
acceptance criterion is built from twist-independent quantities. The independent review
(builds/_work/arm-v4-lanes/gate-review/adv.py) found inputs that PASSed silently; each has a negative test below.

Note on the measured Lord Z numbers: this criterion does NOT clear Lord Z on the real evidence -- the strict
verdict's neutral failure (upper arm rolled 11.0 / -15.1 deg at the bind-reproducing rest) is carried, and the
carrying-floor limit awaits an authoring ruling. The synthetic clean strict verdict below only tests the arithmetic.
"""
import pytest

from factory.motion import achieved as A

BASE = {"Left": -1.126, "Right": 1.157}                     # Lord Z axis roll at Arm Twist 0 (measured)
CONTROL = {"label": "vrchat-sample-robot", "base_roll_deg": {"Left": 1.405, "Right": -1.405}}
FLOOR = {"Left": 46.5, "Right": 61.9}


def samples(base=BASE, twists=(0.0, 0.112, -0.087, 0.229, 0.62), resid=0.0, sides=("Left", "Right")):
    out = []
    for side in sides:
        sign = -1.0 if side == "Left" else 1.0
        for i, t in enumerate(twists):
            out.append({"label": "s%d" % i, "side": side, "arm_twist": t,
                        "roll_to_hinge_deg": base[side] + sign * 45.0 * t + resid})
    return out


def strict(failures=(), status=None):
    return {"status": status or ("FAIL" if failures else "PASS"), "class": None, "failures": list(failures), "unmeasured": []}


def run(**kw):
    args = dict(samples=samples(), base_roll_deg=BASE, control=CONTROL, strict_verdict=strict(),
                carrying_floor_mm=FLOOR, carrying_floor_limit_mm=100.0)
    args.update(kw)
    return A.hinge_verdict_control(**args)


def test_the_arithmetic_passes_with_a_clean_strict_verdict_and_a_ruled_carrying_limit():
    v = run()
    assert v["status"] == "PASS" and v["class"] is None
    assert v["label"] == A.EXPERIMENTAL_LABEL and v["acceptance_gate"] is False and v["runtime_certified"] is False
    assert v["control_count"] == 1 and "one control" in v["control_sensitivity"]
    assert v["zero_twist_axis_offset"]["Left"]["candidate_deg"] < v["zero_twist_axis_offset"]["Left"]["control_deg"]


def test_high_twist_states_are_not_judged_by_a_millimetre_bound():
    """Twist 0.62 implies a large wrist deviation; the platform sets it and the control shares it, so it is a diagnostic."""
    assert run(samples=samples(twists=(0.0, 0.62, 1.1)))["status"] == "PASS"


def test_a_zero_twist_axis_offset_over_the_tolerance_fails():
    b = {"Left": -3.0, "Right": 1.157}
    v = run(base_roll_deg=b, samples=samples(base=b), control={"label": "c", "base_roll_deg": {"Left": 5.0, "Right": -5.0}})
    assert v["status"] == "FAIL" and v["class"] == "FAIL_AXIS"


def test_an_offset_worse_than_the_stock_control_fails_even_under_the_absolute_tolerance():
    v = run(control={"label": "c", "base_roll_deg": {"Left": 0.5, "Right": -0.5}})
    assert v["status"] == "FAIL" and v["class"] == "FAIL_AXIS_VS_CONTROL"


def test_a_rig_that_does_not_obey_the_twist_law_fails():
    assert run(samples=samples(resid=0.6))["class"] == "FAIL_LAW"


def test_a_slope_zero_rig_sampled_across_twists_fails_the_law():
    flat = [dict(s, roll_to_hinge_deg=BASE[s["side"]]) for s in samples()]
    assert run(samples=flat)["class"] == "FAIL_LAW"


def test_a_missing_control_is_unmeasured_never_pass():
    v = run(control={})
    assert v["status"] == "UNMEASURED" and "control" in v["unmeasured"][0]


def test_an_unlabelled_control_is_not_a_provenance():
    v = run(control={"base_roll_deg": CONTROL["base_roll_deg"]})
    assert v["status"] == "UNMEASURED" and "unlabelled" in " ".join(v["unmeasured"])


def test_a_control_whose_sides_are_not_mirror_images_is_suspect():
    v = run(control={"label": "c", "base_roll_deg": {"Left": 1.4, "Right": 1.4}})
    assert v["status"] == "UNMEASURED" and "mirror" in " ".join(v["unmeasured"])


def test_a_missing_strict_verdict_is_unmeasured():
    assert run(strict_verdict=None)["status"] == "UNMEASURED"


def test_missing_arm_twist_is_never_taken_as_zero():
    bad = samples()
    bad[1]["arm_twist"] = None
    assert run(samples=bad)["status"] == "UNMEASURED"


def test_no_sampled_states_is_unmeasured():
    assert run(samples=[])["status"] == "UNMEASURED"


# ---- each defect the independent review reproduced (D1-D4) ------------------------------------------------

def test_D1_a_strict_fail_with_no_listed_failures_is_not_a_pass():
    v = run(strict_verdict={"status": "FAIL", "failures": []})
    assert v["status"] == "FAIL" and v["class"] == "FAIL_STRICT_UNCLASSIFIED"


def test_D1_a_strict_failure_of_unrecognised_or_missing_kind_is_carried():
    for f in ({"kind": "mystery", "side": "Left", "label": "x", "why": ["broken"]}, {"side": "Left", "label": "x", "why": ["broken"]}):
        v = run(strict_verdict=strict([f]))
        assert v["status"] == "FAIL" and v["class"] == "FAIL_STRICT_UNCLASSIFIED", f


def test_D1_a_strict_unmeasured_status_with_an_empty_list_is_unmeasured():
    assert run(strict_verdict={"status": "UNMEASURED", "failures": [], "unmeasured": []})["status"] == "UNMEASURED"


def test_D1_an_unknown_strict_status_is_unmeasured():
    assert run(strict_verdict={"status": "???", "failures": []})["status"] == "UNMEASURED"


def test_the_strict_neutral_failure_is_carried_unchanged():
    neutral = {"kind": "neutral", "side": "Left", "label": "rest_matrix",
               "why": ["the bind-reproducing rest has the UpperArm rolled 11.0 deg off the approved neutral (> 1.0)"]}
    v = run(strict_verdict=strict([neutral]))
    assert v["status"] == "FAIL" and v["class"] == "FAIL_NEUTRAL"


@pytest.mark.parametrize("why,kind", [(["bends the wrong way"], "path"), (["bends backwards"], "path"),
                                      (["elbow is inverted"], "path"), (["anything"], "sense")])
def test_D2_every_encoding_of_a_wrong_way_bend_is_a_sense_failure(why, kind):
    v = run(strict_verdict=strict([{"kind": kind, "side": "Right", "label": "elbow_90", "why": why}]))
    assert v["status"] == "FAIL" and v["class"] == "FAIL_SENSE"


def test_a_bind_state_wrist_failure_alone_is_set_aside_and_reported():
    path = {"kind": "path", "side": "Left", "label": "elbow_90", "why": ["wrist 88.0 mm > 6.0"]}
    v = run(strict_verdict=strict([path]))
    assert v["status"] == "PASS" and v["strict"]["set_aside_bind_state_failures"] == [{"kind": "path", "label": "Left elbow_90"}]


def test_D3_samples_at_zero_twist_only_never_exercise_the_slope():
    v = run(samples=samples(twists=(0.0, 0.0, 0.0)))
    assert v["status"] == "UNMEASURED" and "never exercised" in " ".join(v["unmeasured"])


def test_D3_a_side_with_no_samples_is_unmeasured():
    v = run(samples=samples(sides=("Left",)))
    assert v["status"] == "UNMEASURED" and "Right" in " ".join(v["unmeasured"])


def test_D3_states_with_no_zero_twist_anchor_are_unmeasured():
    v = run(samples=samples(twists=(0.11, 0.3, 0.62)))
    assert v["status"] == "UNMEASURED" and "zero-twist" in " ".join(v["unmeasured"])


def test_an_unruled_carrying_floor_holds_the_verdict_at_unmeasured():
    """The strict gate failed the carrying floor; dropping it silently was a relaxation (review, question 5)."""
    v = run(carrying_floor_limit_mm=None)
    assert v["status"] == "UNMEASURED" and "ruling" in " ".join(v["unmeasured"])
    assert v["carrying_floor"]["judged"] is False


def test_the_carrying_floor_is_judged_against_an_explicit_limit():
    v = run(carrying_floor_limit_mm=10.0)
    assert v["status"] == "FAIL" and v["class"] == "FAIL_CARRYING"


def test_an_explicit_limit_with_no_measurement_is_unmeasured():
    assert run(carrying_floor_mm=None)["status"] == "UNMEASURED"


def test_the_base_roll_must_be_declared_for_both_sides():
    with pytest.raises(A.AchievedError):
        run(base_roll_deg={"Left": 1.0})
