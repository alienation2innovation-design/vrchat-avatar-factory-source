"""factory.limbs.twistlimits: B7's five criteria on HAND-MADE measurements.

Every input here is written by hand so the evaluator is proved before any
Unity run exists. The negatives are the point: an UNDEFINED sample must not
count as reached, a jump must fail continuity, a one-sided window must fail
the bidirectional range, and a missing number is a FAIL, never a pass."""
from __future__ import annotations

import math

import numpy as np
import pytest

from factory.limbs import mechoracle
from factory.limbs import twistlimits as T

X = [1.0, 0.0, 0.0]


def dec(twist_deg, swing_deg=0.0, axis=X):
    """An emitted decomposition, built from a real quaternion swing * twist."""
    q = mechoracle.qmul(mechoracle.qaxis([0.0, 1.0, 0.0], swing_deg), mechoracle.qaxis(axis, twist_deg)) \
        if swing_deg else mechoracle.qaxis(axis, twist_deg)
    r = mechoracle.decompose(q, axis, T.MAX_VALID_SWING_DEG)
    return {"status": "DEFINED" if r["valid"] else "UNDEFINED",
            "twist_deg": r["twist_deg"], "swing_deg": r["swing_deg"], "projection_norm": r["twist_norm"],
            "q_wxyz": [float(v) for v in q], "axis": list(axis), "reason": r["reason"]}


def undefined():
    return dec(0.0, swing_deg=175.0)


def sweep(twists, bind_muscle=0.0, back=0.0):
    n = len(twists)
    samples = []
    for k, t in enumerate(twists):
        m = -1.0 + 2.0 * k / (n - 1)
        d = t if isinstance(t, dict) else dec(t)
        samples.append({"step": k, "muscle": m, "readback_muscle": m, "bone": d, "chain": d})
    return {"bind_muscle": bind_muscle, "samples": samples,
            "return_to_rest": {"arm_chain_max_vs_bind_deg": back, "arm_chain_max_vs_neutral_deg": back}}


def linear(lo, hi, n=41):
    return [lo + (hi - lo) * k / (n - 1) for k in range(n)]


def side(arm=None, fore=None, neutral=0.0, combined_twist=20.0):
    return {"roundtrip": {"arm_chain_max_delta_deg": neutral},
            "sweeps": {"Arm Twist In-Out": arm or sweep(linear(-90, 90)),
                       "Forearm Twist In-Out": fore or sweep(linear(-90, 90))},
            "combined": {"status": "POSED",
                         "bone": dec(combined_twist, swing_deg=70.0), "chain": dec(combined_twist, swing_deg=70.0)}}


def test_a_centred_linear_window_passes_every_criterion():
    r = T.evaluate_side(side())
    assert r["pass"], r
    c2 = r["criteria"]["2_range"]["Arm Twist In-Out"]
    assert c2["min_deg"] == pytest.approx(-90) and c2["max_deg"] == pytest.approx(90)


def test_an_undefined_sample_is_never_reached():
    # the only sample past +45 is UNDEFINED: the range must NOT be reached
    tw = linear(-90, 40)
    tw[-1] = undefined()
    s = sweep(tw)
    ser = T.series(s["samples"])
    assert ser[-1][1] is None
    rr = T.reach(ser, 0.0)
    assert not rr["pass"] and rr["undefined"] == 1 and rr["max_deg"] < 45
    # and it fails continuity outright
    cc = T.continuity(ser, 0.0)
    assert not cc["pass"] and "UNDEFINED" in cc["reason"]


def test_an_undefined_combined_pose_is_a_failed_measurement_not_zero():
    s = side()
    s["combined"]["bone"] = undefined()
    r = T.evaluate_side(s)
    c5 = r["criteria"]["5_combined"]
    assert not c5["pass"] and c5["twist_deg"] is None and "failed measurement" in c5["reason"]
    assert not r["pass"]


def test_a_discontinuity_fails_continuity():
    tw = linear(-90, 90)
    tw[25:] = [t + 30.0 for t in tw[25:]]  # one 34.5 deg step among 4.5 deg steps
    cc = T.continuity(T.series(sweep(tw)["samples"]), 0.0)
    assert not cc["pass"] and "median" in cc["reason"]


def test_a_slope_reversal_fails_continuity():
    tw = [abs(t) for t in linear(-90, 90)]  # V-shaped: goes down then up
    cc = T.continuity(T.series(sweep(tw)["samples"]), 0.0)
    assert not cc["pass"] and cc["reversals"] == 1


def test_a_one_sided_window_fails_the_bidirectional_range():
    # B6's failure mode: the bind sits near the end of the window
    tw = linear(-36, 144)
    rr = T.reach(T.series(sweep(tw)["samples"]), 0.0)
    assert not rr["pass"] and rr["min_deg"] == pytest.approx(-36)
    assert not T.evaluate_side(side(arm=sweep(tw)))["pass"]


def test_a_flat_sweep_fails_rather_than_passing_continuity():
    cc = T.continuity(T.series(sweep([0.0] * 41)["samples"]), 0.0)
    assert not cc["pass"] and "does not move" in cc["reason"]


def test_a_sweep_crossing_180_is_unwrapped_from_the_bind_anchor():
    raw = linear(60, 240)  # centred on 150; wraps past 180
    wrapped = [mechoracle.wrap(t - 150.0) for t in raw]  # relative to bind: -90..+90, but emitted wrapped
    wrapped = [mechoracle.wrap(t + 170.0) for t in wrapped]  # a constant offset that crosses +/-180
    s = sweep(wrapped, bind_muscle=0.0)
    cc = T.continuity(T.series(s["samples"]), 0.0)
    assert cc["pass"], cc


def test_neutral_and_return_tolerances_are_0_01_deg():
    assert T.evaluate_side(side(neutral=0.009))["criteria"]["1_neutral"]["pass"]
    assert not T.evaluate_side(side(neutral=0.011))["criteria"]["1_neutral"]["pass"]
    r = T.evaluate_side(side(fore=sweep(linear(-90, 90), back=0.02)))
    assert not r["criteria"]["4_return"]["Forearm Twist In-Out"]["pass"] and not r["pass"]


def test_a_missing_measurement_fails_with_a_reason():
    s = side()
    del s["sweeps"]["Forearm Twist In-Out"]
    s["roundtrip"] = {}
    r = T.evaluate_side(s)
    assert not r["pass"]
    assert r["criteria"]["1_neutral"]["reason"] == "no round-trip measurement"
    assert "no sweep" in r["criteria"]["2_range"]["Forearm Twist In-Out"]["reason"]


def test_the_independent_check_catches_a_misreported_twist():
    s = side()
    s["combined"]["bone"]["twist_deg"] += 0.5  # the emitted number disagrees with its own quaternion
    c5 = T.evaluate_side(s)["criteria"]["5_combined"]
    assert not c5["pass"] and "disagrees" in c5["reason"]


def test_a_case_needs_both_sides():
    doc = {"measured": True, "sides": {"Left": side()}}
    assert not T.evaluate_case(doc)["pass"]
    doc["sides"]["Right"] = side()
    assert T.evaluate_case(doc)["pass"]
    assert not T.evaluate_case({"measured": False})["pass"]


def test_control_diff_sees_values_and_status():
    a = {"measured": True, "sides": {"Left": side()}}
    b = {"measured": True, "sides": {"Left": side()}}
    assert T.control_diff(a, b)[0] == 0.0
    b["sides"]["Left"]["sweeps"]["Arm Twist In-Out"]["samples"][3]["bone"] = dec(-80.0)
    d, where = T.control_diff(a, b)
    assert d > 0.01 and "sweep/Arm Twist In-Out/03/bone" in where
    b = {"measured": True, "sides": {"Left": side()}}
    b["sides"]["Left"]["combined"]["chain"] = undefined()
    assert math.isinf(T.control_diff(a, b)[0])


def test_the_fixture_undefined_rule_is_mechoracles_170_deg_swing():
    # cos(85 deg) projection norm == a 170 deg swing bound
    assert math.cos(math.radians(T.MAX_VALID_SWING_DEG) / 2.0) == pytest.approx(math.cos(math.radians(85.0)))
    assert dec(0.0, swing_deg=169.0)["status"] == "DEFINED"
    assert dec(0.0, swing_deg=171.0)["status"] == "UNDEFINED"
    assert np.isfinite(dec(30.0, swing_deg=100.0)["twist_deg"])
