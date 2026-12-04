"""factory/limbs/calibration.py, pure: the per-term secant, its refusals, the
window phase, the record and its binding, the measurement's sign, and the
module's hygiene (no rig's numbers in it)."""
from __future__ import annotations

import copy
import io
import re
import tokenize
from pathlib import Path

import numpy as np
import pytest

from factory.limbs import calibration as C
from factory.limbs import mechoracle as O

CAND = "a" * 64
OTHER = "b" * 64
REF = "computed_tpose_swing"
TWIST = {"upper_arm": 1.0, "lower_arm": 1.0}
IDENT = {"reference_mode": REF, "solver_version": "s1", "unity_version": "2022.3.22f1", "humanoid_twist": TWIST}
BONES = ("LeftUpperArm", "LeftLowerArm", "RightUpperArm", "RightLowerArm")


def session(**kw):
    return C.new_session(candidate_sha256=CAND, reference_mode=REF, humanoid_twist=TWIST, **kw)


class Rig:
    """A measurement model: residual per term as a function of the settings."""

    def __init__(self, off, k, *, quad=0.0, couple=0.0, base=None, gain=0.0, noise=0.0, seed=0):
        self.off, self.k, self.quad, self.couple = off, k, quad, couple
        self.base = base or {b: 0.0 for b in BONES}
        self.gain, self.noise = gain, noise
        self.rng = np.random.default_rng(seed)

    def residuals(self, roll):
        out = {}
        for seg, other in (("upper_arm", "forearm"), ("forearm", "upper_arm")):
            out[seg] = {}
            for side in C.SIDES:
                r = roll[seg][side]
                v = (self.off[seg][side] + self.k[seg][side] * r + self.quad * r * r
                     + self.couple * roll[other][side])
                out[seg][side] = float(v + (self.rng.normal(0.0, self.noise) if self.noise else 0.0))
        return out

    def angles(self, roll):
        return {C.window_bone(seg, side): self.base[C.window_bone(seg, side)] + self.gain * roll[seg][side]
                for seg in C.SEGMENTS for side in C.SIDES}


def probe(run, rig, settings, cand=CAND, ident=IDENT):
    return C.make_probe(run=run, candidate_sha256=cand, identity=copy.deepcopy(ident),
                        roll_deg=settings["roll_deg"], window_shift_deg=settings["window_shift_deg"],
                        residuals_deg=rig.residuals(settings["roll_deg"]), bind_angle_deg=rig.angles(settings["roll_deg"]))


def drive(s, rig, steps=20):
    probes, plans = [], []
    for i in range(steps):
        p = C.plan(s, probes)
        plans.append(p)
        if p["status"] == "CONVERGED":
            return probes, plans
        probes = C.add_probe(s, probes, probe("run%02d" % i, rig, p["next"]))
    raise AssertionError("did not converge")


def lin(ua_off=(30.0, -12.0), ua_k=(0.8, -1.3), fa_off=(7.0, 25.0), fa_k=(1.1, 0.6), **kw):
    return Rig({"upper_arm": dict(zip(C.SIDES, ua_off)), "forearm": dict(zip(C.SIDES, fa_off))},
               {"upper_arm": dict(zip(C.SIDES, ua_k)), "forearm": dict(zip(C.SIDES, fa_k))}, **kw)


# ---------------------------------------------------------------- solver

def test_linear_upper_arm_converges_in_one_secant_step():
    s, rig = session(), lin()
    probes = []
    for i in range(3):
        probes = C.add_probe(s, probes, probe("r%d" % i, rig, C.plan(s, probes)["next"]))
    # baseline, first step, ONE secant step: the third probe sits on the root
    for side in C.SIDES:
        assert abs(probes[2]["residuals_deg"]["upper_arm"][side]) < 1e-3
    assert probes[1]["settings"]["roll_deg"]["upper_arm"]["Left"] == C.DEFAULT_FIRST_STEP_DEG
    assert probes[2]["settings"]["roll_deg"]["upper_arm"]["Left"] == pytest.approx(-30.0 / 0.8, abs=1e-4)
    assert probes[2]["settings"]["roll_deg"]["upper_arm"]["Right"] == pytest.approx(-12.0 / 1.3, abs=1e-4)
    assert C.plan(s, probes)["phase"] == "forearm"


def test_full_linear_run_converges_and_the_windows_follow_the_bind():
    base = {"LeftUpperArm": -40.0, "LeftLowerArm": 61.0, "RightUpperArm": 33.0, "RightLowerArm": -70.0}
    s, rig = session(), lin(base=base)
    probes, plans = drive(s, rig)
    final = plans[-1]
    assert final["status"] == "CONVERGED" and final["certifying_probe"] == probes[-1]["run"]
    assert [p["phase"] for p in plans[:-1]].count("windows") == 1
    for b, v in base.items():
        assert final["solution"]["window_shift_deg"][b] == pytest.approx(v, abs=0.01)
    for seg in C.SEGMENTS:
        for side in C.SIDES:
            assert abs(probes[-1]["residuals_deg"][seg][side]) < s["declared"]["tolerance_deg"]


def test_nonlinear_and_coupled_terms_iterate_to_the_tolerance():
    s, rig = session(max_probes=20), lin(quad=0.002, couple=0.03)
    probes, plans = drive(s, rig, steps=20)
    assert len(probes) > 5                        # the curvature costs extra secant steps
    for seg in C.SEGMENTS:
        for side in C.SIDES:
            assert abs(probes[-1]["residuals_deg"][seg][side]) < 0.05


def test_noisy_measurements_still_converge():
    s, rig = session(), lin(noise=0.004, seed=7)
    probes, plans = drive(s, rig)
    assert plans[-1]["status"] == "CONVERGED" and len(probes) <= s["declared"]["max_probes"]


def test_a_setting_that_does_not_move_its_residual_is_refused():
    s = session()
    rig = lin(fa_k=(0.001, 0.6))                  # the Left forearm roll moves nothing
    probes = []
    with pytest.raises(C.CalibrationError) as e:
        for i in range(12):
            probes = C.add_probe(s, probes, probe("r%d" % i, rig, C.plan(s, probes)["next"]))
    assert e.value.code == "ZERO_SLOPE" and "forearm.Left" in e.value.detail


def test_a_diverging_secant_is_refused():
    s = session()
    rig = lin(ua_off=(30.0, 0.0), ua_k=(0.06, 1.0))   # slope above MIN_SLOPE, root far beyond 180
    probes = []
    with pytest.raises(C.CalibrationError) as e:
        for i in range(5):
            probes = C.add_probe(s, probes, probe("r%d" % i, rig, C.plan(s, probes)["next"]))
    assert e.value.code == "DIVERGED"


def test_no_convergence_within_the_budget_is_refused():
    s = session(max_probes=3)
    rig = lin(quad=0.004)
    probes = []
    with pytest.raises(C.CalibrationError) as e:
        for i in range(6):
            probes = C.add_probe(s, probes, probe("r%d" % i, rig, C.plan(s, probes)["next"]))
    assert e.value.code == "NOT_CONVERGED"


def test_probes_of_another_candidate_reference_or_twist_are_refused():
    s, rig = session(), lin()
    base = C.plan(s, [])["next"]
    probes = C.add_probe(s, [], probe("r0", rig, base))
    with pytest.raises(C.CalibrationError) as e:
        C.add_probe(s, probes, probe("r1", rig, base, cand=OTHER))
    assert e.value.code == "MIXED_CANDIDATE"
    with pytest.raises(C.CalibrationError) as e:
        C.add_probe(s, probes, probe("r1", rig, base, ident=dict(IDENT, reference_mode="computed_tpose")))
    assert e.value.code == "MIXED_REFERENCE"
    with pytest.raises(C.CalibrationError) as e:
        C.add_probe(s, probes, probe("r1", rig, base, ident=dict(IDENT, solver_version="s2")))
    assert e.value.code == "MIXED_REFERENCE"
    with pytest.raises(C.CalibrationError) as e:
        C.add_probe(s, probes, probe("r1", rig, base, ident=dict(IDENT, humanoid_twist={"upper_arm": 0.5,
                                                                                         "lower_arm": 1.0})))
    assert e.value.code == "MIXED_IDENTITY"
    with pytest.raises(C.CalibrationError) as e:
        C.add_probe(s, probes, probe("r0", rig, base))
    assert e.value.code == "DUPLICATE_RUN"


def test_the_secant_uses_only_points_that_share_the_terms_context():
    s, rig = session(), lin()
    w0 = {b: 0.0 for b in BONES}
    at = lambda ua, fa, w: {"roll_deg": {"upper_arm": {"Left": ua, "Right": 0.0},    # noqa: E731
                                         "forearm": {"Left": fa, "Right": 0.0}}, "window_shift_deg": w}
    probes = C.add_probe(s, [], probe("a", rig, at(0.0, 0.0, w0)))
    probes = C.add_probe(s, probes, probe("b", rig, at(10.0, 5.0, w0)))   # the forearm moved too
    fit = C.plan(s, probes)["terms"]["upper_arm.Left"]["fit"]
    # "a" has another forearm setting: not a secant partner; no pair anywhere -> first step
    assert fit["method"].startswith("first step")


def test_a_slope_is_borrowed_across_contexts_and_says_so():
    s, rig = session(), lin()
    w0 = {b: 0.0 for b in BONES}
    w1 = dict(w0, LeftUpperArm=12.0)
    at = lambda ua, w: {"roll_deg": {"upper_arm": {"Left": ua, "Right": 0.0},        # noqa: E731
                                     "forearm": {"Left": 0.0, "Right": 0.0}}, "window_shift_deg": w}
    probes = C.add_probe(s, [], probe("a", rig, at(0.0, w0)))
    probes = C.add_probe(s, probes, probe("b", rig, at(20.0, w0)))
    probes = C.add_probe(s, probes, probe("c", rig, at(3.0, w1)))       # windows changed
    fit = C.plan(s, probes)["terms"]["upper_arm.Left"]["fit"]
    assert fit["method"].startswith("newton, slope borrowed")
    assert fit["next"] == pytest.approx(-30.0 / 0.8, abs=1e-4)


# ---------------------------------------------------------------- record

def _converged():
    s, rig = session(), lin(base={b: 10.0 for b in BONES})
    probes, plans = drive(s, rig)
    rec = C.calibration_record(s, probes, plans[-1], candidate={"sha256": CAND, "path": "x.blend"},
                               code={"commit": "c"})
    return rec


def test_the_record_is_bound_and_self_verifying():
    rec = _converged()
    assert rec["schema"] == C.SCHEMA and rec["record_sha256"] == C.record_digest(rec)
    st = C.check_record(rec, candidate_sha256=CAND, reference_mode=REF)
    assert st["humanoid_reference"] == REF and st["humanoid_twist"] == TWIST
    assert set(st["reference_roll"]) == {"Left", "Right", "LeftForearm", "RightForearm"}
    assert st["twist_window_shift"] == {b: 10.0 for b in BONES}
    assert C.check_record(rec, candidate_sha256=CAND) == st      # reference not asked: the record's


@pytest.mark.parametrize("mutate,code", [
    (lambda r: None, "MIXED_CANDIDATE"),
    (lambda r: r["solution"]["roll_deg"]["upper_arm"].update(Left=1.0), "BAD_RECORD"),
    (lambda r: r.update(schema="x"), "BAD_RECORD"),
])
def test_record_refusals(mutate, code):
    rec = _converged()
    mutate(rec)
    with pytest.raises(C.CalibrationError) as e:
        C.check_record(rec, candidate_sha256=OTHER if code == "MIXED_CANDIDATE" else CAND)
    assert e.value.code == code


def test_a_record_for_another_reference_is_refused():
    with pytest.raises(C.CalibrationError) as e:
        C.check_record(_converged(), candidate_sha256=CAND, reference_mode="computed_tpose")
    assert e.value.code == "MIXED_REFERENCE"


def test_no_record_from_an_unconverged_plan():
    s, rig = session(), lin()
    probes = C.add_probe(s, [], probe("a", rig, C.plan(s, [])["next"]))
    with pytest.raises(C.CalibrationError) as e:
        C.calibration_record(s, probes, C.plan(s, probes), candidate={"sha256": CAND}, code={})
    assert e.value.code == "NOT_CONVERGED"


# ---------------------------------------------------------------- measurement

def _dump(ua_twist, fa_twist, swing=0.0):
    rng = np.random.default_rng(3)
    names = ["UpperArm", "LowerArm", "Hand"]
    bones, bind, rt = [], [], []
    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        pos = [np.array([0.2 * sx, 1.4, 0.0]), np.array([0.45 * sx, 1.2, 0.05]), np.array([0.68 * sx, 1.05, 0.1])]
        for i, n in enumerate(names):
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            bones.append({"name": side + n})
            bind.append(O.q_to_row(pos[i], q))
            if n == "UpperArm":
                perp = np.cross(pos[1] - pos[0], [0.0, 0.0, 1.0])      # a swing axis: normal to the bone
                q = O.qmul(O.qmul(O.qaxis(pos[1] - pos[0], ua_twist), O.qaxis(perp, swing)), q)
            elif n == "LowerArm":
                q = O.qmul(O.qaxis(pos[2] - pos[1], fa_twist), q)
            rt.append(O.q_to_row(pos[i], q))
    rows = [{"source": "rest", "case": "bind.imported", "transforms": bind},
            {"source": "rest_matrix", "case": C.ROUND_TRIP_CASE, "transforms": rt},
            {"source": "sweep", "sweep": C.CROSSCHECK_SWEEP, "transforms": rt}]
    return {"schema": C.POSE_TRANSFORMS_SCHEMA, "bones": bones, "poses": rows}


def test_the_residual_is_the_segments_own_axis_twist():
    got = C.round_trip_residuals(_dump(12.5, -7.25))["residuals_deg"]
    for side in C.SIDES:
        assert got["upper_arm"][side] == pytest.approx(12.5, abs=1e-4)
        assert got["forearm"][side] == pytest.approx(-7.25, abs=1e-4)


def test_a_swing_is_not_read_as_roll():
    got = C.round_trip_residuals(_dump(0.0, 0.0, swing=15.0))["residuals_deg"]
    assert all(abs(got["upper_arm"][s]) < 1e-3 for s in C.SIDES)


def test_two_measurements_of_one_neutral_must_agree():
    d = _dump(5.0, 0.0)
    other = _dump(5.5, 0.0)
    with pytest.raises(C.CalibrationError) as e:
        C.round_trip_residuals(d, other)
    assert e.value.code == "CROSSCHECK"


def _ar(entries):
    return {"humanoid": {"authored_limits": entries}}


def test_windows_are_read_as_pure_shifts_of_unitys_default():
    w = C.windows_applied(_ar([{"human": "LeftLowerArm", "unity_defaults": ["0:Left Forearm Twist In-Out[-90,90]"],
                                "authored": ["0:Left Forearm Twist In-Out[-20.5,159.5] (default shifted 69.5)"],
                                "center_authored": []}]), "2022.3.22f1")
    assert w["LeftLowerArm"]["shift_deg"] == pytest.approx(69.5) and w["LeftLowerArm"]["window"] == [-20.5, 159.5]
    assert w["RightUpperArm"]["shift_deg"] == 0.0 and w["RightUpperArm"]["source"].startswith("Unity default")
    assert C.muscle_to_angle(0.5, w["LeftLowerArm"]["window"]) == pytest.approx(79.75)
    assert C.muscle_to_angle(-0.5, w["LeftLowerArm"]["window"]) == pytest.approx(-10.25)


@pytest.mark.parametrize("entry,version,code", [
    ({"human": "LeftUpperArm", "authored": ["0:x[-100,90]"]}, "2022.3.22f1", "NOT_PURE_SHIFT"),
    ({"human": "LeftUpperArm", "authored": ["0:x[-100,80]"], "center_authored": ["0,0,5"]}, "2022.3.22f1",
     "NOT_PURE_SHIFT"),
    ({"human": "LeftUpperArm", "unity_defaults": ["0:x[-80,80]"], "authored": ["0:x[-90,70]"]}, "2022.3.22f1",
     "UNITY_DEFAULTS"),
    ({"human": "LeftUpperArm", "authored": ["0:x[-100,80]"]}, "6000.0.0f1", "UNITY_DEFAULTS"),
])
def test_window_refusals(entry, version, code):
    with pytest.raises(C.CalibrationError) as e:
        C.windows_applied(_ar([entry]), version)
    assert e.value.code == code


def test_a_muscle_at_its_window_end_is_not_converted():
    w = C.windows_applied(_ar([]), "2022.3.22f1")
    muscles = {C.TWIST_MUSCLE[seg].format(side=side): 0.2 for seg in C.SEGMENTS for side in C.SIDES}
    muscles["Right Forearm Twist In-Out"] = 1.0
    with pytest.raises(C.CalibrationError) as e:
        C.bind_twist({"rest_matrix": {"handler_reads_bind_as": {"arm_muscles": muscles}}}, {}, w)
    assert e.value.code == "WINDOW_END"


# ---------------------------------------------------------------- hygiene

MODULE = Path(C.__file__)
#: every value B6/B8/B11 measured or applied on one rig, and its candidate
RIG_VALUES = ("59.94", "58.96", "17.71", "9.367", "53.89", "77.6", "77.5", "52.84", "68.3", "68.2", "57.78",
              "56.95", "d5f8fe43", "b49d6ae0", "c493fe6c", "0.574", "0.598", "0.862")
#: the declared method constants (and indices/precisions) are the only numbers in code
ALLOWED_NUMBERS = {0, 1, 2, 3, 4, 6, 9, 12, 64, 0.0, 1.0, 2.0, 0.05, 0.1, 20.0, 180.0, 0.01, 5e-4, 0.999, 170.0,
                   1e-9, 1e-6, 0.011, -90.0, 90.0}


def test_no_rig_value_in_the_module():
    text = MODULE.read_text(encoding="utf-8").lower()
    for tok in RIG_VALUES:
        assert tok not in text, "calibration.py carries %r" % tok


def test_the_only_numbers_in_code_are_declared_method_constants():
    toks = tokenize.generate_tokens(io.StringIO(MODULE.read_text(encoding="utf-8")).readline)
    nums = {float(t.string) for t in toks if t.type == tokenize.NUMBER}
    assert nums <= {float(x) for x in ALLOWED_NUMBERS} | {90.0}, sorted(nums - {float(x) for x in ALLOWED_NUMBERS})


def test_the_constants_are_declared_in_every_session():
    s = session()
    for k in ("tolerance_deg", "window_tolerance_deg", "first_step_deg", "max_probes", "MIN_SLOPE",
              "MAX_ROLL_DEG", "CROSSCHECK_DEG", "MUSCLE_END"):
        assert k in s["declared"]
    assert re.search(r"DEFAULT_TOLERANCE_DEG = 0\.05\b", MODULE.read_text(encoding="utf-8"))
