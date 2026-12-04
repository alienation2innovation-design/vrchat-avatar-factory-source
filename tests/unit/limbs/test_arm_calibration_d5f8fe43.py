"""The arm calibration on committed EXCERPTS of the real d5f8fe43 evidence
(tests/fixtures/limbs/calibration-d5f8fe43, provenance.json): packages B6
(upper-arm reference roll), B8 (twist windows) and B11 (forearm reference
roll), reproduced from MEASURED inputs with no value typed in.

What the evidence says, measured here: the B6 two-point fit reproduces the
upper-arm roll that was run (L +59.94 / R -58.96) and that run converges;
the B11 secant reproduces the forearm roll (L -17.71 / R +9.37); the bind
muscles at the B11 reference convert to the window shifts B11 recorded
(-53.89 / 77.56 / -52.84 / 68.24). And one thing the package's prose did
not say: under the declared 0.05 deg tolerance B11's forearm is NOT
converged (0.091 / 0.082 deg) -- the solver proposes the next probe -- while a
declared 0.1 deg tolerance certifies B11's exact configuration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.limbs import calibration as C
from factory.limbs import segtwist as T

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "limbs" / "calibration-d5f8fe43"
CAND = "d5f8fe43ca3c091b3e31fe6c56b4af731506a48189c01bc7a01883fb0b62c22e"
REF = "computed_tpose_swing"
B6_BASE, B6_STEP, B6_SOLVED = "20260929T064236Z", "20260929T072913Z", "20260929T074057Z"
B8, B11_CAL, B11 = "20260929T084037Z", "20260929T113037Z", "20260929T113406Z"
ORDER = (B6_BASE, B6_STEP, B6_SOLVED, B8, B11_CAL, B11)


def _j(run, name):
    return json.loads((FIX / run / name).read_text(encoding="utf-8"))


def _probe(run):
    return C.probe_from_evidence(run=run, verify=_j(run, "verify.json"),
                                 assemble_report=_j(run, "assemble-report.json"),
                                 probe_report=_j(run, "motion-probe-report.json"),
                                 edit_dump=_j(run, "motion-probe-report-pose-transforms.json"),
                                 play_dump=_j(run, "play-probe-report-pose-transforms.json"))


def _session(tol=C.DEFAULT_TOLERANCE_DEG):
    return C.new_session(candidate_sha256=CAND, reference_mode=REF, humanoid_twist={"upper_arm": 1.0,
                                                                                    "lower_arm": 1.0},
                         tolerance_deg=tol)


def _ingest(runs, tol=C.DEFAULT_TOLERANCE_DEG):
    s, probes = _session(tol), []
    for r in runs:
        probes = C.add_probe(s, probes, _probe(r))
    return s, probes


def test_the_excerpts_are_what_their_provenance_says():
    prov = json.loads((FIX / "provenance.json").read_text(encoding="utf-8"))
    assert set(prov["runs"]) == set(ORDER)
    for rel, rec in prov["files"].items():
        assert hashlib.sha256((FIX / rel).read_bytes()).hexdigest() == rec["excerpt_sha256"], rel
        assert rec["source"].startswith("builds/_work/lord-z-replay-r1/verify-d5f8fe43-")
        assert len(rec["source_sha256"]) == 64
    assert len(prov["files"]) == 5 * len(ORDER)


def test_every_probe_is_read_from_the_runs_own_report_not_typed():
    p = _probe(B6_SOLVED)
    assert p["candidate_sha256"] == CAND
    assert p["identity"] == {"reference_mode": REF, "solver_version": "2026-09-29.tpose-reference-2",
                             "unity_version": "2022.3.22f1", "humanoid_twist": {"upper_arm": 1.0, "lower_arm": 1.0}}
    assert p["settings"]["roll_deg"] == {"upper_arm": {"Left": 59.94, "Right": -58.96},
                                         "forearm": {"Left": 0.0, "Right": 0.0}}
    assert p["detail"]["roll_source"]["forearm.Left"].startswith("absent in the report")
    assert p["detail"]["round_trip"]["crosscheck"]["status"] == "AGREES"
    assert p["detail"]["round_trip"]["crosscheck"]["measure"].startswith("play-mode")


def test_b6_the_upper_arm_roll_is_solved_from_two_measured_points():
    s, probes = _ingest([B6_BASE, B6_STEP])
    base = probes[0]["residuals_deg"]["upper_arm"]
    assert base["Left"] == pytest.approx(-57.78, abs=0.01) and base["Right"] == pytest.approx(56.95, abs=0.01)
    pl = C.plan(s, probes)
    assert pl["status"] == "PROBE" and pl["phase"] == "upper_arm"
    nxt = pl["next"]["roll_deg"]["upper_arm"]
    assert nxt["Left"] == pytest.approx(59.94, abs=0.05) and nxt["Right"] == pytest.approx(-58.96, abs=0.05)
    fits = pl["terms"]
    assert fits["upper_arm.Left"]["fit"]["method"] == "secant"
    assert fits["upper_arm.Left"]["fit"]["slope"] == pytest.approx(0.964, abs=0.001)
    assert fits["upper_arm.Right"]["fit"]["slope"] == pytest.approx(0.966, abs=0.001)
    # the forearm is held where it was: not solved yet
    assert pl["next"]["roll_deg"]["forearm"] == {"Left": 0.0, "Right": 0.0}


def test_b6_star_converges_the_upper_arm_and_moves_to_the_forearm():
    s, probes = _ingest([B6_BASE, B6_STEP, B6_SOLVED])
    pl = C.plan(s, probes)
    t = pl["terms"]
    assert t["upper_arm.Left"]["converged"] and t["upper_arm.Right"]["converged"]
    assert abs(t["upper_arm.Left"]["residual_deg"]) < 0.005 and abs(t["upper_arm.Right"]["residual_deg"]) < 0.005
    assert pl["phase"] == "forearm" and not t["forearm.Left"]["converged"]
    assert t["forearm.Left"]["residual_deg"] == pytest.approx(17.71, abs=0.01)
    assert t["forearm.Right"]["residual_deg"] == pytest.approx(-9.37, abs=0.01)
    # one point in this context, no forearm pair anywhere: a first step
    assert t["forearm.Left"]["fit"]["method"].startswith("first step")


def test_b11_the_forearm_roll_is_solved_from_two_measured_points():
    s, probes = _ingest([B6_BASE, B6_STEP, B6_SOLVED, B8, B11_CAL])
    pl = C.plan(s, probes)
    assert pl["phase"] == "forearm"
    nxt = pl["next"]["roll_deg"]
    assert nxt["forearm"]["Left"] == pytest.approx(-17.7143, abs=0.01)
    assert nxt["forearm"]["Right"] == pytest.approx(9.3671, abs=0.01)
    assert nxt["upper_arm"] == {"Left": 59.94, "Right": -58.96}
    fit = pl["terms"]["forearm.Left"]["fit"]
    assert fit["method"] == "secant" and [p[0] for p in fit["points"]] == [B8, B11_CAL]
    assert fit["slope"] == pytest.approx(1.000, abs=0.001)
    assert pl["terms"]["forearm.Right"]["fit"]["slope"] == pytest.approx(1.000, abs=0.001)
    # the B8 windows ride along unchanged
    assert pl["next"]["window_shift_deg"] == {"LeftUpperArm": -53.89, "LeftLowerArm": 77.65,
                                              "RightUpperArm": -52.84, "RightLowerArm": 68.32}


def test_the_forearm_residual_is_segtwists_own_axis_twist():
    dump = _j(B8, "play-probe-report-pose-transforms.json")
    seg = T.seg_twist(dump)
    rest = [p for p in seg["poses"] if p["label"] == "unity.rest"][0]
    got = _probe(B8)["residuals_deg"]["forearm"]
    for side in C.SIDES:
        assert got[side] == pytest.approx(rest["sides"][side]["lowerarm_own_axis_world_twist"]["algebraic_deg"],
                                          abs=1e-3)


def test_b11_window_shifts_from_the_bind_muscles_through_their_windows():
    p = _probe(B11)
    bt = p["detail"]["bind_twist"]
    assert bt["muscle_source"] == "rest_matrix.handler_reads_bind_as"
    assert all(v <= C.MUSCLE_CROSSCHECK for v in bt["muscle_crosscheck"].values())
    assert p["detail"]["windows"]["LeftLowerArm"]["window"] == [-12.35, 167.65]
    want = {"LeftUpperArm": -53.89, "LeftLowerArm": 77.56, "RightUpperArm": -52.84, "RightLowerArm": 68.24}
    for b, v in want.items():
        assert p["bind_angle_deg"][b] == pytest.approx(v, abs=0.1), b


def test_under_the_declared_tolerance_b11_is_not_converged_and_the_next_probe_is_named():
    s, probes = _ingest(ORDER)
    assert s["declared"]["tolerance_deg"] == 0.05
    pl = C.plan(s, probes)
    assert pl["status"] == "PROBE" and pl["phase"] == "forearm"
    t = pl["terms"]
    assert t["upper_arm.Left"]["converged"] and t["upper_arm.Right"]["converged"]
    assert t["forearm.Left"]["residual_deg"] == pytest.approx(-0.091, abs=0.001)
    assert t["forearm.Right"]["residual_deg"] == pytest.approx(0.082, abs=0.001)
    assert not t["forearm.Left"]["converged"] and not t["forearm.Right"]["converged"]
    nxt = pl["next"]["roll_deg"]["forearm"]
    assert nxt["Left"] == pytest.approx(-17.62, abs=0.01) and nxt["Right"] == pytest.approx(9.28, abs=0.01)
    with pytest.raises(C.CalibrationError) as e:
        C.calibration_record(s, probes, pl, candidate={"sha256": CAND}, code={})
    assert e.value.code == "NOT_CONVERGED"


def test_with_a_declared_0_1_deg_tolerance_b11_certifies_its_exact_configuration():
    s, probes = _ingest(ORDER, tol=0.1)
    pl = C.plan(s, probes)
    assert pl["status"] == "CONVERGED" and pl["certifying_probe"] == B11
    for b, w in pl["windows"].items():
        assert w["within"] and abs(w["difference_deg"]) <= 0.1, b
    rec = C.calibration_record(s, probes, pl, candidate={"sha256": CAND, "path": "candidate.blend"},
                               code={"commit": "test"})
    assert rec["settings"] == {
        "humanoid_reference": REF,
        "reference_roll": {"Left": 59.94, "Right": -58.96, "LeftForearm": -17.7143, "RightForearm": 9.3671},
        "twist_window_shift": {"LeftUpperArm": -53.89, "LeftLowerArm": 77.65, "RightUpperArm": -52.84,
                               "RightLowerArm": 68.32},
        "humanoid_twist": {"upper_arm": 1.0, "lower_arm": 1.0}}
    assert rec["declared"]["tolerance_deg"] == 0.1 and len(rec["probes"]) == 6
    assert C.check_record(rec, candidate_sha256=CAND, reference_mode=REF) == rec["settings"]
    with pytest.raises(C.CalibrationError) as e:
        C.check_record(rec, candidate_sha256="b49d6ae0" + "0" * 56, reference_mode=REF)
    assert e.value.code == "MIXED_CANDIDATE"


def test_a_probe_of_another_candidate_or_reference_is_refused_on_ingest():
    s, probes = _ingest([B6_BASE])
    other = _probe(B6_STEP)
    other["candidate_sha256"] = "b49d6ae0" + "0" * 56
    with pytest.raises(C.CalibrationError) as e:
        C.add_probe(s, probes, other)
    assert e.value.code == "MIXED_CANDIDATE"
    other = _probe(B6_STEP)
    other["identity"]["reference_mode"] = "computed_tpose_swing_handcarried"
    with pytest.raises(C.CalibrationError) as e:
        C.add_probe(s, probes, other)
    assert e.value.code == "MIXED_REFERENCE"
