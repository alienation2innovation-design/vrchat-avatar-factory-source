"""Three elbow definitions, never one number -- and an ambiguous twist
refuses instead of reading a value (Codex B6 review, 2026-09-29, section 1).

The B6 report said "angle.elbow_90 now hits 90 rather than 106" and
"elbow_120+twist_0 achieves ~180 deg". Both read `elbow_flexion_signed_deg`
-- a rotation about the BIND hinge -- as if it were the elbow's geometric
angle. The geometric angle at angle.elbow_90 was 109.84 in BOTH runs, and at
elbow_120+twist_0 it was 160.0 in both. Every negative below is a reading
that WOULD have fooled the old reader (factory/motion/achieved.py before the
`definitions`/`validity` layer), asserted to no longer fool it."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import achieved_synthetic as S
from factory.motion import achieved as A

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "motion" / "achieved-definitions"


def _pose(kw, label="p"):
    d = S.dump([("rest", None, {}), ("sweep", label, kw)])
    return A.achieved(d)["poses"][1]["sides"]


def _status(side, key):
    return side["validity"][key]["status"]


# --- (a) a BENT bind: relative 90 is not geometric 90 ------------------------

@pytest.mark.record_not_live
def test_a_bent_bind_commanded_to_90_relative_is_not_called_90_geometric(monkeypatch):
    monkeypatch.setattr(S, "BIND_BEND_DEG", 19.8)
    sides = _pose({"elbow": 90.0}, label="angle.elbow_90")
    for side in A.SIDES:
        got = sides[side]
        assert got["elbow_flexion_abs_deg"] == pytest.approx(109.8, abs=1e-3)
        assert got["elbow_flexion_deg"] == pytest.approx(90.0, abs=1e-3)
        assert got["elbow_flexion_signed_deg"] == pytest.approx(90.0, abs=1e-3)
        assert _status(got, "elbow_flexion_signed_deg") == A.VALID
    v = A.label_check("angle.elbow_90", sides, tolerance_deg=5.0)
    assert v["status"] == "OK"
    for row in v["checks"]:
        # the check names WHICH 90 it judged, and it is not the geometric one
        assert row["judged_definition"] == "elbow_flexion_deg"
        assert row["definition_kind"] == "bind_relative"
        assert row["other_definitions"]["elbow_flexion_abs_deg"] == pytest.approx(109.8, abs=1e-3)
    doc = A.achieved(S.dump([("rest", None, {})]))
    assert doc["definitions"]["elbow_flexion_abs_deg"]["kind"] == "geometric"
    assert doc["definitions"]["elbow_flexion_deg"]["kind"] == "bind_relative"
    assert doc["definitions"]["elbow_flexion_signed_deg"]["kind"] == "convention"
    assert doc["elbow_label_definition"] == "elbow_flexion_deg"


# --- (b) an OFF-AXIS bend: the signed value is a projection ------------------

def test_an_off_axis_bend_marks_the_signed_value_invalid():
    sides = _pose({"elbow": 60.0, "bend_plane_deg": 45.0})
    for side in A.SIDES:
        got = sides[side]
        rec = got["validity"]["elbow_flexion_signed_deg"]
        assert rec["status"] == A.INVALID and "off-axis" in rec["reason"]
        assert rec["off_axis_deg"] > A.OFF_AXIS_TOL_DEG
        assert got["elbow_flexion_signed_deg"] is None and got["elbow_bend_sign"] is None
        assert got["elbow_backward_bend_deg"] is None
        assert "raw_signed_deg" in rec                      # kept, but only here
        # the geometric definitions are still measured
        assert got["elbow_flexion_abs_deg"] is not None and _status(got, "elbow_flexion_abs_deg") == A.VALID


def test_an_on_axis_backward_bend_stays_a_valid_signed_reading():
    got = _pose({"elbow": -20.0})["Right"]
    assert _status(got, "elbow_flexion_signed_deg") == A.VALID
    assert got["elbow_flexion_signed_deg"] == pytest.approx(-20.0, abs=1e-3)
    # and an elbow_N label over a VALID backward reading is not "reached"
    v = A.label_check("angle.elbow_10", {"Right": got}, tolerance_deg=5.0)
    assert v["status"] == "MISLABELLED" and "BACKWARD" in v["flagged"][0]["reason"]


# --- (c) the +/-180 branch: AMBIGUOUS, never a fold or a backward bend -------

@pytest.mark.parametrize("elbow", [172.0, 185.0])
def test_a_signed_value_near_180_is_ambiguous_not_a_fold(elbow):
    # 185 past a 5-deg bind is a hinge rotation of 190: atan2 wraps it to
    # -170, which the old reader reported as a 170-deg BACKWARD bend
    sides = _pose({"elbow": elbow})
    for side in A.SIDES:
        got = sides[side]
        rec = got["validity"]["elbow_flexion_signed_deg"]
        assert rec["status"] == A.AMBIGUOUS and "branch" in rec["reason"]
        assert got["elbow_flexion_signed_deg"] is None
        assert got["elbow_bend_sign"] is None and got["elbow_backward_bend_deg"] is None
        assert "AMBIGUOUS" in got["unmeasured"]["elbow_bend_sign"]


# --- (d) a straight bind: no hinge ------------------------------------------

def test_a_straight_bind_makes_the_signed_value_undefined(monkeypatch):
    monkeypatch.setattr(S, "BIND_BEND_DEG", 0.0)
    got = _pose({"elbow": 30.0})["Right"]
    rec = got["validity"]["elbow_flexion_signed_deg"]
    assert rec["status"] == A.UNDEFINED and "hinge" in rec["reason"]
    assert got["elbow_flexion_signed_deg"] is None
    assert got["elbow_flexion_deg"] == pytest.approx(30.0, abs=1e-3)
    assert _status(got, "elbow_flexion_deg") == A.VALID


# --- (e) a singular swing-twist: roll None + UNDEFINED, never a number -------

def test_a_combined_bend_and_twist_with_an_undefined_decomposition_reads_none():
    # bind-relative flexion 172 is a 172-deg swing of the LowerArm in the
    # UpperArm: past the independent decomposition's 170-deg guard
    sides = _pose({"elbow": 172.0, "lower_twist": 30.0})
    for side in A.SIDES:
        got = sides[side]
        rec = got["validity"]["forearm_roll_deg"]
        assert rec["status"] == A.UNDEFINED and "UNDEFINED" in rec["reason"]
        assert got["forearm_roll_deg"] is None               # the old reader said 30.0
        assert rec["raw_deg"] == pytest.approx(30.0, abs=1e-2)
    v = A.label_check("angle.pronate_30", sides, tolerance_deg=5.0)
    assert v["status"] == "UNMEASURED" and v["flagged"] == []
    assert all(r["status"] == "UNMEASURED" and r["achieved_deg"] is None for r in v["checks"])


def test_a_valid_twist_agrees_with_the_independent_decomposition():
    got = _pose({"elbow": 60.0, "lower_twist": 25.0, "pronate": 20.0, "upper_roll": -30.0})["Left"]
    for key, want in (("forearm_roll_deg", 45.0), ("upperarm_roll_deg", -30.0)):
        rec = got["validity"][key]
        assert rec["status"] == A.VALID
        assert rec["independent_deg"] == pytest.approx(want, abs=1e-3)
        assert got[key] == pytest.approx(want, abs=1e-3)


@pytest.mark.record_not_live
def test_a_bare_twist_number_without_a_validity_record_is_not_reached():
    """A side dict carrying only a number cannot show it was validated."""
    v = A.label_check("angle.pronate_45", {"Right": {"forearm_roll_deg": 45.0}})
    assert v["status"] == "UNMEASURED" and v["checks"][0]["achieved_deg"] is None
    assert "no validity record" in v["checks"][0]["reason"]


def test_the_twist_guard_is_the_mechanics_oracle_guard():
    from factory.limbs import mechruntime
    assert A.TWIST_MAX_VALID_SWING_DEG == mechruntime.MAX_VALID_SWING_DEG


def test_the_label_report_carries_its_definitions_and_unmeasured_rows():
    d = S.dump([("rest", None, {}), ("sweep", "angle.pronate_30", {"elbow": 172.0, "lower_twist": 30.0}),
                ("sweep", "angle.elbow_60", {"elbow": 61.0})])
    rep = A.label_report(d, tolerance_deg=5.0)
    assert rep["unmeasured"] == ["angle.pronate_30"] and rep["mislabelled"] == []
    assert rep["elbow_label_definition"] == "elbow_flexion_deg"
    assert rep["definitions"]["forearm_roll_deg"]["kind"] == "bind_relative_twist"


# --- (f) the REAL numbers from the Codex table -------------------------------

def _fixture(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def test_the_real_excerpts_match_their_provenance():
    prov = _fixture("provenance.json")
    assert len(prov["files"]) == 4
    for f in prov["files"]:
        assert hashlib.sha256((FIX / f["excerpt"]).read_bytes()).hexdigest() == f["excerpt_sha256"]
        assert f["source_path"].startswith("builds/_work/lord-z-replay-r1/verify-d5f8fe43-20260929T")
        assert len(f["source_sha256"]) == 64


def _recorded(tag, label):
    doc = _fixture("%s-achieved-angles.json" % tag)
    return next(p for p in doc["poses"] if p["label"] == label)["sides"]


@pytest.mark.record_not_live
@pytest.mark.parametrize("tag", ["baseline", "b6"])
def test_the_real_elbow_is_109_84_geometric_in_both_runs(tag):
    """The recorded signed value moved 105.8 -> 90.05; the elbow did not."""
    rec = _recorded(tag, "angle.elbow_90")["Left"]
    assert rec["elbow_flexion_abs_deg"] == pytest.approx(109.84, abs=0.01)
    assert rec["elbow_flexion_deg"] == pytest.approx(90.05, abs=0.01)
    assert _recorded(tag, "bind.imported")["Left"]["elbow_flexion_abs_deg"] == pytest.approx(19.79, abs=0.01)
    folded = _recorded(tag, "elbow_120+twist_0")
    for side in A.SIDES:
        assert folded[side]["elbow_flexion_abs_deg"] == pytest.approx(160.0, abs=0.01)
    # recomputed from the excerpted transforms: the same geometry ...
    a = A.achieved(_fixture("%s-pose-transforms.json" % tag))
    poses = {p["label"]: p["sides"] for p in a["poses"]}
    now = poses["angle.elbow_90"]["Left"]
    assert now["elbow_flexion_abs_deg"] == pytest.approx(rec["elbow_flexion_abs_deg"], abs=1e-3)
    # ... and a label report that judges bind-relative and SAYS so, with the
    # geometric 109.84 beside it rather than instead of it
    v = A.label_check("angle.elbow_90", poses["angle.elbow_90"])
    left = next(r for r in v["checks"] if r["side"] == "Left")
    assert left["judged_definition"] == "elbow_flexion_deg" and left["status"] == "OK"
    assert left["other_definitions"]["elbow_flexion_abs_deg"] == pytest.approx(109.84, abs=0.01)
    # the ~180 reading of elbow_120+twist_0 is not a measurement in either run
    for side in A.SIDES:
        f = poses["elbow_120+twist_0"][side]
        assert f["elbow_flexion_abs_deg"] == pytest.approx(160.0, abs=0.01)
        assert f["elbow_flexion_signed_deg"] is None
        assert f["validity"]["elbow_flexion_signed_deg"]["status"] in (A.INVALID, A.AMBIGUOUS)


@pytest.mark.record_not_live
def test_the_baseline_signed_105_8_was_an_off_axis_projection_and_b6_is_on_axis():
    base = {p["label"]: p["sides"] for p in A.achieved(_fixture("baseline-pose-transforms.json"))["poses"]}
    b6 = {p["label"]: p["sides"] for p in A.achieved(_fixture("b6-pose-transforms.json"))["poses"]}
    rb = base["angle.elbow_90"]["Left"]["validity"]["elbow_flexion_signed_deg"]
    assert rb["status"] == A.INVALID and rb["raw_signed_deg"] == pytest.approx(105.80, abs=0.01)
    assert rb["off_axis_deg"] > 50.0
    assert base["angle.elbow_90"]["Left"]["elbow_flexion_signed_deg"] is None
    r6 = b6["angle.elbow_90"]["Left"]
    assert r6["validity"]["elbow_flexion_signed_deg"]["status"] == A.VALID
    assert r6["elbow_flexion_signed_deg"] == pytest.approx(90.05, abs=0.01)
    # B6's elbow_120+twist_0: signed -179.8 is on the branch, and the forearm
    # roll the old reader printed (117.0) came from a 179.8-deg swing
    f = b6["elbow_120+twist_0"]["Left"]
    assert f["validity"]["elbow_flexion_signed_deg"]["status"] == A.AMBIGUOUS
    assert f["validity"]["elbow_flexion_signed_deg"]["raw_signed_deg"] == pytest.approx(-179.80, abs=0.01)
    assert f["forearm_roll_deg"] is None
    assert f["validity"]["forearm_roll_deg"]["status"] == A.UNDEFINED
    assert f["validity"]["forearm_roll_deg"]["raw_deg"] == pytest.approx(117.01, abs=0.01)
