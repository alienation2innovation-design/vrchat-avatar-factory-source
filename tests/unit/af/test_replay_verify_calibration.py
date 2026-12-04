"""`lord_z_replay_verify --calibration`: the record is bound to the certified
candidate BEFORE anything is built, exported or launched. A record of another
candidate, of another reference, one edited after it was written, or one mixed
with the explicit experiment flags is refused at the argument/binding layer;
the explicit flags stay the recorded experiment path."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from factory.limbs import calibration as C
from tools.af import lord_z_replay_verify as V

CAND = "1" * 64
OTHER = "2" * 64
REF = "computed_tpose_swing"
TWIST = {"upper_arm": 1.0, "lower_arm": 1.0}


def _record(cand=CAND):
    s = C.new_session(candidate_sha256=cand, reference_mode=REF, humanoid_twist=TWIST)
    roll = {"upper_arm": {"Left": 12.5, "Right": -11.0}, "forearm": {"Left": -3.0, "Right": 2.0}}
    win = {"LeftUpperArm": -20.0, "LeftLowerArm": 30.0, "RightUpperArm": -19.0, "RightLowerArm": 29.0}
    p = C.make_probe(run="r", candidate_sha256=cand,
                     identity={"reference_mode": REF, "solver_version": "s", "unity_version": "u",
                               "humanoid_twist": TWIST},
                     roll_deg=roll, window_shift_deg=win,
                     residuals_deg={"upper_arm": {"Left": 0.0, "Right": 0.0}, "forearm": {"Left": 0.0, "Right": 0.0}},
                     bind_angle_deg=dict(win))
    probes = C.add_probe(s, [], p)
    return C.calibration_record(s, probes, C.plan(s, probes), candidate={"sha256": cand, "path": "c.blend"},
                                code={"commit": "t"})


def _args(**kw):
    base = dict(hands_run="x", calibration=None, humanoid_reference=None, reference_roll=None,
                twist_window_shift=None, upper_arm_twist=None, lower_arm_twist=None)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def record(tmp_path):
    p = tmp_path / "calibration.json"
    p.write_text(json.dumps(_record()), encoding="utf-8")
    return p


def test_a_record_applies_its_whole_configuration(record):
    r = V.resolve_arm_settings(_args(calibration=str(record)), CAND)
    assert r["humanoid_reference"] == REF
    assert r["reference_roll"] == {"Left": 12.5, "Right": -11.0, "LeftForearm": -3.0, "RightForearm": 2.0}
    assert r["twist_window_shift"]["LeftLowerArm"] == 30.0 and r["humanoid_twist"] == TWIST
    prov = r["provenance"]
    assert prov["source"] == "calibration record" and prov["candidate_sha256"] == CAND
    assert prov["file_sha256"] == hashlib.sha256(record.read_bytes()).hexdigest()
    assert prov["certifying_probe"] == "r"
    # the same reference asked for explicitly is fine; the same twist too
    V.resolve_arm_settings(_args(calibration=str(record), humanoid_reference=REF, upper_arm_twist=1.0), CAND)


def test_another_candidates_record_is_refused(record):
    with pytest.raises(SystemExit) as e:
        V.resolve_arm_settings(_args(calibration=str(record)), OTHER)
    assert "MIXED_CANDIDATE" in str(e.value) and "never reused across candidates" in str(e.value)


def test_another_reference_mode_is_refused(record):
    with pytest.raises(SystemExit) as e:
        V.resolve_arm_settings(_args(calibration=str(record), humanoid_reference="computed_tpose"), CAND)
    assert "MIXED_REFERENCE" in str(e.value)


def test_an_edited_record_is_refused(tmp_path):
    doc = _record()
    doc["solution"]["roll_deg"]["upper_arm"]["Left"] = 99.0
    p = tmp_path / "calibration.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        V.resolve_arm_settings(_args(calibration=str(p)), CAND)
    assert "BAD_RECORD" in str(e.value)


def test_explicit_flags_cannot_ride_along_with_a_record(record):
    with pytest.raises(SystemExit) as e:
        V.resolve_arm_settings(_args(calibration=str(record), reference_roll="1,2"), CAND)
    assert "cannot be combined" in str(e.value)
    with pytest.raises(SystemExit) as e:
        V.resolve_arm_settings(_args(calibration=str(record), lower_arm_twist=0.5), CAND)
    assert "contradicts" in str(e.value)


def test_without_a_record_the_flags_are_the_recorded_experiment():
    r = V.resolve_arm_settings(_args(reference_roll="1,2,3,4", twist_window_shift="5,6,7,8", upper_arm_twist=1.0),
                               CAND)
    assert r["humanoid_reference"] == "modelled" and r["provenance"]["source"] == V.EXPLICIT_SOURCE
    assert r["reference_roll"]["LeftForearm"] == 3.0 and r["twist_window_shift"]["RightLowerArm"] == 8.0
    assert r["humanoid_twist"] == {"upper_arm": 1.0}
    none = V.resolve_arm_settings(_args(humanoid_reference=REF), CAND)
    assert none["provenance"]["source"].startswith("none") and none["reference_roll"] is None


def test_main_refuses_another_candidates_record_before_any_launch(tmp_path, monkeypatch, record):
    """The whole CLI path up to the binding, with a certified run whose
    candidate is not the record's: refused before a directory is made or a
    subprocess started."""
    cand = tmp_path / "candidate.blend"
    cand.write_bytes(b"not the record's candidate")
    sha = hashlib.sha256(cand.read_bytes()).hexdigest()
    run = tmp_path / "mechanics-run"
    (run / "t1_twist_helpers").mkdir(parents=True)
    (run / "result.json").write_text(json.dumps({"halted": None, "source_postflight": {"verdict": "PASS"},
                                                 "candidate": {"path": str(cand), "sha256": sha}}),
                                     encoding="utf-8")
    root = tmp_path / "work"
    monkeypatch.setattr(V, "ROOT", root)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("a subprocess was launched"))
    monkeypatch.setattr(V, "candidate_helpers", lambda h: pytest.fail("the helpers were read before the binding"))
    with pytest.raises(SystemExit) as e:
        V.main([str(run), "--calibration", str(record)])
    assert "MIXED_CANDIDATE" in str(e.value)
    assert not root.exists()


def test_the_manifest_carries_the_records_settings(record):
    r = V.resolve_arm_settings(_args(calibration=str(record)), CAND)
    m = {"avatar": {}, "source_assets": {}, "rig": {}}
    export = Path(record).parent / "export"
    (export / "lord-beeruz-0.5.0-unity.fbm").mkdir(parents=True)
    m = V.repoint_manifest(m, prepared=record, fbx=record, export_dir=export, repo_root=Path(record).parent,
                           humanoid_reference=r["humanoid_reference"], humanoid_twist=r["humanoid_twist"],
                           reference_roll=r["reference_roll"], twist_window_shift=r["twist_window_shift"])
    assert m["rig"]["humanoid_reference"] == REF
    assert m["rig"]["humanoid_reference_roll_deg"] == r["reference_roll"]
    assert {e["human"]: e["shift"] for e in m["rig"]["human_limits"]} == r["twist_window_shift"]
    assert m["rig"]["humanoid_twist"] == TWIST
