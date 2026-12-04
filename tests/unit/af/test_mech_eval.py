"""`tools.af.mech_eval` and the `mechanics_oracle` status line in
`tools.af.lord_z_replay_verify`: a separate field beside `runtime_helpers`,
labelled not_a_motion_verdict, never blocking acceptance, refusals verbatim.
Built from the committed d5f8fe43 excerpt (tests/fixtures/limbs/d5f8fe43)."""
from __future__ import annotations

import inspect
import json
import shutil
from pathlib import Path

import pytest

from tools.af import lord_z_replay_verify as V
from tools.af import mech_eval as E

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "limbs" / "d5f8fe43"


def _verify_dir(root: Path) -> Path:
    d = root / "verify-d5f8fe43"
    U = d / "unity-parity"
    U.mkdir(parents=True)
    shutil.copy(FIX / "pose-transforms-excerpt.json", U / "play-probe-report-pose-transforms.json")
    shutil.copy(FIX / "play-probe-report-excerpt.json", U / "play-probe-report.json")
    shutil.copy(FIX / "assemble-helper-constraints.json", U / "assemble-report.json")
    v = json.loads((FIX / "verify-excerpt.json").read_text(encoding="utf-8"))
    v["unity"]["assemble_report"]["sha256"] = E.M.sha256_file(U / "assemble-report.json")  # the excerpt's own
    (d / "verify.json").write_text(json.dumps(v), encoding="utf-8")
    return d


def test_the_cli_writes_one_record_and_never_overwrites(tmp_path, capsys):
    d = _verify_dir(tmp_path)
    out = tmp_path / "scratch" / "mech-oracle.json"
    assert E.main([str(d), "--out", str(out), "--table"]) == 1            # the evidence FAILS: exit 1
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rec["status"] == "FAIL" and rec["binding"]["bound"] and rec["not_a_motion_verdict"] is True
    assert rec["inputs"]["pose_dump"]["sha256"] == E.M.sha256_file(d / "unity-parity" /
                                                                   "play-probe-report-pose-transforms.json")
    assert "elbow_120+twist_0" in capsys.readouterr().out
    assert E.main([str(d), "--out", str(out)]) == 2                        # never overwritten
    assert not (d / "unity-parity" / "mech-oracle.json").exists()          # --out kept it out of the verify dir


def test_a_verify_dir_named_for_another_candidate_is_unbound(tmp_path):
    d = _verify_dir(tmp_path)
    other = d.rename(tmp_path / "verify-00000000")
    rec = E.evaluate_verify_dir(other)
    assert rec["status"] == "REFUSED" and "UNBOUND_SUBJECT" in [r["code"] for r in rec["refusals"]]
    assert "verify_dir_names_candidate" in [c["check"] for c in rec["binding"]["failed"]]


def test_the_status_line_is_its_own_field(tmp_path):
    d = _verify_dir(tmp_path)
    run = tmp_path / "run"
    (run / "t1_twist_helpers").mkdir(parents=True)
    v = json.loads((d / "verify.json").read_text(encoding="utf-8"))
    U = d / "unity-parity"
    m = V.mechanics_oracle_status(run, U, certified_sha256=v["certified_candidate"]["sha256"],
                                  fbx_sha256=v["export"]["fbx_sha256"],
                                  assemble_sha256=V._sha(U / "assemble-report.json"),
                                  runtime_helpers=v["runtime_helpers"])
    assert m["status"] == "FAIL" and m["not_a_motion_verdict"] and m["not_design_conformance"]
    assert m["blocks_acceptance"] is False and m["subject"]["bound"] is True
    assert {h["bone"] for h in m["helpers"]} == {"ZLeftLowerArmTwist", "ZRightLowerArmTwist"}
    assert (U / "mech-oracle.json").is_file()
    line = V.mechanics_oracle_line({"mechanics_oracle": m})
    assert line.startswith("mechanics oracle") and "not a motion verdict" in line and "FAIL" in line
    # the three verdict lines do not move
    assert len(V.verdict_lines({"mechanics_oracle": m})) == 3


def test_absent_evidence_is_not_required_or_unmeasured_never_a_pass(tmp_path):
    m = V.mechanics_oracle_status(tmp_path / "no-t1", tmp_path, certified_sha256=None, fbx_sha256=None,
                                  assemble_sha256=None, runtime_helpers=None)
    assert m["status"] == "NOT_REQUIRED" and m["blocks_acceptance"] is False
    run = tmp_path / "run"
    (run / "t1_twist_helpers").mkdir(parents=True)
    m = V.mechanics_oracle_status(run, tmp_path, certified_sha256=None, fbx_sha256=None, assemble_sha256=None,
                                  runtime_helpers=None)
    assert m["status"] == "UNMEASURED" and m["refusals"][0]["code"] == "NO_PLAY_DUMP"


def test_an_oracle_crash_is_a_verbatim_refusal(tmp_path, monkeypatch):
    from factory.limbs import mechruntime as MR
    d = _verify_dir(tmp_path)
    run = tmp_path / "run"
    (run / "t1_twist_helpers").mkdir(parents=True)

    def boom(*a, **k):
        raise ValueError("synthetic")
    monkeypatch.setattr(MR, "evaluate_run", boom)
    m = V.mechanics_oracle_status(run, d / "unity-parity", certified_sha256="x", fbx_sha256="y",
                                  assemble_sha256="z", runtime_helpers={})
    assert m["status"] == "REFUSED" and m["refusals"] == [{"code": "ORACLE_ERROR", "detail": "ValueError: synthetic"}]


def test_verify_carries_it_beside_runtime_helpers_without_gating():
    src = inspect.getsource(V.main)
    assert '"runtime_helpers": runtime_helpers,' in src and '"mechanics_oracle": mechanics_oracle,' in src
    assert "certified_sha256=csha" in src
    # acceptance is computed from the probe and the deformation instruments only
    acc = src[src.index('"acceptance": {'):src.index('"motion_certificate": motion_certificate')]
    assert "mechanics_oracle" not in acc


@pytest.mark.parametrize("status", ["PASS", "FAIL", "REFUSED"])
def test_the_printed_line_reads_only_its_own_field(status):
    line = V.mechanics_oracle_line({"mechanics_oracle": {"status": status, "helpers": []},
                                    "runtime_helpers": {"status": "RUNS_AS_DESIGNED"}})
    assert status in line and "RUNS_AS_DESIGNED" not in line
