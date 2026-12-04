"""Rules register <-> contracts sync (tools/phase/check_rules_sync.py): the real pair passes, synthetic drift fails."""
import json
import shutil
from pathlib import Path

from tools.phase import check_rules_sync as C


def test_real_register_and_contracts_are_in_sync():
    assert C.check() == []


def _copy(tmp_path):
    reg, rp, sr = tmp_path / "r.md", tmp_path / "rp.json", tmp_path / "sr.json"
    shutil.copy(C.REGISTER, reg), shutil.copy(C.RP_JSON, rp), shutil.copy(C.SR_JSON, sr)
    return reg, rp, sr


def test_altered_rp_id_in_register_fails(tmp_path):
    reg, rp, sr = _copy(tmp_path)
    reg.write_text(reg.read_text(encoding="utf-8").replace("| RP-3-hand-pose-is-not-anatomy |", "| RP-3-hand-pose |"), encoding="utf-8")
    problems = C.check(reg, rp, sr)
    assert any(p.startswith("RP-3-hand-pose:") for p in problems)
    assert any(p.startswith("RP-3-hand-pose-is-not-anatomy:") for p in problems)


def test_sr_text_drift_and_missing_json_fail(tmp_path):
    reg, rp, sr = _copy(tmp_path)
    d = json.loads(sr.read_text(encoding="utf-8"))
    d["rules"][3]["text"] += " (edited)"
    del d["rules"][0]
    sr.write_text(json.dumps(d), encoding="utf-8")
    problems = C.check(reg, rp, sr)
    assert any(p.startswith("SR-4:") for p in problems) and any(p.startswith("SR-1:") for p in problems)
    assert any("missing" in p for p in C.check(reg, rp, tmp_path / "none.json"))


def test_cli_exit_codes(tmp_path):
    assert C.main([]) == 0
    reg, rp, sr = _copy(tmp_path)
    reg.write_text(reg.read_text(encoding="utf-8").replace("| SR-12 |", "| SR-99 |"), encoding="utf-8")
    assert C.main(["--register", str(reg), "--rp-json", str(rp), "--sr-json", str(sr)]) == 1
