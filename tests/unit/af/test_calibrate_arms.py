"""tools/af/calibrate_arms.py: start / ingest / plan on verify directories
rebuilt from the real d5f8fe43 excerpts (tests/fixtures/limbs/calibration-
d5f8fe43). The driver launches nothing: it reads evidence, joins each file to
the digest verify.json recorded, writes every probe once, and writes the
record once, only when a probe converges."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.limbs import calibration as C
from tools.af import calibrate_arms as A

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "limbs" / "calibration-d5f8fe43"
CAND = "d5f8fe43ca3c091b3e31fe6c56b4af731506a48189c01bc7a01883fb0b62c22e"
REF = "computed_tpose_swing"
ORDER = ("20260929T064236Z", "20260929T072913Z", "20260929T074057Z", "20260929T084037Z", "20260929T113037Z",
         "20260929T113406Z")


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rebuild_verify_dir(root: Path, run: str) -> Path:
    """A verify directory from the excerpts, with verify.json's digests
    re-joined to the excerpt files (the real ones name the full files)."""
    d = root / ("verify-d5f8fe43-" + run)
    (d / "unity-parity").mkdir(parents=True)
    for name in ("assemble-report.json", "motion-probe-report.json", "motion-probe-report-pose-transforms.json",
                 "play-probe-report-pose-transforms.json"):
        (d / "unity-parity" / name).write_bytes((FIX / run / name).read_bytes())
    v = json.loads((FIX / run / "verify.json").read_text(encoding="utf-8"))
    v["unity"]["assemble_report"]["sha256"] = _sha(d / "unity-parity" / "assemble-report.json")
    v["unity"]["motion_probe_report"]["sha256"] = _sha(d / "unity-parity" / "motion-probe-report.json")
    (d / "verify.json").write_text(json.dumps(v, indent=1), encoding="utf-8")
    return d


@pytest.fixture
def mech(tmp_path, monkeypatch):
    """A stand-in mechanics run whose certified candidate is d5f8fe43."""
    m = tmp_path / "mechanics-x"
    m.mkdir()
    monkeypatch.setattr(A, "certified_candidate",
                        lambda run: {"sha256": CAND, "path": "candidate.blend", "mechanics_run": str(run)})
    monkeypatch.setattr(A, "code_identity", lambda: {"commit": "test", "paths": list(A.CODE_PATHS), "dirty": False})
    return m


def _start(mech, extra=()):
    return A.main(["start", str(mech), "--reference", REF, "--upper-arm-twist", "1", "--lower-arm-twist", "1",
                   *extra])


def test_start_declares_and_writes_once(mech, capsys):
    assert _start(mech) == 0
    d = mech.parent / "calibration" / CAND[:8] / REF
    s = json.loads((d / "session.json").read_text(encoding="utf-8"))
    assert s["candidate_sha256"] == CAND and s["declared"]["tolerance_deg"] == 0.05
    assert _start(mech) == 1                        # never rewritten
    assert "never rewritten" in capsys.readouterr().err


def test_a_modelled_reference_has_no_roll_to_calibrate(mech, capsys):
    assert A.main(["start", str(mech), "--reference", "modelled", "--upper-arm-twist", "1",
                   "--lower-arm-twist", "1"]) == 1
    assert "computed reference" in capsys.readouterr().err


def test_ingest_joins_digests_and_writes_each_probe_once(mech, tmp_path, capsys):
    _start(mech)
    v = rebuild_verify_dir(tmp_path, ORDER[0])
    capsys.readouterr()
    assert A.main(["ingest", str(mech), "--reference", REF, str(v)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ingested"] == v.name and out["residuals_deg"]["upper_arm"]["Left"] == pytest.approx(-57.78, abs=0.01)
    d = mech.parent / "calibration" / CAND[:8] / REF
    files = sorted((d / "probes").glob("*.json"))
    assert [f.name for f in files] == ["001-%s.json" % v.name]
    probe = json.loads(files[0].read_text(encoding="utf-8"))
    assert probe["inputs"]["assemble_report"]["sha256"] == _sha(v / "unity-parity" / "assemble-report.json")
    assert probe["inputs"]["play_dump"]["sha256"] == _sha(v / "unity-parity" / "play-probe-report-pose-transforms.json")
    assert A.main(["ingest", str(mech), "--reference", REF, str(v)]) == 1     # the same run twice
    assert "DUPLICATE_RUN" in capsys.readouterr().err


def test_evidence_that_does_not_hash_as_its_verify_json_says_is_refused(mech, tmp_path, capsys):
    _start(mech)
    v = rebuild_verify_dir(tmp_path, ORDER[0])
    p = v / "unity-parity" / "assemble-report.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["humanoid_reference"]["solver"]["arms"]["Left"]["reference_roll_offset_deg"] = 5.0
    p.write_text(json.dumps(doc), encoding="utf-8")
    assert A.main(["ingest", str(mech), "--reference", REF, str(v)]) == 1
    assert "not the evidence that run wrote" in capsys.readouterr().err
    assert not list((mech.parent / "calibration").rglob("probes/*.json"))


def test_a_run_of_another_reference_is_refused(mech, tmp_path, capsys):
    assert A.main(["start", str(mech), "--reference", "computed_tpose", "--upper-arm-twist", "1",
                   "--lower-arm-twist", "1"]) == 0
    v = rebuild_verify_dir(tmp_path, ORDER[0])
    assert A.main(["ingest", str(mech), "--reference", "computed_tpose", str(v)]) == 1
    assert "MIXED_REFERENCE" in capsys.readouterr().err


def test_plan_prints_the_exact_next_verify_command(mech, tmp_path, capsys):
    _start(mech)
    assert A.main(["plan", str(mech), "--reference", REF]) == 0
    out = capsys.readouterr().out
    assert "--humanoid-reference computed_tpose_swing --upper-arm-twist 1 --lower-arm-twist 1 --skip-blender-qa" in out
    assert "--reference-roll" not in out
    for r in ORDER[:2]:
        v = rebuild_verify_dir(tmp_path, r)
        assert A.main(["ingest", str(mech), "--reference", REF, str(v)]) == 0
    capsys.readouterr()
    assert A.main(["plan", str(mech), "--reference", REF]) == 0
    out = capsys.readouterr().out
    line = [l for l in out.splitlines() if l.startswith("python -m tools.af.lord_z_replay_verify")][0]
    assert "--reference-roll 59.9398,-58.9578,0,0" in line
    assert "--skip-blender-qa --reuse" in line and ORDER[1] in line
    assert "calibrate_arms ingest" in out


def test_the_record_is_written_once_when_a_probe_converges(mech, tmp_path, capsys):
    _start(mech, ["--tolerance-deg", "0.1"])
    for r in ORDER:
        assert A.main(["ingest", str(mech), "--reference", REF, str(rebuild_verify_dir(tmp_path, r))]) == 0
    capsys.readouterr()
    assert A.main(["plan", str(mech), "--reference", REF]) == 0
    out = capsys.readouterr().out
    d = mech.parent / "calibration" / CAND[:8] / REF
    rec = json.loads((d / "calibration.json").read_text(encoding="utf-8"))
    assert rec["schema"] == C.SCHEMA and rec["record_sha256"] == C.record_digest(rec)
    assert rec["candidate"]["sha256"] == CAND and rec["code"]["commit"] == "test"
    assert rec["settings"]["reference_roll"] == {"Left": 59.94, "Right": -58.96, "LeftForearm": -17.7143,
                                                 "RightForearm": 9.3671}
    assert rec["convergence"]["certifying_probe"] == "verify-d5f8fe43-" + ORDER[-1]
    assert "--calibration" in out and "calibration.json" in out
    # a second plan finds the same record and rewrites nothing
    before = (d / "calibration.json").read_bytes()
    assert A.main(["plan", str(mech), "--reference", REF]) == 0
    assert (d / "calibration.json").read_bytes() == before


def test_under_the_default_tolerance_the_same_evidence_plans_a_further_probe(mech, tmp_path, capsys):
    _start(mech)
    for r in ORDER:
        assert A.main(["ingest", str(mech), "--reference", REF, str(rebuild_verify_dir(tmp_path, r))]) == 0
    capsys.readouterr()
    assert A.main(["plan", str(mech), "--reference", REF]) == 0
    out = capsys.readouterr().out
    assert "NEXT PROBE (forearm)" in out and "--reference-roll 59.94,-58.96,-17.6238,9.2849" in out
    assert not (mech.parent / "calibration" / CAND[:8] / REF / "calibration.json").exists()
