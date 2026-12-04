"""Evidence: three status lines, three sources of truth, none derived
from another."""
from __future__ import annotations

import hashlib
import json

import pytest

from factory.limbs import evidence, runtime

CAND = "a" * 64


def _files(tmp_path):
    f = tmp_path / "candidate.bin"
    f.write_bytes(b"candidate bytes")
    log = tmp_path / "stage.log"
    log.write_text("ran\n", encoding="utf-8")
    return f, log


def test_file_record_hashes_bytes(tmp_path):
    f, _ = _files(tmp_path)
    rec = evidence.file_record(f)
    assert rec["sha256"] == hashlib.sha256(b"candidate bytes").hexdigest()
    assert rec["bytes"] == 15


def test_execution_pass_needs_exit_zero_and_present_artifacts(tmp_path):
    f, log = _files(tmp_path)
    ok = evidence.execution_from_exit(0, [log])
    assert ok.status == evidence.PASS
    assert ok.source["artifacts"][0]["sha256"]
    bad_exit = evidence.execution_from_exit(1, [log])
    assert bad_exit.status == evidence.FAIL
    swallowed = evidence.execution_from_exit(0, [log, tmp_path / "missing.json"])
    assert swallowed.status == evidence.FAIL
    assert swallowed.source["missing_artifacts"]


def test_deformation_carries_invalid_and_is_bound_to_a_candidate():
    inv = runtime.RuntimeVerdict(runtime.INVALID, (), (), 1).to_json()
    line = evidence.deformation_from_runtime(inv, CAND)
    assert line.status == evidence.INVALID
    assert line.source["candidate_sha256"] == CAND
    ok = runtime.RuntimeVerdict(runtime.PASS, (), (), 2).to_json()
    line2 = evidence.deformation_from_runtime(ok, CAND, {"min_area_ratio": 0.98})
    assert line2.status == evidence.PASS
    assert "not visual acceptance" in line2.note
    with pytest.raises(evidence.EvidenceError):
        evidence.deformation_from_runtime(ok, "")
    with pytest.raises(evidence.EvidenceError):
        evidence.deformation_from_runtime({"status": "GREEN"}, CAND)


def test_visual_is_pending_without_a_human_and_refuses_other_candidates():
    pend = evidence.visual_from_human(None, CAND)
    assert pend.status == evidence.PENDING
    human = evidence.visual_from_human(
        {"human": "reviewer", "verdict": "PASS", "candidate_sha256": CAND}, CAND)
    assert human.status == evidence.PASS
    with pytest.raises(evidence.EvidenceError, match="name the human"):
        evidence.visual_from_human({"verdict": "PASS", "candidate_sha256": CAND},
                                   CAND)
    with pytest.raises(evidence.EvidenceError, match="another candidate"):
        evidence.visual_from_human({"human": "r", "verdict": "PASS",
                                    "candidate_sha256": "b" * 64}, CAND)
    with pytest.raises(evidence.EvidenceError):
        evidence.visual_from_human({"human": "r", "verdict": "OK",
                                    "candidate_sha256": CAND}, CAND)


def test_status_lines_are_independent(tmp_path):
    """Execution PASS and deformation PASS leave visual PENDING; an
    INVALID runtime leaves execution PASS. Nothing propagates."""
    f, log = _files(tmp_path)
    ex = evidence.execution_from_exit(0, [log])
    de = evidence.deformation_from_runtime(
        runtime.RuntimeVerdict(runtime.INVALID, (), (), 1).to_json(), CAND)
    vi = evidence.visual_from_human(None, CAND)
    rec = evidence.build([f], ex, de, vi, "test")
    lines = rec["status_lines"]
    assert lines["execution_certification"]["status"] == "PASS"
    assert lines["deformation_verification"]["status"] == "INVALID"
    assert lines["visual_acceptance"]["status"] == "PENDING"
    kinds = {v["source_kind"] for v in lines.values()}
    assert len(kinds) == 3
    assert rec["subject_files"][0]["sha256"] == evidence.sha256_file(f)


def test_build_refuses_shared_or_mislabelled_sources(tmp_path):
    f, log = _files(tmp_path)
    ex = evidence.execution_from_exit(0, [log])
    de = evidence.deformation_from_runtime(
        runtime.RuntimeVerdict(runtime.PASS, (), (), 1).to_json(), CAND)
    vi = evidence.visual_from_human(None, CAND)
    # a visual line manufactured from the deformation verdict
    forged = evidence.StatusLine(evidence.VISUAL, "PASS",
                                 evidence.SOURCE_RUNTIME_MEASUREMENT, {}, "")
    with pytest.raises(evidence.EvidenceError, match="must cite"):
        evidence.build([f], ex, de, forged, "test")
    with pytest.raises(evidence.EvidenceError, match="passed as"):
        evidence.build([f], ex, vi, de, "test")


def test_write_round_trips_with_lf(tmp_path):
    f, log = _files(tmp_path)
    rec = evidence.build([f], evidence.execution_from_exit(0, [log]),
                         evidence.deformation_from_runtime(
                             runtime.RuntimeVerdict(runtime.PASS, (), (), 1)
                             .to_json(), CAND),
                         evidence.visual_from_human(None, CAND), "test")
    out = tmp_path / "evidence.json"
    sha = evidence.write(rec, out)
    raw = out.read_bytes()
    assert b"\r\n" not in raw
    assert sha == hashlib.sha256(raw).hexdigest()
    assert json.loads(raw)["schema"] == evidence.SCHEMA
