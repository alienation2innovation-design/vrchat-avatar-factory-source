"""Blend writers added with a stage-report call are labelled runtime-unverified until exercised.

contracts/writers/runtime-verification.json says what was actually RUN. EXERCISED is valid only for the script's
CURRENT bytes and only with evidence that exists; every other writer stays UNEXERCISED. A syntax or pyflakes check
never upgrades a writer."""
import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
REGISTRY = REPO / "contracts/writers/runtime-verification.json"
DOC = json.loads(REGISTRY.read_text(encoding="utf-8"))
SESSION_WRITERS = sorted(DOC["writers"])


def sha(path):
    return hashlib.sha256((REPO / path).read_bytes()).hexdigest()


def test_the_registry_lists_every_writer_added_with_a_stage_report_this_session():
    assert len(SESSION_WRITERS) == 13
    for path in SESSION_WRITERS:
        assert (REPO / path).is_file(), path


@pytest.mark.parametrize("path", SESSION_WRITERS)
def test_exercised_means_the_current_bytes_ran_with_evidence(path):
    entry = DOC["writers"][path]
    assert entry["status"] in ("UNEXERCISED", "EXERCISED")
    if entry["status"] == "EXERCISED":
        assert entry["script_sha256"] == sha(path), f"{path} was edited after its recorded run: it is UNEXERCISED again"
        evidence = entry.get("evidence") or {}
        assert evidence.get("stage_report") and evidence.get("stage_report_sha256")
        report = REPO / evidence["stage_report"]
        # the evidence lives under the gitignored builds/ tree: in a checkout without it, only its hash is checkable
        if (REPO / "builds").is_dir():
            assert report.is_file(), f"{path}: the recorded stage report is missing"
            assert hashlib.sha256(report.read_bytes()).hexdigest() == evidence["stage_report_sha256"]
    else:
        assert not entry.get("evidence"), "an UNEXERCISED writer must not carry evidence"
