"""A committed run record must still verify its own log.

`tools/af/runner.py` writes `log_sha256` so a log is tamper-evident.
That guarantee survives being COMMITTED only if git hands the bytes back
unchanged -- and this repository pins `* text=auto eol=lf`, while pytest
on Windows writes CRLF. Without `audit/runs/** -text` in .gitattributes
every one of these records would verify on the machine that wrote it and
fail everywhere else, which is the worst shape a false green comes in.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS = REPO_ROOT / "audit" / "runs"

RECORDS = sorted(RUNS.glob("*.record.json")) if RUNS.is_dir() else []


def test_there_are_records_to_check():
    assert RECORDS, f"no run records under {RUNS}"


@pytest.mark.parametrize("record_path", RECORDS,
                         ids=lambda p: p.name)
def test_the_record_still_verifies_its_log(record_path):
    record = json.loads(record_path.read_text(encoding="utf-8"))
    log = Path(record["log_path"].replace("\\", "/"))
    if not log.is_absolute():
        log = REPO_ROOT / log
    assert log.is_file(), f"{record_path.name} names a log that is gone"

    raw = log.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == record["log_sha256"], (
        f"{log.name} no longer hashes to what {record_path.name} recorded. "
        f"If this fails after a fresh checkout, the .gitattributes "
        f"'audit/runs/** -text' rule was lost and git rewrote the line "
        f"endings -- the log is not corrupt, the guarantee is.")
    assert record["log_bytes"] == len(raw)


@pytest.mark.parametrize("record_path", RECORDS,
                         ids=lambda p: p.name)
def test_an_unmeasured_exit_is_never_recorded_as_zero(record_path):
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record["exit_code"] is None:
        assert record["outcome"] in ("LAUNCH_FAILED", "TIMED_OUT")
    if record["outcome"] == "PASSED":
        assert record["exit_code"] == 0
