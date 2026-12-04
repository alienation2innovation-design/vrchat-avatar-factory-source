"""`tools/af/runner.py --exclusive`: immutable run evidence, opt-in.

WHY. Every artifact-producing step of the Lord Z rebuild writes a run
record beside its log, and later readers rehash both as evidence. A
runner that will happily overwrite yesterday's record with today's is a
runner whose evidence can be replaced without anyone editing it. So the
exclusive mode claims the exact log/record pair before spawning, creates
both files without replacement, binds argv, cwd, source commit, owner
token and expected outputs into the record, and never overwrites a
completed record. The one resumable case is a transaction THIS OWNER
started and did not finish; a foreign journal, a finished record or a
second contender all refuse before anything spawns.

Old callers without `--exclusive` keep their exact behaviour.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from tools.af import runner as R

PY = sys.executable


def _ok():
    return [PY, "-c", "print('hello')"]


def _writes(target: Path):
    return [PY, "-c", f"open({str(target)!r}, 'w').write('{{}}')"]


def _exclusive(tmp_path, command=None, **kw):
    return R.run_exclusive(
        command or _ok(),
        log_path=tmp_path / "run.log",
        record_path=tmp_path / "run.json",
        repo_root=tmp_path,
        label="t",
        **kw)


# --- claim and creation -------------------------------------------------

def test_exclusive_creates_log_record_and_journal_without_replacement(tmp_path):
    record = _exclusive(tmp_path)
    assert record["outcome"] == R.PASSED
    assert (tmp_path / "run.log").is_file()
    assert (tmp_path / "run.json").is_file()
    journal = R.owner_journal_path(tmp_path / "run.log", tmp_path / "run.json")
    assert journal.is_file()
    doc = json.loads(journal.read_text(encoding="utf-8"))
    assert doc["status"] == "COMPLETE"
    assert doc["owner_token"] == record["owner_token"]
    assert doc["log_path"] == record["log_path"]
    assert doc["record_path"] == str(tmp_path / "run.json")
    written = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert written["exclusive"] is True
    assert written["owner_token"] == record["owner_token"]
    assert written["command"] == _ok()
    assert written["cwd"] == str(tmp_path)
    assert "git_sha" in written
    assert written["record_path"] == str(tmp_path / "run.json")


def test_exclusive_refuses_a_pre_existing_log_before_spawning(tmp_path):
    (tmp_path / "run.log").write_text("old", encoding="utf-8")
    marker = tmp_path / "spawned.txt"
    with pytest.raises(R.ExclusiveRunRefused, match="log"):
        _exclusive(tmp_path, command=_writes(marker))
    assert not marker.exists()
    assert (tmp_path / "run.log").read_text(encoding="utf-8") == "old"


def test_exclusive_refuses_a_pre_existing_record_before_spawning(tmp_path):
    (tmp_path / "run.json").write_text("{}", encoding="utf-8")
    marker = tmp_path / "spawned.txt"
    with pytest.raises(R.ExclusiveRunRefused, match="record"):
        _exclusive(tmp_path, command=_writes(marker))
    assert not marker.exists()
    assert (tmp_path / "run.json").read_text(encoding="utf-8") == "{}"


def test_exclusive_refuses_a_foreign_owner_journal(tmp_path):
    journal = R.owner_journal_path(tmp_path / "run.log", tmp_path / "run.json")
    journal.write_text(json.dumps({
        "schema": R.JOURNAL_SCHEMA, "status": "INCOMPLETE",
        "owner_token": "someone-else", "log_path": str(tmp_path / "run.log"),
        "record_path": str(tmp_path / "run.json"), "command": _ok(),
        "cwd": str(tmp_path), "expected_output": []}), encoding="utf-8")
    marker = tmp_path / "spawned.txt"
    with pytest.raises(R.ExclusiveRunRefused, match="owner"):
        _exclusive(tmp_path, command=_writes(marker))
    assert not marker.exists()


def test_a_completed_record_is_never_overwritten(tmp_path):
    first = _exclusive(tmp_path)
    before = (tmp_path / "run.json").read_bytes()
    with pytest.raises(R.ExclusiveRunRefused, match="complete"):
        _exclusive(tmp_path, resume_owner_token=first["owner_token"])
    assert (tmp_path / "run.json").read_bytes() == before


def test_two_contenders_cannot_both_launch(tmp_path):
    """Two threads race the same pair; exactly one claims, the other
    refuses before spawning, and only one log/record exists."""
    outcomes = []
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()

    def contend(n):
        try:
            _exclusive(tmp_path, command=_writes(marker_dir / f"{n}.txt"))
            outcomes.append(("ran", n))
        except R.ExclusiveRunRefused:
            outcomes.append(("refused", n))

    threads = [threading.Thread(target=contend, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    kinds = sorted(k for k, _ in outcomes)
    assert kinds == ["ran", "refused"], outcomes
    assert len(list(marker_dir.iterdir())) == 1


# --- the only resumable case ---------------------------------------------

def test_an_owned_incomplete_transaction_is_resumable(tmp_path):
    journal = R.owner_journal_path(tmp_path / "run.log", tmp_path / "run.json")
    claim = R.claim_exclusive(
        _ok(), log_path=tmp_path / "run.log",
        record_path=tmp_path / "run.json", repo_root=tmp_path,
        expect_output=None)
    assert json.loads(journal.read_text("utf-8"))["status"] == "INCOMPLETE"
    # the process that claimed died here; the log may hold a partial run
    (tmp_path / "run.log").write_text("partial", encoding="utf-8")
    record = _exclusive(tmp_path, resume_owner_token=claim.owner_token)
    assert record["outcome"] == R.PASSED
    assert record["resumed"] is True
    assert record["owner_token"] == claim.owner_token
    doc = json.loads(journal.read_text("utf-8"))
    assert doc["status"] == "COMPLETE"
    attempts = sorted(p.name for p in tmp_path.iterdir()
                      if p.name.startswith("run.log.attempt"))
    assert attempts, "the partial log must be preserved, not replaced"


def test_resume_with_the_wrong_token_refuses(tmp_path):
    R.claim_exclusive(_ok(), log_path=tmp_path / "run.log",
                      record_path=tmp_path / "run.json", repo_root=tmp_path,
                      expect_output=None)
    with pytest.raises(R.ExclusiveRunRefused, match="owner"):
        _exclusive(tmp_path, resume_owner_token="not-the-owner")


def test_resume_with_a_different_command_refuses(tmp_path):
    claim = R.claim_exclusive(_ok(), log_path=tmp_path / "run.log",
                              record_path=tmp_path / "run.json",
                              repo_root=tmp_path, expect_output=None)
    with pytest.raises(R.ExclusiveRunRefused, match="argv"):
        _exclusive(tmp_path, command=[PY, "-c", "print('other')"],
                   resume_owner_token=claim.owner_token)


# --- the record still tells the truth -----------------------------------

def test_missing_expected_output_is_failed_even_on_zero_exit(tmp_path):
    record = _exclusive(tmp_path, expect_output=["never.json"])
    assert record["exit_code"] == 0
    assert record["outcome"] == R.FAILED
    assert record["missing_expected_output"] == ["never.json"]
    journal = R.owner_journal_path(tmp_path / "run.log", tmp_path / "run.json")
    assert json.loads(journal.read_text("utf-8"))["status"] == "COMPLETE"


def test_expected_outputs_are_bound_into_the_record(tmp_path):
    target = tmp_path / "made.json"
    record = _exclusive(tmp_path, command=_writes(target),
                        expect_output=[str(target)])
    assert record["outcome"] == R.PASSED
    assert record["expected_output"] == [str(target)]


def test_old_callers_without_exclusive_are_unchanged(tmp_path):
    (tmp_path / "run.log").write_text("old", encoding="utf-8")
    record = R.run(_ok(), log_path=tmp_path / "run.log", repo_root=tmp_path)
    assert record["outcome"] == R.PASSED
    assert "exclusive" not in record
    assert "owner_token" not in record
    R.write_record(record, tmp_path / "run.json")
    R.write_record(record, tmp_path / "run.json")  # plain mode may overwrite


# --- the CLI ----------------------------------------------------------------

def test_cli_exclusive_requires_a_record(tmp_path):
    with pytest.raises(SystemExit):
        R.main(["--exclusive", "--log", str(tmp_path / "run.log"), "--",
                PY, "-c", "print(1)"])


def test_cli_exclusive_round_trip_and_refusal_exit_codes(tmp_path):
    log = tmp_path / "run.log"
    record = tmp_path / "run.json"
    rc = R.main(["--exclusive", "--label", "cli", "--log", str(log),
                 "--record", str(record), "--cwd", str(tmp_path), "--",
                 PY, "-c", "print(1)"])
    assert rc == 0
    doc = json.loads(record.read_text("utf-8"))
    assert doc["exclusive"] is True and doc["outcome"] == R.PASSED
    rc2 = R.main(["--exclusive", "--log", str(log), "--record", str(record),
                  "--cwd", str(tmp_path), "--", PY, "-c", "print(2)"])
    assert rc2 == R.EXCLUSIVE_REFUSED_EXIT
    assert json.loads(record.read_text("utf-8")) == doc


def test_cli_exclusive_in_a_subprocess_reports_the_producer_exit(tmp_path):
    log = tmp_path / "run.log"
    record = tmp_path / "run.json"
    done = subprocess.run(
        [PY, "-m", "tools.af.runner", "--exclusive", "--log", str(log),
         "--record", str(record), "--cwd", str(tmp_path), "--",
         PY, "-c", "raise SystemExit(3)"],
        cwd=str(Path(R.__file__).resolve().parents[2]),
        capture_output=True, text=True)
    assert done.returncode == 3, done.stdout + done.stderr
    assert json.loads(record.read_text("utf-8"))["exit_code"] == 3
