"""Memory guard for heavy jobs: refuse at launch, one lease, soft stop with a checkpoint request, hard stop that reaps the tree, measured peak recorded.  Host memory is faked; nothing here allocates RAM."""
import json
import sys

import pytest

from tools.af import bounded_shell as bs
from tools.af import memory_guard as mg

SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


def fake_host(monkeypatch, series):
    it = iter(series)
    last = [series[-1]]

    def f():
        try:
            last[0] = next(it)
        except StopIteration:
            pass
        return {"total_gb": 31.0, "available_gb": last[0], "committed_gb": 20.0, "commit_limit_gb": 40.0}
    monkeypatch.setattr(mg, "host_memory", f)


def lim(tmp_path, **kw):
    return mg.Limits(launch_floor_gb=10, soft_floor_gb=6, hard_floor_gb=3, sample_s=0.0, lease_path=tmp_path / "lease.json", soft_stop_file=tmp_path / "soft.json",
                     peak_ledger=tmp_path / "peaks.jsonl", **kw)


def test_floors_must_be_ordered(tmp_path):
    with pytest.raises(ValueError):
        mg.Limits(launch_floor_gb=5, soft_floor_gb=6, hard_floor_gb=3)


def test_launch_is_refused_without_creating_a_process(tmp_path, monkeypatch):
    fake_host(monkeypatch, [9.0])
    rec = bs.run_argv_bounded(SLEEP, worker_id="w", operation="o", timeout_s=30, log_path=tmp_path / "l.log", memory=lim(tmp_path))
    assert rec["status"] == bs.MEMORY_REFUSED and rec["incomplete_diagnostic"] and rec["exit_code"] is None
    assert bs.CLI_EXIT[rec["status"]] == 3
    assert not (tmp_path / "lease.json").exists()


def test_the_lease_admits_one_heavy_job(tmp_path):
    held = mg.acquire_lease(tmp_path / "lease.json", operation="relay-derive", pid=None)
    other = mg.acquire_lease  # a second owner while the first is live
    import subprocess
    p = subprocess.Popen(SLEEP)
    try:
        with pytest.raises(mg.MemoryLeaseHeld):
            mg.acquire_lease(tmp_path / "lease.json", operation="held-out", pid=p.pid)
    finally:
        p.kill()
        mg.release_lease(tmp_path / "lease.json", held["pid"])
    assert not (tmp_path / "lease.json").exists() and other


def test_a_stale_lease_from_a_dead_owner_is_replaced(tmp_path):
    (tmp_path / "lease.json").write_text(json.dumps({"operation": "old", "pid": 999999, "created": 123, "at_epoch": 1.0}))
    assert mg.acquire_lease(tmp_path / "lease.json", operation="new")["operation"] == "new"


def test_crossing_the_hard_floor_terminates_the_tree_and_keeps_the_record(tmp_path, monkeypatch):
    fake_host(monkeypatch, [12.0, 12.0, 5.5, 2.5])             # launch check, first poll, soft crossing, hard crossing
    rec = bs.run_argv_bounded(SLEEP, worker_id="w", operation="o", timeout_s=60, log_path=tmp_path / "l.log", memory=lim(tmp_path), poll_s=0.01)
    assert rec["status"] == bs.MEMORY_HARD_STOP and rec["incomplete_diagnostic"] and rec["tree_reaped"]
    assert rec["memory"]["min_available_gb"] == 2.5 and rec["memory"]["peak_tree_private_gb"] >= 0
    assert (tmp_path / "soft.json").exists(), "the soft floor was crossed on the way down, so the checkpoint request was written first"
    row = json.loads((tmp_path / "peaks.jsonl").read_text().splitlines()[-1])
    assert row["operation"] == "o" and row["hard_floor_gb"] == 3
    assert not (tmp_path / "lease.json").exists(), "the lease is released when the job ends"


def test_a_job_that_checkpoints_and_exits_on_the_soft_request_is_incomplete(tmp_path, monkeypatch):
    fake_host(monkeypatch, [12.0, 12.0, 5.5])                  # then stays at 5.5: below soft, above hard
    child = [sys.executable, "-c", "import os,time\nf=os.environ['AF_MEMORY_SOFT_STOP_FILE']\nwhile not os.path.exists(f): time.sleep(0.05)\nopen(os.environ['CK'],'w').write('checkpointed')"]
    env = dict(__import__("os").environ, CK=str(tmp_path / "ck.txt"))
    rec = bs.run_argv_bounded(child, worker_id="w", operation="o", timeout_s=60, log_path=tmp_path / "l.log", memory=lim(tmp_path), env=env, poll_s=0.01)
    assert rec["status"] == bs.MEMORY_SOFT_STOP and rec["exit_code"] == 0 and (tmp_path / "ck.txt").read_text() == "checkpointed"
    assert rec["incomplete_diagnostic"] and bs.CLI_EXIT[rec["status"]] == 3


def test_required_availability_is_derived_from_a_measured_peak_not_a_constant():
    assert mg.required_available_gb(2_000_000, 3.0, 4.0) == pytest.approx(10.0)
    assert mg.required_available_gb(1_000_000, 3.0, 4.0) == pytest.approx(7.0)


def test_the_real_host_is_readable():
    h = mg.host_memory()
    assert h["total_gb"] > 0 and 0 < h["available_gb"] <= h["total_gb"]
