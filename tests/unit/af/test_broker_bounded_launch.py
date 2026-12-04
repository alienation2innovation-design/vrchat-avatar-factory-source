"""The REAL worker job launch entry point (tools.af.broker.run_job / run_shell_job) goes through the bounded runner; a bypass is refused."""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pytest

from tests.unit.af.test_af_broker import make_repo, make_task
from tools.af import bounded_shell as BS
from tools.af import broker


@pytest.fixture()
def repo(tmp_path):
    r = make_repo(tmp_path)
    make_task(r)
    broker.prepare("af-test-task", r)
    return r


def _need_shell():
    try:
        BS.resolve_shell()
    except BS.ShellUnavailable:
        pytest.skip("no supported shell")


def test_run_job_goes_through_the_bounded_runner_and_writes_a_heartbeat(repo, monkeypatch):
    calls = []
    real = BS.run_argv_bounded

    def spy(*a, **k):
        calls.append((a, k))
        return real(*a, **k)
    monkeypatch.setattr(broker._bounded, "run_argv_bounded", spy)
    job = broker.run_job("af-test-task", [sys.executable, "-c", "print('x')"], repo, name="probe", timeout=60)
    assert len(calls) == 1 and calls[0][1]["timeout_s"] == 60 and calls[0][1]["worker_id"] == "af-test-task"
    assert job["exit"] == 0 and job["bounded_status"] == "OK" and job["tree_reaped"] is True and job["pid"] > 0
    hb = list(Path(job["stdout_log"]).parent.glob("*.heartbeat.jsonl"))
    assert hb and json.loads(hb[0].read_text().splitlines()[-1])["event"] == "END"


def test_a_bypassed_unbounded_shell_pipeline_is_refused(repo, monkeypatch):
    monkeypatch.setattr(broker._bounded, "run_argv_bounded", lambda *a, **k: pytest.fail("launched"))
    for argv in (["bash", "-c", "python x.py | tail"], [r"C:\Program Files\Git\bin\bash.exe", "-c", "sleep 9 | cat"], ["sh", "-c", "x"], ["cmd.exe", "/c", "dir | find x"],
                 ["powershell", "-Command", "x | y"]):
        with pytest.raises(broker.BrokerError, match="run_shell_job"):
            broker.run_job("af-test-task", argv, repo, name="bypass")


def test_run_shell_job_with_no_supported_shell_fails_closed_before_any_process(repo, monkeypatch):
    monkeypatch.setattr(broker._bounded, "run_argv_bounded", lambda *a, **k: pytest.fail("launched"))
    with pytest.raises(broker.BrokerError, match="SHELL_UNAVAILABLE"):
        broker.run_shell_job("af-test-task", "echo hi", repo, shell=r"C:\nope\bash.exe" if sys.platform == "win32" else "/nope/bash")


def test_run_shell_job_times_out_and_reaps_the_whole_nested_tree(repo):
    _need_shell()
    marker = "BROKERLEAK" + uuid.uuid4().hex[:10]
    py = f"import time; time.sleep(120)  # {marker}"
    job = broker.run_shell_job("af-test-task", f'( python -c "{py}" | cat ) ; python -c "{py}" | tail -n 1', repo, name="leak", timeout=4)
    assert job["timed_out"] is True and job["bounded_status"] == "TIME_BUDGET_EXCEEDED" and job["tree_reaped"] is True
    end = [json.loads(x) for x in next(Path(job["stdout_log"]).parent.glob("*.heartbeat.jsonl")).read_text().splitlines()][-1]
    assert end["descendants_before_kill"] and end["descendants_alive_after_kill"] == [] and end["shell"]["path"]
    assert BS.still_alive(end["descendants_before_kill"]) == []


def test_run_shell_job_success(repo):
    _need_shell()
    job = broker.run_shell_job("af-test-task", "echo ok", repo, name="ok", timeout=60)
    assert job["exit"] == 0 and job["bounded_status"] == "OK"
