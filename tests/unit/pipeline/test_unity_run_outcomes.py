"""unity_run outcomes: the lock is honoured before anything runs, and timeout / cancellation / a confirmed crash are each reported as themselves.  Fake Editor; nothing names a real avatar."""
import os
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import pytest

from tools.runtime_probe import unity_run as R

FAKE = textwrap.dedent('''
    import os, sys, time
    a = sys.argv[1:]
    log = a[a.index("-logFile") + 1]
    ev = os.environ.get("FAKE_EVENTS")
    def note(x):
        if ev: open(ev, "a").write(x + "\\n")
    if "-executeMethod" not in a:
        note("PREFLIGHT"); open(log, "w").write("ok\\nExiting batchmode successfully now!\\n"); sys.exit(0)
    note("JOB"); open(log, "w").write("job\\n")
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
    if os.environ.get("FAKE_EXIT"): os._exit(int(os.environ["FAKE_EXIT"]))
''')


def _setup(tmp_path):
    fake = tmp_path / "fake_unity.py"; fake.write_text(FAKE, encoding="utf-8")
    proj = tmp_path / "proj"; (proj / "Assets").mkdir(parents=True); (proj / "Assets" / "A.cs").write_text("class A {}", encoding="utf-8")
    return [sys.executable, str(fake)], proj


def test_nothing_runs_while_the_editor_lock_or_the_lease_is_held(tmp_path, monkeypatch):
    cmd, proj = _setup(tmp_path)
    ev = tmp_path / "ev.txt"; monkeypatch.setenv("FAKE_EVENTS", str(ev))
    calls = {"n": 0}

    def observe(project, work):
        calls["n"] += 1
        return SimpleNamespace(may_launch=calls["n"] > 2, as_dict=lambda: {"held": True})

    class Lease:
        busy = 1

        def __enter__(self):
            if Lease.busy:
                Lease.busy -= 1
                raise RuntimeError("lease held by another writer")
            return self

        def __exit__(self, *a):
            return False
    res = R.run_locked(cmd, proj, "X.Run", tmp_path / "j.log", [], observe=observe, lease_factory=Lease, sleep=lambda s: None, poll=0.1)
    assert res["status"] == "EXITED_CLEAN_UNBOUND"                  # ordering is what this test is about; a clean exit that declares no result is never a completion (test_unity_evidence_binding)
    assert calls["n"] >= 3 and ev.read_text().split() == ["PREFLIGHT", "JOB"]            # the preflight started only after the lock cleared and the lease was free


def test_a_lock_that_never_clears_is_reported_not_waited_on_for_ever(tmp_path):
    cmd, proj = _setup(tmp_path)
    res = R.run_locked(cmd, proj, "X.Run", tmp_path / "j.log", [], observe=lambda p, w: SimpleNamespace(may_launch=False, as_dict=lambda: {}), lease_factory=lambda: None, sleep=lambda s: None, max_waits=3)
    assert res["status"] == "COMPLETION_UNCONFIRMED" and res["cause"] == "NOT_STARTED_LOCK_NOT_CLEARED"


def test_timeout_is_its_own_outcome(tmp_path, monkeypatch):
    cmd, proj = _setup(tmp_path)
    monkeypatch.setenv("FAKE_SLEEP", "30")
    t = time.time()
    res = R.run_job(cmd, proj, "X.Run", tmp_path / "j.log", [], poll=0.2, timeout=1.0)
    assert res["status"] == "TIMEOUT" and time.time() - t < 25


def test_cancellation_is_its_own_outcome(tmp_path, monkeypatch):
    cmd, proj = _setup(tmp_path)
    monkeypatch.setenv("FAKE_SLEEP", "30")
    cancel = tmp_path / "cancel.flag"
    threading.Timer(1.0, lambda: cancel.write_text("x")).start()
    t = time.time()
    res = R.run_job(cmd, proj, "X.Run", tmp_path / "j.log", [], poll=0.2, cancel_file=cancel)
    assert res["status"] == "CANCELLED" and time.time() - t < 25


@pytest.mark.skipif(os.name != "nt", reason="the native-crash exit code is a Windows status")
def test_a_native_crash_exit_status_is_a_confirmed_crash(tmp_path, monkeypatch):
    cmd, proj = _setup(tmp_path)
    monkeypatch.setenv("FAKE_EXIT", "-1073741819")      # 0xC0000005 as the signed C int the fake can pass to os._exit
    res = R.run_job(cmd, proj, "X.Run", tmp_path / "j.log", [], poll=0.1)
    assert res["status"] == "CRASHED" and res["cause"] == "CONFIRMED_CRASH"
