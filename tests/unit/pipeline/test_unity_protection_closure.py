"""The protections the launch-path registry used to list as gaps, proven by BEHAVIOUR (real child processes, real log files, the real run_command), not by code strings:
production watchdog (compile error / Safe Mode stops the process), the viewers' compile preflight and bounded launch window, and the bridge's current-run report binding."""
import json
import os
import sys
import time

import pytest

from factory.avatar import bridge
from factory.vrchat import probe
from tools.runtime_probe import unity_run as R

COMPILE_ERR = "Assets/Editor/A.cs(3,4): error CS1503: cannot convert\n"
SAFE = "Safe Mode: Only loading a subset of assemblies\n"


class FakeProc:
    def __init__(self):
        self.alive, self.pid = True, 4242
    def poll(self):
        return None if self.alive else 0


def _stopper(proc):
    proc.alive = False
    return "closed politely"


# ----------------------------------------------------------------------------------------- the one watchdog
@pytest.mark.parametrize("line, status, cause", [(COMPILE_ERR, "COMPILE_ERROR", None), (SAFE, "COMPLETION_UNCONFIRMED", "SAFE_MODE")])
def test_the_log_watchdog_stops_its_process_on_a_compile_error_or_safe_mode(tmp_path, line, status, cause):
    log, p = tmp_path / "u.log", FakeProc()
    wd = R.LogWatchdog(log, stopper=_stopper)
    assert wd(p) is None and p.alive                       # no log yet: nothing is guessed
    log.write_text("starting\n", encoding="utf-8")
    assert wd(p) is None and p.alive                       # a clean log changes nothing
    log.write_text("starting\n" + line, encoding="utf-8")
    res = wd(p)
    assert res["status"] == status and res["cause"] == cause and res["stopped"] == "closed politely" and not p.alive


def test_the_log_watchdog_never_touches_a_process_that_already_ended(tmp_path):
    log, p = tmp_path / "u.log", FakeProc()
    log.write_text(COMPILE_ERR, encoding="utf-8"); p.alive = False
    assert R.LogWatchdog(log, stopper=lambda _p: pytest.fail("stopped an exited process"))(p) is None


# ----------------------------------------------------------------------------------------- production runner: a REAL child on a Safe Mode dialog is stopped
def test_run_command_stops_a_real_process_that_is_sitting_on_a_safe_mode_dialog(tmp_path):
    log = tmp_path / "unity.log"
    child = ("import sys,time; open(sys.argv[1],'w').write('starting\\n'); time.sleep(1.5); open(sys.argv[1],'a').write('Safe Mode: Only loading a subset of assemblies\\n'); time.sleep(120)")
    wd = R.LogWatchdog(log, stopper=lambda proc: (proc.kill(), proc.wait(), "forced")[2])
    t0 = time.time()
    ran = probe.run_command([sys.executable, "-c", child, str(log)], timeout=100, watchdog=wd)
    assert time.time() - t0 < 30, "the watchdog did not end the run"
    assert wd.result and wd.result["cause"] == "SAFE_MODE" and ran.returncode != 0


def test_run_command_without_a_watchdog_or_with_a_clean_log_is_unchanged(tmp_path):
    log = tmp_path / "unity.log"
    ran = probe.run_command([sys.executable, "-c", "import sys; open(sys.argv[1],'w').write('fine\\n'); print('x')", str(log)], timeout=60, watchdog=R.LogWatchdog(log))
    assert ran.returncode == 0 and "x" in ran.stdout
    assert probe.run_command([sys.executable, "-c", "print('y')"], timeout=60).returncode == 0


def test_a_broken_watchdog_never_changes_the_run_it_watches(tmp_path):
    def boom(_proc): raise RuntimeError("bug in the watchdog")
    ran = probe.run_command([sys.executable, "-c", "import time; time.sleep(2.5); print('done')"], timeout=60, watchdog=boom)
    assert ran.returncode == 0 and "done" in ran.stdout


# ----------------------------------------------------------------------------------------- viewers: preflight before opening; a BOUNDED launch window afterwards
class _Lease:
    events = []
    def __enter__(self): _Lease.events.append("lease+"); return self
    def __exit__(self, *a): _Lease.events.append("lease-"); return False


class _State:
    def __init__(self, may, refuse=False): self.may_launch, self.must_refuse = may, refuse
    def as_dict(self): return {"may_launch": self.may_launch}


def test_viewer_preflight_runs_inside_the_lease_and_a_failure_blocks_the_viewer(tmp_path, monkeypatch):
    _Lease.events = []
    monkeypatch.setattr(R, "preflight", lambda *a, **k: (_Lease.events.append("compile"), {"status": "COMPILE_ERROR", "errors": ["e"]})[1])
    res = R.viewer_preflight(["u"], tmp_path, tmp_path, lease=_Lease(), observe=lambda p, w: _State(True))
    assert res["status"] == "COMPILE_ERROR" and _Lease.events == ["lease+", "compile", "lease-"]


def test_viewer_preflight_does_not_compile_over_an_editor_that_holds_the_project(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "preflight", lambda *a, **k: pytest.fail("compiled over a running Editor"))
    res = R.viewer_preflight(["u"], tmp_path, tmp_path, lease=_Lease(), observe=lambda p, w: _State(False))
    assert res["status"] == "PREFLIGHT_SKIPPED" and res["verified"] is False                # said honestly: not verified, not passed
    assert R.viewer_preflight(["u"], tmp_path, tmp_path, lease=_Lease(), observe=lambda p, w: _State(False, True))["status"] == "REFUSED"


def test_viewer_launch_window_closes_a_viewer_that_enters_safe_mode_and_ignores_it_afterwards(tmp_path):
    log, p, now = tmp_path / "v.log", FakeProc(), [0.0]
    log.write_text("opening\n", encoding="utf-8")
    def sleep(s):
        now[0] += s
        if now[0] >= 6: log.write_text("opening\n" + SAFE, encoding="utf-8")
    res = R.watch_launch(p, log, window=60, poll=2, sleep=sleep, clock=lambda: now[0], stopper=_stopper)
    assert res["cause"] == "SAFE_MODE" and not p.alive
    # a viewer that is healthy in its window is left alone, and what the log says AFTER the window is never acted on
    log.write_text("opening\n", encoding="utf-8"); p2, now[0] = FakeProc(), 0.0
    assert R.watch_launch(p2, log, window=10, poll=2, sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0], stopper=lambda _p: pytest.fail("closed a healthy viewer")) is None
    log.write_text(SAFE, encoding="utf-8")
    assert p2.alive                                                                         # the window is over; nothing watches any more


def test_the_live_preview_unity_viewer_is_not_opened_when_the_project_does_not_compile(tmp_path):
    from factory.avatar import livepreview as lp
    from tests.unit.avatar.test_livepreview import _ident, never_busy
    launched = []
    ident = _ident(tmp_path, "u", b"unity", app="UNITY")
    out = lp.publish(tmp_path, ident, launcher=lambda c: launched.append(c) or 99, busy=never_busy, preflight=lambda *a: {"status": "COMPILE_ERROR", "message": "no", "errors": ["Assets/X.cs(1,1): error CS1002"]})
    assert out["opened"] is False and out["state"] == "AVAILABLE" and not launched and "NOT opened" in out["message"]
    # and one that compiles opens, and a Safe Mode in the launch window is reported, not left as a dialog
    out2 = lp.publish(tmp_path, _ident(tmp_path, "v", b"unity2", app="UNITY"), launcher=lambda c: 77, busy=never_busy, preflight=lambda *a: None, watch=lambda pid, log: {"cause": "SAFE_MODE", "errors": []})
    assert out2["opened"] is False and "SAFE_MODE" in out2["error"]
    ok = lp.publish(tmp_path, _ident(tmp_path, "w", b"unity3", app="UNITY"), launcher=lambda c: 78, busy=never_busy, preflight=lambda *a: None, watch=lambda pid, log: None)
    assert ok["opened"] is True and ok["state"] == "CURRENT" and any("-logFile" == a for a in ok["command"])


# ----------------------------------------------------------------------------------------- the bridge's reports are bound to THIS run
IDENT = {"run_id": "run-A", "avatar_id": "fox", "operation": "build"}


def _report(tmp_path, body):
    p = tmp_path / "build-report.json"; p.write_text(json.dumps(body), encoding="utf-8"); return p


def test_a_report_stamped_with_this_run_is_bound(tmp_path):
    body = {"result": "PASS", "af_run": dict(IDENT)}
    assert bridge.bind_report(body, _report(tmp_path, body), IDENT, time.time() - 5)["status"] == "BOUND"


@pytest.mark.parametrize("stamp", [{"run_id": "run-OLD", "avatar_id": "fox", "operation": "build"}, {"run_id": "run-A", "avatar_id": "heron", "operation": "build"}, {"run_id": "run-A", "avatar_id": "fox", "operation": "test"}])
def test_a_report_from_another_run_avatar_or_operation_is_foreign(tmp_path, stamp):
    body = {"result": "PASS", "af_run": stamp}
    res = bridge.bind_report(body, _report(tmp_path, body), IDENT, time.time() - 5)
    assert res["status"] == "FOREIGN" and res["problems"]


def test_a_report_older_than_the_run_is_foreign_even_when_unstamped_and_an_unstamped_new_one_is_said_to_be_unstamped(tmp_path):
    body = {"result": "PASS"}
    p = _report(tmp_path, body)
    assert bridge.bind_report(body, p, IDENT, time.time() - 5)["status"] == "UNSTAMPED"
    old = time.time() - 3600; os.utime(p, (old, old))
    assert bridge.bind_report(body, p, IDENT, time.time() - 5)["status"] == "FOREIGN"
    assert bridge.bind_report(None, p, IDENT, 0)["status"] == "NO_REPORT"


def test_the_bridge_command_carries_this_runs_identity(tmp_path):
    cmd = bridge.argv("Unity.exe", tmp_path, "AvatarFactory.Bridge.Build", report_path=tmp_path / "r.json", log_path=tmp_path / "l.log", run_identity=IDENT)
    i = cmd.index("-afRunId")
    assert cmd[i + 1] == "run-A" and cmd[cmd.index("-afAvatarId") + 1] == "fox" and cmd[cmd.index("-afOperation") + 1] == "build"
    assert "-afRunId" not in bridge.argv("Unity.exe", tmp_path, "X", report_path=tmp_path / "r.json", log_path=tmp_path / "l.log")
