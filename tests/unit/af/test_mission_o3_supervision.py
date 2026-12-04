"""Audit 2026-11-12 O3: a mission task's deadline is supervised, and a stop request is not a confirmed stop.

Bounded, disposable toy processes only (the toy avatars' scripted handler and plain `python -c "time.sleep"` stand-ins); no Blender, no Unity, no application.  What is checked:
  overdue          a task whose executor runs past its deadline is recorded overdue ONCE, is not killed, keeps its place, and nothing is launched in its stead
  late completion  an overdue executor that then writes its result is collected once, as what happened
  unknown outcome  an overdue executor that ends without a result is not retried until the Lead reconciles it; the retry then stays inside the existing budget
  restart          a driver killed while a task is overdue is replaced; the new driver neither repeats the overdue record nor launches the task again
  stop             STOPPED is reported only when driver, watchdog and launched workers are gone (the observed race: STOPPED while driver_alive was still true); a stop ends no
                   worker; a resume while the old driver is still alive is refused and keeps the stop request"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tests.fixtures.finish_mission import toy                       # noqa: E402
from tools.af import mission as M                                    # noqa: E402

DEFECTS = [("a-hem", "hem", "hem_stretch"), ("a-face", "face", "face_specks")]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("AF_MISSION_NO_HOST_PROBE", "1")


@pytest.fixture()
def sleepers():
    """disposable stand-in processes; every one is ended when the test ends"""
    procs = []

    def make(seconds=120):
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(%d)" % seconds])
        procs.append(p)
        for _ in range(50):
            if M.alive(M.ident(p.pid)):
                break
            time.sleep(0.1)
        return p
    yield make
    for p in procs:
        p.kill()
        p.wait(10)


def _kill(pid):
    subprocess.run(["taskkill", "/PID", str(int(pid)), "/F", "/T"], capture_output=True)


def _wait(pred, timeout=120, every=0.3):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(every)
    return False


def _led(t, event=None):
    return [r for r in M.ledger(t["repo"], t["product"]) if event is None or r["event"] == event]


def _cycle_until(t, pred, timeout=90, every=0.4):
    end = time.time() + timeout
    res = None
    while time.time() < end:
        res = M.cycle(t["repo"], t["product"], t["avatar_id"])
        if pred(res):
            return res
        time.sleep(every)
    raise AssertionError("condition not reached; last state %s, detail %s" % (res and res["state"], res and res.get("detail")))


def _set_cfg(t, **kw):
    p = t["repo"] / "avatar-projects" / t["product"] / "mission.json"
    cfg = json.loads(p.read_text("utf-8"))
    cfg.update(kw)
    p.write_text(json.dumps(cfg), "utf-8")


def _no_duplicate_execution(t):
    """every launched task id is unique, and a key is launched again only after its previous task ended (collected or lost)"""
    open_keys = set()
    for r in _led(t):
        if r["event"] == "launched":
            assert r["key"] not in open_keys, "%s was launched while its previous task was still open" % r["key"]
            open_keys.add(r["key"])
        elif r["event"] in ("collected", "worker_lost"):
            open_keys.discard(r.get("key"))
    ids = [r["task_id"] for r in _led(t, "launched")]
    assert len(ids) == len(set(ids))


# ---- overdue, late completion -------------------------------------------------------------------------------------------------------------------------------
def test_an_overdue_executor_is_recorded_once_not_killed_not_replaced_and_its_late_result_is_collected_once(tmp_path):
    t = toy.make(tmp_path, "toy-a", DEFECTS, cfg={"fixture_sleep": 6.0, "task_timeout": 2})
    first = M.cycle(t["repo"], t["product"], t["avatar_id"])
    started = {tid for tid, _ in first["launched"]}
    assert started and all(isinstance(r.get("deadline_epoch"), float) and r["timeout_s"] == 2.0 for r in _led(t, "launched"))
    assert all(json.loads((M.tdir(t["repo"], t["product"], tid) / "spec.json").read_text("utf-8"))["deadline_epoch"] for tid in started)   # durable in the task's own folder too
    res = _cycle_until(t, lambda r: r["state"] == "OVERDUE_EXECUTOR", timeout=20)
    assert set(res["detail"]["overdue_running"]) == started and M.status(t["repo"], t["product"])["overdue_running"] == sorted(started)
    for _ in range(4):                                                                               # looking again records nothing more and launches nothing
        res = M.cycle(t["repo"], t["product"], t["avatar_id"])
    assert Counter(r["task_id"] for r in _led(t, "overdue")) == {tid: 1 for tid in started}
    assert {r["task_id"] for r in _led(t, "launched")} == started and res["launched"] == []
    workers = {r["task_id"]: r["worker"] for r in _led(t, "launched")}
    assert all(M.alive(workers[tid]) for tid in started if not (M.tdir(t["repo"], t["product"], tid) / "result.json").is_file())   # past its deadline and still running: not killed
    assert not _led(t, "worker_lost")
    _cycle_until(t, lambda r: all(any(c["task_id"] == tid for c in _led(t, "collected")) for tid in started), timeout=40)
    assert {r["task_id"] for r in _led(t, "late_result")} == started                                # the late results are what happened; each is collected once
    assert Counter(r["task_id"] for r in _led(t, "collected") if r["task_id"] in started) == {tid: 1 for tid in started}
    _set_cfg(t, fixture_sleep=0, task_timeout=3600)
    assert _cycle_until(t, lambda r: r["state"] == "COMPLETE", timeout=120)["state"] == "COMPLETE"
    _no_duplicate_execution(t)


def test_a_task_inside_its_deadline_is_never_marked_overdue(tmp_path):
    t = toy.make(tmp_path, "toy-a", DEFECTS, cfg={"fixture_sleep": 1.0, "task_timeout": 60})
    assert _cycle_until(t, lambda r: r["state"] == "COMPLETE", timeout=120)["state"] == "COMPLETE"
    assert _led(t, "overdue") == [] and _led(t, "late_result") == []
    _no_duplicate_execution(t)


# ---- overdue, then the executor ends without a result ---------------------------------------------------------------------------------------------------------
def test_an_overdue_executor_that_ends_without_a_result_is_not_retried_until_reconciled_and_the_retry_stays_in_budget(tmp_path):
    t = toy.make(tmp_path, "toy-a", DEFECTS, cfg={"fixture_sleep": 60.0, "task_timeout": 2})
    r, p = t["repo"], t["product"]
    first = M.cycle(r, p, t["avatar_id"])
    started = [tid for tid, _ in first["launched"]]
    _cycle_until(t, lambda x: x["state"] == "OVERDUE_EXECUTOR", timeout=20)
    with pytest.raises(ValueError, match="still running"):
        M.reconcile_overdue(r, p, started[0], "Lead", "looked at the task folder; nothing was written")   # nothing to reconcile while it runs, and it is not stopped from there
    workers = {x["task_id"]: x["worker"] for x in _led(t, "launched")}
    for tid in started:
        _kill(workers[tid]["pid"])                                                                   # the disposable toy worker; stands for a hung executor someone ended
    res = _cycle_until(t, lambda x: len(_led(t, "worker_lost")) == len(started), timeout=30)
    assert all(x.get("after_overdue") for x in _led(t, "worker_lost"))
    for _ in range(4):
        res = M.cycle(r, p, t["avatar_id"])
    assert res["state"] == "LEAD_DECISION_NEEDED" and set(res["detail"]["overdue_unreconciled"].values()) == set(started)
    assert {x["task_id"] for x in _led(t, "launched")} == set(started)                               # no automatic retry of an unknown outcome
    assert M.status(r, p)["overdue_unreconciled"] and M.status(r, p)["overdue_running"] == []
    for bad in (("no-such-task", "Lead", "a note that is long enough to count"), (started[0], "", "a note that is long enough to count"), (started[0], "Lead", "short")):
        with pytest.raises(ValueError):
            M.reconcile_overdue(r, p, *bad)
    _set_cfg(t, fixture_sleep=0, task_timeout=3600)
    M.reconcile_overdue(r, p, started[0], "Lead", "task folder holds only spec.json and worker.json; nothing to undo")
    with pytest.raises(ValueError, match="already reconciled"):
        M.reconcile_overdue(r, p, started[0], "Lead", "task folder holds only spec.json and worker.json; nothing to undo")
    res = M.cycle(r, p, t["avatar_id"])
    key0 = next(x["key"] for x in _led(t, "launched") if x["task_id"] == started[0])
    assert [x["key"] for x in _led(t, "launched")].count(key0) == 2 and len(res["launched"]) == 1    # exactly one retry, of the reconciled work only
    retry = next(x for x in _led(t, "launched") if x["key"] == key0 and x["task_id"] != started[0])
    assert retry["attempt_rev"] == 1                                                                 # counted as the next attempt: the loss still spends the existing restart budget
    M.reconcile_overdue(r, p, started[1], "Lead", "task folder holds only spec.json and worker.json; nothing to undo")
    assert _cycle_until(t, lambda x: x["state"] == "COMPLETE", timeout=120)["state"] == "COMPLETE"
    _no_duplicate_execution(t)


# ---- restart recovery -----------------------------------------------------------------------------------------------------------------------------------------
def test_a_driver_killed_while_a_task_is_overdue_is_replaced_without_repeating_the_record_or_the_task(tmp_path):
    t = toy.make(tmp_path, "toy-a", DEFECTS, cfg={"fixture_sleep": 8.0, "task_timeout": 2})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    try:
        assert M.start(r, p, a)["driver_started"]
        assert _wait(lambda: _led(t, "overdue"), 40)
        first_driver = M.jread(M.mdir(r, p) / "owner.json")
        _kill(first_driver["pid"])                                                                   # the driver, mid-flight, while its tasks are overdue
        _set_cfg(t, fixture_sleep=0, task_timeout=3600)                                              # later tasks are quick; the overdue ones keep their recorded deadlines
        assert _wait(lambda: M.status(r, p)["state"] == "COMPLETE", 240), M.status(r, p)
        assert any(x["event"] == "peer_restarted" and x.get("peer") == "owner" for x in _led(t))
        overdue = Counter(x["task_id"] for x in _led(t, "overdue"))
        assert overdue and set(overdue.values()) == {1}                                              # recorded once, also across the two drivers
        assert {x["task_id"] for x in _led(t, "late_result")} == set(overdue) and not _led(t, "worker_lost")
        _no_duplicate_execution(t)
    finally:
        M.stop(r, p)
        _wait(lambda: M.status(r, p)["state"] != "STOPPING", 30)


# ---- stop: requested, stopping, confirmed ---------------------------------------------------------------------------------------------------------------------
def _recorded_stop(t, owner=None, heartbeat=None):
    r, p = t["repo"], t["product"]
    M.ledger_append(r, p, "mission_started", avatar_id=t["avatar_id"])
    M.ledger_append(r, p, "mission_state", state="STOPPED")                                          # the driver's last ledger row, written just before it exits
    (M.mdir(r, p) / "STOP").write_text(M.now(), "utf-8")
    if owner is not None:
        M.jwrite(M.mdir(r, p) / "owner.json", {**M.ident(owner.pid), "heartbeat_epoch": time.time() if heartbeat is None else heartbeat, "epoch": 1})


@pytest.mark.parametrize("heartbeat", ["fresh", "stale"])
def test_the_observed_race_a_recorded_STOPPED_is_not_reported_while_the_driver_process_is_alive(tmp_path, sleepers, heartbeat):
    t = toy.make(tmp_path, "toy-a", DEFECTS)
    driver = sleepers()
    _recorded_stop(t, driver, None if heartbeat == "fresh" else 0.0)
    st = M.status(t["repo"], t["product"])
    assert st["last_recorded"] == "STOPPED" and st["state"] == "STOPPING" and st["driver_process_alive"] and not st["stop_confirmed"] and st["stop_requested"]
    assert st["driver_alive"] is (heartbeat == "fresh")                                              # a stale heartbeat does not confirm a stop either: the process is what counts
    driver.kill()
    driver.wait(10)
    st = M.status(t["repo"], t["product"])
    assert st["state"] == "STOPPED" and st["stop_confirmed"] and not st["driver_alive"] and not st["driver_process_alive"]


def test_a_stop_ends_no_worker_and_is_not_confirmed_while_a_launched_worker_is_alive(tmp_path, sleepers):
    t = toy.make(tmp_path, "toy-a", DEFECTS)
    r, p = t["repo"], t["product"]
    worker, watchdog = sleepers(), sleepers()
    M.ledger_append(r, p, "mission_started", avatar_id=t["avatar_id"])
    M.ledger_append(r, p, "launched", task_id="task-1", key="PREPARE_REPAIR|a-hem", worker=M.ident(worker.pid))
    st = M.stop(r, p)                                                                                # the real stop: a request
    assert st["state"] == "STOPPING" and st["workers_alive"] == ["task-1"] and st["stop_requested"] and not st["stop_confirmed"]
    M.ledger_append(r, p, "mission_state", state="STOPPED")
    M.jwrite(M.mdir(r, p) / "watchdog.json", {**M.ident(watchdog.pid), "heartbeat_epoch": time.time()})
    st = M.status(r, p)
    assert st["state"] == "STOPPING" and st["watchdog_process_alive"]
    watchdog.kill()
    watchdog.wait(10)
    time.sleep(0.5)
    st = M.status(r, p)
    assert st["state"] == "STOPPING" and st["workers_alive"] == ["task-1"] and worker.poll() is None   # still running: stop did not end it, and the stop is not confirmed
    worker.kill()
    worker.wait(10)
    assert M.status(r, p)["state"] == "STOPPED"


def test_a_resume_while_the_previous_driver_has_not_exited_is_refused_and_keeps_the_stop_request(tmp_path, sleepers):
    t = toy.make(tmp_path, "toy-a", DEFECTS)
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    driver = sleepers()
    _recorded_stop(t, driver)
    out = M.start(r, p, a, resume=True, wait=1.5)
    assert out["driver_started"] is False and "stop is still in progress" in out["refused"] and out["started"] == {}
    assert (M.mdir(r, p) / "STOP").exists() and driver.poll() is None                                # the request stands and the old process was not touched
    assert not any(x["event"] in ("peer_started", "peer_restarted", "mission_resumed") for x in _led(t)) and len(_led(t, "resume_refused")) == 1
    driver.kill()
    driver.wait(10)
    try:
        out = M.resume(r, p, a)                                                                      # the stop is confirmed now: a real driver starts
        assert out["driver_started"] and any(x["event"] == "mission_resumed" and x["previous"] == "STOPPED" for x in _led(t))
        assert _wait(lambda: M.status(r, p)["state"] == "COMPLETE", 240)
        _no_duplicate_execution(t)
    finally:
        M.stop(r, p)
        _wait(lambda: M.status(r, p)["state"] != "STOPPING", 30)


def test_a_real_stop_with_a_worker_in_flight_never_reads_STOPPED_while_anything_is_alive_and_resume_runs_nothing_twice(tmp_path):
    t = toy.make(tmp_path, "toy-a", DEFECTS, cfg={"fixture_sleep": 6.0})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    try:
        assert M.start(r, p, a)["driver_started"]
        assert _wait(lambda: _led(t, "launched"), 60)
        in_flight = {x["task_id"]: x["worker"] for x in _led(t, "launched")}
        M.stop(r, p)
        samples = []
        end = time.time() + 90
        while time.time() < end:
            st = M.status(r, p)
            samples.append(st)
            if st["state"] == "STOPPED":
                break
            time.sleep(0.05)                                                                         # sampled tightly: the race was a window of milliseconds
        assert samples[-1]["state"] == "STOPPED", samples[-1]
        for st in samples:
            if st["state"] == "STOPPED":
                assert not st["driver_process_alive"] and not st["driver_alive"] and not st["watchdog_process_alive"] and st["workers_alive"] == [], st
        assert any(st["state"] == "STOPPING" and st["workers_alive"] for st in samples)              # the worker outlived the driver, and the status said so
        assert not any(x["event"] == "worker_lost" for x in _led(t))
        assert all((M.tdir(r, p, tid) / "result.json").is_file() for tid in in_flight)               # each in-flight worker finished by itself: the stop did not end it
        n = len(_led(t, "launched"))
        time.sleep(2.0)
        assert len(_led(t, "launched")) == n                                                         # a stopped mission launches nothing
        _set_cfg(t, fixture_sleep=0)
        t0 = time.time()
        assert M.resume(r, p, a)["driver_started"]
        assert time.time() - t0 < 45                                                                 # a driver that finishes at once still counts as started (resume used to wait 90 s and start a second one)
        assert sum(1 for x in _led(t) if x["event"] in ("peer_started", "peer_restarted") and x.get("peer") == "owner") == 2   # the first driver and the resumed one: no extra driver
        assert _wait(lambda: M.status(r, p)["state"] == "COMPLETE", 240)
        assert Counter(x["task_id"] for x in _led(t, "collected") if x["task_id"] in in_flight) == {tid: 1 for tid in in_flight}   # the work done during the stop is collected once, not redone
        _no_duplicate_execution(t)
    finally:
        M.stop(r, p)
        _wait(lambda: M.status(r, p)["state"] != "STOPPING", 30)


def test_a_stop_requested_while_a_cycle_is_launching_stops_further_launches_in_that_cycle(tmp_path):
    t = toy.make(tmp_path, "toy-a", DEFECTS)
    r, p = t["repo"], t["product"]
    calls = []

    def launcher(repo, b, task, cfg):                                                                # a stand-in launcher: starts nothing; the stop request arrives during the first launch
        calls.append(task["task_id"])
        (M.mdir(repo, b["product"]) / "STOP").write_text(M.now(), "utf-8")
        return 0
    res = M.cycle(r, p, t["avatar_id"], launcher=launcher)
    assert len(calls) == 1 and len(res["launched"]) == 1                                             # two tasks were ready; the second is not launched after the request
    (M.mdir(r, p) / "STOP").unlink()
    calls.clear()
    M.cycle(r, p, t["avatar_id"], launcher=lambda repo, b, task, cfg: (calls.append(task["task_id"]), 0)[1])
    assert len(calls) == 2                                                                           # control: without a stop request the cycle launches both


def test_a_driver_of_a_new_epoch_counts_as_started_even_if_it_has_already_exited(tmp_path):
    t = toy.make(tmp_path, "toy-a", DEFECTS)
    r, p = t["repo"], t["product"]
    M.mdir(r, p).mkdir(parents=True, exist_ok=True)
    assert M._await_driver(r, p, 0, 0.6) is False                                                    # control: nothing claimed ownership
    M.jwrite(M.mdir(r, p) / "owner.json", {"pid": 999999, "proc_start": 1, "epoch": 3, "heartbeat_epoch": time.time()})   # claimed by a process that is gone
    assert M._await_driver(r, p, 2, 0.6) is True and M._await_driver(r, p, 3, 0.6) is False          # a NEW epoch is the fact; the same epoch is not


# ==== Codex review of b6df62d1: O3-R1 / O3-R2 / O3-R3 ===========================================================================================================
ONE = [("a-hem", "hem", "hem_stretch")]
STANDIN = r'''
import json, sys, time
from pathlib import Path
spec = Path(sys.argv[-2])
mode, before, after = MODE, BEFORE, AFTER
time.sleep(before)
if mode == "result":
    tid = json.loads(spec.read_text("utf-8"))["task_id"]
    tmp = spec.parent / "result.json.tmp"
    tmp.write_text(json.dumps({"task_id": tid, "status": "failed", "detail": "stand-in"}), "utf-8")
    tmp.replace(spec.parent / "result.json")
time.sleep(after)
'''


@pytest.fixture()
def standin(tmp_path, monkeypatch):
    """replaces the detached mission worker with a bounded stand-in process (sleep, optionally publish a result, sleep); the real launch still writes spec, deadline and ledger"""
    procs = []

    def install(mode="none", before=1.6, after=0.0):
        script = tmp_path / ("standin_%d.py" % len(procs))
        script.write_text(STANDIN.replace("MODE", repr(mode)).replace("BEFORE", repr(before)).replace("AFTER", repr(after)), "utf-8")

        def fake(args, cwd, stdout=None):
            p = subprocess.Popen([sys.executable, str(script), str(args[-2]), str(args[-1])])
            procs.append(p)
            for _ in range(50):
                if M.alive(M.ident(p.pid)):
                    break
                time.sleep(0.05)
            return p.pid
        monkeypatch.setattr(M, "detached", fake)
        return procs
    yield install
    for p in procs:
        if p.poll() is None:
            p.kill()
        p.wait(10)


def _intercept(calls):
    def no_launch(repo, b, task, cfg):
        calls.append({"task_id": task["task_id"], "key": task["_key"], "attempt_rev": task["_attempt_rev"]})
        return 0
    return no_launch


# ---- O3-R1: the hold comes from the durable deadline, not from a supervisor having watched --------------------------------------------------------------------
def test_r1_an_executor_that_outlived_its_deadline_and_ended_unobserved_is_held_not_retried(tmp_path, standin):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 1})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    procs = standin("none", before=1.6)
    M.cycle(r, p, a)                                                                                  # the real launch: spec, deadline, ledger; only the executor is a sleeper
    row = _led(t, "launched")[0]
    procs[0].wait(10)                                                                                 # no supervisor looks while it runs past its deadline and ends
    assert time.time() > row["deadline_epoch"] and not _led(t, "overdue")
    st = M.status(r, p)                                                                               # derived before any driver has recorded anything (the driver may be down)
    assert st["overdue_unreconciled"] == {row["key"]: row["task_id"]}
    calls = []
    for _ in range(3):
        res = M.cycle(r, p, a, launcher=_intercept(calls))
    assert calls == []                                                                                # the unresolved outcome is not retried
    lost = _led(t, "worker_lost")
    assert len(lost) == 1 and lost[0]["unknown_outcome"] is True and lost[0]["after_overdue"] is False and not _led(t, "overdue")
    assert res["state"] == "LEAD_DECISION_NEEDED" and res["detail"]["overdue_unreconciled"] == {row["key"]: row["task_id"]}
    M.reconcile_overdue(r, p, row["task_id"], "Lead", "task folder holds only spec.json; nothing was written, nothing to undo")
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert [(c["key"], c["attempt_rev"]) for c in calls] == [(row["key"], 1)]                         # exactly one retry, as the next attempt (the loss spends the existing restart budget)


def test_r1_control_an_executor_lost_inside_its_deadline_is_an_ordinary_loss_and_is_retried(tmp_path, standin):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    procs = standin("none", before=0.4)
    M.cycle(r, p, a)
    row = _led(t, "launched")[0]
    procs[0].wait(10)
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert time.time() < row["deadline_epoch"]
    lost = _led(t, "worker_lost")
    assert len(lost) == 1 and not lost[0].get("unknown_outcome") and M.overdue_state(r, p)["unreconciled"] == {}
    assert [(c["key"], c["attempt_rev"]) for c in calls] == [(row["key"], 1)]


def test_r1_control_observed_overdue_then_ended_is_still_held(tmp_path, standin):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 1})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    procs = standin("none", before=2.5)
    M.cycle(r, p, a)
    row = _led(t, "launched")[0]
    time.sleep(max(0.0, row["deadline_epoch"] - time.time()) + 0.1)
    assert procs[0].poll() is None
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))                                                      # observed alive past its deadline
    procs[0].wait(10)
    M.cycle(r, p, a, launcher=_intercept(calls))
    lost = _led(t, "worker_lost")
    assert len(_led(t, "overdue")) == 1 and len(lost) == 1 and lost[0]["after_overdue"] is True and lost[0]["unknown_outcome"] is True and calls == []


def test_r1_a_result_published_after_the_deadline_is_a_late_result_even_if_nobody_saw_it_overdue(tmp_path, standin):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 1})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    procs = standin("result", before=1.6)
    M.cycle(r, p, a)
    row = _led(t, "launched")[0]
    procs[0].wait(10)
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert [x["task_id"] for x in _led(t, "late_result")] == [row["task_id"]] and [x["task_id"] for x in _led(t, "collected")] == [row["task_id"]]
    assert not _led(t, "worker_lost") and M.overdue_state(r, p)["unreconciled"] == {}                 # the outcome is known: there is nothing to hold


def _intent_only(t, sleepers, with_worker, deadline_in):
    """a launch the ledger only knows as an intent (the driver died before recording `launched`)"""
    r, p = t["repo"], t["product"]

    def launcher(repo, b, task, cfg):
        d = M.tdir(repo, b["product"], task["task_id"])
        d.mkdir(parents=True, exist_ok=True)
        M.jwrite(d / "spec.json", {"task_id": task["task_id"], "deadline_epoch": time.time() + deadline_in, "timeout_s": 1.0})
        M.ledger_append(repo, b["product"], "launch_intent", task_id=task["task_id"], key=task["_key"])
        if with_worker:
            w = sleepers(30)
            M.jwrite(d / "worker.json", M.ident(w.pid))
            w.kill()
            w.wait(10)
        return 0
    M.cycle(r, p, t["avatar_id"], launcher=launcher)
    return _led(t, "launch_intent")[0]


def test_r1_an_adopted_launch_whose_worker_started_and_is_gone_past_its_deadline_is_held(tmp_path, sleepers):
    t = toy.make(tmp_path, "toy-a", ONE)
    intent = _intent_only(t, sleepers, with_worker=True, deadline_in=-5.0)
    calls = []
    res = M.cycle(t["repo"], t["product"], t["avatar_id"], launcher=_intercept(calls))
    lost = _led(t, "worker_lost")
    assert len(lost) == 1 and lost[0]["unknown_outcome"] is True and calls == [] and res["detail"]["overdue_unreconciled"] == {intent["key"]: intent["task_id"]}
    M.reconcile_overdue(t["repo"], t["product"], intent["task_id"], "Lead", "worker.json only; the handler wrote nothing else")
    M.cycle(t["repo"], t["product"], t["avatar_id"], launcher=_intercept(calls))
    assert [c["attempt_rev"] for c in calls] == [1]


@pytest.mark.parametrize("with_worker,deadline_in", [(False, -5.0), (True, 600.0)])
def test_r1_control_an_adopted_launch_that_never_started_or_is_inside_its_deadline_is_an_ordinary_loss(tmp_path, sleepers, with_worker, deadline_in):
    t = toy.make(tmp_path, "toy-a", ONE)
    _intent_only(t, sleepers, with_worker=with_worker, deadline_in=deadline_in)
    calls = []
    M.cycle(t["repo"], t["product"], t["avatar_id"], launcher=_intercept(calls))
    lost = _led(t, "worker_lost")
    assert len(lost) == 1 and not lost[0].get("unknown_outcome") and [c["attempt_rev"] for c in calls] == [1]


def test_r1_a_ledger_row_written_before_this_fix_is_still_held_from_its_deadline(tmp_path, sleepers):
    t = toy.make(tmp_path, "toy-a", ONE)
    r, p = t["repo"], t["product"]
    w = sleepers(30)
    wid = M.ident(w.pid)
    w.kill()
    w.wait(10)
    M.ledger_append(r, p, "mission_started", avatar_id=t["avatar_id"])
    M.ledger_append(r, p, "launched", task_id="old-1", key="PREPARE_REPAIR|a-hem", worker=wid, deadline_epoch=time.time() - 30, timeout_s=1.0)
    M.ledger_append(r, p, "worker_lost", task_id="old-1", key="PREPARE_REPAIR|a-hem", worker=wid, status="lost")      # the old row: no flag at all
    assert M.overdue_state(r, p)["unreconciled"] == {"PREPARE_REPAIR|a-hem": "old-1"}
    with pytest.raises(ValueError):
        M.reconcile_overdue(r, p, "never-launched", "Lead", "a note that is long enough to count")
    M.reconcile_overdue(r, p, "old-1", "Lead", "looked at the task folder; nothing was written")
    assert M.overdue_state(r, p)["unreconciled"] == {}


def test_r1_a_result_published_between_the_two_looks_is_not_recorded_as_a_loss(tmp_path, standin, monkeypatch):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    procs = standin("none", before=0.3)
    M.cycle(r, p, a)
    row = _led(t, "launched")[0]
    procs[0].wait(10)
    real = M.alive

    def alive_then_result(rec):                                                                       # the executor publishes its result and exits between the result read and the liveness check
        if rec == row["worker"]:
            M.jwrite(M.tdir(r, p, row["task_id"]) / "result.json", {"task_id": row["task_id"], "status": "failed", "detail": "published late in the look"})
        return real(rec)
    monkeypatch.setattr(M, "alive", alive_then_result)
    b = M.binding(r, p, a)
    M.collect(r, b, M.ledger(r, p), M.config(r, p))
    assert not _led(t, "worker_lost")
    monkeypatch.setattr(M, "alive", real)
    M.collect(r, b, M.ledger(r, p), M.config(r, p))
    assert [x["task_id"] for x in _led(t, "collected")] == [row["task_id"]] and not _led(t, "worker_lost")


# ---- O3-R2: stop acknowledgment and dispatch are ordered on the mission's own lock --------------------------------------------------------------------------
@pytest.mark.parametrize("mode,expected", [("before_admission", 0), ("during_admission", 0), ("no_stop", 1)])
def test_r2_a_stop_arriving_during_admission_prevents_the_dispatch(tmp_path, monkeypatch, mode, expected):
    t = toy.make(tmp_path, "toy-a", ONE)
    r, p = t["repo"], t["product"]
    if mode == "before_admission":
        M.stop(r, p)
    original = M.launch_refusal

    def admission(cfg, led, task, avatar_id):
        out = original(cfg, led, task, avatar_id)
        if mode == "during_admission":
            M.stop(r, p)                                                                              # the real stop, after the admission decision was taken
        return out
    monkeypatch.setattr(M, "launch_refusal", admission)
    calls = []
    res = M.cycle(r, p, t["avatar_id"], launcher=_intercept(calls))
    assert len(calls) == expected and len(res["launched"]) == expected
    assert len(_led(t, "launch_withheld")) == (1 if mode == "during_admission" else 0)


@pytest.mark.parametrize("stop_arrives", [True, False])
def test_r2_a_stop_arriving_while_the_fence_is_being_acquired_prevents_the_dispatch(tmp_path, monkeypatch, stop_arrives):
    t = toy.make(tmp_path, "toy-a", ONE)
    r, p = t["repo"], t["product"]
    epoch = M.claim_owner(r, p, 60.0)
    real, n = M.owner_lock, {"n": 0}

    def slow_lock(repo, product, timeout=30.0):
        n["n"] += 1
        if stop_arrives and n["n"] == 2:                                                              # the 2nd acquisition is the launch fence (the 1st is collect): the request lands while it waits
            (M.mdir(repo, product) / "STOP").write_text(M.now(), "utf-8")
        return real(repo, product, timeout)
    monkeypatch.setattr(M, "owner_lock", slow_lock)
    calls = []
    res = M.cycle(r, p, t["avatar_id"], launcher=_intercept(calls), epoch=epoch)
    assert n["n"] >= 2 and len(calls) == (0 if stop_arrives else 1) and len(res["launched"]) == len(calls)


def test_r2_stop_does_not_return_while_a_dispatch_is_in_flight_and_nothing_is_dispatched_after_it(tmp_path):
    import threading
    t = toy.make(tmp_path, "toy-a", DEFECTS)                                                          # two ready tasks
    r, p = t["repo"], t["product"]
    entered, release, calls, done = threading.Event(), threading.Event(), [], {}

    def launcher(repo, b, task, cfg):
        calls.append((task["task_id"], (M.mdir(repo, b["product"]) / "STOP").exists()))
        entered.set()
        assert release.wait(30)
        return 0
    cyc = threading.Thread(target=lambda: done.setdefault("cycle", M.cycle(r, p, t["avatar_id"], launcher=launcher)))
    cyc.start()
    assert entered.wait(60)
    stopper = threading.Thread(target=lambda: done.setdefault("stop", (M.stop(r, p), time.time())))
    stopper.start()
    time.sleep(1.0)
    assert stopper.is_alive() and (M.mdir(r, p) / "STOP").exists()                                    # requested at once; acknowledged only after the dispatch in flight is through
    t_release = time.time()
    release.set()
    stopper.join(40)
    cyc.join(60)
    assert not stopper.is_alive() and not cyc.is_alive() and done["stop"][1] >= t_release
    assert len(calls) == 1 and calls[0][1] is False and len(done["cycle"]["launched"]) == 1           # the one dispatch began before the request; the second task is never dispatched
    assert _led(t, "stop_requested")[0]["dispatch_barrier"] == "passed"


def test_r2_a_stop_requested_from_inside_the_dispatch_section_returns_at_once(tmp_path):
    t = toy.make(tmp_path, "toy-a", DEFECTS)
    r, p = t["repo"], t["product"]
    calls = []

    def launcher(repo, b, task, cfg):
        calls.append(task["task_id"])
        t0 = time.time()
        M.stop(repo, b["product"])                                                                    # same thread already holds the mission lock: no self-wait
        assert time.time() - t0 < 5
        return 0
    M.cycle(r, p, t["avatar_id"], launcher=launcher)
    assert len(calls) == 1


# ---- O3-R3: a collected result does not make its executor process gone -------------------------------------------------------------------------------------------
def test_r3_a_collected_worker_that_is_still_alive_keeps_the_stop_unconfirmed(tmp_path, sleepers):
    t = toy.make(tmp_path, "toy-a", ONE)
    r, p = t["repo"], t["product"]
    worker = sleepers()
    M.ledger_append(r, p, "mission_started", avatar_id=t["avatar_id"])
    M.ledger_append(r, p, "launched", task_id="task-1", key="PREPARE_REPAIR|a-hem", worker=M.ident(worker.pid))
    M.ledger_append(r, p, "mission_state", state="STOPPED")
    M.stop(r, p)
    assert M.status(r, p)["state"] == "STOPPING"
    M.ledger_append(r, p, "collected", task_id="task-1", key="PREPARE_REPAIR|a-hem", status="done")
    st = M.status(r, p)
    assert st["state"] == "STOPPING" and not st["stop_confirmed"] and st["workers_alive"] == ["task-1"] and st["collected_workers_alive"] == ["task-1"]
    assert M.live_workers(r, p) == ["task-1"]
    worker.kill()
    worker.wait(10)
    st = M.status(r, p)
    assert st["state"] == "STOPPED" and st["stop_confirmed"] and st["workers_alive"] == [] and st["collected_workers_alive"] == []


def test_r3_control_a_reused_pid_is_not_the_collected_worker(tmp_path, sleepers):
    t = toy.make(tmp_path, "toy-a", ONE)
    r, p = t["repo"], t["product"]
    other = sleepers()                                                                                # a live process that has the recorded pid but not the recorded creation time
    M.ledger_append(r, p, "mission_started", avatar_id=t["avatar_id"])
    for tid, st_ in (("task-1", "done"), ("task-2", None)):
        M.ledger_append(r, p, "launched", task_id=tid, key="K|%s" % tid, worker={"pid": other.pid, "proc_start": M.ident(other.pid)["proc_start"] - 12345})
        if st_:
            M.ledger_append(r, p, "collected", task_id=tid, key="K|%s" % tid, status=st_)
    M.ledger_append(r, p, "mission_state", state="STOPPED")
    M.stop(r, p)
    st = M.status(r, p)
    assert other.poll() is None and st["state"] == "STOPPED" and st["workers_alive"] == []


def test_r3_a_real_worker_that_published_its_result_and_is_still_exiting_is_collected_and_still_counted(tmp_path, standin):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    procs = standin("result", before=0.2, after=4.0)
    M.cycle(r, p, a)
    row = _led(t, "launched")[0]
    assert _wait(lambda: (M.tdir(r, p, row["task_id"]) / "result.json").is_file(), 20, 0.1)
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert [x["task_id"] for x in _led(t, "collected")] == [row["task_id"]] and procs[0].poll() is None      # collected while the process is still there
    st = M.stop(r, p)
    assert st["state"] == "STOPPING" and st["workers_alive"] == [row["task_id"]] and not st["stop_confirmed"]
    procs[0].wait(15)                                                                                 # it ends by itself; nothing ended it
    st = M.status(r, p)
    assert st["state"] == "STOPPED" and st["stop_confirmed"] and st["workers_alive"] == []


# ---- O3-R4: a result that arrives during a collection look is consumed before the SAME cycle can dispatch that task id again -------------------------------------
def _launched_then_ended(t, standin, mode="none", before=0.3, cfg_wait=True):
    """one real cycle (real launch: spec, deadline, ledger) whose executor is a bounded stand-in; returns (launched row, result path, processes)"""
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    procs = standin(mode, before=before)
    M.cycle(r, p, a)
    row = _led(t, "launched")[0]
    if cfg_wait:
        procs[0].wait(10)
    return row, M.tdir(r, p, row["task_id"]) / "result.json", procs


def _arrival(monkeypatch, ordering, row, path, payload):
    """publish `payload` at the chosen point INSIDE the collection look; returns the list that records the publication"""
    published = []
    real_alive, real_read = M.alive, M.read_result

    def publish():
        if not published:
            M.jwrite(path, payload)
            published.append(True)

    if ordering == "during_liveness":                                                                # Codex's ordering: published while the liveness check runs

        def alive(rec):
            if rec == row["worker"]:
                publish()
            return real_alive(rec)
        monkeypatch.setattr(M, "alive", alive)
    else:                                                                                             # published right after the result file was read as absent

        def read_result(q):
            out = real_read(q)
            if Path(q) == path and out[0] == "absent":
                publish()
            return out
        monkeypatch.setattr(M, "read_result", read_result)
    return published


def _r4_assert_one_collection_then_next_revision(t, row, calls):
    assert {"task_id": row["task_id"], "attempt_rev": 0} not in [{k: c[k] for k in ("task_id", "attempt_rev")} for c in calls], "the original task id / revision was dispatched again"
    assert all(c["task_id"] != row["task_id"] for c in calls)
    assert [x["task_id"] for x in _led(t, "collected")] == [row["task_id"]]
    assert not _led(t, "worker_lost")


@pytest.mark.parametrize("ordering", ["during_liveness", "after_result_read"])
def test_r4_full_cycle_a_result_arriving_during_the_look_is_collected_once_and_never_redispatched(tmp_path, standin, monkeypatch, ordering):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    row, path, _ = _launched_then_ended(t, standin)
    assert row["attempt_rev"] == 0
    published = _arrival(monkeypatch, ordering, row, path, {"task_id": row["task_id"], "status": "failed", "detail": "arrived during the look"})
    calls = []
    res = M.cycle(r, p, a, launcher=_intercept(calls))                                                # the FULL cycle: collect, status, plan, frontier, dispatch
    assert published and path.is_file()
    _r4_assert_one_collection_then_next_revision(t, row, calls)
    assert (row["task_id"], "failed") in res["collected"]
    # the failed result was processed first, so the retry is legitimate: the NEXT revision, a different task id, once
    assert [c["attempt_rev"] for c in calls] == [1] and calls[0]["key"] == row["key"]
    more = []
    M.cycle(r, p, a, launcher=_intercept(more))                                                       # a further cycle does not collect it a second time and never returns to revision 0
    _r4_assert_one_collection_then_next_revision(t, row, calls + more)
    assert all(c["attempt_rev"] == 1 for c in more)


def test_r4_control_a_result_present_before_the_cycle_is_collected_once_and_retried_at_the_next_revision(tmp_path, standin):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    row, path, _ = _launched_then_ended(t, standin)
    M.jwrite(path, {"task_id": row["task_id"], "status": "failed", "detail": "already there"})
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    _r4_assert_one_collection_then_next_revision(t, row, calls)
    assert [c["attempt_rev"] for c in calls] == [1]


def test_r4_full_cycle_a_real_executor_publishing_and_exiting_during_the_liveness_look(tmp_path, standin, monkeypatch):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    row, path, procs = _launched_then_ended(t, standin, mode="result", before=1.5, cfg_wait=False)
    assert not path.is_file() and M.alive(row["worker"])                                              # still running, nothing published, when the cycle starts
    real = M.alive
    waited = []

    def slow_alive(rec):                                                                              # the liveness look takes long enough for the real executor to publish and exit by itself
        if rec == row["worker"] and not waited:
            procs[0].wait(15)
            waited.append(True)
        return real(rec)
    monkeypatch.setattr(M, "alive", slow_alive)
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert waited and path.is_file()
    _r4_assert_one_collection_then_next_revision(t, row, calls)
    assert [c["attempt_rev"] for c in calls] == [1]


def test_r4_the_retry_after_an_arriving_result_respects_the_restart_budget(tmp_path, standin, monkeypatch):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60, "max_worker_restarts": 0})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    row, path, procs = _launched_then_ended(t, standin, before=1.5, cfg_wait=False)
    assert M.cycle(r, p, a, launcher=_intercept([]))["state"] == "WORKING"                            # an ordinary look while it runs (this is where the defect's attempt window opens)
    procs[0].wait(10)
    _arrival(monkeypatch, "during_liveness", row, path, {"task_id": row["task_id"], "status": "failed", "detail": "arrived during the look"})
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert calls == [], "no restart is left in the budget: nothing may be dispatched, neither the old revision nor a new one"
    assert [x["task_id"] for x in _led(t, "collected")] == [row["task_id"]] and not _led(t, "worker_lost")


def test_r4_a_published_result_that_collection_missed_holds_its_task_id_until_it_is_collected(tmp_path, standin, monkeypatch):
    """the durable hold, independent of WHY a collection pass missed the result: a launched task id with no processed outcome is never dispatched again"""
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    row, path, _ = _launched_then_ended(t, standin)
    M.jwrite(path, {"task_id": row["task_id"], "status": "failed", "detail": "published, not collected"})
    real_collect = M.collect
    monkeypatch.setattr(M, "collect", lambda *a_, **k: [])                                            # a collection pass that processes nothing
    calls = []
    for _ in range(2):
        res = M.cycle(r, p, a, launcher=_intercept(calls))
        assert calls == [] and res["state"] == "WORKING"
    held = _led(t, "collection_pending")
    assert [(x["task_id"], x["attempt_rev"]) for x in held] == [(row["task_id"], 0)], "held once, recorded once"
    assert not _led(t, "collected") and not _led(t, "worker_lost")
    monkeypatch.setattr(M, "collect", real_collect)
    M.cycle(r, p, a, launcher=_intercept(calls))
    _r4_assert_one_collection_then_next_revision(t, row, calls)
    assert [c["attempt_rev"] for c in calls] == [1]


def test_r4_a_malformed_result_of_an_ended_executor_is_one_failed_collection_not_a_loss_or_a_redispatch(tmp_path, standin):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    row, path, _ = _launched_then_ended(t, standin)
    path.write_text("{ not json", "utf-8")
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    M.cycle(r, p, a, launcher=_intercept(calls))
    _r4_assert_one_collection_then_next_revision(t, row, calls)
    assert _led(t, "collected")[0]["status"] == "failed" and _led(t, "collected")[0]["malformed"] and "malformed" in _led(t, "collected")[0]["detail"]
    assert not _led(t, "result_unreadable")                                                           # the bytes were read: that is a payload fact, not a read error (O3-R5)
    assert {c["attempt_rev"] for c in calls} == {1}


def test_r4_control_an_executor_gone_without_any_result_inside_its_deadline_is_still_one_ordinary_loss(tmp_path, standin):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    row, path, _ = _launched_then_ended(t, standin)
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert [x["task_id"] for x in _led(t, "worker_lost")] == [row["task_id"]] and not _led(t, "collected") and not _led(t, "collection_pending")
    assert [c["attempt_rev"] for c in calls] == [1] and calls[0]["task_id"] != row["task_id"]


# ---- O3-R5: a result that cannot be READ is not an outcome; it stays pending and recoverable until it is read or explicitly reconciled ---------------------------
import hashlib                                                         # noqa: E402
import os                                                              # noqa: E402

windows_only = pytest.mark.skipif(os.name != "nt", reason="uses a real Windows sharing lock")


@pytest.fixture()
def share_lock():
    """a REAL Windows sharing lock (CreateFileW, share mode 0) on one temporary toy file: every other open fails until it is released; nothing is mocked"""
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    held = []

    def lock(path):
        h = k32.CreateFileW(str(path), 0x80000000, 0, None, 3, 0x80, None)                           # GENERIC_READ, no sharing, OPEN_EXISTING
        if h == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        held.append(h)
        with pytest.raises(OSError):
            Path(path).read_bytes()                                                                   # the lock is real: an ordinary read fails
        assert Path(path).is_file()

        def release():
            if h in held:
                held.remove(h)
                assert k32.CloseHandle(h)
        return release
    yield lock
    for h in list(held):
        k32.CloseHandle(h)


def _r5_task(tmp_path, standin, status, cfg=None):
    """a real launch whose stand-in executor has ended, and a VALID published result: `done` with the toy's two real closure events, or a readable `failed`"""
    from tests.fixtures.finish_mission import handlers
    t = toy.make(tmp_path, "toy-a", ONE, cfg=dict({"task_timeout": 60}, **(cfg or {})))
    r, p = t["repo"], t["product"]
    row, path, _ = _launched_then_ended(t, standin)
    if status == "done":
        payload = handlers.repair({"repo": r, "spec": M.jread(path.parent / "spec.json"), "config": M.config(r, p)})
        assert payload["status"] == "done" and len(payload["events"]) == 2
    else:
        payload = {"status": "failed", "detail": "a readable failure"}
    payload["task_id"] = row["task_id"]
    M.jwrite(path, payload)
    return t, row, path, hashlib.sha256(path.read_bytes()).hexdigest()


def _r5_assert_held(t, row, calls):
    assert calls == [], "nothing may be dispatched while the result is unread"
    assert not _led(t, "collected") and not _led(t, "worker_lost")
    rows = _led(t, "result_unreadable")
    assert [x["task_id"] for x in rows] == [row["task_id"]] and rows[0]["executor_gone"] and "PermissionError" in rows[0]["error"]
    assert list(M.status(t["repo"], t["product"])["results_unreadable"]) == [row["task_id"]]


@windows_only
def test_r5_full_cycle_a_locked_successful_result_is_held_then_applied_exactly_once_after_release(tmp_path, standin, share_lock):
    t, row, path, sha = _r5_task(tmp_path, standin, "done")
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    release = share_lock(path)                                                                        # held across whole cycles: far beyond the reader's own bounded wait
    calls = []
    for _ in range(2):
        res = M.cycle(r, p, a, launcher=_intercept(calls))
        assert res["state"] == "WORKING" and list(res["detail"]["result_unreadable"]) == [row["task_id"]]
        _r5_assert_held(t, row, calls)
    release()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha                                       # the result was never touched
    res = M.cycle(r, p, a, launcher=_intercept(calls))
    done = _led(t, "collected")
    assert [(x["task_id"], x["status"]) for x in done] == [(row["task_id"], "done")] and len(done[0]["event_ids"]) == 2
    assert res["state"] == "COMPLETE" and calls == [] and not _led(t, "worker_lost")
    assert len(_led(t, "result_read_after_unreadable")) == 1 and M.status(r, p)["results_unreadable"] == {}
    M.cycle(r, p, a, launcher=_intercept(calls))                                                      # nothing is applied a second time, nothing successful is retried
    assert len(_led(t, "collected")) == 1 and calls == []


@windows_only
def test_r5_control_the_same_successful_result_without_a_lock_is_collected_at_once(tmp_path, standin):
    t, row, path, _ = _r5_task(tmp_path, standin, "done")
    calls = []
    res = M.cycle(t["repo"], t["product"], t["avatar_id"], launcher=_intercept(calls))
    done = _led(t, "collected")
    assert res["state"] == "COMPLETE" and calls == [] and [(x["task_id"], x["status"]) for x in done] == [(row["task_id"], "done")] and len(done[0]["event_ids"]) == 2
    assert not _led(t, "result_unreadable")


@windows_only
def test_r5_full_cycle_a_locked_failed_result_is_held_then_retried_once_at_the_next_revision(tmp_path, standin, share_lock):
    t, row, path, _ = _r5_task(tmp_path, standin, "failed")
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    release = share_lock(path)
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    _r5_assert_held(t, row, calls)
    release()
    M.cycle(r, p, a, launcher=_intercept(calls))
    _r4_assert_one_collection_then_next_revision(t, row, calls)                                       # the readable failure is accounted once, then the retry is revision 1
    assert _led(t, "collected")[0]["status"] == "failed" and [c["attempt_rev"] for c in calls] == [1]


@windows_only
def test_r5_a_lasting_read_error_stays_bounded_and_visible_and_only_an_explicit_reconciliation_closes_it(tmp_path, standin, share_lock):
    t, row, path, _ = _r5_task(tmp_path, standin, "done")
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    release = share_lock(path)
    calls = []
    for _ in range(4):
        began = time.time()
        M.collect(r, M.binding(r, p, a), M.ledger(r, p), M.config(r, p))
        assert time.time() - began < 5, "one look waits a bounded time for the read"
        M.cycle(r, p, a, launcher=_intercept(calls))
    _r5_assert_held(t, row, calls)                                                                    # one ledger row however many looks; no failure, no loss, no retry
    since = M.status(r, p)["results_unreadable"][row["task_id"]]
    assert since["since"] and since["key"] == row["key"]
    with pytest.raises(ValueError):
        M.reconcile_unreadable_result(r, p, row["task_id"], "Lead", "too short")
    M.reconcile_unreadable_result(r, p, row["task_id"], "Lead", "the toy result file stayed locked for the whole test; closed deliberately")
    closed = _led(t, "collected")
    assert [(x["task_id"], x["status"]) for x in closed] == [(row["task_id"], "failed")] and closed[0]["reconciled_unreadable"]
    assert len(_led(t, "result_unreadable_reconciled")) == 1
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert [c["attempt_rev"] for c in calls] == [1] and calls[0]["task_id"] != row["task_id"]          # only now, and as the next revision
    release()
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert len(_led(t, "collected")) == 1                                                             # the explicit close stands; the original is not collected a second time


@windows_only
def test_r5_reconciliation_is_refused_for_a_result_that_is_readable_or_absent(tmp_path, standin):
    t, row, path, _ = _r5_task(tmp_path, standin, "done")
    r, p = t["repo"], t["product"]
    with pytest.raises(ValueError, match="not unreadable"):
        M.reconcile_unreadable_result(r, p, row["task_id"], "Lead", "a long enough note about what was found here")
    path.unlink()
    with pytest.raises(ValueError, match="absent"):
        M.reconcile_unreadable_result(r, p, row["task_id"], "Lead", "a long enough note about what was found here")
    assert not _led(t, "collected")


@windows_only
def test_r5_a_stop_while_the_result_is_locked_still_dispatches_nothing_after_release(tmp_path, standin, share_lock):
    t, row, path, _ = _r5_task(tmp_path, standin, "failed")
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    release = share_lock(path)
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    M.stop(r, p)
    release()
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert [(x["task_id"], x["status"]) for x in _led(t, "collected")] == [(row["task_id"], "failed")]   # the result is still accounted, once
    assert calls == [] and not _led(t, "worker_lost")                                                 # and the stop still withholds the retry


@windows_only
def test_r5_the_retry_after_a_released_failed_result_respects_the_restart_budget(tmp_path, standin, share_lock):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60, "max_worker_restarts": 0})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    row, path, procs = _launched_then_ended(t, standin, before=1.5, cfg_wait=False)
    assert M.cycle(r, p, a, launcher=_intercept([]))["state"] == "WORKING"                            # the defect's attempt window opens at an ordinary look
    procs[0].wait(10)
    M.jwrite(path, {"task_id": row["task_id"], "status": "failed", "detail": "a readable failure"})
    release = share_lock(path)
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    _r5_assert_held(t, row, calls)
    release()
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert calls == [] and [x["status"] for x in _led(t, "collected")] == ["failed"]


def test_r5_read_result_keeps_absent_unreadable_malformed_and_ok_apart(tmp_path, monkeypatch):
    f = tmp_path / "result.json"
    assert M.read_result(f) == ("absent", None)
    f.write_text("{ not json", "utf-8")
    assert M.read_result(f)[0] == "malformed"
    f.write_text("[1, 2]", "utf-8")
    assert M.read_result(f)[0] == "malformed"
    f.write_bytes(b"\xff\xfe\xff")
    assert M.read_result(f)[0] == "malformed"
    f.write_text('{"status": "done"}', "utf-8")
    assert M.read_result(f) == ("ok", {"status": "done"})

    def refuse(self):
        raise PermissionError(13, "denied")
    monkeypatch.setattr(Path, "read_bytes", refuse)
    kind, why = M.read_result(f)
    assert kind == "unreadable" and "PermissionError" in why


# ---- O3-R5b: explicit reconciliation and normal collection decide a task's terminal outcome inside the same section; exactly one of them writes it --------------
import threading                                                       # noqa: E402

NOTE = "the temporary toy result remained unreadable at the last observation"


def _in_thread(fn):
    """run fn in a bounded daemon thread; returns (thread, out) where out gets `returned` or `error`"""
    out = {}

    def run():
        try:
            out["returned"] = fn()
        except Exception as exc:                                                                      # noqa: BLE001
            out["error"] = exc
    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th, out


def _terminal(t, row):
    return [x for x in _led(t, "collected") if x["task_id"] == row["task_id"]]


@windows_only
@pytest.mark.parametrize("fenced", [True, False])
def test_r5b_an_eligible_reconciliation_in_progress_wins_and_collection_adds_no_second_outcome(tmp_path, standin, share_lock, monkeypatch, fenced):
    """Codex's interleaving: reconciliation has found the task eligible and is at its first write when the file becomes readable and the driver's cycle runs"""
    t, row, path, _ = _r5_task(tmp_path, standin, "done")
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    epoch = M.claim_owner(r, p, 30) if fenced else None
    release = share_lock(path)
    calls = []
    assert M.cycle(r, p, a, launcher=_intercept(calls), epoch=epoch)["state"] == "WORKING" and calls == []
    ready, resume, seen = threading.Event(), threading.Event(), {}
    real_append = M.ledger_append

    def paused_append(repo, product, event, **kw):
        if event == "result_unreadable_reconciled":
            seen["lock_held"] = M._holds_owner_lock(repo, product)
            ready.set()
            assert resume.wait(20)
        return real_append(repo, product, event, **kw)
    monkeypatch.setattr(M, "ledger_append", paused_append)
    rec, rec_out = _in_thread(lambda: M.reconcile_unreadable_result(r, p, row["task_id"], "toy Lead", NOTE))
    assert ready.wait(10)
    release()                                                                                         # the result is readable now; the driver looks
    cyc, cyc_out = _in_thread(lambda: M.cycle(r, p, a, launcher=_intercept(calls), epoch=epoch))
    cyc.join(1.5)
    waited = cyc.is_alive()                                                                           # with the section shared, collection waits for the reconciliation to finish
    resume.set()
    rec.join(20)
    cyc.join(40)
    assert not rec.is_alive() and not cyc.is_alive() and "error" not in cyc_out, cyc_out
    rows = _terminal(t, row)
    assert [(x["status"], bool(x.get("reconciled_unreadable"))) for x in rows] == [("failed", True)], "exactly one terminal outcome: the reconciliation that was eligible when it looked"
    assert seen["lock_held"] and waited and rec_out["returned"]["status"] == "failed"
    assert len(_led(t, "result_unreadable_reconciled")) == 1 and not _led(t, "worker_lost")
    M.cycle(r, p, a, launcher=_intercept(calls), epoch=epoch)
    assert len(_terminal(t, row)) == 1 and all(c["attempt_rev"] == 1 and c["task_id"] != row["task_id"] for c in calls)


@windows_only
@pytest.mark.parametrize("fenced", [True, False])
def test_r5b_collection_in_progress_wins_and_the_reconciliation_refuses_without_a_failure_row(tmp_path, standin, share_lock, monkeypatch, fenced):
    """normal collection has read the successful result and is applying it when a reconciliation is issued against a file that is unreadable again at that moment"""
    t, row, path, _ = _r5_task(tmp_path, standin, "done")
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    epoch = M.claim_owner(r, p, 30) if fenced else None
    in_apply, resume, seen = threading.Event(), threading.Event(), {}
    real_apply = M.apply_result

    def paused_apply(repo, b, task, result):
        seen["lock_held"] = M._holds_owner_lock(repo, b["product"])
        in_apply.set()
        assert resume.wait(20)
        return real_apply(repo, b, task, result)
    monkeypatch.setattr(M, "apply_result", paused_apply)
    calls = []
    cyc, cyc_out = _in_thread(lambda: M.cycle(r, p, a, launcher=_intercept(calls), epoch=epoch))
    assert in_apply.wait(20)
    release = share_lock(path)                                                                        # at this instant: no terminal row yet, executor gone, file unreadable
    rec, rec_out = _in_thread(lambda: M.reconcile_unreadable_result(r, p, row["task_id"], "toy Lead", NOTE))
    rec.join(1.5)
    resume.set()
    cyc.join(40)
    rec.join(40)
    release()
    assert not rec.is_alive() and not cyc.is_alive() and "error" not in cyc_out, cyc_out
    rows = _terminal(t, row)
    assert [x["status"] for x in rows] == ["done"] and len(rows[0]["event_ids"]) == 2, "the success and its events stay recorded once"
    assert isinstance(rec_out.get("error"), ValueError) and "already has a recorded outcome" in str(rec_out["error"])
    assert not _led(t, "result_unreadable_reconciled") and seen["lock_held"]
    assert cyc_out["returned"]["state"] == "COMPLETE" and calls == []


@windows_only
def test_r5b_two_concurrent_reconciliations_finalize_one_task_once(tmp_path, standin, share_lock, monkeypatch):
    t, row, path, _ = _r5_task(tmp_path, standin, "failed")
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    release = share_lock(path)
    calls = []
    M.cycle(r, p, a, launcher=_intercept(calls))
    real_append = M.ledger_append

    def slow_append(repo, product, event, **kw):
        if event == "result_unreadable_reconciled":
            time.sleep(0.5)                                                                           # both callers have looked before either has written, unless the look is inside the section
        return real_append(repo, product, event, **kw)
    monkeypatch.setattr(M, "ledger_append", slow_append)
    go = threading.Barrier(2)

    def one(who):
        go.wait(10)
        return M.reconcile_unreadable_result(r, p, row["task_id"], who, NOTE)
    th1, o1 = _in_thread(lambda: one("Lead one"))
    th2, o2 = _in_thread(lambda: one("Lead two"))
    th1.join(40)
    th2.join(40)
    assert not th1.is_alive() and not th2.is_alive()
    assert sorted("returned" if "returned" in o else type(o["error"]).__name__ for o in (o1, o2)) == ["ValueError", "returned"]
    assert [x["status"] for x in _terminal(t, row)] == ["failed"] and len(_led(t, "result_unreadable_reconciled")) == 1
    M.stop(r, p)                                                                                      # stop fencing is unchanged: the released result is not collected twice and nothing is retried
    release()
    M.cycle(r, p, a, launcher=_intercept(calls))
    assert len(_terminal(t, row)) == 1 and calls == []


def test_r5b_every_collection_runs_inside_the_missions_owner_lock(tmp_path, standin, monkeypatch):
    t = toy.make(tmp_path, "toy-a", ONE, cfg={"task_timeout": 60})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    row, path, _ = _launched_then_ended(t, standin)
    M.jwrite(path, {"task_id": row["task_id"], "status": "failed", "detail": "a readable failure"})
    held = []
    real_apply = M.apply_result

    def watching(repo, b, task, result):
        held.append(M._holds_owner_lock(repo, b["product"]))
        return real_apply(repo, b, task, result)
    monkeypatch.setattr(M, "apply_result", watching)
    M.collect(r, M.binding(r, p, a), [], M.config(r, p))                                              # a direct, unfenced caller (and a stale ledger argument: it is read again inside)
    assert held == [True] and [x["status"] for x in _terminal(t, row)] == ["failed"]
    assert not M._holds_owner_lock(r, p) and not (M.mdir(r, p) / "owner.lock").exists()
