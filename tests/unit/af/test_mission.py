"""The finish mission on cheap toy avatars (no Blender, no Unity): one start, scripted trouble (a failed repair, a missing handler, a weakened-criterion shortcut, a resource wait, killed worker/driver/watchdog),
and the mission must recover and finish with no second command, no duplicate work and no weakened acceptance.  Real child processes are killed; nothing is mocked except the avatar itself."""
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
from factory.avatar import blender_lock as BL, defect_inventory as DI, finish as FIN  # noqa: E402

AVATARS = {"toy-a": [("a-hem", "hem", "hem_stretch"), ("a-face", "face", "face_specks")], "toy-b": [("b-sleeve", "sleeve", "sleeve_clip"), ("b-eyes", "eyes", "eye_gap"), ("b-tail", "tail", "tail_fold")]}
ALL_ACTIONS = ("PREPARE_REPAIR", "REASSESS_REPAIR", "VERIFY_REPAIR", "VERIFY_EXISTING_EVIDENCE")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("AF_MISSION_NO_HOST_PROBE", "1")


def _kill(pid):
    subprocess.run(["taskkill", "/PID", str(int(pid)), "/F", "/T"], capture_output=True)


def _run_cycles(t, until=("COMPLETE",), timeout=120, every=0.4):
    end = time.time() + timeout
    res = None
    while time.time() < end:
        res = M.cycle(t["repo"], t["product"], t["avatar_id"])
        if res["state"] in until:
            return res
        time.sleep(every)
    raise AssertionError("mission did not reach %s: last %s" % (until, res and res["state"]))


def _launched(t):
    return [r for r in M.ledger(t["repo"], t["product"]) if r["event"] == "launched"]


def _status(t):
    ps = FIN.finish_status(t["repo"], t["product"], t["sha"], tag="t1")
    return ps["state"], [d["defect_id"] for d in ps["technical_open"]]


@pytest.mark.parametrize("name", sorted(AVATARS))
def test_failed_repair_missing_handler_and_weakened_shortcut_still_finish_honestly(tmp_path, name):
    first = AVATARS[name][0][0]
    script = {d[0]: ["ok"] for d in AVATARS[name]}
    script[first] = ["fail", "missing", "weaken", "ok"]
    t = toy.make(tmp_path, name, AVATARS[name], script=script)
    res = _run_cycles(t, timeout=240)
    assert res["state"] == "COMPLETE" and _status(t)[0] == FIN.COMPLETE
    led = M.ledger(t["repo"], t["product"])
    kinds = Counter(r["event"] for r in led)
    assert kinds["engineering_requested"] == 1 and kinds["engineering_done"] == 1
    st = json.loads((t["repo"] / "fixture-state.json").read_text(encoding="utf-8"))
    assert st[first] == 4
    ids = [r["task_id"] for r in _launched(t)]
    assert len(ids) == len(set(ids)), "a task was launched twice"
    row = next(d for d in DI.inventory(t["repo"], t["product"], t["lineage"], t["sha"])["defects"] if d["defect_id"] == first)
    assert row["closure_criterion"]["value"] == 1.0 and any("amendment rejected" in x for x in row["ignored"])


def test_the_weakened_shortcut_alone_never_completes(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"][:1], script={"a-hem": ["weaken"]}, cfg={"max_worker_restarts": 2})
    for _ in range(4):
        M.cycle(t["repo"], t["product"], t["avatar_id"])
        time.sleep(1.5)
    assert _status(t)[0] != FIN.COMPLETE and _status(t)[1] == ["a-hem"]


def test_a_resource_wait_is_waiting_not_stopped_and_work_resumes_when_the_host_lock_frees(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"][:1], resources={a: "blender" for a in ALL_ACTIONS})
    holder = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        BL.register(holder.pid, "someone else's Blender", ["blender"], repo_root=t["repo"])
        for _ in range(3):
            res = M.cycle(t["repo"], t["product"], t["avatar_id"])
            assert res["state"] == "WAITING_RESOURCE" and not res.get("launched")
            time.sleep(0.3)
        assert not _launched(t)
    finally:
        _kill(holder.pid)
    res = _run_cycles(t, timeout=90)
    assert res["state"] == "COMPLETE"


def test_a_killed_worker_is_recovered_by_the_driver_without_duplicates(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"][:1], cfg={"fixture_sleep": 8})
    M.cycle(t["repo"], t["product"], t["avatar_id"])
    w = _launched(t)[0]["worker"]
    time.sleep(1.5)
    _kill(w["pid"])
    time.sleep(0.5)
    res = _run_cycles(t, timeout=150, every=0.5)
    led = M.ledger(t["repo"], t["product"])
    assert res["state"] == "COMPLETE" and any(r["event"] == "worker_lost" for r in led)
    ids = [r["task_id"] for r in _launched(t)]
    assert len(ids) == len(set(ids)) and len(ids) == 2


def test_worker_restarts_are_bounded_and_exhaustion_is_a_lead_decision_not_completion(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"][:1], cfg={"fixture_sleep": 30, "max_worker_restarts": 1})
    state = None
    for _ in range(8):
        res = M.cycle(t["repo"], t["product"], t["avatar_id"])
        state = res["state"]
        if state == "LEAD_DECISION_NEEDED":
            break
        time.sleep(1.5)
        for r in _launched(t):
            _kill(r["worker"]["pid"])
        time.sleep(0.5)
    assert state == "LEAD_DECISION_NEEDED" and _status(t)[0] != FIN.COMPLETE


def test_host_shutdown_is_a_distinct_state_never_completion(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"][:1])
    M.ledger_append(t["repo"], t["product"], "mission_started", avatar_id=t["avatar_id"])
    M.ledger_append(t["repo"], t["product"], "mission_state", state="WORKING")
    for name in ("owner", "watchdog"):
        M.jwrite(M.mdir(t["repo"], t["product"]) / ("%s.json" % name), {"pid": 999999, "proc_start": 123, "heartbeat_epoch": time.time()})
    assert M.status(t["repo"], t["product"])["state"] == "INTERRUPTED_HOST"


def test_start_once_then_the_driver_and_the_watchdog_are_killed_and_recover_by_themselves(tmp_path):
    name = "toy-a"
    first, second = AVATARS[name][0][0], AVATARS[name][1][0]
    t = toy.make(tmp_path, name, AVATARS[name], script={first: ["fail", "ok"], second: ["ok"]}, cfg={"fixture_sleep": 2.5})
    out = M.start(t["repo"], t["product"], t["avatar_id"])
    assert "watchdog" in out["started"]
    deadline = time.time() + 60
    while time.time() < deadline and not (M.mdir(t["repo"], t["product"]) / "owner.json").is_file():
        time.sleep(0.3)
    own = M.jread(M.mdir(t["repo"], t["product"]) / "owner.json")
    assert own and M.alive(own)
    _kill(own["pid"])
    deadline = time.time() + 90
    while time.time() < deadline and not any(r["event"] == "peer_restarted" and r["peer"] == "owner" for r in M.ledger(t["repo"], t["product"])):
        time.sleep(0.4)
    assert any(r["event"] == "peer_restarted" and r["peer"] == "owner" for r in M.ledger(t["repo"], t["product"]))
    time.sleep(2.0)
    wd = M.jread(M.mdir(t["repo"], t["product"]) / "watchdog.json")
    _kill(wd["pid"])
    deadline = time.time() + 150
    while time.time() < deadline and M.status(t["repo"], t["product"])["state"] != "COMPLETE":
        time.sleep(0.5)
    st = M.status(t["repo"], t["product"])
    led = M.ledger(t["repo"], t["product"])
    assert st["state"] == "COMPLETE", st
    assert any(r["event"] == "peer_restarted" and r["peer"] == "watchdog" for r in led)
    ids = [r["task_id"] for r in led if r["event"] == "launched"]
    assert len(ids) == len(set(ids))
    state = json.loads((t["repo"] / "fixture-state.json").read_text(encoding="utf-8"))
    assert state[first] == 2 and _status(t)[0] == FIN.COMPLETE


@pytest.mark.parametrize("name", sorted(AVATARS))
def test_no_completion_with_missing_coverage_and_an_inspection_finding_is_repaired_then_reinspected(tmp_path, name):
    d0 = AVATARS[name][0]
    obligations = [{"item": d0[1], "kind": "appearance", "views": ["front", "side"]}, {"item": d0[1], "kind": "deformation"}]
    oid = "%s|appearance" % d0[1]
    script = {d[0]: ["ok"] for d in AVATARS[name]}
    script["inspect-" + oid] = ["defect", "clean"]                         # the first inspection finds a visible defect, the later one is clean
    t = toy.make(tmp_path, name, AVATARS[name], script=script, obligations=obligations)
    # before anything runs the recorded defects alone would be 'closed' soon: coverage is what keeps the mission honest
    st0 = FIN.finish_status(t["repo"], t["product"], t["sha"], tag="t1")
    assert st0["state"] == FIN.NOT_COMPLETE and len(st0["coverage"]["unverified"]) == 2
    res = _run_cycles(t, timeout=300)
    assert res["state"] == "COMPLETE"
    stf = FIN.finish_status(t["repo"], t["product"], t["sha"], tag="t1")
    assert stf["state"] == FIN.COMPLETE and not stf["coverage"]["unverified"] and len(stf["coverage"]["covered"]) == 2
    inv = DI.inventory(t["repo"], t["product"], t["lineage"], t["sha"])
    found = [x for x in inv["defects"] if x["defect_id"].startswith("insp-")]
    assert len(found) == 2 and all(x["status"] == "closed" for x in found)   # one defect per defective view (front and side), each closed by a later inspection, not by a number
    ids = [r["task_id"] for r in _launched(t)]
    assert len(ids) == len(set(ids))


# ---- controller corrections: resume, fencing, observable progress -------------------------------------------------------------------------------------------------------------
def _wait(pred, timeout=120, every=0.4):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(every)
    return False


def test_explicit_resume_supersedes_stopped_and_a_driver_actually_starts(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"], cfg={"fixture_sleep": 3.0})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    out = M.start(r, p, a)
    assert out["driver_started"]
    M.stop(r, p)
    assert _wait(lambda: M.status(r, p)["state"] == "STOPPED", 60)
    assert not M.status(r, p)["driver_alive"]
    out = M.resume(r, p, a) if hasattr(M, "resume") else M.start(r, p, a, resume=True)
    assert out["driver_started"], out
    led = M.ledger(r, p)
    assert any(x["event"] == "mission_resumed" and x["previous"] == "STOPPED" for x in led)
    assert _wait(lambda: M.status(r, p)["state"] == "COMPLETE", 240)
    ids = [x["task_id"] for x in led if x["event"] == "launched"]
    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("terminal", ["WAITING_HUMAN", "LEAD_DECISION_NEEDED", "BLOCKED_ENGINEERING"])
def test_resume_reconciles_current_work_after_any_terminal_state(tmp_path, terminal):
    t = toy.make(tmp_path, "toy-b", AVATARS["toy-b"][:1])
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    M.ledger_append(r, p, "mission_started", avatar_id=a)
    M.ledger_append(r, p, "mission_state", state=terminal)
    assert M.status(r, p)["state"] == terminal
    out = M.start(r, p, a, resume=True)
    assert out["driver_started"]
    assert _wait(lambda: M.status(r, p)["state"] == "COMPLETE", 180)


def test_a_driver_replaced_while_stalled_is_fenced_and_cannot_launch_or_collect(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"][:1])
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    import os
    e1 = M.claim_owner(r, p, 4.0)
    assert e1 == 1 and M.claim_owner(r, p, 4.0, pid=os.getpid() + 1) is None, "a living, fresh owner must not be replaced"
    own = M.jread(M.mdir(r, p) / "owner.json")
    own["heartbeat_epoch"] = time.time() - 100                                  # the driver stalls: alive, but its heartbeat is old
    M.jwrite(M.mdir(r, p) / "owner.json", own)
    e2 = M.claim_owner(r, p, 4.0, pid=os.getpid() + 1)
    assert e2 == e1 + 1
    # the original process resumes: it can neither collect nor launch, nor beat
    with pytest.raises(M.Fenced):
        M.cycle(r, p, a, epoch=e1)
    assert not _launched(t)
    with pytest.raises(M.Fenced):
        with M.fence(r, p, e1):
            pass
    # ownership revoked BETWEEN the collect and the launch: still nothing launches
    real = M.collect

    def stealing(*args, **kw):
        out = real(*args, **kw)
        M.jwrite(M.mdir(r, p) / "owner.json", {**M.jread(M.mdir(r, p) / "owner.json"), "epoch": e2 + 1})
        return out
    M.collect = stealing
    try:
        with pytest.raises(M.Fenced):
            M.cycle(r, p, a, epoch=e2)
    finally:
        M.collect = real
    assert not _launched(t)
    res = M.cycle(r, p, a, epoch=e2 + 1)
    assert res["launched"]


@pytest.mark.parametrize("step", ["empty", "nostatus"])
def test_a_handler_that_reports_nothing_is_not_progress_and_the_stall_is_bounded(tmp_path, step):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"][:1], script={"a-hem": [step]}, cfg={"max_unresolved": 2, "max_engineering": 1, "max_worker_restarts": 6})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    res = None
    for _ in range(80):
        res = M.cycle(r, p, a)
        if res["state"] in ("BLOCKED_ENGINEERING", "LEAD_DECISION_NEEDED", "COMPLETE"):
            break
        time.sleep(1.0)
    led = M.ledger(r, p)
    assert res["state"] in ("BLOCKED_ENGINEERING", "LEAD_DECISION_NEEDED"), res["state"]
    assert _status(t)[0] != FIN.COMPLETE
    assert not any(x["event"] == "collected" and x.get("status") == "done" and x.get("key", "").startswith("PREPARE_REPAIR") for x in led)
    assert any(x["event"] in ("stalled", "engineering_requested") for x in led) or step == "nostatus"
    assert sum(1 for x in led if x["event"] == "launched") <= 12


def test_the_mission_budget_ends_in_budget_exhausted_not_an_endless_loop(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"][:1], script={"a-hem": ["fail"]}, cfg={"max_total_launches": 2, "max_worker_restarts": 50})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    state = None
    for _ in range(60):
        state = M.cycle(r, p, a)["state"]
        if state == "BUDGET_EXHAUSTED":
            break
        time.sleep(1.0)
    assert state == "BUDGET_EXHAUSTED" and _status(t)[0] != FIN.COMPLETE


def test_a_driver_killed_inside_the_ownership_section_does_not_wedge_the_next_one(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"][:1])
    r, p = t["repo"], t["product"]
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        M.mdir(r, p).mkdir(parents=True, exist_ok=True)
        (M.mdir(r, p) / "owner.lock").write_text(json.dumps(M.ident(victim.pid)), encoding="utf-8")
        _kill(victim.pid)
        victim.wait(10)                                                       # reap, so the pid is really gone
        time.sleep(0.5)
        t0 = time.time()
        assert M.claim_owner(r, p, 4.0) == 1 and time.time() - t0 < 10
    finally:
        _kill(victim.pid)


def test_an_exhausted_defect_stops_alone_and_only_changed_inputs_revive_it(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"], script={"a-hem": ["empty"], "a-face": ["ok"]},
                 cfg={"max_unresolved": 2, "max_engineering": 1, "max_worker_restarts": 8, "max_total_launches": 80, "input_fingerprint": "tests.fixtures.finish_mission.handlers:fingerprint"})
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    res = None
    for _ in range(90):
        res = M.cycle(r, p, a)
        if res["state"] in ("BLOCKED_ENGINEERING", "LEAD_DECISION_NEEDED", "COMPLETE"):
            break
        time.sleep(1.0)
    assert res["state"] == "BLOCKED_ENGINEERING" and res["detail"]["exhausted"] == ["a-hem"], res
    inv = {d["defect_id"]: d["status"] for d in DI.inventory(r, p, t["lineage"], t["sha"])["defects"]}
    assert inv["a-face"] == "closed" and inv["a-hem"] != "closed"                 # the independent defect finished while the exhausted one stopped
    n = sum(1 for x in M.ledger(r, p) if x["event"] == "launched")
    M.ledger_append(r, p, "mission_resumed", previous="BLOCKED_ENGINEERING")          # a resume alone changes nothing
    res = M.cycle(r, p, a)
    assert res["state"] == "BLOCKED_ENGINEERING" and sum(1 for x in M.ledger(r, p) if x["event"] == "launched") == n
    (r / "fp-a-hem.txt").write_text("a revised plan landed", encoding="utf-8")    # a changed input opens a new window, recorded
    (r / "fixture-script.json").write_text(json.dumps({"a-hem": ["ok"], "a-face": ["ok"]}), encoding="utf-8")
    state = None
    for _ in range(90):
        state = M.cycle(r, p, a)["state"]
        if state == "COMPLETE":
            break
        time.sleep(1.0)
    assert state == "COMPLETE" and any(x["event"] == "inputs_changed" and x["defect_id"] == "a-hem" for x in M.ledger(r, p))


def test_a_task_that_asked_for_engineering_is_not_relaunched_until_that_engineering_is_done(tmp_path):
    t = toy.make(tmp_path, "toy-a", AVATARS["toy-a"][:1], script={"a-hem": ["missing", "ok"]}, cfg={"cycle_seconds": 0.2})
    res = _run_cycles(t, timeout=200)
    assert res["state"] == "COMPLETE"
    led = M.ledger(t["repo"], t["product"])
    key = "PREPARE_REPAIR|a-hem"
    launches = [i for i, r in enumerate(led) if r["event"] == "launched" and r.get("key") == key]
    asked = [i for i, r in enumerate(led) if r["event"] == "collected" and r.get("key") == key and r.get("status") == "needs_engineering"]
    assert asked and len(launches) == 2
    done = [i for i, r in enumerate(led) if r["event"] == "engineering_done"]
    assert done and launches[1] > min(done), "the refused task was relaunched before its engineering finished"


def test_an_inspection_found_record_is_never_replayed_as_an_engineer_task(tmp_path):
    """2026-11-03: the controller replayed `engineering_requested` rows at P0 for `insp-*` records (inspection-found
    findings that have no plan of their own); the plan worker refused them on sight, every cycle, until the budget
    was exhausted (711 launches on lord-z-ship-z4a).  Such a record is confirmed or withdrawn by a fresh INSPECT of its
    obligation, never engineered.  A named defect's request still becomes an ENGINEER task."""
    name = "toy-a"
    t = toy.make(tmp_path, name, AVATARS[name])
    b = M.binding(t["repo"], t["product"], t["avatar_id"])
    M.ledger_append(t["repo"], t["product"], "engineering_requested", defect_id="insp-deadbeef0001", detail="insp-deadbeef0001 is an inspection-found record: no plan of its own", task_id="mt-x1")
    M.ledger_append(t["repo"], t["product"], "engineering_requested", defect_id=AVATARS[name][0][0], detail="no handler", task_id="mt-x2")
    led = M.ledger(t["repo"], t["product"])
    status = FIN.finish_status(t["repo"], t["product"], t["sha"], tag="t1")
    plan = M.plan_from_status(t["repo"], b, status, led, M.config(t["repo"], t["product"]))
    eng = [x["_defect"] for x in plan["tasks"] if x["_action"] == "ENGINEER"]
    assert AVATARS[name][0][0] in eng
    assert not any(d.startswith("insp-") for d in eng), eng
