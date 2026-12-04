"""Hang review 2026-11-18.  F1: the session's command loop spends a bounded time around each request however long the queue history is, and still protects what it
protected.  F2: a batch of session requests stops at the first one that does not succeed, exits non-zero, and never runs a dependent request.

Temporary folders and harmless toy processes only: no Blender, no real session folder, no avatar.  The batch tests go through the real runner (tools/diag_batch.py), its
real command line, the tracked shell wrappers and a pipe through `tail`; the queue tests go through the real factory.avatar.diagnostic_envelope functions."""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from factory.avatar import diagnostic_envelope as DE
from tools import diag_batch as DB
from tools import diag_session_profile as PROFILE

REPO = Path(__file__).resolve().parents[3]
TOY_CTL = '''"""a harmless stand-in for a session ctl.py: answers from scenario.json by call number, records every call, creates the request files a real queue would"""
import json, sys, time
from pathlib import Path
D = Path(__file__).resolve().parent
sc = json.loads((D / "scenario.json").read_text())
calls = D / "calls.jsonl"
n = len(calls.read_text().splitlines()) if calls.exists() else 0
with open(calls, "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
status, message = sc.get("outcomes", {}).get(str(n), [0, "%s -> ok" % sys.argv[1]])
rid = "%d" % (1795000000000 + n)
(D / "cmd").mkdir(exist_ok=True)
if status == 4:
    (D / "cmd_quarantine").mkdir(exist_ok=True)
    (D / "cmd_quarantine" / (rid + ".json")).write_text("{}")
elif status != 3:
    (D / "cmd" / (rid + ".json")).write_text("{}")
if status == 0 and sys.argv[1] == "shot":
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_bytes(b"png")
after = sc.get("session_after", {}).get(str(n))
if after is not None:
    (D / "SESSION.json").write_text(json.dumps(after))
print(message)
raise SystemExit(status)
'''


def toy_session(tmp_path, outcomes=None, session_after=None, pid=None):
    d = tmp_path / "session"
    (d / "steps").mkdir(parents=True)
    (d / "candidate").mkdir()
    for s in ("pose", "view"):
        (d / "steps" / (s + ".py")).write_text("x = 1\n", "utf-8")
        (d / "candidate" / ("env_%s.json" % s)).write_text("{}", "utf-8")
    (d / "ctl.py").write_text(TOY_CTL, "utf-8")
    (d / "scenario.json").write_text(json.dumps({"outcomes": {str(k): v for k, v in (outcomes or {}).items()}, "session_after": {str(k): v for k, v in (session_after or {}).items()}}), "utf-8")
    (d / "SESSION.json").write_text(json.dumps({"session": "s1", "pid": pid or os.getpid(), "halted": None, "tainted": None}), "utf-8")
    return d


def calls(d):
    p = d / "calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def three(name="shot_a"):
    return DB.capture_plan(name, "pose", "a=1", "view", "view=front")


OK_WINDOW = lambda pid: "ok"


# ------------------------------------------------------------------------------------------------------------------------------------------------ F2: the batch
def test_a_batch_whose_steps_all_succeed_completes_and_says_so(tmp_path):
    d = toy_session(tmp_path)
    said = []
    status, rep = DB.run_batch(d, three(), window=OK_WINDOW, out=said.append, log_path=tmp_path / "log.jsonl")
    assert status == 0 and rep["completed"] and rep["stopped"] is None
    assert [c[0] for c in calls(d)] == ["exec", "exec", "shot"] and (d / "shots" / "shot_a.png").is_file()
    assert said == ["BATCH COMPLETE: 3 of 3 steps succeeded"]
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 3
    assert rep["steps"][0]["requests"]["cmd"] == ["1795000000000.json"]                      # the request the queue created for that step is on record


@pytest.mark.parametrize("status,name", [(1, "FAILED"), (2, "TIMEOUT"), (3, "NO_SESSION"), (4, "INTERRUPTED"), (5, "REFUSED")])
def test_the_first_request_that_does_not_succeed_ends_the_batch_and_nothing_after_it_runs(tmp_path, status, name):
    d = toy_session(tmp_path, outcomes={0: [status, "exec %s: the diagnostic text of the queue" % name]})
    said = []
    got, rep = DB.run_batch(d, three(), window=OK_WINDOW, out=said.append)
    assert got == status and not rep["completed"]
    assert len(calls(d)) == 1                                                                 # the view and the capture were never asked for
    assert not (d / "shots" / "shot_a.png").exists()
    assert rep["stopped"]["category"] == name and rep["stopped"]["steps_not_run"] == 2
    assert "the diagnostic text of the queue" in rep["stopped"]["message"]                    # the queue's own error is preserved
    assert not any("COMPLETE" in s for s in said) and said[0].startswith("BATCH STOPPED at step 1 of 3")
    if status == 4:
        assert rep["steps"][0]["requests"]["cmd_quarantine"] == ["1795000000000.json"]       # the interrupted request's identity is preserved


def test_a_failure_in_the_middle_stops_before_the_capture(tmp_path):
    d = toy_session(tmp_path, outcomes={1: [5, "exec REFUSED before queueing"]})
    got, rep = DB.run_batch(d, three(), window=OK_WINDOW, out=lambda s: None)
    assert got == 5 and [c[0] for c in calls(d)] == ["exec", "exec"] and rep["stopped"]["at_step"] == 1 and rep["stopped"]["steps_not_run"] == 1


@pytest.mark.parametrize("before,after", [("minimised", "ok"), ("ok", "restored"), ("ok", "minimised"), ("ok", "no-window")])
def test_an_invalid_capture_ends_the_batch_and_is_named_as_not_evidence(tmp_path, before, after):
    d = toy_session(tmp_path)
    plan = three()
    plan["steps"].append({"op": "exec", "step": "steps/pose.py", "args": [], "envelope": "candidate/env_pose.json"})     # a dependent step after the capture
    states = iter([before, after])
    got, rep = DB.run_batch(d, plan, window=lambda pid: next(states), out=lambda s: None)
    assert got == DB.INVALID_CAPTURE and rep["stopped"]["category"] == "INVALID_CAPTURE" and rep["stopped"]["steps_not_run"] == 1
    assert len(calls(d)) == 3                                                                 # the step after the capture never ran
    assert "shot_a.png" in (d / "invalid_captures.txt").read_text()


@pytest.mark.parametrize("after,category", [({"session": "s2", "pid": os.getpid()}, "SESSION_REPLACED"), ({"session": "s1", "pid": 999999999}, "SESSION_REPLACED"),
                                              ({"session": "s1", "pid": os.getpid(), "halted": "the driver failed"}, "SESSION_HALTED")])
def test_a_session_that_is_no_longer_the_one_the_batch_started_on_ends_it_between_steps(tmp_path, after, category):
    d = toy_session(tmp_path, session_after={0: after})                                       # the first request succeeds; the session then changes under the batch
    got, rep = DB.run_batch(d, three(), window=OK_WINDOW, out=lambda s: None)
    assert got == DB.SESSION_LOST and rep["stopped"]["category"] == category and rep["stopped"]["at_step"] == 1
    assert len(calls(d)) == 1


def test_a_session_whose_process_has_ended_ends_the_batch_before_the_next_request(tmp_path):
    d = toy_session(tmp_path)
    life = iter([True, False])
    got, rep = DB.run_batch(d, three(), window=OK_WINDOW, alive=lambda pid: next(life), out=lambda s: None)
    assert got == DB.SESSION_LOST and rep["stopped"]["category"] == "SESSION_DEAD" and len(calls(d)) == 1


def test_an_unknown_liveness_answer_is_not_alive(tmp_path):
    d = toy_session(tmp_path)
    got, rep = DB.run_batch(d, three(), window=OK_WINDOW, alive=lambda pid: None, out=lambda s: None)
    assert got == DB.SESSION_LOST and calls(d) == []


def test_a_plan_that_names_something_missing_or_an_existing_capture_runs_nothing(tmp_path):
    d = toy_session(tmp_path)
    (d / "shots").mkdir()
    (d / "shots" / "shot_a.png").write_bytes(b"an earlier capture")
    got, rep = DB.run_batch(d, three(), window=OK_WINDOW, out=lambda s: None)
    assert got == DB.PLAN_ERROR and "never overwrites" in rep["stopped"]["message"] and calls(d) == []
    plan = three("shot_b")
    plan["steps"][0]["step"] = "steps/absent.py"
    got, rep = DB.run_batch(d, plan, window=OK_WINDOW, out=lambda s: None)
    assert got == DB.PLAN_ERROR and calls(d) == []
    assert (d / "shots" / "shot_a.png").read_bytes() == b"an earlier capture"


def test_no_request_is_ever_sent_twice_and_the_application_is_never_started(tmp_path):
    d = toy_session(tmp_path, outcomes={0: [2, "exec TIMEOUT"]})
    DB.run_batch(d, three(), window=OK_WINDOW, out=lambda s: None)
    assert calls(d) == [["exec", "steps/pose.py", "a=1", "--envelope", "candidate/env_pose.json"]]
    src = (REPO / "tools" / "diag_batch.py").read_text(encoding="utf-8")
    assert "launch" not in src.replace("relaunch", "").replace("never starts or restarts", "") or "ctl.py launch" not in src


def _cli(d, plan, tmp_path, extra=""):
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan), "utf-8")
    return [sys.executable, "-B", "-m", "tools.diag_batch", "run", "--session", str(d), "--plan", str(p)]


def test_the_command_line_exits_with_the_failing_status_and_zero_only_on_completion(tmp_path):
    d = toy_session(tmp_path, outcomes={1: [4, "exec INTERRUPTED: session pid ended"]})
    plan = {"schema": DB.PLAN_SCHEMA, "steps": [{"op": "view", "actions": []}, {"op": "exec", "step": "steps/pose.py", "args": [], "envelope": "candidate/env_pose.json"}, {"op": "view", "actions": []}]}
    r = subprocess.run(_cli(d, plan, tmp_path), cwd=str(REPO), capture_output=True, text=True)
    assert r.returncode == 4 and "BATCH STOPPED at step 2 of 3 [INTERRUPTED]" in r.stdout and "COMPLETE" not in r.stdout and len(calls(d)) == 2
    d2 = toy_session(tmp_path / "ok")
    r = subprocess.run(_cli(d2, {"schema": DB.PLAN_SCHEMA, "steps": [{"op": "view", "actions": []}, {"op": "view", "actions": []}]}, tmp_path), cwd=str(REPO), capture_output=True, text=True)
    assert r.returncode == 0 and "BATCH COMPLETE: 2 of 2" in r.stdout


def _bash():
    """Git Bash when it is installed (the WindowsApps `bash` is a WSL launcher stub that cannot run these scripts), otherwise whatever `bash` the PATH gives"""
    for cand in ("C:/Program Files/Git/bin/bash.exe", "C:/Program Files/Git/usr/bin/bash.exe"):
        if Path(cand).is_file():
            return cand
    found = shutil.which("bash")
    return None if found and "WindowsApps" in found else found


BASH = _bash()


@pytest.mark.skipif(BASH is None, reason="no bash on this host")
def test_a_failure_survives_a_pipe_through_tail_when_the_caller_uses_pipefail_and_is_lost_without_it(tmp_path):
    d = toy_session(tmp_path, outcomes={0: [5, "exec REFUSED"], 1: [5, "exec REFUSED"]})
    plan = {"schema": DB.PLAN_SCHEMA, "steps": [{"op": "exec", "step": "steps/pose.py", "args": [], "envelope": "candidate/env_pose.json"}, {"op": "view", "actions": []}]}
    cmd = " ".join('"%s"' % x.replace("\\", "/") for x in _cli(d, plan, tmp_path))
    strict = subprocess.run([BASH, "-c", "set -o pipefail; %s | tail -5" % cmd], cwd=str(REPO), capture_output=True, text=True)
    assert strict.returncode == 5 and "BATCH STOPPED" in strict.stdout
    loose = subprocess.run([BASH, "-c", "%s | tail -5" % cmd], cwd=str(REPO), capture_output=True, text=True)
    assert loose.returncode == 0                                                               # the control: without pipefail the pipe reports tail's status; this is why the wrappers say so
    assert len(calls(d)) == 2                                                                 # one call per run: neither run went on to the view


@pytest.mark.skipif(BASH is None, reason="no bash on this host")
@pytest.mark.parametrize("wrapper,argv", [("cap2.sh", ["shot_w", "pose", "a=1", "view", "view=front"])])
def test_the_tracked_capture_wrapper_stops_and_fails_and_a_loop_around_it_does_not_continue(tmp_path, wrapper, argv):
    d = toy_session(tmp_path, outcomes={0: [1, "exec FAILED: Traceback"]})
    shutil.copy2(REPO / "tools" / "diag_session" / wrapper, d / wrapper)
    env = dict(os.environ, AF_REPO=str(REPO).replace("\\", "/"))
    script = "set -euo pipefail; for n in one two three; do bash %s shot_$n pose a=1 view view=front | tail -3; done; echo PHASE_DONE" % wrapper
    r = subprocess.run([BASH, "-c", script], cwd=str(d), capture_output=True, text=True, env=env)
    assert r.returncode == 1 and "PHASE_DONE" not in r.stdout and "BATCH STOPPED" in r.stdout
    assert len(calls(d)) == 1                                                                 # the second and third captures of the loop never started
    text = (REPO / "tools" / "diag_session" / wrapper).read_text(encoding="utf-8")
    assert "set -euo pipefail" in text and "|| echo" not in text


def test_the_tracked_wrappers_never_turn_a_failure_into_a_message():
    for name in ("cap.sh", "cap2.sh"):
        text = (REPO / "tools" / "diag_session" / name).read_text(encoding="utf-8")
        assert "set -euo pipefail" in text and "|| echo" not in text and "|| true" not in text and "diag_batch.py" in text


def test_the_live_session_folder_uses_the_tracked_wrappers_when_it_exists():
    live = Path("C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-arm-a/session")
    if not live.is_dir():
        pytest.skip("the Lord Z arm session folder is not on this host")
    for name in ("cap.sh", "cap2.sh"):
        assert (live / name).read_bytes() == (REPO / "tools" / "diag_session" / name).read_bytes(), "%s in the live session folder is not the tracked wrapper" % name


# ------------------------------------------------------------------------------------------------------------------------------------------------ the real queue under a batch
class Queue:
    """the real diagnostic_envelope queue on a temporary session folder, driven by a thread that stands in for the application's timer"""

    def __init__(self, tmp_path, history=0):
        w = PROFILE.build(tmp_path, history, 5, 5)
        self.d, self.repo, self.session, self.w = w["d"], w["repo"], w["session"], w
        self.ran, self.effect, self.alive, self.stop = [], None, True, False
        self.thread = threading.Thread(target=self._drive, daemon=True)
        self.thread.start()

    def _execute(self, c):
        self.ran.append(c.get("op") + ":" + str(c.get("tag") or c.get("final_path") or ""))
        if c.get("op") == "shot":
            Path(c["path"]).parent.mkdir(parents=True, exist_ok=True)
            Path(c["path"]).write_bytes(b"\x89PNG not black")
        if self.effect:
            self.effect(c)

    def _drive(self):
        while not self.stop:
            if self.alive:
                DE.process_next(self.d, self.session, self.repo, self._execute, preflight=lambda *a, **k: [])
            time.sleep(0.02)

    def runner(self, d, argv):
        if argv[0] == "exec":
            c = {"op": "exec", "file": str(self.w["step"]), "tag": argv[1], "envelope": self.w["env"]}
        elif argv[0] == "shot":
            c = {"op": "shot", "path": str(self.d / argv[1])}
        else:
            c = {"op": "view", "actions": []}
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(DE, "blank_image", lambda p: False)
            mp.setattr("factory.avatar.reference_package.authoring_preflight", lambda *a, **k: [], raising=False)
            code, msg = DE.send(self.d, c, timeout=6, alive=lambda pid: self.alive, poll=0.02, repo=self.repo, preflight=lambda *a, **k: [])
        return code, msg

    def plan(self, n=3):
        return {"schema": DB.PLAN_SCHEMA, "steps": [{"op": "exec", "step": "steps/step.py", "args": ["k=%d" % i], "envelope": "candidate/env.json"} for i in range(n)]}


def _ready(q):
    (q.d / "ctl.py").write_text("", "utf-8")
    (q.d / "candidate" / "env.json").write_text("{}", "utf-8")


def test_real_queue_a_protection_violation_is_still_refused_and_ends_the_batch(tmp_path):
    q = Queue(tmp_path, history=300)
    _ready(q)
    q.effect = lambda c: (q.d / "steps" / "written_outside.txt").write_text("outside the declared output folder", "utf-8")
    try:
        got, rep = DB.run_batch(q.d, q.plan(), runner=q.runner, window=OK_WINDOW, alive=lambda pid: q.alive, out=lambda s: None)
    finally:
        q.stop = True
    assert got == DE.FAILED and "BOUNDARY VIOLATED" in rep["stopped"]["message"]
    assert len(q.ran) == 1                                                                    # the two later steps were never executed by the application
    assert (json.loads((q.d / "SESSION.json").read_text()) or {}).get("tainted")


def test_real_queue_the_session_dies_mid_batch_the_request_is_quarantined_and_a_new_session_never_replays_it(tmp_path):
    q = Queue(tmp_path, history=300)
    _ready(q)

    def die_after_first(c):
        if len(q.ran) == 1:
            q.alive = False                                                                   # the application stops answering after its first request
    q.effect = die_after_first
    try:
        got, rep = DB.run_batch(q.d, q.plan(4), runner=q.runner, window=OK_WINDOW, alive=lambda pid: q.alive, out=lambda s: None)
    finally:
        q.stop = True
    assert got == DB.SESSION_LOST and rep["stopped"]["category"] == "SESSION_DEAD" and rep["stopped"]["at_step"] == 1
    assert len(q.ran) == 1
    # a request sent to the dead session is interrupted and quarantined, and a later session does not run it
    code, msg = q.runner(q.d, ["exec", "late"])
    assert code == DE.NO_SESSION or code == DE.INTERRUPTED
    left = q.d / "cmd" / "1799999999999.json"
    left.write_text(json.dumps({"op": "exec", "file": str(q.w["step"]), "session": q.session["session"], "tag": "left over", "envelope": q.w["env"], "queued_epoch": time.time()}), "utf-8")
    left.with_suffix(".started").write_text("", "utf-8")                                     # it had STARTED when the session died
    ran = []
    new = DE.begin_session(q.d, 5151, subject=q.session["opened"])
    assert not left.exists() and any("1799999999999" in x for x in new["quarantined_at_start"])
    for _ in range(3):
        DE.process_next(q.d, new, q.repo, lambda c: ran.append(c), preflight=lambda *a, **k: [])
    assert ran == []                                                                          # nothing from the earlier session is ever executed again


# ------------------------------------------------------------------------------------------------------------------------------------------------ F1: the command loop
def test_the_boundary_scan_sees_exactly_what_the_earlier_enumeration_saw(tmp_path):
    w = PROFILE.build(tmp_path, 60, 30, 20)
    d = w["d"]
    (d / "steps" / "deep" / "er").mkdir(parents=True)
    (d / "steps" / "deep" / "er" / "x.txt").write_text("x", "utf-8")
    (d / "cmd_quarantine").mkdir()
    (d / "cmd_quarantine" / "q.json").write_text("{}", "utf-8")
    for allowed in ([], [str(d / "candidate")], [str(d / "shots" / "new.png"), str(d / "shots" / ".staging")], [str(d / "shots" / "s00003.png")]):
        assert DE._tree_state(d, allowed) == PROFILE.legacy_tree_state(d, allowed)
    assert not any("cmd" in Path(k).parts for k in DE._tree_state(d, []))


def test_the_boundary_scan_never_enters_the_queue_history_or_a_folder_the_request_may_write(tmp_path, monkeypatch):
    w = PROFILE.build(tmp_path, 40, 5, 5)
    d = w["d"]
    (d / "cmd_quarantine").mkdir()
    seen, real = [], os.scandir
    monkeypatch.setattr(DE.os, "scandir", lambda p: (seen.append(Path(p).name), real(p))[1])
    DE._tree_state(d, [str(d / "candidate")])
    assert "cmd" not in seen and "cmd_quarantine" not in seen and "candidate" not in seen and "shots" in seen


def test_the_boundary_scan_still_catches_a_file_created_changed_or_removed_outside_what_may_be_written(tmp_path):
    w = PROFILE.build(tmp_path, 400, 20, 20)
    d = w["d"]
    c = {"op": "exec", "file": str(w["step"]), "session": w["session"]["session"], "envelope": w["env"]}
    for act in ("create", "change", "remove", "in_allowed"):
        before = DE.snapshot_before(d, c)
        if act == "create":
            (d / "steps" / "new_file.py").write_text("x", "utf-8")
        elif act == "change":
            (d / "shots" / "s00001.png").write_bytes(b"other bytes, other size")
        elif act == "remove":
            (d / "shots" / "s00002.png").unlink()
        else:
            (d / "candidate" / "declared_output.json").write_text("{}", "utf-8")
        bad = DE.verify_after(d, c, before)
        assert (bad == []) == (act == "in_allowed"), (act, bad)


def _junction(link, target):
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True) if os.name == "nt" else None
    if r is None or r.returncode != 0:
        pytest.skip("a junction cannot be created on this host")


def _unjunction(link):
    subprocess.run(["cmd", "/c", "rmdir", str(link)], capture_output=True, text=True)


def _linked_world(tmp_path, history=5):
    w = PROFILE.build(tmp_path, history, 2, 2)
    d = w["d"]
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "protected.txt").write_text("protected bytes, 24 long", "utf-8")
    _junction(d / "steps" / "existing-junction", outside)
    return w, d, outside


VIEW_OK = {"op": "view", "actions": [{"area": 0, "shading": "SOLID"}]}


def test_r1_a_file_that_changes_beneath_a_junction_that_already_existed_is_a_boundary_change(tmp_path):
    """review of 542ef311, R1 (the reviewer disposable case): the earlier enumeration saw it, the first repair recorded only the junction and missed it"""
    w, d, outside = _linked_world(tmp_path)
    legacy_before, before = PROFILE.legacy_tree_state(d, []), DE.snapshot_before(d, VIEW_OK)
    key = str(d / "steps" / "existing-junction" / "protected.txt")
    assert key in before["tree"] and key in legacy_before                                     # the file beneath the link is protected under the path it is reached by
    assert DE.verify_after(d, VIEW_OK, before) == []                                         # control: nothing changed, nothing reported
    (outside / "protected.txt").write_text("changed beneath the existing junction: 45 b.", "utf-8")
    assert PROFILE.legacy_tree_state(d, []) != legacy_before
    bad = DE.verify_after(d, VIEW_OK, before)
    assert len(bad) == 1 and "existing-junction" in bad[0] and "protected.txt" in bad[0]


def test_r1_through_the_real_queue_a_change_beneath_an_existing_junction_fails_the_request_and_taints_the_session(tmp_path):
    w, d, outside = _linked_world(tmp_path, history=200)
    s, repo = w["session"], w["repo"]

    def queue(n):
        q = d / "cmd" / ("%d.json" % n)
        q.write_text(json.dumps({"op": "exec", "file": str(w["step"]), "session": s["session"], "queued_epoch": time.time(), "envelope": w["env"],
                                 "authority_sha256": DE.authority_state(repo, PROFILE.PRODUCT, PROFILE.REGION, "target_development")[0]}), "utf-8")
        return q
    pre = lambda *a, **k: []
    # controls first: an ordinary request, and one that writes where it may (its declared output folder), both pass with the junction present
    queue(1799000000001)
    assert DE.process_next(d, s, repo, lambda c: None, preflight=pre) == "ok"
    queue(1799000000002)
    assert DE.process_next(d, s, repo, lambda c: (d / "candidate" / "declared.json").write_text("{}", "utf-8"), preflight=pre) == "ok"
    assert not (json.loads((d / "SESSION.json").read_text()) or {}).get("tainted")
    # the bad case: the application changes a file beneath the existing junction
    queue(1799000000003)
    text = DE.process_next(d, s, repo, lambda c: (outside / "protected.txt").write_text("changed by the request", "utf-8"), preflight=pre)
    assert text.startswith("ERROR") and "BOUNDARY VIOLATED" in text and "existing-junction" in text
    assert (json.loads((d / "SESSION.json").read_text()) or {}).get("tainted")
    # and an ordinary protected file is still caught the same way in a fresh world (control for the ordinary path)
    w2 = PROFILE.build(tmp_path / "second", 20, 2, 2)
    q = w2["d"] / "cmd" / "1799000000009.json"
    q.write_text(json.dumps(dict(VIEW_OK, session=w2["session"]["session"], queued_epoch=time.time())), "utf-8")
    text = DE.process_next(w2["d"], w2["session"], w2["repo"], lambda c: (w2["d"] / "steps" / "step.py").write_text("changed", "utf-8"))
    assert "BOUNDARY VIOLATED" in text


def test_r1_replacing_or_repointing_a_link_is_a_change_and_creating_one_is_too(tmp_path):
    w, d, outside = _linked_world(tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    (other / "protected.txt").write_text("protected bytes, 24 long", "utf-8")              # same name, same size: only the target differs
    st = (outside / "protected.txt").stat()
    os.utime(other / "protected.txt", ns=(st.st_atime_ns, st.st_mtime_ns))
    before = DE.snapshot_before(d, VIEW_OK)
    _unjunction(d / "steps" / "existing-junction")
    _junction(d / "steps" / "existing-junction", other)
    assert any("existing-junction" in x for x in DE.verify_after(d, VIEW_OK, before))         # re-pointed: the recorded target differs although the files look alike
    before = DE.snapshot_before(d, VIEW_OK)
    _junction(d / "steps" / "second-junction", outside)
    assert any("second-junction" in x for x in DE.verify_after(d, VIEW_OK, before))           # a link created by a request is a change


def test_r1_a_link_into_a_place_the_request_may_write_or_into_the_queue_is_not_walked(tmp_path):
    w, d, outside = _linked_world(tmp_path, history=50)
    _junction(d / "steps" / "to-queue", d / "cmd")
    _junction(d / "steps" / "to-output", d / "candidate")
    tree = DE._tree_state(d, [str(d / "candidate")])
    assert not any(("to-queue" + os.sep) in k or ("to-output" + os.sep) in k for k in tree)  # their contents are excluded, as under their own paths
    assert tree[str(d / "steps" / "to-queue")][0] == "link" and DE.boundary_problems(tree) == []


def test_r1_a_link_cycle_ends_and_hides_nothing(tmp_path):
    w, d, outside = _linked_world(tmp_path)
    _junction(outside / "back-to-session", d)                                                 # session/steps/existing-junction/back-to-session -> session: a cycle
    _junction(d / "steps" / "self", d / "steps")
    t0 = time.perf_counter()
    tree = DE._tree_state(d, [])
    assert time.perf_counter() - t0 < 5.0 and DE.boundary_problems(tree) == []
    names = {Path(k).name for k in tree}
    assert {"protected.txt", "step.py", "copy.blend"} <= names                                # every real file is still protected once
    before = {"tree": tree, "copy": DE._copy_stat(d)}
    (d / "steps" / "step.py").write_text("changed", "utf-8")
    assert DE.verify_after(d, VIEW_OK, before)


def test_r1_a_link_that_cannot_be_resolved_refuses_the_request_before_it_runs(tmp_path):
    w, d, outside = _linked_world(tmp_path)
    gone = tmp_path / "gone"
    gone.mkdir()
    _junction(d / "steps" / "dangling", gone)
    gone.rmdir()                                                                              # the junction now leads nowhere
    tree = DE._tree_state(d, [])
    assert any("dangling" in x for x in DE.boundary_problems(tree))
    q = d / "cmd" / "1799000000001.json"
    q.write_text(json.dumps(dict(VIEW_OK, session=w["session"]["session"], queued_epoch=time.time())), "utf-8")
    ran = []
    text = DE.process_next(d, w["session"], w["repo"], lambda c: ran.append(c))
    assert text.startswith("REFUSED at execution (not executed): BOUNDARY") and ran == [] and not q.with_suffix(".started").exists()


def test_r1_more_linked_folders_than_the_limit_is_refused_not_skipped(tmp_path, monkeypatch):
    w, d, outside = _linked_world(tmp_path)
    monkeypatch.setattr(DE, "LINK_FOLDER_LIMIT", 1)
    more = tmp_path / "more"
    more.mkdir()
    _junction(d / "steps" / "another", more)
    assert DE.boundary_problems(DE._tree_state(d, []))


def test_r1_the_scan_still_does_not_enter_the_queue_history_with_links_present(tmp_path, monkeypatch):
    w, d, outside = _linked_world(tmp_path, history=300)
    seen, real = [], os.scandir
    monkeypatch.setattr(DE.os, "scandir", lambda q: (seen.append(Path(q).name), real(q))[1])
    DE._tree_state(d, [])
    assert "cmd" not in seen and "existing-junction" in seen


def test_the_queue_lookup_lists_the_folder_once_and_matches_the_earlier_answer(tmp_path, monkeypatch):
    w = PROFILE.build(tmp_path, 200, 2, 2)
    d = w["d"]
    for n in ("1795000000001", "1795000000002"):
        (d / "cmd" / (n + ".json")).write_text("{}", "utf-8")
    (d / "cmd" / "1795000000002.started").write_text("", "utf-8")
    (d / "cmd" / DE.TIMING_LOG).write_text("{}\n", "utf-8")
    legacy = sorted(p for p in (d / "cmd").glob("*.json") if not p.with_suffix(".done").exists())
    assert DE.unfinished(d) == legacy and [p.name for p in legacy] == ["1795000000001.json", "1795000000002.json"]
    seen, real = [], os.scandir
    monkeypatch.setattr(DE.os, "scandir", lambda p: (seen.append(str(p)), real(p))[1])
    DE.unfinished(d)
    assert len(seen) == 1


def test_a_result_written_after_the_listing_is_honoured(tmp_path, monkeypatch):
    w = PROFILE.build(tmp_path, 3, 1, 1)
    d = w["d"]
    (d / "cmd" / "1795000000001.json").write_text("{}", "utf-8")
    real = os.scandir

    class Late:
        def __init__(self, p):
            self.it = real(p)

        def __enter__(self):
            names = list(self.it.__enter__())
            (d / "cmd" / "1795000000001.done").write_text("ok", "utf-8")                   # the result lands after the folder was listed
            return iter(names)

        def __exit__(self, *a):
            return self.it.__exit__(*a)
    monkeypatch.setattr(DE.os, "scandir", Late)
    assert DE.unfinished(d) == []


def test_the_callback_around_a_request_stays_short_with_a_long_history_and_its_phases_are_recorded(tmp_path):
    w = PROFILE.build(tmp_path, 3000, 800, 400)                                              # 9,000 queue files plus 1,200 others
    d, s = w["d"], w["session"]
    p = d / "cmd" / "1799000000000.json"
    p.write_text(json.dumps({"op": "view", "session": s["session"], "actions": [{"area": 0, "shading": "SOLID"}], "queued_epoch": time.time()}), "utf-8")
    ran = []
    t = time.perf_counter()
    text = DE.process_next(d, s, w["repo"], lambda c: ran.append(c), preflight=lambda *a, **k: [])
    spent = time.perf_counter() - t
    assert text == "ok" and len(ran) == 1
    assert spent < 2.5, "the callback spent %.2f s around a request that does nothing (it was 12 s before the repair on a history of this kind)" % spent
    rows = [json.loads(x) for x in (d / "cmd" / DE.TIMING_LOG).read_text().splitlines()]
    assert rows[-1]["request"] == p.name and set(rows[-1]["seconds"]) == {"queue_lookup_s", "authorization_s", "boundary_scan_before_s", "execution_s", "postflight_s"}
    assert DE.unfinished(d) == [] and DE.next_request(d, s["session"]) == (None, None)       # the timing log is never read as a request
    t = time.perf_counter()
    assert DE.process_next(d, s, w["repo"], lambda c: ran.append(c)) is None
    assert time.perf_counter() - t < 1.0 and len(ran) == 1                                    # an idle poll is short and runs nothing


def test_a_timing_log_that_cannot_be_written_changes_nothing(tmp_path):
    w = PROFILE.build(tmp_path, 2, 1, 1)
    d, s = w["d"], w["session"]
    (d / "cmd" / DE.TIMING_LOG).mkdir()                                                       # appending to it must fail
    (d / "cmd" / "1799000000000.json").write_text(json.dumps({"op": "view", "session": s["session"], "actions": [{"area": 0, "shading": "SOLID"}], "queued_epoch": time.time()}), "utf-8")
    assert DE.process_next(d, s, w["repo"], lambda c: None) == "ok" and not s.get("halted")
    assert (d / "cmd" / "1799000000000.done").read_text() == "ok"
