"""af mission: the durable owner of an avatar's finish loop.  One command starts it; it keeps itself alive; nobody has to say "continue".

    python -m tools.af.mission start   <avatar-id> [--repo R]   create/continue the mission and start its supervision (returns at once)
    python -m tools.af.mission status  <avatar-id> [--repo R]   derived state + recovery history
    python -m tools.af.mission stop    <avatar-id> [--repo R]   record a stop request (both processes exit)
    python -m tools.af.mission driver | watchdog <avatar-id>    the two long-running processes (started by `start`; not typed by a person)

WHO RECOVERS WHAT (bounded, user-level, no admin, no security or hook changes):
  worker (a child that runs one task)   the DRIVER notices a dead worker by its recorded pid + creation time with no result file, records `worker_lost`, and relaunches the task with the next attempt revision (bounded by config `max_worker_restarts`);
  driver                                the WATCHDOG (a separate process) notices a stale heartbeat or a dead pid+creation time, records `driver_restarted` and starts a new driver (bounded restarts with backoff);
  watchdog                              the DRIVER does the same for the watchdog (mutual supervision);
  host shutdown / reboot                nothing is running, so nothing in this module can restart itself.  The mission ledger then still says RUNNING with dead owners: `status`, `start` and any session start report `INTERRUPTED_HOST`
                                        (never complete).  Automatic restart after a reboot needs an OS trigger the user opts into (a per-user Windows Scheduled Task running `start`); this module never creates one.

ONE SCHEDULER.  The mission derives a PLAN (the existing agents/plan schema) from `finish_status.next_actions`, takes the host's real held locks (the capacity-one Blender queue and a running Unity Editor, host-wide, not per avatar) into `capacity.locks_held`, asks the
EXISTING `plan.frontier` what may launch, and uses the EXISTING `plan.termination` to decide whether to stop.  It owns only the launch adapter for avatar tasks (they are not git lanes) and the durable ledger.  Dispatch is idempotent: a task id is a hash of
(mission, candidate, requirements revision, action, defect, attempt revision), outputs are reconciled before anything is launched, and a collected result is never applied twice.

State lives under builds/_missions/<product>/ (gitignored): ledger.jsonl (append-only), mission.json (binding), owner.json / watchdog.json (heartbeats), tasks/<task id>/{spec,result,stdout}.  Everything product-specific is in avatar-projects/<product>/mission.json
(handlers per action as "module:function", resources, budgets); this module names no avatar."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools" / "af"))

import plan as planmod  # noqa: E402
from factory.avatar import defect_inventory as DI, finish as FIN  # noqa: E402
from factory.avatar.livepreview import proc_start  # noqa: E402
from factory.supervisor.lease import builds_root

SCHEMA = "af-mission/1"
DEFAULTS = {"cycle_seconds": 5.0, "stale_seconds": 60.0, "max_worker_restarts": 3, "max_driver_restarts": 20, "restart_backoff_seconds": 2.0, "max_cycles": 0,
            "worker_slots": 4, "heavy_slots": 1, "wait_deadline_cycles": 720}
HEAVY = {"blender", "unity"}
TERMINAL = ("COMPLETE", "WAITING_HUMAN", "LEAD_DECISION_NEEDED", "BLOCKED_ENGINEERING", "STOPPED", "BUDGET_EXHAUSTED")
ACTION_RESOURCE = {"MEASURE": "verify", "BUILD": "unity", "PREPARE_REPAIR": "judge", "REASSESS_REPAIR": "judge", "VERIFY_REPAIR": "verify", "VERIFY_EXISTING_EVIDENCE": "verify", "INSPECT": "judge", "ENGINEER": "judge", "INTEGRATE": "integrate"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def mdir(repo, product):
    return builds_root(repo) / "_missions" / product


def config(repo, product):
    p = Path(repo) / "avatar-projects" / product / "mission.json"
    cfg = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    return {**DEFAULTS, **cfg}


def ident(pid):
    return {"pid": int(pid), "proc_start": proc_start(pid)}


def alive(rec):
    """A recorded process is THE process only when its pid is live AND its creation time is the one recorded (a reused pid is never touched)."""
    if not rec or not rec.get("pid"):
        return False
    cur = proc_start(rec["pid"])
    return cur is not None and cur == rec.get("proc_start") and _still_active(rec["pid"])


def _still_active(pid):
    """An exited process whose handle some other process still holds keeps its pid and creation time: also require that it has not exited."""
    if os.name != "nt":
        return True
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = wintypes.HANDLE
        h = k32.OpenProcess(0x1000, False, int(pid))
        if not h:
            return False
        try:
            code = wintypes.DWORD()
            return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259          # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    except Exception:                                                                     # noqa: BLE001
        return True


def jread(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def jwrite(p, doc):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    os.replace(tmp, p)


# ---- ownership epoch (fencing) ----------------------------------------------------------------------------------------------------------------------------------------------
class Fenced(Exception):
    """The driver's ownership epoch was superseded: it may no longer launch, collect or beat."""


def transfer_path(repo):
    """The record of an ownership transfer that has STARTED and not finished (factory/ops/ownership.py hand_over): one per builds root, because the coordinating declaration is one per checkout."""
    return builds_root(repo) / "_missions" / "TRANSFER_PENDING.json"


def transfer_pending(repo):
    """None, or the pending transfer.  A record that exists and cannot be read is still a pending transfer ({"unreadable": True}): an interrupted handover is never read as 'no handover'."""
    p = transfer_path(repo)
    if not p.exists():
        return None
    doc = jread(p)
    return doc if isinstance(doc, dict) else {"unreadable": True, "path": str(p)}


def _transfer_words(t):
    if t.get("unreadable"):
        return "an ownership transfer record exists and cannot be read (%s)" % t.get("path")
    return "an ownership transfer from %s to %s started %s and did not finish" % ((t.get("from") or {}).get("interface"), (t.get("to") or {}).get("interface"), t.get("started_utc"))


def not_holder(repo):
    """None, or why the interface this process acts for is not the declared holder of writable ownership (factory.ops.ownership.holder_problem).  The mission's driver and
    watchdog act for the TERMINAL: after a completed handover to Studio they are not the holder, whatever epoch they held and however stale the owner record looks."""
    from factory.ops import ownership as OWN
    return OWN.holder_problem(repo)


def refuse_during_transfer(repo):
    """Raise Fenced while an ownership transfer is pending, and when writable ownership is held by another interface: nobody else launches, collects, adopts,
    claims, beats or restarts.  An interrupted transfer needs an explicit recovery; a completed one needs an explicit handover back."""
    t = transfer_pending(repo)
    if t:
        raise Fenced("%s: nobody may launch, collect, adopt or claim ownership until it is recovered explicitly (python -m tools.af.ops handover --recover forward|back)" % _transfer_words(t))
    why = not_holder(repo)
    if why:
        raise Fenced(why)


_HELD = threading.local()                                         # which missions' owner locks THIS thread holds (the lock file is not re-entrant; stop() must not wait for itself)


def _holds_owner_lock(repo, product):
    return str(mdir(repo, product)) in getattr(_HELD, "dirs", ())


@contextlib.contextmanager
def owner_lock(repo, product, timeout=30.0):
    """Short critical section (an O_EXCL lock file) so that claiming ownership, beating, launching and collecting are atomic with respect to each other."""
    d = mdir(repo, product)
    d.mkdir(parents=True, exist_ok=True)
    lk = d / "owner.lock"
    end = time.time() + timeout
    while True:
        try:
            fd = os.open(str(lk), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, json.dumps(ident(os.getpid())).encode())
            os.close(fd)
            break
        except (FileExistsError, PermissionError):               # PermissionError: Windows answers this while another holder is deleting the lock file; it is the same 'busy'
            try:
                holder = jread(lk)
                # a holder killed inside the section (pid + creation time no longer live) must not wedge ownership; an unreadable lock is given a grace period
                if (holder is not None and not alive(holder)) or (holder is None and time.time() - lk.stat().st_mtime > 5):
                    lk.unlink()
                    continue
            except OSError:
                pass
            if time.time() > end:
                raise TimeoutError("owner lock busy")
            time.sleep(0.05)
    _HELD.dirs = getattr(_HELD, "dirs", ()) + (str(d),)
    try:
        yield
    finally:
        held = list(getattr(_HELD, "dirs", ()))
        if str(d) in held:
            held.remove(str(d))
        _HELD.dirs = tuple(held)
        try:
            lk.unlink()
        except OSError:
            pass


def claim_owner(repo, product, stale_s, pid=None):
    """Atomically become the driver: returns the new epoch, or None when a live, fresh owner already holds it.  Replacing a stale (even if still living) owner bumps the epoch, which revokes the old one."""
    pid = pid or os.getpid()
    with owner_lock(repo, product):
        if transfer_pending(repo) or not_holder(repo):                                         # an interrupted handover, or ownership held by another interface: no claim, however stale the owner record looks
            return None
        cur = jread(mdir(repo, product) / "owner.json")
        if cur and cur.get("pid") != pid and alive(cur) and (time.time() - float(cur.get("heartbeat_epoch", 0))) <= stale_s:
            return None
        epoch = int((cur or {}).get("epoch", 0)) + 1
        jwrite(mdir(repo, product) / "owner.json", {**ident(pid), "epoch": epoch, "heartbeat_utc": now(), "heartbeat_epoch": time.time()})
        ledger_append(repo, product, "owner_claimed", epoch=epoch, pid=pid, replaced=({"pid": cur.get("pid"), "epoch": cur.get("epoch")} if cur else None))
        return epoch


@contextlib.contextmanager
def fence(repo, product, epoch):
    """Hold the owner lock and prove this epoch is still the current one before (and while) acting.  epoch None = unfenced (single-shot calls and tests)."""
    if epoch is None:
        refuse_during_transfer(repo)
        yield
        return
    with owner_lock(repo, product):
        refuse_during_transfer(repo)
        cur = jread(mdir(repo, product) / "owner.json") or {}
        if int(cur.get("epoch", -1)) != int(epoch):
            raise Fenced("epoch %s superseded by %s" % (epoch, cur.get("epoch")))
        yield


@contextlib.contextmanager
def dispatch_gate(repo, product, epoch):
    """The protected dispatch boundary (O3-R2).  Holds the mission's owner lock (fenced: with the epoch proven; unfenced: the lock alone), and yields whether a dispatch may happen
    NOW: False when a stop was requested, checked INSIDE the lock.  `stop` writes its request and then passes through the same lock, so a request that arrived during admission or
    while this lock was being acquired is seen here, and `stop` does not return while a dispatch that began before the request is still inside."""
    with contextlib.ExitStack() as stack:
        if epoch is None:
            stack.enter_context(owner_lock(repo, product))
            refuse_during_transfer(repo)
        else:
            stack.enter_context(fence(repo, product, epoch))
        yield not (mdir(repo, product) / "STOP").exists()


@contextlib.contextmanager
def outcome_section(repo, product):
    """The section in which a task's TERMINAL outcome is decided and written (O3-R5b): the mission's existing owner lock.  Normal collection and every explicit
    reconciliation pass through it, so the look at the ledger and the result file and the rows written from that look cannot interleave with another writer's.  The driver's
    fenced collection already holds the lock (the lock file is not re-entrant, so a holder is recognised and not waited for); any other caller takes it here."""
    if _holds_owner_lock(repo, product):
        yield
        return
    with owner_lock(repo, product):
        yield


# ---- ledger ------------------------------------------------------------------------------------------------------------------------------------------------------------------
def ledger_append(repo, product, event, **kw):
    p = mdir(repo, product) / "ledger.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": now(), "event": event, **kw}
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def ledger(repo, product):
    p = mdir(repo, product) / "ledger.jsonl"
    out = []
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


# ---- binding and task identity -------------------------------------------------------------------------------------------------------------------------------------------
def binding(repo, product, avatar_id):
    manifest = json.loads((Path(repo) / "manifests" / ("%s.json" % avatar_id)).read_text(encoding="utf-8"))
    prod, tag, sha = FIN.resolve_candidate(repo, manifest)
    inv = DI.inventory(repo, prod, None, sha)
    rev = hashlib.sha256(json.dumps(sorted((d["defect_id"], DI.criterion_sha256(d.get("closure_criterion"))) for d in inv["defects"]), sort_keys=True).encode()).hexdigest()[:16]
    lineages = sorted({d["lineage"] for d in inv["defects"]})
    return {"product": prod, "avatar_id": avatar_id, "tag": tag, "candidate_sha256": sha, "lineage": lineages[0] if lineages else None, "requirements_rev": rev,
            "mission_id": "m-" + hashlib.sha256((prod + "|" + (lineages[0] if lineages else "")).encode()).hexdigest()[:12]}


def task_id(b, action, defect_id, attempt_rev):
    h = hashlib.sha256("|".join([b["mission_id"], b["candidate_sha256"], b["requirements_rev"], action, str(defect_id), str(attempt_rev)]).encode()).hexdigest()[:16]
    return "mt-" + h


def host_locks(repo):
    """The REAL host-wide holders: the capacity-one Blender queue (blender_lock registry) and a running Unity Editor (any project).  Not per-avatar names."""
    held = {}
    try:
        from factory.avatar import blender_lock as BL
        hs = BL.holders(repo)
        if hs:
            held["blender"] = "blender_lock: %s" % ", ".join(str(h.get("label")) for h in hs)
    except Exception:                                                                     # noqa: BLE001 - an unreadable registry must not read as 'free'
        held["blender"] = "blender_lock registry unreadable"
    if os.name == "nt" and os.environ.get("AF_MISSION_NO_HOST_PROBE") != "1":
        try:
            out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq " + "Unity" + ".exe", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=15).stdout.lower()
            if ("unity" + ".exe") in out:
                held["unity"] = "a Unity Editor is running"
        except Exception:                                                                 # noqa: BLE001
            held["unity"] = "process list unreadable"
    return held


# ---- plan from status ----------------------------------------------------------------------------------------------------------------------------------------------------------
def plan_from_status(repo, b, status, led, cfg):
    """A plan document in the EXISTING schema: one task per dispatchable next_action, plus the ledger's knowledge of what already ran."""
    tasks = []
    lead_work = [dict(a) for a in status.get("next_actions", []) if a.get("dispatchable") is False]
    lead_ids = {a.get("defect_id") or a.get("obligation") for a in lead_work}
    executable_ids = {a.get("defect_id") or a.get("obligation") for a in status.get("next_actions", []) if a.get("dispatchable") is not False}
    done = {r["task_id"] for r in led if r["event"] == "collected" and r.get("status") == "done"}
    failed_n = {}                                              # per key: how many tasks already ended (collected, any status, or lost): the NEXT task for that key is a new revision
    for r in led:
        if r["event"] in ("worker_lost", "collected"):
            failed_n[r.get("key")] = failed_n.get(r.get("key"), 0) + 1
    running = {r["task_id"]: r for r in led if r["event"] == "launched"}
    for a in status.get("next_actions", []):
        if a.get("dispatchable") is False:
            continue
        action, did = a["action"], a.get("defect_id") or a.get("obligation")
        key = "%s|%s" % (action, did)
        arev = failed_n.get(key, 0)
        tid = task_id(b, action, did, arev)
        human = action == "RESOLVE_RECORDED_DISPOSITION"
        st = "ACCEPTED" if tid in done else "READY"
        if tid in running and tid not in done and alive(running[tid].get("worker")):
            st = "RUNNING"
        if human:
            st = "WAITING_HUMAN"
        res = ACTION_RESOURCE.get(action, "judge")
        resource = (cfg.get("resources") or {}).get(action) or res
        locks = [resource] if resource in HEAVY else []
        deps = [task_id(b, x["action"], x.get("defect_id"), failed_n.get("%s|%s" % (x["action"], x.get("defect_id")), 0)) for x in status.get("next_actions", [])
                if x.get("defect_id") in (a.get("unresolved_dependencies") or []) and x.get("defect_id") and x is not a]
        tasks.append({"task_id": tid, "avatar": b["avatar_id"], "mission": "%s %s" % (action, did), "priority": "P1", "depends_on": deps, "capabilities": ["python"], "read_or_write": "write",
                      "owned_paths": ["builds/_missions/%s/tasks/%s/" % (b["product"], tid)], "resource_profile": {"class": "HEAVY" if locks else "LIGHT", "locks": locks}, "backend": "claude",
                      "expected_outputs": ["builds/_missions/%s/tasks/%s/result.json" % (b["product"], tid)], "verification": ["mission: result.json validates"], "timeout": int(cfg.get("task_timeout", 3600)),
                      "human_boundary": human, "state": st, "_action": action, "_defect": did, "_key": key, "_attempt_rev": arev})
    # engineering requests (a missing handler / capability) become tasks for the Lead's worker, bounded; the request is cleared by an `engineering_done` event
    for r in led:
        if r["event"] != "engineering_requested":
            continue
        did = r.get("defect_id")
        if did in lead_ids and did not in executable_ids:
            continue                                                 # a historical missing-handler request cannot authorize dispatch of current Lead-only work
        if any(x["event"] == "engineering_done" and x.get("defect_id") == did and x["ts"] >= r["ts"] for x in led):
            continue
        if str(did or "").startswith("insp-") and "|" not in str(did):
            # 2026-11-03: an inspection-found record has no plan of its own (its views are repaired through the named
            # defect they belong to, and it is confirmed or withdrawn only by a fresh inspection of its obligation on
            # the current candidate).  Replaying it as a P0 ENGINEER task launched a plan worker that refuses it on
            # sight, every cycle, until the budget was gone.  It is reconciled by INSPECT, never engineered.
            continue
        key = "ENGINEER|%s" % did
        arev = failed_n.get(key, 0)
        tid = task_id(b, "ENGINEER", did, arev)
        st = "ACCEPTED" if tid in done else ("RUNNING" if tid in running and alive(running[tid].get("worker")) else "READY")
        tasks.append({"task_id": tid, "avatar": b["avatar_id"], "mission": "ENGINEER %s" % did, "priority": "P0", "depends_on": [], "capabilities": ["python"], "read_or_write": "write",
                      "owned_paths": ["builds/_missions/%s/tasks/%s/" % (b["product"], tid)], "resource_profile": {"class": "LIGHT", "locks": []}, "backend": "claude",
                      "expected_outputs": ["builds/_missions/%s/tasks/%s/result.json" % (b["product"], tid)], "verification": ["mission: result.json validates"], "timeout": int(cfg.get("task_timeout", 3600)),
                      "human_boundary": False, "state": st, "_action": "ENGINEER", "_defect": did, "_key": key, "_attempt_rev": arev})
    return {"schema_version": planmod.PLAN_SCHEMA_VERSION, "plan_id": b["mission_id"], "milestone": "AF-MISSION", "project_id": b["product"], "launchers": {"claude": "mission", "cursor": "mission"}, "tasks": tasks, "lead_work": lead_work}


def detached(args, cwd, stdout=None):
    """Start a process that is NOT a child of the caller (so killing the caller's process tree cannot take it with it) and return its pid.  Windows: PowerShell Start-Process (the intermediate exits at once);
    elsewhere a new session."""
    if os.name != "nt":
        return subprocess.Popen(args, cwd=cwd, stdout=stdout or subprocess.DEVNULL, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True).pid

    def q(a):
        return "'" + str(a).replace("'", "''") + "'"
    argl = ",".join(q(a) for a in args[1:])
    cmd = "(Start-Process -FilePath %s -ArgumentList %s -WorkingDirectory %s -WindowStyle Hidden -PassThru).Id" % (q(args[0]), argl, q(cwd))
    out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True, timeout=60)
    return int(out.stdout.strip().splitlines()[-1])


# ---- tasks: launch, collect ----------------------------------------------------------------------------------------------------------------------------------------------------
def tdir(repo, product, tid):
    return mdir(repo, product) / "tasks" / tid


def launch(repo, b, t, cfg):
    d = tdir(repo, b["product"], t["task_id"])
    d.mkdir(parents=True, exist_ok=True)
    spec = {"schema": SCHEMA, "task_id": t["task_id"], "mission_id": b["mission_id"], "product": b["product"], "avatar_id": b["avatar_id"], "lineage": b["lineage"], "candidate_sha256": b["candidate_sha256"],
            "requirements_rev": b["requirements_rev"], "action": t["_action"], "defect_id": t["_defect"], "attempt_rev": t["_attempt_rev"], "task_dir": str(d)}
    timeout = float(t.get("timeout") or cfg.get("task_timeout", 3600))
    spec["timeout_s"], spec["deadline_epoch"] = timeout, time.time() + timeout      # audit 2026-11-12 O3: the deadline is durable (spec + ledger), so any later driver can tell the task is overdue
    jwrite(d / "spec.json", spec)
    ledger_append(repo, b["product"], "launch_intent", task_id=t["task_id"], key=t["_key"])        # written BEFORE the process exists: a driver that dies between the two is reconciled from the task dir
    pid = detached([sys.executable, "-m", "tools.af.mission_worker", str(d / "spec.json"), str(repo)], cwd=str(REPO))
    ledger_append(repo, b["product"], "launched", task_id=t["task_id"], key=t["_key"], worker=ident(pid), candidate_sha256=b["candidate_sha256"], requirements_rev=b["requirements_rev"], attempt_rev=t["_attempt_rev"],
                  timeout_s=timeout, deadline_epoch=spec["deadline_epoch"])
    return pid


def apply_result(repo, b, t, result):
    """Validate a worker's result and apply its events to the SAME store, once."""
    from tools.phase import repair_cycle as RC
    applied = []
    for ev in result.get("events") or []:
        applied.append(RC.append_event(ev, repo=repo).get("id"))
    return applied


def adopt(repo, b, led):
    """Reconcile launches the ledger does not know: a task dir with a live worker.json (the worker writes its own identity first) but no `launched` event is ADOPTED, never launched again."""
    known = {r["task_id"] for r in led if r["event"] == "launched"}
    for r in led:
        if r["event"] == "launch_intent" and r["task_id"] not in known:
            w = jread(tdir(repo, b["product"], r["task_id"]) / "worker.json")
            if w and alive(w):
                ledger_append(repo, b["product"], "launched", task_id=r["task_id"], key=r.get("key"), worker={"pid": w["pid"], "proc_start": w["proc_start"]}, adopted=True,
                              candidate_sha256=b["candidate_sha256"], requirements_rev=b["requirements_rev"])
                known.add(r["task_id"])
            elif (tdir(repo, b["product"], r["task_id"]) / "result.json").is_file():
                ledger_append(repo, b["product"], "launched", task_id=r["task_id"], key=r.get("key"), worker=w or {}, adopted=True)
                known.add(r["task_id"])
            elif not any(x["event"] == "worker_lost" and x["task_id"] == r["task_id"] for x in led):
                deadline = _deadline(repo, b["product"], r["task_id"], {})
                if w and w.get("pid") and deadline is not None and time.time() > deadline:
                    # the worker DID start (it wrote its identity), its deadline has passed, and it is gone without a result: what it did is unknown (O3-R1)
                    ledger_append(repo, b["product"], "worker_lost", task_id=r["task_id"], key=r.get("key"), worker=w, status="lost", after_overdue=False, unknown_outcome=True, deadline_epoch=deadline,
                                  detail="intent without a live worker; the worker had started and its deadline has passed: outcome unknown; no automatic retry until it is reconciled")
                else:
                    ledger_append(repo, b["product"], "worker_lost", task_id=r["task_id"], key=r.get("key"), worker=w, status="lost", detail="intent without a live worker")


def collect(repo, b, led, cfg):
    """Collect every finished task whose result file exists and was not collected yet (idempotent); detect dead workers with no result and record them.  Always inside the
    mission's outcome section (O3-R5b): the driver's fence already holds it, an unfenced caller takes it here, and the ledger is read INSIDE it."""
    with outcome_section(repo, b["product"]):
        return _collect(repo, b, ledger(repo, b["product"]), cfg)


def _collect(repo, b, led, cfg):
    adopt(repo, b, led)
    led = ledger(repo, b["product"])
    out = []
    launched = {r["task_id"]: r for r in led if r["event"] == "launched"}
    collected = {r["task_id"] for r in led if r["event"] == "collected"}
    lost = {(r["task_id"]) for r in led if r["event"] == "worker_lost"}
    overdue = {r["task_id"] for r in led if r["event"] == "overdue"}
    for tid, rec in launched.items():
        if tid in collected:
            continue
        d = tdir(repo, b["product"], tid)
        # O3-R4: liveness is read BEFORE the result.  An executor publishes its result and then exits, so one seen gone here has already published whatever it will ever
        # publish, and the read below sees it; the earlier order (result, then liveness) let a result arrive between the two looks and be skipped while the rest of the
        # cycle planned and dispatched the same task id again.
        gone = not alive(rec.get("worker"))
        # O3-R5: three different facts, never one `None`.  ABSENT (no file), UNREADABLE (the file is there and the operating system refused the read: a sharing lock, a
        # scanner, a permission) and MALFORMED (the bytes WERE read and are not a result).  Only bytes that were actually read can decide an outcome.
        kind, res = _settled_result(d / "result.json")
        if kind == "absent" and gone and (d / "result.json").exists():
            kind, res = _settled_result(d / "result.json")             # O3-R4's second look, kept: present after being read as absent is consumed NOW, never recorded as a loss
        if kind == "unreadable":
            # The read failed; nothing is known about what the task did.  No terminal row, no worker loss, no retry: the task stays pending (collection_pending keeps its
            # slot) and is read again at the next look.  Recorded ONCE, so a lasting error is visible without filling the ledger.
            if not any(r["event"] == "result_unreadable" and r["task_id"] == tid for r in led):
                ledger_append(repo, b["product"], "result_unreadable", task_id=tid, key=rec.get("key"), error=res, executor_gone=gone,
                              detail="the result file exists and could not be read; this is not an outcome: nothing is recorded as failed or lost and nothing is retried until it is read or reconciled")
            res = None
        elif kind == "malformed":
            if gone:
                # read successfully, not a result, and its executor is gone so it will never be rewritten: a finished task with an unusable result, recorded once
                ledger_append(repo, b["product"], "collected", task_id=tid, key=rec.get("key"), status="failed", malformed=True,
                              detail="result file is malformed (it was read; it is not a JSON object) after its executor ended: %s" % res)
                out.append((tid, "failed"))
                continue
            res = None                                                  # its executor is still running and may yet publish a proper result
        elif kind == "ok" and any(r["event"] == "result_unreadable" and r["task_id"] == tid for r in led):
            ledger_append(repo, b["product"], "result_read_after_unreadable", task_id=tid, key=rec.get("key"), detail="the result that could not be read earlier was read now and is processed once")
        if res is not None and not any(r["event"] == "late_result" and r["task_id"] == tid for r in led):
            deadline = _deadline(repo, b["product"], tid, rec)
            try:
                published = (d / "result.json").stat().st_mtime
            except OSError:
                published = None
            # late = seen overdue by a supervisor, OR (O3-R1) the result file itself was published after the recorded deadline, whether or not anyone was watching
            if tid in overdue or (deadline is not None and published is not None and published > deadline):
                ledger_append(repo, b["product"], "late_result", task_id=tid, key=rec.get("key"), observed_overdue=tid in overdue,
                              detail="the task wrote its result after its deadline; it is collected once, as what actually happened")
        if res is not None:
            if res.get("task_id") != tid:
                ledger_append(repo, b["product"], "collected", task_id=tid, key=rec.get("key"), status="failed", detail="result names another task")
                out.append((tid, "failed"))
                continue
            try:
                if res.get("status") is None:
                    raise ValueError("the handler returned no status")
                if res.get("status") == "done" and not (res.get("events") or res.get("produced")):
                    # a handler that reports success must show what it produced; an empty result is not progress and never counts as done
                    ledger_append(repo, b["product"], "collected", task_id=tid, key=rec.get("key"), status="no_progress", detail=str(res.get("detail", ""))[:400])
                    out.append((tid, "no_progress"))
                    continue
                ids = apply_result(repo, b, None, res)
                if res.get("successor_avatar") and (Path(repo) / "manifests" / ("%s.json" % res["successor_avatar"])).is_file():
                    ledger_append(repo, b["product"], "rebound_avatar", avatar_id=res["successor_avatar"], previous=b["avatar_id"], task_id=tid, detail=str(res.get("detail", ""))[:300])
                if res.get("status") == "needs_engineering":
                    ledger_append(repo, b["product"], "engineering_requested", defect_id=res.get("defect_id") or rec.get("key", "|").split("|")[-1], detail=str(res.get("detail", ""))[:400], task_id=tid)
                ledger_append(repo, b["product"], "collected", task_id=tid, key=rec.get("key"), status=res.get("status", "done"), event_ids=ids, detail=str(res.get("detail", ""))[:400])
                if str(rec.get("key", "")).startswith("ENGINEER|") and res.get("status", "done") == "done":
                    ledger_append(repo, b["product"], "engineering_done", defect_id=str(rec["key"]).split("|", 1)[1], task_id=tid)
                out.append((tid, res.get("status", "done")))
            except Exception as exc:                                                       # noqa: BLE001
                ledger_append(repo, b["product"], "collected", task_id=tid, key=rec.get("key"), status="failed", detail="result refused: %s" % exc)
                out.append((tid, "failed"))
        elif kind == "unreadable":
            pass                                                        # a result exists: neither a loss nor (for this look) an overdue executor
        elif gone and tid not in lost:
            deadline = _deadline(repo, b["product"], tid, rec)
            if tid in overdue or (deadline is not None and time.time() > deadline):
                # The executor is gone without a result and its deadline has passed: what it did is unknown.  That holds whether or not a supervisor ever saw it overdue
                # (O3-R1: it may have run past its deadline and ended between two looks, or while no driver was running); when it ended cannot be established afterwards,
                # so the durable deadline decides.  It is not re-run automatically (reconcile_overdue records the Lead's look first).
                ledger_append(repo, b["product"], "worker_lost", task_id=tid, key=rec.get("key"), worker=rec.get("worker"), status="lost", after_overdue=tid in overdue, unknown_outcome=True,
                              deadline_epoch=deadline, detail="the executor ended without a result and its deadline has passed: outcome unknown; no automatic retry until it is reconciled")
            else:
                ledger_append(repo, b["product"], "worker_lost", task_id=tid, key=rec.get("key"), worker=rec.get("worker"), status="lost")
            out.append((tid, "lost"))
        elif tid not in overdue and tid not in lost:
            deadline = _deadline(repo, b["product"], tid, rec)
            if deadline is not None and time.time() > deadline:
                # the executor is still alive past its deadline.  It is NOT killed (it may be an application in the middle of a save) and NOT replaced: it keeps its slot and its lock.
                ledger_append(repo, b["product"], "overdue", task_id=tid, key=rec.get("key"), worker=rec.get("worker"), deadline_epoch=deadline, overdue_by_s=round(time.time() - deadline, 1),
                              detail="the executor is still running past its deadline; it was not stopped and nothing was launched in its place; its outcome is unknown until it writes a result or ends")
                out.append((tid, "overdue"))
    return out


def read_result(path):
    """(kind, value) for a result file, keeping apart what `jread` folds into one None (O3-R5):
         ("absent", None)        there is no file
         ("ok", dict)            read and parsed
         ("malformed", why)      the bytes were READ and are not a JSON object
         ("unreadable", why)     the file is there and the read itself failed (sharing violation, permission, I/O error): nothing is known about its content"""
    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return "absent", None
    except OSError as exc:
        return "unreadable", "%s errno=%s winerror=%s" % (type(exc).__name__, exc.errno, getattr(exc, "winerror", None))
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError as exc:                                                             # UnicodeDecodeError is a ValueError
        return "malformed", str(exc)[:200]
    if not isinstance(doc, dict):
        return "malformed", "top level is %s, not an object" % type(doc).__name__
    return "ok", doc


def _settled_result(path, tries=5, every=0.05):
    """read_result, repeated a bounded number of times while the read itself fails (a very short sharing error clears within this look).  A read that still fails is
    returned as "unreadable": the bound ends the WAIT, it never turns into an outcome."""
    kind, val = read_result(path)
    for _ in range(tries - 1):
        if kind != "unreadable":
            break
        time.sleep(every)
        kind, val = read_result(path)
    return kind, val


def unreadable_results(repo, product, led=None) -> dict:
    """{task id: {since, error, key}} of every task whose result file was found unreadable and whose outcome is still not processed (no `collected`, no `worker_lost`)"""
    led = ledger(repo, product) if led is None else led
    done = {r["task_id"] for r in led if r["event"] in ("collected", "worker_lost")}
    return {r["task_id"]: {"since": r.get("ts"), "error": r.get("error"), "key": r.get("key")} for r in led if r["event"] == "result_unreadable" and r["task_id"] not in done}


def reconcile_unreadable_result(repo, product, task_id, by, note):
    """The Lead's explicit close of a task whose result file CANNOT be read and whose executor has ended: the only way an unread result becomes a terminal row.  It records
    who looked and what was found, then one `collected` row with status `failed`; the next revision of the work may then run inside the existing budgets.  Refused while the
    executor is alive, when the file is readable now (the next look collects it) and when there is no file."""
    if not str(by or "").strip() or len(str(note or "").strip()) < 20:
        raise ValueError("a reconciliation names who looked and says what was found")
    # O3-R5b: eligibility is read and the terminal rows are written inside the SAME section normal collection uses.  Whatever another caller (the driver's collection, a
    # second reconciliation) finalized before this one entered is seen here, and this one refuses; nothing can be finalized by anyone else between the look and the rows.
    with outcome_section(repo, product):
        refuse_during_transfer(repo)
        return _reconcile_unreadable_result(repo, product, task_id, by, note)


def _reconcile_unreadable_result(repo, product, task_id, by, note):
    led = ledger(repo, product)
    launched = {r["task_id"]: r for r in led if r["event"] == "launched"}
    if task_id not in launched:
        raise ValueError("%s is not a launched task of this mission" % task_id)
    if any(r["event"] in ("collected", "worker_lost") and r["task_id"] == task_id for r in led):
        raise ValueError("%s already has a recorded outcome: nothing to reconcile" % task_id)
    if alive(launched[task_id].get("worker")):
        raise ValueError("the executor of %s is still running: nothing to reconcile yet, and it is not stopped from here" % task_id)
    kind, why = _settled_result(tdir(repo, product, task_id) / "result.json")
    if kind != "unreadable":
        raise ValueError("the result of %s is %s now, not unreadable: the next collection look handles it" % (task_id, kind))
    key = launched[task_id].get("key")
    ledger_append(repo, product, "result_unreadable_reconciled", task_id=task_id, key=key, by=str(by)[:120], note=str(note)[:500], error=why)
    return ledger_append(repo, product, "collected", task_id=task_id, key=key, status="failed", reconciled_unreadable=True,
                         detail="result file unreadable (%s); closed by explicit reconciliation, not by a read timeout" % why)


def collection_pending(repo, product, led=None) -> dict:
    """{task id: why} of every launched task whose outcome has NOT been processed yet: no `collected` row and no `worker_lost` row.  Such a task id is never dispatched again
    (O3-R4): either its result file is waiting to be collected, or its executor has not been accounted for.  Derived from the ledger and the task directory, so it holds for
    any way a collection pass can miss a result, not only the one ordering that was reproduced."""
    led = ledger(repo, product) if led is None else led
    done = {r["task_id"] for r in led if r["event"] in ("collected", "worker_lost")}
    out = {}
    for r in led:
        if r["event"] not in ("launched", "launch_intent") or r["task_id"] in done or r["task_id"] in out:
            continue
        tid = r["task_id"]
        out[tid] = "its result is published and not collected yet" if (tdir(repo, product, tid) / "result.json").is_file() else "its launch is recorded and its outcome is not"
    return out


def _deadline(repo, product, tid, rec):
    """the task's recorded deadline: from its `launched` row, else from its spec (an adopted launch); None for a task launched before deadlines were recorded (never guessed)"""
    d = rec.get("deadline_epoch")
    if not isinstance(d, (int, float)):
        d = (jread(tdir(repo, product, tid) / "spec.json") or {}).get("deadline_epoch")
    return float(d) if isinstance(d, (int, float)) else None


def _ts_epoch(row):
    try:
        return datetime.fromisoformat(row["ts"]).timestamp()
    except (KeyError, TypeError, ValueError):
        return None


def unknown_outcomes(repo, product, led=None) -> dict:
    """{task id: key} of every task whose executor is GONE WITHOUT A RESULT AFTER ITS DEADLINE (reconciled ones included).  Derived from durable evidence, never from whether
    a supervisor happened to be watching (O3-R1): the recorded deadline (ledger row or the task's spec), the absence of a collected result, and the executor's process identity.
      * a `worker_lost` row that says so (after_overdue / unknown_outcome), or any `worker_lost` row of a worker that had started and was recorded after the task's deadline
        (rows written before this rule carry no flag);
      * a launched task nobody has looked at yet: no result file, executor not alive, deadline passed (a driver that is down has recorded nothing)."""
    led = ledger(repo, product) if led is None else led
    launched = {r["task_id"]: r for r in led if r["event"] == "launched"}
    collected = {r["task_id"] for r in led if r["event"] == "collected"}
    lost = {r["task_id"] for r in led if r["event"] == "worker_lost"}
    out = {}
    for r in led:
        if r["event"] != "worker_lost" or r["task_id"] in collected:
            continue
        tid = r["task_id"]
        flagged = bool(r.get("after_overdue") or r.get("unknown_outcome"))
        if not flagged and (r.get("worker") or {}).get("pid"):
            deadline, ts = _deadline(repo, product, tid, launched.get(tid) or {}), _ts_epoch(r)
            flagged = deadline is not None and ts is not None and ts > deadline
        if flagged:
            out[tid] = r.get("key")
    for tid, rec in launched.items():
        if tid in collected or tid in lost or tid in out:
            continue
        deadline = _deadline(repo, product, tid, rec)
        if deadline is not None and time.time() > deadline and not alive(rec.get("worker")) and not (tdir(repo, product, tid) / "result.json").is_file():
            out[tid] = rec.get("key")
    return out


def overdue_state(repo, product, led=None) -> dict:
    """{running: [task ids past their deadline and still alive], unreconciled: {key: task id} (executor gone without a result after its deadline, not yet reconciled)}, joined
    against the recorded deadlines and live process identity"""
    led = ledger(repo, product) if led is None else led
    launched = {r["task_id"]: r for r in led if r["event"] == "launched"}
    collected = {r["task_id"] for r in led if r["event"] == "collected"}
    lost = {r["task_id"] for r in led if r["event"] == "worker_lost"}
    seen = {r["task_id"] for r in led if r["event"] == "overdue"}
    reconciled = {r["task_id"] for r in led if r["event"] == "overdue_reconciled"}
    running = []
    for tid, rec in launched.items():
        if tid in collected or tid in lost or not alive(rec.get("worker")):
            continue
        deadline = _deadline(repo, product, tid, rec)
        if tid in seen or (deadline is not None and time.time() > deadline):
            running.append(tid)
    unreconciled = {key: tid for tid, key in unknown_outcomes(repo, product, led).items() if tid not in reconciled}
    return {"running": running, "unreconciled": unreconciled}


def reconcile_overdue(repo, product, task_id, by, note):
    """The Lead's record that a task whose executor ended without a result after its deadline has been LOOKED AT (what it left behind, whether anything must be undone).  Only
    then may the mission launch the next revision of that work, inside the existing retry budget.  Refused while the executor is still alive, and for a task that is not in that state."""
    if not str(by or "").strip() or len(str(note or "").strip()) < 20:
        raise ValueError("a reconciliation names who looked and says what was found")
    led = ledger(repo, product)
    launched = {r["task_id"]: r for r in led if r["event"] == "launched"}
    if alive((launched.get(task_id) or {}).get("worker")):
        raise ValueError("the executor of %s is still running: there is nothing to reconcile yet, and it is not stopped from here" % task_id)
    if any(r["event"] == "collected" and r["task_id"] == task_id for r in led):
        raise ValueError("%s wrote a result and was collected: nothing to reconcile" % task_id)
    if any(r["event"] == "overdue_reconciled" and r["task_id"] == task_id for r in led):
        raise ValueError("%s is already reconciled" % task_id)
    unknown = unknown_outcomes(repo, product, led)
    if task_id not in unknown:
        raise ValueError("%s is not a task whose executor ended without a result after its deadline" % task_id)
    return ledger_append(repo, product, "overdue_reconciled", task_id=task_id, key=unknown[task_id], by=str(by)[:120], note=str(note)[:500])


def _since_resume(led):
    last = max([i for i, r in enumerate(led) if r["event"] == "mission_resumed"] or [-1])
    return led[last + 1:]


def budget_state(cfg, led):
    """{launched, ceiling, remaining, bands[{above, upto, allowed_actions, excluded_avatars}]}.  The launch ceiling is the configured base plus every logged extension; an extension may instead state an
    ABSOLUTE ceiling (it never lowers one, and the historical launch count is never reset), and may RESTRICT the launches it pays for to named action types and exclude avatars (`allowed_actions`:
    "INSPECT" or "ENGINEER:<glob on the task's target>"; `excluded_avatars`).  A restricted extension pays only for what it names."""
    n = sum(1 for r in led if r["event"] == "launched")
    ceiling = int(cfg.get("max_total_launches", 400))
    bands = []
    for r in led:
        if r["event"] != "budget_extended":
            continue
        before = ceiling
        if r.get("absolute_ceiling") is not None:
            ceiling = max(ceiling, int(r["absolute_ceiling"]))
        else:
            ceiling += int(r.get("launches", 0))
        if ceiling > before and (r.get("allowed_actions") or r.get("excluded_avatars")):
            bands.append({"above": before, "upto": ceiling, "allowed_actions": list(r.get("allowed_actions") or []), "excluded_avatars": list(r.get("excluded_avatars") or [])})
    return {"launched": n, "ceiling": ceiling, "remaining": max(0, ceiling - n), "bands": bands}


def launch_refusal(cfg, led, task, avatar_id):
    """Why THIS task may not be launched NOW, or None.  Evaluated before every single launch against the ledger as it then is, so a batch can never overshoot the ceiling (711 launches against 710 happened
    because the budget was checked once per cycle and the whole frontier was then launched) and a restricted allowance is spent only on what it was granted for."""
    import fnmatch
    st = budget_state(cfg, led)
    if st["launched"] >= st["ceiling"]:
        return "%d task launches reached the mission budget" % st["launched"]
    for band in st["bands"]:
        if band["above"] <= st["launched"] < band["upto"]:
            if avatar_id in band["excluded_avatars"]:
                return "the remaining %d launches are not granted for %s" % (st["remaining"], avatar_id)
            if band["allowed_actions"]:
                action, target = task.get("_action"), str(task.get("_defect") or "")
                ok = False
                for a in band["allowed_actions"]:
                    name, _, pat = str(a).partition(":")
                    if name == action and (not pat or fnmatch.fnmatch(target, pat)):
                        ok = True
                if not ok:
                    return "the remaining %d launches are granted only for %s; %s %s is not one of them" % (st["remaining"], ", ".join(band["allowed_actions"]), action, target)
    return None


def _budget(cfg, led):
    """Mission-level bounds on total work (not per task): launches and wall time since the mission started.  Returns a reason string or None."""
    st = budget_state(cfg, led)
    n = st["launched"]
    if n >= st["ceiling"]:
        return "%d task launches reached the mission budget" % n
    started = next((r for r in led if r["event"] == "mission_started"), None)
    hrs = cfg.get("max_hours")
    if hrs and started:
        t0 = datetime.fromisoformat(started["ts"]).timestamp()
        resumed = [datetime.fromisoformat(r["ts"]).timestamp() for r in led if r["event"] == "mission_resumed"]
        base = max([t0] + resumed)                              # an explicit resume grants a fresh window (but never resets the launch count)
        if time.time() - base > float(hrs) * 3600:
            return "%.1f h reached the mission time budget" % hrs
    return None


def _link_engineering(plan, led):
    """A task whose last result was `needs_engineering` WAITS for the ENGINEER task that was requested for it (a dependency edge in the one plan); relaunching it every cycle would only repeat the same refusal.  Once the engineering
    task is done (or the request cleared) the dependent runs again; if that engineering is exhausted, the dependent is rejected with it."""
    eng = {}
    for t in plan["tasks"]:
        if t["_action"] == "ENGINEER":
            eng[t["_defect"]] = t
    req = {r["task_id"]: r for r in led if r["event"] == "engineering_requested" and r.get("task_id")}
    last = {}
    for r in led:
        if r["event"] == "collected":
            last[r.get("key")] = r
    for t in plan["tasks"]:
        if t["_action"] == "ENGINEER" or t["state"] != "READY":
            continue
        c = last.get(t["_key"])
        if not c or c.get("status") != "needs_engineering":
            continue
        rq = req.get(c.get("task_id"))
        et = eng.get(rq.get("defect_id")) if rq else None
        if et is not None and et["state"] not in ("ACCEPTED",):
            t["depends_on"] = list(t.get("depends_on") or []) + [et["task_id"]]


def _defect_of(r):
    d = r.get("defect_id")
    if d:
        return d
    k = r.get("key") or ""
    return k.split("|", 1)[1] if "|" in k else None


def _input_fp(repo, product, did, b, cfg):
    """What would make another attempt at this defect DIFFERENT: the candidate bytes plus whatever the product says changed (its authored plan for the defect, activated adapters, the handler implementation).  config `input_fingerprint` = "module:function"."""
    base = b["candidate_sha256"]
    target = cfg.get("input_fingerprint")
    if target:
        mod, fn = target.split(":")
        try:
            return hashlib.sha256((base + "|" + str(getattr(importlib.import_module(mod), fn)(repo, product, did, b))).encode()).hexdigest()[:16]
        except Exception as exc:                                                          # noqa: BLE001
            return hashlib.sha256((base + "|fp-error|" + str(exc)).encode()).hexdigest()[:16]
    return hashlib.sha256(base.encode()).hexdigest()[:16]


def _windows(repo, product, b, led, cfg, plan_ids=()):
    """Per defect, the ledger events since its inputs LAST CHANGED.  The retry counters (engineering requests, stalls, worker losses) are scoped to a window, so they are never reset by a resume or a raised limit: only a changed
    input (new candidate, an authored plan entry, an activated adapter, a revised handler) opens a new window, and that is recorded."""
    ids = {d for d in plan_ids if d} | {_defect_of(r) for r in led if _defect_of(r)}
    marks = {}
    for i, r in enumerate(led):
        if r["event"] == "inputs_changed":
            marks[r["defect_id"]] = (i, r.get("fp"))
    out = {}
    for did in ids:
        fp = _input_fp(repo, product, did, b, cfg)
        last = marks.get(did)
        if (last is None and any(_defect_of(r) == did for r in led)) or (last is not None and last[1] != fp):
            # one row per CHANGE of the fingerprint: the earlier rows (attempts, requests, the previous window's exhaustion) stay in the ledger and are only no longer counted
            ledger_append(repo, product, "inputs_changed", defect_id=did, fp=fp, previous=last[1] if last else None)
            led = ledger(repo, product)
            marks[did] = (len(led) - 1, fp)
        start = marks.get(did, (-1, None))[0]
        out[did] = [r for j, r in enumerate(led) if j > start and _defect_of(r) == did]
    return out


def _exhausted(repo, product, win, cfg):
    lim = int(cfg.get("max_engineering", 3))
    ex = set()
    for did, ev in win.items():
        if sum(1 for r in ev if r["event"] == "engineering_requested") > lim:
            ex.add(did)
    for did in ex:
        if not any(r["event"] == "exhausted" for r in win[did]):          # once per input window of the defect (the last-200-rows check let the same row be appended again and again on a long ledger)
            ledger_append(repo, product, "exhausted", defect_id=did, detail="engineering requests exceeded %d with unchanged inputs; this defect and its dependents stop, independent work continues" % lim)
    return ex


def _unchanged_refusals(repo, product, plan, win, cfg):
    """A task whose last result (inside its defect's current input window) was `needs_engineering`, and whose engineering has since reported done WITHOUT changing anything the task consumes, would only be
    refused again: it is held (REJECTED for this plan) and recorded once.  Only a changed input -- a new candidate, an authored plan entry, an activated adapter or measurer -- opens a new window and revives it.
    Applies to products that declare an `input_fingerprint`; without one nothing says what a task consumes, and the older rule (bounded by max_engineering) stands."""
    if not cfg.get("input_fingerprint"):
        return []
    held = []
    for t in plan["tasks"]:
        if t["_action"] == "ENGINEER" or t["state"] != "READY":
            continue
        ev = win.get(t["_defect"], [])
        last_i = max([i for i, r in enumerate(ev) if r["event"] == "collected" and r.get("key") == t["_key"]] or [-1])
        if last_i < 0 or ev[last_i].get("status") != "needs_engineering":
            continue
        if not any(r["event"] == "engineering_done" for r in ev[last_i + 1:]):
            continue                                                       # the engineering is still owed: _link_engineering makes the task wait for it
        t["state"] = "REJECTED"
        held.append(t["_key"])
        if not any(r["event"] == "unchanged_refusal" and r.get("key") == t["_key"] for r in ev):
            ledger_append(repo, product, "unchanged_refusal", defect_id=t["_defect"], key=t["_key"],
                          detail="the engineering asked for by this task reported done, but nothing the task consumes changed; the same refusal is not dispatched again")
    return held


def _hold_stalled(repo, product, plan, win, cfg):
    """A handler that reports 'done' (or nothing) while the SAME action stays unresolved is not progress.  After `max_unresolved` such results (within the defect's input window) the task is held and ONE bounded engineering
    request asks for a reassessment."""
    lim = int(cfg.get("max_unresolved", 3))
    appended = False
    for t in plan["tasks"]:
        if t["_action"] == "ENGINEER" or t["state"] != "READY":
            continue
        ev = win.get(t["_defect"], [])
        last_eng = max([r["ts"] for r in ev if r["event"] == "engineering_done"] or [""])
        n = sum(1 for r in ev if r["event"] == "collected" and r.get("key") == t["_key"] and r.get("status") in ("done", "no_progress") and r["ts"] > last_eng)
        if n < lim:
            continue
        t["state"] = "REJECTED"
        asked = any(r["event"] == "engineering_requested" and r["ts"] > last_eng for r in ev)
        if not asked:
            ledger_append(repo, product, "stalled", key=t["_key"], unresolved_results=n)
            ledger_append(repo, product, "engineering_requested", defect_id=t["_defect"], detail="%s returned %d results without resolving it: reassess the cause" % (t["_action"], n), reason="stalled")
            appended = True
    return appended


# ---- one cycle -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def cycle(repo, product, avatar_id, cfg=None, launcher=launch, epoch=None):
    """collect -> status -> plan -> (existing) frontier -> launch -> (existing) termination.  Returns {state, ...}."""
    cfg = cfg or config(repo, product)
    b = binding(repo, product, avatar_id)
    prev = jread(mdir(repo, product) / "mission.json") or {}
    if prev and (prev.get("candidate_sha256") != b["candidate_sha256"] or prev.get("requirements_rev") != b["requirements_rev"]):
        ledger_append(repo, product, "rebound", old={k: prev.get(k) for k in ("candidate_sha256", "requirements_rev")}, new={k: b[k] for k in ("candidate_sha256", "requirements_rev")})
    jwrite(mdir(repo, product) / "mission.json", {**b, "schema": SCHEMA, "config": {k: cfg[k] for k in DEFAULTS if k in cfg}})
    led = ledger(repo, product)
    with fence(repo, product, epoch):
        collected = collect(repo, b, led, cfg)
    led = ledger(repo, product)
    status = FIN.finish_status(repo, b["product"], b["candidate_sha256"], tag=b["tag"])
    if status["state"] == FIN.COMPLETE:
        return {"state": "COMPLETE", "binding": b, "collected": collected, "status": status}
    win = _windows(repo, product, b, led, cfg, plan_ids=[x.get("defect_id") or x.get("obligation") for x in status.get("next_actions", [])])
    budget = _budget(cfg, led)
    if budget:
        return {"state": "BUDGET_EXHAUSTED", "binding": b, "collected": collected, "detail": budget}
    exhausted = _exhausted(repo, product, win, cfg)
    plan = plan_from_status(repo, b, status, led, cfg)
    for t in plan["tasks"]:
        if t["_defect"] in exhausted and t["state"] in ("READY", "BLOCKED"):
            t["state"] = "REJECTED"                                      # the exhausted defect stops; everything independent of it keeps going
    if _hold_stalled(repo, product, plan, win, cfg):                      # a new engineering request was just recorded: derive the plan again so its ENGINEER task exists this cycle (a plan without it would read as 'nothing left')
        led = ledger(repo, product)
        win = _windows(repo, product, b, led, cfg)
        exhausted = _exhausted(repo, product, win, cfg)
        plan = plan_from_status(repo, b, status, led, cfg)
        for t in plan["tasks"]:
            if t["_defect"] in exhausted and t["state"] in ("READY", "BLOCKED"):
                t["state"] = "REJECTED"
        _hold_stalled(repo, product, plan, win, cfg)
    # a task that exhausted its worker restarts is REJECTED (a Lead decision, never silently re-run forever)
    for t in plan["tasks"]:
        ev = win.get(t["_defect"], [])
        lost_n = sum(1 for r in ev if r["event"] in ("worker_lost",) and r.get("key") == t["_key"]) + sum(1 for r in ev if r["event"] == "collected" and r.get("key") == t["_key"] and r.get("status") in ("failed", "no_progress"))
        if lost_n > int(cfg["max_worker_restarts"]) and t["state"] == "READY":
            t["state"] = "REJECTED"
    od = overdue_state(repo, product)
    for t in plan["tasks"]:
        if t["_key"] in od["unreconciled"] and t["state"] in ("READY", "BLOCKED"):
            t["state"] = "REJECTED"                                      # its previous executor went overdue and ended without a result: no automatic retry (reconcile_overdue first)
    pending = collection_pending(repo, product)
    for t in plan["tasks"]:
        if t["task_id"] in pending and t["state"] in ("READY", "BLOCKED"):
            # O3-R4: this exact task id (same attempt revision) was already launched and its outcome is not processed.  It keeps its slot and is NOT dispatched again; the
            # next cycle collects it, and any retry is then the next revision inside the existing budgets.
            t["state"] = "RUNNING"
            if not any(r["event"] == "collection_pending" and r.get("task_id") == t["task_id"] for r in ledger(repo, product)):
                ledger_append(repo, product, "collection_pending", task_id=t["task_id"], key=t["_key"], attempt_rev=t["_attempt_rev"], detail=pending[t["task_id"]])
    _unchanged_refusals(repo, product, plan, _windows(repo, product, b, ledger(repo, product), cfg), cfg)
    _link_engineering(plan, ledger(repo, product))
    caps = {"worker_slots": int(cfg["worker_slots"]), "live_workers": sum(1 for t in plan["tasks"] if t["state"] == "RUNNING"), "heavy_slots": int(cfg["heavy_slots"]),
            "live_heavy": sum(1 for t in plan["tasks"] if t["state"] == "RUNNING" and t["resource_profile"]["class"] == "HEAVY"), "backends": {"claude": True, "cursor": True}, "locks_held": host_locks(repo)}
    front = planmod.frontier(plan, caps)
    launched, refused = [], []
    for t in front["chosen_tasks"]:
        if (mdir(repo, product) / "STOP").exists():
            break                                                        # a stop requested while this cycle was already running: nothing more is launched (O3; the driver records the stop at its next look)
        why = launch_refusal(cfg, ledger(repo, product), t, b["avatar_id"])       # the allowance is reserved launch by launch (the ledger is re-read: each launch just made is counted)
        if why:
            refused.append((t["task_id"], why))
            code = "budget" if "reached the mission budget" in why else ("avatar" if "not granted for" in why else "action")
            if not any(r["event"] == "launch_refused" and r.get("key") == t["_key"] and r.get("code") == code for r in ledger(repo, product)):      # once per task and kind of refusal (the text carries a changing count)
                ledger_append(repo, product, "launch_refused", task_id=t["task_id"], key=t["_key"], code=code, detail=why)
            continue
        with dispatch_gate(repo, product, epoch) as may:       # a superseded driver raises Fenced here and launches nothing
            if not may:
                # the stop request arrived after the check above (during admission, or while the lock was being acquired): the admitted task is NOT dispatched (O3-R2)
                ledger_append(repo, product, "launch_withheld", task_id=t["task_id"], key=t["_key"], reason="stop requested before dispatch")
                break
            why_held = collection_pending(repo, product).get(t["task_id"])
            if why_held or (tdir(repo, product, t["task_id"]) / "result.json").is_file():
                # O3-R4, at the protected boundary itself: a task id that already has a launch or a result is never dispatched a second time
                if not any(r["event"] == "launch_withheld" and r.get("task_id") == t["task_id"] and str(r.get("reason", "")).startswith("this task id already ran") for r in ledger(repo, product)):
                    ledger_append(repo, product, "launch_withheld", task_id=t["task_id"], key=t["_key"], attempt_rev=t["_attempt_rev"],
                                  reason="this task id already ran: %s" % (why_held or "a result file exists for it"))
                continue
            pid = launcher(repo, b, t, cfg)
        launched.append((t["task_id"], pid))
    if refused and not launched and not front["in_flight"]:
        return {"state": "BUDGET_EXHAUSTED", "binding": b, "collected": collected, "launched": [], "detail": refused[0][1], "status": status}
    term = planmod.termination(plan)
    # finish_status is NOT complete here (technical work remains), so a plan with nothing left to run is never completion: either every remaining task was rejected or there is no derivable task at all = the Lead must decide
    state = {planmod.PLAN_COMPLETE: "LEAD_DECISION_NEEDED", planmod.WORKING: "WORKING", planmod.HUMAN_ONLY: "WAITING_HUMAN", planmod.LEAD_NEEDED: "LEAD_DECISION_NEEDED"}[term["state"]]
    if plan["lead_work"] and state == "WAITING_HUMAN":
        state = "LEAD_DECISION_NEEDED"                                  # remaining Lead work is not a request for Gary, even when a separate human item also exists
    if state == "WORKING" and not launched and not front["in_flight"] and not front["chosen"]:
        state = "WAITING_RESOURCE"
    independent_lead_work = any(not ({a.get("defect_id") or a.get("obligation"), *(a.get("unresolved_dependencies") or [])} & exhausted) for a in plan["lead_work"])
    if exhausted and state == "LEAD_DECISION_NEEDED" and not independent_lead_work:
        state = "BLOCKED_ENGINEERING"                                    # nothing independent is left: the exhausted defects (named in detail) are the exact unresolved operations
    live = [t["task_id"] for t in plan["tasks"] if t["state"] == "RUNNING"]
    if state in ("WORKING", "WAITING_RESOURCE") and not launched and live and all(x in od["running"] for x in live):
        state = "OVERDUE_EXECUTOR"                                       # not terminal: everything still in flight is past its deadline; the driver keeps watching for a late result or the executor's end
    detail = {}
    if plan["lead_work"]:
        detail["lead_work"] = plan["lead_work"]
    if exhausted:
        detail["exhausted"] = sorted(exhausted)
    if od["running"]:
        detail["overdue_running"] = sorted(od["running"])
    if od["unreconciled"]:
        detail["overdue_unreconciled"] = dict(sorted(od["unreconciled"].items()))
    unread = unreadable_results(repo, product)
    if unread:
        detail["result_unreadable"] = dict(sorted(unread.items()))      # O3-R5: held, not failed; read again at the next look
    return {"state": state, "binding": b, "collected": collected, "launched": launched, "frontier": {k: v for k, v in front.items() if k != "chosen_tasks"}, "termination": term, "status_state": status["state"], "status": status, "detail": detail or None}


# ---- driver and watchdog -------------------------------------------------------------------------------------------------------------------------------------------------------
def _spawn(role, repo, avatar_id):
    return detached([sys.executable, "-m", "tools.af.mission", role, avatar_id, "--repo", str(repo)], cwd=str(REPO))


def _beat(repo, product, name, extra=None):
    jwrite(mdir(repo, product) / ("%s.json" % name), {**ident(os.getpid()), "heartbeat_utc": now(), "heartbeat_epoch": time.time(), **(extra or {})})


def _stale(rec, stale_s):
    return (not alive(rec)) or (time.time() - float(rec.get("heartbeat_epoch", 0))) > stale_s


def _terminal(repo, product):
    led = ledger(repo, product)
    for r in reversed(led):
        if r["event"] == "mission_state":
            return r["state"] in TERMINAL
    return False


def _supervise_peer(repo, product, avatar_id, peer, cfg):
    """Restart the peer ('owner' = driver, 'watchdog') if dead or stale; bounded with backoff; every restart is a ledger event."""
    rec = jread(mdir(repo, product) / ("%s.json" % peer))
    if rec is not None and not _stale(rec, cfg["stale_seconds"]):
        return
    if transfer_pending(repo) or not_holder(repo):                                             # an interrupted handover, or ownership moved to another interface: nothing is restarted
        return
    n = sum(1 for r in ledger(repo, product) if r["event"] == "peer_restarted" and r.get("peer") == peer)
    if n >= int(cfg["max_driver_restarts"]):
        ledger_append(repo, product, "mission_state", state="BLOCKED_ENGINEERING", detail="%s restarted %d times" % (peer, n))
        return
    first = rec is None and not any(r["event"] in ("peer_started", "peer_restarted") and r.get("peer") == peer for r in ledger(repo, product))
    if not first:
        time.sleep(float(cfg["restart_backoff_seconds"]))
    pid = _spawn("driver" if peer == "owner" else "watchdog", repo, avatar_id)
    ledger_append(repo, product, "peer_started" if first else "peer_restarted", peer=peer, new_pid=pid, reason="first start" if first else ("dead" if rec is None or not alive(rec) else "stale heartbeat"), by=os.getpid())


def current_avatar(repo, product, default):
    """The avatar the mission is bound to NOW: the latest binding in its own ledger -- a successor a task integrated (`rebound_avatar`) or a candidate explicitly and validly requested at start / resume
    (`candidate_requested`) -- else the one it started with."""
    for r in reversed(ledger(repo, product)):
        if r["event"] in ("rebound_avatar", "candidate_requested"):
            return r["avatar_id"]
    return default


class LineageRefused(ValueError):
    """The requested candidate is not a recorded successor of the candidate the mission is bound to."""


def lineage_relation(repo, product, requested, current):
    """'same' | 'descendant' (requested succeeds current through the product's ship pointers) | 'ancestor' | 'unrelated' | 'unknown' (a pointer is missing, so nothing can be shown)."""
    if requested == current:
        return "same"
    prefix = "%s-ship-" % product

    def chain(avatar_id):
        out, tag = [], avatar_id[len(prefix):] if avatar_id.startswith(prefix) else None
        while tag and len(out) < 500:
            out.append(tag)
            ptr = jread(Path(repo) / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag))
            if not isinstance(ptr, dict):
                return out, False
            tag = (ptr.get("succeeds") or {}).get("tag")
        return out, True
    rq, rq_ok = chain(requested)
    cu, cu_ok = chain(current)
    if not rq or not cu:
        return "unknown"
    if cu[0] in rq[1:]:
        return "descendant"
    if rq[0] in cu[1:]:
        return "ancestor"
    return "unrelated" if (rq_ok and cu_ok) else "unknown"


def bind_requested(repo, product, avatar_id):
    """An explicit start / resume names the candidate to work on.  It is honoured when it IS the bound candidate or a recorded successor of it (recorded as `candidate_requested`); a candidate that is an
    ancestor, unrelated or of unknown lineage is refused -- the mission never silently keeps the old one and never jumps to an unrelated one.  Only work whose inputs changed starts over: the per-defect
    input windows are keyed on the candidate bytes, and nothing else is reset."""
    cur = current_avatar(repo, product, None)
    if cur is None or cur == avatar_id:
        return cur or avatar_id
    rel = lineage_relation(repo, product, avatar_id, cur)
    if rel != "descendant":
        raise LineageRefused("the mission of %s is bound to %s; the requested %s is %s to it (%s). A resume follows a recorded successor only."
                             % (product, cur, avatar_id, {"ancestor": "an ancestor", "unrelated": "unrelated", "unknown": "of unknown relation"}[rel],
                                "its ship pointers do not lead back to the bound candidate" if rel != "ancestor" else "going back needs an explicit rollback record"))
    ledger_append(repo, product, "candidate_requested", avatar_id=avatar_id, previous=cur, relation=rel, by=os.getpid())
    return avatar_id


def run_driver(repo, product, avatar_id):
    cfg = config(repo, product)
    epoch = claim_owner(repo, product, cfg["stale_seconds"])
    if epoch is None:
        return {"state": "ALREADY_OWNED", "owner": jread(mdir(repo, product) / "owner.json")}
    n = 0
    last_state = None
    while True:
        n += 1
        avatar_id = current_avatar(repo, product, avatar_id)
        try:
            with fence(repo, product, epoch):
                _beat(repo, product, "owner", {"epoch": epoch})
        except Fenced as exc:
            ledger_append(repo, product, "driver_fenced", epoch=epoch, pid=os.getpid(), detail=str(exc))
            return {"state": "FENCED"}
        if (mdir(repo, product) / "STOP").exists():
            still = live_workers(repo, product)
            # the DRIVER stops here: it launches and collects nothing more.  That is recorded as such; whether the mission is STOPPED is derived by status() from what is alive
            # (this process until it exits, the watchdog, and any worker it launched, which is never ended from here).
            ledger_append(repo, product, "mission_state", state="STOPPED", driver_pid=os.getpid(), workers_still_running=still,
                          detail="the driver observed the stop request and is exiting" + ("; %d launched worker(s) are still running and were not stopped" % len(still) if still else ""))
            _write_state(repo, product, avatar_id, epoch, {"state": "STOPPING" if still else "STOPPED", "detail": {"stop": "requested", "workers_still_running": still}}, cfg)
            return {"state": "STOPPED"}
        _supervise_peer(repo, product, avatar_id, "watchdog", cfg)
        try:
            res = cycle(repo, product, avatar_id, cfg, epoch=epoch)
        except Fenced as exc:
            ledger_append(repo, product, "driver_fenced", epoch=epoch, pid=os.getpid(), detail=str(exc))
            return {"state": "FENCED"}
        except Exception as exc:                                                              # noqa: BLE001 - a failing cycle is recorded, the loop continues (bounded by the watchdog's restart cap)
            ledger_append(repo, product, "cycle_error", error=str(exc)[:400])
            res = {"state": "WORKING"}
        _write_state(repo, product, avatar_id, epoch, res, cfg)
        if res["state"] != last_state:
            ledger_append(repo, product, "mission_state", state=res["state"], binding={k: res.get("binding", {}).get(k) for k in ("candidate_sha256", "requirements_rev")})
            last_state = res["state"]
        if res["state"] in TERMINAL:
            return res
        if cfg["max_cycles"] and n >= int(cfg["max_cycles"]):
            return res
        time.sleep(float(cfg["cycle_seconds"]))


def _write_state(repo, product, avatar_id, epoch, res, cfg):
    """STATE.json: the durable answer to 'who owns it, what has it done, what is it spending, what is next' so nobody has to re-dispatch or ask."""
    try:
        led = ledger(repo, product)
        st = res.get("status") or {}
        jwrite(mdir(repo, product) / "STATE.json", {
            "updated_utc": now(), "avatar_id": avatar_id, "state": res.get("state"), "owner": {"pid": os.getpid(), "epoch": epoch},
            "binding": {k: (res.get("binding") or {}).get(k) for k in ("candidate_sha256", "requirements_rev", "lineage")},
            "progress": {"launched": sum(1 for r in led if r["event"] == "launched"), "collected_done": sum(1 for r in led if r["event"] == "collected" and r.get("status") == "done"),
                         "no_progress": sum(1 for r in led if r["event"] == "collected" and r.get("status") == "no_progress"), "worker_lost": sum(1 for r in led if r["event"] == "worker_lost"),
                         "engineering_requests": sum(1 for r in led if r["event"] == "engineering_requested"), "restarts": sum(1 for r in led if r["event"] == "peer_restarted")},
            "allocation": next(({"launches": r.get("launches"), "expected_outputs": r.get("expected_outputs"), "ts": r["ts"]} for r in reversed(led) if r["event"] == "allocation"), None),
            "budget": {**{k: v for k, v in budget_state(cfg, led).items() if k != "launched"}, "max_total_launches": int(cfg.get("max_total_launches", 400)), "max_hours": cfg.get("max_hours"), "max_engineering": int(cfg.get("max_engineering", 3)), "max_unresolved": int(cfg.get("max_unresolved", 3))},
            "next_actions": [{"action": a.get("action"), "target": a.get("defect_id") or a.get("obligation")} for a in (st.get("next_actions") or [])][:40], "launched_now": res.get("launched"), "detail": res.get("detail")})
    except Exception:                                                                     # noqa: BLE001 - the record is best effort; the ledger is the truth
        pass


def run_watchdog(repo, product, avatar_id):
    cfg = config(repo, product)
    mine = jread(mdir(repo, product) / "watchdog.json")
    if mine and mine.get("pid") != os.getpid() and alive(mine) and not _stale(mine, cfg["stale_seconds"]):
        return {"state": "ALREADY_WATCHING"}
    while True:
        why = not_holder(repo)
        if why:                                                                               # ownership moved to another interface: this watchdog stands down instead of restarting a driver that may not act
            ledger_append(repo, product, "watchdog_stood_down", pid=os.getpid(), detail=why)
            return {"state": "STOOD_DOWN", "why": why}
        _beat(repo, product, "watchdog")
        if _terminal(repo, product) or (mdir(repo, product) / "STOP").exists():
            return {"state": "DONE"}
        _supervise_peer(repo, product, avatar_id, "owner", cfg)
        time.sleep(float(cfg["cycle_seconds"]))


# ---- status / start / stop -----------------------------------------------------------------------------------------------------------------------------------------------------
def live_workers(repo, product, led=None) -> list:
    """task ids of every launched worker whose PROCESS (pid AND creation time) is alive now.  Whether its result was collected is a different fact (O3-R3): a worker publishes
    its result before it exits, so a collected worker can still be running, and it still counts."""
    led = ledger(repo, product) if led is None else led
    return sorted({r["task_id"] for r in led if r["event"] == "launched" and alive(r.get("worker"))})


def status(repo, product):
    """Derived, never read from one record.  A stop is three different facts (audit 2026-11-12 O3; the observed race was STOPPED reported while driver_alive was still true):
        stop_requested   the STOP file exists (someone asked)
        STOPPING         a stop was requested or recorded, and a mission process (driver, watchdog) or a launched worker is STILL ALIVE by process identity
        STOPPED          the stop is CONFIRMED: no driver, no watchdog and no launched worker of this mission is alive
    `stop` never ends a worker (it may be an application in the middle of a save); a worker that keeps running keeps the state at STOPPING and is named in workers_alive,
    including one whose result was already collected (collected_workers_alive): collection is not process exit."""
    cfg = config(repo, product)
    led = ledger(repo, product)
    d = mdir(repo, product)
    own, wd = jread(d / "owner.json"), jread(d / "watchdog.json")
    states = [r for r in led if r["event"] == "mission_state"]
    last = states[-1]["state"] if states else None
    live_driver = bool(own) and not _stale(own, cfg["stale_seconds"])
    live_watch = bool(wd) and not _stale(wd, cfg["stale_seconds"])
    proc_driver, proc_watch = alive(own), alive(wd)                    # the PROCESS, whatever its heartbeat says: a stop is confirmed by the process being gone
    workers = live_workers(repo, product, led)
    stop_requested = (d / "STOP").exists()
    if stop_requested or last == "STOPPED":
        if proc_driver or proc_watch or workers:
            derived = "STOPPING"
        elif not led:
            derived = "NOT_STARTED"
        elif last in TERMINAL:
            derived = last
        else:
            derived = "STOPPED"                                         # requested, and nothing of the mission is alive; last_recorded shows the driver never recorded it itself
    elif last in TERMINAL:
        derived = last
    elif not led:
        derived = "NOT_STARTED"
    elif live_driver or live_watch:
        derived = last or "WORKING"
    else:
        derived = "INTERRUPTED_HOST"     # recorded as running, nothing alive: a host shutdown (or both processes killed past the restart cap): never complete
    od = overdue_state(repo, product, led)
    return {"state": derived, "last_recorded": last, "driver_alive": live_driver, "watchdog_alive": live_watch, "driver_process_alive": proc_driver, "watchdog_process_alive": proc_watch,
            "workers_alive": workers, "collected_workers_alive": sorted(set(workers) & {r["task_id"] for r in led if r["event"] == "collected"}), "stop_requested": stop_requested, "stop_confirmed": derived == "STOPPED", "overdue_running": sorted(od["running"]),
            "overdue_unreconciled": dict(sorted(od["unreconciled"].items())), "results_unreadable": dict(sorted(unreadable_results(repo, product, led).items())), "restarts": [r for r in led if r["event"] in ("peer_restarted", "worker_lost")][-10:], "ledger_events": len(led)}


def _await_mission_processes_gone(repo, product, seconds) -> list:
    """wait (bounded) for the driver and watchdog PROCESSES to be gone; returns the ones still alive at the end"""
    end = time.time() + seconds
    while True:
        left = [n for n in ("owner", "watchdog") if alive(jread(mdir(repo, product) / ("%s.json" % n)))]
        if not left or time.time() >= end:
            return left
        time.sleep(0.2)


def start(repo, product, avatar_id, resume=False, wait=None):
    """Bring the mission up.  An explicit resume (or a start after a terminal state) records `mission_resumed`, supersedes the terminal state, and the new driver reconciles current work in its first cycle.
    Returns only after a driver heartbeat of a NEW epoch is observed (or reports that none started): `driver_started` is a fact, not a hope."""
    refuse_during_transfer(repo)                                 # an interrupted ownership handover: no mission process is started
    d = mdir(repo, product)
    d.mkdir(parents=True, exist_ok=True)
    avatar_id = bind_requested(repo, product, avatar_id)          # refuses (LineageRefused) before anything is started or cleared
    cfg = config(repo, product)
    if (d / "STOP").exists():
        # a stop was requested: the processes it was meant for must be GONE before the request is cleared, or a driver that has not yet seen STOP would simply carry on and
        # this start would count it as "already running" (O3).  Workers are not waited for: a new driver adopts them.
        left = _await_mission_processes_gone(repo, product, float(wait if wait is not None else cfg.get("stop_wait_seconds", 30)))
        if left:
            ledger_append(repo, product, "resume_refused", detail="a stop was requested and %s has not exited; the stop request stays in force" % " and ".join(left), by=os.getpid())
            return {"started": {}, "driver_started": False, "refused": "a stop is still in progress (%s alive); nothing was started and the stop request was kept" % ", ".join(left), "status": status(repo, product)}
    (d / "STOP").unlink(missing_ok=True)
    st = status(repo, product)
    prev_epoch = int((jread(d / "owner.json") or {}).get("epoch", 0))
    if st["state"] == "INTERRUPTED_HOST":
        ledger_append(repo, product, "recovered_after_host_interruption")
    if not ledger(repo, product):
        ledger_append(repo, product, "mission_started", avatar_id=avatar_id, by=os.getpid())
    if st["state"] in TERMINAL or st["state"] == "STOPPING" or resume:
        ledger_append(repo, product, "mission_resumed", previous=st["state"], by=os.getpid())
        ledger_append(repo, product, "mission_state", state="WORKING", detail="resumed from %s" % st["state"])
        st = status(repo, product)
    pids = {}
    # ONE path starts the driver: the watchdog supervises it (and the driver supervises the watchdog), so `start` brings up the watchdog when neither is alive
    if not st["watchdog_alive"]:
        pids["watchdog"] = _spawn("watchdog", repo, avatar_id)
    elif not st["driver_alive"]:
        pids["driver"] = _spawn("driver", repo, avatar_id)
    if st["driver_alive"]:
        started = True
    else:
        started = _await_driver(repo, product, prev_epoch, float(wait if wait is not None else cfg.get("start_wait_seconds", 90)))
        if not started and "driver" not in pids:
            pids["driver"] = _spawn("driver", repo, avatar_id)                      # the watchdog did not bring one up in time: start it directly, once
            started = _await_driver(repo, product, prev_epoch, 60.0)
    return {"started": pids, "driver_started": started, "status": status(repo, product)}


def resume(repo, product, avatar_id):
    return start(repo, product, avatar_id, resume=True)


def _await_driver(repo, product, prev_epoch, seconds):
    end = time.time() + seconds
    while time.time() < end:
        own = jread(mdir(repo, product) / "owner.json")
        if own and int(own.get("epoch", 0)) > prev_epoch:
            return True                                                 # a driver of a NEW epoch claimed ownership: it started.  It may already have finished and exited (a mission with
                                                                        # nothing left completes within one cycle), so being alive NOW is not required (O3: resume used to wait out its
                                                                        # whole timeout and then start a second driver)
        time.sleep(0.5)
    return False


def allocate(repo, product, launches, expected_outputs, reason):
    """A BOUNDED execution allocation: a launch count plus the concrete outputs it is expected to produce (recorded; STATE.json shows the latest).  Refuses an allocation that names no expected output."""
    outs = [str(x) for x in (expected_outputs or []) if str(x).strip()]
    if not outs:
        raise ValueError("an allocation names the concrete outputs it is expected to produce")
    row = extend_budget(repo, product, launches, reason)
    ledger_append(repo, product, "allocation", launches=int(launches), expected_outputs=outs, reason=str(reason)[:500])
    return row


def extend_budget(repo, product, launches, reason, *, absolute_ceiling=None, allowed_actions=None, excluded_avatars=None, authority=None):
    """The Lead's explicit, logged extension of the launch budget.  It needs a reason naming what changed; it never resets a per-defect retry window or the historical launch count.
    `absolute_ceiling` states the new ceiling itself (it must exceed the current one, and `launches` must be the difference to the launches already made or to the old ceiling, whichever the grant names);
    `allowed_actions` / `excluded_avatars` restrict what the extension pays for (see budget_state); `authority` names the record of who granted it."""
    if int(launches) <= 0 or len(str(reason).strip()) < 20:
        raise ValueError("a budget extension needs a positive launch count and a reason that says what changed")
    row = {"launches": int(launches), "reason": str(reason)[:500]}
    if absolute_ceiling is not None:
        cur = budget_state(config(repo, product), ledger(repo, product))
        if int(absolute_ceiling) <= cur["ceiling"]:
            raise ValueError("the absolute ceiling %d does not exceed the current ceiling %d" % (int(absolute_ceiling), cur["ceiling"]))
        row["absolute_ceiling"] = int(absolute_ceiling)
    if allowed_actions:
        row["allowed_actions"] = [str(a) for a in allowed_actions]
    if excluded_avatars:
        row["excluded_avatars"] = [str(a) for a in excluded_avatars]
    if authority:
        row["authority"] = str(authority)[:300]
    return ledger_append(repo, product, "budget_extended", **row)


def stop(repo, product, wait_s=90.0):
    """REQUEST a stop: the driver and watchdog exit at their next look; nothing more is launched.  It ends no process itself and never touches a running worker.  The returned
    status says STOPPING until the stop is confirmed by the processes being gone (status).  `dispatch_barrier` says whether the request is ordered against dispatch:
    "passed" (no dispatch is in flight and none can follow), "held_by_caller", or "busy" (one dispatch was still in flight after wait_s)."""
    (mdir(repo, product)).mkdir(parents=True, exist_ok=True)
    (mdir(repo, product) / "STOP").write_text(now(), encoding="utf-8")       # the request is recorded at once, never delayed by a busy lock
    # then pass through the dispatch boundary's lock (O3-R2): every dispatch checks the request inside that lock, so one that began before the request is through by the
    # time this returns, and none can begin after it.  A caller that already holds the lock (a stop issued from inside the dispatch section) does not wait for itself.
    barrier = "held_by_caller"
    if not _holds_owner_lock(repo, product):
        try:
            with owner_lock(repo, product, timeout=float(wait_s)):
                barrier = "passed"
        except TimeoutError:
            barrier = "busy"                                                 # a dispatch is still inside after the bounded wait: reported, not hidden; it cannot be followed by another
    ledger_append(repo, product, "stop_requested", dispatch_barrier=barrier)
    return {**status(repo, product), "dispatch_barrier": barrier}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="af-mission")
    ap.add_argument("verb", choices=("start", "resume", "status", "stop", "driver", "watchdog"))
    ap.add_argument("avatar_id")
    ap.add_argument("--repo", default=str(REPO))
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    mp = repo / "manifests" / ("%s.json" % a.avatar_id)
    product = None
    if mp.is_file():
        try:
            product = FIN.resolve_candidate(repo, json.loads(mp.read_text(encoding="utf-8")))[0]
        except ValueError:
            if a.verb not in ("status", "stop"):
                raise
    if product is None and (repo / "avatar-projects" / a.avatar_id).is_dir() and a.verb in ("status", "stop"):
        product = a.avatar_id                                                                 # status / stop by PRODUCT name: the candidate the mission is bound to is in its own ledger
        a.avatar_id = current_avatar(repo, product, None)
    if product is None:
        raise SystemExit("no ship candidate manifest for %s (manifests/%s.json); start/resume need the candidate id" % (a.avatar_id, a.avatar_id))
    if a.verb in ("start", "resume"):
        try:
            print(json.dumps(start(repo, product, a.avatar_id, resume=a.verb == "resume"), indent=1))
        except LineageRefused as exc:
            raise SystemExit("REFUSED: %s" % exc)
    elif a.verb == "status":
        print(json.dumps(status(repo, product), indent=1))
    elif a.verb == "stop":
        print(json.dumps(stop(repo, product), indent=1))
    elif a.verb == "driver":
        run_driver(repo, product, a.avatar_id)
    else:
        run_watchdog(repo, product, a.avatar_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
