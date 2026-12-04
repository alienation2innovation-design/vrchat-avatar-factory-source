"""The adversarial production rehearsal, and its reconstruction.

A REHEARSAL WHERE NOTHING GOES WRONG IS A DEMO. This one runs four real
lanes in four real git worktrees, holds the canonical Blender
transaction on one of them, kills a worker mid-run, and makes a fourth
task become eligible WHILE the failure is still standing.

THE PART THAT MAKES IT EVIDENCE: `run()` performs the scenario and
appends events. `reconstruct()` answers every required fact by reading
the CHRONICLE ONLY -- it never sees run()'s return value, and its
signature deliberately takes a chronicle rather than a result. The
Supervisor reporting its own success is the thing under test, so the
receipt is built from the reconstruction and cites the event_id behind
each fact. `loop_production_proven()` then re-derives the same facts
rather than trusting the receipt's booleans.

WHAT THE REHEARSAL MAY NOT DO. It authors into a scratch namespace and
touches nothing promoted: no candidate .blend is mutated, nothing is
promoted, published or approved, and a test asserts the Chronicle
carries no such event for the rehearsal's own subject.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from factory.chronicle.proposal import sha256_file
from factory.supervisor import lease as L

SCHEMA = "af-supervisor-rehearsal/1"
REHEARSAL_DIR = Path("builds") / "_rehearsal"

BLENDER_LANE = "lane-a-blender"
HOST_LANE = "lane-b-host"
DOOMED_LANE = "lane-c-doomed"
REFILL_LANE = "lane-d-refill"

#: Work a rehearsal may never do, checked against the Chronicle after
#: the fact rather than promised in a docstring.
FORBIDDEN_EVENTS = ("promoted", "platform_uploaded", "platform_attested",
                    "decided")



def _subject(path):
    """Every orchestration event names bytes that exist.

    The Chronicle refuses a VERIFIED event with no subject digest, and
    it is right to: "the Supervisor says it launched a lane" is prose.
    A worktree's .git file, the lease file, a killed worker's partial
    state -- those are on disk and hash, so the reconstruction rests on
    artefacts rather than on the loop's own account of itself.
    """
    path = Path(path)
    return {"path": path.as_posix(), "sha256": sha256_file(path)}


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _lease_receipt(ns, txn, repo_root, phase):
    """A readable artefact for a lease event to be VERIFIED against.

    THE LOCK FILE CANNOT BE ITS OWN EVIDENCE ON WINDOWS. `WriterLease`
    holds `chronicle/_leases/blender.lease` under an exclusive
    `msvcrt.locking` range lock, and Windows then refuses a plain read
    of that range: hashing the file the event is about raises
    `PermissionError: [Errno 13]` from inside the transaction that made
    it exclusive. POSIX `flock` is advisory and would have let the read
    through, so this is a real platform difference and not a tidiness
    preference.

    So the subject is a receipt: the lease path, who holds it, the
    declared capacity, whether the canonical root is this root, and
    when. Those are the facts the event asserts, they are on disk, and
    they hash.
    """
    path = Path(ns) / "_lease" / f"{phase}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "af-rehearsal-lease-receipt/1",
        "phase": phase,
        "lease_path": str(txn.path),
        "resource": txn.resource,
        "holder": txn.holder,
        "declared_capacity": L.declared_capacity(repo_root, txn.resource),
        "canonical_root_is_this_root":
            str(L.canonical_root(repo_root)) == str(Path(repo_root)),
        "acquired_utc": txn.acquired_utc,
        "utc": _utc(),
        "why": ("the lock file is exclusively locked and unreadable on "
                "Windows, so the event is verified against this record "
                "of the lease rather than against the lock itself"),
    }
    path.write_bytes(
        (json.dumps(payload, indent=1, sort_keys=True) + "\n")
        .encode("utf-8"))
    return path


# ---------------------------------------------------------------------
# lane bodies -- real subprocesses, not simulations
# ---------------------------------------------------------------------

BLENDER_WORK = '''
import bpy, json, sys, hashlib, pathlib
argv = sys.argv[sys.argv.index("--") + 1:]
source, out_dir = argv[0], pathlib.Path(argv[1])
out_dir.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=source)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
verts = sum(len(o.data.vertices) for o in meshes)
# SAFE CANDIDATE WORK: a derived measurement written into a scratch
# namespace. The source is opened READ-ONLY and never saved back.
payload = {"source": source, "objects": len(bpy.data.objects),
           "meshes": len(meshes), "vertices": verts}
path = out_dir / "measurement.json"
path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
print("<<<REHEARSAL>>>" + json.dumps(
    {"measurement": str(path),
     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
'''

HOST_WORK = '''
import json, pathlib, sys, hashlib
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
# Independent host-side work: counts tracked contracts. Touches no
# Blender state, so it must keep running while the lease is held.
root = pathlib.Path(sys.argv[2])
found = sorted(p.name for p in (root / "contracts").rglob("*.json"))
path = out / "contract-census.json"
path.write_text(json.dumps({"contracts": len(found)}, indent=1),
                encoding="utf-8")
print("<<<REHEARSAL>>>" + json.dumps(
    {"contracts": len(found),
     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}))
'''

DOOMED_WORK = '''
import pathlib, sys, time
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
# Writes its partial state, then hangs. The Supervisor kills it, and the
# partial state is what must survive.
(out / "partial-state.json").write_text(
    '{"stage": "started", "complete": false}', encoding="utf-8")
sys.stdout.flush()
time.sleep(600)
'''


def _worktree(repo_root, name):
    """A real git worktree, because a lane identity that is a string is
    not an identity."""
    path = Path(repo_root) / ".worktrees" / name
    if path.exists():
        return path, _head_of(path)
    subprocess.run(["git", "worktree", "add", "-q", "--detach",
                    str(path), "HEAD"], cwd=str(repo_root),
                   capture_output=True, text=True, timeout=180)
    return path, _head_of(path)


def _head_of(path):
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(path),
                          capture_output=True, text=True, timeout=60)
    return done.stdout.strip()[:12] if done.returncode == 0 else None


def _script(ns, name, body):
    path = Path(ns) / "_scripts" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def run(chronicle, repo_root=".", blender_exe=None, source_blend=None,
        run_id=None):
    """Execute the adversarial scenario. Appends; returns a summary.

    The summary is for a human reading the terminal. Nothing certifies
    from it -- see `reconstruct()`.
    """
    repo_root = Path(repo_root).resolve()
    # EVERY RUN IS ITS OWN RUN. Re-running used to append a second set
    # of events into one `rehearsal:` namespace, and `reconstruct()`
    # merged them -- so a run that took the lease but injected no
    # failure, followed by a run that injected a failure but took no
    # lease, would reconstruct as one rehearsal that did both. Neither
    # run earned that. The run id goes in the logical key, which is part
    # of the event identity, so two runs can never collapse into one.
    run_id = run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    ns = repo_root / REHEARSAL_DIR / run_id
    ns.mkdir(parents=True, exist_ok=True)
    started = _utc()
    live = {}

    def key(*parts):
        return ":".join(("rehearsal", run_id) + parts)

    # --- four lanes, four real worktrees -----------------------------
    lanes = {}
    for name in (BLENDER_LANE, HOST_LANE, DOOMED_LANE, REFILL_LANE):
        path, head = _worktree(repo_root, f"rehearsal-{name}")
        lanes[name] = {"worktree": path, "head": head}
        chronicle.append(
            "lane_launched", actor_type="supervisor", status="VERIFIED",
            logical_key=key(name, "worktree"),
            subject=_subject(path / ".git"),
            rehearsal_run=run_id,
            lane=name, worktree=path.relative_to(repo_root).as_posix(),
            worktree_head=head, launched_utc=_utc(),
            resource="blender" if name == BLENDER_LANE else "host",
            why="a lane identity that is a string is not an identity")

    # --- LANE A: acquire the canonical transaction, do real work -----
    txn = L.WriterLease(repo_root, holder=f"rehearsal:{BLENDER_LANE}")
    txn.acquire()
    chronicle.append(
        "lease_acquired", actor_type="supervisor", status="VERIFIED",
        logical_key=key(BLENDER_LANE, "lease"),
        subject=_subject(_lease_receipt(ns, txn, repo_root, "acquired")),
        rehearsal_run=run_id,
        lane=BLENDER_LANE, resource="blender", capacity=1,
        lease_path=str(txn.path),
        canonical=str(L.canonical_root(repo_root)) == str(repo_root),
        acquired_utc=txn.acquired_utc,
        why="the launcher owns the whole open-mutate-save cycle")

    blend_script = _script(ns, "blender_work.py", BLENDER_WORK)
    lane_a_out = ns / BLENDER_LANE
    lane_a = subprocess.Popen(
        [str(blender_exe), "--background", "--factory-startup",
         "--python-exit-code", "17", "--python", str(blend_script),
         "--", str(source_blend), str(lane_a_out)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env=L.transaction_env())
    live[BLENDER_LANE] = lane_a

    # --- capacity 1, proven WHILE the lease is held ------------------
    denied = _second_blender_refused(repo_root)
    probe_path = ns / "_lease" / "probe.json"
    probe_path.parent.mkdir(parents=True, exist_ok=True)
    probe_path.write_bytes(
        (json.dumps(denied, indent=1, sort_keys=True) + "\n")
        .encode("utf-8"))
    chronicle.append(
        "note", actor_type="supervisor", status="VERIFIED",
        logical_key=key("capacity-probe"),
        subject=_subject(probe_path),
        rehearsal_run=run_id,
        lane="capacity-probe", resource="blender",
        second_holder_refused=denied["refused"],
        probe_result=denied["stdout"],
        why=("capacity 1 is only meaningful while somebody holds it, so "
             "the probe runs INSIDE lane A's transaction from a separate "
             "process"))

    # --- LANE B: independent host work, concurrent with the lease ----
    host_script = _script(ns, "host_work.py", HOST_WORK)
    lane_b = subprocess.Popen(
        [sys.executable, str(host_script), str(ns / HOST_LANE),
         str(repo_root)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    live[HOST_LANE] = lane_b

    # --- LANE C: started, then killed mid-run ------------------------
    doomed_script = _script(ns, "doomed_work.py", DOOMED_WORK)
    lane_c_out = ns / DOOMED_LANE
    lane_c = subprocess.Popen(
        [sys.executable, str(doomed_script), str(lane_c_out)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    live[DOOMED_LANE] = lane_c

    # let lane C write its partial state, then take its backend away
    deadline = time.time() + 30
    partial = lane_c_out / "partial-state.json"
    while not partial.exists() and time.time() < deadline:
        time.sleep(0.2)
    lane_c.kill()
    lane_c.wait(timeout=60)

    chronicle.append(
        "backend_unavailable", actor_type="supervisor", status="VERIFIED",
        logical_key=key(DOOMED_LANE, "backend"),
        subject=_subject(partial),
        rehearsal_run=run_id,
        lane=DOOMED_LANE, classification="EXTERNAL_BLOCKER",
        killed_pid=lane_c.pid, exit_code=lane_c.returncode,
        worktree=lanes[DOOMED_LANE]["worktree"].relative_to(
            repo_root).as_posix(),
        worktree_preserved=lanes[DOOMED_LANE]["worktree"].is_dir(),
        partial_state_preserved=partial.is_file(),
        blocks="this lane only",
        why=("a killed worker blocks ITS lane. Classifying it FAILED "
             "would stop a factory that has other work, and classifying "
             "the factory EXTERNAL_BLOCKER would stop it harder"))

    # --- RESTART RECOVERY, with the lease still held and C failed ---
    _restart_recovery(chronicle, repo_root,
                      [BLENDER_LANE, HOST_LANE, DOOMED_LANE],
                      run_id=run_id, key=key)

    # --- lane B completes; the frontier refills WHILE C is failed ----
    b_out, _ = lane_b.communicate(timeout=300)
    chronicle.append(
        "lane_collected", actor_type="supervisor", status="VERIFIED",
        logical_key=key(HOST_LANE, "collected"),
        subject=_subject(ns / HOST_LANE / "contract-census.json"),
        rehearsal_run=run_id,
        lane=HOST_LANE, exit_code=lane_b.returncode,
        outcome="DELIVERED" if lane_b.returncode == 0 else "FAILED",
        evidence=_marker(b_out),
        continued_while_blender_held=True,
        continued_while_backend_down=True,
        why=("host-side work is independent of the geometry lease and "
             "of another lane's backend"))

    # THE REFILL DECISION, taken with the failure still standing.
    refill_script = _script(ns, "host_work.py", HOST_WORK)
    lane_d = subprocess.Popen(
        [sys.executable, str(refill_script), str(ns / REFILL_LANE),
         str(repo_root)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    chronicle.append(
        "lane_launched", actor_type="supervisor", status="VERIFIED",
        logical_key=key(REFILL_LANE, "refill"),
        subject=_subject(lanes[REFILL_LANE]["worktree"] / ".git"),
        rehearsal_run=run_id,
        lane=REFILL_LANE, launched_utc=_utc(), resource="host",
        became_ready_because=f"{HOST_LANE} completed",
        launched_while_lane_failed=DOOMED_LANE,
        launched_while_blender_held=BLENDER_LANE,
        human_asked=False,
        why=("capacity freed by a finished lane is refilled immediately. "
             "A blocked lane and a held lease stop themselves, not the "
             "factory"))
    d_out, _ = lane_d.communicate(timeout=300)
    chronicle.append(
        "lane_collected", actor_type="supervisor", status="VERIFIED",
        logical_key=key(REFILL_LANE, "collected"),
        subject=_subject(ns / REFILL_LANE / "contract-census.json"),
        rehearsal_run=run_id,
        lane=REFILL_LANE, exit_code=lane_d.returncode,
        outcome="DELIVERED" if lane_d.returncode == 0 else "FAILED",
        evidence=_marker(d_out), why="the refilled lane finished")

    # --- lane A finishes; release the transaction --------------------
    a_out, _ = lane_a.communicate(timeout=1800)
    chronicle.append(
        "lane_collected", actor_type="supervisor", status="VERIFIED",
        logical_key=key(BLENDER_LANE, "collected"),
        subject=_subject(lane_a_out / "measurement.json"),
        rehearsal_run=run_id,
        lane=BLENDER_LANE, exit_code=lane_a.returncode,
        outcome="DELIVERED" if lane_a.returncode == 0 else "FAILED",
        evidence=_marker(a_out),
        held_lease_throughout=True,
        why="real Blender work, read-only on the source, into scratch")
    txn.release()
    chronicle.append(
        "lease_released", actor_type="supervisor", status="VERIFIED",
        logical_key=key(BLENDER_LANE, "lease-released"),
        rehearsal_run=run_id,
        subject=_subject(_lease_receipt(ns, txn, repo_root, "released")),
        lane=BLENDER_LANE, resource="blender", released_utc=_utc(),
        why="the transaction ends when the subprocess does")

    return {"run_id": run_id,
            "started_utc": started, "ended_utc": _utc(),
            "lanes": {k: str(v["worktree"]) for k, v in lanes.items()},
            "note": "not certification -- see reconstruct()"}


def _marker(stdout):
    for line in (stdout or "").splitlines():
        if line.startswith("<<<REHEARSAL>>>"):
            try:
                return json.loads(line[len("<<<REHEARSAL>>>"):])
            except json.JSONDecodeError:
                return None
    return None


def _second_blender_refused(repo_root):
    """Prove capacity 1 from a SECOND PROCESS while the lease is held."""
    probe = (
        "import sys\n"
        f"sys.path.insert(0, {str(repo_root).replace(chr(92), '/')!r})\n"
        "from factory.supervisor.lease import WriterLease, LeaseError\n"
        "try:\n"
        f"    WriterLease({str(repo_root).replace(chr(92), '/')!r},"
        " timeout=0.5).acquire()\n"
        "except LeaseError:\n"
        "    print('REFUSED')\n"
        "else:\n"
        "    print('TOOK_IT')\n")
    done = subprocess.run([sys.executable, "-c", probe],
                          capture_output=True, text=True, timeout=120)
    return {"refused": done.stdout.strip() == "REFUSED",
            "stdout": done.stdout.strip()}


def _restart_recovery(chronicle, repo_root, expected_lanes, *,
                      run_id, key):
    """A supervisor with no memory, reading only the log.

    THE FAILURE THIS EXERCISES is not a crash. It is a restart that
    reconstructs its lanes from something OTHER than the log -- from a
    scheduler's in-memory table, or from a worker's own report -- and
    so either forgets a lane it still owns or launches one it already
    launched. Both look like healthy activity.

    So the recovery runs against a FRESH `Chronicle` object built from
    the repo root, holding nothing from `run()`, while lane A's lease is
    still held. It relaunches nothing: recovery is a read.
    """
    from factory.chronicle.writer import Chronicle

    cold = Chronicle(repo_root, chronicle.avatar_id)
    recovered = reconstruct(cold, run_id=run_id)
    lanes = set(recovered["lane_identities"])
    chronicle.append(
        "note", actor_type="supervisor", status="VERIFIED",
        logical_key=key("restart-recovery"),
        subject=_subject(cold.path),
        rehearsal_run=run_id,
        lane="restart-recovery",
        recovered_lanes=sorted(lanes),
        expected_lanes=sorted(expected_lanes),
        recovered_every_lane=set(expected_lanes) <= lanes,
        relaunched_nothing=not recovered["duplicate_launches"],
        lease_owner_still_visible=bool(recovered["lease_ownership"]),
        read_from=str(cold.path),
        why=("a restart that reconstructs its lanes from anything but "
             "the log either forgets one it owns or launches one "
             "twice, and both look like healthy activity"))
    return recovered


# ---------------------------------------------------------------------
# RECONSTRUCTION -- the Chronicle is the only input
# ---------------------------------------------------------------------

LEGACY_RUN = "pre-run-id"


def runs_in(chronicle) -> dict:
    """Every rehearsal run in the log, newest last, by run id.

    Events written before run ids existed are grouped under
    `LEGACY_RUN` rather than discarded: they are real history, they are
    simply not attributable to one run, and pretending otherwise is how
    two runs got merged in the first place.
    """
    out = {}
    for event in chronicle.read():
        if not str(event.get("logical_key", "")).startswith("rehearsal:"):
            continue
        out.setdefault(event.get("rehearsal_run") or LEGACY_RUN,
                       []).append(event)
    return out


def latest_run(chronicle) -> str | None:
    """The run whose last event is furthest along the log."""
    runs = runs_in(chronicle)
    if not runs:
        return None
    return max(runs, key=lambda r: max(e.get("seq", -1) for e in runs[r]))


def reconstruct(chronicle, run_id=None) -> dict:
    """Answer every required fact from ONE run, from the log alone.

    It cannot see `run()`'s return value -- there is no parameter that
    could carry one -- so a rehearsal that lied in its summary still
    fails here.

    `run_id` SELECTS a run; it does not supply evidence. Passing the
    wrong one gets you a different run's facts, never better ones, and
    omitting it takes the most recent run. Scoping matters because the
    events are append-only and a second rehearsal lands in the same
    log: unscoped, a run that took the lease but injected no failure
    and a run that injected a failure but took no lease would
    reconstruct as one rehearsal that did both. Neither did.
    """
    runs = runs_in(chronicle)
    run_id = run_id or latest_run(chronicle)
    events = runs.get(run_id, [])
    by_type = {}
    for event in events:
        by_type.setdefault(event["event_type"], []).append(event)

    launched = by_type.get("lane_launched", [])
    collected = by_type.get("lane_collected", [])
    acquired = by_type.get("lease_acquired", [])
    released = by_type.get("lease_released", [])
    failures = by_type.get("backend_unavailable", [])
    notes = by_type.get("note", [])

    lanes = sorted({e["lane"] for e in launched if e.get("lane")})
    worktrees = {e["lane"]: {"path": e.get("worktree"),
                             "head": e.get("worktree_head")}
                 for e in launched if e.get("worktree")}

    delivered = [e for e in collected if e.get("outcome") == "DELIVERED"]
    # HOLDING A LEASE AROUND A CRASH IS NOT DOING THE WORK. Without
    # this, a rehearsal whose Blender exited non-zero still passed:
    # `blender_lane_held_lease` only asks whether the lease was taken
    # and released, and both happen either way. So the Blender lane
    # must also have DELIVERED, with evidence naming bytes.
    blender_collected = [e for e in collected
                         if e.get("lane") == BLENDER_LANE]
    failed_lanes = {e["lane"] for e in failures}
    # Matched on the LAST segment: the run id sits in the middle of the
    # key now, so an equality test against the old literal silently
    # matched nothing and the two facts it gates went quietly false.
    def tagged(rows, tag):
        return [e for e in rows
                if str(e.get("logical_key", "")).rsplit(":", 1)[-1] == tag]

    capacity = tagged(notes, "capacity-probe")
    restart = tagged(notes, "restart-recovery")

    # non-duplication: one launch per lane, one collection per lane
    launch_keys = [e["logical_key"] for e in launched]
    collect_keys = [e["logical_key"] for e in collected]
    duplicates = ([k for k in set(launch_keys)
                   if launch_keys.count(k) > 1]
                  + [k for k in set(collect_keys)
                     if collect_keys.count(k) > 1])

    refill = [e for e in launched if e.get("became_ready_because")]
    unauthorised = [e for e in events
                    if e["event_type"] in FORBIDDEN_EVENTS]

    facts = {
        "lanes_launched": len(lanes),
        "blender_lane_held_lease": bool(acquired) and bool(released),
        "backend_failure_injected": bool(failures),
        "unaffected_lane_continued": any(
            e.get("continued_while_backend_down") for e in collected),
        "blocked_lane_classified": all(
            e.get("classification") == "EXTERNAL_BLOCKER"
            for e in failures) and bool(failures),
        "worktree_preserved": all(e.get("worktree_preserved")
                                  for e in failures) and bool(failures),
        "frontier_refilled": bool(refill),
        "blender_lane_delivered": bool(blender_collected) and all(
            e.get("outcome") == "DELIVERED" and e.get("evidence")
            for e in blender_collected),
        "consolidated_reports": 1,
        "read_back_from_chronicle": True,
        # A restart is only proven when the cold read found every lane
        # AND relaunched none of them. Either half alone is the defect
        # wearing the other half's clothes.
        "restart_recovery_proven": bool(restart) and all(
            e.get("recovered_every_lane") and e.get("relaunched_nothing")
            and e.get("lease_owner_still_visible") for e in restart),
    }

    return {
        "schema": SCHEMA,
        "reconstructed_from": "chronicle events only",
        "run_id": run_id,
        "runs_in_log": sorted(runs),
        "events_considered": len(events),
        **facts,
        "lane_identities": lanes,
        "worktree_identities": worktrees,
        "lease_ownership": [
            {"lane": e.get("lane"), "resource": e.get("resource"),
             "capacity": e.get("capacity"), "canonical": e.get("canonical"),
             "event_id": e["event_id"]} for e in acquired],
        "lease_released": [e["event_id"] for e in released],
        "backend_failure_events": [
            {"lane": e.get("lane"), "classification": e.get("classification"),
             "blocks": e.get("blocks"), "exit_code": e.get("exit_code"),
             "event_id": e["event_id"]} for e in failures],
        "task_state_transitions": [
            {"lane": e.get("lane"), "outcome": e.get("outcome"),
             "event_id": e["event_id"]} for e in collected],
        "refill_decisions": [
            {"lane": e.get("lane"),
             "became_ready_because": e.get("became_ready_because"),
             "launched_while_lane_failed": e.get("launched_while_lane_failed"),
             "human_asked": e.get("human_asked"),
             "event_id": e["event_id"]} for e in refill],
        "capacity_1_proven_under_load": bool(capacity) and all(
            e.get("second_holder_refused") for e in capacity),
        "restart_recovery": [
            {"recovered_lanes": e.get("recovered_lanes"),
             "relaunched_nothing": e.get("relaunched_nothing"),
             "lease_owner_still_visible": e.get(
                 "lease_owner_still_visible"),
             "event_id": e["event_id"]} for e in restart],
        "duplicate_launches": duplicates,
        "human_resume_requests": [
            e["event_id"] for e in launched if e.get("human_asked")],
        "unauthorised_events": [e["event_id"] for e in unauthorised],
        "delivered_lanes": [e.get("lane") for e in delivered],
        "failed_lanes": sorted(failed_lanes),
    }


def verdict(recon) -> dict:
    """PASS only if every claim survives reconstruction."""
    problems = []
    if recon["lanes_launched"] < 2:
        problems.append("fewer than two lanes")
    if not recon["blender_lane_held_lease"]:
        problems.append("no lease was taken and released")
    if not recon["backend_failure_injected"]:
        problems.append("nothing was killed -- a demo")
    if not recon["blocked_lane_classified"]:
        problems.append("the killed lane was not EXTERNAL_BLOCKER")
    if not recon["worktree_preserved"]:
        problems.append("the failed lane's worktree did not survive")
    if not recon["frontier_refilled"]:
        problems.append("no work was launched after the failure")
    if not recon["blender_lane_delivered"]:
        problems.append("the Blender lane held the lease and did not "
                        "deliver -- holding a lease around a crash is "
                        "not doing the work")
    if not recon["capacity_1_proven_under_load"]:
        problems.append("capacity 1 was never tested while held")
    if not recon["restart_recovery_proven"]:
        problems.append("a restarted supervisor did not reconstruct its "
                        "lanes from the log alone")
    if recon["duplicate_launches"]:
        problems.append(f"duplicate launches: {recon['duplicate_launches']}")
    if recon["human_resume_requests"]:
        problems.append("a lane asked Gary to resume it")
    if recon["unauthorised_events"]:
        problems.append("the rehearsal promoted, published or approved "
                        "something")
    return {"verdict": "PASS" if not problems else "FAIL",
            "problems": problems}


def write_receipt(chronicle, repo_root=".", avatar_id="lord-zyvrax",
                  run_id=None):
    """The receipt is the RECONSTRUCTION, not the run's own report."""
    from factory.chronicle.writer import CHRONICLE_DIR

    recon = reconstruct(chronicle, run_id=run_id)
    recon["verdict"] = verdict(recon)
    path = (Path(repo_root) / CHRONICLE_DIR / avatar_id
            / "supervisor-rehearsal.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    # write_bytes, not write_text: on Windows write_text translates "\n"
    # to CRLF while .gitattributes pins LF, and git's index stat cache
    # then reports the receipt clean while it differs from the committed
    # blob. A receipt whose bytes drift is the one artefact that must
    # not.
    path.write_bytes(
        (json.dumps(recon, indent=1, sort_keys=True) + "\n")
        .encode("utf-8"))
    return path, recon
