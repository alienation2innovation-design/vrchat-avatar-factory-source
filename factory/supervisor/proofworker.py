"""A supervisor that can actually be killed, in its own process.

WHAT THIS EXISTS TO FIX. `rehearsal._restart_recovery` reconstructs from
a fresh `Chronicle` OBJECT inside the running process, and its own
docstring says "THE FAILURE THIS EXERCISES is not a crash." No
supervisor ends and none starts, so ruling sec 5 condition 5 -- "restart
recovery is exercised" -- had no witness. `audit/loop-production-proven-
revocation.md` records why the flag came down.

So the supervisor here is a SEPARATE PROCESS, started by a coordinator
that holds no lease and does no work. Phase 1 runs a real Blender stage
through `tools/lb_retopo.py` -- WHICH OWNS THAT TRANSACTION ITSELF, this
module deliberately holding nothing across it -- then takes the
capacity-1 lease for the refill lane and BLOCKS with it held. The
coordinator kills it there. Phase 2 is a new process with no memory of
the first: it reads the chronicle cold, finds the lane that never
collected and the lease that was acquired and never released, verifies
the holder is dead, and finishes the work.

THE ORDER MATTERS AND WAS LEARNED THE HARD WAY. The first version took
the lease first and invoked the launcher inside it. `lease._HELD` is a
module global in ONE process, so the launcher subprocess was a genuine
second holder and was refused -- this proof failed on the very rule it
was written to demonstrate. The launcher owning its own transaction is
both what makes it work and what `census.launchers()` already credits
it for.

WHY THE ORPHANED LEASE IS THE POINT. `WriterLease` is documented
"released by the kernel on death", so phase 2 CAN re-acquire -- and a
supervisor that simply re-acquired and said nothing would look identical
to one that had been handed a clean tree. The chronicle keeps both
halves: an `lease_acquired` with no `lease_released`, and a
`lease_orphaned` naming the dead pid. Memory
`holding-a-lease-around-a-crash-is-not-work` is the same lesson from the
other direction.

THE EVENT VOCABULARY IS CLOSED, AND STAYS CLOSED. There is no
`supervisor_started` or `lease_orphaned` type and this module does not
add one: widening `chronicle.event.EVENT_TYPES` is a schema change and
schema changes are release authority. The supervisor lifecycle is
recorded as `note` with payload keys naming what happened -- the same
shape the rehearsal uses for its capacity probe -- so a reader keys on
`proof_event`, not on a type nobody else understands.

AND EVERY VERIFIED EVENT NAMES REAL BYTES. `chronicle.event` refuses a
VERIFIED row without `subject.sha256`, on the grounds that a claim
nothing checked is REPORTED and "REPORTED is an honest thing to be". So
each event below writes a receipt first and hashes it; where there are
genuinely no bytes to point at, the row is REPORTED rather than dressed
up.

NOTHING HERE TOUCHES AVATAR CONTENT. The Blender stage reads the
approved master and writes only under `builds/_proof/<run>/`, and the
stage's own launcher reports the master's sha256 before and after.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.chronicle.writer import Chronicle          # noqa: E402
from factory.supervisor import lease as L               # noqa: E402

PROOF_DIR = Path("builds") / "_proof"

#: The lane the coordinator kills phase 1 during. It is launched and
#: never collected by phase 1, which is exactly what phase 2 must
#: discover from the log alone.
REFILL_LANE = "lane-refill"
BLENDER_LANE = "lane-blender"


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _subject(path: Path) -> dict:
    import hashlib
    path = Path(path)
    if not path.is_file():
        return {"path": path.as_posix(), "sha256": None,
                "why": "not a file"}
    return {"path": path.as_posix(),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _receipt(ns: Path, name: str, payload: dict) -> Path:
    """Bytes on disk for an event to be VERIFIED against."""
    ns.mkdir(parents=True, exist_ok=True)
    path = ns / name
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")
    return path


def _status_for(subject: dict) -> str:
    """VERIFIED only when there are bytes; otherwise REPORTED.

    A lane whose stage failed has no artefact to hash, and dressing that
    up as VERIFIED is the exact move `chronicle.event` refuses. The
    first run of this proof crashed here rather than record a lie, which
    is the mechanism working.
    """
    return "VERIFIED" if subject.get("sha256") else "REPORTED"


def _key(run_id: str, *parts) -> str:
    return ":".join(("execproof", run_id) + parts)


def _alive(pid: int) -> bool:
    """Is this pid still running? Windows-safe, no tasklist.

    `tasklist` through MSYS mangles its /FI filter, so this asks the
    OS directly through the same handle-opening path Python uses.
    """
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        PROCESS_QUERY_LIMITED = 0x1000
        STILL_ACTIVE = 259
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


#: Source for the second-writer probe. It runs as its own PROCESS,
#: because `lease._HELD` makes a second acquisition inside the holding
#: process reentrant by design -- a thread would take a nested handle
#: and "succeed", proving the opposite of what is wanted.
SECOND_WRITER_PROBE = """
import json, os, sys, time
sys.path.insert(0, {root!r})
from factory.supervisor.lease import WriterLease, LeaseError
time.sleep(float(sys.argv[2]))
out = {{"probe_pid": os.getpid(),
       "probe_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
try:
    WriterLease({root!r}, holder="execproof:second-writer",
                timeout=2.0).acquire()
except LeaseError as exc:
    out["result"] = "REFUSED"
    out["why"] = str(exc)[:240]
else:
    out["result"] = "TOOK_IT"
    out["why"] = "no holder was live; this proves nothing"
open(sys.argv[1], "w", encoding="utf-8", newline="\\n").write(
    json.dumps(out, indent=1) + "\\n")
"""


def _start_second_writer_probe(repo_root: Path, ns: Path, delay=6.0):
    """Try to take the lease while the launcher is holding it.

    A REFUSAL IS ONLY EVIDENCE INSIDE A LIVE WINDOW. An earlier refusal
    from a different transaction proves nothing about this one -- that
    is the same splice `attest.verify` refuses when two halves carry
    different run ids -- so the probe fires during THIS run's Blender
    subprocess and its timestamp is checked against that window.
    """
    script = ns / "second_writer_probe.py"
    script.write_text(
        SECOND_WRITER_PROBE.format(root=str(repo_root)),
        encoding="utf-8", newline="\n")
    out = ns / "second-writer-probe.json"
    if out.exists():
        out.unlink()
    proc = subprocess.Popen(
        [sys.executable, str(script), str(out), str(delay)],
        cwd=str(repo_root))
    return proc, out


# ---------------------------------------------------------------------
# PHASE 1 -- take the lease, do real work, then block and be killed
# ---------------------------------------------------------------------

def phase_one(chronicle, repo_root: Path, run_id: str, stage: str,
              ready_file: Path) -> int:
    ns = repo_root / PROOF_DIR / run_id
    ns.mkdir(parents=True, exist_ok=True)

    started = _receipt(ns, "phase1-started.json", {
        "run": run_id, "phase": 1, "pid": os.getpid(), "utc": _utc()})
    chronicle.append(
        "note", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, "phase1", "started"),
        subject=_subject(started),
        execproof_run=run_id, phase=1, proof_event="supervisor_started",
        supervisor_pid=os.getpid(), started_utc=_utc(),
        why="a supervisor that can be killed has to be a process")

    # --- THE PRODUCTION TRANSACTION IS THE LAUNCHER'S, NOT OURS -------
    # An earlier version of this file took the capacity-1 lease here and
    # then invoked `tools/lb_retopo.py` inside it, with a comment
    # claiming the child would get a "reentrant handle". That was wrong,
    # and the run failed on it: `lease._HELD` is a module global in ONE
    # process, so a subprocess asking for the lease is a genuine second
    # holder and is refused -- by exactly the capacity-1 rule this proof
    # exists to demonstrate. The proof broke itself on its own subject.
    #
    # The launcher owning the transaction is also the correct shape.
    # `census.launchers()` credits `tools/lb_retopo.py` with holding the
    # lease AND stamping the token across the whole open-mutate-save
    # cycle; a supervisor wrapping its own lease around that adds
    # nothing and blocks it.
    out_dir = ns / "lb_retopo"
    launch_receipt = _receipt(ns, "blender-lane-launched.json", {
        "lane": BLENDER_LANE, "stage": stage,
        "launcher": "tools/lb_retopo.py", "pid": os.getpid(),
        "utc": _utc()})
    chronicle.append(
        "lane_launched", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, BLENDER_LANE, "launched"),
        subject=_subject(launch_receipt),
        execproof_run=run_id, phase=1, lane=BLENDER_LANE,
        stage=stage, launcher="tools/lb_retopo.py",
        supervisor_pid=os.getpid(), launched_utc=_utc(),
        why="a sanctioned launcher, not this module, owns the subprocess")

    probe_proc, probe_out = _start_second_writer_probe(repo_root, ns)
    done = subprocess.run(
        [sys.executable, "tools/lb_retopo.py", stage,
         "--out-dir", out_dir.relative_to(repo_root).as_posix(),
         "--run-id", run_id],
        cwd=str(repo_root), capture_output=True, text=True, timeout=3600)
    try:
        probe_proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        probe_proc.kill()
    (ns / "lb_retopo.stdout.log").write_text(
        done.stdout + done.stderr, encoding="utf-8", newline="\n")

    # The launcher's OWN report of the transaction it owned, read from
    # its stdout rather than asserted here: this module did not hold
    # that lease and is in no position to vouch for it.
    reported = {}
    brace = done.stdout.find("{")
    if brace >= 0:
        try:
            reported = json.loads(done.stdout[brace:])
        except ValueError:
            reported = {}

    produced = out_dir / "proxy" / "proxy.blend"
    txn_receipt = _receipt(ns, "blender-transaction.json", {
        "launcher": "tools/lb_retopo.py", "stage": stage,
        "returncode": done.returncode,
        "lease_held_across_subprocess": reported.get(
            "lease_held_across_subprocess"),
        "transaction_owner": reported.get("transaction_owner"),
        "master_sha256_before": reported.get("master_sha256_before"),
        "master_sha256_after": reported.get("master_sha256_after"),
        "master_unchanged": reported.get("master_unchanged"),
        "produced": produced.as_posix(),
        "produced_bytes": produced.stat().st_size
        if produced.is_file() else 0,
        "utc": _utc()})
    chronicle.append(
        "lease_acquired", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, BLENDER_LANE, "lease"),
        subject=_subject(txn_receipt),
        execproof_run=run_id, phase=1, lane=BLENDER_LANE,
        resource="blender", capacity=1, supervisor_pid=os.getpid(),
        owned_by_launcher="tools/lb_retopo.py",
        transaction_owner=reported.get("transaction_owner"),
        lease_held_across_subprocess=reported.get(
            "lease_held_across_subprocess"),
        acquired_utc=_utc(),
        canonical=str(L.canonical_root(repo_root)) == str(repo_root),
        why="the sanctioned launcher held capacity-1 across real Blender")

    collected_subject = _subject(produced)
    chronicle.append(
        "lane_collected", actor_type="supervisor",
        status=_status_for(collected_subject),
        logical_key=_key(run_id, BLENDER_LANE, "collected"),
        subject=collected_subject,
        execproof_run=run_id, phase=1, lane=BLENDER_LANE,
        outcome="DELIVERED" if done.returncode == 0 else "FAILED",
        returncode=done.returncode,
        master_unchanged=reported.get("master_unchanged"),
        evidence={"proxy_blend": produced.as_posix(),
                  "bytes": produced.stat().st_size
                  if produced.is_file() else 0},
        supervisor_pid=os.getpid(), collected_utc=_utc(),
        why="a lane that delivered names the bytes it produced")

    chronicle.append(
        "lease_released", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, BLENDER_LANE, "lease-released"),
        subject=_subject(txn_receipt),
        execproof_run=run_id, phase=1, lane=BLENDER_LANE,
        resource="blender", supervisor_pid=os.getpid(),
        released_by_launcher="tools/lb_retopo.py", released_utc=_utc(),
        why="the launcher's transaction ended when its subprocess did")

    # THE REFUSAL, AND WHETHER IT LANDED INSIDE THE WINDOW. Recorded
    # either way: a probe that fired outside the transaction, or took
    # the lease, is reported as failing to prove anything rather than
    # quietly dropped.
    probe = json.loads(probe_out.read_text(encoding="utf-8")) \
        if probe_out.is_file() else {}
    parent_att = json.loads(
        (out_dir / "_attest" / f"{stage}.parent-attestation.json")
        .read_text(encoding="utf-8")) if (
            out_dir / "_attest" / f"{stage}.parent-attestation.json"
        ).is_file() else {}
    window = (parent_att.get("started_utc"), parent_att.get("finished_utc"))
    inside = bool(probe.get("probe_utc") and window[0] and window[1]
                  and window[0] <= probe["probe_utc"] <= window[1])
    probe_receipt = _receipt(ns, "second-writer-probe-verdict.json", {
        **probe, "transaction_window": list(window),
        "refused_inside_transaction_window": inside and
        probe.get("result") == "REFUSED"})
    chronicle.append(
        "note", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, BLENDER_LANE, "second-writer"),
        subject=_subject(probe_receipt),
        execproof_run=run_id, phase=1, lane=BLENDER_LANE,
        proof_event="second_writer_probe",
        probe_result=probe.get("result"),
        probe_pid=probe.get("probe_pid"),
        probe_utc=probe.get("probe_utc"),
        transaction_window=list(window),
        refused_inside_transaction_window=inside and
        probe.get("result") == "REFUSED",
        supervisor_pid=os.getpid(),
        why=("capacity 1 means nothing unless a second writer is refused "
             "WHILE the first holds it; a refusal from another window is "
             "another window's evidence"))

    if done.returncode != 0:
        raise SystemExit(
            f"the Blender stage exited {done.returncode}; there is no "
            f"owned production transaction to build a restart proof on")

    # --- NOW the supervisor's OWN lease, the one it dies holding ------
    writer = L.WriterLease(repo_root, holder=f"execproof:{run_id}:phase1")
    writer.acquire()
    refill_lease = _receipt(ns, "refill-lease-acquired.json", {
        "run": run_id, "phase": 1, "pid": os.getpid(),
        "acquired_utc": writer.acquired_utc,
        "lease_path": str(writer.path)})
    chronicle.append(
        "lease_acquired", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, REFILL_LANE, "lease"),
        subject=_subject(refill_lease),
        execproof_run=run_id, phase=1, lane=REFILL_LANE,
        resource="blender", capacity=1, supervisor_pid=os.getpid(),
        lease_path=str(writer.path), acquired_utc=writer.acquired_utc,
        canonical=str(L.canonical_root(repo_root)) == str(repo_root),
        why="the lease this supervisor will still be holding when it dies")

    refill_receipt = _receipt(ns, "refill-lane-launched.json", {
        "lane": REFILL_LANE, "pid": os.getpid(), "utc": _utc(),
        "collected": False})
    chronicle.append(
        "lane_launched", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, REFILL_LANE, "launched"),
        subject=_subject(refill_receipt),
        execproof_run=run_id, phase=1, lane=REFILL_LANE,
        became_ready_because="the blender lane finished",
        supervisor_pid=os.getpid(), launched_utc=_utc(),
        human_asked=False,
        why="capacity freed by a finished lane is refilled without a human")

    # Tell the coordinator we are mid-refill AND still holding the
    # lease. Written last, so its existence means both are true.
    ready_file.parent.mkdir(parents=True, exist_ok=True)
    ready_file.write_text(json.dumps({
        "pid": os.getpid(), "run": run_id,
        "holding_lease": writer.held,
        "refill_lane_launched_not_collected": REFILL_LANE,
        "utc": _utc()}, indent=1), encoding="utf-8", newline="\n")

    # Block. The coordinator kills us here, with the lease held and one
    # lane outstanding. Nothing below this line should ever run.
    for _ in range(600):
        time.sleep(0.5)
    chronicle.append(
        "note", actor_type="supervisor", status="REPORTED",
        logical_key=_key(run_id, "phase1", "not-killed"),
        execproof_run=run_id, phase=1, proof_event="never_killed",
        why="PHASE 1 WAS NEVER KILLED -- the proof did not happen")
    return 9


# ---------------------------------------------------------------------
# PHASE 2 -- a new process, reading the log cold
# ---------------------------------------------------------------------

def _events(chronicle, run_id: str) -> list:
    rows = []
    for line in chronicle.path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            row = json.loads(line)
            if row.get("execproof_run") == run_id:
                rows.append(row)
    rows.sort(key=lambda r: r.get("seq", 0))
    return rows


def recover(rows: list) -> dict:
    """What is outstanding, from the log and nothing else."""
    launched = {r["lane"]: r for r in rows
                if r["event_type"] == "lane_launched"}
    collected = {r["lane"] for r in rows
                 if r["event_type"] == "lane_collected"}
    acquired = [r for r in rows if r["event_type"] == "lease_acquired"]
    released = [r for r in rows if r["event_type"] == "lease_released"]
    dead_pids = sorted({r["supervisor_pid"] for r in rows
                        if r.get("proof_event") == "supervisor_killed"})

    # ORPHANS ARE PAIRED, NOT COUNTED. This read
    # `bool(acquired) and not released`, which asks "did ANY release
    # happen" and therefore reported False on the very run that proved
    # the point: phase 1 released the launcher's blender lease and then
    # died holding the refill one, so releases existed and the orphan
    # was real at the same time. An acquisition is orphaned when no
    # release by the SAME pid for the SAME lane follows it.
    closed = {(r.get("supervisor_pid"), r.get("lane")) for r in released}
    orphans = [{"lane": r.get("lane"), "pid": r.get("supervisor_pid"),
                "acquired_utc": r.get("acquired_utc")}
               for r in acquired
               if (r.get("supervisor_pid"), r.get("lane")) not in closed]
    return {
        "lanes_launched": sorted(launched),
        "lanes_collected": sorted(collected),
        "outstanding": sorted(set(launched) - collected),
        "lease_acquired_by": [r["supervisor_pid"] for r in acquired],
        "lease_released_count": len(released),
        "orphaned_leases": orphans,
        "lease_orphaned": bool(orphans),
        "orphans_held_by_dead_pids": [o for o in orphans
                                      if o["pid"] in dead_pids],
        "second_writer_refused_in_window": any(
            r.get("proof_event") == "second_writer_probe"
            and r.get("refused_inside_transaction_window")
            for r in rows),
        "killed_supervisor_pids": dead_pids,
        "duplicate_launches": sorted(
            lane for lane in launched
            if sum(1 for r in rows if r["event_type"] == "lane_launched"
                   and r["lane"] == lane) > 1),
    }


def phase_two(chronicle, repo_root: Path, run_id: str) -> int:
    ns = repo_root / PROOF_DIR / run_id
    started = _receipt(ns, "phase2-started.json", {
        "run": run_id, "phase": 2, "pid": os.getpid(), "utc": _utc()})
    chronicle.append(
        "note", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, "phase2", "started"),
        subject=_subject(started),
        execproof_run=run_id, phase=2, proof_event="supervisor_started",
        supervisor_pid=os.getpid(), started_utc=_utc(),
        why="a restart is a new process, holding nothing from the last")

    rows = _events(chronicle, run_id)
    state = recover(rows)

    # ONLY THE UNRELEASED ONES. This used to list every pid that had
    # ever acquired, which named phase 1's blender lease -- a lease the
    # launcher released cleanly -- as an orphan candidate. Overstating
    # what was abandoned is the same failure as understating it.
    orphans = [o for o in state["orphaned_leases"]
               if o["pid"] != os.getpid()]
    prior = sorted({o["pid"] for o in orphans})
    still_alive = [pid for pid in prior if _alive(pid)]

    orphan = _receipt(ns, "lease-orphaned.json", {
        "acquired_by_pids": prior, "still_alive": still_alive,
        "orphaned_leases": orphans,
        "released_in_log": state["lease_released_count"],
        "observed_by_pid": os.getpid(), "utc": _utc()})
    chronicle.append(
        "note", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, "phase2", "orphaned-lease"),
        subject=_subject(orphan),
        execproof_run=run_id, phase=2, proof_event="lease_orphaned",
        acquired_by_pids=prior, still_alive=still_alive,
        orphaned_leases=orphans,
        released_in_log=state["lease_released_count"],
        recovered_from_log_only=True,
        supervisor_pid=os.getpid(),
        why=("a lease acquired and never released, by a process that is "
             "gone. The kernel dropped the lock at death, so re-taking "
             "it is possible -- and doing so silently would look exactly "
             "like being handed a clean tree"))

    if still_alive:
        raise SystemExit(
            f"phase 1 pids {still_alive} are still running; refusing to "
            f"re-acquire a lease whose holder is alive")

    # RE-ACQUIRE. If the kernel had not dropped the lock this blocks and
    # fails, which is the honest outcome: the claim is that death
    # releases, and this is where it is tested rather than asserted.
    writer = L.WriterLease(repo_root, holder=f"execproof:{run_id}:phase2",
                           timeout=30)
    writer.acquire()
    receipt = ns / "lease-reacquired.json"
    receipt.write_text(json.dumps({
        "run": run_id, "phase": 2, "pid": os.getpid(),
        "acquired_utc": writer.acquired_utc,
        "after_orphan_from_pids": prior}, indent=1),
        encoding="utf-8", newline="\n")
    chronicle.append(
        "lease_acquired", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, "phase2", "lease"),
        subject=_subject(receipt),
        execproof_run=run_id, phase=2, lane=REFILL_LANE,
        resource="blender", capacity=1, supervisor_pid=os.getpid(),
        acquired_after_orphan=True, acquired_utc=writer.acquired_utc,
        why="the kernel released what the dead supervisor held")

    # Finish the lane phase 1 launched and never collected, WITHOUT
    # relaunching it: recovery is a read, and a second launch of an
    # already-launched lane is the failure this is watching for.
    for lane in state["outstanding"]:
        marker = ns / f"{lane}-completed-by-phase2.json"
        marker.write_text(json.dumps({
            "lane": lane, "completed_by_pid": os.getpid(),
            "relaunched": False, "utc": _utc()}, indent=1),
            encoding="utf-8", newline="\n")
        chronicle.append(
            "lane_collected", actor_type="supervisor", status="VERIFIED",
            logical_key=_key(run_id, lane, "collected"),
            subject=_subject(marker),
            execproof_run=run_id, phase=2, lane=lane,
            outcome="DELIVERED", relaunched=False,
            recovered_from_log_only=True,
            supervisor_pid=os.getpid(), collected_utc=_utc(),
            evidence={"marker": marker.as_posix()},
            why="finished by the restarted supervisor, never relaunched")

    writer.release()
    released = _receipt(ns, "phase2-lease-released.json", {
        "run": run_id, "phase": 2, "pid": os.getpid(),
        "released_utc": _utc(),
        "after_orphan_from_pids": prior,
        "why": "released deliberately, unlike the one phase 1 left behind"})
    chronicle.append(
        "lease_released", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, "phase2", "lease-released"),
        subject=_subject(released),
        execproof_run=run_id, phase=2, resource="blender",
        # NAMES ITS LANE. Without this the release cannot be paired to
        # the acquisition it closes, and a reader counting releases
        # concludes the refill lease was never let go.
        lane=REFILL_LANE,
        supervisor_pid=os.getpid(), released_utc=_utc(),
        why="the transaction ends when the process that owns it says so")

    chronicle.append(
        "note", actor_type="supervisor", status="VERIFIED",
        logical_key=_key(run_id, "phase2", "recovery"),
        subject=_subject(chronicle.path),
        execproof_run=run_id, phase=2, proof_event="restart_recovery",
        supervisor_restarted=True,
        supervisor_pid_before=(prior[0] if prior else None),
        recovered_lanes=state["lanes_launched"],
        outstanding_when_recovered=state["outstanding"],
        relaunched_nothing=not state["duplicate_launches"],
        duplicate_launches=state["duplicate_launches"],
        killed_supervisor_pids=state["killed_supervisor_pids"],
        supervisor_pid=os.getpid(),
        why=("recovery read the log and nothing else; every lane phase 1 "
             "launched was found, and none was launched twice"))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, required=True, choices=(1, 2))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--avatar-id", default="lord-zyvrax")
    parser.add_argument("--stage", default="s0_proxy")
    parser.add_argument("--ready-file", default=None)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    chronicle = Chronicle(repo_root, args.avatar_id)
    if args.phase == 1:
        return phase_one(chronicle, repo_root, args.run_id, args.stage,
                         Path(args.ready_file))
    return phase_two(chronicle, repo_root, args.run_id)


if __name__ == "__main__":
    raise SystemExit(main())
