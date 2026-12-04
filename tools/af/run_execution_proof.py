"""Kill a supervisor mid-refill and prove the next one recovered.

    python tools/af/run_execution_proof.py

THE COORDINATOR HOLDS NO LEASE AND DOES NO WORK. It starts a supervisor
process, waits until that process reports it is holding the capacity-1
lease with a lane outstanding, KILLS it, and starts a second supervisor
which has to reconstruct from the chronicle alone. If the coordinator
did any of the work itself, the restart would be reading state it had
never lost.

WHY A REAL KILL. `rehearsal._restart_recovery` builds a fresh Chronicle
object inside the running process and says in its own docstring that
what it exercises "is not a crash". Ruling sec 5 condition 5 asks for
restart recovery to be EXERCISED, and
`audit/loop-production-proven-revocation.md` records that it was not.
Here phase 1 is terminated by the OS with the lease still held.

WHAT IS DELIBERATELY NOT CLAIMED. This proves a transaction was owned,
a second writer refused, a supervisor died and a successor recovered.
It does NOT certify autonomy: `BLENDER_TRANSACTIONS_OWNED` and the
flags derived from it move only on a reading of the chronicle by
`certification`, not on this script's say-so, and this script flips
nothing.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from factory.chronicle.writer import Chronicle, is_linked_worktree  # noqa: E402
from factory.supervisor import proofworker as W                     # noqa: E402

READY_TIMEOUT = 3600


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _kill(proc: subprocess.Popen) -> str:
    """Terminate hard, and say which way it died.

    SIGKILL-equivalent, not a graceful stop: a supervisor asked politely
    to exit gets the chance to release its lease, and a released lease
    is the case that needs no recovery.
    """
    if os.name == "nt":
        proc.kill()                       # TerminateProcess
        how = "TerminateProcess"
    else:
        proc.send_signal(signal.SIGKILL)
        how = "SIGKILL"
    proc.wait(timeout=60)
    return how


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avatar-id", default="lord-zyvrax")
    parser.add_argument("--stage", default="s0_proxy")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    repo_root = args.repo_root.resolve()

    if is_linked_worktree(repo_root):
        raise SystemExit(
            f"{repo_root} is a linked worktree. This appends canonical "
            f"history and takes the capacity-1 lease; both belong to the "
            f"coordinating checkout.")

    run_id = args.run_id or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    ns = repo_root / W.PROOF_DIR / run_id
    ns.mkdir(parents=True, exist_ok=True)
    ready = ns / "phase1-ready.json"
    chronicle = Chronicle(repo_root, args.avatar_id)

    print(f"[execproof] run     {run_id}")
    print(f"[execproof] stage   {args.stage}")
    print(f"[execproof] log     {chronicle.path}")

    # --- PHASE 1 -------------------------------------------------------
    phase1 = subprocess.Popen(
        [sys.executable, "-m", "factory.supervisor.proofworker",
         "--phase", "1", "--run-id", run_id, "--avatar-id", args.avatar_id,
         "--stage", args.stage, "--ready-file", str(ready)],
        cwd=str(repo_root))
    print(f"[execproof] phase 1 pid {phase1.pid}")

    deadline = time.monotonic() + READY_TIMEOUT
    while not ready.is_file():
        if phase1.poll() is not None:
            raise SystemExit(
                f"phase 1 exited {phase1.returncode} before reaching the "
                f"refill; nothing was killed and nothing is proven")
        if time.monotonic() > deadline:
            phase1.kill()
            raise SystemExit("phase 1 never reached the refill")
        time.sleep(0.5)

    state = json.loads(ready.read_text(encoding="utf-8"))
    print(f"[execproof] phase 1 is mid-refill, holding the lease: {state}")

    how = _kill(phase1)
    print(f"[execproof] killed phase 1 pid {phase1.pid} via {how}")
    # `note`, not a new event type. Widening chronicle.event.EVENT_TYPES
    # is a schema change and schema changes are release authority; the
    # kind lives in `proof_event`, the way the rehearsal records its
    # capacity probe. VERIFIED is legitimate here because `ready` is a
    # real file phase 1 wrote before it died, and its bytes are hashed.
    chronicle.append(
        "note", actor_type="supervisor", status="VERIFIED",
        logical_key=W._key(run_id, "phase1", "killed"),
        subject=W._subject(ready),
        execproof_run=run_id, phase=1, proof_event="supervisor_killed",
        supervisor_pid=phase1.pid,
        killed_how=how, killed_utc=_utc(),
        exit_code=phase1.returncode,
        held_lease_at_death=state.get("holding_lease"),
        lane_outstanding=state.get("refill_lane_launched_not_collected"),
        killed_by="coordinator",
        why=("a supervisor terminated by the OS while holding the "
             "capacity-1 lease, with one lane launched and uncollected"))

    # The OS may take a moment to drop the file lock.
    for _ in range(40):
        if not W._alive(phase1.pid):
            break
        time.sleep(0.25)

    # --- PHASE 2 -------------------------------------------------------
    phase2 = subprocess.run(
        [sys.executable, "-m", "factory.supervisor.proofworker",
         "--phase", "2", "--run-id", run_id, "--avatar-id", args.avatar_id],
        cwd=str(repo_root))
    print(f"[execproof] phase 2 exited {phase2.returncode}")
    if phase2.returncode != 0:
        return phase2.returncode

    # --- reconstruct, from the chronicle only --------------------------
    rows = W._events(Chronicle(repo_root, args.avatar_id), run_id)
    recon = W.recover(rows)
    recon["run_id"] = run_id
    recon["events_considered"] = len(rows)
    recon["supervisor_pids"] = sorted({
        r["supervisor_pid"] for r in rows if r.get("supervisor_pid")})
    recon["a_supervisor_died_and_another_finished"] = bool(
        recon["killed_supervisor_pids"]) and len(
        recon["supervisor_pids"]) > 1
    out = ns / "reconstruction.json"
    out.write_text(json.dumps(recon, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    print(json.dumps(recon, indent=2))
    print(f"[execproof] reconstruction {out}")

    problems = []
    if not recon["killed_supervisor_pids"]:
        problems.append("no supervisor was recorded killed")
    if not recon["a_supervisor_died_and_another_finished"]:
        problems.append("one process did all of it; that is not a restart")
    if recon["outstanding"]:
        problems.append(f"lanes never collected: {recon['outstanding']}")
    if recon["duplicate_launches"]:
        problems.append(f"relaunched: {recon['duplicate_launches']}")
    if not recon.get("second_writer_refused_in_window"):
        problems.append(
            "no second writer was refused inside this transaction's "
            "window; a refusal from another run is another run's evidence")
    if problems:
        print(json.dumps({"verdict": "FAIL", "problems": problems}, indent=1))
        return 1
    print(json.dumps({"verdict": "PASS"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
