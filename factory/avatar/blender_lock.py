"""The Blender capacity-one rule as a bounded WAIT with a registry, not a refusal (Gary, 2026-10-20).

Every Blender job registers itself here (`run_registered`, or `python -m factory.avatar.blender_lock run --label L -- <blender args>` from a shell).  A holder file records the Blender pid, the launching pid, the label, the command
and the start time, under `<canonical builds>/_locks/blender/`.  A writer that finds another Blender process does not refuse: it waits (bounded, default 30 minutes), says in its state file and log WHAT it is waiting for (the
registered label, or `unregistered blender.exe pid N` when nothing registered it), prunes holders whose process is gone, and refuses only when the deadline passes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

WAIT_S = 1800.0
POLL_S = 5.0
BLENDER = r"C:\Tools\Blender\4.5.12\blender.exe"


def lock_dir(repo_root=None) -> Path:
    env = os.environ.get("AF_BLENDER_LOCK_DIR")
    if env:
        p = Path(env)
    else:
        parts = Path(repo_root or Path.cwd()).resolve().parts
        root = Path(*parts[:parts.index("worktrees")]) if "worktrees" in parts else Path(repo_root or Path.cwd()).resolve()
        p = root / "builds" / "_locks" / "blender"
    p.mkdir(parents=True, exist_ok=True)
    return p


def pid_alive(pid: int) -> bool:
    try:
        if os.name == "nt":
            out = subprocess.run(["tasklist", "/FI", f"PID eq {int(pid)}", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=30).stdout
            return f'"{int(pid)}"' in out
        os.kill(int(pid), 0)
        return True
    except Exception:
        return False


def register(pid: int, label: str, cmd, repo_root=None) -> Path:
    d = lock_dir(repo_root)
    f = d / f"{int(pid)}.json"
    f.write_text(json.dumps({"blender_pid": int(pid), "launcher_pid": os.getpid(), "label": label, "cmd": [str(c) for c in cmd][:12], "started": time.time()}), "utf-8")
    return f


def unregister(f: Path) -> None:
    try:
        Path(f).unlink()
    except OSError:
        pass


def holders(repo_root=None, alive=pid_alive) -> list[dict]:
    """Registered holders whose Blender process is still running; stale files are pruned."""
    out = []
    for f in lock_dir(repo_root).glob("*.json"):
        try:
            h = json.loads(f.read_text("utf-8"))
        except Exception:
            f.unlink(missing_ok=True)
            continue
        if alive(h.get("blender_pid", -1)):
            out.append(h)
        else:
            f.unlink(missing_ok=True)
    return out


def describe(pids, repo_root=None, alive=pid_alive) -> str:
    reg = {h["blender_pid"]: h for h in holders(repo_root, alive)}
    parts = []
    for p in pids:
        h = reg.get(p)
        parts.append(f"{h['label']} (pid {p}, launched by pid {h['launcher_pid']}, {int(time.time() - h['started'])} s ago)" if h else f"unregistered blender.exe pid {p}")
    return "; ".join(parts)


def wait_for_free(get_pids, *, wait_s=WAIT_S, poll_s=POLL_S, sleep=time.sleep, now=time.time, repo_root=None, on_wait=None, alive=pid_alive):
    """Block until `get_pids()` is empty or `wait_s` has passed.  Returns (pids_still_running, waited_seconds)."""
    t0 = now()
    last = None
    while True:
        pids = get_pids()
        if not pids:
            return [], now() - t0
        if now() - t0 >= wait_s:
            return pids, now() - t0
        msg = describe(pids, repo_root, alive)
        if on_wait and msg != last:
            on_wait(msg, now() - t0)
            last = msg
        sleep(poll_s)


def wait_then_register(label: str, cmd, repo_root=None, **kw):
    """Used by launchers that must not run beside another Blender: wait, then return a registration the caller removes."""
    from factory.avatar.writer_progress import blender_processes
    pids, waited = wait_for_free(blender_processes, repo_root=repo_root, **kw)
    return pids, waited


def version_refusals(cmd, repo_root=None, env=None) -> list:
    """Why this Blender job may not start with the Blender and bridge versions the factory is configured to launch (factory/recipes/learning.launch_refusals): the qualified baseline starts, a version
    adopted on valid exported evidence starts, anything else only as a named qualification trial whose every .blend argument lies in the copy marked for it."""
    from factory.recipes import learning
    repo = Path(repo_root or Path.cwd())
    q = (env if env is not None else os.environ).get(learning.QUALIFICATION_ENV)
    blends = [str(a) for a in cmd if str(a).lower().endswith(".blend")]
    out = learning.launch_refusals(repo, learning.blender_in_use(repo), qualification=q, subject=blends[0] if blends else None)
    if q and not out:
        out += ["a qualification trial (%s) may only touch its marked copy; %s is outside it" % (q, b) for b in blends if learning.qualification_of(b) != q]
    return out


def run_registered(cmd, label: str, *, repo_root=None, wait: bool = False, **popen_kw) -> subprocess.CompletedProcess:
    """subprocess.run for a Blender command, registered in the lock for its whole life.  `wait=True` also waits (bounded) for another Blender first; the ordinary tools do not, only writers hold capacity one."""
    from tools.phase import plan_gate  # R-E: a tools/phase lord-z writer needs an OPEN plan
    plan_gate.check(cmd, repo_root)
    from tools.phase import writer_gate  # STOP S1b: the Chronicle + derivation gate at the choke point; no run_started event / receipt, no Blender
    from tools.phase import preservation_gate  # audit 2026-11-05: a successor of a retained candidate needs a declared scope BEFORE Blender exists (a refusal here consumes nothing)
    pre = preservation_gate.preflight(cmd, repo_root)
    if pre:
        raise writer_gate.GateRefused("PRESERVATION REFUSED: " + "; ".join(pre))
    ver = version_refusals(cmd, repo_root, popen_kw.get("env"))
    if ver:
        raise writer_gate.GateRefused("VERSION REFUSED: " + "; ".join(ver))
    writer_gate.grant(cmd, repo_root=repo_root)
    if wait:
        pids, _ = wait_then_register(label, cmd, repo_root)
        if pids:
            raise RuntimeError(f"Blender busy after {WAIT_S:.0f} s: {describe(pids, repo_root)}")
    cap = popen_kw.pop("capture_output", False)
    if cap:
        popen_kw.setdefault("stdout", subprocess.PIPE)
        popen_kw.setdefault("stderr", subprocess.PIPE)
    p = subprocess.Popen(cmd, **popen_kw)
    f = register(p.pid, label, cmd, repo_root)
    try:
        out, err = p.communicate()
    finally:
        unregister(f)
    if p.returncode == 0:
        # Post-run invariants: a registered writer with `post_invariants_required` must have put an ok `invariants` block of its profile in its report.
        from tools.phase import writer_invariants
        probs = writer_invariants.post_run_problems(cmd, repo_root)
        probs += preservation_gate.postflight(cmd, repo_root)        # recomputed from the two files: every change must lie inside the job's declared scope
        if probs:
            raise writer_invariants.InvariantRefused("; ".join(probs))
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def _main(argv):
    if len(argv) >= 3 and argv[0] == "run" and argv[1] == "--label" and "--" in argv:
        label = argv[2]
        args = argv[argv.index("--") + 1:]
        r = run_registered([BLENDER, *args], label, stdout=sys.stdout, stderr=sys.stderr)
        return r.returncode
    if argv and argv[0] == "status":
        for h in holders():
            print(h["label"], h["blender_pid"], h["launcher_pid"], int(time.time() - h["started"]), "s")
        return 0
    print("usage: blender_lock run --label L -- <blender args> | status")
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
