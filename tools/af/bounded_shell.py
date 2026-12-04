"""Run a worker command / shell pipeline under a PARENT-LEVEL timeout that reaps the whole process tree (host only, stdlib only).

Why: a nested ``bash -c "python ... | tail"`` survived far past its declared timeout because only the Python child was killed.  Here the command runs inside a Windows Job Object
(KILL_ON_JOB_CLOSE) / POSIX session, so expiry, a stall trip or the parent dying terminates EVERY descendant; the descendants are recorded (pid + creation identity) BEFORE the kill
and checked gone AFTERWARD.

  * SHELL: never a bare ``bash`` on Windows (``WindowsApps\\bash.exe`` is the WSL alias and exits "no installed distributions").  ``resolve_shell`` takes an explicit absolute override, then
    ``AF_SHELL``, then Git Bash derived from ``git.exe`` / ``C:\\Program Files\\Git\\bin\\bash.exe``; the candidate is verified (exists, not the WindowsApps alias, a probe command really runs).
    No usable shell => SHELL_UNAVAILABLE before any worker process is created.  The resolved path + identity (size, sha256, mtime) go in the heartbeat and END records.
  * TTL: ``timeout_s`` is clamped to ``MAX_TTL_S`` (45 min).
  * Heartbeat: JSONL at least every ``heartbeat_s`` (default 300): worker id, operation, elapsed, last checkpoint, output bytes, growth SINCE THE PREVIOUS HEARTBEAT, remaining allowance.
  * Stall: no output growth AND no checkpoint advance for ``stall_s`` (default 600) records a STALL (interrupt and inspect); a SECOND consecutive stall trips the breaker and kills the tree.
  * Status: OK (exit 0) | COMMAND_FAILED (completed, nonzero) | TIME_BUDGET_EXCEEDED | STALL_CIRCUIT_TRIPPED | SHELL_UNAVAILABLE.  CLI exit 0 / 1 / 3 / 3 / 2.  Timeout and stall are
    INCOMPLETE_DIAGNOSTIC; files already written are never touched.  Output goes to a log file, never a pipe.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MAX_TTL_S = 45 * 60
DEFAULT_HEARTBEAT_S = 300.0
DEFAULT_STALL_S = 600.0
KILL_WAIT_S = 10.0
PROBE_TIMEOUT_S = 30.0

OK, COMMAND_FAILED, TIME_BUDGET_EXCEEDED, STALL_CIRCUIT_TRIPPED, SHELL_UNAVAILABLE = (
    "OK", "COMMAND_FAILED", "TIME_BUDGET_EXCEEDED", "STALL_CIRCUIT_TRIPPED", "SHELL_UNAVAILABLE")
MEMORY_REFUSED, MEMORY_SOFT_STOP, MEMORY_HARD_STOP = "MEMORY_REFUSED_AT_LAUNCH", "MEMORY_SOFT_STOP", "MEMORY_HARD_STOP"
CLI_EXIT = {OK: 0, COMMAND_FAILED: 1, SHELL_UNAVAILABLE: 2, TIME_BUDGET_EXCEEDED: 3, STALL_CIRCUIT_TRIPPED: 3, MEMORY_REFUSED: 3, MEMORY_SOFT_STOP: 3, MEMORY_HARD_STOP: 3}
SOFT_STOP_GRACE_S = 120.0


class ShellUnavailable(Exception):
    pass


# ------------------------------------------------------------------ shell resolution
def _is_windowsapps(p: str) -> bool:
    return "windowsapps" in str(p).replace("/", "\\").lower().split("\\")


def _identity_of(path: Path) -> dict:
    st = path.stat()
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": h.hexdigest()}


def _probe(path: Path) -> None:
    try:
        r = subprocess.run([str(path), "-c", "echo af-shell-ok"], capture_output=True, text=True, timeout=PROBE_TIMEOUT_S, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ShellUnavailable(f"{path}: probe failed to run: {exc}")
    if r.returncode != 0 or "af-shell-ok" not in r.stdout:
        raise ShellUnavailable(f"{path}: probe exited {r.returncode} without the expected output: {(r.stdout + r.stderr).strip()[:200]!r}")


def _candidates(override) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if override:
        return [("override", str(override))]
    if os.environ.get("AF_SHELL"):
        out.append(("AF_SHELL", os.environ["AF_SHELL"]))
    if os.name == "nt":
        g = shutil.which("git")
        if g:
            gp = Path(g).resolve()
            for rel in ("../bin/bash.exe", "../../bin/bash.exe", "../usr/bin/bash.exe"):
                out.append(("derived-from-git", str((gp.parent / rel).resolve())))
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"), r"C:\Program Files"):
            if base:
                out.append(("program-files", str(Path(base) / "Git" / "bin" / "bash.exe")))
    else:
        out.append(("posix", "/bin/bash"))
        w = shutil.which("bash")
        if w:
            out.append(("path", w))
    return out


def resolve_shell(override=None) -> dict:
    """The first verified supported shell, or ShellUnavailable.  Never trusts a bare name or the WindowsApps WSL alias."""
    tried = []
    for source, cand in _candidates(override):
        if not os.path.isabs(cand):
            tried.append(f"{source}: {cand!r} is not absolute")
            continue
        p = Path(cand)
        if os.name == "nt" and _is_windowsapps(cand):
            tried.append(f"{source}: {cand} is the WindowsApps WSL alias (refused)")
            continue
        if not p.is_file():
            tried.append(f"{source}: {cand} does not exist")
            continue
        try:
            _probe(p)
            return {"source": source, **_identity_of(p)}
        except ShellUnavailable as exc:
            tried.append(f"{source}: {exc}")
    raise ShellUnavailable("no supported shell: " + "; ".join(tried) if tried else "no supported shell candidates")


# ------------------------------------------------------------------ process tree
class _Job:
    """Windows Job Object that kills its whole process tree when terminated or when the last handle closes."""

    def __init__(self, proc):
        import ctypes
        from ctypes import wintypes
        self.k = k = ctypes.windll.kernel32
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.CloseHandle.argtypes = [wintypes.HANDLE]

        class BASIC(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                        ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("a", "b", "c", "d", "e", "f")]

        class EXT(ctypes.Structure):
            _fields_ = [("Basic", BASIC), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
        self.h = k.CreateJobObjectW(None, None)
        info = EXT()
        info.Basic.LimitFlags = 0x2000                                  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        set_ok = bool(self.h) and bool(k.SetInformationJobObject(self.h, 9, ctypes.byref(info), ctypes.sizeof(info)))
        self.ok = set_ok and bool(k.AssignProcessToJobObject(self.h, int(proc._handle)))

    def terminate(self) -> bool:
        return self.ok and bool(self.k.TerminateJobObject(self.h, 1))

    def close(self):
        if self.h:
            self.k.CloseHandle(self.h)                                  # KILL_ON_JOB_CLOSE: anything still inside dies here
            self.h = None


def _win_snapshot() -> list[tuple[int, int, str]]:
    """[(pid, ppid, exe name)] of every process (Toolhelp snapshot)."""
    import ctypes
    from ctypes import wintypes

    class PE(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD), ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]
    k = ctypes.windll.kernel32
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PE)]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    snap = k.CreateToolhelp32Snapshot(0x2, 0)
    out = []
    try:
        pe = PE()
        pe.dwSize = ctypes.sizeof(PE)
        ok = k.Process32FirstW(snap, ctypes.byref(pe))
        while ok:
            out.append((pe.th32ProcessID, pe.th32ParentProcessID, pe.szExeFile))
            ok = k.Process32NextW(snap, ctypes.byref(pe))
    finally:
        k.CloseHandle(snap)
    return out


def _win_create_time(pid: int):
    import ctypes
    from ctypes import wintypes
    k = ctypes.windll.kernel32
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k.OpenProcess(0x1000, False, pid)
    if not h:
        return None
    try:
        c, e, kt, ut = (wintypes.FILETIME() for _ in range(4))
        if not k.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut)):
            return None
        return (c.dwHighDateTime << 32) | c.dwLowDateTime
    finally:
        k.CloseHandle(h)


def _posix_table() -> list[tuple[int, int, str]]:
    out = subprocess.run(["ps", "-eo", "pid=,ppid=,comm="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append((int(parts[0]), int(parts[1]), parts[2]))
    return rows


def _create_id(pid: int):
    if os.name == "nt":
        return _win_create_time(pid)
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def descendants(root_pid: int) -> list[dict]:
    """Every live descendant of ``root_pid`` as {pid, ppid, name, created}; the root itself is not included."""
    rows = _win_snapshot() if os.name == "nt" else _posix_table()
    kids: dict[int, list] = {}
    for pid, ppid, name in rows:
        kids.setdefault(ppid, []).append((pid, name))
    found, stack, seen = [], [root_pid], {root_pid}
    while stack:
        cur = stack.pop()
        for pid, name in kids.get(cur, []):
            if pid not in seen:
                seen.add(pid)
                found.append({"pid": pid, "ppid": cur, "name": name, "created": _create_id(pid)})
                stack.append(pid)
    return sorted(found, key=lambda d: d["pid"])


def still_alive(recorded: list[dict]) -> list[dict]:
    """The recorded descendants that are STILL the same live process (pid + creation identity both match)."""
    return [d for d in recorded if d.get("created") is not None and _create_id(d["pid"]) == d["created"]]


def kill_tree(proc, job=None) -> str:
    if os.name == "nt":
        how = "job-object" if job is not None and job.terminate() else "taskkill-tree"
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)   # belt and braces for a child born before the job assignment
        return how
    import signal
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        return "killpg"
    except (ProcessLookupError, PermissionError):
        proc.kill()
        return "kill"


# ------------------------------------------------------------------ bounded run
def _append(path, rec: dict) -> None:
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")


def _mtime(p) -> float:
    try:
        return Path(p).stat().st_mtime if p is not None else 0.0
    except OSError:
        return 0.0


def _last_checkpoint(p):
    try:
        lines = [x for x in Path(p).read_text("utf-8").splitlines() if x.strip()] if p is not None else []
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        return None


def run_argv_bounded(argv: list[str], *, worker_id: str, operation: str, timeout_s: float, log_path=None, stdout=None, stderr=None, heartbeat_path=None,
                     checkpoint_path=None, heartbeat_s: float = DEFAULT_HEARTBEAT_S, stall_s: float = DEFAULT_STALL_S, cwd=None, env=None, poll_s: float = 0.05,
                     on_start=None, shell: dict | None = None, memory=None) -> dict:
    """Run ``argv`` (already an explicit executable) under TTL, heartbeat, stall and tree-reaping rules.  Output goes to ``stdout``/``stderr`` file objects or to ``log_path``.
    ``on_start(pid)`` is called right after spawn (the broker records the pid).  Never raises for a timeout; returns the END record.
    ``memory`` is a ``tools.af.memory_guard.Limits``: refuse at launch below its launch floor (no process is created), hold the one memory lease, sample host + tree memory while running,
    ask the job to checkpoint and exit at the soft floor (it gets SOFT_STOP_GRACE_S), terminate the tree at the hard floor; all are INCOMPLETE_DIAGNOSTIC and the measured peak is recorded."""
    allowance = min(float(timeout_s), float(MAX_TTL_S))
    watch = lease = None
    if memory is not None:
        from tools.af import memory_guard as MG
        chk = MG.launch_check(memory)
        refusal = None
        if not chk["ok"]:
            refusal = chk["reason"]
        else:
            try:
                if memory.lease_path:
                    lease = MG.acquire_lease(memory.lease_path, operation=operation)
            except MG.MemoryLeaseHeld as exc:
                refusal = str(exc)
        if refusal:
            rec = {"event": "END", "worker_id": worker_id, "operation": operation, "status": MEMORY_REFUSED, "error": refusal, "host_memory": chk["host"], "exit_code": None, "shell": shell,
                   "allowance_s": allowance, "elapsed_s": 0.0, "kill_method": None, "incomplete_diagnostic": True, "descendants_before_kill": [], "descendants_alive_after_kill": [], "tree_reaped": True}
            _append(heartbeat_path, rec)
            return rec
        if memory.soft_stop_file and memory.soft_stop_file.exists():
            memory.soft_stop_file.unlink()
        env = dict(env if env is not None else os.environ)
        if memory.soft_stop_file:
            env[MG.SOFT_STOP_ENV] = str(memory.soft_stop_file)
        watch = MG.Watch(memory)
    own_log = None
    if stdout is None:
        log_path = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        own_log = open(log_path, "wb")
        stdout, stderr = own_log, subprocess.STDOUT
    elif stderr is None:
        stderr = subprocess.STDOUT
    size_of = (lambda: Path(log_path).stat().st_size) if log_path else (lambda: sum(os.fstat(f.fileno()).st_size for f in (stdout, stderr) if hasattr(f, "fileno")))
    kw: dict = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kw["start_new_session"] = True
    status, killed_by, stalls = None, None, 0
    soft_at = None
    desc_before: list[dict] = []
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(argv, cwd=str(cwd) if cwd else None, env=env, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, **kw)
        job = _Job(proc) if os.name == "nt" else None
        if lease is not None:
            from tools.af import memory_guard as MG
            MG.transfer_lease(memory.lease_path, proc.pid)                                           # the lease is the worker's, not the launcher's
        if on_start:
            on_start(proc.pid)
        _append(heartbeat_path, {"event": "START", "worker_id": worker_id, "operation": operation, "pid": proc.pid, "allowance_s": allowance, "shell": shell, "argv0": argv[0]})
        last_hb = last_progress = t0
        heartbeat_size = observed_size = 0
        last_ck = _mtime(checkpoint_path)
        try:
            while True:
                try:
                    proc.wait(timeout=poll_s)
                    break
                except subprocess.TimeoutExpired:
                    pass
                now = time.monotonic()
                try:
                    size = size_of()
                except OSError:
                    size = observed_size
                ckm = _mtime(checkpoint_path)
                if size > observed_size or ckm > last_ck:                # either signal alone resets the stall timer
                    last_progress, stalls = now, 0
                observed_size, last_ck = max(observed_size, size), max(last_ck, ckm)
                mem = watch.poll(proc.pid, descendants) if watch else None
                if mem == "HARD":
                    status = MEMORY_HARD_STOP
                elif mem == "SOFT":
                    soft_at = now
                    _append(heartbeat_path, {"event": "MEMORY_SOFT_STOP_REQUESTED", "worker_id": worker_id, "operation": operation, "elapsed_s": round(now - t0, 3), **watch.current})
                elif soft_at is not None and now - soft_at > SOFT_STOP_GRACE_S:
                    status = MEMORY_SOFT_STOP
                if status is not None:
                    pass
                elif now - t0 > allowance:
                    status = TIME_BUDGET_EXCEEDED
                elif now - last_progress > stall_s:
                    stalls += 1
                    last_progress = now                                   # the next stall needs a further full window with no progress
                    _append(heartbeat_path, {"event": "STALL", "worker_id": worker_id, "operation": operation, "elapsed_s": round(now - t0, 3), "consecutive_stalls": stalls,
                                             "action": "interrupt-and-inspect" if stalls < 2 else "circuit-breaker-trip"})
                    if stalls >= 2:
                        status = STALL_CIRCUIT_TRIPPED
                if status is not None:
                    desc_before = descendants(proc.pid)                   # recorded BEFORE termination
                    killed_by = kill_tree(proc, job)
                    break
                if now - last_hb >= heartbeat_s:
                    _append(heartbeat_path, {"event": "HEARTBEAT", "worker_id": worker_id, "operation": operation, "elapsed_s": round(now - t0, 3),
                                             "last_checkpoint": _last_checkpoint(checkpoint_path), "output_bytes": observed_size,
                                             "output_growth_bytes": observed_size - heartbeat_size, "remaining_s": round(allowance - (now - t0), 3), "pid": proc.pid,
                                             "shell": shell, "memory": watch.current if watch and watch.samples else None})
                    last_hb, heartbeat_size = now, observed_size
            if killed_by is not None:
                try:
                    proc.wait(timeout=KILL_WAIT_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=KILL_WAIT_S)
        finally:
            if job is not None:
                job.close()
    finally:
        if own_log is not None:
            own_log.close()
    if status is None:
        status = MEMORY_SOFT_STOP if soft_at is not None else (OK if proc.returncode == 0 else COMMAND_FAILED)   # a job that checkpointed and exited on request is INCOMPLETE, whatever its code
    time.sleep(0.2 if desc_before else 0)
    survivors = still_alive(desc_before)
    rec = {"event": "END", "worker_id": worker_id, "operation": operation, "status": status, "kill_method": killed_by, "exit_code": proc.returncode,
           "elapsed_s": round(time.monotonic() - t0, 3), "allowance_s": allowance, "shell": shell, "last_checkpoint": _last_checkpoint(checkpoint_path),
           "log_path": str(log_path) if log_path else None, "incomplete_diagnostic": status in (TIME_BUDGET_EXCEEDED, STALL_CIRCUIT_TRIPPED, MEMORY_SOFT_STOP, MEMORY_HARD_STOP),
           "descendants_before_kill": desc_before, "descendants_alive_after_kill": survivors, "tree_reaped": not survivors}
    if watch is not None:
        from tools.af import memory_guard as MG
        rec["memory"] = watch.summary()
        MG.record_peak(memory.peak_ledger, operation=operation, source_faces=None, summary=rec["memory"])
        if lease is not None:
            MG.release_lease(memory.lease_path, proc.pid)
    _append(heartbeat_path, rec)
    return rec


def run_shell_bounded(command: str, *, worker_id: str, operation: str, timeout_s: float, log_path, shell: str | None = None, **kw) -> dict:
    """Run ``command`` through an explicitly resolved shell.  No usable shell => SHELL_UNAVAILABLE, and NO worker process is created."""
    try:
        sh = resolve_shell(shell)
    except ShellUnavailable as exc:
        rec = {"event": "END", "worker_id": worker_id, "operation": operation, "status": SHELL_UNAVAILABLE, "error": str(exc), "exit_code": None, "shell": None,
               "allowance_s": min(float(timeout_s), float(MAX_TTL_S)), "elapsed_s": 0.0, "kill_method": None, "incomplete_diagnostic": False,
               "descendants_before_kill": [], "descendants_alive_after_kill": [], "tree_reaped": True}
        _append(kw.get("heartbeat_path"), rec)
        return rec
    return run_argv_bounded([sh["path"], "-c", command], worker_id=worker_id, operation=operation, timeout_s=timeout_s, log_path=log_path, shell=sh, **kw)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--operation", required=True)
    ap.add_argument("--timeout-s", type=float, required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--heartbeat")
    ap.add_argument("--checkpoint")
    ap.add_argument("--heartbeat-s", type=float, default=DEFAULT_HEARTBEAT_S)
    ap.add_argument("--stall-s", type=float, default=DEFAULT_STALL_S)
    ap.add_argument("--shell", help="absolute path of the shell to use (verified before use)")
    ap.add_argument("command")
    a = ap.parse_args(argv)
    r = run_shell_bounded(a.command, worker_id=a.worker_id, operation=a.operation, timeout_s=a.timeout_s, log_path=a.log, heartbeat_path=a.heartbeat, checkpoint_path=a.checkpoint,
                          heartbeat_s=a.heartbeat_s, stall_s=a.stall_s, shell=a.shell)
    print(json.dumps(r, sort_keys=True))
    return CLI_EXIT[r["status"]]


if __name__ == "__main__":
    sys.exit(main())
