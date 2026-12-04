"""Run guards of ``tools.relay_fidelity_carrier_control``: the persistent circuit breaker and the per-unit wall-clock budget (host only, stdlib only).

CIRCUIT BREAKER.  History lives OUTSIDE any disposable --out-dir, in an append-only JSONL file under ``<repo>/builds/_work/<mission>/fidelity-circuit/`` (``builds/`` is gitignored),
one file per KEY = sha256(mission, threshold class, control-set hash, tool versions).  Changing --out-dir therefore never resets it; changing the control set or a tool version starts a
separate history (a different experiment).  Every run appends one record; every refusal and every override appends one too.  Records are hash-chained (``prev_sha256``), so a rewrite is visible.

  * A run's SIGNATURE is the sorted open (inseparable) keys plus the sorted unexpected control verdicts.  Incomplete runs are recorded but carry no signature and never count.
  * TWO consecutive complete runs with the same non-empty signature stop the lane: the next run refuses before doing any work.
  * Override needs ALL of: ``--override-circuit``, ``--lead-diagnosis <file>`` (existing, non-empty text; its path, sha256 and text are recorded) and a DEPENDENCY HASH (test files + control set +
    camera set + source) that differs from the one recorded on the tripped run.  A bare ``--override-circuit`` refuses.  An override authorises exactly ONE run: if that run's signature is
    unchanged again the breaker trips again immediately.

WALL BUDGET.  ``WallBudget`` is checked around INDIVIDUAL work units.  ``begin(name, estimate_s, hard_max_s)`` refuses a unit whose estimate does not fit in the remaining budget.  A unit that
cannot be interrupted safely (numpy / PIL inside one call) is checkpointed at its phase boundary and its MAXIMUM POSSIBLE OVERRUN (start + hard_max - total, never negative) is DECLARED in the
record before the unit starts; the actual duration is added when it ends.  The clock is injectable (tests use a fake clock).

HARD TIME BOUND.  ``WallBudget`` alone only NOTICES elapsed time after a blocking numpy / PIL call returns.  ``run_bounded`` runs one expensive non-interruptible unit in a CHILD PROCESS
(``python -m tools.relay_fidelity_guard --child <job>``: a fresh interpreter; the unit is an importable ``module:function`` plus JSON arguments).  The child writes a durable phase-boundary
checkpoint file and its result file by atomic rename.  The parent enforces ``allowance = min(declared hard max, remaining budget + declared cleanup allowance)`` against a REAL monotonic clock;
on expiry it kills ONLY that child and its own descendants (Windows: a Job Object holding exactly that child, verified against the recorded pid + creation time; POSIX: that child's own process
group), records TIME_BUDGET_EXCEEDED (unit, allowance, actual elapsed, the retained checkpoints) and raises ``TimeBudgetExceeded``.  Earlier completed checkpoints are never touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

GUARD_VERSION = "1"
TRIP_RUNS = 2


class GuardRefused(Exception):
    pass


def canon(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ===================================================================== circuit breaker
def history_key(mission: str, threshold_class: str, control_set_sha256: str, tool_versions: dict) -> str:
    return canon({"mission": mission, "threshold_class": threshold_class, "control_set_sha256": control_set_sha256, "tool_versions": tool_versions})


def signature(open_keys, unexpected) -> dict:
    return {"open_keys": sorted(open_keys), "unexpected": sorted(unexpected)}


def dependency_hash(test_files, control_set_sha256: str, camera_set_sha256: str, source_sha256: str) -> str:
    """The inputs a corrective change can touch without touching the key: the test files, the camera set and the source.  (The control set and tool versions are in the key.)"""
    tests = {}
    for p in sorted(Path(x) for x in test_files):
        tests[p.name] = sha_bytes(p.read_bytes()) if p.is_file() else "ABSENT"
    return canon({"tests": tests, "control_set": control_set_sha256, "cameras": camera_set_sha256, "source": source_sha256})


class Circuit:
    def __init__(self, history_dir, key: str, *, clock=time.time):
        self.dir = Path(history_dir)
        self.key = key
        self.path = self.dir / f"{key[:24]}.jsonl"
        self.clock = clock

    # ------------------------------------------------------------ records
    def records(self) -> list:
        if not self.path.is_file():
            return []
        out = [json.loads(line) for line in self.path.read_text("utf-8").splitlines() if line.strip()]
        prev = None
        for r in out:
            body = {k: v for k, v in r.items() if k != "record_sha256"}
            if r.get("prev_sha256") != prev or canon(body) != r.get("record_sha256"):
                raise GuardRefused(f"CIRCUIT HISTORY TAMPERED: {self.path} fails its hash chain at seq {r.get('seq')}")
            prev = r["record_sha256"]
        return out

    def _append(self, kind: str, **fields) -> dict:
        recs = self.records()
        body = {"seq": len(recs), "kind": kind, "key": self.key, "at": round(self.clock(), 3), "prev_sha256": recs[-1]["record_sha256"] if recs else None, **fields}
        body["record_sha256"] = canon(body)
        self.dir.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(body, sort_keys=True) + "\n")
        return body

    # ------------------------------------------------------------ state
    def state(self) -> dict:
        """tripped = the last TRIP_RUNS complete runs share one non-empty signature AND no override was recorded after the last of them."""
        recs = self.records()
        runs = [r for r in recs if r["kind"] == "run" and r.get("signature") is not None]
        tripped = False
        last = runs[-1] if runs else None
        if len(runs) >= TRIP_RUNS and last["signature"] == runs[-2]["signature"] and (last["signature"]["open_keys"] or last["signature"]["unexpected"]):
            tripped = not any(r["kind"] == "override" and r["seq"] > last["seq"] for r in recs)
        return {"tripped": tripped, "runs": len([r for r in recs if r["kind"] == "run"]), "last_run": last}

    # ------------------------------------------------------------ gate before a run
    def precheck(self, *, override: bool, diagnosis_path, dep_hash: str) -> dict:
        st = self.state()
        if override and not diagnosis_path:
            self._append("refusal", reason="bare override: no Lead diagnosis file")
            raise GuardRefused("CIRCUIT OVERRIDE REFUSED: --override-circuit needs --lead-diagnosis <file> (a recorded Lead diagnosis); a bare override is not accepted")
        if not st["tripped"]:
            if override:
                raise GuardRefused("CIRCUIT OVERRIDE REFUSED: the breaker is not tripped for this key; run without --override-circuit")
            return st
        sig = st["last_run"]["signature"]
        if not override:
            self._append("refusal", reason="tripped", signature=sig)
            raise GuardRefused(f"CIRCUIT BREAKER: {TRIP_RUNS} consecutive runs left the same failure / open-key signature {sig}; the lane is stopped. History: {self.path}. "
                               "Override needs --override-circuit --lead-diagnosis <file> AND a changed test/control dependency hash")
        dp = Path(diagnosis_path)
        text = dp.read_text("utf-8") if dp.is_file() else ""
        if not text.strip():
            self._append("refusal", reason="override diagnosis missing or empty", diagnosis_path=str(dp))
            raise GuardRefused(f"CIRCUIT OVERRIDE REFUSED: the Lead diagnosis {dp} is missing or has no text")
        if dep_hash == st["last_run"].get("dependency_hash"):
            self._append("refusal", reason="override with unchanged dependency hash", dependency_hash=dep_hash, diagnosis_sha256=sha_bytes(dp.read_bytes()))
            raise GuardRefused("CIRCUIT OVERRIDE REFUSED: the test / control dependency hash is unchanged since the tripped run; change a test or control dependency first")
        self._append("override", diagnosis_path=str(dp), diagnosis_sha256=sha_bytes(dp.read_bytes()), diagnosis_text=text[:8000], dependency_hash=dep_hash,
                     tripped_run_dependency_hash=st["last_run"].get("dependency_hash"), tripped_run_seq=st["last_run"]["seq"])
        return {**st, "overridden": True}

    # ------------------------------------------------------------ record a finished run
    def record_run(self, *, complete: bool, sig: dict | None, dep_hash: str, out_dir: str, ledger_sha256: str | None, measured: int) -> dict:
        self._append("run", signature=sig if complete else None, complete=complete, dependency_hash=dep_hash, out_dir=str(out_dir), ledger_sha256=ledger_sha256, measured=measured)
        return self.state()


# ===================================================================== wall budget
class BudgetExhausted(Exception):
    pass


class WallBudget:
    def __init__(self, total_s: float, *, clock=time.time):
        self.total, self.clock, self.t0 = float(total_s), clock, clock()
        self.units: list = []          # every started unit, with its declared maximum overrun and actual duration
        self.refused: list = []        # every unit refused for lack of budget
        self.exceeded: list = []       # every unit killed for exceeding its hard allowance (TIME_BUDGET_EXCEEDED)
        self.current = None

    def elapsed(self) -> float:
        return self.clock() - self.t0

    def remaining(self) -> float:
        return self.total - self.elapsed()

    def begin(self, name: str, estimate_s: float, hard_max_s: float | None = None, *, interruptible: bool = False, mandatory: bool = False) -> dict:
        """Start a unit or raise BudgetExhausted (recorded in ``refused``).  ``mandatory`` units (finalising the ledger) always start, with their overrun declared."""
        hard = float(hard_max_s if hard_max_s is not None else estimate_s)
        rem = self.remaining()
        if estimate_s > rem and not mandatory:
            self.refused.append({"unit": name, "estimate_s": estimate_s, "hard_max_s": hard, "remaining_s": round(rem, 1), "at_s": round(self.elapsed(), 1)})
            raise BudgetExhausted(f"{name}: estimate {estimate_s:.0f} s does not fit in the remaining {rem:.0f} s")
        u = {"unit": name, "estimate_s": round(float(estimate_s), 1), "hard_max_s": round(hard, 1), "interruptible": interruptible, "mandatory": mandatory,
             "start_s": round(self.elapsed(), 1), "remaining_before_s": round(rem, 1),
             "max_possible_overrun_s": 0.0 if interruptible else round(max(0.0, hard - rem), 1)}
        self.units.append(u)
        self.current = u
        return u

    def unit_allowance(self, hard_max_s: float, cleanup_s: float) -> float:
        """The real-time limit of a unit about to run in a child: min(declared hard maximum, remaining budget + declared cleanup allowance); never negative."""
        return round(max(0.0, min(float(hard_max_s), self.remaining() + float(cleanup_s))), 3)

    def record_exceeded(self, rec: dict) -> None:
        self.exceeded.append(rec)
        if self.current is not None:
            self.current["time_budget_exceeded"] = True
            self.end()

    def fits(self, estimate_s: float) -> bool:
        return estimate_s <= self.remaining()

    def refuse(self, name: str, estimate_s: float, hard_max_s: float | None = None) -> None:
        self.refused.append({"unit": name, "estimate_s": round(float(estimate_s), 1), "hard_max_s": round(float(hard_max_s if hard_max_s is not None else estimate_s), 1),
                             "remaining_s": round(self.remaining(), 1), "at_s": round(self.elapsed(), 1)})

    def end(self) -> dict:
        u = self.current
        u["actual_s"] = round(self.elapsed() - u["start_s"], 1)
        u["overran_s"] = round(max(0.0, self.elapsed() - self.total), 1)
        self.current = None
        return u

    def declaration(self) -> dict:
        """The ledger / heartbeat statement: what ran, what was refused, and the worst overrun that was ever declared."""
        return {"total_s": self.total, "elapsed_s": round(self.elapsed(), 1), "units": self.units, "refused_units": self.refused,
                "time_budget_exceeded": self.exceeded,
                "max_declared_overrun_s": max([u["max_possible_overrun_s"] for u in self.units] + [0.0]),
                "actual_overrun_s": round(max(0.0, self.elapsed() - self.total), 1), "current_unit": self.current["unit"] if self.current else None}

    def heartbeat_line(self) -> str:
        c = self.current
        return (f"budget {self.elapsed():.0f}/{self.total:.0f} s" + (f"; unit={c['unit']} est {c['estimate_s']} s hard max {c['hard_max_s']} s declared max overrun {c['max_possible_overrun_s']} s" if c else ""))


# ===================================================================== bounded child execution
DEFAULT_CLEANUP_S = 20.0
KILL_WAIT_S = 10.0
REPO_ROOT = Path(__file__).resolve().parents[1]


class UnitFailed(Exception):
    """The child ran and reported a failure (an exception inside the unit, or it died without a result).  Never a hang."""

    def __init__(self, record: dict):
        super().__init__(f"{record['unit']}: unit failed: {record.get('error')}")
        self.record = record


class TimeBudgetExceeded(Exception):
    """TIME_BUDGET_EXCEEDED: the child was killed at its allowance.  ``record`` names the unit, the allowance, the actual elapsed time and the retained checkpoints."""

    def __init__(self, record: dict):
        super().__init__(f"TIME_BUDGET_EXCEEDED: {record['unit']} killed after {record['elapsed_s']} s (allowance {record['allowance_s']} s)")
        self.record = record


def atomic_write_json(path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, sort_keys=True, default=str))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)


def read_checkpoints(path) -> list:
    p = Path(path)
    try:
        return list(json.loads(p.read_text("utf-8")).get("phases", []))
    except (OSError, ValueError):
        return []


class _Checkpointer:
    def __init__(self, path, unit):
        self.path, self.unit, self.phases = Path(path), unit, []

    def __call__(self, phase: str, data=None):
        self.phases.append({"phase": phase, "at_unix": round(time.time(), 3), "data": data})
        atomic_write_json(self.path, {"unit": self.unit, "phases": self.phases})


def _result_path(checkpoint_path) -> Path:
    c = Path(checkpoint_path)
    return c.with_name(c.name + ".result.json")


def child_main(job_file: str) -> int:
    """Entry of the child interpreter: run ``fn(args, checkpoint)``; write the result by atomic rename (success AND failure); the parent decides what a missing result means."""
    job = json.loads(Path(job_file).read_text("utf-8"))
    for extra in reversed(job.get("pythonpath") or []):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    res_path = _result_path(job["checkpoint_path"])
    ck = _Checkpointer(job["checkpoint_path"], job["unit"])
    try:
        import importlib
        mod, _, fn = job["fn"].partition(":")
        out = getattr(importlib.import_module(mod), fn)(job["args"], ck)
        atomic_write_json(res_path, {"ok": True, "result": out})
        return 0
    except BaseException as exc:                         # noqa: BLE001 - every failure must surface as a recorded failure, not a hang
        atomic_write_json(res_path, {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        return 1


def _win_identity(pid: int):
    """Creation FILETIME of a Windows process, or None."""
    import ctypes
    from ctypes import wintypes
    k = ctypes.windll.kernel32
    k.OpenProcess.restype = wintypes.HANDLE
    h = k.OpenProcess(0x1000, False, pid)             # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        c, e, kt, ut = (wintypes.FILETIME() for _ in range(4))
        if not k.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kt), ctypes.byref(ut)):
            return None
        return (c.dwHighDateTime << 32) | c.dwLowDateTime
    finally:
        k.CloseHandle(h)


def _posix_identity(pid: int):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def _identity(pid: int):
    return _win_identity(pid) if os.name == "nt" else _posix_identity(pid)


class _Job:
    """A Windows Job Object holding exactly one child (and, by inheritance, its descendants).  Terminating it kills that tree and nothing else."""

    def __init__(self, proc):
        import ctypes
        from ctypes import wintypes
        self.k = k = ctypes.windll.kernel32
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        self.h = k.CreateJobObjectW(None, None)
        self.ok = bool(self.h) and bool(k.AssignProcessToJobObject(self.h, int(proc._handle)))

    def terminate(self) -> bool:
        return self.ok and bool(self.k.TerminateJobObject(self.h, 1))

    def close(self):
        if self.h:
            self.k.CloseHandle(self.h)
            self.h = None


def _kill_tree(proc, ident, job) -> str:
    """Kill this child and its own descendants only.  Returns the method used."""
    if os.name == "nt":
        if _identity(proc.pid) != ident:                          # a reused pid is never touched
            return "identity-mismatch-not-killed"
        if job is not None and job.terminate():
            return "job-object"
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, check=False)
        return "taskkill-tree"
    import signal
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        return "killpg"
    except (ProcessLookupError, PermissionError):
        proc.kill()
        return "kill"


def run_bounded(unit_name: str, fn_spec: str, args, timeout_s: float, checkpoint_path, *, cleanup_s: float = DEFAULT_CLEANUP_S, poll_s: float = 0.05, pythonpath=None, cwd=None) -> dict:
    """Run ``fn_spec`` ("package.module:function"; called as ``fn(args, checkpoint)`` with JSON-serialisable ``args``; it returns a JSON-serialisable value and may call
    ``checkpoint(phase, data)`` at phase boundaries) in a child interpreter with a REAL timeout of ``timeout_s`` seconds.

    Returns {"unit", "result", "elapsed_s", "allowance_s", "checkpoints", "pid", "result_path", "log_path"}.
    Raises ``TimeBudgetExceeded`` (child killed; checkpoints retained in the record) or ``UnitFailed`` (unit exception / died without a result)."""
    ckpt = Path(checkpoint_path)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    res_path, log_path, job_path = _result_path(ckpt), ckpt.with_name(ckpt.name + ".log"), ckpt.with_name(ckpt.name + ".job.json")
    for stale in (res_path, ckpt):                                # an earlier attempt's result must never satisfy this one
        if stale.exists():
            stale.unlink()
    atomic_write_json(job_path, {"unit": unit_name, "fn": fn_spec, "args": args, "checkpoint_path": str(ckpt), "pythonpath": [str(x) for x in (pythonpath or [])]})
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    kw: dict = {}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kw["start_new_session"] = True
    t0 = time.monotonic()
    with open(log_path, "wb") as logf:
        proc = subprocess.Popen([sys.executable, "-m", "tools.relay_fidelity_guard", "--child", str(job_path)], cwd=str(cwd or REPO_ROOT), env=env,
                                stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, **kw)
        ident = _identity(proc.pid)
        job = _Job(proc) if os.name == "nt" else None
        killed_by = None
        try:
            while True:
                try:
                    proc.wait(timeout=poll_s)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() - t0 > timeout_s:
                        killed_by = _kill_tree(proc, ident, job)
                        break
            if killed_by is not None:
                try:
                    proc.wait(timeout=KILL_WAIT_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=KILL_WAIT_S)
        finally:
            if job is not None:
                job.close()
    elapsed = round(time.monotonic() - t0, 3)
    cps = read_checkpoints(ckpt)
    base = {"unit": unit_name, "fn": fn_spec, "allowance_s": round(float(timeout_s), 3), "cleanup_allowance_s": float(cleanup_s), "elapsed_s": elapsed, "pid": proc.pid,
            "checkpoint_path": str(ckpt), "log_path": str(log_path), "checkpoints": cps, "completed_phases": [c["phase"] for c in cps]}
    if killed_by is not None:
        raise TimeBudgetExceeded({**base, "status": "TIME_BUDGET_EXCEEDED", "kill_method": killed_by, "exit_code": proc.returncode})
    if not res_path.is_file():
        raise UnitFailed({**base, "status": "UNIT_DIED", "error": f"child exited {proc.returncode} without writing a result (see {log_path})", "exit_code": proc.returncode})
    try:
        r = json.loads(res_path.read_text("utf-8"))
    except ValueError as exc:
        raise UnitFailed({**base, "status": "UNIT_DIED", "error": f"unreadable result file: {exc}", "exit_code": proc.returncode})
    if not r.get("ok"):
        raise UnitFailed({**base, "status": "UNIT_FAILED", "error": r.get("error"), "traceback": r.get("traceback"), "exit_code": proc.returncode})
    return {**base, "result": r["result"], "result_path": str(res_path)}


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        raise SystemExit(child_main(sys.argv[2]))
    raise SystemExit("usage: python -m tools.relay_fidelity_guard --child <job.json>")
