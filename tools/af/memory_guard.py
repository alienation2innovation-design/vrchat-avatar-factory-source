"""Host memory guard for heavy jobs (host only, stdlib only, Windows + POSIX best effort).

A heavy job (a decimation, a render, a build) takes the MEMORY LEASE, is refused unless the host has ``launch_floor_gb`` available, is watched while it runs, is asked to
stop at ``soft_floor_gb`` (a file the job polls: it writes a resumable checkpoint and exits) and has its whole process tree terminated at ``hard_floor_gb``.  Measured values go
in the record: host total/available/committed, the tree's private bytes, the minimum available seen and the PEAK, so a later run derives its launch requirement from a source
size and a measured peak rather than from a constant.  The floors below are starting values for a 31 GB host, not universal constants: callers pass their own.

Status MEMORY_REFUSED_AT_LAUNCH / MEMORY_SOFT_STOP / MEMORY_HARD_STOP are INCOMPLETE_DIAGNOSTIC (CLI exit 3); files already written are never touched.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

GB = float(1 << 30)
DEFAULT_LAUNCH_FLOOR_GB = 10.0
DEFAULT_SOFT_FLOOR_GB = 6.0
DEFAULT_HARD_FLOOR_GB = 3.0
SOFT_STOP_ENV = "AF_MEMORY_SOFT_STOP_FILE"
LEASE_STALE_S = 6 * 3600


class MemoryLeaseHeld(Exception):
    pass


def host_memory() -> dict:
    """{total_gb, available_gb, committed_gb, commit_limit_gb} of the host (committed/limit None where the platform does not say)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD), ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                        ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64), ("ullTotalVirtual", ctypes.c_uint64),
                        ("ullAvailVirtual", ctypes.c_uint64), ("ullAvailExtendedVirtual", ctypes.c_uint64)]
        ms = MS()
        ms.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return {"total_gb": ms.ullTotalPhys / GB, "available_gb": ms.ullAvailPhys / GB, "committed_gb": (ms.ullTotalPageFile - ms.ullAvailPageFile) / GB,
                "commit_limit_gb": ms.ullTotalPageFile / GB}
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, _, v = line.partition(":")
        info[k] = int(v.split()[0]) * 1024
    return {"total_gb": info["MemTotal"] / GB, "available_gb": info["MemAvailable"] / GB,
            "committed_gb": info.get("Committed_AS", 0) / GB, "commit_limit_gb": info.get("CommitLimit", 0) / GB}


def private_bytes(pid: int) -> int:
    """Private (commit) bytes of one process, 0 if unreadable."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                        ("PrivateUsage", ctypes.c_size_t)]
        k = ctypes.windll.kernel32
        k.OpenProcess.restype = wintypes.HANDLE
        k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k.OpenProcess(0x1000, False, pid) or k.OpenProcess(0x0410, False, pid)      # QUERY_LIMITED_INFORMATION, else QUERY_INFORMATION|VM_READ
        if not h:
            return 0
        try:
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            return int(pmc.PrivateUsage) if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb) else 0
        finally:
            k.CloseHandle(h)
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


def tree_private_gb(root_pid: int, descendants_fn) -> float:
    """Private memory of ``root_pid`` and every live descendant (``descendants_fn(root) -> [{pid}]``, bounded_shell.descendants)."""
    total = private_bytes(root_pid)
    for d in descendants_fn(root_pid):
        total += private_bytes(d["pid"])
    return total / GB


def required_available_gb(source_faces: int, peak_gb_per_million_faces: float, safety_gb: float = 4.0) -> float:
    """Launch requirement DERIVED from a measured peak (never from a constant): predicted peak for this source size plus safety headroom."""
    return source_faces / 1e6 * peak_gb_per_million_faces + safety_gb


class Limits:
    def __init__(self, launch_floor_gb=DEFAULT_LAUNCH_FLOOR_GB, soft_floor_gb=DEFAULT_SOFT_FLOOR_GB, hard_floor_gb=DEFAULT_HARD_FLOOR_GB, sample_s=2.0, heartbeat_s=60.0,
                 lease_path=None, soft_stop_file=None, peak_ledger=None, operation=None):
        if not (hard_floor_gb < soft_floor_gb < launch_floor_gb):
            raise ValueError("floors must satisfy hard < soft < launch")
        self.launch_floor_gb, self.soft_floor_gb, self.hard_floor_gb = launch_floor_gb, soft_floor_gb, hard_floor_gb
        self.sample_s, self.heartbeat_s = sample_s, heartbeat_s
        self.lease_path = Path(lease_path) if lease_path else None
        self.soft_stop_file = Path(soft_stop_file) if soft_stop_file else None
        self.peak_ledger = Path(peak_ledger) if peak_ledger else None
        self.operation = operation


def _read_lease(p: Path):
    try:
        return json.loads(p.read_text("utf-8"))
    except (OSError, ValueError):
        return None


def acquire_lease(path, *, operation: str, pid: int | None = None) -> dict:
    """One heavy job at a time.  A lease whose owner is no longer the same live process (pid + creation identity) or is older than LEASE_STALE_S is stale and replaced."""
    from tools.af import bounded_shell as bs
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    me = pid or os.getpid()
    held = _read_lease(path)
    if held:
        live = bs._create_id(held.get("pid", -1)) == held.get("created") and held.get("created") is not None
        if live and time.time() - held.get("at_epoch", 0) < LEASE_STALE_S and held.get("pid") != me:
            raise MemoryLeaseHeld(f"memory lease held by {held.get('operation')} (pid {held.get('pid')}); refusing to start another heavy job")
    rec = {"operation": operation, "pid": me, "created": bs._create_id(me), "at_epoch": time.time()}
    path.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def transfer_lease(path, new_pid: int) -> dict:
    """Hand the lease from the launcher to the worker it spawned (the worker's identity is what proves the lease is live)."""
    from tools.af import bounded_shell as bs
    path = Path(path)
    held = _read_lease(path) or {}
    rec = {**held, "pid": new_pid, "created": bs._create_id(new_pid), "at_epoch": time.time()}
    path.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def release_lease(path, pid: int | None = None) -> None:
    path = Path(path)
    held = _read_lease(path)
    if held and held.get("pid") == (pid or os.getpid()):
        try:
            path.unlink()
        except OSError:
            pass


def launch_check(limits: Limits) -> dict:
    """{ok, reason, host} before anything starts."""
    h = host_memory()
    if h["available_gb"] < limits.launch_floor_gb:
        return {"ok": False, "reason": f"available {h['available_gb']:.2f} GB is below the launch floor {limits.launch_floor_gb:.2f} GB", "host": h}
    return {"ok": True, "reason": None, "host": h}


class Watch:
    """Sampled while a job runs; ``poll(proc_pid, descendants_fn)`` returns None, 'SOFT' or 'HARD'."""

    def __init__(self, limits: Limits):
        self.l = limits
        self.peak_tree_gb = 0.0
        self.min_available_gb = host_memory()["available_gb"]
        self.max_committed_gb = 0.0
        self.soft_sent = False
        self.last = 0.0
        self.samples = 0

    def poll(self, pid: int, descendants_fn):
        now = time.monotonic()
        if now - self.last < self.l.sample_s:
            return None
        self.last = now
        h = host_memory()
        tree = tree_private_gb(pid, descendants_fn)
        self.samples += 1
        self.peak_tree_gb = max(self.peak_tree_gb, tree)
        self.min_available_gb = min(self.min_available_gb, h["available_gb"])
        self.max_committed_gb = max(self.max_committed_gb, h["committed_gb"])
        self.current = {"available_gb": round(h["available_gb"], 3), "committed_gb": round(h["committed_gb"], 3), "tree_private_gb": round(tree, 3)}
        if h["available_gb"] < self.l.hard_floor_gb:
            return "HARD"
        if h["available_gb"] < self.l.soft_floor_gb and not self.soft_sent:
            self.soft_sent = True
            if self.l.soft_stop_file:
                self.l.soft_stop_file.parent.mkdir(parents=True, exist_ok=True)
                self.l.soft_stop_file.write_text(json.dumps({"at": time.time(), "available_gb": h["available_gb"]}), encoding="utf-8")
            return "SOFT"
        return None

    def summary(self) -> dict:
        return {"peak_tree_private_gb": round(self.peak_tree_gb, 3), "min_available_gb": round(self.min_available_gb, 3), "max_committed_gb": round(self.max_committed_gb, 3),
                "samples": self.samples, "launch_floor_gb": self.l.launch_floor_gb, "soft_floor_gb": self.l.soft_floor_gb, "hard_floor_gb": self.l.hard_floor_gb}


def soft_stop_requested(path=None) -> bool:
    """For the job itself: has the guard asked it to checkpoint and exit?  (``AF_MEMORY_SOFT_STOP_FILE`` is set by the guard.)"""
    p = path or os.environ.get(SOFT_STOP_ENV)
    return bool(p) and Path(p).is_file()


def record_peak(ledger, *, operation: str, source_faces: int | None, summary: dict) -> None:
    if ledger is None:
        return
    ledger = Path(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    row = {"operation": operation, "source_faces": source_faces, "at_epoch": time.time(), **summary}
    with open(ledger, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
