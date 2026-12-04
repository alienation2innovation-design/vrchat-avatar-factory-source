"""Measured host capacity. Numbers only — no scheduling policy here.

This module answers "what does this machine actually have right now?"
and nothing else. It never decides what may run: `plan.frontier` does
that, from these numbers plus a budget the caller states out loud. The
split is deliberate, because a measurement that also judges is a
measurement nobody can audit.

WHY VRAM IS READ FROM nvidia-smi AND NEVER FROM WMI
----------------------------------------------------
`Win32_VideoController.AdapterRAM` on this machine reports **4 GB** for
an RTX 5070 Ti whose true figure is **12227 MiB** (`nvidia-smi`). That
field is an unsigned 32-bit quantity, so anything at or above 4 GiB
wraps; the number is not a small error, it is a different number.

A scheduler reading it would defer heavy lanes that fit comfortably and
report `RESOURCE_BLOCKED` for each of them. That is a FALSE RED — the
resource-side twin of the false green this repository keeps paying for,
and worse in one respect: a false green eventually gets caught by a
human wearing the avatar, while a false red just looks like a busy
machine and nobody ever investigates an orchestrator for being
cautious.

So: `nvidia-smi`, or `UNMEASURED`. There is no WMI fallback, on purpose.
`tests/unit/af/test_capacity.py` parses this module and fails if any
executable string or identifier in it names a WMI surface — a comment
may explain the ban, code may not re-introduce it.

RAM is read through `GlobalMemoryStatusEx`, whose fields are 64-bit
(`ULONGLONG`) for exactly the reason above.

EVERY FIELD SAYS WHERE IT CAME FROM
------------------------------------
Each block carries a `source`. When a probe cannot run, the numbers are
`None` and the source is `UNMEASURED` with a `why`. Nothing here ever
guesses, substitutes a default, or reports a zero it did not measure:
an unmeasured resource must read as unmeasured so the caller's budget
can fail closed rather than divide by a fiction.

CLI:

    python tools/af/capacity.py            one JSON probe on stdout
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import broker  # noqa: E402
import manifest as af  # noqa: E402

REPO_ROOT = af.REPO_ROOT

#: The ONLY sanctioned VRAM source. Asserted by the unit suite.
VRAM_SOURCE = "nvidia-smi"

#: What a block says instead of inventing a number.
UNMEASURED = "UNMEASURED"

#: Heavy shared programs whose live count is a capacity fact. Matched by
#: image name against the OS process table, never used to KILL anything
#: (own-resource-only cleanup is the broker's job and stays there).
WATCHED_IMAGES = ("blender.exe", "Unity.exe", "VRChat.exe")

#: Seconds any single external probe may take before it is abandoned.
#: A capacity probe that hangs stalls the whole scheduler loop, and a
#: stalled scheduler looks exactly like an idle one.
PROBE_TIMEOUT = 20

#: Broker statuses under which a lane may still legitimately be running.
#: Anything else (`finished`, `failed`, `cleaned`) is a COMPLETION
#: RECORD, and a completion record outranks a live-looking pid.
#:
#: This matters more than it looks. `broker._pid_alive` matches by pid
#: NUMBER only — it never checks the image name or the creation time —
#: so a recycled pid on a machine that has spawned tens of thousands of
#: processes reads as a live worker. Over-counting live workers makes
#: the scheduler believe it has fewer free slots than it does, and it
#: then idles with safe ready work available. That is precisely the
#: defect this whole lane exists to prevent, arriving through the back
#: door of a measurement rather than through the frontier logic.
LIVE_BROKER_STATUSES = ("preparing", "prepared", "running")


def _utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# CPU
# ---------------------------------------------------------------------------

def cpu() -> dict:
    logical = os.cpu_count()
    return {"logical": logical,
            "source": "os.cpu_count" if logical else UNMEASURED}


# ---------------------------------------------------------------------------
# RAM — GlobalMemoryStatusEx, 64-bit fields
# ---------------------------------------------------------------------------

class _MEMORYSTATUSEX(ctypes.Structure):
    """The Win32 MEMORYSTATUSEX record.

    Every size field is ULONGLONG. The older `GlobalMemoryStatus` used
    32-bit fields and saturated at 4 GB, which is the same defect class
    as `AdapterRAM` and the reason this structure exists at all.
    """

    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def _unmeasured_ram(why: str) -> dict:
    return {"total_mb": None, "free_mb": None, "used_pct": None,
            "source": UNMEASURED, "why": why}


def ram() -> dict:
    """Physical memory, in MB. `GlobalMemoryStatusEx` on Windows."""
    if os.name != "nt":
        try:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
        except (ValueError, OSError, AttributeError) as exc:
            return _unmeasured_ram(f"sysconf unavailable: {exc}")
        return {"total_mb": round(total / 1048576, 1),
                "free_mb": round(avail / 1048576, 1),
                "used_pct": round(100.0 * (total - avail) / total, 1)
                if total else None,
                "source": "sysconf"}
    status = _MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    try:
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    except (AttributeError, OSError) as exc:      # pragma: no cover
        return _unmeasured_ram(f"GlobalMemoryStatusEx unavailable: {exc}")
    if not ok:                                    # pragma: no cover
        return _unmeasured_ram("GlobalMemoryStatusEx returned FALSE")
    return {"total_mb": round(status.ullTotalPhys / 1048576, 1),
            "free_mb": round(status.ullAvailPhys / 1048576, 1),
            "used_pct": float(status.dwMemoryLoad),
            "source": "GlobalMemoryStatusEx"}


# ---------------------------------------------------------------------------
# VRAM — nvidia-smi, or nothing
# ---------------------------------------------------------------------------

def _unmeasured_vram(why: str) -> dict:
    return {"total_mib": None, "free_mib": None, "used_mib": None,
            "gpu": None, "source": UNMEASURED, "why": why}


def vram(run=subprocess.run) -> dict:
    """GPU memory, in MiB, from `nvidia-smi`.

    `run` is injectable so the unit suite can prove WHICH executable
    this asks, rather than trusting the docstring for it.
    """
    argv = [VRAM_SOURCE,
            "--query-gpu=memory.total,memory.free,memory.used,name",
            "--format=csv,noheader,nounits"]
    try:
        proc = run(argv, capture_output=True, text=True,
                   timeout=PROBE_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as exc:
        return _unmeasured_vram(f"{VRAM_SOURCE} did not run: {exc}")
    if getattr(proc, "returncode", 1) != 0:
        return _unmeasured_vram(
            f"{VRAM_SOURCE} exited {getattr(proc, 'returncode', None)}: "
            f"{(getattr(proc, 'stderr', '') or '').strip()[:200]}")
    line = (getattr(proc, "stdout", "") or "").strip().splitlines()
    if not line:
        return _unmeasured_vram(f"{VRAM_SOURCE} printed nothing")
    parts = [p.strip() for p in line[0].split(",")]
    if len(parts) < 4:
        return _unmeasured_vram(f"unreadable {VRAM_SOURCE} row: {line[0]!r}")
    try:
        total, free, used = (int(float(parts[0])), int(float(parts[1])),
                             int(float(parts[2])))
    except ValueError:
        return _unmeasured_vram(f"non-numeric {VRAM_SOURCE} row: {line[0]!r}")
    return {"total_mib": total, "free_mib": free, "used_mib": used,
            "gpu": parts[3], "source": VRAM_SOURCE,
            "gpus": len(line)}


# ---------------------------------------------------------------------------
# Heavy shared programs
# ---------------------------------------------------------------------------

def processes(run=subprocess.run) -> dict:
    """How many blender / Unity / VRChat processes are alive right now."""
    counts = {name.split(".")[0].lower(): 0 for name in WATCHED_IMAGES}
    if os.name != "nt":
        return {**counts, "source": UNMEASURED,
                "why": "the process table is read with tasklist (Windows)"}
    try:
        proc = run(["tasklist", "/NH", "/FO", "CSV"], capture_output=True,
                   text=True, timeout=PROBE_TIMEOUT)
    except (OSError, subprocess.SubprocessError) as exc:
        return {**counts, "source": UNMEASURED, "why": f"tasklist: {exc}"}
    if getattr(proc, "returncode", 1) != 0:
        return {**counts, "source": UNMEASURED,
                "why": f"tasklist exited {getattr(proc, 'returncode', None)}"}
    table = (getattr(proc, "stdout", "") or "").lower()
    for image in WATCHED_IMAGES:
        key = image.split(".")[0].lower()
        counts[key] = sum(1 for row in table.splitlines()
                          if row.startswith(f'"{image.lower()}"'))
    return {**counts, "source": "tasklist"}


# ---------------------------------------------------------------------------
# Live workers — the broker is the authority, not this module
# ---------------------------------------------------------------------------

def live_workers(repo_root: Path = REPO_ROOT) -> dict:
    """Lanes that are alive, from broker state plus per-task markers.

    `broker._task_files` and `broker._pid_alive` are deliberately reused
    rather than re-implemented: a second scanner that disagreed with the
    broker about which lanes exist would be a second source of truth,
    and the broker is the one the whole fabric already trusts.
    """
    by_status: dict[str, int] = {}
    rows: list[dict] = []
    try:
        states = broker.status(repo_root)
    except (OSError, ValueError, broker.BrokerError) as exc:
        return {"live": None, "tasks": [], "by_status": {},
                "source": UNMEASURED, "why": f"broker state unreadable: {exc}"}
    state_by_id = {r["task_id"]: r for r in states}
    for row in states:
        by_status[str(row["status"])] = by_status.get(str(row["status"]), 0) + 1

    seen: set[str] = set()
    for marker_path in broker._task_files("task.marker.json", repo_root):
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        task_id = marker.get("task_id")
        if task_id in seen:
            continue
        seen.add(task_id)
        pid = int(marker.get("pid") or 0)
        status = (state_by_id.get(task_id) or {}).get("status")
        pid_alive = broker._pid_alive(pid)
        # A lane with a marker but NO broker state is counted on the pid
        # alone and flagged, rather than quietly dropped: an unknown
        # lane holding resources is worse than a known one.
        completed = status is not None and status not in LIVE_BROKER_STATUSES
        rows.append({
            "task_id": task_id,
            "pid": pid,
            "pid_alive": pid_alive,
            "broker_status": status,
            "live": bool(pid_alive and not completed),
            "why_not_live": ("broker recorded this lane "
                             f"{status!r}; a completion record outranks a "
                             "live-looking pid, which may be recycled"
                             if pid_alive and completed else None),
            "worktree_path": marker.get("worktree_path"),
        })
    rows.sort(key=lambda r: str(r["task_id"]))
    return {"live": sum(1 for r in rows if r["live"]),
            "pids_alive": sum(1 for r in rows if r["pid_alive"]),
            "tasks": rows, "by_status": by_status,
            "source": "broker task states + task markers"}


# ---------------------------------------------------------------------------
# One probe
# ---------------------------------------------------------------------------

def probe(repo_root: Path = REPO_ROOT, run=subprocess.run) -> dict:
    """Everything above, once, with a timestamp. Measurement only."""
    return {
        "utc": _utc(),
        "cpu": cpu(),
        "ram": ram(),
        "vram": vram(run),
        "processes": processes(run),
        "workers": live_workers(repo_root),
    }


# ---------------------------------------------------------------------------
# Resource pressure backs off; it never stops the mission
# ---------------------------------------------------------------------------

#: Outcomes of `back_off_until_admitted`. Neither one is a question for Gary.
ADMITTED = "ADMITTED"
RESOURCE_BLOCKED = "RESOURCE_BLOCKED"

#: The bound on how long one back-off may wait between measurements. A
#: back-off without a bound is a stop that has not admitted it yet.
MAX_BACKOFF_DELAY_S = 1800.0
MAX_BACKOFF_ATTEMPTS = 50


def free_gib() -> float | None:
    """Free physical memory in GiB, or None when `ram()` is UNMEASURED."""
    block = ram()
    free = block.get("free_mb")
    return None if free is None else round(float(free) / 1024.0, 3)


def back_off_until_admitted(*, floor_gib, need_gib=0.0, measure=free_gib,
                            release=None, max_attempts=6, base_delay_s=30.0,
                            max_delay_s=600.0, sleep=time.sleep) -> dict:
    """Release, re-measure against a DECLARED floor, back off, retry.

    Lesson seq 34 (dbe7ba2d, GARY CORRECTION): the Lead stopped the wrist
    mission on host memory pressure and asked Gary to say "run it".
    RESOURCE_BLOCKED never interrupts Gary. On pressure: release owned
    resources (`release`, called once, before the first re-measurement),
    re-measure capacity against `floor_gib`, back off with a bounded
    exponential delay, and retry automatically. An UNMEASURED reading
    (None) admits nothing -- not knowing is not plenty -- and is retried
    like any other shortfall.

    Returns a record whose outcome is ADMITTED or RESOURCE_BLOCKED and
    which ALWAYS carries `interrupts_gary: False` and `stops_mission:
    False`: exhausting the bound is a status the caller re-enters later,
    and only a non-resource blocker stops a mission. Measurement and
    sleeping are injected so the policy is testable without a machine.
    """
    for name, value in (("floor_gib", floor_gib), ("need_gib", need_gib),
                        ("base_delay_s", base_delay_s),
                        ("max_delay_s", max_delay_s)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not 0 <= value < float("inf")):
            raise ValueError(f"{name} must be a finite number >= 0, "
                             f"not {value!r}: the floor is DECLARED")
    if max_delay_s > MAX_BACKOFF_DELAY_S:
        raise ValueError(f"max_delay_s {max_delay_s} exceeds the "
                         f"{MAX_BACKOFF_DELAY_S} s bound")
    if (isinstance(max_attempts, bool) or not isinstance(max_attempts, int)
            or not 1 <= max_attempts <= MAX_BACKOFF_ATTEMPTS):
        raise ValueError(f"max_attempts must be 1..{MAX_BACKOFF_ATTEMPTS}")
    readings, delays, released = [], [], False
    for attempt in range(1, max_attempts + 1):
        value = measure()
        spare = None if value is None else float(value) - float(floor_gib)
        readings.append({"attempt": attempt, "free_gib": value,
                         "spare_over_floor_gib": spare})
        if spare is not None and spare >= float(need_gib) and spare > 0:
            return {"outcome": ADMITTED, "attempts": attempt,
                    "readings": readings, "delays_s": delays,
                    "released": released, "floor_gib": floor_gib,
                    "interrupts_gary": False, "stops_mission": False}
        if attempt == max_attempts:
            break
        if release is not None and not released:
            release()
            released = True
        delay = min(float(max_delay_s),
                    float(base_delay_s) * (2 ** (attempt - 1)))
        delays.append(delay)
        sleep(delay)
    return {"outcome": RESOURCE_BLOCKED, "attempts": max_attempts,
            "readings": readings, "delays_s": delays, "released": released,
            "floor_gib": floor_gib, "interrupts_gary": False,
            "stops_mission": False,
            "next_action": "re-enter the back-off; no human decision is owed"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="af-capacity")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    print(json.dumps(probe(args.repo_root), indent=2, sort_keys=True,
                     default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
