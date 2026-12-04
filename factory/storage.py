"""Shared space accounting for factory jobs (Gary, 2026-11-06, after C: reached zero free bytes).

Not a second storage controller: the existing checks keep their callers (tools/phase/ship_finish_chain.capacity_preflight, tools/retain, the manifest writers and the
person-run reclaim scripts).  This module gives them ONE measurement and ONE budget so that

  * concurrent factory jobs RESERVE their estimated peak (a free-space reading alone lets two jobs both pass against the same space);
  * external writers the factory does not control are part of the budget (contracts/pipeline/storage-budget.json): VRChat's download cache (documented allowance,
    plus an assumed overshoot), the Windows page file and other observed application data.  The 20 GB floor is a FACTORY floor: it does not protect against them, and
    a status of EXPOSED says so;
  * low space and growth are seen early (a small bounded observation history under <builds>/_locks/storage) and reported by `status`, which the operations bridge
    serves to Studio;
  * retention is project-aware and stays inside the existing guards: `retention_plan` only WRITES a manifest for the existing person-run script, and
    `verify_reclaim` measures what a reclaim actually removed (an interrupted cleanup is reported with what is left; the scripts skip what is already gone).

Nothing here deletes a build artifact.  The only files it removes are its own reservation records."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

SCHEMA = "af-storage-status/1"
BUDGET = "contracts/pipeline/storage-budget.json"
GB = 2 ** 30
DEFAULT_BUDGET = {"schema": "af-storage-budget/1", "volume": "C:/", "floor_gb": 20.0, "critical_gb": 5.0, "external": []}
OBS_KEEP, OBS_TRIM_AT = 400, 480


class StorageRefused(RuntimeError):
    """A launch or reservation the budget does not allow.  A capacity stop, never a reason to restart a repair."""


def budget(repo) -> dict:
    p = Path(repo) / BUDGET
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        doc = {}
    return {**DEFAULT_BUDGET, **(doc if isinstance(doc, dict) else {})}


def root(repo) -> Path:
    from factory.supervisor import lease
    return Path(lease.builds_root(repo)) / "_locks" / "storage"


def _expand(path: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(path)))


def size_of(path) -> int | None:
    """Bytes of a file or a tree; None when it cannot be read.  A file is read from its directory entry, so a locked system file (pagefile.sys) is measurable."""
    p = Path(path)
    try:
        if p.is_dir():
            total = 0
            for dp, _dn, fn in os.walk(p):
                with os.scandir(dp) as it:
                    for e in it:
                        if e.is_file(follow_symlinks=False):
                            try:
                                total += e.stat(follow_symlinks=False).st_size
                            except OSError:
                                pass
            return total
        with os.scandir(p.parent) as it:
            for e in it:
                if e.name.lower() == p.name.lower():
                    return e.stat(follow_symlinks=False).st_size
    except OSError:
        return None
    return None


def _running(names) -> set:
    """Lower-cased image names (without .exe) of running processes among `names`; an unreadable process list answers every name (an unknown writer counts as active)."""
    names = {str(n).lower() for n in names if n}
    if not names:
        return set()
    try:
        import subprocess
        out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=30).stdout.lower()
    except Exception:  # noqa: BLE001
        return set(names)
    return {n for n in names if ('"%s.exe"' % n) in out}


def _alive(pid, started) -> bool:
    """Is the process that wrote a reservation still the same live process?  pid AND creation time (a reused pid is not the owner)."""
    now = _proc_started(pid)
    if now is None:
        return False
    return started is None or abs(now - float(started)) < 2.0


def _proc_started(pid):
    if os.name != "nt":
        try:
            os.kill(int(pid), 0)
            return 0.0
        except OSError:
            return None
    import ctypes
    from ctypes import wintypes
    k = ctypes.windll.kernel32
    k.OpenProcess.restype = wintypes.HANDLE
    h = k.OpenProcess(0x1000, False, int(pid))                    # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return None
    try:
        c, e, kk, u = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
        code = wintypes.DWORD()
        if not k.GetProcessTimes(h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(kk), ctypes.byref(u)):
            return None
        if k.GetExitCodeProcess(h, ctypes.byref(code)) and code.value != 259:      # 259 = STILL_ACTIVE
            return None
        return ((c.dwHighDateTime << 32) | c.dwLowDateTime) / 1e7 - 11644473600.0
    finally:
        k.CloseHandle(h)


def commit_state(*, perf=None, processes=None, top=3):
    """COMMITTED memory, which is not physical RAM: what Windows has promised to processes and must be able to back with RAM plus the page file.  A process can
    commit tens of GB while holding almost none of it in RAM (2026-11-24: one browser renderer, 26.4 GB committed, 0.2 GB resident); available RAM does not show
    that, and the system-managed page file GROWS ON DISK to cover it.  {committed_gb, limit_gb, percent, top: [{name, pid, private_gb, resident_gb}]}, or None when
    the system figure cannot be read.  `top` is empty when the process list cannot be read: no process is named from a guess."""
    if perf is None:
        perf = _perf_commit()
    if not perf or not perf.get("limit"):
        return None
    if processes is None:
        processes = _process_commit()
    rows = sorted((r for r in processes or [] if r.get("private")), key=lambda r: -int(r["private"]))[:top]
    return {"committed_gb": round(perf["committed"] / GB, 2), "limit_gb": round(perf["limit"] / GB, 2), "percent": round(100.0 * perf["committed"] / perf["limit"], 1),
            "top": [{"name": str(r.get("name")), "pid": int(r.get("pid") or 0), "private_gb": round(int(r["private"]) / GB, 2), "resident_gb": round(int(r.get("resident") or 0) / GB, 2)} for r in rows]}


def _perf_commit():
    if os.name != "nt":
        return None
    try:
        import ctypes

        class PERF(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in ("CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable", "SystemCache", "KernelTotal",
                                                                                 "KernelPaged", "KernelNonpaged", "PageSize")] + [(n, ctypes.c_ulong) for n in ("HandleCount", "ProcessCount", "ThreadCount")]
        st = PERF()
        st.cb = ctypes.sizeof(st)
        if not ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(st), st.cb):
            return None
        return {"committed": int(st.CommitTotal) * int(st.PageSize), "limit": int(st.CommitLimit) * int(st.PageSize)}
    except Exception:  # noqa: BLE001 - an unreadable figure is None, never a guess
        return None


def _process_commit():
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                              "Get-CimInstance Win32_Process | Sort-Object PrivatePageCount -Descending | Select-Object -First 8 | ForEach-Object { [pscustomobject]@{pid=$_.ProcessId;name=$_.Name;private=$_.PrivatePageCount;resident=$_.WorkingSetSize} } | ConvertTo-Json -Compress"],
                             capture_output=True, text=True, timeout=60).stdout
        rows = json.loads(out)
        return rows if isinstance(rows, list) else [rows]
    except Exception:  # noqa: BLE001
        return []


def commit_note(measured, grown=None) -> str:
    """PURE.  One sentence that separates page-file growth from factory output, or "" when there is nothing to say.  Said when the tracked page file grew by 1 GB
    or more in the growth window, or committed memory is at 80% of its limit or more.  It names the largest committer only as a measurement, not as a verdict."""
    c = (measured or {}).get("commit")
    pf = (((measured or {}).get("items") or {}).get("windows_pagefile") or {}).get("bytes")
    grew = float(((grown or {}).get("grew") or {}).get("windows_pagefile") or 0.0)
    if not c or (grew < 1.0 and float(c.get("percent") or 0) < 80.0):
        return ""
    out = "committed memory is %.1f of %.1f GB (%.0f%%)" % (c["committed_gb"], c["limit_gb"], c["percent"])
    if pf is not None:
        out += "; the page file holds %.1f GB of this disk%s" % (pf / GB, (" and grew %.1f GB in the observed window" % grew) if grew >= 1.0 else "")
    if c.get("top"):
        t = c["top"][0]
        out += "; largest committer: %s pid %d, %.1f GB committed with %.1f GB in RAM" % (t["name"], t["pid"], t["private_gb"], t["resident_gb"])
    return out + ". That space is taken by committed memory, not by factory files: removing factory output does not return it, and available RAM does not show it"


def measure(repo, bud=None, *, free_bytes=None, sizes=None, running=None, commit=None) -> dict:
    """The live numbers: free bytes of the budget's volume and, per declared external writer, its size and whether its process runs.  Every reading can be injected.
    `commit` (commit_state) is read live only when nothing else is injected, so an injected measurement stays exactly what the caller gave."""
    bud = bud or budget(repo)
    if commit is None and free_bytes is None and sizes is None:
        commit = commit_state()
    if free_bytes is None:
        free_bytes = shutil.disk_usage(bud.get("volume") or "C:/").free
    ext = bud.get("external") or []
    if running is None:
        running = _running(e.get("process") for e in ext)
    items = {}
    for e in ext:
        b = (sizes or {}).get(e["id"]) if sizes is not None else size_of(_expand(e["path"]))
        items[e["id"]] = {"bytes": b, "running": bool(e.get("process")) and str(e.get("process")).lower() in {str(r).lower() for r in running}}
    out = {"free_bytes": int(free_bytes), "items": items}
    if commit:
        out["commit"] = commit
    return out


def exposure(bud, items) -> dict:
    """Per external writer, how much more it may still write: (allowance + overshoot - current size) for a capped cache, plus its declared growth margin.
    {id: {gb, active, basis}}; an unreadable size is treated as empty (the whole allowance is still to come)."""
    out = {}
    for e in bud.get("external") or []:
        it = items.get(e["id"]) or {}
        size_gb = (it.get("bytes") or 0) / GB
        gb, basis = float(e.get("growth_margin_gb") or 0.0), []
        if e.get("allowance_gb") is not None:
            cap = float(e["allowance_gb"]) + float(e.get("overshoot_gb") or 0.0)
            gb += max(0.0, cap - size_gb)
            basis.append("allowance %.0f GB + overshoot %.0f GB, %.1f GB used" % (float(e["allowance_gb"]), float(e.get("overshoot_gb") or 0.0), size_gb))
        if e.get("growth_margin_gb"):
            basis.append("growth margin %.0f GB (observed, not a bound)" % float(e["growth_margin_gb"]))
        out[e["id"]] = {"gb": round(gb, 2), "active": bool(it.get("running")), "basis": "; ".join(basis) or "tracked only: no bound is known", "size_gb": round(size_gb, 2)}
    return out


def assess(free_gb, need_gb, bud, items, reserved_gb=0.0) -> dict:
    """PURE.  May a job that needs `need_gb` at its peak start?  {ok, level, why, numbers}.

    Refuses when   free - reserved < floor + need                                   (the factory's own floor, counting what other live jobs reserved)
    and when       free - reserved - (what ACTIVE external writers may still write) < critical + need   (VRChat is running and can fill the disk under the job).
    The level is CRITICAL below the critical line, LOW below the floor, EXPOSED when the external writers' full remaining allowance would take the disk under
    the floor even though it is above it now, OK otherwise.  EXPOSED does not refuse a job while those writers are idle; it is the early warning."""
    floor, crit = float(bud.get("floor_gb", 20.0)), float(bud.get("critical_gb", 5.0))
    exp = exposure(bud, items)
    active = sum(v["gb"] for v in exp.values() if v["active"])
    total = sum(v["gb"] for v in exp.values())
    usable = free_gb - reserved_gb
    names = ", ".join(sorted(k for k, v in exp.items() if v["active"] and v["gb"] > 0))
    level = "CRITICAL" if free_gb < crit else "LOW" if free_gb < floor else "EXPOSED" if usable - total < floor else "OK"
    numbers = {"free_gb": round(free_gb, 2), "reserved_by_other_jobs_gb": round(reserved_gb, 2), "need_gb": round(need_gb, 2), "floor_gb": floor, "critical_gb": crit,
               "external_active_gb": round(active, 2), "external_total_gb": round(total, 2), "external": exp}
    if usable < floor + need_gb:
        return {"ok": False, "level": level, "numbers": numbers,
                "why": "disk %.1f GB free%s < floor %.0f + estimated run peak %.1f GB: reclaim through the retention manifest before launching"
                       % (free_gb, (" minus %.1f GB reserved by other running jobs" % reserved_gb) if reserved_gb else "", floor, need_gb)}
    if active > 0 and usable - active < crit + need_gb:
        return {"ok": False, "level": level, "numbers": numbers,
                "why": "%s is running and may still write %.1f GB; with %.1f GB free that leaves less than the critical %.0f GB + %.1f GB this job needs. "
                       "Close it (or lower its cache limit) before launching: the factory floor does not protect against external writers" % (names, active, free_gb, crit, need_gb)}
    why = "disk %.1f GB free (floor %.0f + %.1f needed%s)" % (free_gb, floor, need_gb, (", %.1f reserved by other jobs" % reserved_gb) if reserved_gb else "")
    if level == "EXPOSED":
        why += "; EXPOSED: external writers may still take %.1f GB (%s), which would put the disk under the floor" % (total, ", ".join("%s %.0f" % (k, v["gb"]) for k, v in sorted(exp.items()) if v["gb"] > 0))
    return {"ok": True, "level": level, "why": why, "numbers": numbers}


# ---------------------------------------------------------------- reservations
@contextlib.contextmanager
def _locked(d: Path, timeout=20.0):
    d.mkdir(parents=True, exist_ok=True)
    lock = d / ".lock"
    t0 = time.time()
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except (FileExistsError, PermissionError):               # PermissionError: Windows answers this while another holder is deleting the lock file; it is the same 'busy'
            try:
                if time.time() - lock.stat().st_mtime > 30.0:      # a holder that died inside the critical section
                    lock.unlink()
                    continue
            except OSError:
                pass
            if time.time() - t0 > timeout:
                raise StorageRefused("the storage reservation lock is held; nothing was reserved")
            time.sleep(0.05)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            lock.unlink()


LIFE_HOLD_S = 6 * 3600.0                                              # how long a lifecycle keeps its space between phases with no live holder (bounded: a job that died does not hold space for ever)
LIFE_SAMPLE_S = 5.0


def _is_live(r, alive, now=None) -> bool:
    """A plain reservation lives with its process.  A LIFECYCLE reservation (one job across several phases and processes) lives while any phase holder lives, and
    otherwise until its bounded hold expires: the gap between the Blender writer ending and the Unity import starting keeps its space."""
    if r.get("kind") == "lifecycle":
        if any(alive(h.get("pid"), h.get("pid_started")) for h in r.get("holders") or []):
            return True
        return float(time.time() if now is None else now) < float(r.get("hold_until") or 0.0)
    return alive(r.get("pid"), r.get("pid_started"))


def reservations(repo, *, alive=_alive, now=None) -> dict:
    """{live: [...], stale: [...]} reservation records.  A record whose process is gone is STALE: it reserves nothing (a job that died does not hold space) and is
    reported so its unfinished work can be found; it is removed the next time a reservation is taken.  Lifecycle records: see _is_live."""
    live, stale = [], []
    d = root(repo)
    if d.is_dir():
        for f in sorted(d.glob("res-*.json")):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            r["_file"] = str(f)
            (live if _is_live(r, alive, now) else stale).append(r)
    return {"live": live, "stale": stale}


class Reservation:
    def __init__(self, path, record):
        self.path, self.record = Path(path), record

    def release(self):
        with contextlib.suppress(OSError):
            self.path.unlink()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


def _drop_stale(d, stale):
    """Remove reservation records that reserve nothing any more.  A lifecycle that expired without being closed keeps what it observed: its report is written
    (outcome EXPIRED_UNCLOSED) before the record goes, so an unfinished job's readings are not lost with it."""
    for r in stale:
        f = Path(r["_file"])
        if r.get("kind") == "lifecycle" and r.get("key"):
            seen = [r["before"]["free"]] + [v for ph in r.get("phases") or [] for v in (ph.get("free_start"), ph.get("free_low"), ph.get("free_end")) if v is not None]
            gb = lambda b: None if b is None else round(b / GB, 2)  # noqa: E731
            with contextlib.suppress(OSError, KeyError, TypeError):
                _write(_life_report_file(d, r["key"]), {"schema": "af-storage-lifecycle-report/1", "key": r["key"], "owner": r.get("owner"), "outcome": "EXPIRED_UNCLOSED",
                                                        "reserved_gb": r.get("need_gb"), "before_free_gb": gb(r["before"]["free"]), "lowest_free_gb_observed": gb(min(seen)), "after_free_gb": None,
                                                        "phases": [{"phase": ph.get("phase"), "free_start_gb": gb(ph.get("free_start")), "free_low_gb": gb(ph.get("free_low")), "free_end_gb": gb(ph.get("free_end")),
                                                                    "ended": ph.get("t_end") is not None} for ph in r.get("phases") or []],
                                                        "opened_utc": r.get("created_utc"),
                                                        "note": "this job's reservation expired without a recorded outcome (its process ended and nothing closed it): no 'after' reading exists and none is invented."})
        with contextlib.suppress(OSError):
            f.unlink()


def _life_file(d, key):
    return Path(d) / ("res-life-%s.json" % hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:20])


def _life_report_file(d, key):
    return Path(d) / ("life-%s.report.json" % hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:20])


def _write(f, doc):
    tmp = Path(str(f) + ".tmp.%d" % os.getpid())
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, f)


def _external_gb(m):
    return {k: (None if v.get("bytes") is None else round(v["bytes"] / GB, 2)) for k, v in (m.get("items") or {}).items()}


class Phase(Reservation):
    """One phase of a lifecycle reservation (the Blender writer, the Unity import, ...).  It adds nothing to the reserved total beyond the lifecycle's own amount.
    While it lasts, free space is sampled (`sample`, called by a background thread every LIFE_SAMPLE_S unless sampling is off) so the lowest value seen is an
    OBSERVATION, not an estimate.  Releasing it ends the phase and leaves the lifecycle holding its space, bounded, for the next phase."""

    def __init__(self, repo, path, record, key, name, pid, pid_started, free_start, *, sample_s=LIFE_SAMPLE_S, hold_s=LIFE_HOLD_S, volume="C:/"):
        super().__init__(path, record)
        self.repo, self.key, self.name, self.pid, self.pid_started = repo, key, name, pid, pid_started
        self.low, self.hold_s, self.volume, self._stop, self._thread = int(free_start), float(hold_s), volume, threading.Event(), None
        if sample_s and sample_s > 0:
            self._thread = threading.Thread(target=self._loop, args=(float(sample_s),), daemon=True)
            self._thread.start()

    def _loop(self, every):
        while not self._stop.wait(every):
            self.sample()

    def sample(self, free_bytes=None):
        try:
            free = int(shutil.disk_usage(self.volume).free if free_bytes is None else free_bytes)
        except OSError:
            return self.low
        self.low = min(self.low, free)
        return self.low

    def release(self, measured=None, now=None, next_need_gb=None):
        """End the phase.  `next_need_gb` is what the job's LATER phases still need: the lifecycle's reserved amount becomes exactly that.  What this phase wrote is
        on the disk now and already lowers the free reading, so keeping its share reserved would count the same space twice (once as used, once as promised).
        Without it the amount is unchanged (the caller does not know what comes next)."""
        self._stop.set()
        d = self.path.parent
        try:
            with _locked(d):
                rec = json.loads(self.path.read_text(encoding="utf-8"))
                t = float(time.time() if now is None else now)
                try:
                    free_end = int((measured or {"free_bytes": shutil.disk_usage(self.volume).free})["free_bytes"])
                except OSError:
                    free_end = None
                if free_end is not None:
                    self.low = min(self.low, free_end)
                rec["holders"] = [h for h in rec.get("holders") or [] if not (h.get("pid") == self.pid and h.get("phase") == self.name)]
                for ph in reversed(rec.get("phases") or []):
                    if ph.get("phase") == self.name and ph.get("pid") == self.pid and ph.get("t_end") is None:
                        ph.update(t_end=t, free_end=free_end, free_low=self.low)
                        break
                rec["hold_until"] = t + self.hold_s
                if next_need_gb is not None:
                    rec["need_gb"] = max(0.0, float(next_need_gb))
                _write(self.path, rec)
        except (OSError, ValueError, StorageRefused):
            pass                                                           # the lifecycle was closed or the disk is full: ending a phase never fails the job


def _join(repo, d, life, owner, need_gb, bud, m, rs, pid, pid_started, now, sample_s, hold_s):
    """Add a phase to a live lifecycle record.  The job's reservation keeps OTHER jobs off its space; it does not prove the space is still there (another application
    may have written in the gap).  So the phase's own need is assessed against the disk as it is NOW, counting every other job's reservation and not this job's own.
    The lifecycle's amount then covers at least this phase."""
    others = sum(float(r.get("need_gb") or 0) for r in rs["live"] if r.get("id") != life.get("id"))
    got = assess(m["free_bytes"] / GB, float(need_gb), bud, m["items"], others)
    if not got["ok"]:
        raise StorageRefused("phase %s of job %s needs %.1f GB and the disk no longer has it (its job had %.1f GB reserved): %s" % (owner, life.get("key"), float(need_gb), float(life.get("need_gb") or 0.0), got["why"]))
    life["need_gb"] = max(float(life.get("need_gb") or 0.0), float(need_gb))
    t = float(time.time() if now is None else now)
    life.setdefault("holders", []).append({"pid": pid, "pid_started": pid_started, "phase": str(owner), "t": t})
    life.setdefault("phases", []).append({"phase": str(owner), "pid": pid, "t_start": t, "free_start": int(m["free_bytes"]), "t_end": None, "free_end": None, "free_low": None})
    f = Path(life.pop("_file"))
    _write(f, life)
    return Phase(repo, f, life, life.get("key"), str(owner), pid, pid_started, m["free_bytes"], sample_s=sample_s, hold_s=hold_s, volume=bud.get("volume") or "C:/")


def open_lifecycle(repo, key, owner, need_gb, *, phase, bud=None, measured=None, alive=_alive, pid=None, pid_started=None, now=None, sample_s=LIFE_SAMPLE_S, hold_s=LIFE_HOLD_S) -> Phase:
    """Reserve `need_gb` ONCE for a whole job identified by `key` (its operation id) and start its first phase.  Later phases, in this or another process, join it with
    reserve(..., key=key) and add nothing to the reserved total; between phases the space stays reserved for a bounded time.  `need_gb` is the job's largest phase plus
    what it keeps.  Raises StorageRefused, writing nothing.  Opening a key that is already live joins it (a repeated request is the same job)."""
    bud = bud or budget(repo)
    d = root(repo)
    pid = os.getpid() if pid is None else pid
    pid_started = _proc_started(pid) if pid_started is None else pid_started
    with _locked(d):
        rs = reservations(repo, alive=alive, now=now)
        _drop_stale(d, rs["stale"])
        m = measured or measure(repo, bud)
        life = next((r for r in rs["live"] if r.get("kind") == "lifecycle" and r.get("key") == str(key)), None)
        if life is not None:
            return _join(repo, d, life, phase, need_gb, bud, m, rs, pid, pid_started, now, sample_s, hold_s)
        got = assess(m["free_bytes"] / GB, float(need_gb), bud, m["items"], sum(float(r.get("need_gb") or 0) for r in rs["live"]))
        if not got["ok"]:
            raise StorageRefused(got["why"])
        t = float(time.time() if now is None else now)
        rec = {"schema": "af-storage-reservation/1", "kind": "lifecycle", "id": uuid.uuid4().hex, "key": str(key), "owner": str(owner), "need_gb": float(need_gb),
               "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)), "assessment": got["why"], "hold_until": t + float(hold_s),
               "before": {"t": t, "free": int(m["free_bytes"]), "external_gb": _external_gb(m)},
               "holders": [{"pid": pid, "pid_started": pid_started, "phase": str(phase), "t": t}],
               "phases": [{"phase": str(phase), "pid": pid, "t_start": t, "free_start": int(m["free_bytes"]), "t_end": None, "free_end": None, "free_low": None}]}
        f = _life_file(d, key)
        _write(f, rec)
    observe(repo, m, now=now)
    return Phase(repo, f, rec, str(key), str(phase), pid, pid_started, m["free_bytes"], sample_s=sample_s, hold_s=hold_s, volume=bud.get("volume") or "C:/")


def close_lifecycle(repo, key, outcome, *, bud=None, measured=None, now=None):
    """End a job's lifecycle reservation at its RECORDED outcome and return what was actually observed: free space before, the lowest value seen at a sampling point,
    and after, with each phase.  The record is removed (the space is no longer reserved) and the report is kept beside the reservations.  None when no such
    lifecycle is recorded (already closed: the kept report is returned by lifecycle_report)."""
    bud = bud or budget(repo)
    d = root(repo)
    f = _life_file(d, key)
    with _locked(d):
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        m = measured or measure(repo, bud)
        t = float(time.time() if now is None else now)
        seen = [rec["before"]["free"], int(m["free_bytes"])] + [v for ph in rec.get("phases") or [] for v in (ph.get("free_start"), ph.get("free_low"), ph.get("free_end")) if v is not None]
        gb = lambda b: None if b is None else round(b / GB, 2)  # noqa: E731
        report = {"schema": "af-storage-lifecycle-report/1", "key": rec.get("key"), "owner": rec.get("owner"), "outcome": str(outcome), "reserved_gb": rec.get("need_gb"),
                  "before_free_gb": gb(rec["before"]["free"]), "lowest_free_gb_observed": gb(min(seen)), "after_free_gb": gb(int(m["free_bytes"])),
                  "peak_use_gb_observed": gb(rec["before"]["free"] - min(seen)), "net_change_gb": gb(int(m["free_bytes"]) - rec["before"]["free"]),
                  "phases": [{"phase": ph.get("phase"), "seconds": None if ph.get("t_end") is None else round(ph["t_end"] - ph["t_start"], 1), "free_start_gb": gb(ph.get("free_start")),
                              "free_low_gb": gb(ph.get("free_low")), "free_end_gb": gb(ph.get("free_end")), "ended": ph.get("t_end") is not None} for ph in rec.get("phases") or []],
                  "external_before_gb": rec["before"].get("external_gb"), "external_after_gb": _external_gb(m), "opened_utc": rec.get("created_utc"),
                  "closed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)),
                  "note": "observed values only: the lowest value is the lowest seen at a sampling point (phase start and end, and every %.0f s during a phase), not a bound. "
                          "Free space also moves with other applications (VRChat's cache, the page file, anything else on the volume); that growth is UNCERTAIN and is not "
                          "bounded by this reservation, so a change here is not attributed to the job alone." % LIFE_SAMPLE_S}
        with contextlib.suppress(OSError):
            _write(_life_report_file(d, key), report)
        with contextlib.suppress(OSError):
            f.unlink()
    if measured is None:
        swept = _auto_sweep(repo, "after job %s (%s)" % (rec.get("owner"), outcome))
        if swept is not None:
            report["cache_sweep"] = {k: swept.get(k) for k in ("state", "deleted_files", "deleted_gb", "receipt", "why")}
            if swept.get("deleted_files"):
                m = measure(repo, bud)
                report["after_sweep_free_gb"] = gb(int(m["free_bytes"]))
            with contextlib.suppress(OSError):
                _write(_life_report_file(d, key), report)
    observe(repo, m, now=now)
    return report


def _auto_sweep(repo, reason):
    """The automatic cache sweep at a lifecycle point.  Never raises and never admits anything: None when it could not run at all."""
    try:
        from factory import storage_sweep as SW
        return SW.sweep(repo, reason=reason)
    except Exception as exc:  # noqa: BLE001 - a sweep that cannot run changes nothing; the budget decides on the disk as it is
        out = {"state": "FAILED", "why": "%s: %s" % (type(exc).__name__, str(exc)[:160]), "deleted_files": None}     # None: unknown, not zero
        try:
            from factory import storage_sweep as SW
            last = SW.last_receipt(repo)
            if last and last.get("state") == "INCOMPLETE":           # the sweep died after it started deleting: its manifest says what is gone
                out.update({"deleted_files": last.get("gone_files"), "deleted_gb": last.get("gone_gb"), "receipt": last.get("receipt")})
        except Exception:  # noqa: BLE001
            pass
        return out


def lifecycle_report(repo, key):
    """The kept report of a closed lifecycle, or the live record of an open one ({"open": True, ...}); None when neither exists."""
    d = root(repo)
    for f, live in ((_life_file(d, key), True), (_life_report_file(d, key), False)):
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        return {"open": True, **doc} if live else doc
    return None


def reserve(repo, owner, need_gb, *, bud=None, measured=None, alive=_alive, pid=None, pid_started=None, key=None, now=None, sample_s=LIFE_SAMPLE_S, hold_s=LIFE_HOLD_S) -> Reservation:
    """Reserve `need_gb` for a job, or raise StorageRefused with the budget's reason.  Check and record happen under one lock, so two jobs cannot both pass
    against the same free space.  Release it when the job ends (context manager); a job that dies leaves a stale record that reserves nothing.
    With `key` naming a LIVE lifecycle reservation (open_lifecycle), this is a PHASE of that job: it joins the lifecycle and is not counted a second time."""
    bud = bud or budget(repo)
    d = root(repo)
    with _locked(d):
        rs = reservations(repo, alive=alive, now=now)
        _drop_stale(d, rs["stale"])
        m = measured or measure(repo, bud)
        life = next((r for r in rs["live"] if key and r.get("kind") == "lifecycle" and r.get("key") == str(key)), None)
        if life is not None:
            pid = os.getpid() if pid is None else pid
            return _join(repo, d, life, owner, need_gb, bud, m, rs, pid, _proc_started(pid) if pid_started is None else pid_started, now, sample_s, hold_s)
        got = assess(m["free_bytes"] / GB, float(need_gb), bud, m["items"], sum(float(r.get("need_gb") or 0) for r in rs["live"]))
        if not got["ok"] and measured is None:
            # 2026-11-23: before refusing, cool the caches the cold-cache policy allows (factory/storage_sweep.py), then MEASURE AGAIN.  The same budget decides: a
            # sweep that frees too little still ends in the refusal below, which then names what the sweep did.
            swept = _auto_sweep(repo, "reserve refused for %s: %s" % (owner, got["why"]))
            if swept and swept.get("state") != "DISABLED":      # anything but a sweep that never started: measure, do not infer
                m = measure(repo, bud)
                got = assess(m["free_bytes"] / GB, float(need_gb), bud, m["items"], sum(float(r.get("need_gb") or 0) for r in rs["live"]))
            if not got["ok"] and swept is not None:
                got = {**got, "why": "%s (cache sweep: %s, %s files removed)" % (got["why"], swept.get("state"), swept.get("deleted_files", 0))}
        if not got["ok"]:
            # 2026-11-24: a refusal used to leave no observation (sampling happened only around jobs that started), so the page file grew 19 GB between two samples
            # with nothing recorded.  The refusal is observed, and it says when the lost space is committed memory rather than files.
            observe(repo, m, now=now)
            note = commit_note(m, growth(history(repo), floor_gb=float(bud.get("floor_gb", 20.0))))
            raise StorageRefused(got["why"] + ((" [%s]" % note) if note else ""))
        pid = os.getpid() if pid is None else pid
        rec = {"schema": "af-storage-reservation/1", "id": uuid.uuid4().hex, "owner": str(owner), "need_gb": float(need_gb), "pid": pid,
               "pid_started": _proc_started(pid) if pid_started is None else pid_started, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "assessment": got["why"]}
        f = d / ("res-%s.json" % rec["id"])
        f.write_text(json.dumps(rec, indent=1), encoding="utf-8", newline="\n")
    return Reservation(f, rec)


def preflight(repo, need_gb, *, bud=None, measured=None, alive=_alive, key=None, now=None) -> dict:
    """assess() on the live machine, counting other jobs' live reservations.  Reserves nothing.  With `key` naming this job's live lifecycle reservation, only what
    the phase needs beyond the amount already reserved for the job is asked for (the job's own reservation is not held against it)."""
    bud = bud or budget(repo)
    m = measured or measure(repo, bud)
    rs = reservations(repo, alive=alive, now=now)
    mine = os.getpid()
    life = next((r for r in rs["live"] if key and r.get("kind") == "lifecycle" and r.get("key") == str(key)), None)
    # the phase's whole need against the disk as it is now; its own job's reservation is not held against it, every other job's is
    return assess(m["free_bytes"] / GB, float(need_gb), bud, m["items"],
                  sum(float(r.get("need_gb") or 0) for r in rs["live"] if (r.get("kind") == "lifecycle" and (life is None or r.get("id") != life.get("id"))) or (r.get("kind") != "lifecycle" and r.get("pid") != mine)))


# ---------------------------------------------------------------- memory: what a Unity job measurably needs, and what is available now
DEFAULT_MEMORY = {"unity_peak_margin": 0.25, "stack_growth_fraction": 0.25, "reserve_gb": 2.0}
CALIBRATION_ENV = "AF_UNITY_MEMORY_CALIBRATION"


def available_ram_gb():
    """Available physical memory from the operating system, or None when it cannot be read (unknown is never 'enough')."""
    if os.name != "nt":
        return None
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    try:
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
    except OSError:
        return None
    return st.ullAvailPhys / GB


def tree_working_set_bytes(pid):
    """Current working set of a process and all its descendants (a Unity Editor spawns import workers and shader compilers), or None when it cannot be read."""
    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_char * 260)]

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    k = ctypes.windll.kernel32
    k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k.OpenProcess.restype = wintypes.HANDLE
    snap = k.CreateToolhelp32Snapshot(0x2, 0)
    if not snap or snap == wintypes.HANDLE(-1).value:
        return None
    children = {}
    try:
        e = PROCESSENTRY32()
        e.dwSize = ctypes.sizeof(PROCESSENTRY32)
        ok = k.Process32First(snap, ctypes.byref(e))
        while ok:
            children.setdefault(e.th32ParentProcessID, []).append(e.th32ProcessID)
            ok = k.Process32Next(snap, ctypes.byref(e))
    finally:
        k.CloseHandle(snap)
    total, stack, seen = 0, [int(pid)], set()
    read_any = False
    while stack:
        q = stack.pop()
        if q in seen:
            continue
        seen.add(q)
        stack += children.get(q, [])
        h = k.OpenProcess(0x1000, False, q)
        if not h:
            continue
        try:
            m = PMC()
            m.cb = ctypes.sizeof(PMC)
            if k.K32GetProcessMemoryInfo(h, ctypes.byref(m), m.cb):
                total += m.WorkingSetSize
                read_any = True
        finally:
            k.CloseHandle(h)
    return total if read_any else None


def _memory_history_path(repo):
    return root(repo) / "unity-memory.jsonl"


def record_unity_peak(repo, method, batch, peak_bytes, *, project=None, now=None):
    """Append one measured process-tree peak.  Best effort: a full disk must not fail the job that was measured."""
    row = {"t": float(time.time() if now is None else now), "method": str(method), "batch": bool(batch), "peak_gb": round(int(peak_bytes) / GB, 3), "project": str(project) if project else None}
    try:
        f = _memory_history_path(repo)
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        pass
    return row


def unity_memory_history(repo):
    out = []
    try:
        for line in _memory_history_path(repo).read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return out


def unity_peak_gb(repo, method, batch):
    """(peak GB, basis): the highest measured peak of this method in this mode; else the highest of any method in this mode; else (None, why).  Only measurements count."""
    rows = [r for r in unity_memory_history(repo) if bool(r.get("batch")) == bool(batch) and isinstance(r.get("peak_gb"), (int, float))][-200:]
    same = [r["peak_gb"] for r in rows if r.get("method") == method]
    if same:
        return max(same), "%d measured run(s) of %s" % (len(same), method)
    if rows:
        return max(r["peak_gb"] for r in rows), "%s never measured: the highest of %d measured %s run(s) of other methods" % (method, len(rows), "batch" if batch else "windowed")
    return None, "no %s Unity run has been measured" % ("batch" if batch else "windowed")


def studio_stack(command_lines=None):
    """{gb, processes[]} of the running Studio stack (bridge, Studio server, its automated browser), read from the process list; None when the list cannot be read.
    `command_lines`: injected [{pid, name, ws, cmd}]."""
    rows = command_lines
    if rows is None:
        import subprocess
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^(python|node|chrome|msedge)' } | ForEach-Object { [pscustomobject]@{pid=$_.ProcessId;name=$_.Name;ws=$_.WorkingSetSize;cmd=$_.CommandLine} } | ConvertTo-Json -Compress"],
                                 capture_output=True, text=True, timeout=60)
            if out.returncode != 0:
                return None
            doc = json.loads(out.stdout) if out.stdout.strip() else []
            rows = doc if isinstance(doc, list) else [doc]
        except Exception:  # noqa: BLE001 - unknown, never 'nothing is running'
            return None
    picked = []
    for r in rows:
        cmd = str(r.get("cmd") or "").lower().replace(chr(92), "/")
        if "factory.ops.service" in cmd or "apps/studio" in cmd or "avatar-studio-frontend" in cmd or ("playwright" in cmd and str(r.get("name") or "").lower().startswith(("chrome", "msedge"))):
            picked.append({"pid": r.get("pid"), "name": r.get("name"), "gb": round(float(r.get("ws") or 0) / GB, 3)})
    return {"gb": round(sum(x["gb"] for x in picked), 3), "processes": picked}


def ram_admission(repo, method, batch, *, available=None, stack=None, bud=None, calibrating=None, commit=None) -> dict:
    """May this Unity job start, on memory?  {ok, why, numbers}.  Available RAM must cover: the job's highest measured peak plus a margin, the growth of the running Studio stack (what it
    uses now is already out of the available figure; it can grow), and a reserve.  An unknown reading refuses.  A job with no measurement in its mode refuses too, unless this run
    IS the calibration (AF_UNITY_MEMORY_CALIBRATION=1), which then has to clear the reserve alone.  A pass is admission, not a promise that the job will complete."""
    mem = {**DEFAULT_MEMORY, **((bud or budget(repo)).get("memory") or {})}
    avail = available_ram_gb() if available is None else available
    st = studio_stack() if stack is None else stack
    if avail is None:
        return {"ok": False, "why": "available RAM cannot be read: an unknown reading is not enough memory; nothing was started", "numbers": {}}
    if st is None:
        return {"ok": False, "why": "the process list cannot be read, so the running Studio stack is unknown; nothing was started", "numbers": {"available_gb": round(avail, 2)}}
    peak, basis = unity_peak_gb(repo, method, batch)
    calib = (os.environ.get(CALIBRATION_ENV) == "1") if calibrating is None else calibrating
    numbers = {"available_gb": round(avail, 2), "unity_peak_gb": peak, "basis": basis, "studio_stack_gb": st["gb"], "studio_processes": st["processes"], "reserve_gb": mem["reserve_gb"]}
    if peak is None and not calib:
        return {"ok": False, "why": "%s, so what %s needs is unknown; run the calibration first (%s=1). Nothing was started" % (basis, method, CALIBRATION_ENV), "numbers": numbers}
    required = (peak or 0.0) * (1.0 + float(mem["unity_peak_margin"])) + st["gb"] * float(mem["stack_growth_fraction"]) + float(mem["reserve_gb"])
    numbers["required_gb"] = round(required, 2)
    if avail < required:
        c = commit_state() if (available is None and commit is None) else commit
        tail = ""
        if c:
            numbers["commit"] = c
        if c and c.get("top"):
            t = c["top"][0]
            tail = (" Committed memory %.1f of %.1f GB; largest committer %s pid %d: %.1f GB committed, %.1f GB in RAM (ending a process that holds little in RAM returns commit and"
                    " page file, not much RAM).") % (c["committed_gb"], c["limit_gb"], t["name"], t["pid"], t["private_gb"], t["resident_gb"])
        return {"ok": False, "numbers": numbers, "why": "available RAM %.1f GB < %.1f GB required (Unity %s GB measured peak + %.0f%%; Studio stack %.1f GB, %.0f%% growth; reserve %.1f GB). Close other applications; nothing was started"
                % (avail, required, peak, 100 * float(mem["unity_peak_margin"]), st["gb"], 100 * float(mem["stack_growth_fraction"]), float(mem["reserve_gb"])) + tail}
    return {"ok": True, "numbers": numbers, "why": "available RAM %.1f GB >= %.1f GB required (%s); admission only: memory can still be taken during the job" % (avail, required, basis)}


# ---------------------------------------------------------------- observations and growth
def observe(repo, measured, *, now=None) -> dict:
    """Append one compact observation (free bytes and each external writer's size) to the bounded history.  Best effort: a full disk must not break the caller."""
    row = {"t": float(time.time() if now is None else now), "free": int(measured["free_bytes"]), "items": {k: v.get("bytes") for k, v in measured["items"].items()}}
    if measured.get("commit"):
        c = measured["commit"]
        row["commit"] = {"committed_gb": c.get("committed_gb"), "limit_gb": c.get("limit_gb"), "top": [[t.get("name"), t.get("pid"), t.get("private_gb")] for t in (c.get("top") or [])[:1]]}
    try:
        d = root(repo)
        d.mkdir(parents=True, exist_ok=True)
        f = d / "observations.jsonl"
        rows = history(repo)
        if len(rows) >= OBS_TRIM_AT:
            f.write_text("".join(json.dumps(r) + "\n" for r in rows[-OBS_KEEP:]), encoding="utf-8", newline="\n")
        with f.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row) + "\n")
    except OSError:
        pass
    return row


def history(repo) -> list:
    f = root(repo) / "observations.jsonl"
    out = []
    try:
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return out


def growth(rows, *, window_s=6 * 3600.0, floor_gb=20.0) -> dict:
    """PURE.  From the observation history: how fast free space is falling over the window, which tracked item grew most, and when the floor is reached at that
    rate.  {samples, span_h, free_change_gb, rate_gb_per_h, grew{id: gb}, hours_to_floor, unattributed_gb}."""
    if len(rows) < 2:
        return {"samples": len(rows), "span_h": 0.0, "free_change_gb": 0.0, "rate_gb_per_h": 0.0, "grew": {}, "hours_to_floor": None, "unattributed_gb": 0.0}
    last = rows[-1]
    first = next((r for r in rows if last["t"] - r["t"] <= window_s), rows[0])
    if first is last:        # 2026-11-24: the only sample in the window is the newest one (no job ran for longer than the window): compare with the sample before it,
        first = rows[-2]     # whatever its age, and let span_h say how old it is, rather than report that nothing changed
    span = max(last["t"] - first["t"], 1e-9)
    dfree = (last["free"] - first["free"]) / GB
    grew = {}
    for k, v in (last.get("items") or {}).items():
        a = (first.get("items") or {}).get(k)
        if v is not None and a is not None and v != a:
            grew[k] = round((v - a) / GB, 2)
    rate = -dfree / (span / 3600.0)
    to_floor = (last["free"] / GB - floor_gb) / rate if rate > 0.05 else None
    return {"samples": len(rows), "span_h": round(span / 3600.0, 2), "free_change_gb": round(dfree, 2), "rate_gb_per_h": round(rate, 2), "grew": grew,
            "hours_to_floor": None if to_floor is None else round(max(to_floor, 0.0), 1), "unattributed_gb": round(-dfree - sum(grew.values()), 2)}


def status(repo, *, record=False, measured=None, need_gb=0.0, alive=_alive, bud=None) -> dict:
    """What Studio and the terminal show: level, free space, reservations (live and stale), each external writer's exposure, and the growth read-out."""
    bud = bud or budget(repo)
    m = measured or measure(repo, bud)
    if record:
        observe(repo, m)
    rs = reservations(repo, alive=alive)
    a = assess(m["free_bytes"] / GB, float(need_gb), bud, m["items"], sum(float(r.get("need_gb") or 0) for r in rs["live"]))
    rows = history(repo)
    if not record:           # 2026-11-26: the read-out must END at the measurement it is shown beside.  Without this a status read days after the last recorded sample
        rows = rows + [{"t": max(time.time(), rows[-1]["t"] if rows else 0.0), "free": int(m["free_bytes"]), "items": {k: v.get("bytes") for k, v in m["items"].items()}}]   # said "the page file grew" from an old sample while the page file it had just measured was smaller
    g = dict(growth(rows, floor_gb=float(bud.get("floor_gb", 20.0))), samples=len(rows) - (0 if record else 1))        # samples = what is RECORDED
    strip = lambda r: {k: v for k, v in r.items() if not k.startswith("_")}  # noqa: E731
    try:
        reclaim = reclaim_state(repo)
    except Exception as exc:  # noqa: BLE001 - status must answer even when the succession cannot be derived
        reclaim = [{"state": "UNREADABLE", "problems": ["%s: %s" % (type(exc).__name__, str(exc)[:160])]}]
    note = commit_note(m, g)
    return {"schema": SCHEMA, "level": a["level"], "launch_ok_for_need": a["ok"], "why": a["why"] + ((" [%s]" % note) if note and not a["ok"] else ""), "memory_commit": m.get("commit"), "commit_note": note, **a["numbers"], "reservations": {"live": [strip(r) for r in rs["live"]], "stale": [strip(r) for r in rs["stale"]]},
            "growth": g, "reclaim": reclaim, "job_deltas": job_deltas(repo), "cache_sweep": _last_sweep(repo), "note": "the floor is the factory's own; external writers (VRChat cache, page file, other applications) are budgeted separately and can still fill the disk"}


def _last_sweep(repo):
    try:
        from factory import storage_sweep as SW
        pol = SW.load_policy(repo)
        return {"policy_enabled": pol["enabled"], "policy_problem": pol.get("problem"), "last": SW.last_receipt(repo)}
    except Exception as exc:  # noqa: BLE001 - status must answer
        return {"policy_enabled": False, "policy_problem": "%s: %s" % (type(exc).__name__, str(exc)[:120]), "last": None}


# ---------------------------------------------------------------- retention (project-aware; writes a manifest, deletes nothing)
def retention_keep(repo, product, *, extra=()) -> dict:
    """{keep: {project names}, why: {name: reason}, rejected: [names]} for one product's ship line, from the recorded succession: the candidate under test (the
    open plan's), the newest retained successor and its parent (the rollback) stay warm; a rejected successor is never kept for the succession's sake."""
    from factory.recipes import learning as L
    ptr = L._pointers(repo, product)
    why, rejected = {}, []
    cur = L.current_candidate(repo, product) or {}
    head = cur.get("tag")
    if head:
        # 2026-11-20: the head may be a successor nobody has judged yet (it was labelled "newest retained" regardless, and writing an unjudged successor's pointer dropped
        # the last RETAINED candidate -- the real rollback -- from the keep set).  Walk back from the head: every candidate on the way to the newest one recorded
        # RETAINED stays, that one stays, and so does its parent.
        state = lambda t: (L.disposition(repo, product, t) or {}).get("state")  # noqa: E731
        hname = "%s-ship-%s" % (product, head)
        why[hname] = "newest retained successor" if state(head) == L.RETAINED else "the current candidate (not yet judged)"
        line, tag, seen = [], head, set()
        while tag and tag not in seen and state(tag) != L.RETAINED:
            seen.add(tag)
            tag = (ptr.get(tag) or {}).get("succeeds_tag")
            if tag:
                line.append(tag)
        if tag and state(tag) == L.RETAINED:                     # a retained candidate was found behind the head: the whole unjudged line back to it stays, and so does its parent
            for t in line:
                why.setdefault("%s-ship-%s" % (product, t), "newest retained successor (rollback of the unjudged line)" if t == tag else "on the unjudged line back to the last retained candidate")
            parent = (ptr.get(tag) or {}).get("succeeds_tag")
        else:                                                    # a line with no recorded disposition anywhere (older products): the head and its parent, as before
            parent = (ptr.get(head) or {}).get("succeeds_tag")
        if parent:
            why.setdefault("%s-ship-%s" % (product, parent), "its parent (rollback)")
    try:
        from factory.avatar import active_mission as AM
        sha = ((AM.derive(repo, product=product) or {}).get("candidate") or {}).get("sha256")
        tag = L._candidate_tag(repo, product, sha) if sha else None
        if tag:
            why.setdefault("%s-ship-%s" % (product, tag), "the open plan's source candidate")
    except Exception:  # noqa: BLE001 - no derivable mission: nothing more is kept for that reason
        pass
    # 2026-11-22: two kinds of unjudged successor were listed as reclaimable.  (1) One whose pointer descends from the current candidate through rejected trials
    # (z4w succeeds z4v succeeds z4u succeeds z4s; z4u and z4v rejected): it is neither the head nor on the line BEHIND the head.  (2) One built from a manifest and
    # recorded only by its trial result, with no ship pointer at all (z4y, z4z).  Neither has been judged, so neither is superseded: both stay until a disposition
    # says otherwise.  A trial result that cannot be read keeps its project (an unreadable record is never a reason to allow deletion); a FAILED trial is not kept.
    if head:
        for t, v in ptr.items():
            if v.get("not_retained") or state(t) in (L.NOT_RETAINED, L.RETAINED):
                continue
            up, seen = v.get("succeeds_tag"), {t}
            while up and up not in seen and up != head:
                seen.add(up)
                up = (ptr.get(up) or {}).get("succeeds_tag")
            if up == head:
                why.setdefault("%s-ship-%s" % (product, t), "an unjudged successor of the current candidate")
    for f in sorted((Path(repo) / "avatar-projects" / product / "ship").glob("*-trial-result.json")):
        t = f.name[:-len("-trial-result.json")]
        if (ptr.get(t) or {}).get("not_retained"):
            continue
        try:
            status_ = str(json.loads(f.read_text(encoding="utf-8")).get("status") or "")
        except (OSError, ValueError):
            why.setdefault("%s-ship-%s" % (product, t), "its trial result cannot be read: kept until it can")
            continue
        if status_.startswith("REVIEWABLE"):
            why.setdefault("%s-ship-%s" % (product, t), "a reviewable successor recorded by its trial result (no disposition yet)")
    for t, v in ptr.items():
        if v.get("not_retained"):
            rejected.append("%s-ship-%s" % (product, t))
    for name in extra:
        why.setdefault(name, "named by the caller")
    return {"keep": set(why), "why": why, "rejected": sorted(rejected)}


def retention_plan(repo, product, *, unity_root=None, extra_keep=(), planner=None) -> dict:
    """The regenerable Unity import caches of this product's superseded and rejected ship projects, as a manifest for the EXISTING person-run script
    (tools/disk_reclaim_2026-10-14.ps1 -Manifest -Log).  Every guard is the existing one (tools/disk_reclaim_unity_library.plan: kept / held by an Editor / not
    rebuildable / contains a link => refused with its reason).  Nothing is deleted here."""
    from tools import disk_reclaim_unity_library as RL
    unity_root = Path(unity_root) if unity_root else RL.UNITY_ROOT
    k = retention_keep(repo, product, extra=extra_keep)
    names = sorted(p.name for p in unity_root.glob("%s-ship-*" % product) if p.is_dir()) if unity_root.is_dir() else []
    m = (planner or RL.plan)(names, set(k["keep"]), unity_root)
    m.update({"schema": "af-disk-reclaim-unity-library/1", "product": product, "kept": k["why"], "rejected_successors": k["rejected"],
              "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "run": "a PERSON runs, in this order: python -m factory.storage check-manifest --manifest <this file> (must exit 0: a manifest made before the current candidate is refused) ; powershell -NoProfile -File tools\\disk_reclaim_2026-10-14.ps1 -Manifest <this file> -Log <this file>.run-log.txt ; then python -m factory.storage verify-reclaim --manifest <this file>"})
    return m


def manifest_problems(repo, manifest, *, keep=None) -> list:
    """Why a retention manifest must not be run as it stands ([] = it still describes today's succession).  A manifest is a snapshot of one moment's keep set;
    the person-run script validates paths and sizes, not the succession, so a manifest made before the current candidate existed can list what is now kept.
    Stale when: it names no product; a project kept NOW is absent from the keep set it was made with; or it lists a file inside a project that is kept now."""
    doc = manifest if isinstance(manifest, dict) else json.loads(Path(manifest).read_text(encoding="utf-8"))
    product = doc.get("product")
    out = []
    if not isinstance(doc.get("delete"), list):
        return ["the manifest has no delete list: there is nothing to compare with the recorded succession"]
    if keep is not None:
        now = set(keep)
    elif product:
        now = set(retention_keep(repo, product)["keep"])
    else:                                                        # a manifest that names no product (build trials, worktrees): nothing it lists may belong to ANY product's kept project
        now = set()
        for f in sorted((Path(repo) / "avatar-projects").glob("*/PROJECT.json")):
            try:
                now |= set(retention_keep(repo, f.parent.name)["keep"])
            except Exception as exc:  # noqa: BLE001 - a succession that cannot be read is not a reason to allow deletion
                out.append("the kept projects of %s could not be derived (%s: %s)" % (f.parent.name, type(exc).__name__, str(exc)[:120]))
    then = set(doc.get("kept") or {}) | set(doc.get("current_candidate_kept") or [])
    missing = sorted(now - then) if product else []
    if missing:
        out.append("made %s, before %s became kept: write a fresh manifest (python -m factory.storage retention --product %s --out <file>)" % (doc.get("made_utc") or "at an unknown time", ", ".join(missing), product))
    hit = {}
    for e in doc.get("delete") or []:
        parts = {x.lower() for x in str(e.get("path") or "").replace("\\", "/").split("/")}
        for name in now:
            if name.lower() in parts:
                hit[name] = hit.get(name, 0) + 1
    for name in sorted(hit):
        out.append("lists %d file(s) of %s, which is kept now" % (hit[name], name))
    return out


def reclaim_state(repo, *, keep=None) -> list:
    """Each product's current retention manifest (<builds>/_preserve/reclaim/retention-<product>-current.json) as it stands NOW: when it was made, whether it is
    stale (manifest_problems), and what of it is still on disk (verify_reclaim).  Read-only; an unreadable manifest is reported, never skipped."""
    d = root(repo).parents[1] / "_preserve" / "reclaim"
    out = []
    for f in sorted(d.glob("retention-*-current.json")) if d.is_dir() else []:
        row = {"manifest": str(f).replace("\\", "/")}
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
            rec = verify_reclaim(doc)
            row.update({"product": doc.get("product"), "made_utc": doc.get("made_utc"), "problems": manifest_problems(repo, doc, keep=keep),
                        "listed": rec["listed"], "remaining": rec["remaining"], "remaining_gb": rec["remaining_gb"], "gone_gb": rec["gone_gb"], "complete": rec["complete"]})
            row["state"] = "DONE" if rec["complete"] else ("STALE" if row["problems"] else "READY_FOR_A_PERSON")
            rc = Path(str(f) + ".receipt.json")
            if rc.is_file():                                     # written by the person-run script after it ran (af-storage-reclaim-receipt/1)
                try:
                    r = json.loads(rc.read_text(encoding="utf-8"))
                    row["receipt"] = {"path": str(rc).replace("\\", "/"), "checked_utc": r.get("checked_utc"), "gone_gb": r.get("gone_gb"), "complete": r.get("complete"), "free_gb_then": r.get("free_gb_now")}
                except ValueError:
                    row["receipt"] = {"path": str(rc).replace("\\", "/"), "unreadable": True}
        except Exception as exc:  # noqa: BLE001
            row.update({"state": "UNREADABLE", "problems": ["%s: %s" % (type(exc).__name__, str(exc)[:160])]})
        out.append(row)
    return out


# ---------------------------------------------------------------- what one job wrote (attribution of growth)
class JobDelta:
    """Free space and the size of a job's OWN folders before and after it, appended to <builds>/_locks/storage/job-deltas.jsonl.  The difference between what the
    volume lost and what the job's folders gained is `unattributed_gb`: space taken meanwhile by something this record does not name.  It names no cause."""

    def __init__(self, repo, owner, paths, *, free_bytes=None, sizes=size_of, now=None):
        self.repo, self.owner, self._sizes, self._free = repo, owner, sizes, free_bytes
        self.paths = [str(p) for p in paths]
        self.t0 = float(time.time() if now is None else now)
        self.free0 = self._read_free()
        self.before = {p: self._sizes(p) or 0 for p in self.paths}
        self.row = None

    def _read_free(self):
        return int(self._free() if callable(self._free) else shutil.disk_usage(str(budget(self.repo).get("volume", "C:/"))).free)

    def close(self, outcome="finished", now=None):
        if self.row is not None:
            return self.row
        after = {p: self._sizes(p) or 0 for p in self.paths}
        free1 = self._read_free()
        own = sum(after[p] - self.before[p] for p in self.paths)
        lost = self.free0 - free1
        self.row = {"schema": "af-storage-job-delta/1", "owner": self.owner, "outcome": outcome, "t0": self.t0, "t1": float(time.time() if now is None else now),
                    "free_before_gb": round(self.free0 / GB, 3), "free_after_gb": round(free1 / GB, 3), "volume_lost_gb": round(lost / GB, 3), "own_growth_gb": round(own / GB, 3),
                    "unattributed_gb": round((lost - own) / GB, 3), "paths": {p: {"before_gb": round(self.before[p] / GB, 3), "after_gb": round(after[p] / GB, 3)} for p in self.paths},
                    "note": "unattributed = space the volume lost that this job's own folders did not gain (or, negative, space freed elsewhere); no cause is named"}
        try:
            d = root(self.repo)
            d.mkdir(parents=True, exist_ok=True)
            with (d / "job-deltas.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(self.row) + "\n")
        except OSError:
            pass
        return self.row

    def __enter__(self):
        return self

    def __exit__(self, et, *exc):
        self.close("failed" if et else "finished")
        return False


def job_deltas(repo, last=5) -> list:
    f = root(repo) / "job-deltas.jsonl"
    rows = []
    try:
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass
    return rows[-int(last):]


def verify_reclaim(manifest, *, free_bytes=None, exists=os.path.exists) -> dict:
    """What a reclaim ACTUALLY removed, measured from the files: {listed, gone, remaining, gone_gb, remaining_gb, complete, free_gb_now}.  An interrupted cleanup is
    `complete: false` with what is left; the person-run script can simply be run again (it skips what is already gone).
    `manifest` is one manifest (a dict or a path) or a list of them.  A path is counted ONCE: an entry repeated inside a manifest, listed by two manifests, or lying
    under a folder that is itself listed adds nothing (`duplicates_ignored`), so overlapping manifests are never summed into more reclaim than happened."""
    docs = manifest if isinstance(manifest, (list, tuple)) else [manifest]
    docs = [d if isinstance(d, dict) else json.loads(Path(d).read_text(encoding="utf-8")) for d in docs]
    entries, seen, dup = [], set(), 0
    for doc in docs:
        for e in doc.get("delete") or []:
            key = os.path.normcase(os.path.normpath(str(e["path"])))
            if key in seen:
                dup += 1
                continue
            seen.add(key)
            entries.append((key, e))
    def under_a_listed_folder(key):
        """is a proper ancestor of `key` itself listed?  Walks the path's own ancestors (a 100,000-entry manifest made the earlier all-pairs scan take hours)."""
        d = os.path.dirname(key)
        while d and d != os.path.dirname(d):
            if d in seen:
                return True
            d = os.path.dirname(d)
        return False

    gone = remaining = gone_b = rem_b = 0
    left = []
    for key, e in entries:
        if under_a_listed_folder(key):
            dup += 1                                                       # inside a folder that is listed itself: already counted with it
            continue
        p = e["path"]
        if exists("\\\\?\\" + p if os.name == "nt" and not p.startswith("\\\\?\\") else p):
            remaining += 1
            rem_b += int(e.get("bytes") or 0)
            if len(left) < 20:
                left.append(p)
        else:
            gone += 1
            gone_b += int(e.get("bytes") or 0)
    if free_bytes is None:
        free_bytes = shutil.disk_usage("C:/").free
    return {"schema": "af-storage-reclaim-receipt/1", "listed": gone + remaining, "gone": gone, "remaining": remaining, "gone_gb": round(gone_b / GB, 2), "remaining_gb": round(rem_b / GB, 2),
            "complete": remaining == 0, "first_remaining": left, "duplicates_ignored": dup, "manifests": len(docs), "free_gb_now": round(free_bytes / GB, 2),
            "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "note": "gone_gb is the listed size of what is no longer there, each path once; it is not a free-space measurement (free_gb_now is, and other writers move it)."}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m factory.storage")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("status")
    s.add_argument("--record", action="store_true")
    s.add_argument("--need-gb", type=float, default=0.0)
    lc = sub.add_parser("lifecycle", help="one job's reservation across its phases: show it, or close it at its recorded outcome")
    lc.add_argument("--key", required=True, help="the job's operation id")
    lc.add_argument("--close", metavar="OUTCOME", help="close it (retained | rejected | failed | refused) and print what was observed")
    r = sub.add_parser("retention")
    r.add_argument("--product", required=True)
    r.add_argument("--out", required=True)
    c = sub.add_parser("check-manifest", help="refuse a retention manifest that no longer matches the recorded succession (run this before the person-run script)")
    c.add_argument("--manifest", required=True)
    v = sub.add_parser("verify-reclaim")
    v.add_argument("--manifest", required=True)
    v.add_argument("--out")
    a = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    if a.cmd == "status":
        print(json.dumps(status(repo, record=a.record, need_gb=a.need_gb), indent=1))
        return 0
    if a.cmd == "lifecycle":
        doc = (close_lifecycle(repo, a.key, a.close) if a.close else None) or lifecycle_report(repo, a.key)
        print(json.dumps(doc, indent=1))
        return 0 if doc else 1
    if a.cmd == "check-manifest":
        probs = manifest_problems(repo, a.manifest)
        print(json.dumps({"manifest": a.manifest, "current": not probs, "problems": probs}, indent=1))
        return 0 if not probs else 1
    if a.cmd == "retention":
        m = retention_plan(repo, a.product)
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(m, indent=1), encoding="utf-8", newline="\n")
        print(json.dumps({"totals": m["totals"], "per_project": m["per_project"], "refused": m["refused"], "kept": m["kept"], "rejected_successors": m["rejected_successors"], "manifest": str(out)}, indent=1))
        return 0
    rec = verify_reclaim(a.manifest)
    if a.out:
        Path(a.out).write_text(json.dumps(rec, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps(rec, indent=1))
    return 0 if rec["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
