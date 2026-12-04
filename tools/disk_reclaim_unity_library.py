"""Manifest of regenerable Unity `Library` cache files for SUPERSEDED ship projects (READ-ONLY: deletes nothing).

    python -m tools.disk_reclaim_unity_library --tags z2v z2w --out builds/_preserve/disk-reclaim-2026-10-29/manifest.json

`Library/` is Unity's import cache: it is rebuilt from Assets/, Packages/ and ProjectSettings/ the next time the project is opened, so it holds no authored
content.  The manifest uses the same schema as `tools/disk_reclaim_2026-10-14.ps1` (which a PERSON runs with -Manifest/-Log): files only, no wildcards,
the script itself refuses record-type extensions, so a few small .json files stay behind.

A project is listed only when ALL of these hold (otherwise it is reported under `refused` with the reason):
  * it is under builds/_unity and is not in --keep (current candidate, rollback and frozen projects are always kept);
  * Assets/, Packages/ and ProjectSettings/ exist, so the cache can be rebuilt;
  * no Unity process holds the project (Temp/UnityLockfile unlocked / no UnityEditor command line naming it);
  * no path under Library is a junction or symlink (a link could point outside the project).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

UNITY_ROOT = Path(r"C:\Projects\vrchat-avatar-factory\builds\_unity")
REQUIRED = ("Assets", "Packages", "ProjectSettings")
ALWAYS_KEEP = {"lord-z-ship-z2q", "lord-z-ship-z2x", "lord-z-ship-z2y"}


QUERY_OK = "AF-PROCESS-QUERY-OK"
QUERY_FAILED = "AF-PROCESS-QUERY-FAILED"


def process_query_script(name_regex: str) -> str:
    """The PowerShell text of ONE process enumeration whose failure cannot look like an empty answer (review C1-R1, Codex 5b779b7e: a non-terminating CIM error exits 0
    with empty output).  Every error is made terminating ($ErrorActionPreference and -ErrorAction Stop), the enumeration is completed into a variable FIRST, and the success
    marker is the last thing written, only after it.  A failure writes QUERY_FAILED to the error stream and exits 3."""
    return ("$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; "
            "try { $all = @(Get-CimInstance Win32_Process -ErrorAction Stop); "
            "foreach ($p in $all) { if ($p.Name -match '%s') { '{0}|{1}|{2}' -f $p.ProcessId, $p.Name, $p.CommandLine } }; '%s' } "
            "catch { [Console]::Error.WriteLine('%s: ' + $_.Exception.Message); exit 3 }" % (name_regex.replace("'", "''"), QUERY_OK, QUERY_FAILED))


def read_process_query(returncode, stdout, stderr):
    """[(pid, name, command line)] of a process query that ANSWERED, or None when ownership is unknown: a non-zero exit, anything on the error stream, a missing success
    marker (it must be the last line), or a line that is not `pid|name|command line`.  An empty list is a real answer: the enumeration completed and matched nothing."""
    if returncode != 0 or (stderr or "").strip():
        return None
    lines = [x for x in (stdout or "").splitlines() if x.strip()]
    if not lines or lines[-1].strip() != QUERY_OK:
        return None
    rows = []
    for ln in lines[:-1]:
        parts = ln.split("|", 2)
        if len(parts) != 3 or not parts[0].strip().isdigit() or not parts[1].strip():
            return None
        rows.append((int(parts[0]), parts[1].strip(), parts[2].strip()))
    return rows


def query_processes(name_regex: str, *, prelude: str = "", timeout=120):
    """Run the enumeration.  None = unknown (it failed, could not be run, or answered in an unexpected form).  `prelude` is PowerShell text placed before the query; only
    tests use it (a toy Get-CimInstance)."""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", prelude + process_query_script(name_regex)], capture_output=True, text=True, timeout=timeout)
    except Exception:  # noqa: BLE001 - a query that could not be run is unknown
        return None
    return read_process_query(r.returncode, r.stdout, r.stderr)


# Processes whose names begin with "Unity" but which never open a project's Library: the launcher and the licensing client.  2026-11-22: a Unity Hub process whose
# stale start-up arguments still named a project (-projectPath …z4o) was read as an Editor holding that project.  Only these exact names are set aside; every other
# name beginning with Unity (the Editor, its import and shader workers, anything new) still counts as a possible holder.
NOT_AN_EDITOR = ("unity hub.exe", "unity.licensing.client.exe")


def _player_crash_handler(name, cmd) -> bool:
    """A BUILT Unity game's own crash handler (2026-11-26: VRChat's UnityCrashHandler64.exe --attach <pid>, started from the game's folder, was read as an open
    Editor and refused every cache sweep while the client ran).  Only a crash handler whose readable command line shows it was NOT started from an Editor install is
    set aside; the Editor's own handler (under an Editor folder), one with no readable command line, and every other Unity-named process still count.  The Editor
    itself is always its own Unity.exe row."""
    if str(name).strip().lower() != "unitycrashhandler64.exe" or not cmd:
        return False
    c = str(cmd).lower().replace("/", chr(92))
    return "unitycrashhandler64.exe" in c and (chr(92) + "editor" + chr(92)) not in c and " --attach " in c


def _unity_command_lines(rows="query") -> str:
    """The lower-cased command lines of running Unity EDITOR-side processes, "" when the enumeration completed and found none, "unknown" when ownership cannot be
    determined (the query failed in any way, a process row has no readable name, or an Editor-side process is running whose command line cannot be read, so the
    project it holds is unknown).  `rows` is injectable for tests: [(pid, name, command line)]."""
    if rows == "query":
        rows = query_processes("^Unity")
    if rows is None or any(not name for _, name, _ in rows):
        return "unknown"
    held = [(pid, name, cmd) for pid, name, cmd in rows if str(name).strip().lower() not in NOT_AN_EDITOR and not _player_crash_handler(name, cmd)]
    if any(not cmd for _, _, cmd in held):
        return "unknown"
    return chr(10).join(cmd.lower() for _, _, cmd in held)


def plan(tags: list[str], keep: set[str], root: Path = UNITY_ROOT) -> dict:
    cmd = _unity_command_lines()
    delete, refused, per = [], [], {}
    for tag in tags:
        name = tag if (tag.startswith("lord-z-") or (root / tag).is_dir()) else "lord-z-ship-" + tag      # a full project folder name of ANY product is taken as it is; a bare tag keeps its old Lord Z meaning
        proj = root / name
        why = None
        if name in keep or name in ALWAYS_KEEP:
            why = "kept (current, rollback or frozen)"
        elif not (proj / "Library").is_dir():
            why = "no Library folder"
        elif any(not (proj / r).is_dir() for r in REQUIRED):
            why = "missing %s: the cache could not be rebuilt" % ", ".join(r for r in REQUIRED if not (proj / r).is_dir())
        elif cmd == "unknown" or str(proj).lower() in cmd:
            why = "a Unity Editor may hold this project (or the process list was unreadable)"
        if why:
            refused.append({"project": name, "reason": why})
            continue
        files, size, link = [], 0, False
        for dp, dn, fn in os.walk(proj / "Library"):
            for d in list(dn):
                if os.path.islink(os.path.join(dp, d)) or (os.name == "nt" and os.path.isjunction(os.path.join(dp, d))):
                    link = True
            for f in fn:
                p = os.path.join(dp, f)
                if os.path.islink(p):
                    link = True
                    continue
                if os.path.splitext(f)[1].lower() in {".json", ".log", ".md", ".txt", ".csv", ".yml", ".yaml", ".out", ".jsonl"}:
                    continue
                b = os.path.getsize("\\\\?\\" + p)  # long-path safe (PackageCache paths exceed 260)
                files.append({"path": p, "bytes": b, "reason": "regenerable Unity import cache of superseded project %s" % name})
                size += b
        if link:
            refused.append({"project": name, "reason": "Library contains a link/junction"})
            continue
        delete += files
        per[name] = {"files": len(files), "gb": round(size / 1024 ** 3, 2)}
    total = sum(e["bytes"] for e in delete)
    return {"schema": "af-disk-reclaim-unity-library/1", "policy": "docs/handoffs/2026-10-14-disk-reclaim.md; Library is a regenerable cache",
            "totals": {"delete_files": len(delete), "delete_gb": round(total / 1024 ** 3, 2)}, "per_project": per,
            "refused": refused, "delete": delete}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--keep", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    m = plan(a.tags, set(a.keep))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"totals": m["totals"], "per_project": m["per_project"], "refused": m["refused"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
