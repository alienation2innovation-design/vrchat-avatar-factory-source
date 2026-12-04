"""Launch one Blender-writer family only when physical memory holds it, and
MEASURE what it cost, so the next launch is admitted on evidence.

2026-09-27: the certified hands family (attempt 15) was stopped by the host
during h12 of 23 because the system ran low on memory. Nothing recorded what
any stage costs, so "is there room?" had no answer but a guess. This wraps the
launch:

  * ADMISSION: free physical memory (tools.af.frontier.memory_headroom) must
    be at least the measured OOM floor (frontier.MEMORY_FLOOR_GIB) plus the
    family's DEMAND -- the largest peak Blender working set recorded for it in
    the demand file, or a PROVISIONAL figure named on the command line and
    reported as such until a measurement replaces it. An unanswered query
    admits nothing.
  * BACK-OFF: rechecked every `--poll-s`; after `--max-wait-min` without
    admission it stops and writes an INSUFFICIENT report with every sample
    -- it never launches a run that cannot fit.
  * MEASUREMENT: while the family runs, the working set of every process in
    ITS OWN process tree (descendants of the launched child, by parent id) is
    sampled; a Blender child is attributed to a stage by its own command line
    (the `--out` directory it writes), never by what else is on the host. What
    is recorded is a SAMPLED working-set peak (every `--sample-s`), not a
    commit-charge or true peak -- it is labelled so. Only a record with
    attribution "owned_process_tree" counts as a measured demand.

It never terminates any process.

    python -m tools.af.admitted_run --family replay-r1-hands --out <dir> \
        --watch-root builds/_work/lord-z-replay-r1 --watch-prefix hands- \
        --provisional-gib 3.0 -- python -m tools.af.lord_z_replay_hands run
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEMAND_FILE = REPO / "builds" / "_work" / "resource-demand.json"


def process_table():
    """{pid: (ppid, name, working set GiB, command line)} for every process, or None."""
    ps = (r"Get-CimInstance Win32_Process | ForEach-Object { '{0}|{1}|{2}|{3}|{4}' -f "
          r"$_.ProcessId, $_.ParentProcessId, $_.Name, $_.WorkingSetSize, ($_.CommandLine -replace '\|', ' ') }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=60).stdout
    except Exception:
        return None
    table = {}
    for line in out.splitlines():
        parts = line.split("|", 4)
        if len(parts) < 5 or not parts[0].strip().isdigit():
            continue
        try:
            table[int(parts[0])] = (int(parts[1] or 0), parts[2], int(parts[3] or 0) / 1024 ** 3, parts[4])
        except ValueError:
            continue
    return table or None


def owned_tree(table, root):
    """Every pid descended from `root` (inclusive), by parent id."""
    kids = {}
    for pid, (ppid, *_r) in table.items():
        kids.setdefault(ppid, []).append(pid)
    out, todo = set(), [root]
    while todo:
        p = todo.pop()
        if p in out:
            continue
        out.add(p)
        todo.extend(kids.get(p, []))
    return out & set(table) if table else out


def stage_of(cmdline):
    """The stage a Blender child is running: the last path component of its
    `--out` argument (the family names each stage's out dir after the stage),
    or None."""
    toks = cmdline.split()
    for i, t in enumerate(toks[:-1]):
        if t == "--out":
            path = toks[i + 1].strip('"').replace("\\", "/").rstrip("/").split("/")
            name = path[-2] if path[-1].endswith(".json") and len(path) > 1 else path[-1]
            return name
    return None


def blender_working_sets():
    """[(pid, working set GiB)] of every blender.exe, or None if the query failed."""
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq blender.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return None
    rows = []
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) >= 5 and parts[0].lower().startswith("blender"):
            kb = int("".join(ch for ch in parts[4] if ch.isdigit()) or 0)
            rows.append((int(parts[1]), kb / (1024 * 1024)))
    return rows


def admission(free_gib, floor_gib, demand_gib):
    """(admitted, why). None free (query failed) admits nothing."""
    if free_gib is None:
        return False, "the memory query did not answer; nothing is assumed free"
    need = floor_gib + demand_gib
    if free_gib >= need:
        return True, "%.2f GiB free >= %.1f floor + %.2f demand" % (free_gib, floor_gib, demand_gib)
    return False, "%.2f GiB free < %.1f floor + %.2f demand = %.2f" % (free_gib, floor_gib, demand_gib, need)


def family_demand(family, provisional, demand_file=DEMAND_FILE):
    """(GiB, source): the measured peak if one is recorded, else the provisional figure."""
    try:
        doc = json.loads(Path(demand_file).read_text(encoding="utf-8"))
        rec = doc["families"][family]
        if rec.get("attribution") != "owned_process_tree":
            # a host-wide figure (any blender.exe) is not this family's demand
            return float(provisional), "PROVISIONAL (the recorded figure is not attributed to the run's own processes)"
        if "blender_only_peak_gib" not in rec:
            # recorded before the demand became the WHOLE owned tree: a
            # Blender-only peak omits Unity and every other child
            return float(provisional), "PROVISIONAL (the recorded figure is a Blender-only peak, not the whole tree)"
        return float(rec["peak_blender_gib"]), "MEASURED " + rec["measured_utc"]
    except (OSError, KeyError, ValueError, TypeError):
        return float(provisional), "PROVISIONAL (no measurement recorded yet)"


def newest_stage(root, prefix, started):
    runs = [p for p in Path(root).glob(prefix + "*") if p.is_dir() and p.stat().st_mtime >= started - 5]
    if not runs:
        return None, None
    run = max(runs, key=lambda p: p.stat().st_mtime)
    stages = [p for p in run.iterdir() if p.is_dir() and p.name[:1] in "ah" and p.name[1:2].isdigit()]
    if not stages:
        return run, None
    return run, max(stages, key=lambda p: p.stat().st_mtime).name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--watch-root", required=True)
    ap.add_argument("--watch-prefix", required=True)
    ap.add_argument("--provisional-gib", type=float, required=True)
    ap.add_argument("--poll-s", type=float, default=60.0)
    ap.add_argument("--sample-s", type=float, default=5.0)
    ap.add_argument("--max-wait-min", type=float, default=45.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    from tools.af import frontier
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    demand, demand_src = family_demand(a.family, a.provisional_gib)
    report = {"schema": "af-admitted-run/1", "family": a.family, "command": cmd,
              "floor_gib": frontier.MEMORY_FLOOR_GIB, "floor_from": "tools/af/frontier.py MEMORY_FLOOR_GIB",
              "demand_gib": demand, "demand_source": demand_src, "waits": []}

    def write():
        (out / "admitted-run.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    t0 = time.time()
    while True:
        head = frontier.memory_headroom()
        free = head["free_gib"] if head else None
        ok, why = admission(free, frontier.MEMORY_FLOOR_GIB, demand)
        report["waits"].append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "headroom": head,
                                "blender": blender_working_sets(), "admitted": ok, "why": why})
        write()
        print(("ADMITTED: " if ok else "WAIT: ") + why, flush=True)
        if ok:
            break
        if time.time() - t0 > a.max_wait_min * 60:
            report["outcome"] = "INSUFFICIENT"
            report["why"] = ("free physical memory never reached floor + demand in %.0f min; nothing launched"
                             % a.max_wait_min)
            write()
            print("INSUFFICIENT: nothing launched", flush=True)
            return 3
        time.sleep(a.poll_s)

    started = time.time()
    log = open(out / "family.log", "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
    peaks, tree_peak, min_free, run_dir, unattributed = {}, 0.0, None, None, 0
    while proc.poll() is None:
        table = process_table()
        run, _stage = newest_stage(REPO / a.watch_root, a.watch_prefix, started)
        run_dir = run or run_dir
        if table is not None:
            mine = owned_tree(table, proc.pid)
            tree_peak = max(tree_peak, sum(table[p][2] for p in mine))
            for p in mine:
                _pp, name, ws, cmd_ = table[p]
                if not name.lower().startswith("blender"):
                    continue
                st = stage_of(cmd_)
                if st is None:
                    unattributed += 1
                    continue
                if ws > peaks.get(st, 0.0):
                    peaks[st] = round(ws, 3)
        head = frontier.memory_headroom()
        if head and (min_free is None or head["free_gib"] < min_free):
            min_free = head["free_gib"]
        report.update({"run": str(run_dir) if run_dir else None, "stage_peak_blender_gib": peaks,
                       "owned_tree_peak_gib": round(tree_peak, 3), "unattributed_blender_samples": unattributed,
                       "measure": "SAMPLED working set every %.0f s of the launched child's own process tree; "
                                  "per stage by the Blender child's --out" % a.sample_s,
                       "min_free_gib_during_run": min_free, "outcome": "RUNNING"})
        write()
        time.sleep(a.sample_s)
    log.close()
    rc = proc.returncode
    peak = max(peaks.values()) if peaks else None
    report.update({"outcome": "EXITED", "returncode": rc, "elapsed_min": round((time.time() - started) / 60, 1),
                   "stage_peak_blender_gib": peaks, "peak_blender_gib": peak,
                   "min_free_gib_during_run": min_free})
    write()
    if tree_peak > 0.0 and rc == 0:
        try:
            doc = json.loads(DEMAND_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {"schema": "af-resource-demand/1", "families": {}}
        # THE DEMAND IS THE WHOLE OWNED TREE: a Unity chain's heaviest process is
        # the editor, and a Blender-only peak (1.88 GiB on the e98e90a6 verify)
        # would under-reserve for it
        doc["families"][a.family] = {"peak_blender_gib": round(tree_peak, 3), "blender_only_peak_gib": peak,
                                     "stage_peaks_gib": peaks,
                                     "attribution": "owned_process_tree",
                                     "measure": "sampled working set (every %.0f s), not a true peak" % a.sample_s,
                                     "measured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                     "run": str(run_dir)}
        DEMAND_FILE.parent.mkdir(parents=True, exist_ok=True)
        DEMAND_FILE.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    print("EXITED rc=%s peak_blender_gib=%s min_free_gib=%s" % (rc, peak, min_free), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
