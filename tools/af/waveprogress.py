"""Per-lane progress for a running af-wave, from evidence on disk.

WHAT THE PERCENTAGE IS, AND WHAT IT IS NOT. It is MILESTONE completion:
the fraction of the artefacts a lane's own manifest requires that
actually exist right now, plus one point for having committed. It is
NOT an estimate of effort remaining, and it does not know how much
thinking a lane has left to do. A lane can sit at 0% for a long time
while doing the hardest part of its job, then jump to 100% in one
minute when it writes its outputs. Read it as "how much of the
contract is on disk", never as "how nearly finished".

Every number here is read from the filesystem, git, or the OS process
table. Nothing is inferred from what a worker SAYS about itself.

LIVENESS IS SEPARATE FROM PROGRESS, deliberately. A lane that is alive
and writing logs but has produced no artefact is working. A lane whose
process is gone with artefacts missing has died, whatever its last log
line claimed. The broker's own `status` field is not a liveness signal
at all -- it only advances when a lane runs a BROKERED job, so a lane
doing reads, edits and its own tests stays 'prepared' from start to
finish.

Usage:
    python -m tools.af.waveprogress <wave_id> [--run <stamp>] [--json]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(REPO_ROOT), *args],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def _alive(pid: int) -> bool:
    """PID liveness. Matches by number alone, so a recycled PID reads as
    alive -- corroborate with log freshness before believing it."""
    if not pid:
        return False
    r = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command",
         f"if (Get-Process -Id {int(pid)} -ErrorAction SilentlyContinue)"
         f" {{'1'}} else {{'0'}}"],
        capture_output=True, text=True)
    return r.stdout.strip().endswith("1")


def _present(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_dir():
        return any(path.iterdir())
    return path.stat().st_size > 0


def _log_activity(log: Path) -> dict:
    """Tool-call count and last text, parsed from the stream-json log.

    `tool_calls` is None when there is NO LOG TO READ, and an integer
    only when a log was actually parsed. The two must not render alike:
    a lane whose log this tool cannot find looks exactly like a lane
    that has done nothing, and the first is a defect in this tool while
    the second is a defect in the worker. That confusion has already
    cost one wrong reading here -- z-limb-depgraph was reported as 0
    tool calls while its log held 66 `tool_use` blocks, because the run
    directory being searched was not the run the lane belonged to.
    """
    if not log.exists():
        return {"tool_calls": None, "last_text": None, "bytes": 0,
                "age_s": None, "log_missing": str(log)}
    tools, last_text = 0, None
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        msg = ev.get("message")
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for c in content:
            if not isinstance(c, dict):
                continue
            if c.get("type") == "tool_use":
                tools += 1
            elif c.get("type") == "text" and c.get("text", "").strip():
                last_text = c["text"].strip()
    return {"tool_calls": tools, "last_text": last_text,
            "bytes": log.stat().st_size,
            "age_s": round(time.time() - log.stat().st_mtime),
            "log_missing": None}


def lane_progress(task_id: str, run_dir: Path) -> dict:
    mpath = REPO_ROOT / "agents" / "tasks" / f"{task_id}.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))

    required = list(m.get("required_outputs") or [])
    owned = [p for p in (m.get("owned_paths") or [])
             if not p.startswith("builds/_agents/")]

    base = m["base_sha"]
    branch = m["branch"]

    req_hits = [(p, _present(REPO_ROOT / p)) for p in required]

    # An owned path counts ONLY if the lane actually changed it. Several
    # lanes own documents that already existed at base -- crediting mere
    # existence would report a lane as part-done before it had touched
    # anything, which is the same class of false green as a truthiness
    # test on an UNMEASURED gate.
    own_hits = []
    for p in owned:
        at_base = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"{base}:{p}"],
            capture_output=True)
        existed = at_base.returncode == 0
        now = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "show", f"{branch}:{p}"],
            capture_output=True)
        if not existed:
            changed = now.returncode == 0 and bool(now.stdout)
        else:
            changed = now.returncode == 0 and now.stdout != at_base.stdout
        own_hits.append((p, changed))

    head = _git("rev-parse", branch) or None
    n_commits = 0
    if head:
        out = _git("rev-list", "--count", f"{base}..{branch}")
        n_commits = int(out) if out.isdigit() else 0

    done = sum(1 for _, ok in req_hits) * 0
    done = sum(1 for _, ok in req_hits if ok) + sum(1 for _, ok in own_hits if ok)
    done += 1 if n_commits else 0
    total = len(req_hits) + len(own_hits) + 1
    pct = round(100.0 * done / total) if total else 0

    act = _log_activity(run_dir / f"{task_id}.stdout.log")
    stderr = run_dir / f"{task_id}.stderr.log"
    err_bytes = stderr.stat().st_size if stderr.exists() else 0

    ns = REPO_ROOT / "builds" / "_agents" / task_id
    state, pid = None, 0
    try:
        s = json.loads((ns / "task.state.json").read_text(encoding="utf-8"))
        state = s.get("status")
        for r in (s.get("resources") or []):
            if r.get("type") == "pid":
                pid = int(r.get("pid") or 0)
    except Exception:
        pass
    if not pid:
        # The wave records the spawned worker in the marker, not the
        # broker state -- the broker only learns a pid for a BROKERED
        # job, and a lane doing reads, edits and its own tests never
        # runs one.
        try:
            mk = json.loads((ns / "task.marker.json").read_text(
                encoding="utf-8"))
            pid = int(mk.get("pid") or 0)
        except Exception:
            pass

    # LIVENESS IS DERIVED FROM LOG FRESHNESS, NOT FROM A PID.
    # A recorded pid can be stale (the marker holds one process, the
    # live worker is another) and PID matching is by NUMBER alone, so a
    # recycled id reads as alive and a dead-but-reused slot reads as
    # healthy. A log written seconds ago is positive proof of work; a
    # pid is only ever corroboration. Silence is ambiguous on its own --
    # a FINISHED lane also stops writing -- so it is read together with
    # whether the required outputs landed.
    age = act["age_s"]
    all_required = req_hits and all(ok for _, ok in req_hits)
    if all_required and n_commits:
        health = "DONE"
    elif age is None:
        health = "NO LOG"
    elif age < 120:
        health = "WORKING"
    elif age < 600:
        health = "QUIET"
    else:
        health = "STALLED"

    return {
        "task_id": task_id, "percent": pct, "done": done, "total": total,
        "required": req_hits, "owned": own_hits, "health": health,
        "commits_above_base": n_commits, "broker_state": state,
        "pid": pid, "pid_alive": _alive(pid) if pid else None,
        "stderr_bytes": err_bytes, **act,
    }


def collect(wave_id: str, run: str | None = None) -> dict:
    wave = json.loads((REPO_ROOT / "agents" / "waves"
                       / f"{wave_id}.json").read_text(encoding="utf-8"))
    waves_dir = REPO_ROOT / "builds" / "_agents" / "_waves" / wave_id
    runs = sorted([d for d in waves_dir.iterdir() if d.is_dir()]) \
        if waves_dir.exists() else []
    if not runs:
        raise SystemExit(f"no runs recorded for {wave_id}")
    run_dir = (waves_dir / run) if run else runs[-1]
    lanes = [lane_progress(l["task_id"], run_dir) for l in wave["lanes"]]
    return {"wave_id": wave_id, "run": run_dir.name, "lanes": lanes}


def _bar(pct: int, width: int = 20) -> str:
    filled = round(width * pct / 100)
    return "#" * filled + "." * (width - filled)


def render(rep: dict) -> str:
    out = [f"\naf-wave {rep['wave_id']}  run {rep['run']}",
           "  percent = MILESTONES ON DISK, not effort remaining\n"]
    for L in rep["lanes"]:
        age = L["age_s"]
        fresh = f"{age}s ago" if age is not None else "no log"
        if L["health"] == "STALLED":
            fresh += "  <-- NO OUTPUT AND SILENT >10min"
        out.append(f"  {L['task_id']:<22} [{_bar(L['percent'])}] "
                   f"{L['percent']:>3}%  {L['done']}/{L['total']}")
        calls = (f"{L['tool_calls']:>3} tool calls"
                 if L["tool_calls"] is not None
                 else "  ? tool calls (NO LOG FOUND -- this tool could not "
                      "locate the lane's stream, which is not the same as "
                      "the lane being idle)")
        out.append(f"    {L['health']:<8} {calls}   last write {fresh}")
        if L["commits_above_base"]:
            out.append(f"    {L['commits_above_base']} commit(s) above base")
        if L["stderr_bytes"]:
            out.append(f"    !! stderr {L['stderr_bytes']} bytes")
        missing = [p for p, ok in L["required"] if not ok]
        if missing:
            out.append("    required still missing: "
                       + ", ".join(Path(p).name for p in missing))
        if L["last_text"]:
            said = " ".join(L["last_text"].split())[:150]
            out.append(f"    says: {said}")
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="waveprogress")
    ap.add_argument("wave_id")
    ap.add_argument("--run", default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rep = collect(a.wave_id, a.run)
    if a.json:
        print(json.dumps(rep, indent=2, default=str))
    else:
        print(render(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
