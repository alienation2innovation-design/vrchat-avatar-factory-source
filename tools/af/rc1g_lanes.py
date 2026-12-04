"""AF-RC1G lane board — the Avatar Lead's view of nine workers.

Answers the two questions the Lead actually has:

  1. where is each lane, and is it safe to integrate?
  2. did the lanes genuinely run AT THE SAME TIME?

The second one matters because a task on its own branch is NOT
evidence of concurrency. Nine branches can be produced by one session
working through them one after another, which is exactly what this
wave is trying to stop doing. So this reads the broker's own lifecycle
timestamps and computes real overlapping execution windows, and it
reports LOGICAL parallelism and ACTUAL TEMPORAL parallelism as two
different numbers.

Read-only. It never mutates a lane.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import gitenv  # noqa: E402
import manifest as M  # noqa: E402

RC1G_LANES_VERSION = "rc1g-lanes-0.1.0"

LANES = (
    "rc1g-reference-landmarks",
    "rc1g-reference-silhouettes",
    "rc1g-region-parameters",
    "rc1g-reference-comparator",
    "rc1g-originality-audit",
    "rc1g-camera-calibration",
    "rc1g-pixel-targets",
    "qa-rc1g-reference-grounding",
    "rc1g-render-review",
)

WAVES = {"A": LANES[:5], "B": LANES[5:7], "C": LANES[7:]}


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT,
                            capture_output=True, text=True,
                            env=gitenv.git_env())
    return result.stdout.strip() if result.returncode == 0 else ""


def _parse(stamp):
    if not stamp:
        return None
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None


def lane_status(task_id: str) -> dict:
    """Everything the Lead needs about one lane, without touching it."""
    manifest_path = REPO_ROOT / "agents" / "tasks" / f"{task_id}.json"
    if not manifest_path.exists():
        return {"task_id": task_id, "problem": "manifest missing"}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    namespace = REPO_ROOT / data["output_namespace"]
    state_path = namespace / "task.state.json"
    state = (json.loads(state_path.read_text(encoding="utf-8"))
             if state_path.exists() else None)

    branch = data["branch"]
    branch_head = _git("rev-parse", branch)
    commits = _git("rev-list", "--count", f"{data['base_sha']}..{branch}")
    touched = [p for p in _git("diff", "--name-only",
                               f"{data['base_sha']}..{branch}").splitlines()
               if p]

    violations = []
    if touched:
        try:
            violations = M.diff_scope_violations(data, REPO_ROOT, branch)
        except Exception as error:              # noqa: BLE001
            violations = [f"diff-scope unanswerable: {error}"]

    events = (state or {}).get("lifecycle", [])
    first = _parse(events[0].get("utc")) if events else None
    last = _parse(events[-1].get("utc")) if events else None

    return {
        "task_id": task_id,
        "role": data["role"],
        "branch": branch,
        "worktree": data["worktree_path"],
        "base_sha": data["base_sha"][:12],
        "branch_head": branch_head[:12] if branch_head else None,
        "commits_ahead": int(commits) if commits.isdigit() else 0,
        "started": bool(touched),
        "files_touched": touched,
        "diff_scope_violations": violations,
        "state_status": (state or {}).get("status"),
        "first_event_utc": first.isoformat() if first else None,
        "last_event_utc": last.isoformat() if last else None,
        "required_outputs_present": [
            str(Path(rel)) for rel in data["required_outputs"]
            if (REPO_ROOT / rel).exists()],
        "required_outputs_missing": [
            str(Path(rel)) for rel in data["required_outputs"]
            if not (REPO_ROOT / rel).exists()],
        "manifest_status": data["status"],
    }


def _windows(lanes: list[dict]) -> list[dict]:
    return [
        {"task_id": lane["task_id"],
         "start": _parse(lane["first_event_utc"]),
         "end": _parse(lane["last_event_utc"])}
        for lane in lanes
        if lane.get("first_event_utc") and lane.get("last_event_utc")
    ]


def concurrency(lanes: list[dict]) -> dict:
    """Did any two lanes actually overlap in wall-clock time?

    An overlap is only counted when BOTH lanes have done work — a
    prepared-but-untouched worktree overlapping another prepared
    worktree proves nothing except that `prepare` was run twice.
    """
    active = [lane for lane in lanes if lane["started"]]
    windows = _windows(active)
    overlaps = []
    for i, a in enumerate(windows):
        for b in windows[i + 1:]:
            start = max(a["start"], b["start"])
            end = min(a["end"], b["end"])
            seconds = (end - start).total_seconds()
            if seconds > 0:
                overlaps.append({
                    "a": a["task_id"], "b": b["task_id"],
                    "overlap_seconds": round(seconds, 1),
                    "window": [start.isoformat(), end.isoformat()],
                })
    overlaps.sort(key=lambda o: -o["overlap_seconds"])
    return {
        "logical_parallelism": {
            "lanes_defined": len(lanes),
            "independent_lanes_in_wave_a": len(WAVES["A"]),
            "meaning": "how many lanes COULD run at once given the "
                       "dependency graph and disjoint ownership",
        },
        "actual_temporal_parallelism": {
            "lanes_with_work": len(active),
            "lanes_with_timestamps": len(windows),
            "overlapping_pairs": len(overlaps),
            "max_overlap_seconds": (overlaps[0]["overlap_seconds"]
                                    if overlaps else 0.0),
            "overlaps": overlaps[:20],
            "meaning": "measured from the broker's own lifecycle "
                       "timestamps. A lane on its own branch is NOT "
                       "evidence of concurrency; an overlapping "
                       "window is.",
        },
        # plain ASCII: this line is printed to a Windows console whose
        # default codepage mangles an em-dash into a replacement glyph
        "verdict": (
            "ACTUAL TEMPORAL PARALLELISM OBSERVED" if overlaps else
            "NO OVERLAP OBSERVED - lanes are prepared and independent, "
            "but nothing has yet been shown to run at the same time"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    lanes = [lane_status(task) for task in LANES]
    board = {
        "schema_version": RC1G_LANES_VERSION,
        "lanes": lanes,
        "waves": {k: list(v) for k, v in WAVES.items()},
        "concurrency": concurrency(lanes),
        "integration_ready": [
            lane["task_id"] for lane in lanes
            if lane["started"] and not lane["diff_scope_violations"]
            and not lane["required_outputs_missing"]],
        "scope_violations": {
            lane["task_id"]: lane["diff_scope_violations"]
            for lane in lanes if lane["diff_scope_violations"]},
    }

    if args.json:
        print(json.dumps(board, indent=2, sort_keys=True))
        return

    print(f"AF-RC1G lane board  ({RC1G_LANES_VERSION})\n")
    for wave, tasks in WAVES.items():
        print(f"  WAVE {wave}")
        for task in tasks:
            lane = next(x for x in lanes if x["task_id"] == task)
            mark = ("done" if lane["required_outputs_present"]
                    and not lane["required_outputs_missing"]
                    else "working" if lane["started"] else "waiting")
            flag = " !SCOPE" if lane["diff_scope_violations"] else ""
            print(f"    {mark:8s} {task:32s} "
                  f"{lane['commits_ahead']} commit(s), "
                  f"{len(lane['files_touched'])} file(s){flag}")
        print()
    conc = board["concurrency"]
    print(f"  logical parallelism : "
          f"{conc['logical_parallelism']['independent_lanes_in_wave_a']}"
          f" independent lanes in wave A")
    print(f"  actual overlap      : "
          f"{conc['actual_temporal_parallelism']['overlapping_pairs']}"
          f" overlapping pair(s), max "
          f"{conc['actual_temporal_parallelism']['max_overlap_seconds']}s")
    print(f"  verdict             : {conc['verdict']}")
    if board["scope_violations"]:
        print(f"\n  OWNERSHIP VIOLATIONS: {board['scope_violations']}")


if __name__ == "__main__":
    main()
