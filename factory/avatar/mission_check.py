"""Mission check (director, 2026-10-14): a body job may launch only if the live mission and lineage say it is schedulable.

Authority is DERIVED from the DAG (`agents/dag/af-r15.json`), never from a handoff's own say-so and never from one older chronicle row:

  * chronicle seq 438 (2026-09-08) ordered hands-first and deferred the full rebuild;
  * the 2026-09-11 amendment (Gary approved the full-rebuild design) REACTIVATED AF-R15 as `lord-z-full-rebuild-v1` and superseded seq 438 "only as a scheduling order";
  * the r15a-* hands-first repair lineage is non-schedulable history: nothing may relaunch it beside the clean rebuild.

`mission_problems(dag, job)` is a pure function (data in, problem list out) so every refusal has a must-fail fixture.
A job declares {"milestone", "lineage", "task_ids": [...], "chronicle_seq_order": int|None}.  An empty list means launchable.
"""
from __future__ import annotations

import json
from pathlib import Path

DAG_REL = "agents/dag/af-r15.json"
HISTORICAL_PREFIX = "r15a-"


def load_dag(repo_root) -> dict:
    return json.loads((Path(repo_root) / DAG_REL).read_text("utf-8"))


def mission_problems(dag: dict, job: dict) -> list:
    problems = []
    active_lineage = dag.get("lineage_id")
    status = dag.get("mission_status") or {}
    if dag.get("mission_state") != "ACTIVE":
        problems.append(f"mission_state is {dag.get('mission_state')!r}, not ACTIVE: no job may launch")
    if job.get("milestone") != dag.get("milestone"):
        problems.append(f"job milestone {job.get('milestone')!r} is not the DAG milestone {dag.get('milestone')!r}")
    if not active_lineage or job.get("lineage") != active_lineage:
        problems.append(f"job lineage {job.get('lineage')!r} is not the active lineage {active_lineage!r}")
    subset = str(status.get("active_subset", ""))
    if not active_lineage or active_lineage not in subset:
        problems.append("mission_status.active_subset does not name the active lineage: the subset is not reactivated, so a deferred job cannot launch")
    hist = [t for t in job.get("task_ids", []) if str(t).startswith(HISTORICAL_PREFIX)]
    if hist:
        problems.append(f"historical hands-first lineage nodes are non-schedulable: {hist}")
    if job.get("chronicle_seq_order") == 438:
        problems.append("a job may not take its scheduling order from chronicle seq 438: the 2026-09-11 amendment superseded it as a scheduling order")
    nodes = {n.get("task_id"): n for n in dag.get("nodes", [])}
    for t in job.get("task_ids", []):
        if t not in nodes:
            problems.append(f"task {t!r} is not a node of the DAG")
    return problems


def require_launchable(repo_root, job: dict) -> None:
    p = mission_problems(load_dag(repo_root), job)
    if p:
        raise RuntimeError("MISSION CHECK REFUSED: " + "; ".join(p))
