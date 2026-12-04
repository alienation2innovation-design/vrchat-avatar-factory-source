"""The direct Lord Z mission: what the Lead executes, and what it may not
claim.

WHY A SEPARATE GRAPH. `agents/dag/af-r15.json` is the mission RECORD:
the frontier reads it, the board reports it, history lives in it. But
the frontier cannot honestly advance this sprint -- every new worker
manifest is E0-quarantined and closes no dependency edge -- so the
sequencing the canonical Lead actually follows is written here, in a
static file the loader validates completely, and the DAG carries the
same nodes as an audit projection whose every new node is `DEFERRED`.
The two agree by test, not by convention.

WHAT THE LOADER REFUSES. Any identity other than the three exact values
(`AF-R15`, `lord-z`, `lord-z-full-rebuild-v1`); any execution mode other
than `CANONICAL_LEAD_DIRECT`; a scheduler authority other than
`UNRESOLVED`; a `true` broker-launch or automatic-refill flag; a
duplicate task; an unknown dependency; a cycle; and a dependency on an
AF-R14 node or an `r15a-*` node, which are byte-preserved history and
may not satisfy, close or schedule anything in the new lineage.

WHAT IT DOES NOT REQUIRE. The intake checkpoint
`runtime/lord-z/active-intake.json` is gitignored and local. The static
plan only names that fixed locator; `load_direct_plan` never opens it,
so a fresh checkout and CI load the plan. `resolve_intake` is the
separate runtime resolver: it reopens exactly that selection, rehashes
the immutable intake record it names, and never scans for a "latest"
intake -- a latest scan is how a stale record gets read as current.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Mapping

SCHEMA = "af-lord-z-direct-plan/1"

MILESTONE = "AF-R15"
AVATAR_ID = "lord-z"
LINEAGE_ID = "lord-z-full-rebuild-v1"
EXECUTION_MODE = "CANONICAL_LEAD_DIRECT"
SCHEDULER_AUTHORITY = "UNRESOLVED"

#: The one fixed local locator. A literal, so a test can assert the
#: plan names exactly this path and nothing that could be "latest".
INTAKE_CHECKPOINT_PATH = "runtime/lord-z/active-intake.json"

INTAKE_SELECTION_SCHEMA = "af-lord-z-intake-selection/1"
INTAKE_RECORD_SCHEMA = "af-lord-z-intake/1"

PLAN_PATH = PurePosixPath("contracts/pipeline/lord-z-components.json")
AF_R14_DAG = PurePosixPath("agents/dag/af-r14.json")

#: Prefixes of the historical arm-repair lineage inside AF-R15. Never a
#: dependency of the new lineage.
HISTORICAL_PREFIXES = ("r15a-", "HUMAN_BOUNDARY:r15a-",
                       "HUMAN_BOUNDARY:r15-generation-spend")


class DirectMissionError(Exception):
    """A plan or intake record that cannot be trusted."""


@dataclass(frozen=True, slots=True)
class DirectMissionPlan:
    milestone: str
    avatar_id: str
    lineage_id: str
    execution_mode: str
    scheduler_authority: str
    broker_launch: bool
    automatic_refill: bool
    intake_checkpoint_path: str
    task_ids: tuple[str, ...]
    dependencies: Mapping[str, tuple[str, ...]]
    component_of: Mapping[str, str]
    final_assembly_task_id: str
    #: task_id -> the repo-relative evidence locator the plan names. A
    #: LOCATOR, not a verdict: its presence is a record, never completion.
    evidence_of: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, slots=True)
class IntakeResolution:
    selection_path: Path
    selection_sha256: str
    intake_record_path: Path
    intake_record_sha256: str
    repo_root: str
    branch: str
    git_sha: str
    untracked: tuple[tuple[str, str], ...]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path, what: str) -> dict:
    if not path.is_file():
        raise DirectMissionError(f"{what} is absent: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DirectMissionError(f"{what} cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise DirectMissionError(f"{what} is not a JSON object: {path}")
    return data


def _af_r14_ids(repo_root: Path | None) -> frozenset:
    if repo_root is None:
        return frozenset()
    path = repo_root.joinpath(*AF_R14_DAG.parts)
    if not path.is_file():
        return frozenset()
    try:
        dag = json.loads(path.read_text(encoding="utf-8"))
        return frozenset(n["task_id"] for n in dag.get("nodes", []))
    except (OSError, ValueError, KeyError, TypeError):
        return frozenset()


def load_direct_plan(path, repo_root=None) -> DirectMissionPlan:
    """The static plan, validated completely. Opens nothing else except,
    when `repo_root` is given, the AF-R14 DAG to name a historical id
    precisely in a refusal."""
    path = Path(path)
    doc = _read_json(path, "direct plan")
    repo_root = Path(repo_root) if repo_root is not None else None
    problems: list[str] = []

    def expect(field, value):
        if doc.get(field) != value:
            problems.append(
                f"{field} must be {value!r}, not {doc.get(field)!r}")

    expect("schema", SCHEMA)
    expect("milestone", MILESTONE)
    expect("avatar_id", AVATAR_ID)
    expect("lineage_id", LINEAGE_ID)
    expect("execution_mode", EXECUTION_MODE)
    expect("scheduler_authority", SCHEDULER_AUTHORITY)
    expect("intake_checkpoint_path", INTAKE_CHECKPOINT_PATH)
    for flag in ("broker_launch", "automatic_refill"):
        if doc.get(flag) is not False:
            problems.append(
                f"{flag} must be exactly false; {doc.get(flag)!r} would "
                f"claim an authority the quarantine withholds")
    tasks = doc.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        problems.append("tasks must be a non-empty list")
        tasks = []

    ids: list[str] = []
    deps: dict[str, tuple[str, ...]] = {}
    component_of: dict[str, str] = {}
    evidence_of: dict[str, str] = {}
    for row in tasks:
        if not isinstance(row, dict) or not isinstance(row.get("task_id"), str):
            problems.append(f"task row is malformed: {row!r}")
            continue
        tid = row["task_id"]
        if tid in deps:
            problems.append(f"duplicate task_id {tid!r}")
            continue
        raw = row.get("depends_on", [])
        if not isinstance(raw, list) or not all(isinstance(d, str) for d in raw):
            problems.append(f"{tid}: depends_on must be a list of ids")
            raw = []
        deps[tid] = tuple(raw)
        ids.append(tid)
        evidence = row.get("evidence")
        if evidence is not None:
            if not isinstance(evidence, str) or not evidence:
                problems.append(f"{tid}: evidence must be a path string")
            else:
                parts = PurePosixPath(evidence.replace("\\", "/")).parts
                if (not parts or parts[0] in ("..", "/")
                        or ".." in parts or ":" in parts[0]):
                    problems.append(
                        f"{tid}: evidence must be repo-relative: {evidence!r}")
                else:
                    evidence_of[tid] = evidence
        comp = row.get("component_id")
        if comp is not None:
            if not isinstance(comp, str) or not comp:
                problems.append(f"{tid}: component_id must be a string")
            elif comp in component_of.values():
                problems.append(f"component {comp!r} is claimed twice")
            else:
                component_of[tid] = comp

    r14 = _af_r14_ids(repo_root)
    known = set(ids)
    for tid, row_deps in deps.items():
        for dep in row_deps:
            if dep in r14:
                problems.append(
                    f"{tid} depends on {dep!r}, an AF-R14 node; AF-R14 is "
                    f"byte-preserved history and cannot satisfy this lineage")
            elif dep.startswith(HISTORICAL_PREFIXES):
                problems.append(
                    f"{tid} depends on {dep!r}, an r15a/historical node "
                    f"that cannot satisfy this lineage")
            elif dep == tid:
                problems.append(f"{tid} depends on itself (cycle)")
            elif dep not in known:
                problems.append(f"{tid} depends on unknown task {dep!r}")

    # Topological order over the declared sequence: every dependency
    # must precede its dependent, and any cycle is named.
    if not problems:
        seen: set[str] = set()
        for tid in ids:
            missing = [d for d in deps[tid] if d not in seen]
            if missing:
                problems.append(
                    f"{tid} is listed before its dependencies {missing}; "
                    f"the plan must be in dependency order (a cycle or "
                    f"a misordering)")
                break
            seen.add(tid)
        if problems:
            # distinguish a genuine cycle from a misordering
            state: dict[str, int] = {}

            def visit(node: str, stack: list) -> bool:
                if state.get(node) == 1:
                    return True
                if state.get(node) == 2:
                    return False
                state[node] = 1
                for d in deps.get(node, ()):
                    if visit(d, stack):
                        return True
                state[node] = 2
                return False

            if any(visit(t, []) for t in ids):
                problems.append("the dependency graph contains a cycle")

    final = doc.get("final_assembly_task_id")
    if final not in known:
        problems.append(
            f"final_assembly_task_id {final!r} is not a declared task")
    if problems:
        raise DirectMissionError(
            f"{path} is not a valid direct plan: " + "; ".join(problems[:6]))
    return DirectMissionPlan(
        milestone=doc["milestone"], avatar_id=doc["avatar_id"],
        lineage_id=doc["lineage_id"], execution_mode=doc["execution_mode"],
        scheduler_authority=doc["scheduler_authority"],
        broker_launch=False, automatic_refill=False,
        intake_checkpoint_path=doc["intake_checkpoint_path"],
        task_ids=tuple(ids),
        dependencies=MappingProxyType(dict(deps)),
        component_of=MappingProxyType(dict(component_of)),
        final_assembly_task_id=final,
        evidence_of=MappingProxyType(dict(evidence_of)))


def resolve_intake(repo_root, checkpoint_path=INTAKE_CHECKPOINT_PATH
                   ) -> IntakeResolution:
    """Reopen EXACTLY the selected intake. Never the newest directory."""
    repo_root = Path(repo_root)
    rel = PurePosixPath(str(checkpoint_path).replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise DirectMissionError(
            f"intake checkpoint must be a repo-relative path: {checkpoint_path!r}")
    sel_path = repo_root.joinpath(*rel.parts)
    selection = _read_json(sel_path, "intake selection")
    if selection.get("schema") != INTAKE_SELECTION_SCHEMA:
        raise DirectMissionError(
            f"intake selection schema must be {INTAKE_SELECTION_SCHEMA!r}, "
            f"not {selection.get('schema')!r}")
    record_rel = selection.get("intake_record_path")
    expected = selection.get("intake_record_sha256")
    if not isinstance(record_rel, str) or not isinstance(expected, str):
        raise DirectMissionError(
            "intake selection must name intake_record_path and "
            "intake_record_sha256")
    record_parts = PurePosixPath(record_rel.replace("\\", "/")).parts
    if not record_parts or record_parts[0] in ("..", "/") or ".." in record_parts:
        raise DirectMissionError(
            f"intake_record_path escapes the repository: {record_rel!r}")
    record_path = (Path(record_rel) if Path(record_rel).is_absolute()
                   else repo_root.joinpath(*record_parts))
    if not record_path.is_file():
        raise DirectMissionError(f"selected intake record is absent: {record_path}")
    actual = _sha256_file(record_path)
    if actual != str(expected).lower():
        raise DirectMissionError(
            f"selected intake record {record_path} hashes {actual}; the "
            f"selection names sha256 {expected}. The record changed, and a "
            f"changed intake is not the one this mission reconciled against.")
    record = _read_json(record_path, "intake record")
    if record.get("schema") != INTAKE_RECORD_SCHEMA:
        raise DirectMissionError(
            f"intake record schema must be {INTAKE_RECORD_SCHEMA!r}, not "
            f"{record.get('schema')!r}")
    rows = record.get("untracked")
    if not isinstance(rows, list):
        raise DirectMissionError("intake record has no untracked inventory")
    untracked = []
    for row in rows:
        if not isinstance(row, dict) or "path" not in row or "sha256" not in row:
            raise DirectMissionError(f"malformed untracked row: {row!r}")
        untracked.append((str(row["path"]), str(row["sha256"]).lower()))
    return IntakeResolution(
        selection_path=sel_path,
        selection_sha256=_sha256_file(sel_path),
        intake_record_path=record_path,
        intake_record_sha256=actual,
        repo_root=str(record.get("repo_root", "")),
        branch=str(record.get("branch", "")),
        git_sha=str(record.get("git_sha", "")),
        untracked=tuple(untracked))


# ---------------------------------------------------------------------
# DERIVED STATUS. Completion comes from the mission's evidence, joined --
# never from an empty scheduler.
#
# The scheduler's answer for this milestone is empty BY CONSTRUCTION:
# scheduler authority is UNRESOLVED and every direct step is projected
# DEFERRED, so the frontier has nothing startable, running, withheld or
# awaiting review. `verdict.decide()` falls through to "the board is
# finished; nothing is left to do" on exactly that board, and `af-lead`
# exited 0 on it with 19 of 25 tasks holding no evidence at all
# (record_not_live class `deferred_board_reads_as_finished`).
#
# So the Lead asks THIS instead. Three states, and only one is complete:
#
#   MISSION_INCOMPLETE            some task's required evidence is absent
#   MISSION_COMPLETION_UNJOINED   every locator exists, and no join has
#                                 confirmed that the bytes belong to this
#                                 lineage, are current and were accepted
#   MISSION_COMPLETE              every task's evidence exists AND the
#                                 join confirmed every one
#
# A present file is a RECORD. `assembled-pc.json` is the evidence of two
# different tasks; a stale file from a rejected candidate satisfies
# "exists" as well as an accepted one does. There is no committed join
# for direct-mission steps today, so the default join answers None --
# "no honest join exists" -- and the derivation reports UNJOINED rather
# than guessing COMPLETE.
# ---------------------------------------------------------------------

DIRECT_STATUS_SCHEMA = "af-lord-z-direct-status/1"

MISSION_INCOMPLETE = "MISSION_INCOMPLETE"
MISSION_COMPLETION_UNJOINED = "MISSION_COMPLETION_UNJOINED"
MISSION_COMPLETE = "MISSION_COMPLETE"
PRODUCT_STATES = (MISSION_INCOMPLETE, MISSION_COMPLETION_UNJOINED,
                  MISSION_COMPLETE)

EVIDENCE_ABSENT = "EVIDENCE_ABSENT"
EVIDENCE_PRESENT_UNJOINED = "EVIDENCE_PRESENT_UNJOINED"
EVIDENCE_JOINED = "EVIDENCE_JOINED"
EVIDENCE_REFUSED_BY_JOIN = "EVIDENCE_REFUSED_BY_JOIN"
NO_EVIDENCE_DECLARED = "NO_EVIDENCE_DECLARED"


def governing_plan(repo_root, milestone) -> DirectMissionPlan | None:
    """The direct plan, when it governs `milestone`; otherwise None.

    None is not an error: most milestones have no direct plan. A plan
    that EXISTS and does not load is an error, and it propagates -- an
    unreadable mission must not quietly fall back to the scheduler's
    answer, which is the reading this whole section exists to refuse.
    """
    path = Path(repo_root).joinpath(*PLAN_PATH.parts)
    if not path.is_file():
        return None
    try:
        declared = json.loads(path.read_text(encoding="utf-8")).get("milestone")
    except (OSError, ValueError) as exc:
        raise DirectMissionError(f"direct plan cannot be read: {exc}") from exc
    if str(declared or "").lower() != str(milestone or "").lower():
        return None
    return load_direct_plan(path, repo_root)


def _locator_present(path: Path, locator: str) -> bool:
    if locator.endswith("/"):
        return path.is_dir() and any(path.iterdir())
    return path.is_file()


def derive_direct_status(plan: DirectMissionPlan, repo_root,
                         join=None) -> dict:
    """What the direct mission's EVIDENCE says, and what it cannot say.

    `join(task_id, path) -> True | False | None` is the lineage /
    supersession / verdict join for one task's evidence. None (the
    default, and the only honest answer while no such join is written)
    means "not joined", which is not completion.
    """
    repo_root = Path(repo_root)
    rows, absent, unjoined, refused = [], [], [], []
    for tid in plan.task_ids:
        locator = plan.evidence_of.get(tid)
        if not locator:
            rows.append({"task_id": tid, "evidence": None,
                         "state": NO_EVIDENCE_DECLARED})
            unjoined.append(tid)
            continue
        path = repo_root.joinpath(*PurePosixPath(locator).parts)
        if not _locator_present(path, locator):
            state = EVIDENCE_ABSENT
            absent.append(tid)
        else:
            answer = join(tid, path) if join is not None else None
            if answer is True:
                state = EVIDENCE_JOINED
            elif answer is False:
                state = EVIDENCE_REFUSED_BY_JOIN
                refused.append(tid)
            else:
                state = EVIDENCE_PRESENT_UNJOINED
                unjoined.append(tid)
        rows.append({"task_id": tid, "evidence": locator, "state": state})

    if absent or refused:
        product = MISSION_INCOMPLETE
    elif unjoined:
        product = MISSION_COMPLETION_UNJOINED
    else:
        product = MISSION_COMPLETE

    if product == MISSION_COMPLETE:
        why = (f"all {len(plan.task_ids)} tasks have their evidence on disk "
               f"and the join confirmed every one")
    elif product == MISSION_INCOMPLETE:
        named = (absent + refused)[:6]
        why = (f"{len(absent)} of {len(plan.task_ids)} tasks have no required "
               f"evidence on disk" + (f" and {len(refused)} were refused by "
                                      f"the join" if refused else "")
               + ": " + ", ".join(named)
               + ("..." if len(absent) + len(refused) > len(named) else ""))
    else:
        why = (f"every evidence locator exists, but {len(unjoined)} of "
               f"{len(plan.task_ids)} are not joined to the current lineage "
               f"and a standing verdict; a file being present is a record, "
               f"not completion")

    return {
        "schema": DIRECT_STATUS_SCHEMA,
        "milestone": plan.milestone,
        "lineage_id": plan.lineage_id,
        "execution_mode": plan.execution_mode,
        "product_state": product,
        "complete": product == MISSION_COMPLETE,
        "why": why,
        "tasks": rows,
        "evidence_absent": absent,
        "evidence_unjoined": unjoined,
        "evidence_refused": refused,
        "join": "supplied" if join is not None else "none",
        "scheduler": {
            "authority": plan.scheduler_authority,
            "is_completion_evidence": False,
            "why": (f"scheduler authority is {plan.scheduler_authority} and "
                    f"every direct step is projected DEFERRED, so the "
                    f"frontier's board is empty by construction. An empty "
                    f"scheduler says nothing about completion."),
        },
    }
