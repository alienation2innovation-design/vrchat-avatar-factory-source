"""The task DAG the scheduler executes, and the frontier it launches.

A PLAN is a JSON document at `agents/plans/<plan-id>.json`. The LEAD
compiles Gary's handoff into one; this module never reads English. That
boundary is the point: an orchestrator that parses prose is an
orchestrator whose behaviour nobody can predict from a file, and the
whole reason this exists is that batch behaviour was invisible until
capacity had already sat idle for hours.

There is deliberately NO JSON-Schema file for a plan. `schema/` is
Lead-only, so the contract lives here in `validate_plan`, which returns
EVERY violation at once the way the rest of this fabric does.

WHAT THIS IS NOT
----------------
It is not `factory/avatar/depgraph.py`. That graph answers "is this
ARTIFACT stale relative to its inputs?" — a build-cache question about
files. This one answers "which TASKS may run right now?" — a scheduling
question about work and locks. Entangling them would make a mesh
rebuild and a worker launch the same edge, and they are not.

THE THREE FUNCTIONS
-------------------
`reconcile` derives state from real evidence — git, `agents/tasks/*.json`
`integration_status`, broker `task.state.json` — and never from what the
Lead remembers. Handoff recovery is its whole reason for existing, and
its hardest rule is that INTEGRATED work is never re-readied.

`ready` is dependency truth only: deps satisfied, state not terminal.

`frontier` is the maximum SAFE set, plus a named reason for every task
it did not choose. A deferred task is never silently dropped, because
"why is that slot idle?" must be answerable from a file rather than
guessed at.

SAFE HAVEN, AND WHY THE LOOP DOES NOT BREAK
--------------------------------------------
When a HEAVY task cannot fit, the loop CONTINUES rather than stopping.
A `break` there would leave the freed worker slot empty for the whole
cycle even though a LIGHT task behind it fits perfectly — a deferral
silently converted into an idle. `tests/unit/af/test_no_silent_idle.py`
asserts the refill happens in the SAME cycle rather than assuming it.

NAMED LOCKS ARE PER-AVATAR
---------------------------
`blender:zyvrax` and `blender:kairo` are DIFFERENT locks, each capacity
1. Two Zyvrax Blender writers may never run together; a Zyvrax and a
Kairo writer may, when measured headroom allows — which is the caller's
`heavy_slots` budget, not a global serialisation invented here. Nothing
is serialised merely because it shares an avatar: Zyvrax packaging does
not wait on the Unity SDK build.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import broker  # noqa: E402
import gitenv  # noqa: E402
import manifest as af  # noqa: E402

REPO_ROOT = af.REPO_ROOT
PLAN_SCHEMA_VERSION = "af-plan-0.1.0"
PLANS_DIR = "agents/plans"

PRIORITIES = ("P0", "P1", "P2", "P3")

STATES = (
    "READY", "RUNNING", "BLOCKED_DEPENDENCY", "BLOCKED_RESOURCE",
    "VERIFYING", "ACCEPTED", "PARTIAL", "REJECTED", "SUPERSEDED",
    "INTEGRATED", "WAITING_HUMAN",
)

#: States no reconcile and no frontier may move a task out of. INTEGRATED
#: is the load-bearing one: relaunching integrated work is how a lane
#: overwrites something already merged.
TERMINAL_STATES = ("ACCEPTED", "REJECTED", "SUPERSEDED", "INTEGRATED")

#: A dependency is satisfied only by these. PARTIAL deliberately does
#: NOT satisfy a dependant: half a mesh is not a mesh, and the caller
#: who wants it anyway edits the plan and says so.
SATISFYING_STATES = ("ACCEPTED", "INTEGRATED")

#: In flight. Not choosable, and not "unselected" either — the frontier
#: reports these separately so `not_chosen` means what it says.
IN_FLIGHT_STATES = ("RUNNING", "VERIFYING")

#: Not terminal, and still not the scheduler's to relaunch.
#:
#: A PARTIAL lane delivered some of its brief and named the rest. Its
#: branch is therefore AHEAD of its recorded base, which `wave.preflight`
#: refuses without `--relaunch` — so a scheduler that treated PARTIAL as
#: ready would generate the same refusal every cycle forever and call it
#: activity. Whether to relaunch, re-scope or split it is a Lead
#: decision, and the scheduler says so by name instead of churning.
LEAD_DECISION_STATES = ("PARTIAL",)

RESOURCE_CLASSES = ("LIGHT", "MEDIUM", "HEAVY")
READ_OR_WRITE = ("read", "write")

#: Backends the wave fabric can actually launch. Anything else is a
#: BACKEND_UNAVAILABLE at frontier time rather than a crash at spawn.
BACKENDS = ("claude", "cursor")

#: Every reason a ready task may be left behind. One of these, always.
NO_SAFE_WORK = "NO_SAFE_WORK"
RESOURCE_BLOCKED = "RESOURCE_BLOCKED"
BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"
HUMAN_BOUNDARY = "HUMAN_BOUNDARY"
BLOCKED_DEPENDENCY = "BLOCKED_DEPENDENCY"
NOT_CHOSEN_REASONS = (NO_SAFE_WORK, RESOURCE_BLOCKED, BACKEND_UNAVAILABLE,
                      HUMAN_BOUNDARY, BLOCKED_DEPENDENCY)

TASK_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{1,62}$"
LOCK_PATTERN = r"^[a-z][a-z0-9_]*:[a-z0-9][a-z0-9-]*$"

_PRIORITY_ORDER = {p: i for i, p in enumerate(PRIORITIES)}


class PlanError(Exception):
    """A plan that must not be executed (fail closed, reason included)."""

    def __init__(self, message, problems=None):
        super().__init__(message)
        self.problems = list(problems or [])


# ---------------------------------------------------------------------------
# Load / validate
# ---------------------------------------------------------------------------

def plans_dir(repo_root: Path = REPO_ROOT) -> Path:
    return Path(repo_root) / PLANS_DIR


def plan_path(plan_id: str, repo_root: Path = REPO_ROOT) -> Path:
    return plans_dir(repo_root) / f"{plan_id}.json"


def load_plan(plan_id: str, repo_root: Path = REPO_ROOT) -> dict:
    path = plan_path(plan_id, repo_root)
    if not path.is_file():
        known = sorted(p.stem for p in plans_dir(repo_root).glob("*.json")) \
            if plans_dir(repo_root).is_dir() else []
        raise PlanError(f"no plan {plan_id!r} (looked for {path}). "
                        f"Known plans: {', '.join(known) or 'none'}")
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise PlanError(f"{path} is not JSON: {exc}") from exc
    if plan.get("plan_id") != plan_id:
        raise PlanError(f"{path} declares plan_id {plan.get('plan_id')!r} "
                        f"but is named {plan_id!r}")
    return plan


def _is_str_list(value) -> bool:
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def validate_plan(plan) -> list[str]:
    """Every reason this plan must not be executed, at once. [] is go."""
    problems: list[str] = []
    if not isinstance(plan, dict):
        return [f"$: a plan is a JSON object, got {type(plan).__name__}"]
    if plan.get("schema_version") != PLAN_SCHEMA_VERSION:
        problems.append(f"$.schema_version: must be "
                        f"{PLAN_SCHEMA_VERSION!r}, got "
                        f"{plan.get('schema_version')!r}")
    if not isinstance(plan.get("plan_id"), str) \
            or not re.match(TASK_ID_PATTERN, plan.get("plan_id") or ""):
        problems.append(f"$.plan_id: must match {TASK_ID_PATTERN}")
    tasks = plan.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        return problems + ["$.tasks: must be a non-empty array"]

    ids: list[str] = []
    for i, t in enumerate(tasks):
        at = f"$.tasks[{i}]"
        if not isinstance(t, dict):
            problems.append(f"{at}: must be an object")
            continue
        tid = t.get("task_id")
        if not isinstance(tid, str) or not re.match(TASK_ID_PATTERN, tid):
            problems.append(f"{at}.task_id: must match {TASK_ID_PATTERN}, "
                            f"got {tid!r}")
        else:
            ids.append(tid)
            at = f"$.tasks[{tid}]"
        for key in ("avatar", "mission"):
            if not isinstance(t.get(key), str) or not t.get(key).strip():
                problems.append(f"{at}.{key}: required non-empty string")
        if t.get("priority") not in PRIORITIES:
            problems.append(f"{at}.priority: one of {PRIORITIES}, got "
                            f"{t.get('priority')!r}")
        if t.get("state") not in STATES:
            problems.append(f"{at}.state: one of {STATES}, got "
                            f"{t.get('state')!r}")
        if t.get("backend") not in BACKENDS:
            problems.append(f"{at}.backend: one of {BACKENDS}, got "
                            f"{t.get('backend')!r}")
        if t.get("read_or_write") not in READ_OR_WRITE:
            problems.append(f"{at}.read_or_write: one of {READ_OR_WRITE}, "
                            f"got {t.get('read_or_write')!r}")
        if not isinstance(t.get("human_boundary"), bool):
            problems.append(f"{at}.human_boundary: required boolean — a "
                            "task that needs Gary must say so explicitly")
        timeout = t.get("timeout")
        if not isinstance(timeout, int) or isinstance(timeout, bool) \
                or timeout <= 0:
            problems.append(f"{at}.timeout: required positive integer "
                            "(seconds)")
        for key in ("depends_on", "capabilities", "owned_paths",
                    "expected_outputs", "verification"):
            if not _is_str_list(t.get(key)):
                problems.append(f"{at}.{key}: required array of strings")
        for p in t.get("owned_paths") or []:
            if isinstance(p, str) and (p.startswith("/") or ":" in p
                                       or ".." in p.split("/")):
                problems.append(f"{at}.owned_paths: {p!r} must be a "
                                "repo-relative path")
        rp = t.get("resource_profile")
        if not isinstance(rp, dict):
            problems.append(f"{at}.resource_profile: required object with "
                            "'class' and 'locks'")
        else:
            if rp.get("class") not in RESOURCE_CLASSES:
                problems.append(f"{at}.resource_profile.class: one of "
                                f"{RESOURCE_CLASSES}, got {rp.get('class')!r}")
            locks = rp.get("locks")
            if not _is_str_list(locks):
                problems.append(f"{at}.resource_profile.locks: required "
                                "array of strings (may be empty)")
            else:
                for lock in locks:
                    if not re.match(LOCK_PATTERN, lock):
                        problems.append(
                            f"{at}.resource_profile.locks: {lock!r} must be "
                            f"'<resource>:<scope>' e.g. 'blender:zyvrax' — a "
                            "lock without a scope would serialise every "
                            "avatar against every other one")

    dupes = sorted({t for t in ids if ids.count(t) > 1})
    problems += [f"$.tasks: duplicate task_id {d!r}" for d in dupes]

    known = set(ids)
    for t in tasks:
        if not isinstance(t, dict):
            continue
        tid = t.get("task_id")
        for dep in t.get("depends_on") or []:
            if isinstance(dep, str) and dep not in known:
                problems.append(f"$.tasks[{tid}].depends_on: {dep!r} is not "
                                "a task in this plan")
            if dep == tid:
                problems.append(f"$.tasks[{tid}].depends_on: a task may not "
                                "depend on itself")
    problems += [f"$.tasks: dependency cycle {' -> '.join(c)}"
                 for c in _cycles(tasks)]
    return problems


def _cycles(tasks: list) -> list[list[str]]:
    """Every dependency cycle, as a path. A cycle means no task in it can
    ever become READY, and a scheduler would sit on it forever reporting
    BLOCKED_DEPENDENCY without saying the plan is unrunnable."""
    graph = {t.get("task_id"): [d for d in (t.get("depends_on") or [])
                                if isinstance(d, str)]
             for t in tasks if isinstance(t, dict)}
    found: list[list[str]] = []
    seen_cycles: set[tuple] = set()
    state: dict = {}

    def walk(node, path):
        if state.get(node) == "done":
            return
        if state.get(node) == "open":
            cycle = path[path.index(node):] + [node]
            key = tuple(sorted(cycle))
            if key not in seen_cycles:
                seen_cycles.add(key)
                found.append(cycle)
            return
        state[node] = "open"
        for dep in graph.get(node, []):
            if dep in graph:
                walk(dep, path + [node])
        state[node] = "done"

    for node in graph:
        walk(node, [])
    return found


def require_valid(plan) -> dict:
    problems = validate_plan(plan)
    if problems:
        raise PlanError("plan is not executable:\n  " + "\n  ".join(problems),
                        problems)
    return plan


def task_by_id(plan: dict, task_id: str) -> dict | None:
    for t in plan.get("tasks") or []:
        if isinstance(t, dict) and t.get("task_id") == task_id:
            return t
    return None


# ---------------------------------------------------------------------------
# reconcile — state from evidence, never from memory
# ---------------------------------------------------------------------------

def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo_root), *args],
                          capture_output=True, text=True, timeout=120,
                          env=gitenv.git_env())


def gather_evidence(plan: dict, repo_root: Path = REPO_ROOT) -> dict:
    """What the repo says about each task, read fresh.

    Three independent witnesses, in the order they are trusted:

      1. the committed manifest's `integration_status` — the Lead's own
         recorded decision, and the only thing that says INTEGRATED;
      2. `completion_commit` plus git ancestry — merged into HEAD is
         integration whether or not anybody updated a field;
      3. broker `task.state.json` — running, finished, failed, cleaned.

    Returns `{task_id: {...}}`. Missing evidence is `None`, never a
    default: a task the repo has never heard of must not read as done.
    """
    evidence: dict[str, dict] = {}
    for t in plan.get("tasks") or []:
        if not isinstance(t, dict):
            continue
        tid = t.get("task_id")
        row = {"manifest": None, "integration_status": None,
               "completion_commit": None, "merged": None,
               "broker_status": None, "problems": []}
        evidence[tid] = row
        try:
            m, _path = broker.load_task(tid, repo_root)
        except (broker.BrokerError, af.TaskManifestError, OSError,
                ValueError) as exc:
            row["problems"].append(f"manifest: {exc}")
            m = None
        if m is not None:
            row["manifest"] = m
            row["integration_status"] = m.get("integration_status")
            row["completion_commit"] = m.get("completion_commit")
            try:
                state = broker.read_state(m, repo_root)
            except (OSError, ValueError) as exc:
                state = None
                row["problems"].append(f"broker state: {exc}")
            if state is not None:
                row["broker_status"] = state.get("status")
                row["completion_commit"] = row["completion_commit"] or \
                    (state.get("completion") or {}).get("commit")
        commit = row["completion_commit"]
        if commit:
            proc = _git(repo_root, "merge-base", "--is-ancestor", commit,
                        "HEAD")
            row["merged"] = proc.returncode == 0
    return evidence


def _e0_quarantined(task_id, repo_root) -> bool:
    """True when this lane's COMMITTED manifest puts it under E0.

    A lane with no committed manifest is NOT quarantined: refusing there
    would strand every historical row whose manifest predates the
    convention, which is an outage rather than a quarantine.
    """
    from factory.fidelity import e0quarantine
    from factory.fidelity.identity import FidelityRefused
    try:
        return (e0quarantine.manifest_version(repo_root, task_id)
                == e0quarantine.V2_MANIFEST)
    except FidelityRefused:
        return False


def reconcile(plan: dict, repo_root: Path = REPO_ROOT,
              evidence: dict | None = None) -> dict:
    """Rebuild every task's state from evidence. Returns a NEW plan.

    HANDOFF RECOVERY IS THE POINT. A Lead resuming after a context
    handoff knows nothing; the repo knows everything. So this reads the
    repo and overwrites what the plan file claims.

    THE ONE RULE THAT IS NOT NEGOTIABLE: work the repo says is
    INTEGRATED is never moved back to READY. A relaunched integrated
    lane would be handed a branch above its own merged work and would
    either refuse at `broker finish` or, worse, redo it.
    """
    require_valid(plan)
    ev = gather_evidence(plan, repo_root) if evidence is None else evidence
    out = json.loads(json.dumps(plan))       # never mutate the caller's dict
    transitions: list[dict] = []

    by_id = {t["task_id"]: t for t in out["tasks"]}

    # Pass 1 — evidence-driven states, independent of dependencies.
    for t in out["tasks"]:
        tid = t["task_id"]
        row = ev.get(tid) or {}
        before = t["state"]
        after = before
        why = None

        integration_claimed = (row.get("integration_status") == "integrated"
                               or row.get("merged") is True)
        if integration_claimed and _e0_quarantined(tid, repo_root):
            # NEITHER ROUTE MAY INTEGRATE A QUARANTINED LANE. One is a
            # manifest field the lane's own tooling writes; the other is
            # merge ancestry, which says the commit landed and says
            # nothing at all about whether it may be used.
            after, why = before, (
                "E0 is quarantined: neither integration_status nor a merged "
                "completion commit may move this lane to INTEGRATED, because "
                "neither of them is a disposition")
        elif integration_claimed:
            after, why = "INTEGRATED", (
                "manifest integration_status is 'integrated'"
                if row.get("integration_status") == "integrated"
                else f"completion commit {str(row.get('completion_commit'))[:12]}"
                     " is an ancestor of HEAD")
        elif row.get("integration_status") == "rejected":
            after, why = "REJECTED", "manifest integration_status is 'rejected'"
        elif before in TERMINAL_STATES:
            after, why = before, "already terminal; evidence adds nothing"
        elif row.get("completion_commit"):
            after, why = "VERIFYING", (
                f"lane committed {str(row['completion_commit'])[:12]} but it "
                "is not merged; it must be collected and verified")
        elif row.get("broker_status") == "running":
            after, why = "RUNNING", "broker state is 'running'"
        elif row.get("broker_status") == "failed":
            after, why = "REJECTED", "broker state is 'failed'"
        elif before in IN_FLIGHT_STATES and row.get("broker_status") in (
                None, "prepared", "cleaned"):
            # Claimed to be in flight, and nothing on disk agrees. Fall
            # back to a schedulable state rather than holding a slot for
            # a worker that is not there.
            after, why = "READY", (
                f"plan said {before} but broker says "
                f"{row.get('broker_status')!r}; no live lane")

        if after != before:
            transitions.append({"task_id": tid, "from": before, "to": after,
                                "why": why})
        t["state"] = after
        t["_evidence"] = {k: v for k, v in row.items() if k != "manifest"}

    # Pass 2 — dependency + human boundary, over the reconciled states.
    for t in out["tasks"]:
        if t["state"] in TERMINAL_STATES or t["state"] in IN_FLIGHT_STATES:
            continue
        before = t["state"]
        unmet = [d for d in t["depends_on"]
                 if (by_id.get(d) or {}).get("state") not in SATISFYING_STATES]
        if unmet:
            after = "BLOCKED_DEPENDENCY"
            why = f"waiting on {', '.join(sorted(unmet))}"
        elif t["human_boundary"]:
            after = "WAITING_HUMAN"
            why = "human_boundary: Gary is the gate, never the scheduler"
        else:
            after = "READY"
            why = "dependencies satisfied"
        if after != before:
            transitions.append({"task_id": t["task_id"], "from": before,
                                "to": after, "why": why})
        t["state"] = after

    out["transitions"] = transitions
    return out


# ---------------------------------------------------------------------------
# ready / frontier
# ---------------------------------------------------------------------------

def ready(plan: dict) -> list[dict]:
    """Tasks whose dependencies are satisfied and which are not terminal,
    not in flight, and not parked at a human boundary. Dependency truth
    only — resources are the frontier's job."""
    by_id = {t["task_id"]: t for t in plan.get("tasks") or []}
    out = []
    for t in plan.get("tasks") or []:
        if t.get("state") in TERMINAL_STATES \
                or t.get("state") in IN_FLIGHT_STATES \
                or t.get("state") in LEAD_DECISION_STATES:
            continue
        if t.get("human_boundary"):
            continue
        if any((by_id.get(d) or {}).get("state") not in SATISFYING_STATES
               for d in t.get("depends_on") or []):
            continue
        out.append(t)
    return out


def _sort_key(t: dict, order: dict) -> tuple:
    return (_PRIORITY_ORDER.get(t.get("priority"), len(PRIORITIES)),
            order.get(t["task_id"], 0), t["task_id"])


def _overlaps(a: str, b: str) -> bool:
    """Repo-relative path containment, either direction."""
    aa = a.rstrip("/") + "/"
    bb = b.rstrip("/") + "/"
    return aa == bb or aa.startswith(bb) or bb.startswith(aa)


def _path_clash(task: dict, holder: dict) -> str | None:
    for pa in task.get("owned_paths") or []:
        for pb in holder.get("owned_paths") or []:
            if _overlaps(pa, pb):
                return (f"owned path {pa!r} overlaps {holder['task_id']}'s "
                        f"{pb!r}; two lanes may never write the same path")
    return None


def _capacity_int(capacity: dict, key: str, default: int) -> int:
    value = capacity.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return default
    return value


def frontier(plan: dict, capacity: dict) -> dict:
    """The maximum SAFE set to launch now, and why everything else waits.

    `capacity` is a budget the CALLER computed from measurements — this
    module never probes hardware, and `capacity.py` never decides
    policy. Keys read here:

        worker_slots     total concurrent workers allowed
        live_workers     how many are already running
        heavy_slots      how many HEAVY tasks may run at once
        live_heavy       how many HEAVY tasks are already running
        backends         {"claude": bool, "cursor": bool}
        locks_held       {"blender:zyvrax": "z-a-zyvrax-master"} held by
                         lanes this plan does not know about

    Every non-terminal task that is not chosen and not already in flight
    appears in `not_chosen` with exactly one reason from
    `NOT_CHOSEN_REASONS`. A task is never silently dropped.
    """
    tasks = [t for t in plan.get("tasks") or [] if isinstance(t, dict)]
    order = {t["task_id"]: i for i, t in enumerate(tasks)}
    by_id = {t["task_id"]: t for t in tasks}

    backends = capacity.get("backends") or {}
    worker_slots = _capacity_int(capacity, "worker_slots", 0)
    live_workers = _capacity_int(capacity, "live_workers", 0)
    heavy_slots = _capacity_int(capacity, "heavy_slots", 0)
    live_heavy = _capacity_int(capacity, "live_heavy", 0)

    free_slots = max(worker_slots - live_workers, 0)
    free_heavy = max(heavy_slots - live_heavy, 0)

    in_flight = [t for t in tasks if t.get("state") in IN_FLIGHT_STATES]
    in_flight_ids = {t["task_id"] for t in in_flight}

    # Locks and paths already spoken for: by lanes in flight in THIS
    # plan, plus anything the caller says is held outside it.
    locks_held: dict[str, str] = dict(capacity.get("locks_held") or {})
    for t in in_flight:
        for lock in (t.get("resource_profile") or {}).get("locks") or []:
            locks_held.setdefault(lock, t["task_id"])

    candidates = ready(plan)
    candidate_ids = {t["task_id"] for t in candidates}

    chosen: list[dict] = []
    not_chosen: list[dict] = []

    def defer(task, reason, detail):
        not_chosen.append({"task_id": task["task_id"], "reason": reason,
                           "detail": detail,
                           "priority": task.get("priority"),
                           "avatar": task.get("avatar")})

    # Everything ready-adjacent but not a candidate, with its reason.
    for t in tasks:
        if t.get("state") in TERMINAL_STATES \
                or t["task_id"] in in_flight_ids \
                or t["task_id"] in candidate_ids:
            continue
        if t.get("human_boundary"):
            defer(t, HUMAN_BOUNDARY,
                  "this task ends at Gary; a scheduler may prepare it and "
                  "may never decide it")
            continue
        unmet = [d for d in t.get("depends_on") or []
                 if (by_id.get(d) or {}).get("state") not in SATISFYING_STATES]
        if unmet:
            defer(t, BLOCKED_DEPENDENCY,
                  f"waiting on {', '.join(sorted(unmet))}")
            continue
        if t.get("state") in LEAD_DECISION_STATES:
            defer(t, NO_SAFE_WORK,
                  f"state {t.get('state')!r}: its branch is ahead of its "
                  "base, so relaunching is a Lead decision (--relaunch), "
                  "never a scheduler's")
            continue
        defer(t, NO_SAFE_WORK,
              f"state {t.get('state')!r} is neither terminal, in flight, "
              "nor schedulable")

    # The frontier proper. NOTE THE ABSENCE OF `break`: a task that does
    # not fit defers and the loop CONTINUES, so a lighter task behind a
    # deferred heavy one takes the freed slot in this same cycle.
    for t in sorted(candidates, key=lambda x: _sort_key(x, order)):
        profile = t.get("resource_profile") or {}
        klass = profile.get("class")
        locks = list(profile.get("locks") or [])
        backend = t.get("backend")

        if not backends.get(backend, False):
            defer(t, BACKEND_UNAVAILABLE,
                  f"backend {backend!r} is not available this cycle")
            continue

        clash = None
        for holder in chosen + in_flight:
            clash = _path_clash(t, holder)
            if clash:
                break
        if clash:
            defer(t, RESOURCE_BLOCKED, clash)
            continue

        taken = [lock for lock in locks if lock in locks_held]
        if taken:
            defer(t, RESOURCE_BLOCKED,
                  "; ".join(f"lock {lock!r} is held by "
                            f"{locks_held[lock]}" for lock in taken))
            continue

        if free_slots <= 0:
            defer(t, RESOURCE_BLOCKED,
                  f"no free worker slot ({live_workers} live of "
                  f"{worker_slots})")
            continue

        if klass == "HEAVY" and free_heavy <= 0:
            # Deferred WITHOUT consuming a worker slot — that slot is
            # what Safe Haven refills below.
            defer(t, RESOURCE_BLOCKED,
                  f"HEAVY and measured headroom allows {heavy_slots} "
                  f"concurrent heavy task(s), {live_heavy} already running")
            continue

        chosen.append(t)
        free_slots -= 1
        if klass == "HEAVY":
            free_heavy -= 1
        for lock in locks:
            locks_held[lock] = t["task_id"]

    return {
        "chosen": [t["task_id"] for t in chosen],
        "chosen_tasks": chosen,
        "not_chosen": sorted(not_chosen,
                             key=lambda r: (_PRIORITY_ORDER.get(
                                 r["priority"], 9), r["task_id"])),
        "in_flight": [t["task_id"] for t in in_flight],
        "locks_held": locks_held,
        "slots": {"worker_slots": worker_slots,
                  "live_workers": live_workers,
                  "free_after": free_slots,
                  "heavy_slots": heavy_slots,
                  "live_heavy": live_heavy,
                  "free_heavy_after": free_heavy},
    }


# ---------------------------------------------------------------------------
# Termination: what a plan is actually waiting on (transitive)
# ---------------------------------------------------------------------------

PLAN_COMPLETE = "plan_complete"
WORKING = "working"                      # something is in flight, ready, or waiting on a resource/backend: keep cycling (bounded)
HUMAN_ONLY = "human_boundary"            # every remaining task is transitively blocked on a task that ends at Gary
LEAD_NEEDED = "lead_decision_needed"     # a dependency was rejected/superseded, a branch needs --relaunch, or a cycle: NOT complete, NOT a human boundary


def termination(plan: dict) -> dict:
    """Why a plan would or would not stop, from the ACTUAL task states and dependency graph.

    BLOCKED_DEPENDENCY and NO_SAFE_WORK are never completion or a human boundary on their own: a task blocked on a dependency inherits that dependency's situation
    (in flight/ready/resource-waiting = WORKING; rejected/cyclic/lead-decision = LEAD_NEEDED; ends at Gary = HUMAN_ONLY).  Resource or backend unavailability is only ever a
    waiting state (the caller bounds the wait)."""
    tasks = [t for t in plan.get("tasks") or [] if isinstance(t, dict)]
    by_id = {t["task_id"]: t for t in tasks}
    memo: dict[str, str] = {}

    def klass(tid: str, stack: tuple = ()) -> str:
        if tid in memo:
            return memo[tid]
        t = by_id.get(tid)
        if t is None:
            return "dead"                                     # an unknown dependency can never be satisfied
        if tid in stack:
            return "cycle"
        st = t.get("state")
        if st in SATISFYING_STATES:
            return "done"
        if st in TERMINAL_STATES:
            return "dead"                                     # REJECTED / SUPERSEDED: never satisfies a dependent
        if st in IN_FLIGHT_STATES:
            out = "working"
        elif t.get("human_boundary") or st == "WAITING_HUMAN":
            out = "human"
        else:
            unmet = [d for d in t.get("depends_on") or [] if klass(d, stack + (tid,)) != "done"]
            if not unmet:
                out = "lead" if st in LEAD_DECISION_STATES else "working"
            else:
                kinds = {klass(d, stack + (tid,)) for d in unmet}
                if kinds & {"dead", "cycle", "lead"}:
                    out = "lead"
                elif kinds & {"working"}:
                    out = "working"
                else:
                    out = "human"
        memo[tid] = out
        return out

    kinds = {t["task_id"]: klass(t["task_id"]) for t in tasks}
    live = {k: v for k, v in kinds.items() if v != "done" and by_id[k].get("state") not in TERMINAL_STATES}
    vals = set(live.values())
    if not live:
        state = PLAN_COMPLETE
    elif vals & {"working"}:
        state = WORKING
    elif vals & {"lead"}:
        state = LEAD_NEEDED
    else:
        state = HUMAN_ONLY
    return {"state": state, "tasks": live}


# ---------------------------------------------------------------------------
# The audit Gary asked for by name
# ---------------------------------------------------------------------------

def no_silent_idle(plan: dict, capacity: dict,
                   result: dict | None = None) -> list[dict]:
    """Violations of the one rule: capacity plus safe ready work must
    never produce an empty frontier.

    Returns [] when the scheduler behaved. Anything else is an
    ORCHESTRATOR DEFECT — not a warning, not a note. The scheduler
    writes this into `fleet.json` every cycle and the unit suite fails
    the build on it, because the failure mode it catches is invisible:
    an idle machine looks exactly like a busy one from outside, and
    nobody investigates an orchestrator for being cautious.
    """
    result = frontier(plan, capacity) if result is None else result
    slots = result["slots"]

    # AFTER allocation, not before. Nine ready lanes and six slots leaves
    # three deferred, and that is a full machine rather than an idle one;
    # reading the free count at cycle START would call a maximal frontier
    # a defect and make this audit noise nobody would keep.
    free = max(slots.get("free_after",
                         slots["worker_slots"] - slots["live_workers"]), 0)
    violations: list[dict] = []

    if free <= 0:
        return violations

    # Anything deferred for lack of a worker slot while slots were free.
    for row in result["not_chosen"]:
        if row["reason"] == RESOURCE_BLOCKED \
                and "no free worker slot" in (row["detail"] or ""):
            violations.append({
                "task_id": row["task_id"],
                "what": "deferred for a worker slot while slots were free",
                "detail": row["detail"], "free_slots": free})

    if result["chosen"]:
        return violations

    # An empty frontier with free slots is only honest when every ready
    # task has a reason that is NOT about worker slots.
    for t in ready(plan):
        row = next((r for r in result["not_chosen"]
                    if r["task_id"] == t["task_id"]), None)
        if row is None:
            violations.append({
                "task_id": t["task_id"],
                "what": "ready, not chosen, and given no reason at all",
                "detail": "every unselected task must carry exactly one of "
                          f"{NOT_CHOSEN_REASONS}",
                "free_slots": free})
    return violations


def reasons_are_complete(plan: dict, result: dict) -> list[str]:
    """Every non-terminal, non-in-flight task is either chosen or carries
    exactly one known reason. A bookkeeping check, kept separate from
    `no_silent_idle` so a missing REASON and a missing LAUNCH are
    distinguishable failures."""
    problems: list[str] = []
    accounted = set(result["chosen"]) | set(result["in_flight"])
    seen: dict[str, int] = {}
    for row in result["not_chosen"]:
        seen[row["task_id"]] = seen.get(row["task_id"], 0) + 1
        if row["reason"] not in NOT_CHOSEN_REASONS:
            problems.append(f"{row['task_id']}: unknown reason "
                            f"{row['reason']!r}")
    for tid, n in seen.items():
        if n > 1:
            problems.append(f"{tid}: {n} reasons; exactly one is required")
    for t in plan.get("tasks") or []:
        if t.get("state") in TERMINAL_STATES:
            continue
        tid = t["task_id"]
        if tid not in accounted and tid not in seen:
            problems.append(f"{tid}: neither chosen, in flight, nor given a "
                            "reason")
    return problems


def summarise(plan: dict) -> dict:
    counts: dict[str, int] = {}
    for t in plan.get("tasks") or []:
        counts[t.get("state")] = counts.get(t.get("state"), 0) + 1
    return counts
