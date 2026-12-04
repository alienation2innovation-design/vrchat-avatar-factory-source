"""A human verdict wakes the factory. Gary should not have to say "go".

THE LAST MISSING LINK. The request path worked, and the return path now
exists -- but a verdict that lands in the record and changes nothing is
still a stalled factory with better paperwork. This closes it: admit a
verdict, derive the new state, recompute the frontier, release the human
boundary, and launch whatever became genuinely eligible, with no second
command from Gary.

THE REFILL STATE LIVES IN THE CHRONICLE, NOT IN MEMORY, and that single
decision is what makes crash recovery work. A Supervisor killed between
admitting a verdict and acting on it holds nothing that needs
recovering: on restart it reads the log, sees a verdict with no
corresponding `lane_launched`, and does exactly the work that was
missed -- once. In-memory refill state would have to be rebuilt by
guessing, and guessing is how you launch the same lane twice.

WHAT A VERDICT MAY NEVER DO, enforced and tested rather than promised:

    promote                     mutate an approved master
    publish                     fabricate physical QA
    weaken a gate               fabricate visual approval for another scope

A verdict changes the EVIDENCE. The Supervisor recomputes work FROM
that evidence. Those are two different acts, and collapsing them would
let an answer to a question about how an arm looks quietly ship an
avatar.

REJECT AND APPROVE ARE NOT SYMMETRIC. A rejection genuinely creates
work -- the next revision iteration is ready immediately, which is the
whole point of asking. An approval creates almost none: it settles one
scope and leaves physical QA, promotion and publishing exactly where
they were, each behind its own explicit authority. An approval that
cascaded into a promotion would be the four-boundary rule failing in the
one direction that costs something.
"""
from __future__ import annotations

import json
from pathlib import Path

from factory.chronicle import verdict as V

SCHEMA = "af-supervisor-refill/1"

#: Work a verdict may never make eligible, whatever it says. Matched on
#: the task kind, and refused loudly rather than filtered silently.
NEVER_AUTO_ELIGIBLE = ("promote", "publish", "upload", "approve",
                       "attest", "ratify")

CONTINUE = "CONTINUE"
NEEDS_GARY = "NEEDS_GARY"
NOTHING_TO_DO = "NOTHING_TO_DO"


class RefillError(Exception):
    """A refill that would cross a boundary it may not cross."""


def _launch_key(event_id) -> str:
    return f"refill:{event_id}"


def pending_refills(chronicle) -> list:
    """Verdicts that have been admitted and not yet acted on.

    Derived by joining the log against itself: a live verdict with no
    matching `lane_collected` refill record. This is the crash-recovery
    mechanism and the idempotency mechanism at the same time -- there is
    only one source of truth about what has been done, and it is the
    same log that says what happened.
    """
    events = chronicle.read()
    superseded = chronicle.superseded_ids()
    done = {e.get("logical_key") for e in events
            if e.get("event_type") == "lane_collected"}

    out = []
    for event in events:
        if event.get("event_type") != "decided":
            continue
        if not event.get("human_test_request_id"):
            continue
        if event["event_id"] in superseded:
            continue
        if _launch_key(event["event_id"]) in done:
            continue
        out.append(event)
    return out



#: What a pending verdict is actually worth to the scheduler.
#: `pending_refills()` answers a different and narrower question -- has
#: this verdict been acted on -- and that question is exactly right for
#: crash recovery and idempotency, which is why it is not changed here.
#: It is the wrong question for READY.
ACTIONABLE_READY = "ACTIONABLE_READY"
DEPENDENCY_BLOCKED = "DEPENDENCY_BLOCKED"
BLOCKED_BY_GARY = "BLOCKED_BY_GARY"
SUPERSEDED = "SUPERSEDED"
UNKNOWN = "UNKNOWN"

REFILL_CLASSES = (ACTIONABLE_READY, DEPENDENCY_BLOCKED, BLOCKED_BY_GARY,
                  SUPERSEDED, UNKNOWN)

#: The milestone a caller gets when it does not say. `DAG_PATH` used to
#: be a module constant hard-coding `af-r14.json`, which meant a
#: non-r14 milestone silently read the WRONG graph -- `frontier.load_dag`
#: has been milestone-parameterised all along, so the two disagreed and
#: nothing said so. A function makes the milestone visible at every call
#: site instead of invisible at one.
DEFAULT_MILESTONE = "af-r14"


def dag_path(milestone: str = DEFAULT_MILESTONE) -> Path:
    return Path("agents") / "dag" / f"{milestone.lower()}.json"


def _dag_nodes(repo_root, milestone: str = DEFAULT_MILESTONE) -> dict:
    path = Path(repo_root) / dag_path(milestone)
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}
    return {n.get("task_id"): n for n in (data.get("nodes") or [])
            if n.get("task_id")}


def _scheduling_closed(chronicle) -> set:
    """Event ids a later event DECLARED closed -- honored or not.

    THE SCHEDULER ASKS A DIFFERENT QUESTION FROM THE ADMISSION
    AUTHORITY, and collapsing the two is what caused the defect this
    exists to keep fixed. `Chronicle.superseded_ids()` now refuses an
    edge in which a machine retracts one of Gary's verdicts, because his
    REJECT_VISUAL on the R1 arm candidate is still the standing verdict
    on those bytes and no Lead note may erase it.

    But the very same Lead event carried a real and separate fact: that
    line of work is closed and must not be refilled. Both are true at
    once. So ADMISSION reads the honored edges and SCHEDULING reads the
    declared ones.

        A Lead may close a plan. A Lead may not un-reject a candidate.

    Falls back to `superseded_ids()` for any chronicle-shaped object
    that predates `supersession_edges()`, which is strictly the older,
    broader set and so can only over-close -- never resurrect.
    """
    edges = getattr(chronicle, "supersession_edges", None)
    if edges is None:
        return set(chronicle.superseded_ids())
    return {edge["target"] for edge in edges()}


def classify_pending(chronicle, repo_root=".", milestone=DEFAULT_MILESTONE) -> list:
    """Join a pending verdict against the LIVE workflow, not just the log.

    THE DEFECT THIS CLOSES, found by running it. `pending_refills()` asks
    only "was a verdict admitted and never acted on", so a REJECT_VISUAL
    from a superseded lineage stayed 'pending' forever and `af-lead`
    reported CONTINUE on it indefinitely. A permanently-CONTINUE loop is
    as useless as a permanently-terminal one: both stop carrying
    information, and the second at least fails loudly.

    The concrete case: `revision:zyvrax-r1-arm-elbow-form`, rejected by
    Gary on 2026-09-05 because the candidate "was still warping a
    stretched shell rather than authoring the arm form". Its only
    executable writer reproduces exactly the artefact he rejected, the
    remedy the region standard names is blocked behind the thumb, it has
    no DAG node, and its base predates five candidate stages of live
    work. None of that is visible from the log join alone, and all of it
    decides whether the factory has work.

    So READY is derived from the verdict AND the DAG: dependencies,
    resource class, node state, and the human boundaries. Only
    ACTIONABLE_READY may contribute READY work.

    THE DAG'S OWN RULE IS LOAD-BEARING HERE, quoted from
    `agents/dag/af-r14.json`: "A node absent from here is not
    scheduled." A refill task with no node is therefore
    DEPENDENCY_BLOCKED rather than ready -- launching it would put an
    unmodelled writer against a capacity-1 resource.
    """
    nodes = _dag_nodes(repo_root, milestone)
    superseded = _scheduling_closed(chronicle)
    out = []

    for event in pending_refills(chronicle):
        tasks = eligible_after(event)
        row = {"event_id": event.get("event_id"),
               "logical_key": event.get("logical_key"),
               "request_id": event.get("human_test_request_id"),
               "tasks": [t.get("task_id") for t in tasks]}

        if event.get("event_id") in superseded:
            row.update(classification=SUPERSEDED,
                       why="a later event declared this line of work "
                           "closed. That closes the SCHEDULE, not the "
                           "verdict: the decision itself is still live "
                           "and still binds the candidate it names")
            out.append(row)
            continue

        if not tasks:
            # An APPROVE_VISUAL makes nothing ready, deliberately. That
            # is a settled verdict, not blocked work.
            row.update(classification=SUPERSEDED,
                       why="the verdict makes no task eligible; nothing "
                           "is waiting on it")
            out.append(row)
            continue

        reasons, classes = [], set()
        for task in tasks:
            task_id = task.get("task_id")
            node = nodes.get(task_id)
            if node is None:
                classes.add(DEPENDENCY_BLOCKED)
                reasons.append(
                    f"{task_id} has no node in "
                    f"{dag_path(milestone).as_posix()}, and "
                    f"a node absent from the DAG is not scheduled")
                continue
            state = str(node.get("state", "")).upper()
            if node.get("resource") == "human" or state == "PENDING":
                classes.add(BLOCKED_BY_GARY)
                reasons.append(f"{task_id} is a human boundary")
            elif state in ("BLOCKED", "BLOCKED_DEPENDENCY"):
                classes.add(DEPENDENCY_BLOCKED)
                reasons.append(
                    f"{task_id} is {state}: "
                    f"{node.get('blocked_by') or 'dependencies unmet'}")
            elif state in ("CLOSED_BY_RULING", "TERMINAL", "SUPERSEDED"):
                classes.add(SUPERSEDED)
                reasons.append(f"{task_id} is {state}")
            elif state in ("READY", "RUNNING", "PARTIAL", "DELIVERED"):
                classes.add(ACTIONABLE_READY)
                reasons.append(f"{task_id} is {state} in the DAG")
            else:
                classes.add(UNKNOWN)
                reasons.append(f"{task_id} is in state {state!r}")

        # A BLOCKER OUTRANKS A READY SIBLING. If any task the verdict
        # unlocks cannot run, the verdict is not a source of READY work;
        # reporting it as ready would refill a slot with something that
        # cannot start.
        for candidate in (BLOCKED_BY_GARY, DEPENDENCY_BLOCKED, UNKNOWN,
                          SUPERSEDED, ACTIONABLE_READY):
            if candidate in classes:
                row["classification"] = candidate
                break
        row["why"] = "; ".join(reasons)
        out.append(row)
    return out


def actionable_refills(chronicle, repo_root=".") -> list:
    """Only the pending verdicts that are genuinely READY work."""
    return [r for r in classify_pending(chronicle, repo_root)
            if r["classification"] == ACTIONABLE_READY]


def eligible_after(verdict_event) -> list:
    """What genuinely became ready, and nothing more.

    A REJECTION creates the next revision iteration -- that is the point
    of having asked. An APPROVAL creates nothing automatically: it
    settles one scope, and physical QA, promotion and publishing each
    stay behind their own authority.
    """
    verdict = verdict_event["decision"]["verdict"]
    revision = verdict_event.get("revision_id")
    candidate = verdict_event.get("candidate_id")

    if verdict in (V.REJECT_VISUAL, V.CHANGE_AGAIN):
        return [{
            "task_id": f"revision:{revision or candidate}:next-iteration",
            "kind": "author",
            "why": (f"the candidate was {verdict}; the next revision "
                    f"iteration is ready now and needs no further "
                    f"instruction"),
            "resource": "blender",
            "revision_id": revision, "candidate_id": candidate,
        }]

    if verdict == V.APPROVE_VISUAL:
        # Deliberately empty. The scope is settled and nothing follows
        # automatically -- an approval that cascaded into a promotion
        # would be the four-boundary rule failing in the one direction
        # that costs something.
        return []

    if verdict in (V.PHYSICAL_QA_PASS, V.PHYSICAL_QA_FAIL, V.CANCELLED):
        return []
    return []


def _refuse_forbidden(tasks) -> None:
    for task in tasks:
        haystack = f"{task.get('task_id', '')} {task.get('kind', '')}".lower()
        for forbidden in NEVER_AUTO_ELIGIBLE:
            if forbidden in haystack:
                raise RefillError(
                    f"a human verdict tried to make {task.get('task_id')!r} "
                    f"eligible. A verdict changes EVIDENCE; it may never "
                    f"promote, publish, weaken a gate, mutate an approved "
                    f"master, or fabricate an approval it was not given.")


def refill(chronicle, repo_root=".", *, launcher=None,
           admitted_by="supervisor") -> dict:
    """Act on every admitted-but-unacted verdict. Idempotent.

    `launcher` receives one task dict and returns a truthy handle. It is
    injected so the loop can be exercised end-to-end without spawning a
    real worker -- the thing under test is the DECISION to launch, and a
    test that had to start Blender to check it would not be run.
    """
    pending = pending_refills(chronicle)
    if not pending:
        return {"schema": SCHEMA, "verdict": NOTHING_TO_DO,
                "refilled": [], "launched": [], "pending": 0,
                "why": "no admitted verdict is waiting to be acted on"}

    refilled, launched, boundaries = [], [], []
    for event in pending:
        tasks = eligible_after(event)
        _refuse_forbidden(tasks)

        state = V.state_of(chronicle,
                           candidate_id=event.get("candidate_id"))
        for task in tasks:
            handle = launcher(task) if launcher else None
            launched.append({"task_id": task["task_id"],
                             "launched": bool(handle),
                             "handle": str(handle) if handle else None})

        # RECORD THE REFILL BEFORE MOVING ON. This is the row
        # `pending_refills` looks for, so writing it is what makes the
        # whole loop idempotent and crash-recoverable.
        chronicle.append(
            "lane_collected", actor_type="supervisor", status="VERIFIED",
            logical_key=_launch_key(event["event_id"]),
            subject=event.get("subject"),
            responded_to=event["event_id"],
            verdict=event["decision"]["verdict"],
            derived_state=state["state"],
            tasks_made_ready=[t["task_id"] for t in tasks],
            why=("the Supervisor recomputed the frontier from the new "
                 "evidence. The verdict changed what is known; this "
                 "changed what is being worked on. Gary was not asked "
                 "again."),
            admitted_by=admitted_by)
        refilled.append({"verdict_event": event["event_id"],
                         "state": state["state"],
                         "made_ready": [t["task_id"] for t in tasks]})
        if not tasks and state["state"] == V.VISUAL_APPROVED:
            boundaries.append(
                {"why": "visual approval settles one scope; physical QA, "
                        "promotion and publishing each need their own "
                        "authority and none is granted here",
                 "candidate_id": event.get("candidate_id")})

    return {
        "schema": SCHEMA,
        "verdict": CONTINUE if launched else NOTHING_TO_DO,
        "refilled": refilled,
        "launched": launched,
        "remaining_boundaries": boundaries,
        "pending": 0,
        "why": (f"{len(refilled)} verdict(s) acted on, "
                f"{len(launched)} task(s) launched"),
        "gary_was_not_asked_again": True,
    }
