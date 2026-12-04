"""One verdict for the whole board -- never a lane's reason promoted.

THE CORRECTION THAT MAKES CONTINUOUS FAN-OUT REAL. The DAG's
`idle_reasons` classify ONE lane or ONE resource. Mapping them
mechanically onto the factory-wide verdict is how a single 429 stops a
factory that has two other lanes sitting READY -- the tool reports
EXTERNAL_BLOCKER, Gary reads "blocked", and work that was never blocked
at all waits for him to come back.

So three of the five verdicts carry an AND-NOTHING-ELSE-USEFUL-REMAINS
clause, and that clause is the whole rule. A blocked backend, a held
lease or a pending Gary decision stops ITS OWN LANE, never the factory.
It is computed once, in `_nothing_else_useful()`, because three copies
of a rule are three chances for one of them to drift.

    CONTINUE          useful safe work exists ANYWHERE
    READY_FOR_GARY    a result genuinely awaits his review  + clause
    NEEDS_GARY        a human boundary blocks continuation  + clause
    EXTERNAL_BLOCKER  the remaining blocker is external     + clause
    FAILED            a factory defect prevents safe continuation

FAILED OUTRANKS EVERYTHING, including CONTINUE. A supervisor whose own
bookkeeping is inconsistent must not keep launching work on the
strength of it; the failure mode this exists to prevent is a defect
that reports itself as "no work remaining", which is indistinguishable
from a finished factory right up until you look at the avatar.
"""
from __future__ import annotations

SCHEMA = "af-supervisor-verdict/1"

CONTINUE = "CONTINUE"
READY_FOR_GARY = "READY_FOR_GARY"
NEEDS_GARY = "NEEDS_GARY"
EXTERNAL_BLOCKER = "EXTERNAL_BLOCKER"

#: Work remains and the MACHINE cannot host it. Neither finished, nor a
#: human boundary, nor external to the factory -- a third thing, and it
#: needed its own name because without one it fell through to
#: "the board is finished; nothing is left to do".
#:
#: Measured 2026-09-08: every READY node withheld MEMORY_BLOCKED at 4.2
#: GiB free, and the board reported READY_FOR_GARY. A stop verdict that
#: says "finished" while fourteen nodes are waiting on RAM is the same
#: false-green shape as the orchestrator defect above it, arriving from
#: the other direction.
RESOURCE_BLOCKED = "RESOURCE_BLOCKED"

FAILED = "FAILED"

#: What a RESOURCE_BLOCKED verdict tells its caller to do next.
BACK_OFF_AND_REMEASURE = "BACK_OFF_AND_REMEASURE"

VERDICTS = (CONTINUE, READY_FOR_GARY, NEEDS_GARY, RESOURCE_BLOCKED,
            EXTERNAL_BLOCKER,
            FAILED)

#: Per-lane idle reasons. Present so the mapping that must NOT happen
#: is written down next to the code that refuses to do it.
LANE_REASONS = ("NO_SAFE_WORK", "RESOURCE_BLOCKED", "BACKEND_UNAVAILABLE",
                "HUMAN_BOUNDARY", "ORCHESTRATOR_DEFECT")

#: Reasons that are a lane's problem and never the factory's.
LANE_LOCAL_REASONS = ("RESOURCE_BLOCKED", "BACKEND_UNAVAILABLE",
                      "HUMAN_BOUNDARY")


def useful_safe_work(board) -> dict:
    """What the factory could be doing right now, if anything.

    RUNNING counts. A factory with three lanes in flight and nothing
    startable is working, not idle, and reporting it as blocked would
    interrupt Gary to tell him about work that is already underway.
    """
    startable = list(board.get("startable_now") or [])
    running = list(board.get("running") or [])
    refillable = list(board.get("refillable") or [])
    return {"startable_now": startable, "running": running,
            "refillable": refillable,
            "any": bool(startable or running or refillable)}


def _nothing_else_useful(board) -> bool:
    """The clause. Computed once so it cannot drift between verdicts."""
    return not useful_safe_work(board)["any"]


def _lane_reasons(board) -> dict:
    out = {}
    for row in board.get("withheld") or []:
        out.setdefault(row.get("reason", "NO_SAFE_WORK"), []).append(
            row.get("task_id"))
    return out


def decide(board) -> dict:
    """Map a whole board to one verdict. Pure -- no filesystem, no DAG.

    Purity is deliberate: the fourteen orchestration invariants are
    about DECISIONS, and a test that had to stand up worktrees, a
    Blender lease and a backend to check one of them would not be run
    often enough to protect anything.
    """
    work = useful_safe_work(board)
    reasons = _lane_reasons(board)
    alone = _nothing_else_useful(board)

    # 1. FAILED outranks CONTINUE on purpose. See the module docstring:
    #    a defect that reports "no work remaining" looks exactly like a
    #    finished factory.
    if board.get("orchestrator_defect"):
        return _verdict(
            FAILED, board, work, reasons,
            why=(board.get("defect_detail")
                 or "the supervisor's own bookkeeping is inconsistent; it "
                    "fails closed rather than reporting no work remaining"),
            fails_closed=True)

    # 2. Any useful safe work anywhere -> keep working, whatever any
    #    individual lane is complaining about.
    if work["any"]:
        blocked_lanes = sum(len(v) for k, v in reasons.items()
                            if k in LANE_LOCAL_REASONS)
        return _verdict(
            CONTINUE, board, work, reasons,
            why=(f"{len(work['startable_now'])} startable, "
                 f"{len(work['running'])} running, "
                 f"{len(work['refillable'])} refillable. "
                 f"{blocked_lanes} lane(s) are blocked and none of that "
                 f"stops the factory."))

    # From here the clause is satisfied: nothing else useful remains.

    # 3. A finished result Gary genuinely has to look at.
    if board.get("results_awaiting_review"):
        return _verdict(
            READY_FOR_GARY, board, work, reasons,
            why=("a result is ready for Gary's review and no safe "
                 "unrelated work remains to be done first"),
            awaiting=list(board["results_awaiting_review"]))

    # 4. A boundary only a human may cross.
    #
    # THE THIRD SOURCE IS NEW AND IT IS THE ONE THAT WAS MISSING.
    # `HUMAN_BOUNDARY` reasons come from WITHHELD rows, and a
    # `resource: human` node is never READY, so it is never withheld --
    # nodes stopped behind an OPEN boundary reached neither list, and
    # the ladder fell through to "the board is finished; nothing is left
    # to do". That is the sentence CLAUDE.md records `af-lead` emitting
    # while the entire limb pipeline waited on a ruling.
    #
    # `open_human_boundaries` is computed by the frontier as a join
    # over the live DAG, not read from any record, so it cannot be
    # filled by a stale note and it empties itself when the boundary is
    # ruled.
    open_b = [r for r in (board.get("open_human_boundaries") or [])
              if isinstance(r, dict)]
    boundaries = list(reasons.get("HUMAN_BOUNDARY") or [])
    boundaries += list(board.get("human_decisions_outstanding") or [])
    boundaries += [r.get("boundary") for r in open_b]
    if boundaries:
        if open_b:
            # NEVER ASKED and ALREADY ASKED are different situations and
            # the reader is told which. Calling a PENDING boundary "never
            # asked" would be the same class of error this join exists to
            # remove -- it misstates what Gary has already been given.
            never = [r for r in open_b if not r.get("ever_asked")]
            waiting = [r for r in open_b if r.get("ever_asked")]
            stopped = sorted({t for r in open_b
                              for t in (r.get("blocks") or [])})
            parts = []
            if never:
                parts.append("never put to Gary: " + ", ".join(
                    str(r.get("boundary")) for r in never))
            if waiting:
                parts.append("already with Gary and unanswered: "
                             + ", ".join(str(r.get("boundary"))
                                         for r in waiting))
            why = (f"{len(stopped)} node(s) cannot start until a human "
                   f"boundary is answered -- " + "; ".join(parts)
                   + ". Stopped behind them: " + ", ".join(stopped[:8])
                   + ". The board is NOT finished.")
        else:
            why = ("a required human boundary blocks meaningful "
                   "continuation and no useful unrelated work remains")
        return _verdict(
            NEEDS_GARY, board, work, reasons, why=why,
            boundaries=boundaries, open_boundaries=open_b)

    # 5. Genuinely external, and only now.
    external = list(reasons.get("BACKEND_UNAVAILABLE") or [])
    external += list(board.get("external_blockers") or [])
    if external:
        return _verdict(
            EXTERNAL_BLOCKER, board, work, reasons,
            why=("no useful safe work remains and the remaining blocker "
                 "is genuinely external to the factory"),
            external=external)

    # 6. WORK REMAINS AND THE MACHINE CANNOT HOLD IT. This must be
    #    tested before the fallthrough, because the fallthrough says
    #    FINISHED and a factory waiting on RAM is not finished. It is
    #    also not a human boundary -- nobody has to decide anything --
    #    and not external, because the machine is ours.
    #
    #    It does not interrupt Gary. It is a status, and the honest
    #    response to it is to free memory or wait, not to be asked a
    #    question.
    resource = [row.get("task_id") for row in board.get("withheld") or []
                if str(row.get("reason", "")).endswith("BLOCKED")
                and row.get("reason") != "BACKEND_UNAVAILABLE"]
    if resource:
        return _verdict(
            RESOURCE_BLOCKED, board, work, reasons,
            why=(f"{len(resource)} node(s) are ready and withheld on a "
                 f"resource this machine cannot currently supply. The "
                 f"board is BLOCKED, not finished, and no human decision "
                 f"is owed."),
            blocked=resource,
            # Lesson seq 34 (dbe7ba2d): pressure is answered by the
            # machine -- release, re-measure against the declared floor,
            # back off with a bound, retry (tools/af/capacity.py
            # back_off_until_admitted) -- never by asking Gary to say
            # "run it". It does not stop the mission.
            next_action=BACK_OFF_AND_REMEASURE, stops_mission=False)

    return _verdict(READY_FOR_GARY, board, work, reasons,
                    why="the board is finished; nothing is left to do",
                    awaiting=[])


def _verdict(verdict, board, work, reasons, *, why, **extra) -> dict:
    out = {
        "schema": SCHEMA,
        "verdict": verdict,
        "why": why,
        "useful_safe_work": work,
        "lane_reasons": reasons,
        "nothing_else_useful_remains": not work["any"],
        "interrupts_gary": verdict in (READY_FOR_GARY, NEEDS_GARY),
        "milestone": board.get("milestone"),
    }
    out.update(extra)
    return out


def may_interrupt_gary(verdict_row) -> bool:
    """Gary is interrupted for a decision, never for a status change.

    A verdict that interrupts him while safe work remains is the
    failure this whole module exists to prevent, so the two conditions
    are asserted together rather than trusted to the caller.
    """
    if not verdict_row.get("interrupts_gary"):
        return False
    return bool(verdict_row.get("nothing_else_useful_remains"))
