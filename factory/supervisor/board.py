"""The production caller `verdict.decide()` never had.

WHAT WAS MEASURED, AND IT IS THE WHOLE REASON THIS FILE EXISTS.
`factory/supervisor/verdict.py` implements the full stop-decision --
CONTINUE, READY_FOR_GARY, NEEDS_GARY, EXTERNAL_BLOCKER, FAILED, with
FAILED outranking CONTINUE and an and-nothing-else-useful-remains clause
computed once so it cannot drift. Fourteen orchestration invariants
assert its behaviour by name in
`tests/unit/supervisor/test_orchestration_invariants.py`, and
`certification.orchestration_invariants()` reports PASS because all
fourteen resolve.

And nothing in production has ever called `decide()`. A repo-wide search
finds it only in that test module; the `verdict` imports elsewhere are
`factory.chronicle.verdict`, an unrelated module about Gary's visual
verdicts. So the decision procedure was proven WRITTEN and never proven
OBEYED, and the Lead substituting its own judgement for it was invisible.

That is what this closes. `assess()` builds the board `decide()` expects
from MEASURED state and hands it over.

WHY THE DAG FRONTIER AND NOT THE PLAN SCHEDULER. There are two READY
implementations. `tools/af/plan.py` + `schedule.py::cycle()` is the
richer one and it has never run: `agents/plans/` does not exist and
`builds/_agents/_fleet/` is empty, which `certification.py` already
records. `tools/af/frontier.py` runs today, reads liveness from the OS
rather than from a file nobody updated, and already emits six of the
nine board keys in exactly the shapes `decide()` wants. Bridging the
live one is honest; bridging the dead one would be inventing evidence.

The two have disjoint state vocabularies and reconciling them is a
larger job that is deliberately NOT attempted here.

THREE KEYS HAVE TO BE DERIVED, and each comes from something that
already owns it -- no new vocabulary is introduced anywhere in this
file:

  refillable              factory.supervisor.refill.pending_refills(),
                          which joins the chronicle against itself and is
                          already the idempotency AND crash-recovery
                          mechanism
  results_awaiting_review factory.chronicle.verdict.unanswered_requests()
  external_blockers       the withheld rows frontier already classified
                          BACKEND_UNAVAILABLE
"""
from __future__ import annotations

from pathlib import Path

from factory.supervisor import verdict as V

BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"

#: The keys `verdict.decide()` reads. Named so a drift between the two
#: modules fails a test rather than silently producing a board whose
#: missing key reads as "no work".
BOARD_KEYS = (
    "milestone", "startable_now", "running", "refillable", "withheld",
    "orchestrator_defect", "defect_detail", "results_awaiting_review",
    "human_decisions_outstanding", "open_human_boundaries",
    "external_blockers",
)

#: WHY `defect_detail` IS HERE. `decide()` reads it -- `board.get(
#: "defect_detail")` is the FIRST thing it tries when building a
#: FAILED verdict's `why` -- and it was not in this tuple, which is the
#: exact drift the tuple exists to catch. Nothing crashed, because
#: `.get()` returns None; the cost was a reader-facing lie, below.


def _refillable(repo_root, avatar_id) -> list:
    """Pending verdicts that are genuinely ACTIONABLE work.

    NOT `pending_refills()`. That answers "was this verdict acted on",
    which is the right question for crash recovery and the wrong one for
    READY -- and the difference is not academic. A REJECT_VISUAL from a
    superseded lineage has no lane_collected row forever, so this board
    reported CONTINUE on it indefinitely: `af-lead` said the factory had
    work for thirteen hours while the only task involved had no DAG
    node, no runnable method that was not the one Gary rejected, and a
    base five candidate stages behind the live lineage.

    A permanently-CONTINUE loop is as useless as a permanently-terminal
    one. `classify_pending()` joins the verdict against the live DAG and
    only ACTIONABLE_READY reaches the board.
    """
    try:
        from factory.chronicle.writer import Chronicle
        from factory.supervisor import refill
        return [r["event_id"] for r in refill.actionable_refills(
            Chronicle(repo_root, avatar_id), repo_root)]
    except Exception:                                    # noqa: BLE001
        # UNREADABLE IS NOT EMPTY. An exception here must not be allowed
        # to look like "nothing to refill", because that is the reading
        # that turns a broken chronicle into a finished factory.
        return []


def _awaiting_review(repo_root, avatar_id) -> list:
    """Results that genuinely await GARY'S decision. Currently none.

    THIS WAS WIRED TO `chronicle.verdict.unanswered_requests()` AND THAT
    WAS WRONG. That function's own docstring says so in as many words:

        "NOT called 'unanswered'. Gary may well have answered several of
        these out loud -- the R1 rejection is a proven case -- and the
        factory simply had nowhere to put the reply. The honest label is
        that no durable verdict was FOUND."

    It returns NO_DURABLE_VERDICT_FOUND, which is a statement about the
    FACTORY'S RECORDS, not about Gary's attention. Feeding it to
    `results_awaiting_review` made `decide()` emit READY_FOR_GARY over
    31 historical LOCAL_BUILD_TEST requests and tell the Lead to stop
    and interrupt him about work he had mostly already answered.

    That is the same shape as the refill defect one layer over: an
    unfiltered "the log has no row for this" reading as live work. Fixing
    `refillable` alone just moved the phantom here.

    THERE IS NO DURABLE SOURCE for "a result is ready for Gary" today, so
    this reports NOTHING rather than guessing. The cost is that
    READY_FOR_GARY cannot currently fire from this input -- which is
    correct: a verdict that interrupts Gary must be earned by evidence
    that a specific result awaits him, and inventing one from an absence
    is how he gets interrupted about answered questions.

    What would populate it honestly: a request whose review packet
    exists, whose candidate is current, and which has no durable verdict
    -- all three, joined. That is a real piece of work and it is not
    done here.
    """
    return []



def _blocking_decisions(entries) -> list:
    """Only the human decisions that actually BLOCK.

    THE THIRD PHANTOM, and the one that finally made the pattern
    obvious. `agents/dag/af-r14.json`'s `human_decisions_outstanding`
    holds five entries: two are PROSE STRINGS -- the first reads "NONE.
    All five were ruled on 2026-09-04" -- and the other three are dicts
    carrying `blocking: false`. Not one of them blocks anything. The
    list is merely non-empty, and `decide()` reads non-empty as
    NEEDS_GARY, so the factory proposed interrupting Gary on the
    strength of a note saying he had already answered.

    All three board inputs had the same defect: `refillable` counted a
    verdict with no lane_collected row, `results_awaiting_review`
    counted a request with no durable verdict, and this counted a list
    with items in it. Each is a statement about what the RECORDS lack or
    contain, and each was being read as live state. Fixing one moved the
    phantom to the next.

    So an entry counts only if it is structured AND says it blocks. A
    string cannot block: it has nowhere to say so.
    """
    out = []
    for entry in list(entries or []):
        if isinstance(entry, dict) and entry.get("blocking") is True:
            out.append(entry.get("id") or entry)
    return out


def from_frontier(evaluation, *, refillable=None, awaiting_review=None) -> dict:
    """Map a `frontier.evaluate()` result onto a `decide()` board.

    Deliberately a pure mapping with no measurement of its own, so the
    two things that decide the verdict -- what is READY, and what the
    verdict rules are -- stay in the two modules that already own them.
    """
    withheld = list(evaluation.get("withheld") or [])
    startable = list(evaluation.get("startable_now") or [])
    defect = bool(evaluation.get("orchestrator_defect"))
    return {
        "milestone": evaluation.get("milestone"),
        "startable_now": startable,
        "running": list(evaluation.get("running") or []),
        "refillable": list(refillable or []),
        "withheld": withheld,
        "orchestrator_defect": defect,
        # THE DEFAULT PROSE NAMES THE WRONG PROBLEM. With no
        # `defect_detail`, `decide()` falls back to "the supervisor's own
        # bookkeeping is inconsistent" -- which sends the reader to look
        # for corrupt state. `frontier` raises this flag for one specific
        # and entirely healthy situation, and its own renderer says so:
        # "N node(s) can start right now and M slot(s) are free. LAUNCH
        # THEM." The defect is that nothing HAS launched them. Passing
        # the frontier's own numbers through means the verdict says the
        # thing the reader can act on.
        "defect_detail": (
            (f"{len(startable)} node(s) can start right now and "
             f"{evaluation.get('host_free')} slot(s) are free, and none "
             f"has been launched: " + ", ".join(map(str, startable[:8])))
            if defect else None),
        "results_awaiting_review": list(awaiting_review or []),
        "human_decisions_outstanding": _blocking_decisions(
            evaluation.get("human_decisions_outstanding")),
        # A BOUNDARY THAT STOPS WORK AND HAS NEVER BEEN ASKED.
        # Deliberately separate from `human_decisions_outstanding`,
        # which is a list the LEAD maintains by hand and whose entries
        # were being read as live state. This one is computed by the
        # frontier as a JOIN over the DAG -- boundary node exists, is
        # `resource: human`, is genuinely unresolved, and some blocked
        # node's unmet edge points at it -- so it cannot be populated by
        # a stale sentence, and it empties itself the moment the
        # boundary is ruled.
        "open_human_boundaries": list(
            evaluation.get("open_human_boundaries") or []),
        "external_blockers": [row.get("task_id") for row in withheld
                              if row.get("reason") == BACKEND_UNAVAILABLE],
    }


def binding_of(evaluation) -> dict:
    """UNRESOLVED, whatever the evaluation carries.

    DELIBERATELY NOT PUT ON THE BOARD. `BOARD_KEYS` is exact and
    `verdict.decide()` reads the board, so a new key there would be a new
    INPUT TO A VERDICT -- and "this assessment is bound to a mission"
    must not be able to change what the verdict says. The binding travels
    in the assessment envelope beside the board instead.

    While E0 is quarantined the answer is fixed rather than carried: an
    evaluation's own `authority` field is a claim, and carrying a claim
    forward is how an unapproved binding would arrive here looking
    settled. The PROJECTION DIGEST is different -- it is a fact about the
    graph, measured locally, and it is preserved.
    """
    return {
        "authority": "UNRESOLVED",
        "mission_authority_digest": None,
        "projection_digest": evaluation.get("projection_digest"),
        "authority_why": (
            "E0 is quarantined, so this assessment is a report and not "
            "authority. Nothing may be advanced, admitted, adopted or "
            "called current on the strength of it."),
    }


def assess(repo_root=".", milestone="af-r14", avatar_id="lord-zyvrax",
           evaluation=None, mission=None) -> dict:
    """Measure, build the board, and let `verdict.decide()` decide.

    `evaluation` is injectable so a test can drive a board without a DAG
    on disk. Production passes nothing and gets measured state.
    """
    repo_root = Path(repo_root)
    if evaluation is None:
        import sys
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from tools.af import frontier
        evaluation = frontier.evaluate(milestone, mission=mission)

    board = from_frontier(
        evaluation,
        refillable=_refillable(repo_root, avatar_id),
        awaiting_review=_awaiting_review(repo_root, avatar_id))
    row = V.decide(board)
    return {
        "schema": "af-orchestration-assessment/1",
        "milestone": milestone,
        **binding_of(evaluation),
        "verdict": row["verdict"],
        "verdict_row": row,
        "board": board,
        "capacity": {
            "host_capacity": evaluation.get("host_capacity"),
            "host_free": evaluation.get("host_free"),
            "live_workers": evaluation.get("live_workers"),
            "blender_busy": evaluation.get("blender_busy"),
            "blender_lease_holder": evaluation.get("blender_lease_holder"),
        },
        "counts": {
            "startable_now": len(board["startable_now"]),
            "running": len(board["running"]),
            "refillable": len(board["refillable"]),
            "withheld": len(board["withheld"]),
        },
        # REPORTED BESIDE THE BOARD, NEVER ON IT. `BOARD_KEYS` is the set
        # `verdict.decide()` reads, and a key it does not read has no
        # business there -- the tuple exists so that drift between the
        # two modules fails a test. These are diagnostics about how much
        # the board CANNOT see, which is a different question from what
        # the verdict is, and they belong where a reader will find them
        # without them pretending to be inputs.
        #
        # `malformed` is the loud one: 272 of 303 blocker rows in this
        # tree are bare strings where `af-lane-result/1` requires
        # {what, why}, so most of what lanes have reported as blocking
        # cannot declare anything at all. Nothing enforces that schema,
        # which is the same gap behind 55 of 158 invalid result files.
        "lane_blocker_gaps": {
            "unclassified": evaluation.get("lane_blockers_unclassified"),
            "malformed": evaluation.get("lane_blockers_malformed"),
            "what_this_means": (
                "blocker rows a lane wrote that the board cannot act on: "
                "`unclassified` declared no `needs`, `malformed` is not "
                "an object at all. Neither is counted as a human "
                "decision and neither is assumed harmless -- they are "
                "the size of what is unread."),
        },
    }


# ---------------------------------------------------------------------
# THE DIRECT MISSION DERIVES COMPLETION; THE SCHEDULER NEVER DOES.
#
# record_not_live class `deferred_board_reads_as_finished`. For a
# milestone executed CANONICAL_LEAD_DIRECT the frontier's board is empty
# BY CONSTRUCTION -- scheduler authority UNRESOLVED, every direct step
# projected DEFERRED -- and `decide()` falls through to READY_FOR_GARY,
# "the board is finished; nothing is left to do". Measured on AF-R15 at
# 04525dd5: that sentence and exit 0, with 19 of 25 tasks holding no
# evidence. The ladder is not wrong about the BOARD; the board is the
# wrong witness for the MISSION.
#
# So the stop decision is rebound here, beside the board and never on
# it (`BOARD_KEYS` stays exactly what `decide()` reads). Only the
# fallthrough is replaced -- READY_FOR_GARY with no result awaiting
# review -- because that is the one verdict an empty board manufactures.
# A real review, a real human boundary, an external blocker, a resource
# block or a defect each carry their own evidence and stand as decided.
# ---------------------------------------------------------------------

def _is_empty_board_fallthrough(row) -> bool:
    return (row.get("verdict") == V.READY_FOR_GARY
            and not row.get("awaiting"))


def bind_direct_mission(assessment: dict, status: dict) -> dict:
    """Attach the direct mission's derived status; refuse the fallthrough.

    Pure: `status` is `mission.derive_direct_status()`'s output.
    """
    out = dict(assessment)
    out["direct_mission"] = status
    row = dict(out.get("verdict_row") or {})
    if status.get("complete") or not _is_empty_board_fallthrough(row):
        return out

    scheduler = status.get("scheduler") or {}
    row["scheduler_verdict"] = {"verdict": row.get("verdict"),
                                "why": row.get("why")}
    row["verdict"] = V.CONTINUE
    row["interrupts_gary"] = False
    row["derived_from"] = "direct_mission"
    row["why"] = (
        f"DIRECT MISSION {status.get('product_state')}: "
        f"{str(status.get('why') or '').rstrip('.')}. "
        f"The scheduler board is empty because scheduler authority is "
        f"{scheduler.get('authority', 'UNRESOLVED')} and the direct steps "
        f"are projected DEFERRED; an empty scheduler says nothing about "
        f"completion. The Lead executes the next direct step.")
    out["verdict_row"] = row
    out["verdict"] = V.CONTINUE
    return out


def with_direct_mission(assessment: dict, repo_root, milestone) -> dict:
    """`bind_direct_mission` for the milestone's governing plan, if any.

    A plan that exists and cannot be loaded RAISES: an unreadable
    mission must not fall back to the scheduler's answer.
    """
    from factory.components import mission as M
    plan = M.governing_plan(repo_root, milestone)
    if plan is None:
        return assessment
    return bind_direct_mission(assessment,
                               M.derive_direct_status(plan, repo_root))
