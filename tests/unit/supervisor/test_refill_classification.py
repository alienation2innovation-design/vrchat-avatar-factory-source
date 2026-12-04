"""A verdict with no lane_collected row is not a factory with work.

`pending_refills()` answers "was this admitted verdict acted on". That is
exactly right for crash recovery and idempotency, and it is the WRONG
question for READY -- the two are kept separate on purpose and are not
merged here.

The defect this pins, found by running the thing: a REJECT_VISUAL on
`revision:zyvrax-r1-arm-elbow-form` had no lane_collected row, so
`af-lead` reported CONTINUE on it for thirteen hours while the only task
involved had no DAG node, no runnable method other than the one Gary
rejected, and a base five candidate stages behind the live lineage. A
permanently-CONTINUE loop carries no information.

Fixing that moved the phantom twice more -- `results_awaiting_review`
counted requests with no durable verdict, and `human_decisions_outstanding`
counted a list whose first entry reads "NONE. All five were ruled". All
three were statements about what the RECORDS contain, read as live state.
Each has a test here.
"""
from __future__ import annotations

import json

import pytest

from factory.supervisor import board as B
from factory.supervisor import refill as R
from factory.supervisor import verdict as V

#: Part of the RECORD != LIVE STATE regression category -- records
#: read as present-tense truth. `pytest -m record_not_live` runs it
#: whole; tests/unit/supervisor/test_record_is_not_live_state.py is
#: its home and states the rule.
pytestmark = pytest.mark.record_not_live


class _FakeChronicle:
    """Just enough chronicle to drive the classifier."""

    def __init__(self, events, superseded=()):
        self._events = list(events)
        self._superseded = set(superseded)

    def read(self):
        return list(self._events)

    def superseded_ids(self):
        return set(self._superseded)


def _verdict_event(event_id="evt-1", request="revision:r1",
                   verdict="REJECT_VISUAL"):
    # `eligible_after` reads `revision_id` / `candidate_id` off the
    # event itself, and names the task `revision:<id>:next-iteration`.
    # The fixture carries them so the task id matches the DAG nodes
    # below -- without them every task is `revision:None:next-iteration`
    # and the classifier is answering about a task that cannot exist.
    return {"event_type": "decided", "event_id": event_id,
            "logical_key": f"verdict:{request}",
            "human_test_request_id": request,
            "revision_id": "r1",
            "candidate_id": "builds/_lead/r1/candidate.blend",
            "ledger_fields": {"verdict": verdict},
            "decision": {"verdict": verdict}}


def _dag(tmp_path, nodes):
    (tmp_path / "agents" / "dag").mkdir(parents=True, exist_ok=True)
    (tmp_path / "agents" / "dag" / "af-r14.json").write_text(
        json.dumps({"nodes": nodes}), encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------
# 1. a stale rejected revision with no DAG node is not CONTINUE
# ---------------------------------------------------------------------

def test_a_rejected_revision_with_no_dag_node_does_not_yield_continue(
        tmp_path, monkeypatch):
    """The live case, in miniature.

    `eligible_after` yields `revision:r1:next-iteration`. No node exists
    for it, and the DAG's own rule is that a node absent from it is not
    scheduled -- so launching it would put an unmodelled writer against
    a capacity-1 resource.
    """
    _dag(tmp_path, [{"task_id": "something-else", "state": "READY"}])
    chronicle = _FakeChronicle([_verdict_event()])

    rows = R.classify_pending(chronicle, tmp_path)
    assert len(rows) == 1
    assert rows[0]["classification"] == R.DEPENDENCY_BLOCKED
    assert "no node" in rows[0]["why"]
    assert R.actionable_refills(chronicle, tmp_path) == []

    board = B.from_frontier(
        {"milestone": "m", "startable_now": [], "running": [],
         "withheld": [], "orchestrator_defect": False,
         "human_decisions_outstanding": []},
        refillable=[r["event_id"]
                    for r in R.actionable_refills(chronicle, tmp_path)])
    assert V.decide(board)["verdict"] != V.CONTINUE, (
        "a stale rejected verdict manufactured CONTINUE")


# ---------------------------------------------------------------------
# 2. superseded lineage does not refill
# ---------------------------------------------------------------------

def test_a_superseded_verdict_does_not_refill(tmp_path):
    _dag(tmp_path, [{"task_id": "revision:r1:next-iteration",
                     "state": "READY"}])
    chronicle = _FakeChronicle([_verdict_event()], superseded={"evt-1"})
    # superseded events never reach pending_refills at all
    assert R.pending_refills(chronicle) == []
    assert R.actionable_refills(chronicle, tmp_path) == []


def test_a_node_closed_by_ruling_does_not_refill(tmp_path):
    _dag(tmp_path, [{"task_id": "revision:r1:next-iteration",
                     "state": "CLOSED_BY_RULING"}])
    chronicle = _FakeChronicle([_verdict_event()])
    rows = R.classify_pending(chronicle, tmp_path)
    assert rows[0]["classification"] == R.SUPERSEDED
    assert R.actionable_refills(chronicle, tmp_path) == []


# ---------------------------------------------------------------------
# 3. a dependency-blocked remedy does not refill early
# ---------------------------------------------------------------------

def test_a_blocked_remedy_does_not_refill_early(tmp_path):
    """z13-limb-weights is BLOCKED behind the thumb. Launching the
    dependant before it would author on top of work that has not
    happened."""
    _dag(tmp_path, [{"task_id": "revision:r1:next-iteration",
                     "state": "BLOCKED",
                     "blocked_by": "the thumb must be authored first"}])
    chronicle = _FakeChronicle([_verdict_event()])
    rows = R.classify_pending(chronicle, tmp_path)
    assert rows[0]["classification"] == R.DEPENDENCY_BLOCKED
    assert "thumb" in rows[0]["why"]
    assert R.actionable_refills(chronicle, tmp_path) == []


# ---------------------------------------------------------------------
# 4. Gary-blocked work reports the human boundary
# ---------------------------------------------------------------------

def test_a_human_boundary_reports_blocked_by_gary(tmp_path):
    _dag(tmp_path, [{"task_id": "revision:r1:next-iteration",
                     "state": "PENDING", "resource": "human"}])
    chronicle = _FakeChronicle([_verdict_event()])
    rows = R.classify_pending(chronicle, tmp_path)
    assert rows[0]["classification"] == R.BLOCKED_BY_GARY
    assert R.actionable_refills(chronicle, tmp_path) == []


def test_a_blocker_outranks_a_ready_sibling(tmp_path):
    """If any unlocked task cannot run, the verdict is not READY work.

    Reporting it as ready would refill a slot with something that
    cannot start.
    """
    _dag(tmp_path, [{"task_id": "revision:r1:next-iteration",
                     "state": "READY"}])
    chronicle = _FakeChronicle([_verdict_event()])
    assert R.classify_pending(chronicle, tmp_path)[0][
        "classification"] == R.ACTIONABLE_READY

    _dag(tmp_path, [{"task_id": "revision:r1:next-iteration",
                     "state": "BLOCKED"}])
    assert R.classify_pending(chronicle, tmp_path)[0][
        "classification"] == R.DEPENDENCY_BLOCKED


# ---------------------------------------------------------------------
# 5. genuine current READY work still refills automatically
# ---------------------------------------------------------------------

def test_a_genuine_ready_revision_still_refills(tmp_path):
    """The mechanism must not be so strict it stops working.

    A rejection whose next iteration HAS a node, in a runnable state,
    is real work and must reach the board without another instruction.
    """
    _dag(tmp_path, [{"task_id": "revision:r1:next-iteration",
                     "state": "READY", "resource": "blender"}])
    chronicle = _FakeChronicle([_verdict_event()])

    actionable = R.actionable_refills(chronicle, tmp_path)
    assert [r["event_id"] for r in actionable] == ["evt-1"]

    board = B.from_frontier(
        {"milestone": "m", "startable_now": [], "running": [],
         "withheld": [], "orchestrator_defect": False,
         "human_decisions_outstanding": []},
        refillable=[r["event_id"] for r in actionable])
    assert V.decide(board)["verdict"] == V.CONTINUE, (
        "genuine ready work did not produce CONTINUE")


# ---------------------------------------------------------------------
# 6. crash-recovery semantics are UNCHANGED
# ---------------------------------------------------------------------

def test_pending_refills_still_answers_the_idempotency_question(tmp_path):
    """It must keep meaning "was this acted on", not "is this ready".

    `test_13_restart_reconstructs_state_without_losing_ownership`
    depends on this, and changing it to fix a scheduling question would
    have broken restart recovery.
    """
    chronicle = _FakeChronicle([_verdict_event()])
    assert len(R.pending_refills(chronicle)) == 1, (
        "an unacted verdict stopped being pending")

    acted = _FakeChronicle([
        _verdict_event(),
        {"event_type": "lane_collected", "event_id": "x",
         "logical_key": R._launch_key("evt-1")}])
    assert R.pending_refills(acted) == []

    # and it is INDIFFERENT to the DAG -- that is the whole separation
    _dag(tmp_path, [{"task_id": "revision:r1:next-iteration",
                     "state": "BLOCKED"}])
    assert len(R.pending_refills(chronicle)) == 1


def test_no_fake_lane_collected_is_needed_to_silence_the_scheduler():
    """Fabricating a completion row for a lane that never ran is the
    dishonest way to stop a refill reporting. The classifier makes it
    unnecessary: a blocked verdict simply is not actionable."""
    # SCANNED AS CODE, NOT TEXT. board.py's docstring explains the
    # lane_collected join it deliberately does NOT do, and a substring
    # search over the whole file matches that prose -- the same
    # prose-as-code mistake this tree keeps paying for.
    import ast
    tree = ast.parse(
        __import__("pathlib").Path("factory/supervisor/board.py")
        .read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.FunctionDef,
                              ast.AsyncFunctionDef, ast.ClassDef))
                and ast.get_docstring(node) is not None):
            node.body = node.body[1:]
    assert "lane_collected" not in ast.unparse(tree), (
        "board.py writes or fakes a completion row")


# ---------------------------------------------------------------------
# 7. absence is not a review request
# ---------------------------------------------------------------------

def test_results_awaiting_review_is_not_inferred_from_missing_history():
    """`unanswered_requests()` means NO_DURABLE_VERDICT_FOUND.

    Its own docstring says Gary may well have answered out loud and the
    factory simply had nowhere to put the reply. Feeding it to
    `results_awaiting_review` made `decide()` propose interrupting him
    about 31 historical LOCAL_BUILD_TEST requests.
    """
    source = (
        __import__("pathlib").Path("factory/supervisor/board.py")
        .read_text(encoding="utf-8"))
    assert "unanswered_requests(" not in source.split(
        '"""')[0] + "".join(source.split('"""')[2::2]), (
        "board.py infers a review request from missing history")

    board = B.from_frontier(
        {"milestone": "m", "startable_now": [], "running": [],
         "withheld": [], "orchestrator_defect": False,
         "human_decisions_outstanding": []})
    assert board["results_awaiting_review"] == []


def test_a_non_blocking_human_decision_does_not_need_gary():
    """The third phantom: a list whose first entry reads "NONE"."""
    board = B.from_frontier({
        "milestone": "m", "startable_now": [], "running": [],
        "withheld": [], "orchestrator_defect": False,
        "human_decisions_outstanding": [
            "NONE. All five were ruled on 2026-09-04.",
            {"id": "HUMAN:thumb-objective", "blocking": False},
        ]})
    assert board["human_decisions_outstanding"] == []


def test_a_blocking_human_decision_still_counts():
    board = B.from_frontier({
        "milestone": "m", "startable_now": [], "running": [],
        "withheld": [], "orchestrator_defect": False,
        "human_decisions_outstanding": [
            {"id": "HUMAN:set-b-arm-length", "blocking": True}]})
    assert board["human_decisions_outstanding"] == ["HUMAN:set-b-arm-length"]
