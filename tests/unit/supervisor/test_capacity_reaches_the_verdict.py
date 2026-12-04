"""Two defects that survived a fix each, joined at the level that acts.

Both are the same shape: a correct new measurement that nothing
downstream consumed, so the number a decision actually used stayed
wrong. Adding the measurement felt like fixing it, and that is precisely
why it needed a test at the level that ACTS rather than the level that
reports.

**1. `live_lanes()` existed and `evaluate()` did not use it.** The census
counts PROCESSES and a Cursor lane is two of them. `live_lanes()` was
added and put on the board for display -- while `host_free` went on
subtracting `_live_workers()`. Codex reproduced it: nine processes
representing six lanes, ample synthetic memory, capacity 12,
`host_free == 3` where it must be 6. The DISPLAY was right and every
admission decision was still wrong, which is worse than not having added
it at all.

**2. MEMORY_BLOCKED read as "finished".** With every ready node withheld
on memory, `useful_safe_work` is empty, nothing awaits review, no human
boundary is open and no blocker is external -- so `decide()` fell
through to READY_FOR_GARY, *"the board is finished; nothing is left to
do"*. Fourteen nodes were waiting on RAM. That is the same false-green
shape as the orchestrator defect the ladder's first rule exists to
catch, arriving from the other end.

Every test here is executable at the level that decides, and none of
them reads the machine's real memory or process table.
"""
from __future__ import annotations

import pytest

from factory.supervisor import board as B
from factory.supervisor import verdict as V
from tools.af import frontier as F


# =====================================================================
# 1 - the lane count must reach host_free
# =====================================================================

#: Codex's reproduction, verbatim in shape: three Claude lanes at one
#: process each, three Cursor lanes at two.
NINE_PROCESSES_SIX_LANES = (
    [{"pid": 100 + i, "process": "claude.exe", "backend": "claude",
      "model": None, "task": f"claude-lane-{i}"} for i in range(3)]
    + [{"pid": 200 + i, "process": "node.exe", "backend": "cursor",
        "model": m, "task": f"cursor-lane-{i // 2}"}
       for i, m in enumerate(["gpt-5.3-codex-high", None] * 3)]
)


@pytest.fixture
def six_lanes(monkeypatch, tmp_path):
    monkeypatch.setattr(F, "live_workers_detail",
                        lambda: list(NINE_PROCESSES_SIX_LANES))
    monkeypatch.setattr(F, "_live_workers",
                        lambda: len(NINE_PROCESSES_SIX_LANES))
    # ample synthetic memory: this test is about lanes, not RAM
    monkeypatch.setattr(F, "memory_headroom",
                        lambda: {"total_gib": 128.0, "free_gib": 64.0,
                                 "load_pct": 20, "commit_free_gib": 64.0})
    monkeypatch.setattr(F, "_blender_busy", lambda: False)
    monkeypatch.setattr(F, "lane_blockers", lambda repo=None: {
        "human_ruling": [], "unclassified": [], "malformed": [],
        "unclassified_count": 0, "malformed_count": 0})
    return None


def _dag(nodes, capacity=12):
    return {
        "milestone": "AF-TEST",
        "resource_classes": {
            "blender": {"capacity": 1}, "unity": {"capacity": 1},
            "host": {"capacity": capacity}},
        "nodes": nodes,
        "human_decisions_outstanding": [],
    }


def test_evaluate_subtracts_lanes_not_processes(six_lanes, monkeypatch):
    """THE REPRODUCTION. Nine processes, six lanes, capacity 12 -> 6."""
    monkeypatch.setattr(F, "load_dag", lambda m: _dag([]))
    monkeypatch.setattr(F, "_lane_outcome", lambda t: None)
    monkeypatch.setattr(F, "_has_worktree", lambda t: False)

    result = F.evaluate("AF-TEST")
    assert result["live_workers"] == 9, "the census still sees processes"
    assert result["live_lanes"] == 6, "six lanes are actually running"
    assert result["host_free"] == 6, (
        "host_free must be capacity minus LANES. 3 is the defect: it is "
        "12 minus the nine PROCESSES those six lanes happen to use.")


def test_an_unknown_lane_count_frees_no_capacity(six_lanes, monkeypatch):
    """None means the query did not answer, and that is never room."""
    monkeypatch.setattr(F, "live_workers_detail", lambda: None)
    monkeypatch.setattr(F, "load_dag", lambda m: _dag([]))
    monkeypatch.setattr(F, "_lane_outcome", lambda t: None)
    monkeypatch.setattr(F, "_has_worktree", lambda t: False)

    result = F.evaluate("AF-TEST")
    assert result["live_lanes"] is None
    assert result["host_free"] == 0


def test_memory_still_lowers_the_lane_derived_number(monkeypatch):
    """The two limits compose; the tighter one wins.

    Fixing the lane count must not have quietly removed the memory
    ceiling that was added first.
    """
    monkeypatch.setattr(F, "live_workers_detail",
                        lambda: list(NINE_PROCESSES_SIX_LANES))
    monkeypatch.setattr(F, "_live_workers", lambda: 9)
    monkeypatch.setattr(F, "memory_headroom",
                        lambda: {"total_gib": 32.0, "free_gib": 8.0,
                                 "load_pct": 75, "commit_free_gib": 8.0})
    monkeypatch.setattr(F, "_blender_busy", lambda: False)
    monkeypatch.setattr(F, "lane_blockers", lambda repo=None: {
        "human_ruling": [], "unclassified": [], "malformed": [],
        "unclassified_count": 0, "malformed_count": 0})
    monkeypatch.setattr(F, "load_dag", lambda m: _dag([]))
    monkeypatch.setattr(F, "_lane_outcome", lambda t: None)
    monkeypatch.setattr(F, "_has_worktree", lambda t: False)

    result = F.evaluate("AF-TEST")
    # lanes would allow 6; 8.0 GiB free over a 6.0 floor at 1.0 each = 2
    assert result["memory_admits"] == 2
    assert result["host_free"] == 2


# =====================================================================
# 2 - blocked is not finished
# =====================================================================

def _blocked_board(n=14):
    """Pending work, zero admitted workers, and no human decision."""
    return {
        "milestone": "AF-TEST",
        "startable_now": [],
        "running": [],
        "refillable": [],
        "withheld": [{"task_id": f"node-{i}", "reason": "MEMORY_BLOCKED",
                      "why": "4.2 GiB free is at or below the 6.0 GiB floor"}
                     for i in range(n)],
        "orchestrator_defect": False,
        "results_awaiting_review": [],
        "human_decisions_outstanding": [],
        "external_blockers": [],
    }


def test_memory_blocked_work_is_not_a_finished_board():
    """THE DEFECT, stated as the sentence it used to produce."""
    row = V.decide(_blocked_board())
    assert row["verdict"] != V.READY_FOR_GARY
    assert row["why"] != "the board is finished; nothing is left to do"
    assert row["verdict"] == V.RESOURCE_BLOCKED
    assert "not finished" in row["why"]
    assert len(row["blocked"]) == 14


def test_resource_blocked_does_not_interrupt_gary():
    """It is a STATUS, not a decision he owes.

    The honest response is to free memory or wait. Interrupting him for
    it would be the failure `may_interrupt_gary` exists to prevent,
    wearing a different hat.
    """
    row = V.decide(_blocked_board())
    assert row["interrupts_gary"] is False
    # THE REAL ASSERTION. The first version of this line read
    # `is True or True`, which is a tautology and asserts nothing -- I
    # wrote it while reasoning that `nothing_else_useful_remains` is
    # True here, and never checked what the function actually returns.
    # It returns False, because `may_interrupt_gary` refuses on
    # `interrupts_gary` FIRST and only then consults the work clause.
    assert V.may_interrupt_gary(row) is False
    assert row["verdict"] not in (V.READY_FOR_GARY, V.NEEDS_GARY)
    # and the clause the tautology was hiding behind is genuinely true,
    # which is exactly why the verdict must carry the refusal
    assert row["nothing_else_useful_remains"] is True


def test_a_genuinely_finished_board_still_says_finished():
    """The positive control. Refusing to ever say finished fixes nothing."""
    board = _blocked_board(0)
    row = V.decide(board)
    assert row["verdict"] == V.READY_FOR_GARY
    assert row["why"] == "the board is finished; nothing is left to do"


def test_a_human_boundary_still_outranks_a_resource_block():
    """Order matters: a decision Gary owes is not hidden behind RAM."""
    board = _blocked_board()
    board["human_decisions_outstanding"] = [
        {"id": "HUMAN:something", "blocking": True, "question": "?"}]
    row = V.decide(board)
    assert row["verdict"] == V.NEEDS_GARY


def test_running_work_outranks_a_resource_block():
    """A factory with lanes in flight is working, not blocked."""
    board = _blocked_board()
    board["running"] = ["a-lane"]
    row = V.decide(board)
    assert row["verdict"] == V.CONTINUE


def test_backend_unavailable_is_still_external_not_resource():
    """The two must not merge. One is our machine, one is not."""
    board = _blocked_board(0)
    board["withheld"] = [{"task_id": "x", "reason": "BACKEND_UNAVAILABLE",
                          "why": "the provider is down"}]
    board["external_blockers"] = ["x"]
    row = V.decide(board)
    assert row["verdict"] == V.EXTERNAL_BLOCKER


# =====================================================================
# 3 - end to end, through the board mapper
# =====================================================================

def test_assess_reports_resource_blocked_from_a_real_evaluation():
    """The whole path: evaluate -> from_frontier -> decide."""
    evaluation = {
        "milestone": "AF-TEST",
        "startable_now": [], "running": [], "withheld":
            [{"task_id": "n", "reason": "MEMORY_BLOCKED", "why": "no RAM"}],
        "orchestrator_defect": False,
        "human_decisions_outstanding": [],
        "host_capacity": 12, "host_free": 0, "live_workers": 0,
        "blender_busy": False, "blender_lease_holder": None,
    }
    out = B.assess(evaluation=evaluation)
    assert out["verdict"] == V.RESOURCE_BLOCKED
    assert out["board"]["external_blockers"] == [], (
        "a memory block is not an external blocker")
