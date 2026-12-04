"""The stop decision is computed, not judged.

WHAT THIS SUITE IS FOR. `factory/supervisor/verdict.py` implemented the
whole stop-decision ladder, fourteen invariants asserted it by name, and
`certification.orchestration_invariants()` reported PASS -- while
`decide()` had ZERO production callers. The invariants were proven
written and never proven obeyed, so a Lead substituting its own judgement
was invisible. Gary had to notice by hand, more than once.

These tests pin the wiring that closes it, and the first one exists
specifically so the wiring cannot be quietly removed again.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from factory.supervisor import board as B
from factory.supervisor import verdict as V
from tools.af import lead as L

REPO_ROOT = Path(__file__).resolve().parents[3]


def _evaluation(**over) -> dict:
    row = {
        "milestone": "af-r14",
        "startable_now": [], "running": [], "withheld": [],
        "orchestrator_defect": False, "human_decisions_outstanding": [],
        "host_capacity": 12, "host_free": 12, "live_workers": 0,
        "blender_busy": False, "blender_lease_holder": None,
    }
    row.update(over)
    return row


def _assessment(**over) -> dict:
    board = B.from_frontier(_evaluation(**{
        k: v for k, v in over.items() if k not in ("refillable",)}),
        refillable=over.get("refillable") or [])
    return {"milestone": "af-r14", "verdict": V.decide(board)["verdict"],
            "verdict_row": V.decide(board), "board": board,
            "capacity": {}, "counts": {}}


# ---------------------------------------------------------------------
# THE GUARD: decide() must keep a production caller
# ---------------------------------------------------------------------

def test_verdict_decide_has_a_production_caller():
    """It had none, and that was the whole defect.

    A repo-wide search once found `decide()` only in
    test_orchestration_invariants.py. If this fails, the stop decision
    has been orphaned again and the Lead is back to judging.
    """
    source = (REPO_ROOT / "factory" / "supervisor" / "board.py").read_text(
        encoding="utf-8")
    assert "V.decide(" in source or "verdict.decide(" in source, (
        "factory/supervisor/board.py no longer calls verdict.decide()")

    # and something outside factory/supervisor/ must call board.assess
    lead_src = (REPO_ROOT / "tools" / "af" / "lead.py").read_text(
        encoding="utf-8")
    assert "B.assess(" in lead_src or "board.assess(" in lead_src


def test_the_board_supplies_every_key_decide_reads():
    board = B.from_frontier(_evaluation())
    assert set(board) == set(B.BOARD_KEYS)
    # a missing key must never be able to read as "no work"
    for key in ("startable_now", "running", "refillable"):
        assert key in board


def test_the_board_is_built_from_measurement_not_written_by_hand():
    """`startable_now` comes from the frontier, never from a literal."""
    src = (REPO_ROOT / "factory" / "supervisor" / "board.py").read_text(
        encoding="utf-8")
    assert 'evaluation.get("startable_now")' in src
    assert "frontier.evaluate(" in src


# ---------------------------------------------------------------------
# EXIT CODES -- the answer the Lead is not allowed to argue with
# ---------------------------------------------------------------------

def test_continue_exits_3_not_0():
    got = _assessment(startable_now=["a"])
    assert got["verdict"] == V.CONTINUE
    assert L.exit_code_for(got) == L.EXIT_CONTINUE == 3


def test_running_work_alone_is_still_continue():
    """A factory with lanes in flight is working, not idle."""
    got = _assessment(running=["a"])
    assert L.exit_code_for(got) == 3


def test_a_pending_refill_alone_is_still_continue():
    """The live case this found on its first run: nothing startable,
    nothing running, and one verdict admitted and never acted on."""
    got = _assessment(refillable=["evt-1"])
    assert got["verdict"] == V.CONTINUE
    assert L.exit_code_for(got) == 3


def test_an_orchestrator_defect_never_exits_0():
    """Gary's spec: 3 == ORCHESTRATOR_DEFECT / idle beside ready work.

    `decide()` calls a defect FAILED because FAILED outranks CONTINUE in
    the verdict ladder. The exit code answers "may the Lead stop?", and
    for that a defect is the canonical you-are-not-done case.
    """
    got = _assessment(orchestrator_defect=True)
    assert got["verdict"] == V.FAILED, "the ladder still fails closed"
    assert L.exit_code_for(got) == 3, "but the exit code says: not done"


def test_failed_exits_4_and_is_not_a_terminal_answer():
    """A FAILED that is NOT a defect. A defect is 3 by design -- see
    exit_code_for: the ladder and the exit code answer different
    questions."""
    got = _assessment()
    got["verdict"] = V.FAILED
    assert L.exit_code_for(got) == L.EXIT_FAILED == 4
    assert L.EXIT_FAILED != L.EXIT_TERMINAL


@pytest.mark.parametrize("verdict", [V.READY_FOR_GARY, V.NEEDS_GARY,
                                     V.EXTERNAL_BLOCKER])
def test_only_a_terminal_verdict_exits_0(verdict):
    got = _assessment()
    got["verdict"] = verdict
    assert L.exit_code_for(got) == 0


def test_an_unknown_verdict_is_a_defect_not_a_pass():
    got = _assessment()
    got["verdict"] = "SOMETHING_NEW"
    assert L.exit_code_for(got) == L.EXIT_FAILED


# ---------------------------------------------------------------------
# THE FAILURE OF THIS SESSION, pinned
# ---------------------------------------------------------------------

def test_a_long_running_test_does_not_empty_the_frontier():
    """The exact mistake that prompted this work.

    A gate running for six minutes is one lane in flight. It says
    nothing about whether other safe work is startable, and it must
    never be the reason the factory reports itself finished.
    """
    got = _assessment(running=["full-gate"], startable_now=["review-a",
                                                            "review-b"])
    assert got["verdict"] == V.CONTINUE
    assert L.exit_code_for(got) == 3
    assert len(got["board"]["startable_now"]) == 2, (
        "a running test emptied the startable frontier")


def test_blocked_lanes_do_not_outvote_one_runnable_task():
    got = _assessment(
        startable_now=["a"],
        withheld=[{"task_id": "b", "reason": "RESOURCE_BLOCKED", "why": ""},
                  {"task_id": "c", "reason": "BACKEND_UNAVAILABLE", "why": ""}])
    assert got["verdict"] == V.CONTINUE


def test_backend_unavailable_becomes_an_external_blocker_entry():
    board = B.from_frontier(_evaluation(withheld=[
        {"task_id": "b", "reason": "BACKEND_UNAVAILABLE", "why": "429"},
        {"task_id": "c", "reason": "RESOURCE_BLOCKED", "why": "blender"}]))
    assert board["external_blockers"] == ["b"]


# ---------------------------------------------------------------------
# FAIL CLOSED
# ---------------------------------------------------------------------

def test_an_unmeasurable_frontier_is_FAILED_not_nothing_to_do(tmp_path):
    """The reading that turns a broken orchestrator into a finished one.

    Run against a directory with no DAG: the answer must be FAILED with
    a non-zero exit, never a terminal verdict.
    """
    done = subprocess.run(
        [sys.executable, "-m", "tools.af.lead", "--json",
         "--milestone", "no-such-milestone"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
    assert done.returncode == L.EXIT_FAILED, done.stdout
    payload = json.loads(done.stdout)
    assert payload["verdict"] == V.FAILED


def test_the_cli_runs_and_reports_a_verdict():
    done = subprocess.run(
        [sys.executable, "-m", "tools.af.lead", "--json"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
    # 5 joined the set when RESOURCE_BLOCKED did. It is an UNDERSTOOD
    # state -- work remains and the machine cannot host it -- and the
    # point of giving it a code was that it stops arriving as 4, which
    # says the supervisor is broken when it is working correctly.
    assert done.returncode in (0, 3, 4, 5)
    payload = json.loads(done.stdout)
    assert payload["verdict"] in V.VERDICTS
    assert set(payload["board"]) == set(B.BOARD_KEYS)


def test_every_withheld_lane_names_a_known_reason():
    """A slot that is idle for no stated reason is the defect."""
    from factory.supervisor import verdict as VV
    board = B.from_frontier(_evaluation(withheld=[
        {"task_id": "b", "reason": "RESOURCE_BLOCKED", "why": "blender"}]))
    for row in board["withheld"]:
        assert row["reason"] in VV.LANE_REASONS
