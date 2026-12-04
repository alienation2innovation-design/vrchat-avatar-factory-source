"""The scheduler stops only for completion, a human boundary or a Lead decision, decided from the ACTUAL task states and the transitive dependency graph.
A task waiting for a lock, slot or backend (or blocked behind one) is WORKING; BLOCKED_DEPENDENCY and NO_SAFE_WORK never establish completion or a human boundary."""
from __future__ import annotations

import plan as P
import schedule as S
from test_no_silent_idle import _heavy, _light, _repo_with_plan, _probe
from test_plan import make_plan, task


def _term(tasks):
    return P.termination(make_plan(tasks))["state"]


def test_a_ready_task_waiting_on_a_held_lock_is_working_not_complete():
    assert _term([_heavy("a")]) == P.WORKING


def test_a_task_blocked_behind_a_resource_waiting_task_is_working_not_a_boundary():
    assert _term([_heavy("a"), _light("b", depends_on=["a"])]) == P.WORKING
    assert _term([_light("a", state="RUNNING"), _light("b", depends_on=["a"]), _light("c", depends_on=["b"])]) == P.WORKING


def test_blocked_dependency_chain_ending_at_gary_is_a_human_boundary():
    assert _term([_light("gate", human_boundary=True), _light("after", depends_on=["gate"]), _light("later", depends_on=["after"])]) == P.HUMAN_ONLY


def test_human_boundary_does_not_hide_independent_work():
    assert _term([_light("gate", human_boundary=True), _light("free")]) == P.WORKING


def test_a_rejected_dependency_is_a_lead_decision_not_completion_and_not_a_human_boundary():
    assert _term([_light("a", state="REJECTED"), _light("b", depends_on=["a"])]) == P.LEAD_NEEDED
    assert _term([_light("a", depends_on=["b"]), _light("b", depends_on=["a"])]) == P.LEAD_NEEDED          # a cycle can never run
    assert _term([_light("b", depends_on=["ghost"])]) == P.LEAD_NEEDED                                       # an unknown dependency can never be satisfied


def test_everything_accepted_is_complete():
    assert _term([_light("a", state="ACCEPTED"), _light("b", state="INTEGRATED", depends_on=["a"])]) == P.PLAN_COMPLETE


def test_run_keeps_cycling_through_a_resource_wait_and_is_bounded(tmp_path):
    # a HEAVY task whose lock is held outside the plan: nothing chosen, nothing in flight, yet the plan is not at a boundary
    repo, _ = _repo_with_plan(tmp_path, [_heavy("waits")])
    slept = []
    report = S.run("sched-test", repo, dry_run=True, max_cycles=5, sleep=slept.append, backends={"claude": False, "cursor": False})
    assert report["stopped_because"] in ("max_cycles", "wait_deadline")
    assert report["cycles"] == 5 and len(slept) == 4
    report = S.run("sched-test", repo, dry_run=True, sleep=lambda s: None, backends={"claude": False, "cursor": False}, wait_deadline_cycles=3)
    assert report["stopped_because"] == "wait_deadline" and report["cycles"] == 3          # bounded, and never reported as completion
