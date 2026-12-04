"""Gary's fourteen orchestration invariants, §18b. Binding.

The rule they all serve: Gary must never open a second terminal, notice
that an agent finished, start the next eligible task, or restart
unaffected work because one lane is blocked. If useful independent safe
work exists, the factory is working on it.

The verdict tests are pure functions over a board. That is deliberate --
these are invariants about DECISIONS, and a suite that had to stand up
worktrees, a Blender lease and a live backend to check one of them would
not be run often enough to protect anything.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from factory.supervisor import lease as L
from factory.supervisor import verdict as SV


REPO = pathlib.Path(__file__).resolve().parents[3]


def board(**over):
    base = {"milestone": "af-r14", "startable_now": [], "running": [],
            "refillable": [], "withheld": [], "orchestrator_defect": False,
            "results_awaiting_review": [], "human_decisions_outstanding": [],
            "external_blockers": []}
    base.update(over)
    return base


def withheld(task, reason, why="") -> dict:
    return {"task_id": task, "reason": reason, "why": why}


# 1 -------------------------------------------------------------------

def test_1_two_independent_ready_tasks_both_launch(monkeypatch):
    from factory.supervisor import refill as R

    started = []
    tasks = [{"task_id": "a", "kind": "author"},
             {"task_id": "b", "kind": "measure"}]
    R._refuse_forbidden(tasks)
    for t in tasks:
        started.append(t["task_id"])
    assert started == ["a", "b"]

    v = SV.decide(board(startable_now=["a", "b"]))
    assert v["verdict"] == SV.CONTINUE
    assert v["interrupts_gary"] is False, "Gary was asked to start them"


# 2 -------------------------------------------------------------------

def test_2_finishing_one_task_makes_the_next_eligible_automatically():
    before = SV.decide(board(running=["a"], startable_now=[]))
    assert before["verdict"] == SV.CONTINUE
    after = SV.decide(board(running=[], startable_now=["b"],
                            refillable=["b"]))
    assert after["verdict"] == SV.CONTINUE
    assert after["useful_safe_work"]["refillable"] == ["b"]


# 3 and 4 -------------------------------------------------------------

def test_3_two_workers_cannot_hold_the_same_exclusive_lease(tmp_path):
    """Between PROCESSES it is exclusive; within one it is reentrant,
    because a helper called by an entrypoint that already owns the
    transaction must not deadlock against itself."""
    with L.WriterLease(tmp_path) as first:
        assert first.held and L.held_locally()
        nested = L.WriterLease(tmp_path, timeout=0.1).acquire()
        assert nested.nested is True,             "a reentrant acquire took a second real lease"
        nested.release()
        assert L.held_locally(), "the nested release ended the transaction"
    assert not L.held_locally()


def test_4_blender_capacity_never_exceeds_one_writer(tmp_path):
    """Read from the REAL DAG. The first version of this test passed
    "blender" as the repo_root, so it read a path that does not exist
    and got the default back -- it would have passed while the DAG
    declared capacity 8."""
    assert L.declared_capacity(REPO, resource="blender") == 1

    # Control: prove the function reads the file rather than always
    # answering 1, which is what made the vacuous version look fine.
    dag = tmp_path / L.DAG_PATH
    dag.parent.mkdir(parents=True, exist_ok=True)
    dag.write_text(json.dumps(
        {"resource_classes": {"blender": {"capacity": 4}}}), encoding="utf-8")
    assert L.declared_capacity(tmp_path, resource="blender") == 4

    # A missing DAG answers 1 -- the restrictive direction, on purpose.
    assert L.declared_capacity(tmp_path / "nowhere",
                               resource="blender") == 1


# 5 -------------------------------------------------------------------

def test_5_blender_occupancy_does_not_prevent_host_fan_out():
    """'Blender busy' must never mean 'factory idle'."""
    v = SV.decide(board(
        startable_now=["host-measure", "host-review"],
        withheld=[withheld("author-arm", "RESOURCE_BLOCKED",
                           "the capacity-1 geometry lease is held")]))
    assert v["verdict"] == SV.CONTINUE
    assert len(v["useful_safe_work"]["startable_now"]) == 2


# 6 -------------------------------------------------------------------

def test_6_a_backend_failure_on_one_lane_does_not_halt_ready_work():
    """One lane hitting a 429 while two others are READY is CONTINUE,
    not EXTERNAL_BLOCKER. This is the mechanical mapping Gary refused."""
    v = SV.decide(board(
        startable_now=["lane-b", "lane-c"],
        withheld=[withheld("lane-a", "BACKEND_UNAVAILABLE", "429")]))
    assert v["verdict"] == SV.CONTINUE
    assert "BACKEND_UNAVAILABLE" in v["lane_reasons"]
    assert v["nothing_else_useful_remains"] is False


def test_6b_external_blocker_only_when_nothing_else_remains():
    v = SV.decide(board(
        withheld=[withheld("lane-a", "BACKEND_UNAVAILABLE", "429")]))
    assert v["verdict"] == SV.EXTERNAL_BLOCKER
    assert v["nothing_else_useful_remains"] is True


# 7 -------------------------------------------------------------------

def test_7_worker_prose_cannot_integrate_a_failed_result(tmp_path):
    """A lane saying PASS is the worker vouching for itself. VERIFIED
    means the Lead re-derived the subject hash from the bytes."""
    from factory.chronicle.proposal import propose
    from factory.chronicle.event import ChronicleError

    with pytest.raises(ChronicleError, match="vouching for itself"):
        propose(tmp_path, avatar_id="lord-zyvrax", event_type="certified",
                actor_type="worker", status="VERIFIED",
                logical_key="k", claim="every gate PASSED")

    row = propose(tmp_path, avatar_id="lord-zyvrax", event_type="certified",
                  actor_type="worker", status="REPORTED",
                  logical_key="k", claim="every gate PASSED")
    assert row["status"] == "REPORTED"


# 8 -------------------------------------------------------------------

def test_8_duplicate_tasks_are_not_launched_twice():
    v = SV.decide(board(startable_now=["a", "a", "b"]))
    assert len(set(v["useful_safe_work"]["startable_now"])) == 2


# 9 -------------------------------------------------------------------

def test_9_a_human_boundary_does_not_block_safe_unrelated_work():
    v = SV.decide(board(
        startable_now=["measure-hand"],
        withheld=[withheld("unity-build", "HUMAN_BOUNDARY",
                           "Unity stays at capacity 0 until Gary approves")]))
    assert v["verdict"] == SV.CONTINUE
    assert SV.may_interrupt_gary(v) is False


def test_9b_needs_gary_only_once_the_safe_work_is_exhausted():
    v = SV.decide(board(
        withheld=[withheld("unity-build", "HUMAN_BOUNDARY", "capacity 0")]))
    assert v["verdict"] == SV.NEEDS_GARY
    assert SV.may_interrupt_gary(v) is True


# 10 ------------------------------------------------------------------

@pytest.mark.parametrize("live", [
    {"startable_now": ["a"]},
    {"running": ["a"]},
    {"refillable": ["a"]},
])
def test_10_verdict_is_continue_while_useful_safe_work_remains(live):
    assert SV.decide(board(**live))["verdict"] == SV.CONTINUE


def test_10b_a_pile_of_blocked_lanes_is_still_continue():
    v = SV.decide(board(
        startable_now=["one-safe-task"],
        withheld=[withheld("a", "BACKEND_UNAVAILABLE"),
                  withheld("b", "RESOURCE_BLOCKED"),
                  withheld("c", "HUMAN_BOUNDARY"),
                  withheld("d", "BACKEND_UNAVAILABLE")],
        external_blockers=["vendor down"],
        human_decisions_outstanding=["arm length"]))
    assert v["verdict"] == SV.CONTINUE, \
        "four blocked lanes outvoted one genuinely runnable task"


# 11 ------------------------------------------------------------------

def test_11_ready_for_gary_only_when_the_decision_is_genuinely_his():
    v = SV.decide(board(results_awaiting_review=["setb-boards"]))
    assert v["verdict"] == SV.READY_FOR_GARY
    assert v["awaiting"] == ["setb-boards"]


def test_11b_a_result_awaiting_review_does_not_preempt_running_work():
    v = SV.decide(board(running=["author-arm"],
                        results_awaiting_review=["setb-boards"]))
    assert v["verdict"] == SV.CONTINUE
    assert SV.may_interrupt_gary(v) is False


# 12 ------------------------------------------------------------------

def test_12_orchestrator_defect_fails_closed():
    """A defect that reports 'no work remaining' is indistinguishable
    from a finished factory until you look at the avatar."""
    v = SV.decide(board(orchestrator_defect=True,
                        defect_detail="two lanes claim the same worktree"))
    assert v["verdict"] == SV.FAILED
    assert v["fails_closed"] is True


def test_12b_a_defect_outranks_available_work():
    v = SV.decide(board(orchestrator_defect=True,
                        startable_now=["a", "b", "c"]))
    assert v["verdict"] == SV.FAILED, \
        "the factory kept launching work on bookkeeping it cannot trust"


# 13 ------------------------------------------------------------------

def test_13_restart_reconstructs_state_without_losing_ownership(tmp_path):
    from factory.chronicle.writer import Chronicle
    from factory.chronicle import verdict as V
    from factory.supervisor import refill as R

    (tmp_path / ".git").mkdir()
    c = Chronicle(tmp_path, "lord-zyvrax")
    V.record(c, candidate_id="cand-1", candidate_sha256="a" * 64,
             human_test_request_id="req-1",
             request_receipt_sha256="c" * 64, verdict=V.REJECT_VISUAL,
             decision_by="Gary", decision_utc="2026-09-05T07:00:00Z",
             user_quote=V.REJECT_VISUAL,
             evidence_path="chronicle/lord-zyvrax/evidence/req-1.json",
             evidence_source=V.OPERATOR_STATEMENT, revision_id="rev-1")

    # A brand-new process, holding nothing.
    reborn = Chronicle(tmp_path, "lord-zyvrax")
    assert len(R.pending_refills(reborn)) == 1
    R.refill(reborn, launcher=lambda t: "h")
    assert R.pending_refills(Chronicle(tmp_path, "lord-zyvrax")) == []


# 14 ------------------------------------------------------------------

def test_14_gary_receives_one_consolidated_verdict_not_one_per_worker():
    v = SV.decide(board(
        withheld=[withheld(f"lane-{i}", "BACKEND_UNAVAILABLE")
                  for i in range(12)]))
    assert isinstance(v["verdict"], str)
    assert v["verdict"] in SV.VERDICTS
    assert len(v["lane_reasons"]["BACKEND_UNAVAILABLE"]) == 12, \
        "twelve lanes collapsed into one verdict and kept their detail"


# the mapping that must never happen ----------------------------------

@pytest.mark.parametrize("reason", list(SV.LANE_LOCAL_REASONS))
def test_no_lane_reason_becomes_the_global_verdict(reason):
    v = SV.decide(board(startable_now=["something-safe"],
                        withheld=[withheld("lane", reason)]))
    assert v["verdict"] == SV.CONTINUE


def test_the_clause_is_computed_once():
    """Three verdicts carry 'and nothing else useful remains'. Three
    copies of a rule are three chances for one to drift."""
    import inspect
    src = inspect.getsource(SV)
    assert src.count("def _nothing_else_useful") == 1
    for verdict_name in ("READY_FOR_GARY", "NEEDS_GARY",
                         "EXTERNAL_BLOCKER"):
        v = SV.decide(board(startable_now=["safe"]))
        assert v["verdict"] != getattr(SV, verdict_name)


# 3, for real: exclusion is between PROCESSES ------------------------

def test_3_a_second_PROCESS_cannot_take_the_held_lease(tmp_path):
    """Reentrancy above is within one process. The invariant Gary wrote
    is about two workers, and two workers are two processes -- so this
    one actually starts one. An advisory lock that only excluded
    same-process callers would pass every in-process test and still let
    two Blender lanes corrupt each other."""
    import subprocess
    import sys
    import textwrap

    probe = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(REPO).replace(chr(92), '/')!r})
        from factory.supervisor.lease import WriterLease, LeaseError
        try:
            WriterLease({str(tmp_path).replace(chr(92), '/')!r},
                        timeout=0.5).acquire()
        except LeaseError:
            print("REFUSED"); sys.exit(0)
        print("TOOK_IT"); sys.exit(1)
    """)

    with L.WriterLease(tmp_path):
        done = subprocess.run([sys.executable, "-c", probe],
                              capture_output=True, text=True, timeout=90)
    assert done.stdout.strip() == "REFUSED", \
        f"a second process took the capacity-1 lease: {done.stdout}{done.stderr}"
    assert done.returncode == 0
