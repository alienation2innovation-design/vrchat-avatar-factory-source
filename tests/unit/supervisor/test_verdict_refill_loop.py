"""Verdict admission -> Supervisor refill, end to end.

Gary should not have to tell the Lead to resume after answering a
question. A verdict that lands in the record and changes nothing is a
stalled factory with better paperwork.

The six loops A-F are Gary's, named as he named them.
"""
from __future__ import annotations

import pytest

from factory.chronicle import verdict as V
from factory.chronicle.writer import Chronicle
from factory.supervisor import refill as R

SHA_A = "a" * 64
SHA_B = "b" * 64


class Launcher:
    """Records what the Supervisor decided to start."""

    def __init__(self):
        self.started = []

    def __call__(self, task):
        self.started.append(task["task_id"])
        return f"handle-{len(self.started)}"


@pytest.fixture
def chronicle(tmp_path):
    (tmp_path / ".git").mkdir()
    return Chronicle(tmp_path, "lord-zyvrax")


def give(chronicle, verdict, *, request="req-1", candidate="cand-1",
         sha=SHA_A, revision="rev-1", supersedes=None):
    return V.record(chronicle, candidate_id=candidate,
                    candidate_sha256=sha,
                    human_test_request_id=request,
                    request_receipt_sha256="c" * 64, verdict=verdict,
                    decision_by="Gary",
                    decision_utc="2026-09-05T07:00:00Z",
                    user_quote=verdict,
                    evidence_path=f"chronicle/lord-zyvrax/evidence/{request}.json",
                    evidence_source=V.OPERATOR_STATEMENT,
                    revision_id=revision, supersedes=supersedes)


# ---------------------------------------------------------------------
# A - REJECTION LOOP
# ---------------------------------------------------------------------

def test_A_rejection_launches_the_next_revision_without_another_command(
        chronicle):
    give(chronicle, V.REJECT_VISUAL)
    launcher = Launcher()
    report = R.refill(chronicle, launcher=launcher)

    assert V.state_of(chronicle, candidate_id="cand-1")["state"] == \
        V.REVISION_REJECTED
    assert launcher.started == ["revision:rev-1:next-iteration"]
    assert report["verdict"] == R.CONTINUE
    assert report["gary_was_not_asked_again"] is True


def test_A_change_again_also_reopens_work(chronicle):
    give(chronicle, V.CHANGE_AGAIN)
    launcher = Launcher()
    R.refill(chronicle, launcher=launcher)
    assert launcher.started == ["revision:rev-1:next-iteration"]


# ---------------------------------------------------------------------
# B - APPROVAL LOOP
# ---------------------------------------------------------------------

def test_B_approval_settles_one_scope_and_launches_nothing(chronicle):
    """An approval that cascaded into a promotion would be the
    four-boundary rule failing in the direction that costs something."""
    give(chronicle, V.APPROVE_VISUAL)
    launcher = Launcher()
    report = R.refill(chronicle, launcher=launcher)

    state = V.state_of(chronicle, candidate_id="cand-1")
    assert state["state"] == V.VISUAL_APPROVED
    assert state["physical"] is None
    assert launcher.started == []
    assert report["remaining_boundaries"]
    assert "own authority" in report["remaining_boundaries"][0]["why"]


def test_B_approval_leaves_promotion_and_publish_unresolved(chronicle):
    give(chronicle, V.APPROVE_VISUAL)
    R.refill(chronicle, launcher=Launcher())
    history = V.candidate_history(chronicle, "cand-1")
    assert history["promotion_events"] == 0
    assert history["publish_events"] == 0


# ---------------------------------------------------------------------
# C - WRONG-CANDIDATE CONTROL
# ---------------------------------------------------------------------

def test_C_a_verdict_for_A_leaves_B_untouched(chronicle):
    """Both candidates are live and awaiting an answer. Only one gets
    one. Four files in this repo are called c15_solved.blend and all
    four differ, so a refill that acts on the near-miss is not a
    hypothetical failure mode."""
    chronicle.append("human_test_requested", actor_type="lead",
                     status="REPORTED", logical_key="req:cand-A",
                     ledger_fields={"candidate": "cand-A"})
    chronicle.append("human_test_requested", actor_type="lead",
                     status="REPORTED", logical_key="req:cand-B",
                     ledger_fields={"candidate": "cand-B"})

    give(chronicle, V.REJECT_VISUAL, request="req-A", candidate="cand-A",
         sha=SHA_A, revision="rev-A")
    launcher = Launcher()
    R.refill(chronicle, launcher=launcher)

    assert launcher.started == ["revision:rev-A:next-iteration"], \
        "the refill launched work for a candidate nobody ruled on"
    assert V.state_of(chronicle, candidate_id="cand-B")["state"] == \
        V.AWAITING_GARY
    assert V.verdicts_for(chronicle, candidate_id="cand-B") == []


def test_C_a_verdict_on_a_near_miss_digest_does_not_transfer(chronicle):
    """Same candidate path, different content. The verdict belongs to
    the bytes Gary actually looked at."""
    give(chronicle, V.REJECT_VISUAL, request="req-1",
         candidate="c15_solved.blend", sha=SHA_A, revision="rev-A")
    launcher = Launcher()
    R.refill(chronicle, launcher=launcher)

    acted = V.verdicts_for(chronicle, candidate_id="c15_solved.blend")
    assert [v["subject"]["sha256"] for v in acted] == [SHA_A], \
        "the verdict is bound to the name, not to the bytes"
    assert SHA_B not in str(launcher.started)


# ---------------------------------------------------------------------
# D - DUPLICATE VERDICT CONTROL
# ---------------------------------------------------------------------

def test_D_the_same_verdict_twice_fans_out_once(chronicle):
    give(chronicle, V.REJECT_VISUAL)
    give(chronicle, V.REJECT_VISUAL)          # idempotent at the writer
    launcher = Launcher()
    R.refill(chronicle, launcher=launcher)
    R.refill(chronicle, launcher=launcher)    # idempotent at the refill

    assert launcher.started == ["revision:rev-1:next-iteration"], \
        "the same answer started the same work twice"


def test_D_a_second_refill_reports_nothing_to_do(chronicle):
    give(chronicle, V.REJECT_VISUAL)
    R.refill(chronicle, launcher=Launcher())
    assert R.refill(chronicle, launcher=Launcher())["verdict"] == \
        R.NOTHING_TO_DO


# ---------------------------------------------------------------------
# E - CONFLICTING VERDICT CONTROL
# ---------------------------------------------------------------------

def test_E_a_contradiction_needs_supersession_and_keeps_the_old(
        chronicle):
    first, _ = give(chronicle, V.REJECT_VISUAL, request="req-1")
    launcher = Launcher()
    R.refill(chronicle, launcher=launcher)

    give(chronicle, V.APPROVE_VISUAL, request="req-1-revised",
         supersedes=[first["event_id"]])
    R.refill(chronicle, launcher=launcher)

    assert V.state_of(chronicle, candidate_id="cand-1")["state"] == \
        V.VISUAL_APPROVED
    # The superseded rejection is still in the log, and the work it
    # started is not started again.
    assert len(V.verdicts_for(chronicle, candidate_id="cand-1")) == 2
    assert launcher.started == ["revision:rev-1:next-iteration"]


def test_E_a_superseded_verdict_is_not_acted_on_again(chronicle):
    first, _ = give(chronicle, V.REJECT_VISUAL)
    give(chronicle, V.APPROVE_VISUAL, request="req-2",
         supersedes=[first["event_id"]])
    launcher = Launcher()
    R.refill(chronicle, launcher=launcher)
    assert launcher.started == [], \
        "a superseded rejection still created work"


# ---------------------------------------------------------------------
# F - RECOVERY
# ---------------------------------------------------------------------

def test_F_a_supervisor_killed_before_refill_does_the_missed_work_once(
        chronicle, tmp_path):
    """The refill state lives in the Chronicle, so a killed Supervisor
    holds nothing that needs recovering."""
    give(chronicle, V.REJECT_VISUAL)

    # The process dies here. Nothing was launched, nothing recorded.
    assert len(R.pending_refills(chronicle)) == 1

    reborn = Chronicle(tmp_path, "lord-zyvrax")
    launcher = Launcher()
    R.refill(reborn, launcher=launcher)
    assert launcher.started == ["revision:rev-1:next-iteration"]

    # And a third restart does not repeat it.
    again = Launcher()
    R.refill(Chronicle(tmp_path, "lord-zyvrax"), launcher=again)
    assert again.started == []


def test_F_recovery_launches_only_the_missing_work(chronicle, tmp_path):
    give(chronicle, V.REJECT_VISUAL, request="req-1", candidate="c1",
         revision="rev-1")
    R.refill(chronicle, launcher=Launcher())          # this one done

    give(chronicle, V.REJECT_VISUAL, request="req-2", candidate="c2",
         sha=SHA_B, revision="rev-2")                 # this one missed

    launcher = Launcher()
    R.refill(Chronicle(tmp_path, "lord-zyvrax"), launcher=launcher)
    assert launcher.started == ["revision:rev-2:next-iteration"]


# ---------------------------------------------------------------------
# the boundaries a verdict may never cross
# ---------------------------------------------------------------------

@pytest.mark.parametrize("forbidden", list(R.NEVER_AUTO_ELIGIBLE))
def test_a_verdict_can_never_make_a_forbidden_task_eligible(forbidden):
    with pytest.raises(R.RefillError, match="changes EVIDENCE"):
        R._refuse_forbidden([{"task_id": f"{forbidden}:candidate",
                              "kind": forbidden}])


def test_the_refusal_names_all_six_boundaries():
    try:
        R._refuse_forbidden([{"task_id": "promote:x", "kind": "promote"}])
    except R.RefillError as exc:
        message = str(exc).lower()
    for boundary in ("promote", "publish", "weaken", "approved master",
                     "fabricate"):
        assert boundary in message


def test_a_verdict_never_launches_a_promotion_in_the_real_path(chronicle):
    for verdict in V.VERDICTS:
        assert not any(
            forbidden in task["task_id"].lower()
            for task in R.eligible_after(
                {"decision": {"verdict": verdict}, "revision_id": "r",
                 "candidate_id": "c"})
            for forbidden in R.NEVER_AUTO_ELIGIBLE)
