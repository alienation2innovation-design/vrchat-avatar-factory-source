"""A machine may not retract one of Gary's decisions.

THE INCIDENT THIS PINS. On 2026-09-06 a Lead event closing the R1 arm
line of work declared `supersedes` on Gary's REJECT_VISUAL of that
candidate. It meant "stop scheduling this". Because `superseded_ids()`
honored every declared edge unconditionally, what it actually did was
delete his rejection from every live view in the factory:

  * `verdict.state_of` reported the visual verdict as None;
  * `current_status` counted 0 verdicts resting on unverifiable
    SESSION_TRANSCRIPT evidence, where the honest answer is 1.

`visualapproval.resolve_visual_approval` -- the gate that decides
whether a candidate carries an approval -- filters superseded decisions
through the same authority and would have been the dangerous one. It
escaped because it binds by GATE and candidate digest, and that event
carries neither. Luck, not design: the same edge aimed at a gate-scoped
rejection is how a rejected candidate walks forward.

Two tests here are about the RULE and two are about the DUPLICATE that
let the rule be bypassed: `tools/af/current_status.py` carried its own
copy of the supersession loop, so the report contradicted the ledger it
cites. It now delegates.
"""
from __future__ import annotations

import json

import pytest

from factory.chronicle import writer as W

#: Part of the RECORD != LIVE STATE regression category -- records
#: read as present-tense truth. `pytest -m record_not_live` runs it
#: whole; tests/unit/supervisor/test_record_is_not_live_state.py is
#: its home and states the rule.
pytestmark = pytest.mark.record_not_live


def _row(event_id, event_type, actor_type, supersedes=None, **extra):
    row = {"event_id": event_id, "event_type": event_type,
           "actor_type": actor_type}
    if supersedes:
        row["supersedes"] = list(supersedes)
    row.update(extra)
    return row


GARY_VERDICT = _row("v1", "decided", "gary",
                    decision={"verdict": "REJECT_VISUAL"})


# ---------------------------------------------------------------------
# the rule
# ---------------------------------------------------------------------

def test_a_lead_event_may_not_supersede_a_human_verdict():
    lead_note = _row("n1", "superseded", "lead", supersedes=["v1"])
    assert W.may_supersede(lead_note, GARY_VERDICT) is False


@pytest.mark.parametrize("actor", ["lead", "supervisor", "worker",
                                   "instrument"])
def test_no_machine_actor_may_retract_a_human_verdict(actor):
    """Not one of them, by any event type. Enumerated, not assumed."""
    for event_type in ("superseded", "note", "decided", "certified",
                       "promoted"):
        by = _row("x", event_type, actor, supersedes=["v1"])
        assert W.may_supersede(by, GARY_VERDICT) is False, (
            f"{actor}/{event_type} was allowed to retract Gary")


def test_gary_may_change_his_own_mind():
    """The rule scopes WHO, never WHETHER. A later human verdict wins."""
    later = _row("v2", "decided", "gary",
                 supersedes=["v1"], decision={"verdict": "APPROVE_VISUAL"})
    assert W.may_supersede(later, GARY_VERDICT) is True


def test_every_non_verdict_edge_is_honored_exactly_as_before():
    """The fix may not quietly invalidate history it was not written to
    judge. promoted-over-promoted, certified-over-certified and
    note-over-note are the shapes this log actually contains."""
    for kind in ("promoted", "certified", "note"):
        target = _row("t", kind, "lead")
        by = _row("b", kind, "lead", supersedes=["t"])
        assert W.may_supersede(by, target) is True


def test_a_dangling_edge_is_honored_not_treated_as_a_violation():
    """An edge naming an id the log does not contain says nothing about
    a human verdict. Refusing it would turn a typo into a silent
    resurrection of whatever it meant to retract."""
    by = _row("b", "superseded", "lead", supersedes=["missing"])
    assert W.may_supersede(by, None) is True


# ---------------------------------------------------------------------
# the rule, through the real reader
# ---------------------------------------------------------------------

@pytest.fixture()
def chronicle(tmp_path):
    path = tmp_path / "chronicle" / "zz"
    path.mkdir(parents=True)
    rows = [GARY_VERDICT,
            _row("n1", "superseded", "lead", supersedes=["v1"]),
            _row("p1", "promoted", "lead"),
            _row("p2", "promoted", "lead", supersedes=["p1"])]
    (path / "events.jsonl").write_bytes(
        "".join(json.dumps(r) + "\n" for r in rows).encode("utf-8"))
    return W.Chronicle(tmp_path, "zz")


def test_superseded_ids_drops_the_illegitimate_edge(chronicle):
    assert chronicle.superseded_ids() == {"p1"}


def test_supersession_edges_still_reports_the_declaration(chronicle):
    """The declaration is not erased -- it is DENIED, visibly.

    A scheduler legitimately reads it: 'the Lead closed this line of
    work' is a real fact about the plan even when the Lead had no
    standing to retract the verdict underneath it.
    """
    edges = {e["target"]: e for e in chronicle.supersession_edges()}
    assert edges["v1"]["honored"] is False
    assert edges["v1"]["target_actor_type"] == "gary"
    assert edges["p1"]["honored"] is True


# ---------------------------------------------------------------------
# the duplicate that let the rule be bypassed
# ---------------------------------------------------------------------

def test_current_status_does_not_reimplement_the_rule():
    """It had its own four-line copy, and the copy did not learn."""
    from tools.af import current_status as CS

    rows = [GARY_VERDICT, _row("n1", "superseded", "lead",
                               supersedes=["v1"])]
    assert CS._superseded_ids(rows) == set(), (
        "the status report is honoring an edge the ledger refuses")


def test_the_live_log_has_exactly_one_refused_edge():
    """Measured against the real chronicle, not a fixture.

    The scoped rule was checked against every event in this avatar's
    history and changed the disposition of precisely one edge. If a
    second ever appears, someone is retracting Gary again and this test
    is the place that says so out loud.
    """
    chron = W.Chronicle(".", "lord-zyvrax")
    refused = [e for e in chron.supersession_edges() if not e["honored"]]
    assert len(refused) == 1, [
        (e["by"], e["by_event_type"], e["target_event_type"])
        for e in refused]
    assert refused[0]["target_event_type"] == "decided"
    assert refused[0]["target_actor_type"] == "gary"


def test_gary_s_rejection_is_still_the_standing_visual_verdict():
    """The end-to-end property the incident broke."""
    from factory.chronicle import verdict as V

    chron = W.Chronicle(".", "lord-zyvrax")
    state = V.state_of(chron)
    assert state["visual"] == "REJECT_VISUAL", (
        f"the standing visual verdict reads {state['visual']!r}; a Lead "
        f"event has retracted one of Gary's decisions")
    assert state["state"] == "REVISION_REJECTED"


# ---------------------------------------------------------------------
# the asymmetry -- the half of the rule that must NOT be tightened
# ---------------------------------------------------------------------
#
# Discovered by widening the gate rather than by reasoning: the first
# version of this rule refused every machine retraction of a human
# verdict, and `test_lb_freeze.py::test_clause_3_supersession_alone_
# reads_as_superseded` failed. It was right to. A correction saying "that
# approval was overtaken" removes a permission, and blocking it would
# leave a candidate APPROVED that the factory had decided was not.

APPROVAL = _row("a1", "decided", "gary",
                decision={"verdict": "APPROVE_VISUAL"})


def test_a_machine_may_withdraw_a_human_approval():
    """The safe direction. Toward RED, never toward green."""
    correction = _row("c1", "superseded", "lead", supersedes=["a1"])
    assert W.may_supersede(correction, APPROVAL) is True


@pytest.mark.parametrize("refusal", W.REFUSAL_VERDICTS)
def test_a_machine_may_not_withdraw_any_human_refusal(refusal):
    target = _row("r1", "decided", "gary", decision={"verdict": refusal})
    lead = _row("c1", "superseded", "lead", supersedes=["r1"])
    assert W.may_supersede(lead, target) is False, refusal
    gary = _row("g2", "decided", "gary", supersedes=["r1"],
                decision={"verdict": "APPROVE_VISUAL"})
    assert W.may_supersede(gary, target) is True, refusal


def test_a_cancelled_question_is_not_a_refusal():
    """CANCELLED approves nothing, so withdrawing it grants nothing."""
    target = _row("x1", "decided", "gary", decision={"verdict": "CANCELLED"})
    lead = _row("c1", "superseded", "lead", supersedes=["x1"])
    assert W.may_supersede(lead, target) is True


def test_a_verdict_with_no_decision_block_is_not_treated_as_a_refusal():
    """Fail OPEN here, deliberately. A malformed row is not evidence
    that Gary refused anything, and reading it as one would let a
    missing field block corrections nobody can explain."""
    target = _row("m1", "decided", "gary")
    lead = _row("c1", "superseded", "lead", supersedes=["m1"])
    assert W.may_supersede(lead, target) is True


def test_the_refusal_vocabulary_matches_the_verdict_module():
    """`writer.py` restates the list instead of importing it, to keep
    the single canonical writer independent of the vocabulary layer
    above it. That is only safe while something pins the two together.
    """
    from factory.chronicle import verdict as V

    derived = tuple(v for v in V.VERDICTS
                    if v in (V.REJECT_VISUAL, V.CHANGE_AGAIN,
                             V.PHYSICAL_QA_FAIL))
    assert set(W.REFUSAL_VERDICTS) == set(derived)
    assert set(W.REFUSAL_VERDICTS) <= set(V.VERDICTS), (
        "writer names a refusal verdict that is not in the vocabulary")
    approvals = set(V.VERDICTS) - set(W.REFUSAL_VERDICTS)
    assert {V.APPROVE_VISUAL, V.PHYSICAL_QA_PASS} <= approvals, (
        "an approval has been classified as a refusal; a correction "
        "withdrawing it would stop landing")


def test_a_relay_face_verdict_is_a_human_verdict_so_a_machine_cannot_withdraw_a_refusal():
    """face_assembly_record kind=verdict by gary is Gary's answer (factory.qa.face_records); a lead row may withdraw his APPROVE but never his REJECT."""
    from factory.chronicle import writer as W
    def verdict(v):
        return {"event_type": "face_assembly_record", "kind": "verdict", "actor_type": "gary", "decision": {"verdict": v}}
    lead = {"event_type": "superseded", "actor_type": "lead"}
    assert W.is_human_verdict(verdict("REJECT_VISUAL")) and W.may_supersede(lead, verdict("REJECT_VISUAL")) is False
    assert W.may_supersede(lead, verdict("CHANGE_AGAIN")) is False
    assert W.may_supersede(lead, verdict("APPROVE_VISUAL")) is True
    # a lead-authored transition row is not a human verdict
    assert not W.is_human_verdict({"event_type": "face_assembly_record", "kind": "region_accepted", "actor_type": "lead"})
    assert not W.is_human_verdict({"event_type": "face_assembly_record", "kind": "verdict", "actor_type": "lead"})
