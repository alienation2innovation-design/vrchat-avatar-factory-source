"""The human return path, and the twelve things it must never get wrong.

The factory had a request path and no reply path: 31 requests, ONE
result, 48 of 49 certified candidates carrying no verdict. A gate in
that shape always looks like it is still waiting -- which is how three
completed fixes never reached Gary, and how an audit reading only
artefacts concluded he had never seen a candidate he had worn and
rejected.
"""
from __future__ import annotations

import json

import pytest

from factory.chronicle import verdict as V
from factory.chronicle.event import ChronicleError
from factory.chronicle.writer import Chronicle

SHA_A = "a" * 64
SHA_B = "b" * 64


@pytest.fixture
def chronicle(tmp_path):
    (tmp_path / ".git").mkdir()
    return Chronicle(tmp_path, "lord-zyvrax")


def give(chronicle, verdict=V.REJECT_VISUAL, request="req-1",
         candidate="cand-1", sha=SHA_A, source=V.OPERATOR_STATEMENT,
         **over):
    kw = dict(candidate_id=candidate, candidate_sha256=sha,
              human_test_request_id=request,
              request_receipt_sha256="c" * 64, verdict=verdict,
              decision_by="Gary", decision_utc="2026-09-05T07:00:00Z",
              user_quote=verdict,
              evidence_path=f"chronicle/lord-zyvrax/evidence/{request}.json",
              evidence_source=source)
    kw.update(over)
    return V.record(chronicle, **kw)


def request_row(chronicle, candidate="cand-1", feature="hands"):
    chronicle.append("human_test_requested", actor_type="lead",
                     status="REPORTED", logical_key=f"req:{candidate}",
                     ledger_fields={"candidate": candidate,
                                    "feature": feature})


# 1 -------------------------------------------------------------------

def test_a_request_without_a_verdict_is_awaiting_gary(chronicle):
    request_row(chronicle)
    assert V.state_of(chronicle, "cand-1")["state"] == V.AWAITING_GARY


# 2 and 3 -------------------------------------------------------------

def test_a_verdict_binds_to_the_exact_request(chronicle):
    give(chronicle, request="req-1")
    assert len(V.verdicts_for(chronicle, "req-1")) == 1
    assert V.verdicts_for(chronicle, "req-2") == []


def test_a_verdict_for_candidate_a_cannot_satisfy_candidate_b(chronicle):
    request_row(chronicle, "cand-A")
    request_row(chronicle, "cand-B")
    give(chronicle, verdict=V.APPROVE_VISUAL, request="req-A",
         candidate="cand-A", sha=SHA_A)

    assert V.state_of(chronicle, candidate_id="cand-A")["state"] == \
        V.VISUAL_APPROVED
    assert V.state_of(chronicle, candidate_id="cand-B")["state"] == \
        V.AWAITING_GARY


def test_a_verdict_must_name_the_full_candidate_digest(chronicle):
    """A verdict bound to a NAME is a verdict about whatever happens to
    have that name later -- and four files here are called
    c15_solved.blend."""
    with pytest.raises(ChronicleError, match="FULL sha256"):
        give(chronicle, sha="7fb2dbdbed07")


# 4 -------------------------------------------------------------------

def test_reject_visual_reopens_revision_work(chronicle):
    give(chronicle, verdict=V.REJECT_VISUAL)
    state = V.state_of(chronicle, "req-1")
    assert state["state"] == V.REVISION_REJECTED
    assert state["reopens_revision"] is True


def test_change_again_also_reopens(chronicle):
    give(chronicle, verdict=V.CHANGE_AGAIN)
    assert V.state_of(chronicle, "req-1")["reopens_revision"] is True


# 5 -------------------------------------------------------------------

def test_approve_visual_does_not_imply_physical_qa_pass(chronicle):
    """The one real answer in the ledger proves why: Gary passed FLOOR
    and in the same breath said the arms were poor."""
    give(chronicle, verdict=V.APPROVE_VISUAL)
    state = V.state_of(chronicle, "req-1")
    assert state["state"] == V.VISUAL_APPROVED
    assert state["physical"] is None, \
        "a visual approval silently became a physical pass"


def test_physical_and_visual_are_tracked_separately(chronicle):
    give(chronicle, verdict=V.PHYSICAL_QA_PASS, request="req-1")
    V.record(chronicle, candidate_id="cand-1", candidate_sha256=SHA_A,
             human_test_request_id="req-1b",
             request_receipt_sha256="c" * 64, verdict=V.REJECT_VISUAL,
             decision_by="Gary", decision_utc="2026-09-05T08:00:00Z",
             user_quote=V.REJECT_VISUAL,
             evidence_path="chronicle/lord-zyvrax/evidence/req-1b.json",
             evidence_source=V.OPERATOR_STATEMENT)
    state = V.state_of(chronicle, candidate_id="cand-1")
    assert state["physical"] == V.PHYSICAL_QA_PASS
    assert state["visual"] == V.REJECT_VISUAL
    assert state["state"] == V.REVISION_REJECTED


# 6 and 7 -------------------------------------------------------------

def test_physical_qa_pass_does_not_imply_promotion(chronicle):
    give(chronicle, verdict=V.PHYSICAL_QA_PASS)
    history = V.candidate_history(chronicle, "cand-1")
    assert history["promotion_events"] == 0
    assert "four separate boundaries" in history["boundaries"]


def test_promotion_does_not_imply_publish_authorisation(chronicle):
    chronicle.append("promoted", actor_type="lead", status="REPORTED",
                     logical_key="p", subject={"path": "m.blend",
                                               "sha256": SHA_B})
    history = V.candidate_history(chronicle, "cand-1")
    assert history["publish_events"] == 0


def test_the_scope_of_a_visual_verdict_excludes_the_rest(chronicle):
    event, _ = give(chronicle, verdict=V.APPROVE_VISUAL)
    scope = event["decision"]["scope"].lower()
    assert "looks" in scope
    for excluded in ("worn", "promotion", "publishing"):
        assert excluded in scope


# 8 -------------------------------------------------------------------

def test_a_chat_only_verdict_stays_honestly_sourced(chronicle):
    event, _ = give(chronicle, source=V.SESSION_TRANSCRIPT)
    assert event["status"] == "REPORTED", \
        "a verdict resting on a conversation was recorded as VERIFIED"
    assert event["evidence_source"] == V.SESSION_TRANSCRIPT


def test_an_artifact_backed_verdict_is_verified(chronicle):
    event, _ = give(chronicle, source=V.ARTIFACT_VERIFIED)
    assert event["status"] == "VERIFIED"


def test_an_unknown_evidence_source_is_refused(chronicle):
    with pytest.raises(ChronicleError, match="evidence source"):
        give(chronicle, source="somebody said so")


# 10 ------------------------------------------------------------------

def test_duplicate_verdict_submission_is_idempotent(chronicle):
    first, created_first = give(chronicle)
    second, created_second = give(chronicle)
    assert created_first is True and created_second is False
    assert first["event_id"] == second["event_id"]
    assert len(V.verdicts_for(chronicle, "req-1")) == 1


# 11 ------------------------------------------------------------------

def test_a_conflicting_verdict_needs_explicit_supersession(chronicle):
    first, _ = give(chronicle, verdict=V.REJECT_VISUAL, request="req-1")
    # A second answer to the SAME request without supersession is
    # absorbed as the same event -- it cannot silently overwrite.
    _, created = give(chronicle, verdict=V.APPROVE_VISUAL,
                      request="req-1")
    assert created is False
    assert V.state_of(chronicle, "req-1")["state"] == V.REVISION_REJECTED

    # Explicit supersession is the only way the answer changes.
    V.record(chronicle, candidate_id="cand-1", candidate_sha256=SHA_A,
             human_test_request_id="req-1-revised",
             request_receipt_sha256="c" * 64, verdict=V.APPROVE_VISUAL,
             decision_by="Gary", decision_utc="2026-09-05T09:00:00Z",
             user_quote=V.APPROVE_VISUAL,
             evidence_path="chronicle/lord-zyvrax/evidence/req-1-revised.json",
             evidence_source=V.OPERATOR_STATEMENT,
             supersedes=[first["event_id"]])
    assert V.state_of(chronicle, candidate_id="cand-1")["state"] == \
        V.VISUAL_APPROVED


def test_the_superseded_verdict_is_still_in_the_record(chronicle):
    first, _ = give(chronicle, verdict=V.REJECT_VISUAL)
    V.record(chronicle, candidate_id="cand-1", candidate_sha256=SHA_A,
             human_test_request_id="req-2",
             request_receipt_sha256="c" * 64, verdict=V.APPROVE_VISUAL,
             decision_by="Gary", decision_utc="2026-09-05T09:00:00Z",
             user_quote=V.APPROVE_VISUAL,
             evidence_path="chronicle/lord-zyvrax/evidence/req-2.json",
             evidence_source=V.OPERATOR_STATEMENT,
             supersedes=[first["event_id"]])
    all_verdicts = V.verdicts_for(chronicle, candidate_id="cand-1")
    assert len(all_verdicts) == 2
    assert [v for v in all_verdicts if v["superseded"]]


# 12 ------------------------------------------------------------------

def test_receipts_are_never_mutated(chronicle):
    """A request is evidence of WHAT WAS ASKED. Editing it to add the
    answer destroys that."""
    request_row(chronicle)
    before = json.dumps(chronicle.read(), sort_keys=True)
    give(chronicle, verdict=V.APPROVE_VISUAL)
    after = chronicle.read()
    request = [e for e in after
               if e["event_type"] == "human_test_requested"][0]
    assert json.loads(before)[0] == request
    assert "verdict" not in request
    assert "decision" not in request


# historical reconciliation -------------------------------------------

def test_requests_with_no_verdict_are_not_called_unanswered(chronicle):
    """Gary may well have answered out loud -- the R1 rejection is a
    proven case. The honest label is that no durable verdict was FOUND."""
    request_row(chronicle, "cand-1")
    request_row(chronicle, "cand-2")
    give(chronicle, verdict=V.APPROVE_VISUAL, request="cand-1",
         candidate="cand-1")

    open_rows = V.unanswered_requests(chronicle)
    assert [r["human_test_request_id"] for r in open_rows] == ["cand-2"]
    assert open_rows[0]["state"] == V.NO_DURABLE_VERDICT_FOUND


def test_an_unknown_verdict_word_is_refused(chronicle):
    with pytest.raises(ChronicleError, match="not a human verdict"):
        give(chronicle, verdict="LOOKS_FINE")


# --- receipt paths (added 2026-09-11, Lord Z local-console ceremony) ----------------

def test_a_verdict_may_carry_both_receipt_files_by_path_and_hash(chronicle):
    event, created = V.record(
        chronicle, candidate_id="cand-lz", candidate_sha256="c" * 64,
        human_test_request_id="vr-1", request_receipt_sha256="d" * 64,
        verdict=V.APPROVE_VISUAL, decision_by="Gary Barrios",
        decision_utc="2026-09-11T00:00:00Z", gate="GATE-LZ-COMPONENT-TAIL-VISUAL",
        user_quote="APPROVE_VISUAL abc123",
        evidence_path="chronicle/lord-zyvrax/visual-evidence/vr-1/response-APPROVE_VISUAL.json",
        evidence_source=V.RUNTIME_LOG,
        request_receipt_path="chronicle/lord-zyvrax/visual-evidence/vr-1/request-receipt.json",
        response_receipt_path="chronicle/lord-zyvrax/visual-evidence/vr-1/response-APPROVE_VISUAL.json",
        response_receipt_sha256="e" * 64)
    assert created
    assert event["request_receipt_path"].endswith("request-receipt.json")
    assert event["response_receipt_sha256"] == "e" * 64
    assert event["status"] == "VERIFIED"


def test_a_verdict_without_receipt_paths_is_unchanged(chronicle):
    event, _ = give(chronicle, source=V.ARTIFACT_VERIFIED)
    assert "request_receipt_path" not in event
    assert "response_receipt_path" not in event
