"""The human RETURN path. The factory had a request path and no reply path.

THE STRUCTURAL DEFECT THIS CLOSES, measured before it was named: 31
`human_test_requested` rows, ONE `human_test_result`. 49 candidate
receipts on disk, 18 of them with no ledger row at all, and 48 of 49
carrying no recorded verdict. Every receipt's `physical_qa` reads
ABSENT and `attestation` null -- INCLUDING the one candidate Gary
passed -- because receipts are written at request time and never
updated.

So the factory could ask a human a question and had nowhere to put the
answer. A gate in that shape will always look like it is still waiting,
which is exactly how three completed fixes never reached Gary, and how
an audit reading only artefacts concluded he had never seen a candidate
he had in fact worn and rejected.

RECEIPTS STAY IMMUTABLE. A request is evidence of WHAT WAS ASKED, and
editing it to add the answer destroys that. The verdict is a SEPARATE,
LINKED record that names the request by its own digest. Current state is
DERIVED by joining the two, never by mutating either.

SIX VERDICTS, AND THEY DO NOT COLLAPSE INTO EACH OTHER:

    APPROVE_VISUAL     Gary likes how it looks.
    REJECT_VISUAL      Gary does not.
    CHANGE_AGAIN       not a rejection of the work, a request for more.
    PHYSICAL_QA_PASS   it behaved correctly when worn.
    PHYSICAL_QA_FAIL   it did not.
    CANCELLED          the question stopped mattering.

APPROVE_VISUAL DOES NOT IMPLY PHYSICAL_QA_PASS. The one real answer in
the whole ledger proves why: Gary passed the FLOOR feature -- "feet on
the floor, horizon at eye level, not sunk" -- and in the same breath
said "arms/hands separately reported poor". One candidate, one wear,
a pass and a complaint about different things. Collapsing those two
into a single "approved" is how a factory tells itself a lie.

And neither implies promotion, and promotion does not imply publish
authorisation. Four separate boundaries, four separate records.

EVIDENCE SOURCE IS PART OF THE RECORD, not a footnote. A verdict Gary
gave in conversation is real and worth keeping, and it is NOT
artefact-verified. Saying so is the difference between recovering
history and inventing it.
"""
from __future__ import annotations

from factory.chronicle.event import ChronicleError, build

SCHEMA = "af-human-verdict/1"

APPROVE_VISUAL = "APPROVE_VISUAL"
REJECT_VISUAL = "REJECT_VISUAL"
CHANGE_AGAIN = "CHANGE_AGAIN"
PHYSICAL_QA_PASS = "PHYSICAL_QA_PASS"
PHYSICAL_QA_FAIL = "PHYSICAL_QA_FAIL"
CANCELLED = "CANCELLED"

VERDICTS = (APPROVE_VISUAL, REJECT_VISUAL, CHANGE_AGAIN,
            PHYSICAL_QA_PASS, PHYSICAL_QA_FAIL, CANCELLED)

#: Verdicts that say something about how it LOOKS.
VISUAL_VERDICTS = (APPROVE_VISUAL, REJECT_VISUAL, CHANGE_AGAIN)
#: Verdicts that say something about how it BEHAVED when worn.
PHYSICAL_VERDICTS = (PHYSICAL_QA_PASS, PHYSICAL_QA_FAIL)

#: Where the answer came from. Ordered strongest first. A verdict is
#: never silently upgraded across this list.
ARTIFACT_VERIFIED = "ARTIFACT_VERIFIED"
RUNTIME_LOG = "RUNTIME_LOG"
REVIEW_PACKET = "REVIEW_PACKET"
SCREENSHOT = "SCREENSHOT"
SESSION_TRANSCRIPT = "SESSION_TRANSCRIPT"
OPERATOR_STATEMENT = "OPERATOR_STATEMENT"

EVIDENCE_SOURCES = (ARTIFACT_VERIFIED, RUNTIME_LOG, REVIEW_PACKET,
                    SCREENSHOT, SESSION_TRANSCRIPT, OPERATOR_STATEMENT)

#: Sources that cannot be re-derived from the repository. A verdict
#: resting on one of these is REPORTED, never VERIFIED, and the
#: distinction is the whole point of keeping the field.
UNVERIFIABLE_SOURCES = (SESSION_TRANSCRIPT, OPERATOR_STATEMENT)

# -- derived lifecycle -------------------------------------------------
AWAITING_GARY = "AWAITING_GARY"
REVISION_REJECTED = "REVISION_REJECTED"
VISUAL_APPROVED = "VISUAL_APPROVED"
PHYSICALLY_VERIFIED = "PHYSICAL_QA_PASS"
PHYSICALLY_FAILED = "PHYSICAL_QA_FAIL"
CANCELLED_STATE = "CANCELLED"
NO_DURABLE_VERDICT_FOUND = "NO_DURABLE_VERDICT_FOUND"

#: The identity a verdict must carry to bind to exactly one request.
REQUIRED_IDENTITY = ("avatar_id", "candidate_id", "candidate_sha256",
                     "human_test_request_id", "request_receipt_sha256",
                     "verdict", "decision_by", "decision_utc",
                     "evidence_source")

#: A VISUAL verdict carries one more thing: the gate it answers.
#:
#: `factory/visualapproval.py` will not return VERIFIED_APPROVAL unless
#: the decision names the same gate it was asked about -- an approval of
#: the face gate does not approve the rig gate. Until `record()` took a
#: gate, no verdict admitted through it could ever satisfy that clause,
#: and the only gate-scoped row in the whole chronicle
#: (`GATE-LB-VR1-VISUAL`, seq 44) had to be built directly. The
#: `z31-visual-approval` lane reported that gap rather than widening the
#: clause to close it, which was right: widening clause 5 would have
#: been tuning the instrument to fit the data.
#:
#: A physical verdict has no gate. It is about how the thing BEHAVED
#: when worn, and that question is not per-gate -- so passing one is
#: refused.
#:
#: `gate` IS OPTIONAL AND DELIBERATELY NOT ENFORCED HERE. Requiring it
#: would refuse every ungated visual verdict this repository has already
#: recorded, and it would be a policy change wearing a bug fix's
#: clothes. It is not needed either: an ungated visual verdict is real
#: history and simply cannot satisfy clause 5, so the resolver returns
#: PENDING for it. Fail-closed already, without invalidating the record.
REQUIRED_VISUAL_IDENTITY = REQUIRED_IDENTITY + ("gate",)


def record(chronicle, *, candidate_id, candidate_sha256,
           human_test_request_id, request_receipt_sha256, verdict,
           decision_by, decision_utc, gate=None, user_feedback_text=None,
           user_quote=None, evidence_path=None,
           evidence_source=OPERATOR_STATEMENT, revision_id=None,
           runtime_identity=None, supersedes=None, admitted_by="lead",
           request_receipt_path=None, response_receipt_path=None,
           response_receipt_sha256=None):
    """Append one human verdict, bound to exactly one request and --
    when it is a visual verdict -- to exactly one gate.

    Returns `(event, created)`. Re-recording the same verdict for the
    same request is a no-op, because the event id is derived from the
    identity -- a Lead entering an answer twice must not produce two
    answers.

    THE GATE IS PART OF THE LOGICAL KEY when one is given, so two
    verdicts on the same request about DIFFERENT gates are two events.
    Without that they would share `verdict:<request_id>`, collide on
    identity, and the second gate's answer would silently no-op into the
    first gate's row. A verdict recorded before this existed keeps the
    ungated key and is unaffected.
    """
    from factory.qa import packet_guard as _PG
    if _PG.sha_is_region_only(chronicle.repo_root, chronicle.avatar_id, str(candidate_sha256)):
        raise ChronicleError(f"candidate {str(candidate_sha256)[:16]}... is a REGION_ONLY diagnostic packet; a human verdict about the avatar can never bind it")
    if verdict not in VERDICTS:
        raise ChronicleError(
            f"{verdict!r} is not a human verdict. The verdicts are "
            f"{list(VERDICTS)}, and they deliberately do not collapse: "
            f"APPROVE_VISUAL is not PHYSICAL_QA_PASS, and neither is "
            f"promotion.")
    if evidence_source not in EVIDENCE_SOURCES:
        raise ChronicleError(
            f"{evidence_source!r} is not an evidence source; the sources "
            f"are {list(EVIDENCE_SOURCES)}. A verdict without a stated "
            f"source cannot be weighed later.")
    if gate and verdict in PHYSICAL_VERDICTS:
        raise ChronicleError(
            f"{verdict!r} is about how the candidate BEHAVED when worn, "
            f"which is not a per-gate question. Passing gate={gate!r} "
            f"would record a physical result as though it answered a "
            f"visual gate, and those are two of the four boundaries this "
            f"module exists to keep apart.")
    if not candidate_sha256 or len(candidate_sha256) != 64:
        raise ChronicleError(
            "a verdict must name the candidate's FULL sha256. A verdict "
            "bound to a name instead of bytes is a verdict about "
            "whatever happens to have that name later.")

    # A verdict resting on a conversation is REPORTED. Saying so is the
    # difference between recovering history and inventing it.
    status = ("REPORTED" if evidence_source in UNVERIFIABLE_SOURCES
              else "VERIFIED")

    event = build(
        avatar_id=chronicle.avatar_id,
        event_type="decided",
        actor_type="gary",
        status=status,
        revision_id=revision_id,
        logical_key=(f"verdict:{human_test_request_id}:{gate}" if gate
                     else f"verdict:{human_test_request_id}"),
        subject={"path": f"candidate:{candidate_id}",
                 "sha256": candidate_sha256},
        decision={"verdict": verdict, "by": decision_by,
                  "scope": _scope_of(verdict)},
        gate=gate,
        candidate_id=candidate_id,
        human_test_request_id=human_test_request_id,
        request_receipt_sha256=request_receipt_sha256,
        decision_utc=decision_utc,
        user_feedback_text=user_feedback_text,
        user_quote=user_quote,
        evidence_path=evidence_path,
        evidence_source=evidence_source,
        runtime_identity=runtime_identity,
        supersedes=supersedes,
        # OPTIONAL, added 2026-09-11 for the Lord Z local-console
        # ceremony: the two receipt FILES a GATE-LZ-* resolver reopens
        # and rehashes. Absent on every historical verdict, which keeps
        # its exact meaning.
        request_receipt_path=request_receipt_path,
        response_receipt_path=response_receipt_path,
        response_receipt_sha256=response_receipt_sha256,
        why=("the human RETURN path. The request receipt is NOT edited: "
             "it is immutable evidence of what was asked, and this is a "
             "separate linked record of what came back."))
    return chronicle.append_event(event, admitted_by=admitted_by)


def _scope_of(verdict) -> str:
    if verdict in VISUAL_VERDICTS:
        return ("how this candidate LOOKS, and nothing else. Not its "
                "behaviour when worn, not promotion, not publishing.")
    if verdict in PHYSICAL_VERDICTS:
        return ("how this candidate BEHAVED when worn, and nothing else. "
                "Not whether it looks right, not promotion, not "
                "publishing.")
    return "the question was withdrawn. It approves nothing."


# ---------------------------------------------------------------------
# the derived view
# ---------------------------------------------------------------------

def verdicts_for(chronicle, request_id=None, candidate_id=None) -> list:
    """Every verdict bound to a request or candidate, in order."""
    out = []
    superseded = chronicle.superseded_ids()
    for event in chronicle.read():
        if event.get("event_type") != "decided":
            continue
        if not event.get("human_test_request_id"):
            continue
        if request_id and event["human_test_request_id"] != request_id:
            continue
        if candidate_id and event.get("candidate_id") != candidate_id:
            continue
        event = dict(event)
        event["superseded"] = event["event_id"] in superseded
        out.append(event)
    return out


def state_of(chronicle, request_id=None, candidate_id=None) -> dict:
    """The DERIVED lifecycle state. Nothing historical is mutated.

    Visual and physical answers are tracked separately, because they are
    separate questions and a candidate can be visually rejected and
    physically fine at the same time -- which is precisely what happened
    on the one candidate that ever got an answer.
    """
    live = [v for v in verdicts_for(chronicle, request_id, candidate_id)
            if not v["superseded"]]
    if not live:
        return {"state": AWAITING_GARY, "visual": None, "physical": None,
                "verdicts": 0,
                "why": ("a request exists and no durable verdict is bound "
                        "to it")}

    visual = next((v for v in reversed(live)
                   if v["decision"]["verdict"] in VISUAL_VERDICTS), None)
    physical = next((v for v in reversed(live)
                     if v["decision"]["verdict"] in PHYSICAL_VERDICTS),
                    None)
    cancelled = any(v["decision"]["verdict"] == CANCELLED for v in live)

    if cancelled and not visual and not physical:
        state = CANCELLED_STATE
    elif visual and visual["decision"]["verdict"] in (REJECT_VISUAL,
                                                      CHANGE_AGAIN):
        state = REVISION_REJECTED
    elif visual and visual["decision"]["verdict"] == APPROVE_VISUAL:
        state = VISUAL_APPROVED
    elif physical:
        state = (PHYSICALLY_VERIFIED
                 if physical["decision"]["verdict"] == PHYSICAL_QA_PASS
                 else PHYSICALLY_FAILED)
    else:
        state = AWAITING_GARY

    return {
        "state": state,
        "visual": visual["decision"]["verdict"] if visual else None,
        "physical": physical["decision"]["verdict"] if physical else None,
        "verdicts": len(live),
        "reopens_revision": state == REVISION_REJECTED,
        "why": ("visual and physical are tracked separately and never "
                "collapsed. APPROVE_VISUAL does not imply "
                "PHYSICAL_QA_PASS, and neither implies promotion or "
                "publish authorisation."),
    }


def candidate_history(chronicle, candidate_id) -> dict:
    """WHAT HAPPENED TO THIS CANDIDATE -- one authoritative join.

    request + runtime identity + human verdict + physical QA +
    promotion state + publish state, derived, never hand-maintained.
    """
    events = chronicle.read()
    requests, runtime, promoted, published = [], [], [], []
    for event in events:
        kind = event.get("event_type")
        if kind == "human_test_requested" and \
                candidate_id in str(event.get("ledger_fields") or {}):
            requests.append(event)
        elif kind == "runtime_identity":
            runtime.append(event)
        elif kind in ("promoted", "platform_uploaded",
                      "platform_server_confirmed"):
            (promoted if kind == "promoted" else published).append(event)

    state = state_of(chronicle, candidate_id=candidate_id)
    return {
        "schema": "af-candidate-history/1",
        "candidate_id": candidate_id,
        "requests": len(requests),
        "verdicts": verdicts_for(chronicle, candidate_id=candidate_id),
        "derived_state": state,
        "runtime_identity_events": len(runtime),
        "promotion_events": len(promoted),
        "publish_events": len(published),
        "boundaries": (
            "visual approval, physical QA, promotion and publish are four "
            "separate boundaries with four separate records. This view "
            "joins them; it does not merge them."),
    }


def unanswered_requests(chronicle) -> list:
    """Requests with no durable verdict.

    NOT called "unanswered". Gary may well have answered several of
    these out loud -- the R1 rejection is a proven case -- and the
    factory simply had nowhere to put the reply. The honest label is
    that no durable verdict was FOUND.
    """
    out = []
    for event in chronicle.read():
        if event.get("event_type") != "human_test_requested":
            continue
        fields = event.get("ledger_fields") or {}
        request_id = fields.get("candidate") or fields.get("candidate_id")
        if not request_id:
            continue
        if not [v for v in verdicts_for(chronicle, request_id)
                if not v["superseded"]]:
            out.append({"human_test_request_id": request_id,
                        "seq": event.get("seq"),
                        "utc": event.get("timestamp_utc"),
                        "feature": fields.get("feature"),
                        "state": NO_DURABLE_VERDICT_FOUND})
    return out
