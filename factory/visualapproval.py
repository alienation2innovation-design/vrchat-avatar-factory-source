"""Is there a live human visual approval bound to exactly these bytes?

A THIN RESOLVER, NOT A SECOND AUTHORITY. There is exactly one way an
`APPROVE_VISUAL` enters canonical evidence and it already exists:
`factory/chronicle/verdict.py::record`, admitted through the one writer,
gated by `writer.ADMITTING_ACTORS = ("lead", "supervisor")`. That path
already demands the full 64-char candidate digest, the request id, the
immutable request receipt digest, the decider, the decision time and the
evidence source, and it already refuses to call a conversation-sourced
verdict VERIFIED.

This module ADDS NOTHING to that. It reads the history and answers one
question. It never writes, never constructs an event, and never admits
one. If it ever grows a way to add a row it has become the thing it was
built to forbid, and `test_the_resolver_module_contains_no_append_of_any_kind`
fails on the source text.

WHY A READER WAS NEEDED AT ALL. `tools/lb_freeze.py` declared
`--verdict` with `default="PASS"` and `--approved-by` with
`default="Gary Barrios / human visual gate"`, so freezing a version with
no verdict argument wrote a human approval into `VERSION.json` and
`FROZEN.json`. Everything downstream then read Gary approving something
he was never shown. Removing the default is not the fix; a caller must
have somewhere real to LOOK, and that somewhere is the chronicle.

FIVE CLAUSES, ALL OF THEM, OR IT IS NOT AN APPROVAL:

  1. a `decided` event exists whose `decision.verdict` is
     `APPROVE_VISUAL`;
  2. its `subject.sha256` equals the FULL 64-char digest asked about --
     never a prefix, never a name, because a verdict bound to a name is
     a verdict about whatever happens to carry that name later;
  3. it is not in `chronicle.superseded_ids()`;
  4. its status is `VERIFIED`, not `REPORTED` -- a verdict resting on
     `SESSION_TRANSCRIPT` or `OPERATOR_STATEMENT` is real history and is
     NOT a release authority, and it is never silently upgraded;
  5. the gate scope matches. A verdict about the face gate does not
     approve the rig gate.

And one more, which costs nothing and closes the obvious forgery:
AUTHORITY. The event must be Gary's (`actor_type == "gary"`) and must
have been let in by an admitting role. A worker may propose evidence; a
worker may not mint Gary's approval.

Anything short of all of them is `PENDING`, carrying a `why` that names
the clause that failed. AN ABSENCE IS NEVER A PASS.

AND AN UNREADABLE RECORD IS NOT AN ABSENCE EITHER. `decision` is not
always the structured mapping `verdict.record()` writes: live seqs 402,
414 and 419 hold a PROSE RULING ABOUT SCOPE OF WORK as a bare string,
and seqs 407 and 410 are `decided` with `decision: null`. Every reader
here did `row.get("decision") or {}`, which survives `null` and raises
`AttributeError` on a string -- so the first prose row aborted EVERY
query, including an exact PC1 one, and every saved PENDING report was a
historical output rather than today's computed state.

The representation is normalised in exactly one place, `_decision_map`,
and the module keeps THREE diagnoses apart where it used to keep two:

    nobody named this gate          -> absence
    named it with an unknown word   -> vocabulary gap, Lead migrates
    named it with an unreadable row -> UNREADABLE APPROVAL EVIDENCE

The third FAILS CLOSED. A non-mapping decision on a row that does not
name the queried gate is simply not a visual decision there and is
skipped -- which is every live prose row, all of which carry
`gate: None`. But one that DOES name the queried gate is reported by
field, seq and type, and the gate stays `PENDING` even if a separate
readable APPROVE_VISUAL would otherwise have carried it: an approval is
granted over the whole record at a gate or not at all.

What it does NOT do is turn a REJECTION into `PENDING`. A rejection is
an ANSWER, and downgrading one to "Gary has not replied" is the
`record_not_live` trap this repository is named after.

THE FOUR BOUNDARIES STAY FOUR:

    VISUAL APPROVAL != PHYSICAL QA != PROMOTION != PUBLISH AUTHORIZATION

This module answers the first and says nothing whatever about the other
three. `factory/supervisor/refill.py::eligible_after` returns the empty
list for `APPROVE_VISUAL` on purpose and nothing here weakens it.
"""
from __future__ import annotations

import re

from factory.chronicle import verdict as _verdict
from factory.chronicle.writer import ADMITTING_ACTORS, Chronicle

SCHEMA = "af-visual-approval-resolution/1"

#: The only four answers. There is no fifth, and in particular there is
#: no "probably" -- a resolver that hedges is a resolver a caller will
#: round up.
VERIFIED_APPROVAL = "VERIFIED_APPROVAL"
PENDING = "PENDING"
REJECTED = "REJECTED"
SUPERSEDED = "SUPERSEDED"

RESOLUTIONS = (VERIFIED_APPROVAL, PENDING, REJECTED, SUPERSEDED)

#: Which clause refused. Named rather than numbered at the call site so
#: a `why` in a log says something a human can act on.
CLAUSE_IDENTITY = "IDENTITY"
CLAUSE_EXISTS = "CLAUSE_1_2_5_BOUND_VERDICT_EXISTS"
CLAUSE_LIVE = "CLAUSE_3_NOT_SUPERSEDED"
CLAUSE_VERIFIED = "CLAUSE_4_STATUS_VERIFIED"
CLAUSE_AUTHORITY = "AUTHORITY_GARY_AND_ADMITTED"

SCOPE_NOTE = ("how a candidate LOOKS, and nothing else. Not its "
              "behaviour when worn, not promotion, not publish "
              "authorisation. Four boundaries, four records.")

_FULL_DIGEST = re.compile(r"^[0-9a-f]{64}$")

#: A visual verdict that is not an approval is still an ANSWER, and
#: reporting it as PENDING would tell a caller Gary had not replied.
_NOT_APPROVALS = (_verdict.REJECT_VISUAL, _verdict.CHANGE_AGAIN)

CLAUSE_READABLE = "DECISION_IS_UNREADABLE_AT_THIS_GATE"

#: Lord Z gates carry a SIXTH clause: both local-console ceremony
#: receipt files must reopen, rehash and agree. Only for this prefix.
LZ_GATE_PREFIX = "GATE-LZ-"
CLAUSE_LZ_RECEIPTS = "CLAUSE_6_LZ_CEREMONY_RECEIPTS_REHASH"


def _decision_map(row):
    """The `decision` as a MAPPING, or `None` when it is not one.

    THE ONE PLACE THIS MODULE DECIDES WHAT A DECISION LOOKS LIKE.
    `decision` is not always the structured shape `verdict.record()`
    writes. Live rows 402, 414 and 419 record a prose ruling about SCOPE
    OF WORK as a bare string -- seq 419 is `"APPROVED: a bounded,
    candidate-only repair of the implicated hand/thumb UV mapping."`
    -- and rows 407 and 410 are `decided` with `decision` set to
    `null`. Every reader here used `row.get("decision") or {}`, which
    survives `null` and raises `AttributeError` on a string, so the
    FIRST such row aborted every query including an exact PC1 one.

    Normalised ONCE and on purpose. A second `isinstance` scattered
    through the module is how the next representation gets missed, and
    the representation has already changed twice.

    A non-mapping decision is NOT the same fact as no decision, and
    callers that need to keep those apart use `_unreadable_at_gate`.
    """
    decision = (row or {}).get("decision")
    return decision if isinstance(decision, dict) else None


def _unreadable_row(row):
    """Name an unreadable decision: the field, the seq and the type.

    Enough for a human to go and look at the row, and deliberately NOT
    the value -- a prose ruling is paragraphs of scope, and quoting it
    into an approval answer invites the reader to interpret it. This
    module may not interpret it. It may only report that it could not.
    """
    return {
        "field": "decision",
        "seq": row.get("seq"),
        "event_id": row.get("event_id"),
        "type": type(row.get("decision")).__name__,
        "gate": row.get("gate"),
    }


def _unreadable_at_gate(rows, gate_name, candidate_sha256=None):
    """Decided rows that NAME this gate and whose decision is unreadable.

    FAIL CLOSED, NOT SILENT. A non-mapping decision on a row that does
    not name the queried gate is simply not a visual decision at that
    gate, and skipping it is correct -- that is every live prose row
    today, all of which carry `gate: None`. But a non-mapping decision
    on a row that DOES name the queried gate is UNREADABLE APPROVAL
    EVIDENCE. An absence and an unreadable record are different facts,
    and the whole module exists to keep facts apart.

    `candidate_sha256`, when given, drops rows bound to OTHER bytes. The
    unreadability is confined to `decision`; `subject.sha256` is a
    sibling field and stays readable, so a row about a different
    candidate is genuinely not evidence about this one -- that is clause
    2 doing its job, not a widening. A row carrying NO digest is kept,
    because it could be about anything.

    Built as a COMPREHENSION, not a loop that grows a list, because
    `test_the_resolver_module_contains_no_append_of_any_kind` scans this
    file as TEXT and cannot tell a local list operation from a chronicle
    one. The guard is right to be that blunt -- a reader that grew a way
    to add a row would be the thing this module forbids -- so the token
    it looks for does not occur here at all, in code or in prose.
    """
    return [_unreadable_row(row) for row in rows
            if row.get("event_type") == "decided"
            and _decision_map(row) is None
            and row.get("gate") == gate_name
            and _about_these_bytes(row, candidate_sha256)]


def _about_these_bytes(row, candidate_sha256):
    """False only when the row is demonstrably bound to OTHER bytes."""
    if candidate_sha256 is None:
        return True
    subject = _subject_sha(row)
    return not subject or subject == candidate_sha256


def _unreadable_note(unreadable, gate_name):
    """The sentence that keeps an unreadable record out of 'absence'."""
    named = ", ".join(f"seq {item['seq']} ({item['type']})"
                      for item in unreadable)
    return (f" AND gate {gate_name!r} is named by {len(unreadable)} "
            f"decided event(s) whose `decision` field is not a mapping "
            f"and therefore cannot be read as a verdict at all: "
            f"{named}. That is UNREADABLE APPROVAL EVIDENCE, not an "
            f"absence, and this reader will not resolve the gate over "
            f"it. Reading it is a human's job.")


def _answer(gate_name, candidate_id, candidate_sha256, resolution,
            failed_clause, why, event=None, unreadable=None):
    row = event or {}
    decision = _decision_map(row) or {}
    return {
        "unreadable_decisions": list(unreadable or []),
        "schema": SCHEMA,
        "resolution": resolution,
        "failed_clause": failed_clause,
        "why": why,
        "gate": gate_name,
        "candidate_id": candidate_id,
        "candidate_sha256": candidate_sha256,
        "verdict": decision.get("verdict"),
        "decided_by": decision.get("by"),
        "decision_utc": row.get("decision_utc"),
        "evidence_source": row.get("evidence_source"),
        "status": row.get("status"),
        "event_id": row.get("event_id"),
        "seq": row.get("seq"),
        "scope_note": SCOPE_NOTE,
        "what_this_does_not_say": (
            "nothing here authorises promotion, publishing or a "
            "headset test, and a VERIFIED_APPROVAL of one gate says "
            "nothing about any other gate."),
    }


def _gate_of(row):
    """The gate a decision declares it answers.

    Read from the event's own `gate` field, which is how the one real
    held gate -- `GATE-LB-VR1-VISUAL`, seq 44 -- records itself. A
    verdict that names no gate cannot be scoped to one: silence about
    scope is not agreement with the scope asked.
    """
    if row.get("gate"):
        return row["gate"]
    decision = _decision_map(row) or {}
    return decision.get("gate")


def _is_visual_decision(row):
    """A `decided` row carrying a READABLE visual verdict.

    False for a non-mapping decision. That is correct here and it is
    NOT the whole answer: a caller asking about a gate such a row names
    must also consult `_unreadable_at_gate`, because "not a visual
    decision" and "a decision nobody can read" are different facts.
    """
    if row.get("event_type") != "decided":
        return False
    decision = _decision_map(row)
    if decision is None:
        return False
    return decision.get("verdict") in _verdict.VISUAL_VERDICTS


def _off_vocabulary(rows, gate_name):
    """Decisions at this gate whose verdict string is not in VERDICTS.

    A DIAGNOSTIC, never a widening. The one gate that really was held --
    `GATE-LB-VR1-VISUAL`, seq 44 -- records `decision.verdict` as
    `"VISUAL_PASS MASTER"`, a string that predates
    `factory/chronicle/verdict.py`. Clause 1 therefore refuses it, which
    is correct: this module may not decide that some other string means
    APPROVE_VISUAL.

    But refusing it silently would report the one held gate exactly like
    a gate nobody ever ran, and a false negative that looks like an
    absence is its own kind of lie. So the strings are NAMED, and
    migrating them is the Lead's decision and not this reader's.
    """
    return sorted({(_decision_map(row) or {}).get("verdict")
                   for row in rows
                   if row.get("event_type") == "decided"
                   and _gate_of(row) == gate_name
                   and (_decision_map(row) or {}).get("verdict")
                   not in _verdict.VERDICTS} - {None})


def _subject_sha(row):
    return (row.get("subject") or {}).get("sha256")


def _names_another_candidate(row, candidate_id):
    """A digest match plus a candidate-id CONFLICT is not a match.

    The digest is the binding and the id is a label, but a row that
    carries a different label for the same bytes is a filing error
    somebody must look at -- not something to resolve in favour of
    approval.
    """
    recorded = row.get("candidate_id")
    return bool(recorded) and bool(candidate_id) and recorded != candidate_id


def resolve_visual_approval(repo_root, avatar_id, gate_name, candidate_id,
                            candidate_sha256) -> dict:
    """The one question, answered from history and nothing else.

    Returns one of `VERIFIED_APPROVAL`, `PENDING`, `REJECTED`,
    `SUPERSEDED` under `"resolution"`, with `"why"` naming the clause
    that refused. Never writes.
    """
    if not _FULL_DIGEST.match(str(candidate_sha256 or "")):
        return _answer(
            gate_name, candidate_id, candidate_sha256, PENDING,
            CLAUSE_IDENTITY,
            f"{str(candidate_sha256)[:16]!r} is not a FULL 64-character "
            f"lowercase sha256. A resolver asked about a prefix or a "
            f"name cannot answer about bytes, and answering anyway is "
            f"how a verdict comes to be about whatever later carries "
            f"that name.")

    from factory.qa import packet_guard as _PG
    if _PG.sha_is_region_only(repo_root, avatar_id, str(candidate_sha256)):
        return _answer(
            gate_name, candidate_id, candidate_sha256, REJECTED, CLAUSE_IDENTITY,
            f"{str(candidate_sha256)[:16]}... is a REGION_ONLY diagnostic packet. A region packet is not the avatar and can never carry an avatar "
            f"visual approval; a region is reviewed through the REGION_REVIEW_REQUIRED -> REGION_ACCEPTED operation instead.")

    chronicle = Chronicle(repo_root, avatar_id)
    rows = chronicle.read()
    superseded = chronicle.superseded_ids()

    bound = [row for row in rows
             if _is_visual_decision(row)
             and _subject_sha(row) == candidate_sha256
             and _gate_of(row) == gate_name
             and not _names_another_candidate(row, candidate_id)]

    unreadable = _unreadable_at_gate(rows, gate_name, candidate_sha256)

    if not bound:
        digests = sorted({_subject_sha(row) for row in rows
                          if _is_visual_decision(row)} - {None})
        off_vocabulary = _off_vocabulary(rows, gate_name)
        aside = (f" Gate {gate_name!r} IS named by a decided event whose "
                 f"verdict string is {off_vocabulary}, which is not in "
                 f"{list(_verdict.VERDICTS)}; that is a VOCABULARY gap "
                 f"for the Lead to migrate, and this reader may not "
                 f"treat it as an approval." if off_vocabulary else "")
        if unreadable:
            aside += _unreadable_note(unreadable, gate_name)
        return _answer(
            gate_name, candidate_id, candidate_sha256, PENDING,
            CLAUSE_READABLE if unreadable else CLAUSE_EXISTS,
            f"no visual verdict in {chronicle.path.as_posix()} is bound "
            f"to BOTH gate {gate_name!r} AND candidate digest "
            f"{candidate_sha256[:16]}... ({len(digests)} digest(s) carry "
            f"a visual verdict at all). An absence is never a pass."
            + aside, unreadable=unreadable)

    live = [row for row in bound if row.get("event_id") not in superseded]
    if not live:
        return _answer(
            gate_name, candidate_id, candidate_sha256, SUPERSEDED,
            CLAUSE_LIVE,
            f"every visual verdict bound to gate {gate_name!r} and this "
            f"digest has been superseded by a later event. A superseded "
            f"approval is history, not authority.",
            event=bound[-1], unreadable=unreadable)

    # Last answer wins, the same way `verdict.state_of` derives it.
    latest = live[-1]
    given = (_decision_map(latest) or {}).get("verdict")

    if given in _NOT_APPROVALS:
        return _answer(
            gate_name, candidate_id, candidate_sha256, REJECTED,
            None,
            f"the live verdict for gate {gate_name!r} on this digest is "
            f"{given}. That is an ANSWER and not a silence, and it is "
            f"not an approval.",
            event=latest, unreadable=unreadable)

    if given != _verdict.APPROVE_VISUAL:
        return _answer(
            gate_name, candidate_id, candidate_sha256, PENDING,
            CLAUSE_EXISTS,
            f"the live verdict is {given!r}, not "
            f"{_verdict.APPROVE_VISUAL}.",
            event=latest, unreadable=unreadable)

    actor = latest.get("actor_type")
    admitted = latest.get("admitted_by")
    if actor != "gary" or admitted not in ADMITTING_ACTORS:
        return _answer(
            gate_name, candidate_id, candidate_sha256, PENDING,
            CLAUSE_AUTHORITY,
            f"the APPROVE_VISUAL was recorded by actor_type {actor!r} "
            f"and admitted by {admitted!r}. Gary's approval is Gary's: "
            f"actor_type must be 'gary' and the admitting role must be "
            f"one of {list(ADMITTING_ACTORS)}. A worker may propose "
            f"evidence and may not mint an approval.",
            event=latest, unreadable=unreadable)

    if unreadable:
        return _answer(
            gate_name, candidate_id, candidate_sha256, PENDING,
            CLAUSE_READABLE,
            f"a verdict at gate {gate_name!r} would otherwise "
            f"approve this digest, but the same gate is also "
            f"named by a decided event this reader cannot read."
            + _unreadable_note(unreadable, gate_name)
            + " An approval is granted over the WHOLE record at "
              "a gate or not at all.",
            event=latest, unreadable=unreadable)

    if latest.get("status") != "VERIFIED":
        return _answer(
            gate_name, candidate_id, candidate_sha256, PENDING,
            CLAUSE_VERIFIED,
            f"the APPROVE_VISUAL is status "
            f"{latest.get('status')!r} (evidence_source "
            f"{latest.get('evidence_source')!r}). A REPORTED verdict is "
            f"real history and is NOT a release authority; it rests on "
            f"something that cannot be re-derived from the repository, "
            f"and it is never silently upgraded.",
            event=latest, unreadable=unreadable)

    if str(gate_name).startswith(LZ_GATE_PREFIX):
        # THE SIXTH CLAUSE, for Lord Z gates only. The verdict must name
        # the two receipt FILES the local-console ceremony wrote, both
        # must reopen under the canonical root with no traversal or
        # reparse component, rehash to the event, validate their
        # schemas, and agree with each other and with the event on
        # candidate, gate, request and verdict. Historical gates keep
        # their five-clause semantics untouched.
        from factory.components import visual as _visual
        problems = _visual.verify_lz_receipts(repo_root, latest,
                                              candidate_sha256, gate_name)
        if problems:
            return _answer(
                gate_name, candidate_id, candidate_sha256, PENDING,
                CLAUSE_LZ_RECEIPTS,
                f"the APPROVE_VISUAL at gate {gate_name!r} does not carry "
                f"intact ceremony receipts: " + "; ".join(problems)
                + ". A Lord Z approval is granted only over both receipt "
                  "files rehashed and agreeing with the event.",
                event=latest, unreadable=unreadable)

    return _answer(
        gate_name, candidate_id, candidate_sha256, VERIFIED_APPROVAL,
        None,
        f"a live, non-superseded, VERIFIED APPROVE_VISUAL by "
        f"{(_decision_map(latest) or {}).get('by')!r} is bound to gate "
        f"{gate_name!r} and to this exact 64-character digest. All five "
        f"clauses hold" + (" and both ceremony receipts rehash (clause 6)."
                            if str(gate_name).startswith(LZ_GATE_PREFIX)
                            else "."),
        event=latest, unreadable=unreadable)


def resolve_gate(repo_root, avatar_id, gate_name) -> dict:
    """What a NAMED GATE actually holds, across whatever it was asked of.

    `tools/lb_unity_setup.py` needs this: it reports historical head
    gates whose candidate digests live in freeze manifests, and the
    honest reading of `GATE-LB-PC1-VISUAL`, `GATE-LB-RIG1-VISUAL` and
    `GATE-LB-FACE1-VISUAL` is that each records itself as "has not been
    held. VISUAL_PASS = PENDING."

    Deliberately WEAKER than `resolve_visual_approval`, and it says so:
    it does not bind to a candidate digest, so it can report that a gate
    holds no approval AT ALL, and it can never be used to claim one
    approves any particular bytes.
    """
    chronicle = Chronicle(repo_root, avatar_id)
    rows = chronicle.read()
    superseded = chronicle.superseded_ids()

    at_gate = [row for row in rows
               if _is_visual_decision(row) and _gate_of(row) == gate_name]
    live = [row for row in at_gate if row.get("event_id") not in superseded]

    off_vocabulary = _off_vocabulary(rows, gate_name)
    unreadable = _unreadable_at_gate(rows, gate_name)

    if not at_gate and off_vocabulary:
        resolution, why = PENDING, (
            f"gate {gate_name!r} IS named by a decided event, but its "
            f"decision.verdict is {off_vocabulary} -- not one of "
            f"{list(_verdict.VERDICTS)}. This reader may not decide that "
            f"some other string means APPROVE_VISUAL, so the gate does "
            f"not resolve. This is a VOCABULARY gap, not an absence: "
            f"migrating that row is a Lead decision."
            + (_unreadable_note(unreadable, gate_name)
               if unreadable else ""))
    elif not at_gate and unreadable:
        # THREE DIAGNOSES, NOT TWO. A gate nobody named, a gate named
        # with a word this reader does not know, and a gate named by a
        # row whose decision is not readable at all are different facts
        # about the world, and collapsing any pair of them is how an
        # unreadable record comes to be reported as an absence.
        resolution, why = PENDING, (
            f"no READABLE visual verdict names gate {gate_name!r}, and "
            f"this is NOT an absence."
            + _unreadable_note(unreadable, gate_name))
    elif not at_gate:
        resolution, why = PENDING, (
            f"no visual verdict in the chronicle names gate "
            f"{gate_name!r}. The gate has not been held, or its result "
            f"was never admitted to canonical history. Either way the "
            f"factory does not have it, and an absence is never a pass.")
    elif not live:
        resolution, why = SUPERSEDED, (
            f"every verdict naming gate {gate_name!r} has been "
            f"superseded.")
    else:
        latest = live[-1]
        given = (_decision_map(latest) or {}).get("verdict")
        if given in _NOT_APPROVALS:
            resolution, why = REJECTED, (
                f"the live verdict at gate {gate_name!r} is {given}.")
        elif given == _verdict.APPROVE_VISUAL and \
                latest.get("status") == "VERIFIED" and \
                latest.get("actor_type") == "gary" and \
                latest.get("admitted_by") in ADMITTING_ACTORS:
            if unreadable:
                resolution, why = PENDING, (
                    f"a live VERIFIED APPROVE_VISUAL names gate "
                    f"{gate_name!r}, but so does a decided event this "
                    f"reader cannot read."
                    + _unreadable_note(unreadable, gate_name)
                    + " An approval is granted over the WHOLE record "
                      "at a gate or not at all.")
            else:
                resolution, why = VERIFIED_APPROVAL, (
                    f"a live VERIFIED APPROVE_VISUAL names gate "
                    f"{gate_name!r}. This does NOT bind it to any "
                    f"particular candidate digest -- use "
                    f"resolve_visual_approval for that question.")
        else:
            resolution, why = PENDING, (
                f"the live verdict at gate {gate_name!r} is {given!r} at "
                f"status {latest.get('status')!r}, recorded by "
                f"{latest.get('actor_type')!r}. That is not a verified "
                f"Gary approval.")

    return {
        "schema": SCHEMA,
        "gate": gate_name,
        "resolution": resolution,
        "why": why,
        "verdicts_naming_this_gate": len(at_gate),
        "live": len(live),
        "off_vocabulary_verdicts": off_vocabulary,
        "unreadable_decisions": unreadable,
        "binds_to_bytes": False,
        "scope_note": SCOPE_NOTE,
    }
