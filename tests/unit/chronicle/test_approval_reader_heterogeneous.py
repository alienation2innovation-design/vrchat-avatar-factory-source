"""A chronicle holds MORE THAN ONE SHAPE of decision, and always did.

THE DEFECT THESE FIXTURES EXIST TO KILL, as bytes::

    factory/visualapproval.py:139
        decision = row.get("decision") or {}
        return decision.get("verdict") in _verdict.VISUAL_VERDICTS
    AttributeError: 'str' object has no attribute 'get'

`decision` is not always the structured mapping `verdict.record()`
writes. Live seqs 402, 414 and 419 record a PROSE RULING ABOUT SCOPE OF
WORK as a bare string -- seq 419 is `"APPROVED: a bounded,
candidate-only repair of the implicated hand/thumb UV mapping."` -- and
seqs 407 and 410 are `decided` with `decision: null`. `or {}` survives
the null and raises on the string, so the FIRST prose row aborted every
query, including an exact PC1 one. Every saved PENDING report was
therefore a HISTORICAL OUTPUT and not today's computed state.

EVERY FIXTURE BELOW IS NEGATIVE: a record that WOULD have fooled the
reader, asserted to no longer fool it. A positive test passes just as
happily against a reader that believes everything it sees.

THE THREE DIAGNOSES THAT MUST STAY APART, which is the whole point::

    nobody named this gate          -> absence
    named it with an unknown word   -> vocabulary gap, the Lead migrates
    named it with an unreadable row -> UNREADABLE APPROVAL EVIDENCE

Collapsing any pair of them is how an unreadable record comes to be
reported as an absence -- and an absence is never a pass.

These build their own chronicle under `tmp_path` by writing JSONL
DIRECTLY rather than through `Chronicle.append_event`. That is
deliberate: `event.build` validates, so it cannot produce a bare-string
decision, and the rows under test are exactly the ones that predate
that validation. Writing the file is the only way to reproduce history
as it actually is.
"""
from __future__ import annotations

import json

import pytest

from factory import visualapproval as VA
from factory.chronicle import verdict as V
from factory.chronicle.writer import Chronicle

AVATAR = "lord-zyvrax"
GATE = "GATE-LB-FACE1-VISUAL"
OTHER_GATE = "GATE-LB-RIG1-VISUAL"

SHA = "a" * 64
SHA_OTHER = "b" * 64

#: Verbatim in shape from seq 419, which is the row that crashed it.
PROSE = ("APPROVED: a bounded, candidate-only repair of the implicated "
         "hand/thumb UV mapping.")


def row(seq, **payload):
    """One chronicle row. `decision` is whatever the caller says."""
    event = {
        "schema": "af-chronicle-event/1",
        "seq": seq,
        "event_id": f"evt-{seq}",
        "avatar_id": AVATAR,
        "event_type": "decided",
        "actor_type": "gary",
        "admitted_by": "lead",
        "status": "VERIFIED",
        "gate": None,
        "decision_utc": "2026-09-07T09:00:00Z",
        "evidence_source": V.REVIEW_PACKET,
    }
    event.update(payload)
    return event


def structured(seq, *, verdict=V.APPROVE_VISUAL, gate=GATE, sha=SHA,
               status="VERIFIED", actor="gary", admitted_by="lead",
               candidate="cand-1"):
    return row(seq, gate=gate, status=status, actor_type=actor,
               admitted_by=admitted_by, candidate_id=candidate,
               subject={"path": f"candidate:{candidate}", "sha256": sha},
               decision={"verdict": verdict, "by": "Gary Barrios",
                         "scope": "how this candidate LOOKS."})


def unreadable(seq, decision, *, gate=None, sha=None, candidate=None):
    payload = {"gate": gate, "decision": decision}
    if sha is not None:
        payload["subject"] = {"path": "candidate:x", "sha256": sha}
    if candidate is not None:
        payload["candidate_id"] = candidate
    return row(seq, **payload)


@pytest.fixture
def history(tmp_path):
    """Write raw JSONL rows and hand back the repo root that holds them."""
    def write(*rows):
        target = tmp_path / "chronicle" / AVATAR
        target.mkdir(parents=True, exist_ok=True)
        lines = "".join(json.dumps(item) + "\n" for item in rows)
        (target / "events.jsonl").write_text(lines, encoding="utf-8",
                                             newline="\n")
        return tmp_path
    return write


def bound(root, *, gate=GATE, sha=SHA, candidate="cand-1"):
    return VA.resolve_visual_approval(root, AVATAR, gate, candidate, sha)


# ------------------------------------- the crash itself, on both readers

def test_a_prose_ruling_no_longer_aborts_the_whole_query(history):
    """The exact regression: one string row killed every answer.

    Heterogeneous history -- prose rulings interleaved with a real
    structured verdict -- queried AT a gate.
    """
    root = history(
        unreadable(402, PROSE),
        structured(403, verdict=V.APPROVE_VISUAL),
        unreadable(419, PROSE),
    )
    answer = bound(root)
    assert answer["resolution"] == VA.VERIFIED_APPROVAL
    assert answer["unreadable_decisions"] == []


def test_resolve_gate_survives_the_same_history(history):
    """The other entry point, which crashed at the same line."""
    root = history(
        unreadable(402, PROSE),
        structured(403, verdict=V.REJECT_VISUAL),
        unreadable(407, None),
    )
    answer = VA.resolve_gate(root, AVATAR, GATE)
    assert answer["resolution"] == VA.REJECTED
    assert answer["unreadable_decisions"] == []


def test_a_prose_ruling_at_no_gate_is_skipped_and_not_reported(history):
    """Queried at NO gate the prose names -- skipping it is correct.

    Every live prose row carries `gate: None`, so this is the shape the
    real chronicle has. It must not manufacture an unreadable finding
    at a gate the row never claimed.
    """
    root = history(unreadable(402, PROSE), unreadable(419, PROSE))
    answer = VA.resolve_gate(root, AVATAR, GATE)
    assert answer["resolution"] == VA.PENDING
    assert answer["unreadable_decisions"] == []
    assert answer["off_vocabulary_verdicts"] == []
    assert "absence is never a pass" in answer["why"]


# ------------------------------------------------- FAIL CLOSED, NOT SILENT

def test_a_string_decision_naming_the_gate_is_unreadable_not_an_absence(
        history):
    """THE FIXTURE THIS LANE EXISTS FOR.

    A non-mapping decision on a row that DOES name the queried gate is
    unreadable approval evidence. It may never read as an absence, and
    the answer must name the field, the seq and the type so a human can
    go and look at the row.
    """
    root = history(unreadable(402, PROSE, gate=GATE))
    answer = VA.resolve_gate(root, AVATAR, GATE)

    assert answer["resolution"] == VA.PENDING
    assert answer["unreadable_decisions"] == [
        {"field": "decision", "seq": 402, "event_id": "evt-402",
         "type": "str", "gate": GATE}]
    assert "NOT an absence" in answer["why"]
    assert "seq 402 (str)" in answer["why"]


def test_the_same_row_is_unreadable_to_the_digest_bound_reader(history):
    root = history(unreadable(402, PROSE, gate=GATE, sha=SHA))
    answer = bound(root)

    assert answer["resolution"] == VA.PENDING
    assert answer["failed_clause"] == VA.CLAUSE_READABLE
    assert [item["seq"] for item in answer["unreadable_decisions"]] == [402]
    assert "UNREADABLE APPROVAL EVIDENCE" in answer["why"]


@pytest.mark.parametrize("decision, kind", [
    ([{"verdict": V.APPROVE_VISUAL}], "list"),
    (None, "NoneType"),
    ("APPROVE_VISUAL", "str"),
    (42, "int"),
])
def test_every_non_mapping_decision_shape_is_unreadable(history, decision,
                                                        kind):
    """A list, a null, a bare string and a number.

    The list is the dangerous one: it CONTAINS an APPROVE_VISUAL and a
    reader that reached one level deeper would find it. This one does
    not reach, and does not guess.
    """
    root = history(unreadable(402, decision, gate=GATE))
    answer = VA.resolve_gate(root, AVATAR, GATE)

    assert answer["resolution"] == VA.PENDING
    assert answer["unreadable_decisions"][0]["type"] == kind
    assert answer["unreadable_decisions"][0]["field"] == "decision"


def test_an_unreadable_row_blocks_an_otherwise_perfect_approval(history):
    """FAIL CLOSED. All five clauses hold on seq 403 and it still does
    not resolve, because the SAME gate is also named by a row nobody can
    read. An approval is granted over the whole record at a gate or not
    at all.
    """
    root = history(
        structured(403, verdict=V.APPROVE_VISUAL),
        unreadable(404, PROSE, gate=GATE, sha=SHA),
    )
    for answer in (VA.resolve_gate(root, AVATAR, GATE), bound(root)):
        assert answer["resolution"] == VA.PENDING
        assert answer["resolution"] != VA.VERIFIED_APPROVAL
        assert [i["seq"] for i in answer["unreadable_decisions"]] == [404]
        assert "WHOLE record" in answer["why"]


def test_an_unreadable_row_does_not_downgrade_a_rejection(history):
    """The `record_not_live` trap, guarded from the other direction.

    Failing closed must never turn Gary's REJECT_VISUAL into "Gary has
    not replied". A rejection is an ANSWER. Widening PENDING over it
    would be the exact inversion this repository is named after, so the
    unreadable row is REPORTED beside the rejection and changes nothing
    about it.
    """
    root = history(
        structured(403, verdict=V.REJECT_VISUAL),
        unreadable(404, PROSE, gate=GATE, sha=SHA),
    )
    for answer in (VA.resolve_gate(root, AVATAR, GATE), bound(root)):
        assert answer["resolution"] == VA.REJECTED
        assert [i["seq"] for i in answer["unreadable_decisions"]] == [404]


def test_an_unreadable_row_bound_to_other_bytes_is_not_this_question(
        history):
    """Clause 2 still does its job.

    `decision` being unreadable does not make `subject.sha256`
    unreadable -- it is a sibling field. A prose row about a DIFFERENT
    candidate is genuinely not evidence about these bytes, so it must
    not block them.
    """
    root = history(
        structured(403, verdict=V.APPROVE_VISUAL),
        unreadable(404, PROSE, gate=GATE, sha=SHA_OTHER),
    )
    answer = bound(root, sha=SHA)
    assert answer["resolution"] == VA.VERIFIED_APPROVAL
    assert answer["unreadable_decisions"] == []

    # ...and the gate-level reader, which binds to no bytes at all,
    # still reports it, because it cannot rule the row out.
    at_gate = VA.resolve_gate(root, AVATAR, GATE)
    assert at_gate["resolution"] == VA.PENDING
    assert [i["seq"] for i in at_gate["unreadable_decisions"]] == [404]


# --------------------------------------- clause 5 and the vocabulary gap

def test_clause_5_an_approval_at_another_gate_still_approves_nothing_here(
        history):
    """UNCHANGED, and re-proved beside the prose rows.

    Widening clause 5 to let a neighbouring approval through would be
    tuning the instrument to the data.
    """
    root = history(
        unreadable(402, PROSE),
        structured(403, verdict=V.APPROVE_VISUAL, gate=OTHER_GATE),
    )
    answer = bound(root, gate=GATE)
    assert answer["resolution"] == VA.PENDING
    assert VA.resolve_gate(root, AVATAR, GATE)["resolution"] == VA.PENDING
    assert VA.resolve_gate(
        root, AVATAR, OTHER_GATE)["resolution"] == VA.VERIFIED_APPROVAL


def test_off_vocabulary_stays_empty_for_a_gate_nobody_named(history):
    """The vocabulary gap and the absence stay distinguishable.

    Seq 44's `"VISUAL_PASS MASTER"` is named at ITS gate and reported;
    a gate nobody mentioned reports an empty list and says "absence".
    Reporting a vocabulary gap for an unmentioned gate would invent a
    held gate out of nothing.
    """
    root = history(
        structured(44, verdict="VISUAL_PASS MASTER", gate=OTHER_GATE),
        unreadable(402, PROSE),
    )
    named = VA.resolve_gate(root, AVATAR, OTHER_GATE)
    assert named["resolution"] == VA.PENDING
    assert named["off_vocabulary_verdicts"] == ["VISUAL_PASS MASTER"]
    assert "VOCABULARY gap" in named["why"]

    absent = VA.resolve_gate(root, AVATAR, "GATE-NOBODY-NAMED")
    assert absent["resolution"] == VA.PENDING
    assert absent["off_vocabulary_verdicts"] == []
    assert absent["unreadable_decisions"] == []
    assert "absence is never a pass" in absent["why"]


def test_clause_1_is_not_widened_by_a_string_that_looks_like_approval(
        history):
    """`"APPROVED: ..."` is not `APPROVE_VISUAL`, however it reads."""
    root = history(unreadable(402, PROSE, gate=GATE, sha=SHA))
    assert bound(root)["resolution"] != VA.VERIFIED_APPROVAL


def test_approve_visual_direction_is_not_an_approve_visual(history):
    """THE PREFIX TRAP, proved synthetically so it cannot rot.

    Live seq 432 is `APPROVE_VISUAL_DIRECTION` -- Gary approving a
    DESIGN DIRECTION, not the look of a candidate. `APPROVE_VISUAL` is
    a proper prefix of it, so any `startswith`, `in`, or substring form
    of clause 1 would read this as an approval. Equality is the only
    correct comparison and this fixture is what keeps it that way.
    """
    assert "APPROVE_VISUAL_DIRECTION".startswith(V.APPROVE_VISUAL)
    root = history(structured(432, verdict="APPROVE_VISUAL_DIRECTION"))
    answer = VA.resolve_gate(root, AVATAR, GATE)
    assert answer["resolution"] == VA.PENDING
    assert bound(root)["resolution"] != VA.VERIFIED_APPROVAL


# ------------------------------------------------- the reader never writes

def test_reading_a_heterogeneous_history_leaves_it_byte_identical(history):
    root = history(
        unreadable(402, PROSE),
        structured(403, verdict=V.APPROVE_VISUAL),
        unreadable(404, PROSE, gate=GATE),
        unreadable(407, None),
    )
    path = Chronicle(root, AVATAR).path
    before = path.read_bytes()
    for gate in (GATE, OTHER_GATE, "GATE-NOBODY-NAMED"):
        VA.resolve_gate(root, AVATAR, gate)
        bound(root, gate=gate)
        bound(root, gate=gate, sha=SHA_OTHER)
    assert path.read_bytes() == before
