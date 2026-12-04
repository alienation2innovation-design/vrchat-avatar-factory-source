"""A command default may not mint a human approval.

THE DEFECT THESE TESTS EXIST TO KILL, as bytes. `tools/lb_freeze.py`
declared::

    parser.add_argument("--verdict", default="PASS")
    parser.add_argument("--approved-by",
                        default="Gary Barrios / human visual gate")

so ``python tools/lb_freeze.py --version 0.4.0-pc-face`` -- with no
verdict argument at all -- wrote ``visual_pass: "PASS"`` and
``approved_by: "Gary Barrios / human visual gate"`` into that version's
``VERSION.json`` and ``FROZEN.json``. Everything downstream that read
those files read Gary approving something he was never shown.

Removing the DEFAULT is not enough. A default is a policy and an
accepted ``--verdict`` flag is a door, so the option is gone and typing
it is refused by name.

WHAT REPLACES IT is not a second approval authority.
``factory/chronicle/verdict.py`` is the only admission path for an
``APPROVE_VISUAL`` and it already enforces the full identity.
``factory/visualapproval.py`` only READS that history. Five clauses
must ALL hold before it will say ``VERIFIED_APPROVAL``, and every test
below drives one of them to failure with a negative control, because an
absence is never a pass.

The fixtures build their OWN chronicle under ``tmp_path``. Nothing here
touches, seeds or reads the canonical ``chronicle/`` tree except the two
tests that deliberately assert what the real history does NOT contain.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from factory.chronicle import verdict as V
from factory.chronicle.event import ChronicleError, build
from factory.chronicle.writer import Chronicle
from factory import visualapproval as VA
from tools import lb_freeze

REPO_ROOT = Path(__file__).resolve().parents[2]

SHA_A = "a" * 64
SHA_B = "b" * 64
RECEIPT = "c" * 64
GATE = "GATE-LB-FACE1-VISUAL"
OTHER_GATE = "GATE-LB-RIG1-VISUAL"
AVATAR = "lord-zyvrax"


@pytest.fixture
def root(tmp_path):
    """A repo root that is NOT a linked worktree, so appends are legal.

    ``writer.assert_canonical_checkout`` refuses to append when
    ``<root>/.git`` is a FILE, which is exactly what a worker's
    worktree has. A directory makes this fixture look like the
    canonical clone -- which is the only place a Lead ever admits an
    event anyway.
    """
    (tmp_path / ".git").mkdir()
    return tmp_path


@pytest.fixture
def chronicle(root):
    return Chronicle(root, AVATAR)


def approval(chronicle, *, sha=SHA_A, gate=GATE, verdict=V.APPROVE_VISUAL,
             status="VERIFIED", candidate="cand-1", actor="gary",
             admitted_by="lead", supersedes=None, key=None):
    """Admit one gate-scoped visual decision, the way seq 44 was.

    ``verdict.record()`` has no ``gate`` parameter, so a gate-scoped
    verdict is built directly and admitted through the same one writer
    -- which is how the real ``GATE-LB-VR1-VISUAL`` row exists. See
    ``test_record_cannot_express_a_gate_and_that_is_a_reported_gap``.
    """
    event = build(
        avatar_id=chronicle.avatar_id,
        event_type="decided",
        actor_type=actor,
        status=status,
        gate=gate,
        logical_key=key or f"approval:{candidate}:{gate}",
        subject={"path": f"candidate:{candidate}", "sha256": sha},
        decision={"verdict": verdict, "by": "Gary Barrios",
                  "scope": "how this candidate LOOKS, and nothing else."},
        candidate_id=candidate,
        decision_utc="2026-09-05T09:00:00Z",
        evidence_source=V.REVIEW_PACKET,
        user_quote=verdict,
        evidence_path=(
            f"chronicle/lord-zyvrax/evidence/"
            f"{key or candidate + '-' + (gate or 'none')}.json"
        ),
        supersedes=supersedes,
        why="test fixture, in a temporary chronicle root")
    return chronicle.append_event(event, admitted_by=admitted_by)


def resolve(root, *, sha=SHA_A, gate=GATE, candidate="cand-1"):
    return VA.resolve_visual_approval(root, AVATAR, gate, candidate, sha)


# ------------------------------------------------------- the five clauses

def test_an_empty_chronicle_is_pending_and_never_an_approval(root):
    answer = resolve(root)
    assert answer["resolution"] == VA.PENDING
    assert answer["failed_clause"] == VA.CLAUSE_EXISTS
    assert "absence is never a pass" in answer["why"]


def test_all_five_clauses_holding_is_the_only_way_to_a_verified_approval(
        root, chronicle):
    approval(chronicle)
    answer = resolve(root)
    assert answer["resolution"] == VA.VERIFIED_APPROVAL
    assert answer["failed_clause"] is None
    assert answer["candidate_sha256"] == SHA_A
    assert answer["gate"] == GATE
    assert len(answer["event_id"]) == 36


def test_clause_2_an_approval_bound_to_a_does_not_satisfy_a_freeze_of_b(
        root, chronicle):
    """The case the plan names: `a`*64 approved, `b`*64 asked about."""
    approval(chronicle, sha=SHA_A)
    answer = resolve(root, sha=SHA_B)
    assert answer["resolution"] == VA.PENDING
    assert answer["failed_clause"] == VA.CLAUSE_EXISTS
    assert SHA_B[:16] in answer["why"]


def test_clause_2_a_sha_prefix_is_refused_outright(root, chronicle):
    """A prefix is a name, and a verdict binds to bytes."""
    approval(chronicle, sha=SHA_A)
    answer = resolve(root, sha=SHA_A[:16])
    assert answer["resolution"] == VA.PENDING
    assert answer["failed_clause"] == VA.CLAUSE_IDENTITY
    assert "FULL" in answer["why"]


def test_clause_3_a_superseded_approval_does_not_approve(root, chronicle):
    first, _ = approval(chronicle, key="approval:first")
    approval(chronicle, key="approval:second", verdict=V.REJECT_VISUAL,
             supersedes=[first["event_id"]])
    answer = resolve(root)
    assert answer["resolution"] in (VA.SUPERSEDED, VA.REJECTED)
    assert answer["resolution"] != VA.VERIFIED_APPROVAL


def test_clause_3_supersession_alone_reads_as_superseded(root, chronicle):
    first, _ = approval(chronicle, key="approval:first")
    chronicle.append("superseded", actor_type="lead", status="VERIFIED",
                     logical_key="correction:that-approval-was-withdrawn",
                     supersedes=[first["event_id"]],
                     subject={"path": "candidate:cand-1",
                              "sha256": SHA_A},
                     claim="the approval it names was overtaken")
    answer = resolve(root)
    assert answer["resolution"] == VA.SUPERSEDED
    assert answer["failed_clause"] == VA.CLAUSE_LIVE


def test_clause_4_a_reported_approval_is_history_not_authority(
        root, chronicle):
    """The fourth case the plan does not have.

    A verdict resting on OPERATOR_STATEMENT is REAL HISTORY and is NOT
    a release authority. `verdict.record` already refuses to call it
    VERIFIED; the resolver must not silently upgrade it.
    """
    V.record(chronicle, candidate_id="cand-1", candidate_sha256=SHA_A,
             human_test_request_id="req-1", request_receipt_sha256=RECEIPT,
             verdict=V.APPROVE_VISUAL, decision_by="Gary",
             decision_utc="2026-09-05T09:00:00Z",
             user_quote=V.APPROVE_VISUAL, evidence_path="chronicle/lord-z/evidence/req-1.json",
             evidence_source=V.OPERATOR_STATEMENT)
    answer = VA.resolve_visual_approval(root, AVATAR, GATE, "cand-1", SHA_A)
    assert answer["resolution"] == VA.PENDING
    assert answer["resolution"] != VA.VERIFIED_APPROVAL


def test_clause_4_status_reported_is_named_when_the_gate_does_match(
        root, chronicle):
    approval(chronicle, status="REPORTED")
    answer = resolve(root)
    assert answer["resolution"] == VA.PENDING
    assert answer["failed_clause"] == VA.CLAUSE_VERIFIED
    assert "REPORTED" in answer["why"]


def test_clause_5_a_face_gate_verdict_does_not_approve_the_rig_gate(
        root, chronicle):
    approval(chronicle, gate=GATE)
    answer = resolve(root, gate=OTHER_GATE)
    assert answer["resolution"] == VA.PENDING
    assert answer["failed_clause"] == VA.CLAUSE_EXISTS
    assert OTHER_GATE in answer["why"]


def test_clause_5_a_verdict_naming_no_gate_cannot_be_scoped_to_one(
        root, chronicle):
    """Silence about scope is not agreement with the scope asked."""
    approval(chronicle, gate=None)
    answer = resolve(root)
    assert answer["resolution"] == VA.PENDING
    assert answer["resolution"] != VA.VERIFIED_APPROVAL


def test_a_rejection_reads_as_rejected_and_not_as_pending(root, chronicle):
    approval(chronicle, verdict=V.REJECT_VISUAL)
    answer = resolve(root)
    assert answer["resolution"] == VA.REJECTED
    assert answer["verdict"] == V.REJECT_VISUAL


def test_change_again_is_not_an_approval(root, chronicle):
    approval(chronicle, verdict=V.CHANGE_AGAIN)
    answer = resolve(root)
    assert answer["resolution"] != VA.VERIFIED_APPROVAL


# --------------------------------------------- worker origin is not authority

def test_a_worker_origin_approval_does_not_satisfy_authority(
        root, chronicle):
    """`actor_type` must be gary. A worker proposing is not Gary deciding."""
    approval(chronicle, actor="worker")
    answer = resolve(root)
    assert answer["resolution"] == VA.PENDING
    assert answer["failed_clause"] == VA.CLAUSE_AUTHORITY
    assert "worker" in answer["why"]


def test_the_writer_already_refuses_a_worker_admission(root, chronicle):
    """The negative control on the layer BELOW the resolver."""
    from factory.chronicle.event import ChronicleError
    with pytest.raises(ChronicleError) as caught:
        approval(chronicle, admitted_by="worker")
    assert "may not admit events" in str(caught.value)


# ------------------------------------------------- the resolver never writes

def test_the_resolver_module_contains_no_append_of_any_kind():
    """If it grows an append it has become the thing this lane forbids."""
    source = (REPO_ROOT / "factory" / "visualapproval.py").read_text(
        encoding="utf-8")
    for forbidden in ("append(", "append_event", "chronicle.append",
                      ".write_text", ".write_bytes", "open("):
        assert forbidden not in source, forbidden


def test_resolving_leaves_the_chronicle_byte_identical(root, chronicle):
    approval(chronicle)
    before = chronicle.path.read_bytes()
    for gate in (GATE, OTHER_GATE):
        resolve(root, gate=gate)
        resolve(root, sha=SHA_B, gate=gate)
    assert chronicle.path.read_bytes() == before


# ------------------------------------------------------- the four boundaries

def test_a_physical_qa_pass_is_not_a_visual_approval(root, chronicle):
    V.record(chronicle, candidate_id="cand-1", candidate_sha256=SHA_A,
             human_test_request_id="req-1", request_receipt_sha256=RECEIPT,
             verdict=V.PHYSICAL_QA_PASS, decision_by="Gary",
             decision_utc="2026-09-05T09:00:00Z",
             user_quote=V.PHYSICAL_QA_PASS, evidence_path="chronicle/lord-z/evidence/req-1.json",
             evidence_source=V.RUNTIME_LOG)
    answer = VA.resolve_visual_approval(root, AVATAR, GATE, "cand-1", SHA_A)
    assert answer["resolution"] != VA.VERIFIED_APPROVAL


def test_the_resolver_says_nothing_about_promotion_or_publish(
        root, chronicle):
    approval(chronicle)
    answer = resolve(root)
    assert answer["resolution"] == VA.VERIFIED_APPROVAL
    assert set(answer) & {"promote", "promoted", "publish",
                          "publish_authorised", "physical_qa"} == set()
    assert "not promotion" in answer["scope_note"]


def test_refill_still_refuses_to_advance_on_a_visual_approval():
    """The boundary the brief forbids weakening, checked not assumed."""
    from factory.supervisor import refill
    event = {"decision": {"verdict": V.APPROVE_VISUAL},
             "revision_id": "r1", "candidate_id": "cand-1"}
    assert refill.eligible_after(event) == []
    event["decision"]["verdict"] = V.REJECT_VISUAL
    assert refill.eligible_after(event) != []


# ------------------------------------------------------ lb_freeze, the tool

def out_dir_with(tmp_path, version, payload=b"a frozen candidate"):
    """A version directory carrying exactly its declared file set."""
    out = tmp_path / version
    out.mkdir(parents=True)
    for relative in lb_freeze.FROZEN_SETS[version]:
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    (out / "VERSION.json").write_bytes(
        json.dumps({"version": version}, indent=2).encode("utf-8"))
    return out


def run_freeze(args, cwd=REPO_ROOT):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "tools" / "lb_freeze.py"), *args],
        capture_output=True, text=True, cwd=str(cwd))


def test_freeze_with_no_bound_visual_verdict_refuses(tmp_path, root):
    out = out_dir_with(tmp_path, "0.4.0-pc-face")
    done = run_freeze(["--version", "0.4.0-pc-face",
                       "--out-dir", str(out),
                       "--chronicle-root", str(root),
                       "--gate", GATE])
    assert done.returncode == 1, done.stdout + done.stderr
    assert "no verified visual approval" in done.stderr.lower()
    assert "PASS" not in (out / "VERSION.json").read_text(encoding="utf-8")
    assert not (out / "FROZEN.json").exists()


def test_typing_the_verdict_on_the_command_line_is_refused(tmp_path, root):
    """A caller may not type Gary's approval. Not a default -- a door."""
    out = out_dir_with(tmp_path, "0.4.0-pc-face")
    done = run_freeze(["--version", "0.4.0-pc-face",
                       "--out-dir", str(out),
                       "--chronicle-root", str(root),
                       "--verdict", "PASS"])
    assert done.returncode != 0
    assert "--verdict" in done.stderr
    assert not (out / "FROZEN.json").exists()


def test_typing_approved_by_on_the_command_line_is_refused(tmp_path, root):
    out = out_dir_with(tmp_path, "0.4.0-pc-face")
    done = run_freeze(["--version", "0.4.0-pc-face",
                       "--out-dir", str(out),
                       "--chronicle-root", str(root),
                       "--approved-by", "Gary Barrios / human visual gate"])
    assert done.returncode != 0
    assert "--approved-by" in done.stderr


def test_neither_option_survives_in_the_parser_at_all():
    """Asserted on the ACTIONS, not on --help.

    The module docstring quotes both removed options as the historical
    defect, which is where they belong; a text scan of --help would
    confuse the warning with the door.
    """
    accepted = {string for action in lb_freeze.build_parser()._actions
                for string in action.option_strings}
    assert "--verdict" not in accepted
    assert "--approved-by" not in accepted
    assert "--candidate-sha256" not in accepted
    assert "--unapproved-candidate-freeze" in accepted
    done = run_freeze(["--help"])
    assert done.returncode == 0


def test_an_unapproved_freeze_gets_past_the_gate_only_when_asked(
        tmp_path, root):
    """The negative control that proves the refusal is the GATE.

    With the explicit opt-in the run reaches the byte-pinning stage and
    fails there on the absent 0.1.0 master, which no worktree has. That
    is a DIFFERENT failure from the approval refusal, which is the
    point: it proves the first test failed on approval and not on
    missing files.
    """
    out = out_dir_with(tmp_path, "0.4.0-pc-face")
    done = run_freeze(["--version", "0.4.0-pc-face",
                       "--out-dir", str(out),
                       "--chronicle-root", str(root),
                       "--unapproved-candidate-freeze"])
    combined = done.stdout + done.stderr
    assert "no verified visual approval" not in combined.lower()
    assert "master" in combined.lower()


# ------------------------------------------------ the two freeze outcomes

def records(approval_answer):
    return lb_freeze.freeze_records(
        version="0.4.0-pc-face", gate=GATE,
        files={"lord-beeruz-0.4.0-pc-face.blend":
               {"sha256": SHA_A, "bytes": 18}},
        master_sha="7" * 64, approval=approval_answer,
        frozen_at="2026-09-05T09:30:00Z", version_doc={})


def test_a_verified_approval_freezes_as_approved_immutable(root, chronicle):
    approval(chronicle)
    version_doc, frozen_doc = records(resolve(root))
    assert version_doc["freeze_status"] == lb_freeze.APPROVED_IMMUTABLE
    assert frozen_doc["freeze_status"] == lb_freeze.APPROVED_IMMUTABLE
    assert version_doc["visual_pass"] == "PASS"
    assert version_doc["gate"]["approved_by"] == "Gary Barrios"
    assert frozen_doc["visual_approval"]["resolution"] == \
        VA.VERIFIED_APPROVAL


def test_no_approval_freezes_as_candidate_frozen_and_never_says_pass(root):
    version_doc, frozen_doc = records(resolve(root))
    assert version_doc["freeze_status"] == lb_freeze.CANDIDATE_FROZEN
    assert frozen_doc["freeze_status"] == lb_freeze.CANDIDATE_FROZEN
    assert version_doc["visual_pass"] != "PASS"
    assert version_doc["gate"]["approved_by"] is None
    assert "Gary Barrios / human visual gate" not in json.dumps(frozen_doc)


def test_a_reported_approval_freezes_as_candidate_frozen(root, chronicle):
    """Clause 4, carried all the way through to the written record."""
    approval(chronicle, status="REPORTED")
    version_doc, _ = records(resolve(root))
    assert version_doc["freeze_status"] == lb_freeze.CANDIDATE_FROZEN


def test_the_freeze_status_is_a_field_and_not_prose(root, chronicle):
    approval(chronicle)
    version_doc, frozen_doc = records(resolve(root))
    for document in (version_doc, frozen_doc):
        assert document["freeze_status"] in (lb_freeze.APPROVED_IMMUTABLE,
                                             lb_freeze.CANDIDATE_FROZEN)
    assert version_doc["frozen"]["status"] == lb_freeze.APPROVED_IMMUTABLE


# ------------------------------------------- what the REAL chronicle says

def test_the_canonical_chronicle_holds_no_approve_visual_at_all():
    """The INVARIANT, not a snapshot of what Gary had decided so far.

    Every downstream reader that assumed a head gate was approved was
    reading a freeze record, not a verdict. There is no APPROVE_VISUAL
    in canonical history, and that is the fact worth pinning.

    WHAT THIS USED TO ASSERT, and why it was replaced::

        assert verdicts == ["VISUAL_PASS MASTER", "REJECTED",
                            "REJECT_VISUAL"]

    A complete-equality assertion against LIVE HISTORY breaks on every
    legitimate new decision, so it was a standing tax on Gary deciding
    anything -- and it had already been paid: seq 436, his REJECT_VISUAL
    on the generated hand master, is one of five verdicts recorded after
    that list was written. It also indexed ``row["decision"]["verdict"]``
    directly, which raises on the prose rows below.

    EXACT EQUALITY, NEVER A PREFIX. ``APPROVE_VISUAL`` is a proper
    prefix of ``APPROVE_VISUAL_DIRECTION`` -- seq 432, Gary approving a
    DESIGN DIRECTION, which is emphatically not a visual approval of a
    candidate. A ``startswith`` or substring form of this check would
    report the invariant broken by a row that upholds it. The synthetic
    proof of that trap lives in
    ``tests/unit/chronicle/test_approval_reader_heterogeneous.py``.
    """
    rows = Chronicle(REPO_ROOT, AVATAR).read()
    decided = [row for row in rows if row.get("event_type") == "decided"]
    assert decided, "the canonical chronicle records no decisions at all"

    readable = [row["decision"]["verdict"] for row in decided
                if isinstance(row.get("decision"), dict)]
    assert V.APPROVE_VISUAL not in readable

    # The invariant is forward-compatible on purpose: a new decision
    # admitted through `verdict.record()` adds a STRUCTURED row, so it
    # extends `readable` and this test keeps passing without an edit.
    assert any(v.startswith(V.APPROVE_VISUAL) and v != V.APPROVE_VISUAL
               for v in readable), (
        "seq 432 APPROVE_VISUAL_DIRECTION is the reason this check is "
        "an equality and not a prefix match; if it is gone, say so "
        "deliberately rather than relaxing the check")


def test_the_prose_rulings_are_counted_named_and_claim_no_gate():
    """The non-mapping `decision` rows, pinned as the CLOSED class.

    `decision` is not always the mapping `verdict.record()` writes.
    Five `decided` rows are not mappings, and they crashed the resolver
    at `visualapproval.py:139` -- `'str' object has no attribute 'get'`
    -- which aborted EVERY query including an exact PC1 one.

    They are RULINGS ABOUT SCOPE OF WORK, never visual verdicts, and
    they all carry `gate: None`. That last part is what makes skipping
    them correct rather than convenient: a prose row that NAMED a gate
    would be unreadable approval evidence at that gate, and the resolver
    now fails closed on exactly that case.

    This count is stable under normal operation because `record()`
    cannot produce a non-mapping decision. If it moves, someone
    hand-wrote a ruling into canonical history or the Lead migrated
    these rows -- both are deliberate acts that should update this pin,
    not silently pass.
    """
    rows = Chronicle(REPO_ROOT, AVATAR).read()
    unreadable = [row for row in rows
                  if row.get("event_type") == "decided"
                  and not isinstance(row.get("decision"), dict)]

    assert {row["seq"] for row in unreadable} == {402, 407, 410, 414, 419}
    assert sorted(type(row.get("decision")).__name__
                  for row in unreadable) == ["NoneType", "NoneType",
                                             "str", "str", "str"]
    assert [row.get("gate") for row in unreadable] == [None] * 5


def test_the_reader_answers_every_head_gate_on_the_live_chronicle():
    """The regression that the prose rows caused, pinned on real data.

    Before the normalisation, all four of these raised `AttributeError`
    on the first string decision, so every saved PENDING report was a
    HISTORICAL OUTPUT and not today's computed state. A saved answer and
    a computed answer are different facts.
    """
    for gate in ("GATE-LB-VR1-VISUAL", "GATE-LB-PC1-VISUAL",
                 "GATE-LB-RIG1-VISUAL", "GATE-LB-FACE1-VISUAL"):
        answer = VA.resolve_gate(REPO_ROOT, AVATAR, gate)
        assert answer["resolution"] == VA.PENDING, gate
        assert answer["unreadable_decisions"] == [], gate


def test_the_one_gate_that_was_held_fails_clause_1_on_its_verdict_string():
    """The finding this lane owes the Lead, pinned so it cannot drift.

    `GATE-LB-VR1-VISUAL` WAS held -- seq 44, status VERIFIED, bound to
    the master GLB's digest, admitted by the Lead. Its
    `decision.verdict` is the legacy string `"VISUAL_PASS MASTER"`,
    which predates `factory/chronicle/verdict.py`, so clause 1 refuses
    it. That is CORRECT: a reader may not decide some other string means
    APPROVE_VISUAL, and widening clause 1 would be tuning the
    instrument.

    What must NOT happen is the refusal reading as "nobody ever held
    this gate". So the vocabulary gap is named in the answer, and
    migrating that row is the Lead's decision.
    """
    answer = VA.resolve_gate(REPO_ROOT, AVATAR, "GATE-LB-VR1-VISUAL")
    assert answer["resolution"] == VA.PENDING
    assert answer["off_vocabulary_verdicts"] == ["VISUAL_PASS MASTER"]
    assert "VOCABULARY gap" in answer["why"]

    bound = VA.resolve_visual_approval(
        REPO_ROOT, AVATAR, "GATE-LB-VR1-VISUAL", "beeruz-meshy-7",
        "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037")
    assert bound["resolution"] == VA.PENDING
    assert "VOCABULARY gap" in bound["why"]


def test_a_gate_nobody_named_reads_as_an_absence_not_a_vocabulary_gap():
    """The negative control that keeps the two diagnoses apart."""
    answer = VA.resolve_gate(REPO_ROOT, AVATAR, "GATE-THAT-NEVER-EXISTED")
    assert answer["resolution"] == VA.PENDING
    assert answer["off_vocabulary_verdicts"] == []
    assert "absence is never a pass" in answer["why"]


def test_record_can_now_express_a_gate(chronicle, root):
    """THE GAP THIS LANE REPORTED, CLOSED BY THE LEAD 2026-09-05.

    `verdict.record()` used to take no gate, so a verdict admitted
    through it could never satisfy clause 5, and the only gate-scoped
    row in the chronicle -- GATE-LB-VR1-VISUAL, seq 44 -- had to be
    built directly. The lane reported that rather than widening clause 5
    to close it, which would have been tuning the instrument to fit the
    data.

    `gate` is OPTIONAL: requiring it would refuse every ungated visual
    verdict already recorded, and it is not needed, because an ungated
    verdict simply cannot satisfy clause 5 and resolves PENDING.
    """
    import inspect
    assert "gate" in inspect.signature(V.record).parameters

    V.record(chronicle, candidate_id="cand-1", candidate_sha256=SHA_A,
             human_test_request_id="req-gated",
             request_receipt_sha256=SHA_B, verdict=V.APPROVE_VISUAL,
             decision_by="Gary Barrios", decision_utc="2026-09-05T00:00:00Z",
             user_quote=V.APPROVE_VISUAL, evidence_path="chronicle/lord-z/evidence/req-gated.json",
             gate=GATE, evidence_source=V.REVIEW_PACKET)
    answer = VA.resolve_visual_approval(root, AVATAR, GATE,
                                        "cand-1", SHA_A)
    assert answer["resolution"] == VA.VERIFIED_APPROVAL, answer["why"]


def test_a_gated_verdict_does_not_approve_another_gate(chronicle, root):
    """Clause 5, exercised through the path that can now express it."""
    V.record(chronicle, candidate_id="cand-1", candidate_sha256=SHA_A,
             human_test_request_id="req-gated",
             request_receipt_sha256=SHA_B, verdict=V.APPROVE_VISUAL,
             decision_by="Gary Barrios", decision_utc="2026-09-05T00:00:00Z",
             user_quote=V.APPROVE_VISUAL, evidence_path="chronicle/lord-z/evidence/req-gated.json",
             gate=GATE, evidence_source=V.REVIEW_PACKET)
    other = VA.resolve_visual_approval(root, AVATAR,
                                       "GATE-LB-RIG1-VISUAL",
                                       "cand-1", SHA_A)
    assert other["resolution"] != VA.VERIFIED_APPROVAL


def test_two_gates_on_one_request_are_two_verdicts(chronicle):
    """The gate is part of the logical key. Without that both answers
    would share `verdict:<request_id>`, collide on identity, and the
    second gate's answer would silently no-op into the first's row."""
    common = dict(candidate_id="cand-1", candidate_sha256=SHA_A,
                  human_test_request_id="req-shared",
                  request_receipt_sha256=SHA_B,
                  verdict=V.APPROVE_VISUAL, decision_by="Gary Barrios",
                  decision_utc="2026-09-05T00:00:00Z",
                  user_quote=V.APPROVE_VISUAL, evidence_path="chronicle/lord-z/evidence/req-shared.json",
                  evidence_source=V.REVIEW_PACKET)
    first, made_first = V.record(chronicle, gate=GATE, **common)
    second, made_second = V.record(chronicle, gate="GATE-LB-RIG1-VISUAL",
                                   **common)
    assert made_first and made_second
    assert first["event_id"] != second["event_id"]


def test_a_physical_verdict_may_not_carry_a_gate(chronicle):
    """Two of the four boundaries, kept apart at the door."""
    with pytest.raises(ChronicleError) as caught:
        V.record(chronicle, candidate_id="cand-1", candidate_sha256=SHA_A,
                 human_test_request_id="req-phys",
                 request_receipt_sha256=SHA_B,
                 verdict=V.PHYSICAL_QA_PASS, decision_by="Gary Barrios",
                 decision_utc="2026-09-05T00:00:00Z", gate=GATE,
                 evidence_source=V.RUNTIME_LOG)
    assert "not a per-gate question" in str(caught.value)
