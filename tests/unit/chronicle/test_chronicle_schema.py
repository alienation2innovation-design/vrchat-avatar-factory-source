"""The schema and the code must agree, or one of them is decoration.

This repo already has a worked example of what happens otherwise:
`contracts/rigging/zyvrax-limb-weights.json` declares three gates "ready
to register" and **no code parses that file at all** -- `rigweights.py`
hand-transcribed them and left them unregistered. A contract nothing
reads is prose.

So these tests bind `schema/af-chronicle-event-1.schema.json` to
`factory/chronicle/event.py` in both directions: every event the code
builds must validate, and every enum the schema declares must match the
tuple the code refuses against.
"""
from __future__ import annotations

import json
import pathlib

import pytest

jsonschema = pytest.importorskip("jsonschema")

from factory.chronicle import event as E                    # noqa: E402
from factory.chronicle.writer import Chronicle              # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SCHEMA_PATH = REPO_ROOT / "schema" / E.SCHEMA_FILE


@pytest.fixture(scope="module")
def schema():
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def validator(schema):
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def test_the_schema_file_exists_where_the_code_says_it_does():
    assert SCHEMA_PATH.is_file(), (
        f"event.py names {E.SCHEMA_FILE} and nothing is there")


def test_the_event_types_match_exactly(schema):
    declared = schema["properties"]["event_type"]["enum"]
    assert list(E.EVENT_TYPES) == declared


def test_the_statuses_match_exactly(schema):
    assert list(E.STATUSES) == schema["properties"]["status"]["enum"]


def test_the_actor_types_match_exactly(schema):
    assert list(E.ACTOR_TYPES) == schema["properties"]["actor_type"]["enum"]


def test_the_admitting_roles_match_exactly(schema):
    from factory.chronicle import writer as W
    assert list(W.ADMITTING_ACTORS) == \
        schema["properties"]["admitted_by"]["enum"]


def test_a_built_event_validates(validator):
    event = E.build(avatar_id="lord-zyvrax", event_type="measured",
                    actor_type="instrument", status="VERIFIED",
                    subject={"path": "c15_solved.blend",
                             "sha256": "7f" + "b" * 62},
                    measurements={"surface_elbow_fraction": 0.42998})
    validator.validate(event)


def test_an_admitted_row_validates(tmp_path, validator):
    """The row on disk carries `seq` and `admitted_by`, which the bare
    event does not -- so the written shape needs its own check."""
    (tmp_path / ".git").mkdir()
    chronicle = Chronicle(tmp_path, "lord-zyvrax")
    row, _ = chronicle.append(
        "decided", actor_type="gary", status="REPORTED",
        logical_key="setb",
        user_quote="Keep the arm silhouette.",
        evidence_path="chronicle/lord-zyvrax/evidence/gary/setb.txt",
        decision={"verdict": "PENDING", "by": "Gary",
                  "scope": "the arm silhouette only; not the hand, and "
                           "not authorization to sculpt"})
    validator.validate(row)


def test_writer_refuses_a_gary_event_without_an_exact_quote_and_location(tmp_path):
    chronicle = Chronicle(tmp_path, "lord-z")
    with pytest.raises(E.ChronicleError, match="exact Gary quote"):
        chronicle.append(
            "decided", actor_type="gary", status="REPORTED",
            logical_key="unattributed-human-decision",
            decision={"verdict": "APPROVED", "by": "Gary",
                      "scope": "visual appearance only"})
    assert not chronicle.path.exists()


@pytest.mark.parametrize("event_type", E.EVENT_TYPES)
def test_every_declared_event_type_can_actually_be_built(event_type,
                                                         validator):
    """A vocabulary word nothing can emit is a word that will drift."""
    event = E.build(avatar_id="lord-zyvrax", event_type=event_type,
                    actor_type="lead", status="UNKNOWN",
                    logical_key="coverage")
    validator.validate(event)


def test_a_prefix_length_hash_is_refused_by_the_schema_too(validator):
    """Belt and braces: `event.py` refuses it at build time, and the
    schema refuses it for anything that arrives from outside Python."""
    forged = {
        "schema_version": E.SCHEMA,
        "event_id": "00000000-0000-5000-8000-000000000000",
        "timestamp_utc": "2026-09-05T00:00:00Z",
        "avatar_id": "lord-zyvrax",
        "event_type": "measured",
        "actor_type": "worker",
        "status": "REPORTED",
        "subject": {"path": "x.blend", "sha256": "7fb2dbdbed07"},
        "provenance_digest": "a" * 64,
    }
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(forged)


def test_a_time_random_uuid_cannot_pose_as_an_idempotency_key(validator):
    """The version nibble is pinned to 5 on purpose."""
    import uuid
    forged = {
        "schema_version": E.SCHEMA,
        "event_id": str(uuid.uuid4()),
        "timestamp_utc": "2026-09-05T00:00:00Z",
        "avatar_id": "lord-zyvrax",
        "event_type": "note",
        "actor_type": "lead",
        "status": "UNKNOWN",
        "provenance_digest": "a" * 64,
    }
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(forged)


def test_a_decision_must_state_its_scope(validator):
    """The approved-master record says `approves: "the LOOK, and nothing
    else."` A decision without a scope is how a visual approval gets
    read as authorization to publish."""
    event = E.build(avatar_id="lord-zyvrax", event_type="decided",
                    actor_type="gary", status="REPORTED",
                    logical_key="k",
                    decision={"verdict": "APPROVED", "by": "Gary"})
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(event)


# --- visual_review_requested (added 2026-09-11, Lord Z) --------------------------

def test_visual_review_requested_is_a_work_event_and_builds(validator):
    assert "visual_review_requested" in E.WORK_EVENTS
    event = E.build(avatar_id="lord-z", event_type="visual_review_requested",
                    actor_type="lead", status="VERIFIED",
                    subject={"path": "candidate:lord-z-tail-i000-deadbeef",
                             "sha256": "a" * 64},
                    logical_key="visual:vr-tail-deadbeef",
                    gate="GATE-LZ-COMPONENT-TAIL-VISUAL",
                    request_path="chronicle/lord-z/visual-evidence/vr/request.json")
    assert not list(validator.iter_errors(event))
    assert event["event_type"] == "visual_review_requested"


def test_the_historical_requested_row_is_not_reinterpreted():
    """`requested` keeps meaning Gary, in his own words; the new literal
    is a different word, not a new meaning for the old one."""
    assert "requested" in E.WORK_EVENTS
    assert E.WORK_EVENTS.index("requested") < E.WORK_EVENTS.index(
        "visual_review_requested")
    with pytest.raises(E.ChronicleError):
        E.build(avatar_id="lord-z", event_type="visual_review_requested",
                actor_type="lead", status="VERIFIED", subject=None)


# --- product_states_reviewed (added 2026-09-12, preserve) ---------------------------

def test_product_states_reviewed_is_a_work_event_and_builds(validator):
    assert "product_states_reviewed" in E.WORK_EVENTS
    assert E.WORK_EVENTS.index("visual_review_requested") < E.WORK_EVENTS.index("product_states_reviewed")
    # `decision.scope` is required by this schema (a decision without a
    # scope is how an approval gets over-read); the states ceremony
    # writes exactly this shape (`factory.preserve.statesreview`).
    event = E.build(avatar_id="lord-z", event_type="product_states_reviewed",
                    actor_type="gary", status="VERIFIED",
                    subject={"path": "contracts/components/lord-z/product-states.json", "sha256": "a" * 64},
                    logical_key="states:aaaaaaaaaaaaaaaa", evidence_source="RUNTIME_LOG",
                    decision={"verdict": "APPROVE_STATES", "by": "Gary Barrios", "utc": "2026-09-12T00:00:00Z",
                              "scope": "the product-state declaration digest, and nothing else. Not a visual "
                                       "verdict, not promotion, not publishing."},
                    response_receipt_path="chronicle/lord-z/states-evidence/aaaaaaaaaaaaaaaa/response-APPROVE_STATES.json",
                    response_receipt_sha256="b" * 64)
    assert not list(validator.iter_errors(event))


def test_product_states_reviewed_never_resolves_a_visual_gate(tmp_path):
    """A states review is not a visual decision: the resolver ignores it."""
    from factory import visualapproval as VA
    from factory.chronicle.writer import Chronicle
    Chronicle(tmp_path, "lord-z").append(
        "product_states_reviewed", actor_type="gary", status="VERIFIED",
        subject={"path": "contracts/components/lord-z/product-states.json", "sha256": "a" * 64},
        logical_key="states:aaaaaaaaaaaaaaaa", evidence_source="RUNTIME_LOG",
        user_quote="APPROVE_STATES abc123", evidence_path="x",
        decision={"verdict": "APPROVE_STATES", "by": "Gary Barrios", "utc": "2026-09-12T00:00:00Z",
                  "scope": "the product-state declaration digest, and nothing else."},
        response_receipt_path="x", response_receipt_sha256="b" * 64)
    answer = VA.resolve_visual_approval(tmp_path, "lord-z", "GATE-LZ-COMPONENT-TORSO-BACK-PELVIS-VISUAL",
                                        "lord-z-torso-back-pelvis-i000-aaaaaaaa", "a" * 64)
    assert answer["resolution"] == "PENDING"


# --- face_assembly_record (added 2026-10-08, Relay baseline) -------------------------

def test_face_assembly_record_is_a_work_event_and_builds(validator):
    assert "face_assembly_record" in E.WORK_EVENTS
    event = E.build(avatar_id="relay", event_type="face_assembly_record", actor_type="lead", status="VERIFIED",
                    subject={"sha256": "a" * 64}, logical_key="region_accepted:right:" + "a" * 64, kind="region_accepted")
    assert not list(validator.iter_errors(event))
    with pytest.raises(E.ChronicleError):          # a VERIFIED record names the bytes it is about
        E.build(avatar_id="relay", event_type="face_assembly_record", actor_type="lead", status="VERIFIED", subject=None)
