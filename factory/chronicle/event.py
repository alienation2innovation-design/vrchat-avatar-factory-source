"""One Chronicle event: what it is, and what makes two of them the same.

THE FACTORY FORGOT HOW IT BUILT THINGS. Ten surfaces recorded workflow
and none was authoritative. The document labelled READ THIS FIRST still
asserted "ARM done, c2-balanced adopted" long after Phase 0 disproved
it, and the largest body of institutional memory -- 168 files, 940 KB --
lived outside the repository where no worker could read it. Meanwhile
the one genuinely enforced append-only log, `factory/avatar/ledger.py`,
sat inside gitignored `builds/` and was absent from the backup.

This module is the record those surfaces should have been writing to.

IT IS A GENERALISATION, NOT AN INVENTION. Four artefacts in this repo
already carried most of these fields:

  * `af-parity-ledger/1` -- typed events, enforced sequence, atomic write;
  * `af-pc-master-pointer/2` -- an append-only `chain[]` with
    `supersedes` + `supersedes_sha256`, `reason`, `gates_fixed`,
    `gates_still_open` and an `evidence{}` map;
  * `z28-revision-r1/revision.json` -- `request_text`, `requested_by`,
    `defect_classification`, `measurements_before/after`, `authoring`;
  * `agents/approved/lord-beeruz-0.1.0-master.json` -- `approved_by`,
    `gate`, `artifact_sha256{}`, and a `decision` whose scope is stated
    in words: *"the LOOK, and nothing else."*

Every field below comes from one of those. Nothing here is new vocabulary
for its own sake.

THREE SEPARATE CONCEPTS, THREE SEPARATE FIELDS. An early draft of the
plan asked for "a ULID, derived from the content", which is two
incompatible ideas wearing one name: a ULID is time-ordered and random,
and a random id cannot make a resubmitted event idempotent. So they are
split, and nothing conflates them:

  * `event_id`      IDENTITY -- deterministic UUIDv5 over the identity
                    fields. Same inputs, same id, so a retry is a no-op.
  * `seq`           ORDERING -- monotonic per avatar, assigned by the
                    writer. "Windows is at N-1" is a statement about
                    order, and neither a hash nor a UUID has one.
  * `timestamp_utc` TIME -- wall clock, and nothing depends on it for
                    correctness. Clocks move.

Ordering must never be derived from the identity id. UUIDv5 is used
rather than a bare digest because it is a standard, self-describing form
a reader can recognise, and because its namespace makes the derivation
auditable rather than a bespoke string-concatenation convention.

WHAT IS DELIBERATELY NOT IN THE IDENTITY. `timestamp_utc`, `seq` and
`provenance_digest`. Two runs of the same measurement on the same bytes
are the same event even though they happened at different times; if a
caller genuinely means two distinct events it says so with
`logical_key`.

STATUS IS NOT A VERDICT ABOUT QUALITY. It is a statement about how well
the claim is bound to evidence: `VERIFIED` means hash-bound and
reproducible, `REPORTED` means asserted with a pointer but no hash --
which is what 13 of the 17 Lead notes will migrate as -- `UNKNOWN` means
neither, and `SUPERSEDED` means a later event overtook it. A superseded
event is never edited and never deleted, because how a wrong conclusion
was disproven is frequently the most useful thing in the record.
"""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone

SCHEMA = "af-chronicle-event/1"
SCHEMA_FILE = "af-chronicle-event-1.schema.json"

#: The ten `af-parity-ledger/1` events, carried over verbatim so the
#: migration is a rename of the container and not a re-interpretation of
#: what any historical row meant, plus the vocabulary the ledger never
#: had a word for.
LEDGER_EVENTS = (
    "generation_opened",
    "platform_built",
    "platform_uploaded",
    "platform_server_confirmed",
    "platform_attested",
    "attestation_invalidated",
    "rollback_to",
    "note",
    "human_test_requested",
    "human_test_result",
)

#: What the ledger could not say. `authored` exists because moving a
#: bone and authoring a surface had no way to be told apart in any
#: record, which is precisely how the limb chain accumulated five
#: stages of scaling that nobody could later distinguish from sculpting.
WORK_EVENTS = (
    "requested",           # Gary, in his own words
    "classified",          # defect classification + why
    "measured",
    "authored",            # surface vertices moved to make a form
    "rendered",
    "reviewed",            # automated visual review
    "runtime_identity",    # the client said which candidate it loaded
    "decided",             # a human decision, scope-limited
    "certified",           # a named gate answered, with its evidence
    "promoted",
    "superseded",
    "lesson_retained",
    # ADDED 2026-09-11 for the Lord Z component reviews, NARROWLY. The
    # Lead files a hash-bound review REQUEST (actor lead, VERIFIED,
    # subject = the full candidate digest, logical_key visual:<id>).
    # `requested` is untouched and keeps meaning "Gary, in his own
    # words"; a historical `requested` row is never reinterpreted.
    "visual_review_requested",
    "product_states_reviewed",  # ADDED 2026-09-12: Gary's local-console review of one exact product-state declaration digest (preserve); never a visual verdict
    "face_assembly_record",  # ADDED 2026-10-08 (Relay): a region/baseline VERDICT (actor gary) or a TRANSITION (actor lead) for one exact packet/candidate sha256; see factory.qa.face_records
)

#: Workflow self-improvement. A candidate is PROPOSED by the factory and
#: only ever made authoritative by evidence plus, where visual or
#: product authority is affected, Gary.
WORKFLOW_EVENTS = (
    "workflow_candidate_proposed",
    "workflow_candidate_accepted",
    "workflow_candidate_rejected",
)

#: Orchestration telemetry. Declared now rather than in a later schema
#: version because the Supervisor is going to emit these and a schema
#: bump to add a string to an enum is pure churn.
ORCHESTRATION_EVENTS = (
    "lane_launched",
    "lane_collected",
    "lease_acquired",
    "lease_released",
    "backend_unavailable",
    "run_started",         # ADDED 2026-10-15: the launcher-boundary record a writer run cannot start without (factory.chronicle.run_record)
)

EVENT_TYPES = (LEDGER_EVENTS + WORK_EVENTS + WORKFLOW_EVENTS
               + ORCHESTRATION_EVENTS)

#: How well the claim is bound to evidence -- NOT whether the news is
#: good. There is no fifth value.
STATUSES = ("VERIFIED", "REPORTED", "UNKNOWN", "SUPERSEDED")

ACTOR_TYPES = ("gary", "lead", "worker", "supervisor", "instrument")

#: The fields that decide whether two events are THE SAME EVENT.
#: Everything else -- when it happened, where it landed in the sequence,
#: what it measured -- is payload.
IDENTITY_FIELDS = ("avatar_id", "event_type", "subject_sha256",
                   "logical_key")

_AVATAR_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

#: The UUIDv5 namespace every `event_id` is derived under. Pinned as a
#: literal rather than recomputed at import so that changing the seed
#: URL is a visible edit to a constant and not a silent re-identification
#: of every event ever written. `test_event.py` asserts it still equals
#: uuid5(NAMESPACE_URL, EVENT_ID_SEED).
EVENT_ID_SEED = "https://vrchat-avatar-factory/chronicle/af-chronicle-event/1"
EVENT_ID_NAMESPACE = uuid.UUID("b306c782-c695-5826-bcad-46aab78ff9a0")


class ChronicleError(Exception):
    """A malformed event, or a write that would break append-only."""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical(obj) -> str:
    """The one serialisation a digest is ever taken over.

    Sorted keys, no insignificant whitespace, UTF-8 preserved. A digest
    that depends on how the caller happened to format its JSON is not a
    digest, and this repo has already been bitten once by a contract
    whose digest depended on how the file was decoded.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def digest_of(obj) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def derive_event_id(avatar_id: str, event_type: str, subject_sha256=None,
                    logical_key=None) -> str:
    """Same inputs -> same id -> a resubmission is a no-op.

    A deterministic UUIDv5, NOT a ULID and NOT an ordering key. It
    answers exactly one question: "have I seen this event before?"

    `subject_sha256` is the bytes the event is ABOUT. Two measurements
    of the same blend are one event; the same measurement of a different
    blend is a different one, automatically, because the subject hash is
    in the identity.

    `logical_key` is the escape hatch for events that share a subject
    and are genuinely distinct -- two different probes over one candidate,
    say. It is the caller's job to supply one; the default is that they
    are the same event.
    """
    identity = canonical({
        "avatar_id": avatar_id,
        "event_type": event_type,
        "subject_sha256": subject_sha256 or "",
        "logical_key": logical_key or "",
    })
    return str(uuid.uuid5(EVENT_ID_NAMESPACE, identity))


#: Assigned by the log at admission time, not by the event's author, so
#: they are excluded from the digest. `provenance_digest` because it is
#: self-referential; `seq` because an otherwise-identical event must not
#: digest differently depending on how busy the log was when it landed;
#: `admitted_by` because it records who let the event in, which is a
#: fact about the admission and not about the claim.
LOG_ASSIGNED_FIELDS = ("provenance_digest", "seq", "admitted_by")


def provenance_digest(event: dict) -> str:
    """sha256 over the event's own content, and nothing the log added."""
    body = {key: value for key, value in event.items()
            if key not in LOG_ASSIGNED_FIELDS}
    return digest_of(body)


def _check_subject(subject):
    if subject is None:
        return None
    if not isinstance(subject, dict):
        raise ChronicleError(
            f"subject must be an object with at least a path or a "
            f"sha256, got {type(subject).__name__}")
    sha = subject.get("sha256")
    if sha is not None and not _SHA256.match(str(sha)):
        raise ChronicleError(
            f"subject.sha256 must be 64 lowercase hex characters, got "
            f"{sha!r}. A 12-character prefix is a display form and must "
            f"never be stored as if it were the hash.")
    return subject


def build(*, avatar_id, event_type, actor_type, status,
          subject=None, logical_key=None, timestamp_utc=None,
          region_id=None, revision_id=None, workflow_version=None,
          **payload) -> dict:
    """A complete, self-describing event -- validated before it exists.

    Raises rather than returning something half-formed: an event that
    reaches the log malformed is a permanent defect in an append-only
    record, and the cheapest place to refuse it is here.
    """
    if not _AVATAR_ID.match(str(avatar_id or "")):
        raise ChronicleError(
            f"avatar_id {avatar_id!r} does not match "
            f"{_AVATAR_ID.pattern} -- the same rule the spec schema and "
            f"the task manifests already use")
    if event_type not in EVENT_TYPES:
        raise ChronicleError(
            f"{event_type!r} is not a chronicle event type. The types "
            f"are {list(EVENT_TYPES)}")
    if actor_type not in ACTOR_TYPES:
        raise ChronicleError(
            f"{actor_type!r} is not an actor type; the actors are "
            f"{list(ACTOR_TYPES)}")
    if status not in STATUSES:
        raise ChronicleError(
            f"{status!r} is not a chronicle status. The statuses are "
            f"{list(STATUSES)}. Missing evidence is UNKNOWN or REPORTED "
            f"-- it is never VERIFIED.")

    subject = _check_subject(subject)
    subject_sha = (subject or {}).get("sha256")

    if status == "VERIFIED" and not subject_sha:
        raise ChronicleError(
            "a VERIFIED event must name the bytes it is verified "
            "against: subject.sha256 is required. Without it the claim "
            "is REPORTED, which is an honest thing to be.")

    event = {
        "schema_version": SCHEMA,
        "event_id": derive_event_id(avatar_id, event_type, subject_sha,
                                    logical_key),
        "timestamp_utc": timestamp_utc or utc_now(),
        "avatar_id": avatar_id,
        "event_type": event_type,
        "actor_type": actor_type,
        "status": status,
    }
    for key, value in (("region_id", region_id),
                       ("revision_id", revision_id),
                       ("workflow_version", workflow_version),
                       ("logical_key", logical_key),
                       ("subject", subject)):
        if value is not None:
            event[key] = value

    for key, value in payload.items():
        if key in event:
            raise ChronicleError(
                f"payload key {key!r} would overwrite a structural "
                f"field")
        if value is not None:
            event[key] = value

    event["provenance_digest"] = provenance_digest(event)
    return event


def verify_digest(event: dict) -> bool:
    """Does this event still hash to what it says it does?

    The negative control the test suite needs: an event edited in place
    -- the exact thing an append-only log exists to make detectable --
    fails here.
    """
    recorded = event.get("provenance_digest")
    return bool(recorded) and recorded == provenance_digest(event)
