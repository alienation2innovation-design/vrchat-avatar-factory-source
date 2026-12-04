"""AF-C1 — the durable ledger, and the gate money passes through.

``job.py`` is a correct in-memory state machine and it stays. It cannot
help here, because it makes three assumptions a hosted generator breaks:
that the work lives in this process, that it ends when this process
ends, and that failing twice costs nothing but time. A hosted task
outlives the process that started it, and a machine can lose power
between "we sent the POST" and "we know what it created".

This module is what survives that. It is provider-neutral: it speaks no
HTTP, imports no provider, names no vendor, and drives everything
through the frozen :class:`~factory.generation.remote_contract.RemoteDriver`
protocol.

THE ORDERING RULE THAT EVERYTHING ELSE DEPENDS ON
-------------------------------------------------

    **The record reaches disk BEFORE the socket opens.**

``PREPARED`` is written and fsynced before anything is sent.
``SUBMITTING`` — with ``submit_attempts`` already at 1 — is written and
fsynced before the POST. If the process dies at any instant, the file on
disk says at least as much as actually happened, never less.

The direction of that inequality is the whole design. A ledger that
*leads* reality by one write costs, at worst, a slot we abandon without
having paid for it. A ledger that *lags* reality by one write is a
ledger that authorises a second payment. Every ambiguity in this module
is resolved towards the first.

Atomicity is not decoration either. A half-written record is worse than
no record: it is the one state in which a reader cannot tell whether we
paid. So every write goes to a temp file in the same directory, is
flushed, is ``os.fsync``-ed, and only then becomes the record by
``os.replace``. A crash before the ``os.replace`` leaves the previous
record exactly as it was.

WHAT HAS NO AUTOMATIC EXIT
--------------------------
``SUBMISSION_OUTCOME_UNKNOWN`` means a paid POST was sent and we do not
know what it created. The frozen contract makes leaving it require
``check_transition(..., reconciled=True)``. This module makes that
*structural* rather than documented: ``reconciled=True`` is typed in
exactly two private places, both of which have just consulted the
remote or just been handed an operator's explicit decision. No public
method takes a ``reconciled`` argument, so no caller can assert it.

And a campaign carrying an unresolved slot cannot authorise a new one:
:meth:`CampaignLedger.authorize` and :meth:`CampaignLedger.submit` both
refuse while any slot may have been paid for. The human exit exists and
is explicit — :meth:`CampaignLedger.resolve_unknown_by_operator` — and
it leads only to terminal states, never back towards a POST.

WHAT IS NEVER WRITTEN
---------------------
No API key, no ``Authorization`` header, no signed asset URL, no image
bytes. That is enforced by construction, not by redaction: the record
is built from an explicit list of typed fields, this module has **zero**
call site for :meth:`Secret.reveal`, it accepts ``api_key_present`` as a boolean
and a key only as a ``Secret`` it fingerprints, and a signed URL only as
a ``RedactedUrl`` it records by shape. :func:`scrub` is defence in depth
over vendor-supplied free text, not the guarantee.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, replace as _replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from factory.generation.lease import pid_alive
from factory.generation.remote_contract import (
    ALLOWED_REMOTE_TRANSITIONS,
    CandidateSlot,
    Disposition,
    DownloadItem,
    IllegalRemoteTransition,
    LEDGER_RECORD_VERSION,
    REMOTE_CONTRACT_VERSION,
    RedactedUrl,
    RemoteDriver,
    RemoteState,
    RemoteTaskSnapshot,
    Secret,
    SpendAuthorization,
    SpendRefused,
    SubmissionPlan,
    check_transition,
    is_sha256,
    submit_refusals,
)
from factory.rc1.contracts import canonical_json, digest

_REPO_ROOT = Path(__file__).resolve().parents[2]
LEDGER_SCHEMA_PATH = (_REPO_ROOT / "schema"
                      / "ledger-record-0.1.0.schema.json")

#: Bumped independently of the record schema: this covers the durable
#: spend grant, which is this module's own artifact.
GRANT_VERSION = "afgen-campaign-spend-grant-0.1.0"
LOCK_VERSION = "afgen-campaign-lock-0.1.0"

#: A lock whose heartbeat is older than this is a *candidate* for
#: reclaim. Being stale is necessary, never sufficient: a live recorded
#: pid still holds. Same rule as ``lease.py``, and for the same reason.
DEFAULT_STALE_AFTER_SECONDS = 300.0

#: How long a durable spend grant covers a campaign before the operator
#: must say yes again. Bounded on purpose: an authorisation that lasted
#: forever would not be an authorisation, it would be a default.
DEFAULT_GRANT_TTL_SECONDS = 24 * 60 * 60.0

#: Reconciliation window defaults, in milliseconds. A vendor's
#: ``created_ms`` should land at or just after the instant we opened
#: the socket; the tolerance before it exists only for clock skew.
DEFAULT_SKEW_MS = 120_000
DEFAULT_WINDOW_MS = 600_000

#: The schema caps the recorded view list at four.
MAX_VIEWS = 4

__all__ = [
    "LEDGER_SCHEMA_PATH",
    "GRANT_VERSION",
    "LedgerError",
    "LedgerLockRequired",
    "LedgerLockTimeout",
    "LedgerLockLost",
    "LedgerCorrupt",
    "LedgerSchemaViolation",
    "RevisionRolledBack",
    "DuplicateSlot",
    "UnknownSlot",
    "SubmissionOutcomeUnknown",
    "StateEvent",
    "LedgerRecord",
    "CampaignLock",
    "CampaignGrant",
    "SlotResolution",
    "ReconciliationReport",
    "CampaignLedger",
    "open_campaign",
    # Re-exported so a caller catching a bad transition does not have to
    # import the frozen contract as well as this module.
    "IllegalRemoteTransition",
    "scrub",
    "utc",
    "parse_utc",
]


# ---------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------


class LedgerError(RuntimeError):
    """The ledger could not be operated as asked."""


class LedgerLockRequired(LedgerError):
    """A campaign-mutating call was made without holding the lock."""


class LedgerLockTimeout(LedgerError):
    """Waited for the campaign lock and did not get it."""


class LedgerLockLost(LedgerError):
    """The lock this process believed it held is now held by another."""


class LedgerCorrupt(LedgerError):
    """A record on disk cannot be parsed. Emphatically not "absent"."""


class LedgerSchemaViolation(LedgerError):
    """A record does not conform to ``ledger-record-0.1.0``.

    Carries every violation at once: an operator who has to write four
    times to discover four problems starts switching validation off.
    """

    def __init__(self, reasons: Iterable[str]) -> None:
        self.reasons: tuple[str, ...] = tuple(str(r) for r in reasons)
        super().__init__("; ".join(self.reasons))


class RevisionRolledBack(LedgerError):
    """A revision moved backwards.

    Either a writer tried to overwrite a newer record with an older
    one, or a reader saw a lower revision than it already held. Both
    mean the store is not the monotonic thing everything above it
    assumes, and both refuse rather than overwrite.
    """


class DuplicateSlot(LedgerError):
    """A slot id already exists in this campaign."""


class UnknownSlot(LedgerError):
    """No record exists for that slot id."""


class SubmissionOutcomeUnknown(LedgerError):
    """A paid POST was sent and no complete answer came back.

    Raised only *after* the durable record has been written and
    fsynced, so a caller that swallows it still cannot make the ledger
    forget.
    """

    def __init__(self, message: str, *, slot_id: str) -> None:
        self.slot_id = slot_id
        super().__init__(message)


# ---------------------------------------------------------------------
# Time, text and redaction helpers
# ---------------------------------------------------------------------


def utc(epoch: float) -> str:
    """The one timestamp format this module writes."""
    return datetime.fromtimestamp(epoch, timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ")


def parse_utc(text: str | None) -> float | None:
    """Epoch seconds from a timestamp we wrote, or ``None``.

    Returns ``None`` rather than raising for anything unparseable,
    because every caller treats "no usable instant" as a reason to stay
    blocked, which is the safe direction.
    """
    if not isinstance(text, str) or not text:
        return None
    value = text.strip()
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


#: An unbroken run long enough to be a credential.
_TOKENISH_RE = re.compile(r"[A-Za-z0-9_\-]{20,}")
#: Digests and uuids look like credentials to the regex above and are
#: not credentials. They are also the most useful thing in a
#: reconciliation note, so they are kept.
_HEXISH_RE = re.compile(r"^[0-9a-f]{8,64}$")
_UUIDISH_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_QUERY_RE = re.compile(r"\?[^\s\"'<>]*")

MAX_FREE_TEXT = 500


def scrub(text: Any, *, limit: int = MAX_FREE_TEXT) -> str:
    """Defence in depth over vendor-supplied free text.

    Strips URL query strings (where a signed asset URL carries its
    authorisation) and redacts any run of 20+ credential-shaped
    characters that is not recognisably a digest or a uuid.

    **This is not the guarantee, and must not be mistaken for one.** A
    credential that happens to be pure lowercase hex is
    indistinguishable from a digest and would survive. The actual
    guarantee is upstream and structural: this module never receives a
    key. It takes ``api_key_present`` as a boolean, a key only as a
    :class:`Secret` it fingerprints, and an asset URL only as a
    :class:`RedactedUrl` it records by shape. No call site for
    :meth:`Secret.reveal` exists in this file.
    """
    if text is None:
        return ""
    value = str(text)
    value = _QUERY_RE.sub("?<query-redacted>", value)

    def _mask(match: "re.Match[str]") -> str:
        token = match.group(0)
        if _HEXISH_RE.match(token) or _UUIDISH_RE.match(token):
            return token
        return Secret.MASK

    value = _TOKENISH_RE.sub(_mask, value)
    value = " ".join(value.split())
    if len(value) > limit:
        value = value[: limit - 3] + "..."
    return value


def _no_credential_objects(payload: Any, where: str = "<record>") -> None:
    """Refuse a record that carries a credential object at all.

    ``Secret`` and ``RedactedUrl`` both render as a mask, so a leak
    through them is unlikely — but "unlikely" is not the standard for a
    file that outlives the credential. A record that reached this point
    holding one has a bug upstream, and the bug should surface here
    rather than as a masked string nobody can explain later.
    """
    if isinstance(payload, (Secret, RedactedUrl)):
        raise LedgerError(
            f"{where}: a {type(payload).__name__} may never be written to "
            f"the ledger; record its fingerprint or its shape instead")
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            _no_credential_objects(value, f"{where}.{key}")
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            _no_credential_objects(value, f"{where}[{index}]")


# ---------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class StateEvent:
    """One entry in a record's history. Append-only, never rewritten."""

    state: str
    at_utc: str
    reason: str = ""
    reconciled: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"state": self.state, "at_utc": self.at_utc}
        if self.reason:
            payload["reason"] = scrub(self.reason)
        if self.reconciled:
            payload["reconciled"] = True
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "StateEvent":
        return cls(state=str(payload["state"]),
                   at_utc=str(payload["at_utc"]),
                   reason=str(payload.get("reason", "")),
                   reconciled=bool(payload.get("reconciled", False)))


@dataclass(frozen=True)
class LedgerRecord:
    """One candidate slot's durable state.

    Immutable by construction: every change goes through
    :meth:`evolve`, which is the only place ``revision`` moves, so a
    record cannot be edited in place and written back at the same
    revision.
    """

    campaign_id: str
    slot_id: str
    provider: str
    state: RemoteState
    revision: int
    request_fingerprint: str
    submit_attempts: int
    policy_id: str
    policy_version: str
    policy_digest: str
    reference_pack_digest: str
    ordered_view_ids: tuple[str, ...]
    ordered_view_digests: tuple[str, ...]
    subject: str
    mode: str
    seed: int
    created_utc: str
    updated_utc: str
    factory_commit: str
    docs_version: str
    state_history: tuple[StateEvent, ...]

    # -- optional, all defaulted to the honest "we do not know" ------
    idempotency_key: str = ""
    payload_digest: str | None = None
    reference_pack_id: str = ""
    excluded_view_digests: tuple[str, ...] = ()
    endpoint_key: str = ""
    remote_task_id: str | None = None
    remote_status_raw: str = ""
    submitted_utc: str | None = None
    remote_created_ms: int | None = None
    remote_started_ms: int | None = None
    remote_finished_ms: int | None = None
    remote_expires_ms: int | None = None
    progress: int | None = None
    queue_depth: int | None = None
    consumed_credits: int | None = None
    projected_credits: int | None = None
    task_error: Mapping[str, Any] | None = None
    last_disposition: str | None = None
    last_error: str | None = None
    poll_attempts: int = 0
    download_attempts: int = 0
    downloads: tuple[Mapping[str, Any], ...] = ()
    vault_dir: str | None = None
    provenance_path: str | None = None
    review_dir: str | None = None
    spend_authorization: Mapping[str, Any] | None = None
    api_key_fingerprint: str | None = None
    plan_context: str = "UNKNOWN"
    notes: str = ""

    # -- projection ---------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The written form. An explicit allow-list of fields.

        Deliberately not a dump of ``__dict__`` filtered by a deny
        list: a deny list silently admits every field somebody adds
        later, which is exactly how a signed URL ends up in a file that
        outlives it.
        """
        payload: dict[str, Any] = {
            "record_version": LEDGER_RECORD_VERSION,
            "contract_version": REMOTE_CONTRACT_VERSION,
            "revision": int(self.revision),
            "campaign_id": self.campaign_id,
            "slot_id": self.slot_id,
            "provider": self.provider,
            "state": self.state.value,
            "state_history": [e.to_dict() for e in self.state_history],
            "request_fingerprint": self.request_fingerprint,
            "submit_attempts": int(self.submit_attempts),
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "policy_digest": self.policy_digest,
            "reference_pack_digest": self.reference_pack_digest,
            "ordered_view_ids": list(self.ordered_view_ids),
            "ordered_view_digests": list(self.ordered_view_digests),
            "excluded_view_digests": list(self.excluded_view_digests),
            "subject": self.subject,
            "mode": self.mode,
            "seed": int(self.seed),
            "endpoint_key": self.endpoint_key,
            "remote_task_id": self.remote_task_id,
            "remote_status_raw": scrub(self.remote_status_raw, limit=120),
            "submitted_utc": self.submitted_utc,
            "remote_created_ms": self.remote_created_ms,
            "remote_started_ms": self.remote_started_ms,
            "remote_finished_ms": self.remote_finished_ms,
            "remote_expires_ms": self.remote_expires_ms,
            "progress": self.progress,
            "queue_depth": self.queue_depth,
            "consumed_credits": self.consumed_credits,
            "projected_credits": self.projected_credits,
            "task_error": (dict(self.task_error) if self.task_error is not None
                           else None),
            "last_disposition": self.last_disposition,
            "last_error": (scrub(self.last_error)
                           if self.last_error is not None else None),
            "poll_attempts": int(self.poll_attempts),
            "download_attempts": int(self.download_attempts),
            "downloads": [dict(d) for d in self.downloads],
            "vault_dir": self.vault_dir,
            "provenance_path": self.provenance_path,
            "review_dir": self.review_dir,
            "spend_authorization": (dict(self.spend_authorization)
                                    if self.spend_authorization is not None
                                    else None),
            "api_key_fingerprint": self.api_key_fingerprint,
            "plan_context": self.plan_context,
            "created_utc": self.created_utc,
            "updated_utc": self.updated_utc,
            "factory_commit": self.factory_commit,
            "docs_version": self.docs_version,
            "notes": scrub(self.notes),
        }
        if self.idempotency_key:
            payload["idempotency_key"] = self.idempotency_key
        if self.payload_digest:
            payload["payload_digest"] = self.payload_digest
        if self.reference_pack_id:
            payload["reference_pack_id"] = self.reference_pack_id
        _no_credential_objects(payload)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LedgerRecord":
        try:
            history = tuple(StateEvent.from_dict(e)
                            for e in payload["state_history"])
            return cls(
                campaign_id=str(payload["campaign_id"]),
                slot_id=str(payload["slot_id"]),
                provider=str(payload["provider"]),
                state=RemoteState(payload["state"]),
                revision=int(payload["revision"]),
                request_fingerprint=str(payload["request_fingerprint"]),
                submit_attempts=int(payload["submit_attempts"]),
                policy_id=str(payload["policy_id"]),
                policy_version=str(payload["policy_version"]),
                policy_digest=str(payload["policy_digest"]),
                reference_pack_digest=str(payload["reference_pack_digest"]),
                ordered_view_ids=tuple(payload["ordered_view_ids"]),
                ordered_view_digests=tuple(payload["ordered_view_digests"]),
                subject=str(payload["subject"]),
                mode=str(payload["mode"]),
                seed=int(payload["seed"]),
                created_utc=str(payload["created_utc"]),
                updated_utc=str(payload["updated_utc"]),
                factory_commit=str(payload["factory_commit"]),
                docs_version=str(payload["docs_version"]),
                state_history=history,
                idempotency_key=str(payload.get("idempotency_key", "")),
                payload_digest=payload.get("payload_digest"),
                reference_pack_id=str(payload.get("reference_pack_id", "")),
                excluded_view_digests=tuple(
                    payload.get("excluded_view_digests", ())),
                endpoint_key=str(payload.get("endpoint_key", "")),
                remote_task_id=payload.get("remote_task_id"),
                remote_status_raw=str(payload.get("remote_status_raw", "")),
                submitted_utc=payload.get("submitted_utc"),
                remote_created_ms=payload.get("remote_created_ms"),
                remote_started_ms=payload.get("remote_started_ms"),
                remote_finished_ms=payload.get("remote_finished_ms"),
                remote_expires_ms=payload.get("remote_expires_ms"),
                progress=payload.get("progress"),
                queue_depth=payload.get("queue_depth"),
                consumed_credits=payload.get("consumed_credits"),
                projected_credits=payload.get("projected_credits"),
                task_error=payload.get("task_error"),
                last_disposition=payload.get("last_disposition"),
                last_error=payload.get("last_error"),
                poll_attempts=int(payload.get("poll_attempts", 0)),
                download_attempts=int(payload.get("download_attempts", 0)),
                downloads=tuple(payload.get("downloads", ())),
                vault_dir=payload.get("vault_dir"),
                provenance_path=payload.get("provenance_path"),
                review_dir=payload.get("review_dir"),
                spend_authorization=payload.get("spend_authorization"),
                api_key_fingerprint=payload.get("api_key_fingerprint"),
                plan_context=str(payload.get("plan_context", "UNKNOWN")),
                notes=str(payload.get("notes", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerCorrupt(
                f"ledger record cannot be parsed: {exc}") from exc

    # -- evolution ----------------------------------------------------

    def evolve(self, *, at_utc: str, state: RemoteState | None = None,
               reason: str = "", reconciled: bool = False,
               **updates: Any) -> "LedgerRecord":
        """A new record, one revision on.

        The only way a record changes. ``revision`` always moves, even
        for a metadata-only update, so "nothing happened" and "we
        polled and learned nothing new" are distinguishable in the
        file.
        """
        history = self.state_history
        new_state = self.state if state is None else state
        if state is not None and state is not self.state:
            history = history + (StateEvent(state=state.value, at_utc=at_utc,
                                            reason=reason,
                                            reconciled=reconciled),)
        return _replace(self, state=new_state, revision=self.revision + 1,
                        updated_utc=at_utc, state_history=history, **updates)

    # -- convenience --------------------------------------------------

    @property
    def may_have_been_paid_for(self) -> bool:
        """Could money already have left, for this slot?

        True from the instant ``SUBMITTING`` is written, and it never
        goes back to False. This is the predicate the campaign-level
        refusals are built on.
        """
        return self.submit_attempts >= 1

    @property
    def blocks_the_campaign(self) -> str | None:
        """Why this slot forbids authorising another, or ``None``.

        A slot whose payment outcome is unknown, or whose POST is still
        in flight, is a slot that may already have cost money. Starting
        another one while that is true is how a campaign spends twice.
        """
        if self.state is RemoteState.SUBMISSION_OUTCOME_UNKNOWN:
            return (f"slot {self.slot_id!r} is SUBMISSION_OUTCOME_UNKNOWN: a "
                    f"paid request was sent and we do not know what it "
                    f"created. Reconcile it, or close it explicitly, before "
                    f"authorising anything else in this campaign")
        if self.state is RemoteState.SUBMITTING:
            return (f"slot {self.slot_id!r} is SUBMITTING: a paid POST is in "
                    f"flight or was interrupted. Resume the campaign so it "
                    f"is resolved before anything else is authorised")
        return None


# ---------------------------------------------------------------------
# The single-writer campaign lock
# ---------------------------------------------------------------------


class CampaignLock:
    """One writer per campaign, across processes and terminals.

    Modelled on ``lease.GpuLease`` and reusing its liveness probe
    rather than reimplementing it, because that probe already encodes
    two lessons this project paid for: on Windows ``os.kill`` kills
    rather than probes, and a lock must be reclaimed by *recorded pid
    plus heartbeat only* — never by process name. A launch marker that
    recorded a dead pid once swept a whole wave's live siblings.

    Everything fails closed. If liveness cannot be established, or the
    record cannot be parsed, the holder is treated as ALIVE and the
    lock is not taken. Waiting costs a slow campaign; a wrong reclaim
    costs two processes submitting one slot.
    """

    def __init__(self, campaign_id: str, path: Path | str, *,
                 stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep,
                 pid: int | None = None,
                 liveness: Callable[[int], bool] = pid_alive,
                 owner: str = "") -> None:
        self.campaign_id = campaign_id
        self.path = Path(path)
        self.stale_after_seconds = float(stale_after_seconds)
        self._clock = clock
        self._sleep = sleep
        self._pid = os.getpid() if pid is None else int(pid)
        self._liveness = liveness
        self._owner = owner
        self._holder_id: str | None = None

    # -- introspection -------------------------------------------------

    @property
    def holder_id(self) -> str | None:
        return self._holder_id

    @property
    def held(self) -> bool:
        """According to the file, not according to hope."""
        if self._holder_id is None:
            return False
        record = self.read()
        return record is not None and record.get("holder_id") == \
            self._holder_id

    def read(self) -> dict[str, Any] | None:
        return self.state()[1]

    def state(self) -> tuple[str, dict[str, Any] | None]:
        """``("free"|"held"|"corrupt", record_or_None)``.

        Free and corrupt are different answers. A record that cannot be
        parsed carries no pid and no heartbeat, so nothing about it can
        be shown to be stale, and treating it as empty would hand the
        campaign to a second writer while the first is still on it.
        """
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return "free", None
        except OSError:
            return "corrupt", None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return "corrupt", None
        if not isinstance(payload, dict) or "holder_id" not in payload \
                or "pid" not in payload or "heartbeat_epoch" not in payload:
            return "corrupt", None
        return "held", payload

    def _judge(self) -> tuple[str | None, str, dict[str, Any] | None]:
        """The reclaim decision AND the record it was made about.

        These have to come back together. Judging one record and then
        re-reading the file to decide what to evict is two reads of a
        thing another thread is allowed to change in between, which is
        how an eviction ends up removing a live holder.
        """
        status, record = self.state()
        if status == "free":
            return "the lock is free", status, record
        if status == "corrupt" or record is None:
            return None, status, record        # unreadable: fail closed
        try:
            pid = int(record["pid"])
            heartbeat = float(record["heartbeat_epoch"])
        except (KeyError, TypeError, ValueError):
            return None, status, record
        if not self._liveness(pid):
            return f"recorded pid {pid} is not running", status, record
        age = self._clock() - heartbeat
        if age > self.stale_after_seconds:
            return (f"heartbeat is {age:.1f}s old, past the "
                    f"{self.stale_after_seconds:.1f}s timeout"), \
                status, record
        return None, status, record

    def reclaim_reason(self) -> str | None:
        return self._judge()[0]

    # -- lifecycle -----------------------------------------------------

    def _record(self, holder_id: str, acquired: float,
                heartbeat: float) -> dict[str, Any]:
        return {
            "lock_version": LOCK_VERSION,
            "campaign_id": self.campaign_id,
            "holder_id": holder_id,
            "pid": self._pid,
            "owner": self._owner,
            "acquired_epoch": acquired,
            "heartbeat_epoch": heartbeat,
            "acquired_utc": utc(acquired),
            "heartbeat_utc": utc(heartbeat),
            "reclaim_rule": "recorded pid + heartbeat ONLY; never by "
                            "process name",
        }

    def _create_exclusive(self, holder_id: str) -> bool:
        """Become the holder, or change nothing at all.

        ``O_CREAT|O_EXCL`` is the whole mutual exclusion. Of any number
        of contenders, exactly one create succeeds; the rest are told
        the file is already there. Nothing else in this class may make
        a caller a holder.
        """
        now = self._clock()
        payload = self._record(holder_id, now, now)
        try:
            handle = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        except PermissionError:
            # Windows again: an exclusive create races a concurrent
            # unlink of the same name and comes back as ERROR_ACCESS_
            # DENIED rather than "already exists". We did not create it,
            # so we do not hold it — fall back to the contention path,
            # which is the fail-closed reading either way.
            return False
        except OSError as exc:
            raise LedgerError(f"cannot create campaign lock at "
                              f"{self.path}: {exc}") from exc
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
        return True

    def _evict(self, stale: dict[str, Any], token: str) -> bool:
        """Remove one stale record, or leave the lock exactly as it was.

        Eviction is a RENAME, never an unlink and never an overwrite,
        because a rename is the atomic claim: of several contenders
        that judged the same stale record, the first rename moves the
        file and every later one is told the source is gone.

        The renamed file is then read back. If it does not carry the
        record that was judged, the lock changed hands between the look
        and the rename, so it goes back where it came from and this
        round is lost — evicting a holder somebody else just acquired
        fairly is the whole failure being fixed here.
        """
        wanted = str(stale.get("holder_id", ""))
        parked = self.path.with_name(f"{self.path.name}.evicting.{token}")
        try:
            _retry_on_sharing_violation(lambda: os.rename(self.path, parked))
        except (FileNotFoundError, FileExistsError, PermissionError):
            return False                       # somebody else got there
        except OSError as exc:
            raise LedgerError(f"cannot evict the stale campaign lock at "
                              f"{self.path}: {exc}") from exc

        raw: str | None = None
        try:
            raw = parked.read_text(encoding="utf-8")
            taken = json.loads(raw)
            ours = (isinstance(taken, dict)
                    and taken.get("holder_id") == wanted)
        except (OSError, json.JSONDecodeError):
            ours = False

        if not ours:
            # Put it back, and only if the name is still free, so a
            # holder who won it in the meantime is not overwritten.
            # os.rename would clobber on POSIX, so the restore goes
            # through the same exclusive create as everything else.
            if raw is not None:
                try:
                    handle = os.open(self.path,
                                     os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                except OSError:
                    pass
                else:
                    with os.fdopen(handle, "w", encoding="utf-8") as stream:
                        stream.write(raw)
            _unlink_quietly(parked)
            return False

        _unlink_quietly(parked)
        return True

    def try_acquire(self) -> bool:
        """One non-blocking attempt. True if we now hold the lock.

        EVERY path that ends in "we hold it" ends by winning
        ``_create_exclusive``. That is the atomicity guarantee, and it
        is the whole of it.

        The version this replaced could acquire by writing over the
        file. Its takeover branch called ``_atomic_write_text`` and then
        read the file back to see whose id had landed — a write, then a
        read, which is not a compare-and-swap and cannot be made into
        one. It handed one lock to two holders two different ways:

          FREE AFTER EXCL   T2's exclusive create fails because T1 holds
                            it. T1 then releases. T2 asks whether it may
                            take over, is told "the lock is free", and
                            writes itself in — while T3, whose create
                            ran after the unlink, has already won it
                            fairly. This is the one the suite caught,
                            about one run in eight.

          LOST UPDATE       T2 and T3 both judge one stale record. T2
                            writes and reads back T2, so T2 holds. T3
                            writes over it and reads back T3, so T3
                            holds. Both are inside.
        """
        if self.held:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        holder_id = uuid.uuid4().hex

        if self._create_exclusive(holder_id):
            self._holder_id = holder_id
            return True

        # Contended. Take over only if the holder is provably stale, and
        # judge the record we are actually going to evict.
        #
        # ONE read, not two, and the reason is correctness before it is
        # cost: asking ``reclaim_reason`` and then reading the file
        # again to see what to evict is two looks at something another
        # thread may change in between, so the record judged stale need
        # not be the record removed. Halving the reads also halves how
        # much of the time this file is held open, which on Windows is
        # what decides whether a holder can delete it -- though it does
        # not cure a caller that spins on ``try_acquire`` with no
        # backoff. Use ``acquire``, which backs off.
        reason, status, stale = self._judge()
        if reason is None:
            return False

        if status == "free" or stale is None:
            # The holder let go between our create and our look. There
            # is nothing to evict, and writing the file here is exactly
            # how the lock got handed out twice. The only correct move
            # is the atomic create, again.
            if self._create_exclusive(holder_id):
                self._holder_id = holder_id
                return True
            return False

        if not self._evict(stale, holder_id):
            return False
        if self._create_exclusive(holder_id):
            self._holder_id = holder_id
            return True
        return False

    def acquire(self, *, timeout: float | None = 30.0,
                initial_backoff: float = 0.02,
                max_backoff: float = 1.0) -> "CampaignLock":
        deadline = None if timeout is None else self._clock() + timeout
        backoff = initial_backoff
        while True:
            if self.try_acquire():
                return self
            if deadline is not None and self._clock() >= deadline:
                status, current = self.state()
                holder = ("free" if current is None
                          else f"pid {current.get('pid')} "
                               f"({current.get('owner') or status})")
                raise LedgerLockTimeout(
                    f"waited {timeout}s for the campaign lock at "
                    f"{self.path}; it is held by {holder}. Two writers on "
                    f"one campaign is how a slot gets submitted twice")
            self._sleep(backoff)
            backoff = min(backoff * 2.0, max_backoff)

    def heartbeat(self) -> None:
        if self._holder_id is None:
            raise LedgerLockLost("this process does not hold the lock")
        current = self.read()
        if current is None or current.get("holder_id") != self._holder_id:
            self._holder_id = None
            raise LedgerLockLost(
                f"the campaign lock at {self.path} is no longer ours")
        acquired = float(current.get("acquired_epoch", self._clock()))
        _atomic_write_text(
            self.path,
            json.dumps(self._record(self._holder_id, acquired, self._clock()),
                       indent=2, sort_keys=True) + "\n")

    def release(self) -> bool:
        """Idempotent, and only ever removes OUR OWN record.

        Calling it twice, or after losing the lock, is not an error —
        but it will never delete somebody else's lock, whatever the
        file says about how old it looks.
        """
        holder_id, self._holder_id = self._holder_id, None
        if holder_id is None:
            return False
        current = self.read()
        if current is None or current.get("holder_id") != holder_id:
            return False
        try:
            _retry_on_sharing_violation(lambda: os.unlink(self.path))
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise LedgerError(f"cannot release campaign lock "
                              f"{self.path}: {exc}") from exc
        return True

    def __enter__(self) -> "CampaignLock":
        return self.acquire()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.release()
        return False


# ---------------------------------------------------------------------
# Atomic writing
# ---------------------------------------------------------------------


#: How long a Windows sharing violation is tolerated before it counts
#: as a real failure. A reader holds a lock file open for microseconds;
#: half a second is several orders of magnitude of headroom.
_SHARING_RETRY_ATTEMPTS = 50
_SHARING_RETRY_DELAY = 0.01


def _retry_on_sharing_violation(operation: Callable[[], None], *,
                                sleep: Callable[[float], None] = time.sleep
                                ) -> None:
    """Run *operation*, retrying only a Windows sharing violation.

    On Windows a file opened for reading by another thread or process
    cannot be deleted or renamed over, and CPython's ``open`` does not
    pass ``FILE_SHARE_DELETE``. So a contender merely *looking* at the
    campaign lock makes the holder's ``release`` fail with
    ``PermissionError`` — which, from a ``finally`` block, would leak
    the lock and take the campaign with it.

    Only ``PermissionError`` is retried. Every other ``OSError`` is a
    real failure and is raised immediately, so a genuine
    disk-is-gone error is never sat on for half a second, and a test
    that simulates a crash still sees exactly one attempt.
    """
    for attempt in range(_SHARING_RETRY_ATTEMPTS):
        try:
            operation()
            return
        except PermissionError:
            if attempt == _SHARING_RETRY_ATTEMPTS - 1:
                raise
            sleep(_SHARING_RETRY_DELAY)


def _atomic_write_text(path: Path, text: str, *,
                       fsync: Callable[[int], None] = os.fsync,
                       replace: Callable[[Any, Any], None] = os.replace
                       ) -> None:
    """Write *text* so the file at *path* is never partly written.

    Temp file in the SAME directory (so ``os.replace`` is a rename
    within one filesystem and therefore atomic), write, flush,
    ``fsync``, replace. Anything that fails before the replace leaves
    the previous content exactly as it was and removes the temp file.

    ``fsync`` and ``replace`` are injectable purely so a test can crash
    the process at a chosen instant; nothing in production passes them.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            fsync(stream.fileno())
        _retry_on_sharing_violation(lambda: replace(tmp, path))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _fsync_dir(path.parent)


def _unlink_quietly(path: Path) -> None:
    """Delete a file we ourselves parked, tolerating its absence.

    Only ever used on the uniquely-named scratch file an eviction
    renames a stale record to. Failing to remove our own litter must
    not fail an acquisition that has already succeeded.
    """
    try:
        _retry_on_sharing_violation(lambda: os.unlink(path))
    except OSError:
        pass


def _fsync_dir(directory: Path) -> None:
    """Durably record the rename itself, where the OS allows it.

    On Windows a directory cannot be opened for ``fsync`` and this is a
    no-op; ``os.replace`` is still atomic there. Best effort, never an
    error, because failing a write that already succeeded would be the
    worse outcome.
    """
    try:
        handle = os.open(directory, getattr(os, "O_DIRECTORY", os.O_RDONLY))
    except OSError:
        return
    try:
        os.fsync(handle)
    except OSError:
        pass
    finally:
        os.close(handle)


# ---------------------------------------------------------------------
# The durable spend grant
# ---------------------------------------------------------------------


def _token_verifier(campaign_id: str, token: str | None) -> str | None:
    """A non-reversing proof that a particular token was typed.

    Salted by campaign id so one campaign's verifier cannot be replayed
    into another. It is an EQUALITY PROOF, not a password store: a
    short, guessable operator token is guessable from the verifier too.
    That is fine for what it is used for — establishing that the human
    who granted this campaign answered the same question the campaign
    is asking now — and it is why the verifier never appears in a
    ledger record.
    """
    if token is None:
        return None
    return digest({"afgen-confirm-token-verifier-v1": token,
                   "campaign_id": campaign_id})


@dataclass(frozen=True)
class CampaignGrant:
    """One operator's answer, reusable for one campaign, for a while.

    Gary's requirement was explicit: once LIVE-1 proves the pipeline he
    must not type a token per candidate forever. So the grant is stored
    once per campaign run and covers every slot in that campaign — but
    it is scoped to that one campaign, bounded by ``batch_limit`` and by
    the authorisation's own ``max_tasks``/``max_credits``, and it
    expires. An authorisation that covered everything forever would not
    be an authorisation, it would be a default.
    """

    campaign_id: str
    run_id: str
    authorization: SpendAuthorization
    batch_limit: int
    granted_epoch: float
    expires_epoch: float
    token_verifier: str | None = None
    grant_version: str = GRANT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "grant_version": self.grant_version,
            "campaign_id": self.campaign_id,
            "run_id": self.run_id,
            "batch_limit": int(self.batch_limit),
            "granted_epoch": float(self.granted_epoch),
            "granted_utc": utc(self.granted_epoch),
            "expires_epoch": float(self.expires_epoch),
            "expires_utc": utc(self.expires_epoch),
            # The token itself is NEVER stored. This proves the same
            # token was typed; it does not reproduce it.
            "confirm_token_verifier": self.token_verifier,
            "authorization": self.authorization.to_dict(),
            "covers": "every slot in THIS campaign, up to batch_limit, "
                      "until it expires",
        }

    def expired(self, now: float) -> bool:
        return now >= self.expires_epoch

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CampaignGrant":
        try:
            auth = payload["authorization"]
            return cls(
                campaign_id=str(payload["campaign_id"]),
                run_id=str(payload["run_id"]),
                authorization=SpendAuthorization(
                    campaign_id=str(auth["campaign_id"]),
                    granted_by=str(auth["granted_by"]),
                    granted_utc=str(auth["granted_utc"]),
                    max_tasks=int(auth["max_tasks"]),
                    max_credits=auth.get("max_credits"),
                    confirm_token_supplied=None,
                    note=str(auth.get("note", "")),
                ),
                batch_limit=int(payload["batch_limit"]),
                granted_epoch=float(payload["granted_epoch"]),
                expires_epoch=float(payload["expires_epoch"]),
                token_verifier=payload.get("confirm_token_verifier"),
                grant_version=str(payload.get("grant_version", GRANT_VERSION)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerCorrupt(
                f"campaign spend grant cannot be parsed: {exc}") from exc


# ---------------------------------------------------------------------
# Reconciliation reporting
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class SlotResolution:
    """What reconciliation did, or could not do, for one slot."""

    slot_id: str
    before: str
    after: str
    action: str
    evidence: str = ""
    blocker: str | None = None
    #: The task this resolution attached to the slot, when it attached
    #: one. Carried as a field rather than parsed back out of
    #: ``evidence`` so the caller's claimed-task bookkeeping cannot be
    #: broken by rewording a sentence.
    remote_task_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"slot_id": self.slot_id, "before": self.before,
                "after": self.after, "action": self.action,
                "remote_task_id": self.remote_task_id,
                "evidence": scrub(self.evidence),
                "blocker": scrub(self.blocker) if self.blocker else None}


@dataclass(frozen=True)
class ReconciliationReport:
    """The whole pass, in the order the brief mandates.

    ``retrieve`` first because it is free and answers most questions;
    ``list_recent`` only for what is left; and anything still
    unresolved is a BLOCKER surfaced for a human, never a guess.
    """

    campaign_id: str
    retrieved: tuple[SlotResolution, ...] = ()
    recognised: tuple[SlotResolution, ...] = ()
    blocked: tuple[SlotResolution, ...] = ()
    list_recent_error: str | None = None
    list_recent_called: bool = False
    snapshots_seen: int = 0

    @property
    def clear(self) -> bool:
        """True when nothing is left for a human to decide."""
        return not self.blocked

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "order": ["retrieve (free, answers most questions)",
                      "list_recent (only for SUBMISSION_OUTCOME_UNKNOWN)",
                      "stop and surface the blocker"],
            "retrieved": [r.to_dict() for r in self.retrieved],
            "recognised": [r.to_dict() for r in self.recognised],
            "blocked": [r.to_dict() for r in self.blocked],
            "list_recent_called": self.list_recent_called,
            "list_recent_error": (scrub(self.list_recent_error)
                                  if self.list_recent_error else None),
            "snapshots_seen": self.snapshots_seen,
            "clear": self.clear,
            "approves": "NOTHING. Reconciliation establishes what the "
                        "vendor did; it approves no spending and no mesh.",
        }


# ---------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------


class CampaignLedger:
    """The durable store for one campaign, at ``<root>/<campaign_id>/``.

    One JSON record per candidate slot, named ``<slot_id>.json``,
    conforming to ``ledger-record-0.1.0`` and serialised with the
    factory's canonical JSON so digests over it are stable.

    Every mutating method requires the campaign lock. That is not
    ceremony: two terminals resuming one campaign is the ordinary way
    this system gets used, and it is the ordinary way one slot gets
    submitted twice.
    """

    def __init__(self, campaign_id: str, *, root: Path | str,
                 factory_commit: str = "UNKNOWN",
                 docs_version: str = "UNKNOWN",
                 plan_context: str = "UNKNOWN",
                 clock: Callable[[], float] = time.time,
                 fsync: Callable[[int], None] = os.fsync,
                 replace: Callable[[Any, Any], None] = os.replace,
                 validate: bool = True,
                 stale_lock_after_seconds: float =
                 DEFAULT_STALE_AFTER_SECONDS) -> None:
        if not isinstance(campaign_id, str) or not campaign_id:
            raise LedgerError("a ledger must belong to a named campaign")
        self.campaign_id = campaign_id
        self.root = Path(root)
        self.dir = self.root / campaign_id
        self.factory_commit = factory_commit or "UNKNOWN"
        self.docs_version = docs_version or "UNKNOWN"
        self.plan_context = plan_context or "UNKNOWN"
        self._clock = clock
        self._fsync = fsync
        self._replace = replace
        self._validate = validate
        self._stale_lock_after = float(stale_lock_after_seconds)
        self._lock: CampaignLock | None = None
        #: Per-slot high-water mark. The reader-side half of
        #: monotonicity: a file that comes back with a LOWER revision
        #: than one we already held is a rolled-back write.
        self._seen_revision: dict[str, int] = {}
        self._schema: Any = None

    # -- paths ---------------------------------------------------------

    def path_for(self, slot_id: str) -> Path:
        return self.dir / f"{slot_id}.json"

    @property
    def lock_path(self) -> Path:
        return self.dir / "_campaign.lock"

    @property
    def grant_path(self) -> Path:
        return self.dir / "_spend_grant.json"

    # -- locking -------------------------------------------------------

    def new_lock(self, *, owner: str = "",
                 pid: int | None = None,
                 liveness: Callable[[int], bool] = pid_alive
                 ) -> CampaignLock:
        return CampaignLock(self.campaign_id, self.lock_path,
                            stale_after_seconds=self._stale_lock_after,
                            clock=self._clock, pid=pid, liveness=liveness,
                            owner=owner)

    @contextmanager
    def lock(self, *, timeout: float | None = 30.0, owner: str = "",
             pid: int | None = None,
             liveness: Callable[[int], bool] = pid_alive
             ) -> Iterator[CampaignLock]:
        """Hold the campaign lock for the duration of the block.

        Released on EVERY exit path, including the exceptional ones.
        ``job.py``'s comment about the 3am deadlock applies here with
        money attached: a lock leaked by an exception is a campaign
        nobody can resume, and the temptation to delete a lock file by
        hand is exactly how two writers end up on one campaign.
        """
        handle = self.new_lock(owner=owner, pid=pid, liveness=liveness)
        handle.acquire(timeout=timeout)
        previous, self._lock = self._lock, handle
        try:
            yield handle
        finally:
            self._lock = previous
            handle.release()

    def _require_lock(self, what: str) -> None:
        if self._lock is None or not self._lock.held:
            raise LedgerLockRequired(
                f"{what} changes a campaign that costs money and requires "
                f"the campaign lock; wrap it in `with ledger.lock():`")

    # -- reading -------------------------------------------------------

    def slot_ids(self) -> list[str]:
        """Every slot with a record, sorted.

        Files beginning with ``_`` or ``.`` are this module's own
        (the lock, the grant); a slot id can never start with either,
        so the filter can never hide a record.
        """
        if not self.dir.is_dir():
            return []
        return sorted(p.stem for p in self.dir.glob("*.json")
                      if not p.name.startswith(("_", ".")))

    def read(self, slot_id: str) -> LedgerRecord | None:
        """One record, straight from disk. ``None`` if absent.

        Refuses a record whose revision has gone BACKWARDS relative to
        the highest this ledger object has already seen for that slot.
        A rolled-back write is not something to read around: it means
        somebody restored an old file over a newer one, and the older
        one may say "not submitted" about a slot we have paid for.
        """
        path = self.path_for(slot_id)
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise LedgerCorrupt(f"cannot read {path}: {exc}") from exc
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LedgerCorrupt(
                f"{path} is not valid JSON ({exc}). A record that cannot be "
                f"parsed is NOT an absent record: refusing rather than "
                f"treating this slot as unsubmitted") from exc
        record = LedgerRecord.from_dict(payload)
        seen = self._seen_revision.get(slot_id)
        if seen is not None and record.revision < seen:
            raise RevisionRolledBack(
                f"slot {slot_id!r}: the file on disk is at revision "
                f"{record.revision} and this reader already held revision "
                f"{seen}. A rolled-back ledger write can only make us think "
                f"we have not paid for something we have")
        self._seen_revision[slot_id] = max(seen or 0, record.revision)
        return record

    def require(self, slot_id: str) -> LedgerRecord:
        record = self.read(slot_id)
        if record is None:
            raise UnknownSlot(
                f"no ledger record for slot {slot_id!r} in campaign "
                f"{self.campaign_id!r}")
        return record

    def records(self) -> list[LedgerRecord]:
        """Every record for the campaign, re-read from disk."""
        return [r for r in (self.read(s) for s in self.slot_ids())
                if r is not None]

    def slots_already_submitted(self) -> int:
        """How many slots in this campaign have ever been submitted.

        **Re-read from disk on every call, never cached and never
        counted from memory.** The number exists to be handed to
        ``submit_refusals``, and the situation it guards against is a
        second process — or this process after a restart — that has no
        memory of the first one's submissions.
        """
        return sum(1 for r in self.records() if r.may_have_been_paid_for)

    def projected_credits_for(self, per_task_credits: int | None
                              ) -> int | None:
        """What the campaign will have spent once ONE more call returns.

        Cumulative, re-read from disk, and computed here rather than
        left to the caller because the caller getting it wrong is
        undetectable and expensive. ``submit_refusals`` documents the
        arithmetic it needs: a per-call comparison lets four 30-credit
        tasks pass a 40-credit ceiling one at a time, which is exactly
        the thing an operator setting a ceiling is trying to prevent.

        ``None`` in gives ``None`` out — an unknowable price stays
        UNKNOWN and is never rendered as a number.
        """
        if per_task_credits is None:
            return None
        if isinstance(per_task_credits, bool) or \
                not isinstance(per_task_credits, int) or \
                per_task_credits < 0:
            raise LedgerError(
                f"projected credits per task must be a non-negative "
                f"integer or None; got {per_task_credits!r}")
        return (self.slots_already_submitted() + 1) * per_task_credits

    def campaign_blockers(self, *, exclude: str | None = None) -> list[str]:
        """Every reason this campaign may not authorise a new slot.

        ``exclude`` drops one slot's own blocker, for the caller that
        is already being told about that slot by
        :func:`submit_refusals`; it never drops anybody else's.
        """
        return [reason for reason in
                (r.blocks_the_campaign for r in self.records()
                 if r.slot_id != exclude)
                if reason]

    # -- writing -------------------------------------------------------

    def _schema_validator(self) -> Any:
        if self._schema is None:
            import jsonschema

            payload = json.loads(
                LEDGER_SCHEMA_PATH.read_text(encoding="utf-8"))
            self._schema = jsonschema.Draft202012Validator(payload)
        return self._schema

    def validate_payload(self, payload: Mapping[str, Any]) -> list[str]:
        """Every schema violation at once, or an empty list."""
        validator = self._schema_validator()
        return [f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: "
                f"{e.message}"
                for e in sorted(validator.iter_errors(dict(payload)),
                                key=lambda e: list(e.absolute_path))]

    def write(self, record: LedgerRecord) -> LedgerRecord:
        """Persist *record* atomically, refusing a backwards revision.

        The write order is: validate, compare revisions, temp file,
        flush, fsync, ``os.replace``. Nothing here opens a socket and
        nothing may be added that does — this method is what the
        ordering rule is measured against.
        """
        payload = record.to_dict()
        if self._validate:
            errors = self.validate_payload(payload)
            if errors:
                raise LedgerSchemaViolation(
                    [f"slot {record.slot_id!r}: {e}" for e in errors])
        path = self.path_for(record.slot_id)
        existing = None
        if path.exists():
            existing = self.read(record.slot_id)
        if existing is not None and record.revision <= existing.revision:
            raise RevisionRolledBack(
                f"slot {record.slot_id!r}: refusing to write revision "
                f"{record.revision} over revision {existing.revision}. "
                f"Revisions are monotonic; an overwrite at the same or a "
                f"lower revision loses whatever the newer one recorded")
        _atomic_write_text(path, canonical_json(payload) + "\n",
                           fsync=self._fsync, replace=self._replace)
        self._seen_revision[record.slot_id] = record.revision
        return record

    def _now(self) -> str:
        return utc(self._clock())

    def _advance(self, record: LedgerRecord, state: RemoteState | None, *,
                 reason: str = "", reconciled: bool = False,
                 **updates: Any) -> LedgerRecord:
        """Transition-check, evolve and WRITE, in that order.

        The single private choke point through which ``reconciled=True``
        may be typed. No public method exposes it, which is how
        ``SUBMISSION_OUTCOME_UNKNOWN`` having no automatic exit becomes
        structural instead of documented.
        """
        if state is not None and state is not record.state:
            check_transition(record.state, state, reconciled=reconciled)
        evolved = record.evolve(at_utc=self._now(), state=state,
                                reason=reason, reconciled=reconciled,
                                **updates)
        return self.write(evolved)

    # -- 1. PREPARED ---------------------------------------------------

    def prepare(self, slot: CandidateSlot, *,
                ordered_view_ids: Sequence[str],
                reference_pack_id: str = "",
                excluded_view_digests: Sequence[str] = (),
                projected_credits: int | None = None,
                api_key_fingerprint: Secret | str | None = None,
                notes: str = "") -> LedgerRecord:
        """Create the slot's record and fsync it. Spends nothing.

        This is the first half of the ordering rule: a slot exists on
        disk, with its fingerprint, before anything at all is sent. A
        crash from here is always recoverable to a known slot that was
        definitely never submitted.

        Re-preparing an untouched slot is idempotent — a resumed
        campaign must not have to remember which slots it already
        laid out. Re-preparing one whose request has CHANGED, or which
        has moved past ``PREPARED``, is refused: those are two
        different generations wearing one slot id.
        """
        self._require_lock("prepare()")
        if not isinstance(slot, CandidateSlot):
            raise LedgerError("prepare() takes a CandidateSlot")
        if slot.campaign_id != self.campaign_id:
            raise LedgerError(
                f"slot {slot.slot_id!r} belongs to campaign "
                f"{slot.campaign_id!r}, not {self.campaign_id!r}")
        view_ids = tuple(str(v) for v in ordered_view_ids)
        if len(view_ids) != len(slot.ordered_view_digests):
            raise LedgerError(
                f"slot {slot.slot_id!r}: {len(view_ids)} view id(s) for "
                f"{len(slot.ordered_view_digests)} view digest(s). The two "
                f"lists are the SAME ordered pack; a mismatch means the "
                f"record cannot say which image is which")
        if not 1 <= len(view_ids) <= MAX_VIEWS:
            raise LedgerError(
                f"slot {slot.slot_id!r}: the ledger record schema carries "
                f"between 1 and {MAX_VIEWS} views; got {len(view_ids)}")

        fingerprint = slot.fingerprint()
        existing = self.read(slot.slot_id)
        if existing is not None:
            if existing.state is not RemoteState.PREPARED:
                raise DuplicateSlot(
                    f"slot {slot.slot_id!r} already exists in state "
                    f"{existing.state.value}; another generation needs "
                    f"another slot id, never a reused one")
            if existing.request_fingerprint != fingerprint:
                raise DuplicateSlot(
                    f"slot {slot.slot_id!r} already exists with a different "
                    f"request fingerprint ({existing.request_fingerprint[:8]} "
                    f"vs {fingerprint[:8]}). Reusing a slot id for a "
                    f"different request would hide one generation behind "
                    f"another's payment history")
            return existing

        now = self._now()
        record = LedgerRecord(
            campaign_id=slot.campaign_id,
            slot_id=slot.slot_id,
            provider=slot.provider,
            state=RemoteState.PREPARED,
            revision=1,
            request_fingerprint=fingerprint,
            submit_attempts=0,
            policy_id=slot.policy_id,
            policy_version=slot.policy_version,
            policy_digest=slot.policy_digest,
            reference_pack_digest=slot.reference_pack_digest,
            ordered_view_ids=view_ids,
            ordered_view_digests=tuple(slot.ordered_view_digests),
            subject=slot.subject,
            mode=slot.mode,
            seed=int(slot.seed),
            created_utc=now,
            updated_utc=now,
            factory_commit=self.factory_commit,
            docs_version=self.docs_version,
            state_history=(StateEvent(
                state=RemoteState.PREPARED.value, at_utc=now,
                reason="slot prepared and fsynced before any network call"),),
            idempotency_key=fingerprint,
            reference_pack_id=reference_pack_id,
            excluded_view_digests=tuple(excluded_view_digests),
            projected_credits=projected_credits,
            api_key_fingerprint=_fingerprint_of(api_key_fingerprint),
            plan_context=self.plan_context,
            notes=notes,
        )
        return self.write(record)

    # -- 2. the durable grant ------------------------------------------

    def grant_spend(self, authorization: SpendAuthorization, *,
                    expected_confirm_token: str | None,
                    batch_limit: int,
                    ttl_seconds: float = DEFAULT_GRANT_TTL_SECONDS
                    ) -> CampaignGrant:
        """Store one operator answer for the whole campaign run.

        Refuses, with every reason at once, unless the authorisation is
        valid, scoped to THIS campaign, and carries the token this
        campaign requires. The token itself is never written — only a
        salted verifier, which is what lets a later process establish
        that the human answered *this* question without the file
        becoming a copy of the password.
        """
        self._require_lock("grant_spend()")
        reasons = list(authorization.check())
        if authorization.campaign_id != self.campaign_id:
            reasons.append(
                f"spend authorisation is scoped to campaign "
                f"{authorization.campaign_id!r} and cannot cover "
                f"{self.campaign_id!r}")
        if not authorization.token_matches(expected_confirm_token):
            reasons.append("the spend confirmation token does not match the "
                           "one this campaign requires")
        if not isinstance(batch_limit, int) or isinstance(batch_limit, bool) \
                or batch_limit < 1:
            reasons.append(f"campaign batch_limit must be an integer >= 1; "
                           f"got {batch_limit!r}")
        if not isinstance(ttl_seconds, (int, float)) or ttl_seconds <= 0:
            reasons.append("a spend grant must expire; ttl_seconds must be "
                           "positive")
        if reasons:
            raise SpendRefused(reasons)

        now = self._clock()
        grant = CampaignGrant(
            campaign_id=self.campaign_id,
            run_id=uuid.uuid4().hex,
            authorization=_replace(authorization,
                                   confirm_token_supplied=None),
            batch_limit=int(batch_limit),
            granted_epoch=now,
            expires_epoch=now + float(ttl_seconds),
            token_verifier=_token_verifier(self.campaign_id,
                                           expected_confirm_token),
        )
        payload = grant.to_dict()
        _no_credential_objects(payload, "<grant>")
        _atomic_write_text(self.grant_path, canonical_json(payload) + "\n",
                           fsync=self._fsync, replace=self._replace)
        return grant

    def load_grant(self, *, expected_confirm_token: str | None
                   ) -> CampaignGrant | None:
        """The stored grant, if it still covers this campaign.

        ``None`` means no grant is stored. A grant that exists but has
        expired, or whose verifier does not match the token this
        campaign now requires, REFUSES — because both mean the human's
        recorded answer was to a different question.
        """
        try:
            raw = self.grant_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise LedgerCorrupt(
                f"cannot read {self.grant_path}: {exc}") from exc
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LedgerCorrupt(
                f"{self.grant_path} is not valid JSON ({exc})") from exc
        grant = CampaignGrant.from_dict(payload)
        reasons: list[str] = []
        if grant.campaign_id != self.campaign_id:
            reasons.append(
                f"the stored grant is for campaign {grant.campaign_id!r}, "
                f"not {self.campaign_id!r}")
        if grant.expired(self._clock()):
            reasons.append(
                f"the spend grant expired at {utc(grant.expires_epoch)}; an "
                f"operator must authorise this campaign again")
        expected_verifier = _token_verifier(self.campaign_id,
                                            expected_confirm_token)
        if grant.token_verifier != expected_verifier:
            reasons.append(
                "the stored grant was made against a different confirmation "
                "token than this campaign now requires")
        if reasons:
            raise SpendRefused(reasons)
        return grant

    def authorization_for(self, *, expected_confirm_token: str | None
                          ) -> SpendAuthorization | None:
        """The authorisation a resumed process may submit under.

        Reconstructed from the stored grant, with
        ``confirm_token_supplied`` restored ONLY because
        :meth:`load_grant` has just proved, against the salted
        verifier, that the operator typed exactly this token for
        exactly this campaign. It replays a human answer to an
        identical question; it does not invent one.
        """
        grant = self.load_grant(
            expected_confirm_token=expected_confirm_token)
        if grant is None:
            return None
        return _replace(grant.authorization,
                        confirm_token_supplied=expected_confirm_token)

    # -- 3. AUTHORIZED -------------------------------------------------

    def authorize(self, slot_id: str, *,
                  authorization: SpendAuthorization | None = None,
                  expected_confirm_token: str | None = None,
                  batch_limit: int | None = None,
                  reason: str = "") -> LedgerRecord:
        """Move a PREPARED slot to AUTHORIZED, or refuse with reasons.

        The brief's step 4: *only a slot that survives reconciliation
        may be AUTHORIZED*. That is enforced here rather than
        documented — while any slot in this campaign may already have
        been paid for and we do not know the outcome, nothing new is
        authorised. The explicit human exits are
        :meth:`reconcile` (which consults the remote) and
        :meth:`resolve_unknown_by_operator` (which closes the slot).
        """
        self._require_lock("authorize()")
        record = self.require(slot_id)
        if authorization is None:
            authorization = self.authorization_for(
                expected_confirm_token=expected_confirm_token)
        if batch_limit is None:
            grant = self.load_grant(
                expected_confirm_token=expected_confirm_token)
            batch_limit = grant.batch_limit if grant is not None else None

        reasons: list[str] = []
        if record.state is not RemoteState.PREPARED:
            reasons.append(
                f"slot {slot_id!r} is {record.state.value}; only a PREPARED "
                f"slot may be authorised")
        if authorization is None:
            reasons.append(
                f"slot {slot_id!r} has no spend authorisation and no stored "
                f"campaign grant; a paid generation requires an explicit "
                f"operator grant")
        else:
            reasons.extend(authorization.check())
            if authorization.campaign_id != self.campaign_id:
                reasons.append(
                    f"spend authorisation is scoped to campaign "
                    f"{authorization.campaign_id!r} and cannot pay for "
                    f"{self.campaign_id!r}")
            if not authorization.token_matches(expected_confirm_token):
                reasons.append("the spend confirmation token does not match "
                               "the one this campaign requires")
        already = self.slots_already_submitted()
        if batch_limit is None:
            reasons.append(
                f"campaign {self.campaign_id!r} has no batch limit; an "
                f"unbounded campaign is not a campaign")
        elif already >= batch_limit:
            reasons.append(
                f"campaign {self.campaign_id!r} has already submitted "
                f"{already} of a batch limit of {batch_limit}")
        reasons.extend(self.campaign_blockers())
        if reasons:
            raise SpendRefused(reasons)
        if authorization is None:             # unreachable; belt and braces
            raise SpendRefused("no spend authorisation")

        return self._advance(
            record, RemoteState.AUTHORIZED,
            reason=reason or (f"authorised by {authorization.granted_by} "
                              f"for up to {authorization.max_tasks} task(s)"),
            spend_authorization=authorization.to_dict())

    # -- 4. the paid call ----------------------------------------------

    def submit_refusals_for(self, slot: CandidateSlot, *,
                            authorization: SpendAuthorization | None,
                            expected_confirm_token: str | None,
                            api_key_present: bool,
                            batch_limit: int,
                            projected_credits: int | None,
                            campaign_credit_ceiling: int | None
                            ) -> list[str]:
        """Every reason this paid POST must not happen, from disk.

        A thin, honest adapter over the frozen
        :func:`~factory.generation.remote_contract.submit_refusals`:
        none of its checks are reimplemented and none may be skipped.
        What this adds is the campaign-wide state it cannot see — the
        submitted count re-read from disk, and any slot whose payment
        outcome is unknown. Those are extra refusals, never fewer.
        """
        record = self.require(slot.slot_id)
        reasons = list(submit_refusals(
            state=record.state,
            slot=slot,
            fingerprint_on_record=record.request_fingerprint,
            remote_task_id=record.remote_task_id,
            submit_attempts=record.submit_attempts,
            authorization=authorization,
            expected_confirm_token=expected_confirm_token,
            api_key_present=bool(api_key_present),
            slots_already_submitted=self.slots_already_submitted(),
            batch_limit=batch_limit,
            projected_credits=projected_credits,
            campaign_credit_ceiling=campaign_credit_ceiling,
        ))
        reasons.extend(self.campaign_blockers(exclude=slot.slot_id))
        return reasons

    def submit(self, *, slot: CandidateSlot, plan: SubmissionPlan,
               driver: RemoteDriver,
               authorization: SpendAuthorization | None = None,
               expected_confirm_token: str | None = None,
               api_key_present: bool = False,
               batch_limit: int | None = None,
               projected_credits: int | None = None,
               projected_credits_per_task: int | None = None,
               campaign_credit_ceiling: int | None = None) -> LedgerRecord:
        """The one method in this module that can cost money.

        Order, and it is the point of the whole file:

        1. take the campaign lock (the caller holds it);
        2. re-read the record and the campaign's submitted count FROM
           DISK;
        3. ask :func:`submit_refusals` — an empty list is the ONLY
           thing that authorises spending;
        4. write ``SUBMITTING`` with ``submit_attempts=1``, flush,
           **fsync**;
        5. only then call ``driver.submit``.

        Pass ``projected_credits_per_task`` rather than
        ``projected_credits`` wherever the price of one call is what
        the campaign knows: the cumulative figure the ceiling has to be
        compared against is then computed here, from disk, instead of
        being an arithmetic the caller can quietly get wrong.

        Between 4 and 5 the process may die at any instant and the file
        already says a paid request was sent. That is the safe
        direction: a slot we abandon without paying costs nothing, and
        a slot we paid for without recording costs twice.
        """
        self._require_lock("submit()")
        if not isinstance(plan, SubmissionPlan):
            raise LedgerError("submit() takes a SubmissionPlan")
        if plan.slot.fingerprint() != slot.fingerprint():
            raise LedgerError(
                f"the submission plan is for a different request than slot "
                f"{slot.slot_id!r}; refusing to pay for an unreviewed one")
        if authorization is None:
            authorization = self.authorization_for(
                expected_confirm_token=expected_confirm_token)
        if batch_limit is None:
            grant = self.load_grant(
                expected_confirm_token=expected_confirm_token)
            batch_limit = grant.batch_limit if grant is not None else 0
        if projected_credits is None and projected_credits_per_task is not None:
            projected_credits = self.projected_credits_for(
                projected_credits_per_task)

        refusals = self.submit_refusals_for(
            slot,
            authorization=authorization,
            expected_confirm_token=expected_confirm_token,
            api_key_present=api_key_present,
            batch_limit=batch_limit,
            projected_credits=projected_credits,
            campaign_credit_ceiling=campaign_credit_ceiling)
        if refusals:
            raise SpendRefused(refusals)

        # ---- the plan itself, checked BEFORE the slot is spent ------
        #
        # ADDED AFTER THE LIVE-1 POST-MORTEM. A driver that refuses a
        # malformed plan before opening a socket used to do it from
        # INSIDE ``driver.submit``, below -- where the record already
        # says SUBMITTING and every exception is (correctly, from here)
        # read as "we may have been charged". So a typo in an endpoint
        # key cost a permanently fail-closed slot and an investigation,
        # for a request that never left the machine.
        #
        # The asymmetry is the point: down there, this module CANNOT
        # tell a pre-network refusal from a POST that died mid-flight,
        # and it must assume the expensive one. Up here, nothing has
        # been sent yet by construction, so the same answer is free.
        #
        # A driver that publishes no ``validate_plan`` is unchanged: it
        # simply gets no extra check, never a assumed-good one.
        validator = getattr(driver, "validate_plan", None)
        if callable(validator):
            plan_problems = list(validator(plan) or ())
            if plan_problems:
                raise SpendRefused(
                    [f"the provider will not send this request: {problem}"
                     for problem in plan_problems]
                    + ["nothing was sent and this slot is untouched; it is "
                       "still AUTHORIZED and may be submitted once the "
                       "request is corrected"])

        record = self.require(slot.slot_id)
        plan_record = plan.to_record()
        # ---- the record reaches disk BEFORE the socket opens ----
        record = self._advance(
            record, RemoteState.SUBMITTING,
            reason="every submit refusal returned empty; this record is "
                   "fsynced before the socket opens",
            submit_attempts=1,
            submitted_utc=self._now(),
            endpoint_key=plan.endpoint_key,
            idempotency_key=plan_record["idempotency_key"],
            payload_digest=plan.payload_digest(),
            projected_credits=projected_credits,
            spend_authorization=(authorization.to_dict()
                                 if authorization else None),
        )
        # ---------------------------------------------------------
        try:
            receipt = driver.submit(plan)
        except BaseException as exc:
            self._advance(
                record, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                reason=f"the paid POST raised {type(exc).__name__} and no "
                       f"complete response was seen",
                last_disposition=Disposition.SUBMISSION_OUTCOME_UNKNOWN.value,
                last_error=f"{type(exc).__name__}: {exc}")
            raise SubmissionOutcomeUnknown(
                f"slot {slot.slot_id!r}: a paid request was sent and "
                f"{type(exc).__name__} came back instead of a receipt. We "
                f"may have been charged. This state has no automatic exit: "
                f"reconcile it, or close it explicitly.",
                slot_id=slot.slot_id) from exc

        problems = list(receipt.check()) if receipt is not None else [
            "the driver returned no receipt at all"]
        if problems:
            self._advance(
                record, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                reason="the paid POST returned an unusable receipt; a "
                       "receipt we cannot read is a task we may still have "
                       "been charged for",
                last_disposition=Disposition.SUBMISSION_OUTCOME_UNKNOWN.value,
                last_error="; ".join(problems))
            raise SubmissionOutcomeUnknown(
                f"slot {slot.slot_id!r}: {'; '.join(problems)}",
                slot_id=slot.slot_id)

        return self._advance(
            record, RemoteState.SUBMITTED,
            reason=f"receipt recorded for remote task "
                   f"{receipt.remote_task_id}",
            remote_task_id=receipt.remote_task_id,
            submitted_utc=receipt.submitted_utc or record.submitted_utc,
            endpoint_key=receipt.endpoint_key or record.endpoint_key,
            last_disposition=Disposition.RETRYABLE_SAME_TASK.value,
            last_error=None)

    def record_definitive_rejection(self, slot_id: str, *,
                                    disposition: Disposition,
                                    reason: str) -> LedgerRecord:
        """A COMPLETE response saying the vendor did not take the request.

        Reachable only from ``SUBMITTING``, and it leads to
        ``FAILED_REMOTE``, which is terminal.

        Worth stating plainly, because it looks like a missing feature
        and is not: the frozen transition table has no path from
        ``SUBMITTING`` back to ``AUTHORIZED``, and the record schema
        caps ``submit_attempts`` at 1. So even
        ``RETRYABLE_NO_TASK_CREATED`` — a complete rate-limit rejection,
        the one disposition that is genuinely safe to re-POST — cannot
        be retried *on this slot*. Another attempt is another slot,
        with its own fingerprint and its own record. Clearing the
        attempt to make room would be the same act as authorising a
        second payment, so this method does not do it, and the
        conservative cost (this slot still counts against
        ``batch_limit``) is left visible rather than papered over.
        """
        self._require_lock("record_definitive_rejection()")
        record = self.require(slot_id)
        return self._advance(
            record, RemoteState.FAILED_REMOTE,
            reason=f"{disposition.value}: {reason}",
            last_disposition=disposition.value,
            last_error=reason)

    # -- 5. polling and adoption ---------------------------------------

    def adopt_snapshot(self, slot_id: str, snapshot: RemoteTaskSnapshot, *,
                       note: str = "", counts_as_poll: bool = False
                       ) -> LedgerRecord:
        """Take the remote's word for what the remote knows.

        The remote is authoritative about the remote and about nothing
        else. Two consequences are enforced here:

        * a local state that is AHEAD of the remote is never dragged
          back — ``VAULTED`` means we hold the mesh and no later poll
          saying ``SUCCEEDED_REMOTE`` un-holds it;
        * ``consumed_credits=None`` is UNKNOWN, so a later poll that
          reports nothing does not erase a number we already learned,
          and it never becomes ``0``.
        """
        self._require_lock("adopt_snapshot()")
        record = self.require(slot_id)
        if record.remote_task_id and \
                snapshot.remote_task_id != record.remote_task_id:
            raise LedgerError(
                f"slot {slot_id!r} holds remote task "
                f"{record.remote_task_id!r} and was handed a snapshot for "
                f"{snapshot.remote_task_id!r}; adopting it would attach one "
                f"slot to two tasks")
        updates = self._metadata_from(record, snapshot)
        if counts_as_poll:
            updates["poll_attempts"] = record.poll_attempts + 1
        target: RemoteState | None = snapshot.state
        reason = note or f"adopted remote status {snapshot.raw_status or '-'}"
        if snapshot.state is record.state:
            target = None
        elif snapshot.state not in ALLOWED_REMOTE_TRANSITIONS[record.state]:
            target = None
            updates["notes"] = scrub(
                f"remote reports {snapshot.state.value} while this record is "
                f"{record.state.value}; keeping the local state. Remote "
                f"success is not local completion.")
        return self._advance(record, target, reason=reason, **updates)

    def _metadata_from(self, record: LedgerRecord,
                       snapshot: RemoteTaskSnapshot) -> dict[str, Any]:
        error = None
        if snapshot.error_type or snapshot.error_message or \
                snapshot.error_code:
            error = {k: scrub(v) for k, v in
                     (("type", snapshot.error_type),
                      ("message", snapshot.error_message),
                      ("code", snapshot.error_code)) if v}
        return {
            "remote_task_id": (record.remote_task_id
                               or snapshot.remote_task_id),
            "remote_status_raw": snapshot.raw_status or record.remote_status_raw,
            "progress": _keep_known(record.progress, snapshot.progress),
            "queue_depth": _keep_known(record.queue_depth,
                                       snapshot.queue_depth),
            "remote_created_ms": _keep_known(record.remote_created_ms,
                                             snapshot.created_ms),
            "remote_started_ms": _keep_known(record.remote_started_ms,
                                             snapshot.started_ms),
            "remote_finished_ms": _keep_known(record.remote_finished_ms,
                                              snapshot.finished_ms),
            "remote_expires_ms": _keep_known(record.remote_expires_ms,
                                             snapshot.expires_ms),
            "consumed_credits": _keep_known(record.consumed_credits,
                                            snapshot.consumed_credits),
            "task_error": error if error is not None else record.task_error,
        }

    def poll(self, slot_id: str, driver: RemoteDriver) -> LedgerRecord:
        """One free GET, adopted. Never touches the submit path."""
        self._require_lock("poll()")
        record = self.require(slot_id)
        if not record.remote_task_id:
            raise LedgerError(
                f"slot {slot_id!r} has no remote task id to poll. If it is "
                f"SUBMISSION_OUTCOME_UNKNOWN, reconcile it; polling a task "
                f"that may not exist cannot answer whether we paid")
        snapshot = driver.retrieve(record.remote_task_id)
        record = self.require(slot_id)
        return self.adopt_snapshot(
            slot_id, snapshot, counts_as_poll=True,
            note=f"poll #{record.poll_attempts + 1}: "
                 f"{snapshot.raw_status or snapshot.state.value}")

    # -- 6. reconciliation ---------------------------------------------

    def adopt_interrupted_submission(self, slot_id: str) -> LedgerRecord:
        """A record left in ``SUBMITTING`` by a dead process.

        The only honest reading: a paid POST was sent and we never saw
        the answer. It becomes ``SUBMISSION_OUTCOME_UNKNOWN``, which is
        fail-closed, and which reconciliation — not this method — is
        the only automatic way out of.
        """
        self._require_lock("adopt_interrupted_submission()")
        record = self.require(slot_id)
        if record.state is not RemoteState.SUBMITTING:
            return record
        return self._advance(
            record, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
            reason="found in SUBMITTING at startup: the process that sent "
                   "the paid POST did not survive to record the answer",
            last_disposition=Disposition.SUBMISSION_OUTCOME_UNKNOWN.value,
            last_error="submission interrupted; outcome unknown")

    def reconcile(self, driver: RemoteDriver, *,
                  list_limit: int = 50,
                  skew_ms: int = DEFAULT_SKEW_MS,
                  window_ms: int = DEFAULT_WINDOW_MS,
                  identify: Callable[[RemoteTaskSnapshot], str | None]
                  | None = None) -> ReconciliationReport:
        """Establish what the vendor actually did, in the mandated order.

        1. Every record with a ``remote_task_id`` is ``retrieve()``-d
           and the remote truth adopted. Always first: it is free and
           it answers most questions.
        2. Only what is left in ``SUBMISSION_OUTCOME_UNKNOWN`` reaches
           ``list_recent()``. A snapshot is *ours* when it is the
           **single** candidate in the creation window that no other
           slot already claims. Two candidates is not a tie to break,
           it is an unanswered question.
        3. Anything still unresolved stays exactly where it is and is
           surfaced as a blocker. ``list_recent`` raising means the
           state is not automatically resolvable at all — and the
           protocol requires a provider that cannot list to raise
           rather than return ``()``, because an empty tuple is
           indistinguishable from "you have no tasks" and would licence
           a duplicate payment.

        Nothing here guesses. A slot leaves
        ``SUBMISSION_OUTCOME_UNKNOWN`` only with a named snapshot and
        the evidence that identified it written into its history.
        """
        self._require_lock("reconcile()")
        retrieved: list[SlotResolution] = []
        recognised: list[SlotResolution] = []
        blocked: list[SlotResolution] = []

        # -- interrupted submits become honestly unknown first --------
        for record in self.records():
            if record.state is RemoteState.SUBMITTING:
                self.adopt_interrupted_submission(record.slot_id)

        # -- step 1: retrieve, always ---------------------------------
        for record in self.records():
            if not record.remote_task_id or record.state.terminal:
                continue
            before = record.state.value
            try:
                snapshot = driver.retrieve(record.remote_task_id)
            except Exception as exc:                # noqa: BLE001
                blocked.append(SlotResolution(
                    slot_id=record.slot_id, before=before, after=before,
                    action="retrieve-failed",
                    blocker=f"retrieve({record.remote_task_id}) raised "
                            f"{type(exc).__name__}: {exc}"))
                continue
            after = self.adopt_snapshot(
                record.slot_id, snapshot,
                note="reconciliation: adopted the remote's own account")
            retrieved.append(SlotResolution(
                slot_id=record.slot_id, before=before,
                after=after.state.value, action="retrieved",
                evidence=f"remote task {snapshot.remote_task_id} reports "
                         f"{snapshot.raw_status or snapshot.state.value}"))

        # -- step 2: only the unknowns reach list_recent --------------
        unknown = [r for r in self.records()
                   if r.state is RemoteState.SUBMISSION_OUTCOME_UNKNOWN]
        if not unknown:
            return ReconciliationReport(
                campaign_id=self.campaign_id, retrieved=tuple(retrieved),
                recognised=(), blocked=tuple(blocked))

        try:
            snapshots = tuple(driver.list_recent(limit=list_limit))
        except Exception as exc:                    # noqa: BLE001
            message = (f"list_recent raised {type(exc).__name__}: {exc}. "
                       f"This state cannot be resolved automatically; a "
                       f"human must establish what the vendor holds before "
                       f"anything else in this campaign is authorised")
            for record in unknown:
                blocked.append(SlotResolution(
                    slot_id=record.slot_id,
                    before=record.state.value, after=record.state.value,
                    action="list-recent-failed", blocker=message))
            return ReconciliationReport(
                campaign_id=self.campaign_id, retrieved=tuple(retrieved),
                recognised=(), blocked=tuple(blocked),
                list_recent_error=message, list_recent_called=True)

        claimed = {r.remote_task_id for r in self.records()
                   if r.remote_task_id}
        for record in unknown:
            resolution = self._recognise(record, snapshots, claimed=claimed,
                                         skew_ms=skew_ms,
                                         window_ms=window_ms,
                                         identify=identify)
            if resolution.blocker:
                blocked.append(resolution)
            else:
                recognised.append(resolution)
                if resolution.remote_task_id:
                    claimed.add(resolution.remote_task_id)

        return ReconciliationReport(
            campaign_id=self.campaign_id, retrieved=tuple(retrieved),
            recognised=tuple(recognised), blocked=tuple(blocked),
            list_recent_called=True, snapshots_seen=len(snapshots))

    def _recognise(self, record: LedgerRecord,
                   snapshots: Sequence[RemoteTaskSnapshot], *,
                   claimed: set[str], skew_ms: int, window_ms: int,
                   identify: Callable[[RemoteTaskSnapshot], str | None] | None
                   ) -> SlotResolution:
        """Is exactly one of these snapshots ours?

        Two ways to be sure, and both must be UNIQUE:

        * *identity* — the provider can read our idempotency key back
          off the task. Decisive when available;
        * *creation window* — the task was created in the interval
          around the instant we opened the socket, and no other slot
          claims it.

        Anything else, including two plausible candidates, is a blocker.
        A tie here is not a coin to flip: guessing wrong attaches one
        slot to another slot's paid task and loses both.
        """
        before = record.state.value

        def stay(blocker: str) -> SlotResolution:
            return SlotResolution(slot_id=record.slot_id, before=before,
                                  after=before, action="stayed-blocked",
                                  blocker=blocker)

        free = [s for s in snapshots if s.remote_task_id not in claimed]
        if not free:
            return stay(
                f"slot {record.slot_id!r}: the vendor listed "
                f"{len(snapshots)} recent task(s) and none is unclaimed. "
                f"Staying in SUBMISSION_OUTCOME_UNKNOWN")

        if identify is not None:
            keyed = [s for s in free
                     if identify(s) == (record.idempotency_key
                                        or record.request_fingerprint)]
            if len(keyed) == 1:
                return self._claim(record, keyed[0], before,
                                   f"identified by the idempotency key the "
                                   f"provider echoed back, on remote task "
                                   f"{keyed[0].remote_task_id}")
            if len(keyed) > 1:
                return stay(
                    f"slot {record.slot_id!r}: {len(keyed)} recent tasks "
                    f"carry our idempotency key. That is not a tie to "
                    f"break; a human must look")

        submitted_at = parse_utc(record.submitted_utc)
        if submitted_at is None:
            return stay(
                f"slot {record.slot_id!r} has no usable submission instant, "
                f"so no creation window can be built. Nothing here may be "
                f"guessed")
        low = int(submitted_at * 1000) - int(skew_ms)
        high = int(submitted_at * 1000) + int(window_ms)
        in_window = [s for s in free
                     if isinstance(s.created_ms, int)
                     and low <= s.created_ms <= high]
        if len(in_window) == 1:
            match = in_window[0]
            return self._claim(
                record, match, before,
                f"created at {match.created_ms} ms, inside the "
                f"[{low}, {high}] ms window around our submission and the "
                f"only unclaimed candidate there, on remote task "
                f"{match.remote_task_id}")
        if not in_window:
            return stay(
                f"slot {record.slot_id!r}: none of the {len(free)} unclaimed "
                f"recent task(s) was created in the [{low}, {high}] ms "
                f"window around our submission. No match means STAY, never "
                f"assume the POST failed")
        return stay(
            f"slot {record.slot_id!r}: {len(in_window)} unclaimed tasks were "
            f"created inside the [{low}, {high}] ms window and nothing "
            f"distinguishes them. Attaching the wrong one would lose a task "
            f"we paid for and claim one we did not")

    def _claim(self, record: LedgerRecord, snapshot: RemoteTaskSnapshot,
               before: str, evidence: str) -> SlotResolution:
        """Adopt a recognised task. The one reconciled exit that exists."""
        updates = self._metadata_from(record, snapshot)
        updates["remote_task_id"] = snapshot.remote_task_id
        updates["last_disposition"] = Disposition.RETRYABLE_SAME_TASK.value
        updates["last_error"] = None
        after = self._advance(record, RemoteState.SUBMITTED,
                              reason=f"reconciled: {evidence}",
                              reconciled=True, **updates)
        return SlotResolution(slot_id=record.slot_id, before=before,
                              after=after.state.value, action="recognised",
                              evidence=evidence,
                              remote_task_id=snapshot.remote_task_id)

    def resolve_unknown_by_operator(self, slot_id: str, *,
                                    decision: RemoteState,
                                    operator: str,
                                    reason: str) -> LedgerRecord:
        """The human exit from ``SUBMISSION_OUTCOME_UNKNOWN``.

        Not an automatic one, and deliberately not a useful one for
        anybody in a hurry: it needs a named operator and a written
        reason, and it leads only to ``REFUSED`` or ``FAILED_REMOTE``,
        both terminal. No path out of this state leads back towards a
        POST, so closing a slot here can never authorise a second
        payment for it — it only stops the slot blocking the rest of
        the campaign.
        """
        self._require_lock("resolve_unknown_by_operator()")
        record = self.require(slot_id)
        if record.state is not RemoteState.SUBMISSION_OUTCOME_UNKNOWN:
            raise LedgerError(
                f"slot {slot_id!r} is {record.state.value}, not "
                f"SUBMISSION_OUTCOME_UNKNOWN; this method exists only to "
                f"close that one state")
        if decision not in (RemoteState.REFUSED, RemoteState.FAILED_REMOTE):
            raise LedgerError(
                f"an operator may close an unknown submission as REFUSED or "
                f"FAILED_REMOTE; {decision.value} is not a decision this "
                f"state can be closed with")
        if not isinstance(operator, str) or not operator.strip():
            raise LedgerError(
                "closing a possibly-paid slot requires a named operator; an "
                "unsigned decision about money cannot be audited")
        if not isinstance(reason, str) or not reason.strip():
            raise LedgerError(
                "closing a possibly-paid slot requires a written reason")
        return self._advance(
            record, decision, reconciled=True,
            reason=f"closed by {operator}: {reason}",
            last_error=f"closed by operator: {reason}")

    # -- 7. local completion -------------------------------------------

    def record_vaulted(self, slot_id: str, *, vault_dir: str,
                       downloads: Sequence[DownloadItem | Mapping[str, Any]],
                       provenance_path: str | None = None,
                       note: str = "") -> LedgerRecord:
        """We hold the artifacts ourselves. THIS is local completion.

        ``SUCCEEDED_REMOTE`` says the vendor has a mesh. ``VAULTED``
        says we do, which is why this refuses unless every declared
        download is verified: a vault entry nobody hashed is a claim,
        not a possession.
        """
        self._require_lock("record_vaulted()")
        record = self.require(slot_id)
        rows = [_download_row(d) for d in downloads]
        if not rows:
            raise LedgerError(
                f"slot {slot_id!r}: VAULTED with no downloads would mean we "
                f"hold nothing")
        unverified = [r["name"] for r in rows if r["state"] != "verified"]
        if unverified:
            raise LedgerError(
                f"slot {slot_id!r}: {', '.join(unverified)} are not verified; "
                f"remote success is not local completion")
        if not vault_dir:
            raise LedgerError(f"slot {slot_id!r}: VAULTED needs a vault_dir")
        return self._advance(
            record, RemoteState.VAULTED,
            reason=note or f"{len(rows)} artifact(s) hashed and promoted",
            downloads=tuple(rows), vault_dir=vault_dir,
            provenance_path=provenance_path,
            download_attempts=record.download_attempts + 1)

    def record_local_failure(self, slot_id: str, reason: str) -> LedgerRecord:
        """Something on OUR side failed. Costs nothing, ends the slot."""
        self._require_lock("record_local_failure()")
        record = self.require(slot_id)
        return self._advance(record, RemoteState.FAILED_LOCAL,
                             reason=reason, last_error=reason)

    # -- reporting -----------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """A campaign-level view for a report or a refusal message.

        No blended score and no aggregate PASS: it counts states and
        lists blockers, and it approves nothing.
        """
        records = self.records()
        by_state: dict[str, int] = {}
        for record in records:
            by_state[record.state.value] = by_state.get(record.state.value,
                                                        0) + 1
        credits = [r.consumed_credits for r in records]
        return {
            "campaign_id": self.campaign_id,
            "ledger_dir": str(self.dir),
            "slots": len(records),
            "by_state": dict(sorted(by_state.items())),
            "slots_already_submitted": self.slots_already_submitted(),
            "blockers": self.campaign_blockers(),
            "consumed_credits_known": [c for c in credits if c is not None],
            "consumed_credits_unknown": sum(1 for c in credits if c is None),
            "approves": "NOTHING. A ledger records what happened; it does "
                        "not say a candidate is good.",
        }


# ---------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------


def _keep_known(current: int | None, incoming: int | None) -> int | None:
    """Prefer a number to ``None``, in both directions.

    ``None`` is UNKNOWN. A later report that knows nothing must not
    erase something we already learned, and an unknown must never be
    rendered as ``0`` — "we do not know what this cost" and "this cost
    nothing" are different sentences and only one of them is safe to
    believe.
    """
    return current if incoming is None else incoming


def _fingerprint_of(value: Secret | str | None) -> str | None:
    """A recordable id for a key. Never the key.

    Accepts a :class:`Secret` and asks it for its own fingerprint —
    which is why this module contains no call site for
    :meth:`Secret.reveal`, and
    why an audit that counts them finds zero here.
    """
    if value is None:
        return None
    if isinstance(value, Secret):
        return value.fingerprint()
    if isinstance(value, str):
        return value
    raise LedgerError(
        f"an api key fingerprint must be a Secret or an already-computed "
        f"fingerprint string; got {type(value).__name__}")


def _download_row(item: DownloadItem | Mapping[str, Any]) -> dict[str, Any]:
    """One ``downloads`` entry, with the URL reduced to its shape."""
    if isinstance(item, DownloadItem):
        shape = item.url.to_dict()
        # A DownloadItem carries what the vendor SAYS the artifact is.
        # That is a plan, never a possession, so it enters the record as
        # ``pending``: only whoever hashed the bytes on our disk may
        # write ``verified``, which is what ``record_vaulted`` insists
        # on before it will call a slot locally complete.
        return {
            "name": item.name,
            "kind": item.kind,
            "state": "pending",
            "sha256": item.expected_sha256,
            "bytes": item.expected_bytes,
            "url_host": shape["host"],
            "url_path_sha256": shape["path_sha256"],
            "error": None,
        }
    if isinstance(item, Mapping):
        row = {
            "name": str(item["name"]),
            "kind": str(item["kind"]),
            "state": str(item.get("state", "pending")),
            "sha256": item.get("sha256"),
            "bytes": item.get("bytes"),
            "error": item.get("error"),
        }
        if "url_host" in item:
            row["url_host"] = str(item["url_host"])
        if "url_path_sha256" in item:
            row["url_path_sha256"] = str(item["url_path_sha256"])
        url = item.get("url")
        if isinstance(url, RedactedUrl):
            shape = url.to_dict()
            row["url_host"] = shape["host"]
            row["url_path_sha256"] = shape["path_sha256"]
        elif url is not None:
            raise LedgerError(
                "a download url must be a RedactedUrl; a signed url is a "
                "credential with an expiry and is recorded by shape only")
        if row["sha256"] is not None and not is_sha256(row["sha256"]):
            raise LedgerError(
                f"download {row['name']!r}: sha256 must be a 64-char "
                f"lowercase digest")
        return row
    raise LedgerError(
        f"a download entry must be a DownloadItem or a mapping; got "
        f"{type(item).__name__}")


def open_campaign(campaign_id: str, *, root: Path | str,
                  **kwargs: Any) -> CampaignLedger:
    """Convenience constructor, for a CLI that has just read a config."""
    return CampaignLedger(campaign_id, root=root, **kwargs)
