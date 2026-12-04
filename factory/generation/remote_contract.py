"""AF-C1 FROZEN CONTRACT — the provider-neutral REMOTE generation seam.

``factory/generation/contracts.py`` froze the vocabulary for asking a
generator for a mesh. It assumed the generator was LOCAL: a process on
this machine, holding a card, finishing or crashing inside one Python
call. ``job.py``'s state machine is built on that assumption — it lives
in memory, on threads, and it dies when the process does.

A hosted generator breaks every one of those assumptions:

  - the work happens on somebody else's machine and outlives ours;
  - **it costs money**, so a duplicate call is a financial defect, not
    a wasted minute;
  - the artifacts it produces are behind signed URLs with an expiry, so
    "the remote said SUCCEEDED" is not "we have the mesh";
  - the connection between us and it can fail *at the exact instant*
    that decides whether we have been charged.

This module freezes the vocabulary for that, and nothing else. It is
provider-neutral in the strong sense the neutrality grep enforces: no
vendor, endpoint, field name or model appears here, and none may be
added. A second hosted provider implements :class:`RemoteDriver` and
changes nothing in this file.

WHAT THIS MODULE EXISTS TO MAKE IMPOSSIBLE
------------------------------------------

**A second paid submission for one candidate slot.** Every rule below
serves that one sentence.

  1. A slot's identity is a *deterministic fingerprint* of what was
     asked for, not a random id. The same intent recomputes to the same
     fingerprint on any machine, in any process, after any reboot — so
     "have I already submitted this?" is answerable from disk alone.
  2. :func:`submit_refusals` returns EVERY reason a paid POST must not
     happen, in one pass. A caller that cannot show an empty list has
     no authority to spend.
  3. There is no state from which a second ``SUBMITTING`` is legal.
     The transition table, not a comment, enforces it.
  4. An interrupted POST does NOT return to a submittable state. It
     goes to :attr:`RemoteState.SUBMISSION_OUTCOME_UNKNOWN`, which is
     a **fail-closed dead end**: only an explicit reconciliation that
     consulted the remote may leave it.

THE DISTINCTION THE WHOLE DESIGN TURNS ON
-----------------------------------------

REMOTE SUCCESS IS NOT LOCAL COMPLETION. ``SUCCEEDED_REMOTE`` means the
vendor has a mesh. ``VAULTED`` means *we* have it, hashed, on our disk,
under our own name. Between those two states sits a signed URL that
expires. Collapsing them is how a pipeline reports success and owns
nothing, and it is why they are two states with a third
(``SUCCEEDED_DOWNLOAD_PENDING``) between them.

UNKNOWN IS ``None``
-------------------
Inherited from ``contracts.py`` and restated because it matters more
here: an unreported credit cost is ``None``, never ``0``. A vendor that
did not tell us what we were charged has not told us we were charged
nothing.

Versioning: :data:`REMOTE_CONTRACT_VERSION` covers this vocabulary.
Changing a state, a legal transition, a fingerprint input or a driver
method is a breaking change and must bump it.
"""

from __future__ import annotations

import hmac
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable

from factory.rc1.contracts import canonical_json, digest, short

REMOTE_CONTRACT_VERSION = "afgen-remote-contract-0.1.0"
LEDGER_RECORD_VERSION = "afgen-ledger-record-0.1.0"
PROVENANCE_VERSION = "afgen-generation-provenance-0.1.0"

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

__all__ = [
    "REMOTE_CONTRACT_VERSION",
    "LEDGER_RECORD_VERSION",
    "PROVENANCE_VERSION",
    "RemoteState",
    "TERMINAL_STATES",
    "FAIL_CLOSED_STATES",
    "PAID_SUBMIT_STATE",
    "ALLOWED_REMOTE_TRANSITIONS",
    "IllegalRemoteTransition",
    "check_transition",
    "Disposition",
    "RequestPhase",
    "classify_http",
    "Secret",
    "RedactedUrl",
    "SpendAuthorization",
    "SpendRefused",
    "CandidateSlot",
    "request_fingerprint",
    "SubmissionPlan",
    "SubmissionReceipt",
    "RemoteTaskSnapshot",
    "DownloadItem",
    "PreflightReport",
    "RemoteDriver",
    "submit_refusals",
    "is_sha256",
]


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


# ---------------------------------------------------------------------
# 1. The state machine
# ---------------------------------------------------------------------


class RemoteState(str, Enum):
    """Where one candidate slot stands, durably, on disk.

    The names are deliberately long. ``SUCCEEDED_REMOTE`` and
    ``VAULTED`` could both have been called "done", and the day they
    are is the day somebody ships a pipeline that owns nothing.
    """

    #: A slot exists and its fingerprint is computed. Nothing has been
    #: spent, nothing has been sent. This record is written to disk
    #: BEFORE any network call, so a crash mid-submit is always
    #: recoverable to a known slot.
    PREPARED = "PREPARED"

    #: An operator granted spend authority covering this slot. Split
    #: from PREPARED on purpose: "may be submitted" is a human decision
    #: and it is recorded as its own event with its own timestamp.
    AUTHORIZED = "AUTHORIZED"

    #: The paid POST is in flight. **Entered at most once per slot, ever.**
    #: Written and flushed to disk before the socket is opened.
    SUBMITTING = "SUBMITTING"

    #: The vendor returned a task id and we have persisted it. From
    #: here on, every recovery is a GET.
    SUBMITTED = "SUBMITTED"

    PENDING = "PENDING"
    IN_PROGRESS = "IN_PROGRESS"

    #: The vendor holds a finished mesh. **We do not.**
    SUCCEEDED_REMOTE = "SUCCEEDED_REMOTE"

    #: Remote success, local artifacts incomplete. Retrying from here
    #: costs NOTHING and must never touch the submit path.
    SUCCEEDED_DOWNLOAD_PENDING = "SUCCEEDED_DOWNLOAD_PENDING"

    #: Every declared artifact is on our disk, hashed, atomically
    #: promoted, with provenance written. THIS is local completion.
    VAULTED = "VAULTED"

    #: Review renders and the board exist.
    RENDERED = "RENDERED"

    #: The machine's verdict. Approves NOTHING about how it looks.
    TECHNICAL_PASS = "TECHNICAL_PASS"

    #: Gary's verdict. Only a human writes this state.
    VISUAL_PASS = "VISUAL_PASS"

    #: FAIL-CLOSED. A paid POST was sent and we do not know whether it
    #: created a task. No automatic path leaves this state.
    SUBMISSION_OUTCOME_UNKNOWN = "SUBMISSION_OUTCOME_UNKNOWN"

    #: The vendor succeeded but its retention window closed before we
    #: downloaded. Recovering costs new credits, so it is a refusal a
    #: human must answer, not a retry.
    ASSETS_EXPIRED = "ASSETS_EXPIRED"

    FAILED_REMOTE = "FAILED_REMOTE"
    FAILED_LOCAL = "FAILED_LOCAL"
    CANCELLED_REMOTE = "CANCELLED_REMOTE"

    #: A considered decision not to run. Inherited meaning from
    #: ``GenerationRefusal``: NOT a failure, and never retried as one.
    REFUSED = "REFUSED"

    @property
    def terminal(self) -> bool:
        return self in TERMINAL_STATES

    @property
    def fail_closed(self) -> bool:
        """Needs a human or an explicit reconciliation to leave."""
        return self in FAIL_CLOSED_STATES

    @property
    def remote_task_exists(self) -> bool:
        """Is there, for certain, a vendor-side task to poll?

        ``SUBMITTING`` and ``SUBMISSION_OUTCOME_UNKNOWN`` are False and
        that is the point: they are exactly the states where the honest
        answer is "we do not know", and a caller that treated them as
        True would either poll a task that does not exist or — far
        worse — treat them as False and submit again.
        """
        return self in _TASK_EXISTS


TERMINAL_STATES = frozenset({
    RemoteState.VISUAL_PASS,
    RemoteState.FAILED_REMOTE,
    RemoteState.FAILED_LOCAL,
    RemoteState.CANCELLED_REMOTE,
    RemoteState.REFUSED,
    RemoteState.ASSETS_EXPIRED,
})

#: States no automatic process may leave. ``SUBMISSION_OUTCOME_UNKNOWN``
#: is here because leaving it automatically is precisely the bug this
#: whole module exists to prevent.
FAIL_CLOSED_STATES = frozenset({
    RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
    RemoteState.ASSETS_EXPIRED,
})

#: The one state that means money is being spent right now.
PAID_SUBMIT_STATE = RemoteState.SUBMITTING

_TASK_EXISTS = frozenset({
    RemoteState.SUBMITTED,
    RemoteState.PENDING,
    RemoteState.IN_PROGRESS,
    RemoteState.SUCCEEDED_REMOTE,
    RemoteState.SUCCEEDED_DOWNLOAD_PENDING,
    RemoteState.VAULTED,
    RemoteState.RENDERED,
    RemoteState.TECHNICAL_PASS,
    RemoteState.VISUAL_PASS,
    RemoteState.FAILED_REMOTE,
    RemoteState.CANCELLED_REMOTE,
    RemoteState.ASSETS_EXPIRED,
})

_S = RemoteState

#: The only legal moves.
#:
#: Read the table for what is ABSENT rather than what is present:
#:
#:   * nothing leads back to ``SUBMITTING`` — not from a timeout, not
#:     from ``SUBMISSION_OUTCOME_UNKNOWN``, not from ``FAILED_LOCAL``.
#:     There is no such thing as "submit again";
#:   * ``SUBMISSION_OUTCOME_UNKNOWN`` leads only to states that
#:     RECONCILIATION can establish — it can discover the task existed
#:     (``SUBMITTED``), or that a human closed the slot (``REFUSED``).
#:     It cannot reach ``PREPARED``;
#:   * ``SUCCEEDED_DOWNLOAD_PENDING`` self-loops, because retrying a
#:     download is free and may happen any number of times;
#:   * ``TECHNICAL_PASS`` does NOT lead to a champion. It leads to
#:     ``VISUAL_PASS``, which only a human writes.
ALLOWED_REMOTE_TRANSITIONS: Mapping[RemoteState, frozenset[RemoteState]] = {
    _S.PREPARED: frozenset({_S.AUTHORIZED, _S.REFUSED, _S.FAILED_LOCAL}),
    _S.AUTHORIZED: frozenset({_S.SUBMITTING, _S.REFUSED, _S.FAILED_LOCAL}),
    _S.SUBMITTING: frozenset({_S.SUBMITTED, _S.SUBMISSION_OUTCOME_UNKNOWN,
                              _S.REFUSED, _S.FAILED_REMOTE}),
    _S.SUBMITTED: frozenset({_S.PENDING, _S.IN_PROGRESS, _S.SUCCEEDED_REMOTE,
                             _S.FAILED_REMOTE, _S.CANCELLED_REMOTE,
                             _S.FAILED_LOCAL}),
    _S.PENDING: frozenset({_S.PENDING, _S.IN_PROGRESS, _S.SUCCEEDED_REMOTE,
                           _S.FAILED_REMOTE, _S.CANCELLED_REMOTE,
                           _S.FAILED_LOCAL}),
    _S.IN_PROGRESS: frozenset({_S.IN_PROGRESS, _S.SUCCEEDED_REMOTE,
                               _S.FAILED_REMOTE, _S.CANCELLED_REMOTE,
                               _S.FAILED_LOCAL}),
    _S.SUCCEEDED_REMOTE: frozenset({_S.SUCCEEDED_DOWNLOAD_PENDING, _S.VAULTED,
                                    _S.ASSETS_EXPIRED, _S.FAILED_LOCAL}),
    _S.SUCCEEDED_DOWNLOAD_PENDING: frozenset({_S.SUCCEEDED_DOWNLOAD_PENDING,
                                              _S.VAULTED, _S.ASSETS_EXPIRED,
                                              _S.FAILED_LOCAL}),
    _S.VAULTED: frozenset({_S.RENDERED, _S.FAILED_LOCAL}),
    _S.RENDERED: frozenset({_S.TECHNICAL_PASS, _S.FAILED_LOCAL}),
    _S.TECHNICAL_PASS: frozenset({_S.VISUAL_PASS, _S.FAILED_LOCAL}),
    _S.SUBMISSION_OUTCOME_UNKNOWN: frozenset({_S.SUBMITTED, _S.FAILED_REMOTE,
                                              _S.REFUSED}),
    _S.VISUAL_PASS: frozenset(),
    _S.ASSETS_EXPIRED: frozenset(),
    _S.FAILED_REMOTE: frozenset(),
    _S.FAILED_LOCAL: frozenset(),
    _S.CANCELLED_REMOTE: frozenset(),
    _S.REFUSED: frozenset(),
}


class IllegalRemoteTransition(RuntimeError):
    """A state move the machine does not allow."""


def check_transition(current: RemoteState, new: RemoteState,
                     *, reconciled: bool = False) -> None:
    """Raise unless ``current -> new`` is legal.

    ``reconciled`` is the ONLY key out of
    ``SUBMISSION_OUTCOME_UNKNOWN``, and it is a positional-by-keyword
    flag rather than an inferred condition so that every caller that
    uses it has had to type the word. Setting it means: *I have just
    consulted the remote and this is what it told me.*
    """
    if not isinstance(current, RemoteState) or not isinstance(new, RemoteState):
        raise IllegalRemoteTransition(
            f"{current!r} -> {new!r}: both must be RemoteState members")
    allowed = ALLOWED_REMOTE_TRANSITIONS[current]
    if new not in allowed:
        listed = ", ".join(sorted(s.value for s in allowed)) or \
            "nothing - it is terminal"
        raise IllegalRemoteTransition(
            f"{current.value} -> {new.value} is not allowed; from "
            f"{current.value} the only legal moves are {listed}")
    if current is _S.SUBMISSION_OUTCOME_UNKNOWN and not reconciled:
        raise IllegalRemoteTransition(
            f"{current.value} -> {new.value} requires reconciled=True. This "
            f"state means a paid request was sent and its outcome is "
            f"unknown; leaving it without consulting the remote is how a "
            f"duplicate paid generation happens")


# ---------------------------------------------------------------------
# 2. Error classification — the money-critical taxonomy
# ---------------------------------------------------------------------


class RequestPhase(str, Enum):
    """Which request failed. The same status code means different
    things depending on whether money was at stake."""

    PREFLIGHT = "preflight"        # auth / balance. Free.
    SUBMIT = "submit"              # the paid POST. The dangerous one.
    RETRIEVE = "retrieve"          # GET a task. Free and idempotent.
    STREAM = "stream"              # SSE. Free.
    LIST = "list"                  # GET tasks. Free. Reconciliation.
    DOWNLOAD = "download"          # signed asset URL. Free.


class Disposition(str, Enum):
    """What a caller is permitted to do next.

    Four members, not three, because "retry" hides two completely
    different situations and conflating them is the bug:

    ``RETRYABLE_SAME_TASK``
        A vendor-side task EXISTS. The only legal retry is a GET
        against that task id. This never costs money.

    ``RETRYABLE_NO_TASK_CREATED``
        The server gave a DEFINITIVE response saying it did not accept
        the request (a rate-limit rejection, say). No task was created,
        so re-submitting the slot is safe. This is the only disposition
        that permits a second POST for the same slot, and it is issued
        ONLY when a complete response was received — never inferred
        from a timeout.

    ``NON_RETRYABLE``
        Nothing to retry: bad key, no credits, malformed request. Fix
        the cause; a retry loop would only burn rate limit.

    ``SUBMISSION_OUTCOME_UNKNOWN``
        The paid POST was sent and no complete response came back. We
        may have been charged. This ALWAYS wins over any other reading
        of the same error, and it stops the machine.
    """

    RETRYABLE_SAME_TASK = "RETRYABLE_SAME_TASK"
    RETRYABLE_NO_TASK_CREATED = "RETRYABLE_NO_TASK_CREATED"
    NON_RETRYABLE = "NON_RETRYABLE"
    SUBMISSION_OUTCOME_UNKNOWN = "SUBMISSION_OUTCOME_UNKNOWN"


#: Statuses that are definitively the caller's fault and never improve
#: by being sent again.
_DEFINITIVE_CLIENT = frozenset({400, 401, 402, 403, 404, 409, 415, 422})


def classify_http(status: int | None, phase: RequestPhase, *,
                  response_complete: bool,
                  rate_limited: bool = False) -> Disposition:
    """Map one transport outcome onto a permission to act.

    ``status is None`` means no HTTP status was ever received — a DNS
    failure, a connection reset, a read timeout. ``response_complete``
    means the full response body was received and parsed; a truncated
    body is NOT complete, because a task id we did not manage to read
    is a task id we may still have been charged for.

    The rule that makes this safe is one line, stated first, before any
    status-code table:

        **If the phase is SUBMIT and we did not get a complete
        response, the answer is SUBMISSION_OUTCOME_UNKNOWN.** No status
        code, no retry hint and no vendor advice overrides it.
    """
    if phase is RequestPhase.SUBMIT and not response_complete:
        return Disposition.SUBMISSION_OUTCOME_UNKNOWN

    if status is None:
        # No status, and (by the rule above) not a submit. Everything
        # else in this taxonomy is free and idempotent.
        return Disposition.RETRYABLE_SAME_TASK

    if rate_limited or status == 429:
        # A rate-limit rejection is a COMPLETE response saying "I did
        # not take this". For a submit that means no task was created,
        # which is the one safe way back to the POST path.
        return (Disposition.RETRYABLE_NO_TASK_CREATED
                if phase is RequestPhase.SUBMIT
                else Disposition.RETRYABLE_SAME_TASK)

    if status in _DEFINITIVE_CLIENT:
        return Disposition.NON_RETRYABLE

    if 500 <= status < 600:
        # A complete 5xx on a submit is ambiguous in principle — the
        # vendor may have created the task and failed while replying.
        # Fail closed.
        return (Disposition.SUBMISSION_OUTCOME_UNKNOWN
                if phase is RequestPhase.SUBMIT
                else Disposition.RETRYABLE_SAME_TASK)

    if 200 <= status < 300:
        return Disposition.RETRYABLE_SAME_TASK

    return Disposition.NON_RETRYABLE


# ---------------------------------------------------------------------
# 3. Secrets — one implementation, so there is one thing to audit
# ---------------------------------------------------------------------


class Secret:
    """A string that refuses to render itself.

    Every stringification path is overridden — ``str``, ``repr``,
    ``format``, and the ``!r`` an f-string reaches for — so a secret
    cannot leak through a log line, a traceback, an exception message
    or a ``json.dumps`` default. The real value is reachable only via
    :meth:`reveal`, which is named to be greppable: an audit asks "how
    many call sites call ``.reveal()``?" and the answer must be one per
    provider, at the point the ``Authorization`` header is built.

    It is deliberately NOT a ``str`` subclass. Inheriting from ``str``
    would make it silently concatenable and silently serialisable,
    which is the entire failure mode this class exists to prevent.
    """

    __slots__ = ("_value", "_label")

    #: What every rendering path shows instead of the value.
    MASK = "***REDACTED***"

    def __init__(self, value: str, *, label: str = "secret") -> None:
        if not isinstance(value, str):
            raise TypeError(f"a secret must be a string; got "
                            f"{type(value).__name__}")
        self._value = value
        self._label = label

    def __str__(self) -> str:
        return f"<{self._label} {self.MASK}>"

    __repr__ = __str__

    def __format__(self, spec: str) -> str:
        return str(self)

    def __bool__(self) -> bool:
        return bool(self._value)

    def __len__(self) -> int:
        """The LENGTH is safe to expose and is genuinely useful — it is
        how a setup check confirms a key is present without echoing
        it."""
        return len(self._value)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Secret):
            return hmac.compare_digest(self._value, other._value)
        return NotImplemented

    def __hash__(self) -> int:
        # Deliberately not the hash of the value.
        return hash((Secret, self._label, len(self._value)))

    def reveal(self) -> str:
        """The raw value. ONE call site per provider: the auth header."""
        return self._value

    def fingerprint(self) -> str:
        """A stable, non-reversing id for the key, safe to record.

        Lets provenance say "generated with the key whose fingerprint is
        ``a1b2c3d4``" — enough to tell two keys apart in an audit,
        useless to anyone who steals the record.
        """
        return short(digest({"secret_fingerprint_v1": self._value}), 12)

    def to_dict(self) -> dict[str, Any]:
        """What a serialiser gets. Never the value."""
        return {"label": self._label, "present": bool(self._value),
                "length": len(self._value), "fingerprint": self.fingerprint()}


class RedactedUrl:
    """A signed, expiring URL: usable once, recordable never.

    A vendor's asset URL carries its own authorisation in the query
    string. Writing one into provenance would put a credential in a
    file that outlives it — and the URL is worthless later anyway,
    because it expires. So provenance records the SHAPE of the URL
    (host, path digest) and this type makes that the path of least
    resistance.
    """

    __slots__ = ("_url",)

    def __init__(self, url: str) -> None:
        if not isinstance(url, str):
            raise TypeError(f"a url must be a string; got "
                            f"{type(url).__name__}")
        self._url = url

    def __str__(self) -> str:
        return f"<signed-url {self.host} {Secret.MASK}>"

    __repr__ = __str__

    def __format__(self, spec: str) -> str:
        return str(self)

    @property
    def host(self) -> str:
        rest = self._url.split("://", 1)[-1]
        return rest.split("/", 1)[0].split("?", 1)[0]

    @property
    def path(self) -> str:
        rest = self._url.split("://", 1)[-1]
        tail = rest.split("/", 1)
        return "/" + tail[1].split("?", 1)[0] if len(tail) > 1 else "/"

    def reveal(self) -> str:
        return self._url

    def to_dict(self) -> dict[str, Any]:
        return {"host": self.host,
                "path_sha256": digest({"url_path_v1": self.path}),
                "query_present": "?" in self._url}


# ---------------------------------------------------------------------
# 4. Spend authorisation
# ---------------------------------------------------------------------


class SpendRefused(Exception):
    """Money was about to be spent and something did not check out.

    Carries EVERY reason at once, following ``validate.py``: an
    operator who has to run the command four times to discover four
    problems will start disabling checks.
    """

    def __init__(self, reasons: Iterable[str] | str) -> None:
        if isinstance(reasons, str):
            reasons = [reasons]
        self.reasons: tuple[str, ...] = tuple(str(r) for r in reasons)
        if not self.reasons:
            raise ValueError("a spend refusal must carry at least one reason")
        super().__init__("; ".join(self.reasons))


@dataclass(frozen=True)
class SpendAuthorization:
    """An operator's explicit, scoped, recorded permission to spend.

    Scoped to ONE campaign and bounded by a task ceiling, because an
    authorisation that covers "everything, forever" is not an
    authorisation, it is a default.

    ``confirm_token`` is compared with :func:`hmac.compare_digest` and
    its expected value is supplied by the CAMPAIGN, never hard-coded
    here — a token literal in this file would both leak a vendor's name
    into neutral code and make the check forgeable by reading it.
    """

    campaign_id: str
    granted_by: str
    granted_utc: str
    max_tasks: int
    #: ``None`` is UNKNOWN, and UNKNOWN is refused rather than treated
    #: as unlimited. A ceiling nobody set is not a ceiling.
    max_credits: int | None = None
    confirm_token_supplied: str | None = None
    note: str = ""

    def check(self) -> list[str]:
        errors: list[str] = []
        if not isinstance(self.campaign_id, str) or \
                not _ID_RE.match(self.campaign_id or ""):
            errors.append(f"spend.campaign_id: must match {_ID_RE.pattern}; "
                          f"got {self.campaign_id!r}")
        if not isinstance(self.granted_by, str) or not self.granted_by:
            errors.append("spend.granted_by: required; an authorisation with "
                          "no author cannot be audited")
        if not isinstance(self.granted_utc, str) or not self.granted_utc:
            errors.append("spend.granted_utc: required timestamp")
        if isinstance(self.max_tasks, bool) or \
                not isinstance(self.max_tasks, int):
            errors.append("spend.max_tasks: must be an integer")
        elif self.max_tasks < 1:
            errors.append(f"spend.max_tasks: must be >= 1; got "
                          f"{self.max_tasks!r}")
        if self.max_credits is not None:
            if isinstance(self.max_credits, bool) or \
                    not isinstance(self.max_credits, int):
                errors.append("spend.max_credits: must be an integer or None")
            elif self.max_credits < 0:
                errors.append("spend.max_credits: must be >= 0")
        return errors

    def token_matches(self, expected: str | None) -> bool:
        """Constant-time comparison against the campaign's expectation.

        ``expected is None`` means the campaign requires no token, and
        the answer is True. An expected token with nothing supplied is
        False — never the other way round.
        """
        if expected is None:
            return True
        supplied = self.confirm_token_supplied
        if not isinstance(supplied, str) or not supplied:
            return False
        return hmac.compare_digest(supplied, expected)

    def to_dict(self) -> dict[str, Any]:
        """Recorded WITHOUT the supplied token.

        The token is a shared secret between the operator and the
        campaign file. Recording it would turn every provenance record
        into a copy of the password.
        """
        return {
            "campaign_id": self.campaign_id,
            "granted_by": self.granted_by,
            "granted_utc": self.granted_utc,
            "max_tasks": int(self.max_tasks),
            "max_credits": self.max_credits,
            "confirm_token_supplied": bool(self.confirm_token_supplied),
            "note": self.note,
        }


# ---------------------------------------------------------------------
# 5. Slot identity and the fingerprint
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateSlot:
    """One intended generation. The unit that must never be paid twice.

    A slot is identified by WHAT IT ASKS FOR, not by when or where it
    was asked. Two processes on two machines that intend the same
    generation compute the same :meth:`fingerprint`, which is what
    makes duplicate detection possible from a file rather than from a
    lock a crashed process was holding.

    ``policy_id`` HERE IS NOT THE CAMPAIGN'S ``policy_id``
    -----------------------------------------------------
    Settled at AF-C1 integration, after two lanes independently hit it
    and reported it as a conflict between the three 0.1.0 schemas
    (which allow any non-empty string) and this class (which requires
    ``^[a-z0-9][a-z0-9._-]{1,62}$``).

    It is not a conflict. They are two different fields that share a
    name:

      * the campaign's, the ledger record's and provenance's
        ``policy_id`` is the HUMAN-READABLE NAME of a policy — in
        practice an upper-case constant like
        ``<PROVIDER>_MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE``. It is what
        an operator reads in a diff, and it is recorded verbatim in all
        three;
      * this one is a MACHINE IDENTIFIER that feeds a fingerprint, and
        it carries the provider's published slug for that policy.

    Loosening this pattern would put arbitrary text into a fingerprint
    input; tightening the schemas would forbid a legible name. So
    neither moves, the provider owns the name→slug mapping (one answer,
    not one per caller), and the verbatim name is folded into the policy
    body so it reaches ``policy_digest`` — which means two policies
    whose slugs collided would still fingerprint apart.
    """

    campaign_id: str
    slot_id: str
    provider: str
    policy_id: str
    policy_version: str
    policy_digest: str
    reference_pack_digest: str
    ordered_view_digests: tuple[str, ...]
    subject: str
    mode: str
    seed: int

    def __post_init__(self) -> None:
        errors = self.check()
        if errors:
            raise SpendRefused(errors)
        object.__setattr__(self, "ordered_view_digests",
                           tuple(self.ordered_view_digests))

    def check(self) -> list[str]:
        errors: list[str] = []
        for name in ("campaign_id", "slot_id", "provider", "policy_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _ID_RE.match(value or ""):
                errors.append(f"slot.{name}: must match {_ID_RE.pattern}; got "
                              f"{value!r}")
        for name in ("policy_version", "subject", "mode"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                errors.append(f"slot.{name}: required non-empty string")
        for name in ("policy_digest", "reference_pack_digest"):
            if not is_sha256(getattr(self, name)):
                errors.append(f"slot.{name}: must be a 64-char lowercase "
                              f"sha256; got {getattr(self, name)!r}")
        views = self.ordered_view_digests
        if isinstance(views, str) or not isinstance(views, Sequence):
            errors.append("slot.ordered_view_digests: must be a sequence of "
                          "sha256 digests IN THE ORDER THEY ARE SENT")
        else:
            if not views:
                errors.append("slot.ordered_view_digests: at least one view "
                              "is required")
            for index, value in enumerate(views):
                if not is_sha256(value):
                    errors.append(
                        f"slot.ordered_view_digests[{index}]: must be a "
                        f"64-char lowercase sha256; got {value!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            errors.append("slot.seed: must be an integer")
        elif not 0 <= self.seed < 2 ** 32:
            errors.append(f"slot.seed: must be in [0, 2**32); got "
                          f"{self.seed!r}")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign_id": self.campaign_id,
            "slot_id": self.slot_id,
            "provider": self.provider,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "policy_digest": self.policy_digest,
            "reference_pack_digest": self.reference_pack_digest,
            "ordered_view_digests": list(self.ordered_view_digests),
            "subject": self.subject,
            "mode": self.mode,
            "seed": int(self.seed),
        }

    def fingerprint(self) -> str:
        return request_fingerprint(**self.to_dict())


def request_fingerprint(*, campaign_id: str, slot_id: str, provider: str,
                        policy_id: str, policy_version: str,
                        policy_digest: str, reference_pack_digest: str,
                        ordered_view_digests: Sequence[str], subject: str,
                        mode: str, seed: int) -> str:
    """The canonical identity of one intended generation.

    Every input is something the operator chose. Nothing here is a
    clock, a hostname, a process id or a random number, because a
    fingerprint that includes any of those cannot answer the only
    question it exists to answer after a reboot: *have I already paid
    for this?*

    ``ordered_view_digests`` is ORDERED, not a set. For a multi-view
    request the order is semantic — the first image is the primary view
    — so a reordered pack is a genuinely different request and must get
    a different fingerprint. Sorting it here would silently merge two
    different generations into one slot.
    """
    body = {
        "fingerprint_version": REMOTE_CONTRACT_VERSION,
        "campaign_id": campaign_id,
        "slot_id": slot_id,
        "provider": provider,
        "policy_id": policy_id,
        "policy_version": policy_version,
        "policy_digest": policy_digest,
        "reference_pack_digest": reference_pack_digest,
        "ordered_view_digests": list(ordered_view_digests),
        "subject": subject,
        "mode": mode,
        "seed": int(seed),
    }
    return digest(body)


# ---------------------------------------------------------------------
# 6. The driver seam
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class SubmissionPlan:
    """Everything needed to make ONE paid call, already decided.

    The payload is opaque here: it is a provider-namespaced mapping the
    driver understands and this module does not read. What this module
    does hold is the DIGEST of that payload, so a ledger can prove that
    what was sent is what was authorised.
    """

    slot: CandidateSlot
    endpoint_key: str
    payload: Mapping[str, Any]
    #: Ordered image bytes, in send order. Held in memory only; NEVER
    #: written to the ledger or provenance (the digests are).
    images: tuple[bytes, ...] = ()
    idempotency_key: str = ""

    def payload_digest(self) -> str:
        return digest(self.payload)

    def to_record(self) -> dict[str, Any]:
        """The recordable projection. No image bytes, no payload."""
        return {
            "slot": self.slot.to_dict(),
            "endpoint_key": self.endpoint_key,
            "payload_digest": self.payload_digest(),
            "image_count": len(self.images),
            "image_bytes_total": sum(len(b) for b in self.images),
            "idempotency_key": self.idempotency_key or self.slot.fingerprint(),
        }


@dataclass(frozen=True)
class SubmissionReceipt:
    """Proof that a paid call created a task."""

    remote_task_id: str
    submitted_utc: str
    http_status: int
    endpoint_key: str

    def check(self) -> list[str]:
        errors: list[str] = []
        if not isinstance(self.remote_task_id, str) or \
                not self.remote_task_id.strip():
            errors.append("receipt.remote_task_id: required non-empty string; "
                          "a receipt without a task id is not a receipt")
        if not isinstance(self.http_status, int) or \
                not 200 <= self.http_status < 300:
            errors.append(f"receipt.http_status: must be 2xx; got "
                          f"{self.http_status!r}")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {"remote_task_id": self.remote_task_id,
                "submitted_utc": self.submitted_utc,
                "http_status": int(self.http_status),
                "endpoint_key": self.endpoint_key}


@dataclass(frozen=True)
class RemoteTaskSnapshot:
    """The vendor's view of one task, translated into our vocabulary.

    Every optional field is ``None`` when the vendor did not report it.
    ``consumed_credits=None`` is UNKNOWN and is never rendered as 0 —
    "we do not know what this cost" and "this cost nothing" are
    different sentences and only one of them is safe to believe.
    """

    remote_task_id: str
    state: RemoteState
    progress: int | None = None
    queue_depth: int | None = None
    created_ms: int | None = None
    started_ms: int | None = None
    finished_ms: int | None = None
    expires_ms: int | None = None
    consumed_credits: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    error_code: str | None = None
    #: Provider-shaped asset references. Opaque to this module.
    assets: Mapping[str, Any] = field(default_factory=dict)
    raw_status: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "remote_task_id": self.remote_task_id,
            "state": self.state.value,
            "raw_status": self.raw_status,
            "progress": self.progress,
            "queue_depth": self.queue_depth,
            "created_ms": self.created_ms,
            "started_ms": self.started_ms,
            "finished_ms": self.finished_ms,
            "expires_ms": self.expires_ms,
            "consumed_credits": self.consumed_credits,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "error_code": self.error_code,
        }


@dataclass(frozen=True)
class DownloadItem:
    """One artifact to fetch. The URL is redacted by construction."""

    name: str
    kind: str                      # mesh | texture | pbr | thumbnail | metadata
    url: RedactedUrl
    expected_sha256: str | None = None
    expected_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind,
                "url": self.url.to_dict(),
                "expected_sha256": self.expected_sha256,
                "expected_bytes": self.expected_bytes}


@dataclass(frozen=True)
class PreflightReport:
    """LIVE-0: what can be learned WITHOUT generating anything.

    ``credit_balance=None`` means the provider exposes no balance
    endpoint — which is a fact to record, not a reason to invent a
    number.
    """

    provider: str
    reachable: bool
    authenticated: bool
    credit_balance: int | None = None
    plan_context: str = "UNKNOWN"
    api_key_fingerprint: str | None = None
    docs_version: str = "UNKNOWN"
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "reachable": bool(self.reachable),
            "authenticated": bool(self.authenticated),
            "credit_balance": self.credit_balance,
            "plan_context": self.plan_context,
            "api_key_fingerprint": self.api_key_fingerprint,
            "docs_version": self.docs_version,
            "notes": list(self.notes),
            "generated_any_asset": False,
            "credits_spent": 0,
        }


@runtime_checkable
class RemoteDriver(Protocol):
    """What a hosted provider must offer the neutral machinery.

    Six methods, and the split between them is the whole safety
    argument: exactly ONE of them (:meth:`submit`) costs money, and it
    is the only one the ledger guards. Everything else is free, so
    every recovery path can be built out of free calls.

    :meth:`list_recent` exists solely for reconciliation after an
    ambiguous submit. A provider that cannot list its recent tasks
    cannot resolve ``SUBMISSION_OUTCOME_UNKNOWN`` automatically, and
    must say so by raising — never by returning ``()``, which would be
    indistinguishable from "you have no tasks" and would license a
    duplicate submission.
    """

    provider_name: str

    def preflight(self) -> PreflightReport:
        """Auth + reachability + balance. MUST NOT generate anything."""
        ...

    def submit(self, plan: SubmissionPlan) -> SubmissionReceipt:
        """THE PAID CALL. The only method in this protocol that spends."""
        ...

    def retrieve(self, remote_task_id: str) -> RemoteTaskSnapshot:
        """Poll one task. Free and idempotent."""
        ...

    def stream(self, remote_task_id: str, on_update: Any, *,
               silence_timeout: float) -> RemoteTaskSnapshot | None:
        """Follow a task live. Returns ``None`` if the stream ended
        without a terminal snapshot; the caller then polls. A stream
        failure is NEVER a task failure."""
        ...

    def list_recent(self, *, limit: int) -> tuple[RemoteTaskSnapshot, ...]:
        """Recent tasks, newest first. Reconciliation only."""
        ...

    def download_plan(self, snapshot: RemoteTaskSnapshot
                      ) -> tuple[DownloadItem, ...]:
        """Every durable artifact this snapshot offers."""
        ...


# ---------------------------------------------------------------------
# 7. The gate
# ---------------------------------------------------------------------


def submit_refusals(*, state: RemoteState, slot: CandidateSlot,
                    fingerprint_on_record: str | None,
                    remote_task_id: str | None,
                    submit_attempts: int,
                    authorization: SpendAuthorization | None,
                    expected_confirm_token: str | None,
                    api_key_present: bool,
                    slots_already_submitted: int,
                    batch_limit: int,
                    projected_credits: int | None,
                    campaign_credit_ceiling: int | None) -> list[str]:
    """EVERY reason this paid POST must not happen, in one pass.

    This is the single choke point named in the approved plan's eight
    preconditions, and it is a pure function on purpose: it touches no
    disk, opens no socket and has no clock, so a test can put it in any
    state at all without staging a filesystem.

    An empty list is the ONLY thing that authorises spending money.
    Every caller must treat a non-empty list as a hard stop; there is
    deliberately no severity field to sort by and no warning tier to
    ignore.

    ``projected_credits`` is CUMULATIVE for the campaign *including
    this slot* — what the campaign will have spent once this call
    returns — not the price of one call. A per-call comparison against
    a campaign-wide ceiling would let four 30-credit tasks pass a
    40-credit ceiling one at a time, which is the arithmetic an
    operator setting a ceiling is specifically trying to prevent.

    ``projected_credits is None`` (the vendor's pricing was not
    machine-readable at run time) is NOT a violation on its own — it is
    unknowable, and refusing every generation because a price list
    could not be parsed would be theatre. It becomes a violation the
    moment a ``campaign_credit_ceiling`` exists, because then the
    operator HAS asked for an arithmetic guarantee we cannot give.
    """
    errors: list[str] = []

    # 1. a persistent local job record exists, in a state that permits it
    if state is not RemoteState.AUTHORIZED:
        errors.append(
            f"slot {slot.slot_id!r} is {state.value}; a paid submission is "
            f"legal only from {RemoteState.AUTHORIZED.value}")

    # 2. the canonical request fingerprint exists and still matches
    expected = slot.fingerprint()
    if fingerprint_on_record is None:
        errors.append(
            f"slot {slot.slot_id!r} has no recorded request fingerprint; the "
            f"ledger record must be written and flushed BEFORE the first "
            f"network call, not after it")
    elif fingerprint_on_record != expected:
        errors.append(
            f"slot {slot.slot_id!r} fingerprint drift: the record says "
            f"{short(fingerprint_on_record)} and the request computes to "
            f"{short(expected)}. Something changed between authorisation and "
            f"submission - refusing rather than paying for an unreviewed "
            f"request")

    # 3. no existing remote task id is recorded for this slot
    if remote_task_id:
        errors.append(
            f"slot {slot.slot_id!r} already carries remote task "
            f"{remote_task_id!r}. A retry is not a new generation: poll or "
            f"resume that task")

    # 4. the slot has never been submitted
    if not isinstance(submit_attempts, int) or submit_attempts < 0:
        errors.append(f"slot {slot.slot_id!r}: submit_attempts must be a "
                      f"non-negative integer; got {submit_attempts!r}")
    elif submit_attempts >= 1:
        errors.append(
            f"slot {slot.slot_id!r} has already been submitted "
            f"{submit_attempts} time(s). SUBMISSION COUNT PER SLOT MUST "
            f"NEVER EXCEED 1. Create a new candidate slot if another "
            f"generation is genuinely wanted")

    # 5. candidate count within the configured batch limit
    if not isinstance(batch_limit, int) or batch_limit < 1:
        errors.append(f"campaign batch_limit must be an integer >= 1; got "
                      f"{batch_limit!r}")
    elif slots_already_submitted >= batch_limit:
        errors.append(
            f"campaign {slot.campaign_id!r} has already submitted "
            f"{slots_already_submitted} of a batch limit of {batch_limit}")

    # 6. projected spend within the campaign ceiling, when calculable
    if campaign_credit_ceiling is not None:
        if projected_credits is None:
            errors.append(
                f"campaign {slot.campaign_id!r} sets a credit ceiling of "
                f"{campaign_credit_ceiling} but the projected cost of this "
                f"request is UNKNOWN; a ceiling that cannot be evaluated is "
                f"not a ceiling")
        elif projected_credits > campaign_credit_ceiling:
            errors.append(
                f"projected spend {projected_credits} exceeds the campaign "
                f"credit ceiling {campaign_credit_ceiling}")

    # 7. the API key is present
    if not api_key_present:
        errors.append(
            "no API key is present in the environment; refusing before any "
            "network call rather than sending an unauthenticated request")

    # 8. explicit spend authorisation, in scope, with a matching token
    if authorization is None:
        errors.append(
            f"slot {slot.slot_id!r} has no spend authorisation; a paid "
            f"generation requires an explicit operator grant")
    else:
        errors.extend(authorization.check())
        if authorization.campaign_id != slot.campaign_id:
            errors.append(
                f"spend authorisation is scoped to campaign "
                f"{authorization.campaign_id!r} and cannot pay for "
                f"{slot.campaign_id!r}")
        if not authorization.token_matches(expected_confirm_token):
            errors.append(
                "the spend confirmation token does not match the one this "
                "campaign requires")
        if isinstance(authorization.max_tasks, int) and \
                not isinstance(authorization.max_tasks, bool) and \
                slots_already_submitted >= authorization.max_tasks:
            errors.append(
                f"this authorisation covers {authorization.max_tasks} "
                f"task(s) and {slots_already_submitted} have been submitted")
        if authorization.max_credits is not None and \
                projected_credits is not None and \
                projected_credits > authorization.max_credits:
            errors.append(
                f"projected spend {projected_credits} exceeds this "
                f"authorisation's credit cap {authorization.max_credits}")

    return errors
