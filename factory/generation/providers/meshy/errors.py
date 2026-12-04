"""What every failure MEANS — the table, and the two 429s.

:func:`~factory.generation.remote_contract.classify_http` already
decides the money-critical question (*may this be sent again?*). This
module refines the answer with the two things the neutral contract
cannot know: this vendor's error vocabulary, and the fact that one of
its status codes is not an error at all.

THE 429 THAT IS NOT AN ERROR
----------------------------
The vendor returns 429 with two different messages, and they mean
opposite things:

``RateLimitExceeded``
    too many requests per second. A transport concern: back off.

``NoMoreConcurrentTasks``
    the account's queue is full. **Nothing is wrong.** The campaign
    holds the slot and drains its own concurrency window. Treating this
    as a failure would either burn the slot or — much worse — look like
    a reason to "try again", which for a submit means paying twice.

Both classify as ``RETRYABLE_NO_TASK_CREATED`` on a submit, because the
vendor gave a COMPLETE response saying it did not take the request. The
difference between them is not a permission, it is *advice about when*,
and it is surfaced as a distinct signal rather than folded into a
retry-after guess.

NO ``Retry-After`` IS DOCUMENTED
--------------------------------
So the backoff is ours: exponential with full jitter, never a tight
loop. If the vendor ever does send the header we read it, but nothing
depends on its presence.

THE REFUSAL CODES ARE OUR READING, NOT THE VENDOR'S
---------------------------------------------------
The vendor publishes statuses and ``task_error`` codes; it does not
publish a mapping onto this factory's :class:`RefusalCode`. Every
mapping below is therefore an interpretation, and it is written down as
one in ``error_map.json`` so a reader can disagree with a specific line
rather than with a black box.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from factory.generation.contracts import RefusalCode
from factory.generation.remote_contract import (
    Disposition,
    RequestPhase,
    classify_http,
)

__all__ = [
    "RateLimitKind", "classify_rate_limit",
    "STATUS_REFUSAL_CODES", "STATUS_MEANINGS",
    "TASK_ERROR_TYPES", "TASK_ERROR_CODES", "TASK_ERROR_REFUSAL_CODES",
    "refusal_code_for_status", "refusal_code_for_task_error",
    "task_error_record", "retry_after_seconds",
    "ErrorReading", "read_error", "error_map",
]


class RateLimitKind(str, Enum):
    """Which 429 this is. ``NOT_RATE_LIMITED`` for everything else."""

    NOT_RATE_LIMITED = "NOT_RATE_LIMITED"
    #: Too many requests per second. Back off and try the same call.
    RATE_LIMIT_EXCEEDED = "RATE_LIMIT_EXCEEDED"
    #: The account's task queue is full. NOT an error. Hold the slot.
    NO_MORE_CONCURRENT_TASKS = "NO_MORE_CONCURRENT_TASKS"
    #: A 429 whose message we do not recognise. Treated as the
    #: conservative reading (back off), and recorded as unrecognised
    #: rather than assumed to be the harmless one.
    UNRECOGNISED_429 = "UNRECOGNISED_429"


#: The vendor's two documented 429 messages, matched case-insensitively
#: as substrings because the message is prose around the token.
_RATE_LIMIT_TOKENS = {
    "nomoreconcurrenttasks": RateLimitKind.NO_MORE_CONCURRENT_TASKS,
    "ratelimitexceeded": RateLimitKind.RATE_LIMIT_EXCEEDED,
}


def classify_rate_limit(status: int | None,
                        message: str | None) -> RateLimitKind:
    """Which of the two 429s (if either) this response is."""
    if status != 429:
        return RateLimitKind.NOT_RATE_LIMITED
    text = (message or "").replace(" ", "").replace("_", "").lower()
    for token, kind in _RATE_LIMIT_TOKENS.items():
        if token in text:
            return kind
    return RateLimitKind.UNRECOGNISED_429


#: The vendor's own words, abridged, for each documented status.
STATUS_MEANINGS: Mapping[int, str] = {
    400: "unacceptable request; missing or malformed parameters",
    401: "invalid or unauthorised API key",
    402: "Insufficient funds in the account associated with the provided "
         "API key",
    403: "access denied (including CORS rejection for browser requests)",
    404: "the resource does not exist (for example a bad task id)",
    429: "rate limit exceeded",
    500: "internal server error",
}

#: Status -> the factory's refusal vocabulary. ``None`` means "not a
#: refusal": either it succeeded, or it is a wait, or the outcome is
#: unknown and a state machine — not a refusal — must handle it.
STATUS_REFUSAL_CODES: Mapping[int, RefusalCode | None] = {
    400: RefusalCode.INVALID_REQUEST,
    401: RefusalCode.PROVIDER_UNAVAILABLE,
    402: RefusalCode.RESOURCE_UNAVAILABLE,
    403: RefusalCode.PROVIDER_UNAVAILABLE,
    404: RefusalCode.INVALID_REQUEST,
    # 409 and 422 are NOT documented by the vendor. They are handled
    # generically as definitive client errors rather than given
    # invented semantics.
    409: RefusalCode.INVALID_REQUEST,
    422: RefusalCode.INVALID_REQUEST,
    415: RefusalCode.INVALID_REQUEST,
    429: None,
}


def refusal_code_for_status(status: int | None) -> RefusalCode | None:
    """The refusal this status implies, or ``None`` if it implies none.

    A 5xx is deliberately absent from the table: on a free call it is a
    wait, and on a paid submit it is ``SUBMISSION_OUTCOME_UNKNOWN``.
    Neither is a refusal, and calling one would let a caller close a
    slot that may have been charged.
    """
    if status is None:
        return None
    return STATUS_REFUSAL_CODES.get(status)


#: The vendor's documented ``task_error.type`` values.
TASK_ERROR_TYPES = ("invalid_input", "timeout", "service_unavailable",
                    "server_error")

#: The vendor's documented ``task_error.code`` values.
TASK_ERROR_CODES = ("image_too_complex", "model_missing_uv",
                    "model_insufficient_uv", "invalid_input",
                    "moderation_blocked", "timeout",
                    "format_conversion_failed")

#: Our reading of each documented code. Written down as a reading.
TASK_ERROR_REFUSAL_CODES: Mapping[str, RefusalCode] = {
    "image_too_complex": RefusalCode.INVALID_REQUEST,
    "model_missing_uv": RefusalCode.INVALID_REQUEST,
    "model_insufficient_uv": RefusalCode.INVALID_REQUEST,
    "invalid_input": RefusalCode.INVALID_REQUEST,
    "format_conversion_failed": RefusalCode.INVALID_REQUEST,
    # The vendor's content policy declined to generate this. It is the
    # nearest thing in our vocabulary to "you are not permitted to make
    # this", and the verbatim message travels with it either way.
    "moderation_blocked": RefusalCode.RIGHTS_NOT_CLEARED,
    "timeout": RefusalCode.RESOURCE_UNAVAILABLE,
}


def refusal_code_for_task_error(code: str | None,
                                error_type: str | None = None
                                ) -> RefusalCode | None:
    """Our reading of a ``task_error``, code first then type.

    An UNDOCUMENTED code is not silently mapped: it falls through to
    the type, and an undocumented type yields ``None`` so the caller
    records the vendor's words rather than our invention.
    """
    if isinstance(code, str) and code in TASK_ERROR_REFUSAL_CODES:
        return TASK_ERROR_REFUSAL_CODES[code]
    if error_type == "invalid_input":
        return RefusalCode.INVALID_REQUEST
    if error_type in ("timeout", "service_unavailable"):
        return RefusalCode.RESOURCE_UNAVAILABLE
    if error_type == "server_error":
        return RefusalCode.PROVIDER_UNAVAILABLE
    return None


def task_error_record(task_error: Any) -> dict[str, Any] | None:
    """The vendor's failure, recorded VERBATIM plus our reading.

    ``type``, ``message``, ``code`` and ``doc_url`` are copied as the
    vendor sent them. ``documented`` says whether we had heard of the
    values, which is how a vendor change announces itself instead of
    being absorbed.
    """
    if not isinstance(task_error, Mapping):
        return None
    error_type = task_error.get("type")
    code = task_error.get("code")
    reading = refusal_code_for_task_error(
        code if isinstance(code, str) else None,
        error_type if isinstance(error_type, str) else None)
    return {
        "verbatim": {
            "type": error_type,
            "message": task_error.get("message"),
            "code": code,
            "doc_url": task_error.get("doc_url"),
        },
        "documented_type": error_type in TASK_ERROR_TYPES,
        "documented_code": code in TASK_ERROR_CODES if code is not None
                           else None,
        "our_reading": reading.value if reading is not None else None,
        "reading_is_an_interpretation": True,
    }


def retry_after_seconds(headers: Mapping[str, str] | None) -> float | None:
    """``Retry-After`` if the vendor sent one. It documents none.

    Returns ``None`` — UNKNOWN — for a missing or unparseable header,
    which is the normal case and is why the backoff is ours.
    """
    if not headers:
        return None
    for key, value in headers.items():
        if str(key).lower() != "retry-after":
            continue
        try:
            seconds = float(str(value).strip())
        except (TypeError, ValueError):
            return None
        return seconds if seconds >= 0 else None
    return None


@dataclass(frozen=True)
class ErrorReading:
    """Everything one failed response means, decided in one place."""

    status: int | None
    phase: RequestPhase
    response_complete: bool
    disposition: Disposition
    rate_limit: RateLimitKind
    refusal_code: RefusalCode | None
    #: True only for ``NoMoreConcurrentTasks``: the queue is full and
    #: nothing has gone wrong.
    queue_full: bool
    #: The vendor's ``{"message": ...}``, already redacted.
    vendor_message: str | None
    retry_after: float | None

    @property
    def retryable(self) -> bool:
        return self.disposition in (Disposition.RETRYABLE_SAME_TASK,
                                    Disposition.RETRYABLE_NO_TASK_CREATED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "phase": self.phase.value,
            "response_complete": bool(self.response_complete),
            "disposition": self.disposition.value,
            "rate_limit": self.rate_limit.value,
            "refusal_code": (self.refusal_code.value
                             if self.refusal_code is not None else None),
            "queue_full": bool(self.queue_full),
            "vendor_message": self.vendor_message,
            "retry_after": self.retry_after,
        }


def read_error(*, status: int | None, phase: RequestPhase,
               response_complete: bool, vendor_message: str | None = None,
               headers: Mapping[str, str] | None = None) -> ErrorReading:
    """Decide what one transport outcome means. The whole table, once.

    ``vendor_message`` must already have been redacted by the caller;
    this function never sees a key and never builds one.
    """
    kind = classify_rate_limit(status, vendor_message)
    disposition = classify_http(
        status, phase, response_complete=response_complete,
        rate_limited=kind is not RateLimitKind.NOT_RATE_LIMITED)
    return ErrorReading(
        status=status,
        phase=phase,
        response_complete=response_complete,
        disposition=disposition,
        rate_limit=kind,
        refusal_code=refusal_code_for_status(status),
        queue_full=kind is RateLimitKind.NO_MORE_CONCURRENT_TASKS,
        vendor_message=vendor_message,
        retry_after=retry_after_seconds(headers),
    )


def error_map() -> dict[str, Any]:
    """The whole mapping as data — the lane's ``error_map.json``.

    Generated from the tables above rather than written beside them, so
    the committed evidence cannot drift away from the code that acts on
    it.
    """
    per_status = {}
    for status in sorted(set(STATUS_MEANINGS) | set(STATUS_REFUSAL_CODES)):
        readings = {}
        for phase in RequestPhase:
            reading = read_error(status=status, phase=phase,
                                 response_complete=True)
            readings[phase.value] = reading.disposition.value
        code = STATUS_REFUSAL_CODES.get(status)
        per_status[str(status)] = {
            "vendor_meaning": STATUS_MEANINGS.get(
                status, "NOT DOCUMENTED by the vendor; handled generically "
                        "as a definitive client error"),
            "documented_by_vendor": status in STATUS_MEANINGS,
            "refusal_code": code.value if code is not None else None,
            "disposition_by_phase": readings,
        }
    return {
        "what": "how this provider reads every documented failure, and "
                "what a caller is then permitted to do",
        "docs_version": None,          # filled by the caller that knows it
        "rule_that_outranks_the_table": (
            "phase=submit with an incomplete response is "
            "SUBMISSION_OUTCOME_UNKNOWN, whatever the status code says"),
        "http": per_status,
        "rate_limit_429": {
            "RateLimitExceeded": {
                "kind": RateLimitKind.RATE_LIMIT_EXCEEDED.value,
                "meaning": "too many requests per second",
                "handling": "transport backoff, exponential with full "
                            "jitter; no Retry-After header is documented",
                "is_an_error": True,
            },
            "NoMoreConcurrentTasks": {
                "kind": RateLimitKind.NO_MORE_CONCURRENT_TASKS.value,
                "meaning": "the account's queued-task limit is reached",
                "handling": "NOT an error. Surfaced as queue_full so the "
                            "campaign holds the slot and drains its own "
                            "concurrency window",
                "is_an_error": False,
            },
            "unrecognised": {
                "kind": RateLimitKind.UNRECOGNISED_429.value,
                "meaning": "a 429 whose message is neither documented "
                           "token",
                "handling": "treated as the conservative reading (back "
                            "off) and recorded as unrecognised, never "
                            "assumed to be the harmless one",
                "is_an_error": True,
            },
        },
        "task_error": {
            "documented_types": list(TASK_ERROR_TYPES),
            "documented_codes": list(TASK_ERROR_CODES),
            "our_reading": {code: TASK_ERROR_REFUSAL_CODES[code].value
                            for code in sorted(TASK_ERROR_REFUSAL_CODES)},
            "recorded": "type, message, code and doc_url verbatim, plus "
                        "whether each was a value we had heard of",
            "note": "every refusal-code mapping here is OUR reading. The "
                    "vendor publishes error codes, not a mapping onto "
                    "this factory's vocabulary",
        },
        "approves": "NOTHING.",
    }
