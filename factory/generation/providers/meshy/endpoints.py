"""URL builders and response parsers — the only place the API's SHAPE lives.

Two jobs, kept in one module because they are two halves of the same
fact: what we ask for, and how the answer is read.

WHY THE PARSERS ARE STRICT
--------------------------
Everything here fails closed. A status string this module has never
heard of does not become ``IN_PROGRESS`` "for now"; it raises. A
progress value that is not an integer becomes ``None`` (UNKNOWN), never
``0``. A create response whose task id cannot be found raises, so the
caller reaches ``SUBMISSION_OUTCOME_UNKNOWN`` rather than "we got a 200
so it must be fine" — because a task id we could not read is a task id
we may still have been charged for.

WHY EVERY ASSET URL IS WRAPPED
------------------------------
The vendor's asset URLs carry their authorisation in the query string
and expire in three days. :class:`~factory.generation.remote_contract.
RedactedUrl` is applied at the parse boundary rather than at the record
boundary, so a signed URL is never a bare ``str`` anywhere downstream.
That also means a stray ``json.dumps`` of a snapshot's assets raises a
``TypeError`` instead of writing a live credential into a file — a
failure we want loud.

TIMESTAMPS
----------
The vendor reports ``started_at`` / ``finished_at`` as ``0`` before
those moments happen. Zero epoch is not a time, so it is translated to
``None`` on the way in. ``preceding_tasks`` is documented as meaningful
only while a task is ``PENDING``, so it is read as ``queue_depth`` only
in that status and is ``None`` otherwise.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Mapping
from urllib.parse import quote, urlencode

from factory.generation.remote_contract import (
    RedactedUrl,
    RemoteState,
    RemoteTaskSnapshot,
)

#: The single host this provider is permitted to reach. Passed to
#: ``netguard.assert_egress_allowed`` as the whole allow-list.
API_HOST = "api.meshy.ai"

API_BASE_URL = "https://api.meshy.ai/openapi/v1"

#: Recorded in every record this provider produces, so a future reader
#: who finds the API behaving differently can tell whether we misread
#: the documentation or the vendor changed it.
DOCS_VERSION = "meshy-docs-2026-08-28"
DOCS_VERSION_71 = "meshy-docs-2026-10-03"

#: The exact model id. NEVER the moving alias.
MODEL_MESHY_7 = "meshy-7"
MODEL_MESHY_71 = "meshy-7.1"
MODEL_MESHY_6 = "meshy-6"
MODEL_SMART_TOPOLOGY = "meshy-t2"

#: Aliases the vendor documents, and what they resolved to on
#: ``DOCS_VERSION``. An alias is never sent; it is resolved and BOTH
#: values are recorded so provenance says which was which.
MODEL_ALIASES: Mapping[str, str] = {"latest": MODEL_MESHY_7}

__all__ = [
    "API_HOST", "API_BASE_URL", "DOCS_VERSION", "DOCS_VERSION_71",
    "MODEL_MESHY_7", "MODEL_MESHY_71", "MODEL_MESHY_6", "MODEL_SMART_TOPOLOGY",
    "MODEL_ALIASES", "resolve_model",
    "Endpoint", "PAID_ENDPOINTS", "STATUS_TO_STATE",
    "MeshyProtocolError",
    "create_url", "retrieve_url", "list_url", "stream_url",
    "balance_url", "delete_url", "host_of",
    "parse_create", "parse_task", "parse_task_list", "parse_balance",
    "parse_error_message", "asset_items",
]


class MeshyProtocolError(RuntimeError):
    """The API said something this provider cannot read.

    Raised rather than guessed. A response we do not understand is not
    a response we may act on, and the money-critical caller treats this
    as "the outcome is unknown" rather than as a shape it can retry.
    """


class Endpoint(str, Enum):
    """The task-creating endpoints, addressed by their path segment."""

    MULTI_IMAGE_TO_3D = "multi-image-to-3d"
    IMAGE_TO_3D = "image-to-3d"
    REMESH = "remesh"
    RIGGING = "rigging"


#: Every endpoint in :class:`Endpoint` costs credits. It is a frozenset
#: rather than "all of them" so that adding a free task endpoint later
#: is a deliberate edit here and not an accident.
PAID_ENDPOINTS = frozenset(Endpoint)

#: The vendor's status vocabulary translated into ours. Note what is
#: NOT here: ``SUCCEEDED`` maps to ``SUCCEEDED_REMOTE``, never to
#: ``VAULTED``. The vendor has a mesh; we do not.
STATUS_TO_STATE: Mapping[str, RemoteState] = {
    "PENDING": RemoteState.PENDING,
    "IN_PROGRESS": RemoteState.IN_PROGRESS,
    "SUCCEEDED": RemoteState.SUCCEEDED_REMOTE,
    "FAILED": RemoteState.FAILED_REMOTE,
    "CANCELED": RemoteState.CANCELLED_REMOTE,
}


def resolve_model(requested: str) -> tuple[str, bool]:
    """Turn a possibly-aliased model id into the exact one to send.

    Returns ``(resolved, was_alias)``. The caller records both, because
    "we asked for latest and got meshy-7 on this date" and "we asked
    for meshy-7" are different provenance and only one of them can be
    reproduced next year.
    """
    if not isinstance(requested, str) or not requested:
        raise MeshyProtocolError(
            f"ai_model must be a non-empty string; got {requested!r}")
    resolved = MODEL_ALIASES.get(requested)
    if resolved is not None:
        return resolved, True
    return requested, False


# ---------------------------------------------------------------------
# URLs
# ---------------------------------------------------------------------


def _base(base_url: str) -> str:
    if not isinstance(base_url, str) or not base_url.strip():
        raise MeshyProtocolError("base_url must be a non-empty string")
    return base_url.rstrip("/")


def host_of(url: str) -> str:
    """The host part of a URL, port included, without resolving DNS.

    Deliberately string-only: this feeds the egress guard, and a
    function that resolved names would make the guard's answer depend
    on a network lookup.
    """
    if not isinstance(url, str):
        raise MeshyProtocolError(f"url must be a string; got {url!r}")
    rest = url.split("://", 1)[-1]
    return rest.split("/", 1)[0].split("?", 1)[0]


def create_url(base_url: str, endpoint: Endpoint) -> str:
    return f"{_base(base_url)}/{Endpoint(endpoint).value}"


def _task_segment(task_id: str) -> str:
    """Percent-encode the task id.

    The vendor documents the id as a K-sortable UUID with an explicit
    instruction not to assume the format, so we do not parse it — but
    "we do not parse it" is not "we paste it into a URL". Encoding it
    means an id with a slash or a question mark in it addresses the
    task it names rather than some other path.
    """
    if not isinstance(task_id, str) or not task_id.strip():
        raise MeshyProtocolError(
            f"a task id must be a non-empty string; got {task_id!r}")
    return quote(task_id.strip(), safe="")


def retrieve_url(base_url: str, endpoint: Endpoint, task_id: str) -> str:
    return (f"{_base(base_url)}/{Endpoint(endpoint).value}/"
            f"{_task_segment(task_id)}")


def stream_url(base_url: str, endpoint: Endpoint, task_id: str) -> str:
    return retrieve_url(base_url, endpoint, task_id) + "/stream"


def delete_url(base_url: str, endpoint: Endpoint, task_id: str) -> str:
    return retrieve_url(base_url, endpoint, task_id)


def list_url(base_url: str, endpoint: Endpoint, *, page_num: int = 1,
             page_size: int = 10, sort_by: str = "-created_at") -> str:
    if not isinstance(page_num, int) or isinstance(page_num, bool) or \
            page_num < 1:
        raise MeshyProtocolError(f"page_num must be an int >= 1; got "
                                 f"{page_num!r}")
    if not isinstance(page_size, int) or isinstance(page_size, bool) or \
            page_size < 1:
        raise MeshyProtocolError(f"page_size must be an int >= 1; got "
                                 f"{page_size!r}")
    query = urlencode({"page_num": page_num, "page_size": page_size,
                       "sort_by": sort_by})
    return f"{_base(base_url)}/{Endpoint(endpoint).value}?{query}"


def balance_url(base_url: str) -> str:
    return f"{_base(base_url)}/balance"


# ---------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------


def _opt_int(value: Any) -> int | None:
    """An integer, or UNKNOWN. Never a coerced approximation.

    A vendor field that is not an integer is not read as one. ``None``
    here means "the vendor did not tell us", which is the only honest
    reading and the one the contract requires for ``consumed_credits``.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _epoch_or_none(value: Any) -> int | None:
    """Milliseconds since epoch, with ``0`` translated to UNKNOWN.

    The vendor writes ``0`` into ``started_at`` / ``finished_at``
    before those moments happen. A zero epoch is 1970, not a time.
    """
    parsed = _opt_int(value)
    if parsed is None or parsed <= 0:
        return None
    return parsed


def _opt_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _wrap(value: Any) -> RedactedUrl | None:
    return RedactedUrl(value) if isinstance(value, str) and value else None


def parse_error_message(payload: Any) -> str | None:
    """The vendor's request-error body is ``{"message": "..."}``."""
    if isinstance(payload, Mapping):
        message = payload.get("message")
        if isinstance(message, str) and message:
            return message
    return None


def parse_create(payload: Any) -> str:
    """The task id from a create response.

    The documented create response is ``{"result": "<task id>"}``. The
    task object itself carries the same value under ``id``, so that key
    is accepted as a second reading of the same documented fact — but
    nothing else is. An unrecognised shape RAISES, which is what puts a
    paid submit into ``SUBMISSION_OUTCOME_UNKNOWN`` instead of letting
    it look like a clean failure that may be retried.
    """
    if not isinstance(payload, Mapping):
        raise MeshyProtocolError(
            f"a create response must be a JSON object; got "
            f"{type(payload).__name__}")
    for key in ("result", "id"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise MeshyProtocolError(
        "a create response carried no task id under 'result' or 'id'; "
        "refusing to treat this as a completed submission")


def asset_items(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Every durable artifact reference, each wrapped in a RedactedUrl."""
    model_urls_raw = payload.get("model_urls")
    model_urls: dict[str, RedactedUrl] = {}
    if isinstance(model_urls_raw, Mapping):
        for key, value in sorted(model_urls_raw.items()):
            wrapped = _wrap(value)
            if wrapped is not None:
                model_urls[str(key)] = wrapped

    thumbnail_urls_raw = payload.get("thumbnail_urls")
    thumbnail_urls: dict[str, RedactedUrl] = {}
    if isinstance(thumbnail_urls_raw, Mapping):
        for key, value in sorted(thumbnail_urls_raw.items()):
            wrapped = _wrap(value)
            if wrapped is not None:
                thumbnail_urls[str(key)] = wrapped

    texture_sets: list[dict[str, RedactedUrl]] = []
    texture_raw = payload.get("texture_urls")
    if isinstance(texture_raw, (list, tuple)):
        for entry in texture_raw:
            if not isinstance(entry, Mapping):
                continue
            wrapped_set: dict[str, RedactedUrl] = {}
            for key, value in sorted(entry.items()):
                wrapped = _wrap(value)
                if wrapped is not None:
                    wrapped_set[str(key)] = wrapped
            if wrapped_set:
                texture_sets.append(wrapped_set)

    return {
        "model_urls": model_urls,
        "texture_urls": texture_sets,
        "thumbnail_urls": thumbnail_urls,
        "thumbnail_url": _wrap(payload.get("thumbnail_url")),
        "alpha_thumbnail_url": _wrap(payload.get("alpha_thumbnail_url")),
    }


def parse_task(payload: Any) -> RemoteTaskSnapshot:
    """One task object, translated into the neutral snapshot."""
    if not isinstance(payload, Mapping):
        raise MeshyProtocolError(
            f"a task must be a JSON object; got {type(payload).__name__}")
    task_id = _opt_str(payload.get("id"))
    if task_id is None:
        raise MeshyProtocolError(
            "a task object carried no 'id'; a snapshot without a task id "
            "cannot be polled and must not be invented")
    raw_status = payload.get("status")
    if not isinstance(raw_status, str) or raw_status not in STATUS_TO_STATE:
        known = ", ".join(sorted(STATUS_TO_STATE))
        raise MeshyProtocolError(
            f"task {task_id!r} reports status {raw_status!r}, which this "
            f"provider has never been told about; known statuses are "
            f"{known}. Refusing to guess a state for a paid task")
    state = STATUS_TO_STATE[raw_status]

    error = payload.get("task_error")
    error_type = error_message = error_code = None
    if isinstance(error, Mapping):
        error_type = _opt_str(error.get("type"))
        error_message = _opt_str(error.get("message"))
        error_code = _opt_str(error.get("code"))

    queue_depth = (_opt_int(payload.get("preceding_tasks"))
                   if raw_status == "PENDING" else None)

    return RemoteTaskSnapshot(
        remote_task_id=task_id,
        state=state,
        progress=_opt_int(payload.get("progress")),
        queue_depth=queue_depth,
        created_ms=_epoch_or_none(payload.get("created_at")),
        started_ms=_epoch_or_none(payload.get("started_at")),
        finished_ms=_epoch_or_none(payload.get("finished_at")),
        expires_ms=_epoch_or_none(payload.get("expires_at")),
        consumed_credits=_opt_int(payload.get("consumed_credits")),
        error_type=error_type,
        error_message=error_message,
        error_code=error_code,
        assets=asset_items(payload),
        raw_status=raw_status,
    )


def parse_task_list(payload: Any) -> tuple[RemoteTaskSnapshot, ...]:
    """A list page. Raises on anything it cannot read in full.

    Partial success is refused on purpose: this parser exists only to
    serve reconciliation after an ambiguous paid submit, and a list we
    could only half-read is exactly as dangerous as no list at all.
    """
    if isinstance(payload, Mapping):
        for key in ("result", "data", "tasks"):
            if key in payload:
                payload = payload[key]
                break
    if not isinstance(payload, (list, tuple)):
        raise MeshyProtocolError(
            f"a task list must be a JSON array (optionally under "
            f"'result'); got {type(payload).__name__}")
    return tuple(parse_task(entry) for entry in payload)


def parse_balance(payload: Any) -> int:
    """``{"balance": <int>}``. Raises rather than reporting a guess."""
    if not isinstance(payload, Mapping) or \
            isinstance(payload.get("balance"), bool) or \
            not isinstance(payload.get("balance"), int):
        raise MeshyProtocolError(
            "the balance endpoint did not return an integer 'balance'; "
            "recording UNKNOWN rather than a number nobody sent")
    return int(payload["balance"])
