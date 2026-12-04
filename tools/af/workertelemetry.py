"""What a dead worker actually died OF.

WHY THIS EXISTS. `wave.py` records the OS process exit code and nothing else,
so a provider outage and a genuine worker defect both arrive as `exit 1`. The
scheduler therefore could not tell "the service is saturated, wait" from "this
lane is broken, stop trying" — and the Lead papered over that by opening the
stream-json by hand, repeatedly, throughout one outage. This is that parsing,
written down once.

THE FIELD THAT DECIDES THE DECISION is `useful_work_before_error`. Two failures
that both report `529` are not the same event:

  * died at turn 1  -> the spawn never got started; a retry costs nothing and
    loses nothing.
  * died at turn 29 after eight minutes -> real work happened and may be
    partially on disk. Relaunching blind can discard it or duplicate it, so the
    Lead looks at the worktree first.

Both backends are read here because both are sanctioned and they fail in
different vocabularies:

  Claude  ->  a `{"type":"result", ...}` record carrying `api_error_status`,
              `is_error`, `num_turns`, `duration_ms`, `permission_denials`.
  Cursor  ->  `{"type":"retry"|"connection", ...}` progress records, with the
              real cause on stderr as `RetriableError: [unavailable]`.

A missing record is not an error and must not be reported as one: a worker
killed by the OS, or still running, simply has no result line yet.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = ["WorkerTelemetry", "read_worker_telemetry"]

#: Cursor's stderr wording for a transient service refusal.
_CURSOR_UNAVAILABLE_MARKERS = ("retriableerror", "[unavailable]")


@dataclass(frozen=True)
class WorkerTelemetry:
    """One worker's own account of how it ended. Facts only, no verdict.

    Classification lives in `providerhealth`; this type deliberately does not
    decide anything, so the same reading can be re-judged if the policy changes.
    """

    #: The provider's HTTP-ish status when it reported one (429/500/529/...).
    provider_status: int | None = None
    is_error: bool | None = None
    num_turns: int | None = None
    duration_ms: int | None = None
    #: Empty list means the worker was never asked to approve anything. That is
    #: evidence about permissions, not about the provider, and it is kept
    #: separate for exactly that reason.
    permission_denials: list[Any] = field(default_factory=list)
    #: The provider's own message, verbatim and untrimmed of meaning.
    message: str | None = None
    #: Cursor-side transient refusal, which carries no numeric status.
    cursor_unavailable: bool = False
    #: How many times the backend's own client retried internally before
    #: giving up. Cursor reports this; ignoring it under-counts an outage.
    internal_retries: int = 0
    #: True when the worker got far enough to have plausibly written something.
    useful_work_before_error: bool = False
    #: False when there is no result record at all — still running, or killed.
    record_found: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _iter_json_lines(path: Path):
    """Yield each JSON object in a stream-json log, skipping anything else.

    Never raises on a malformed or partially-written line: a log being appended
    to while it is read is normal, and a truncated tail is not a failure.
    """
    try:
        handle = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return
    with handle:
        for line in handle:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                yield json.loads(line)
            except (ValueError, TypeError):
                continue


def read_worker_telemetry(stdout_log: str | Path,
                          stderr_log: str | Path | None = None,
                          *, useful_turn_threshold: int = 2
                          ) -> WorkerTelemetry:
    """Read one lane's logs into a `WorkerTelemetry`.

    `useful_turn_threshold` is the turn count above which a failure is treated
    as "work may exist". It is a parameter rather than a constant because the
    right value is a judgement about this fleet, and a caller with better
    information should be able to say so.
    """
    stdout_log = Path(stdout_log)
    last_result: dict[str, Any] | None = None
    internal_retries = 0

    for doc in _iter_json_lines(stdout_log):
        kind = doc.get("type")
        if kind == "retry":
            internal_retries += 1
        # `is_error` / `api_error_status` can appear on the terminal record
        # under either a "result" type or an error-shaped one, so match on the
        # fields rather than trusting the type tag.
        if kind == "result" or "api_error_status" in doc or doc.get("is_error"):
            last_result = doc

    cursor_unavailable = False
    if stderr_log is not None:
        try:
            err = Path(stderr_log).read_text(encoding="utf-8",
                                             errors="replace").lower()
        except OSError:
            err = ""
        cursor_unavailable = any(m in err for m in
                                 _CURSOR_UNAVAILABLE_MARKERS)

    if last_result is None:
        # No verdict from the worker. Say so plainly instead of inventing one.
        return WorkerTelemetry(cursor_unavailable=cursor_unavailable,
                               internal_retries=internal_retries,
                               record_found=False)

    turns = last_result.get("num_turns")
    status = last_result.get("api_error_status")
    return WorkerTelemetry(
        provider_status=int(status) if isinstance(status, int) else None,
        is_error=bool(last_result.get("is_error"))
        if "is_error" in last_result else None,
        num_turns=int(turns) if isinstance(turns, int) else None,
        duration_ms=last_result.get("duration_ms"),
        permission_denials=list(last_result.get("permission_denials") or []),
        message=last_result.get("result"),
        cursor_unavailable=cursor_unavailable,
        internal_retries=internal_retries,
        useful_work_before_error=isinstance(turns, int)
        and turns >= useful_turn_threshold,
        record_found=True,
    )
