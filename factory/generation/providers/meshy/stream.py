"""Server-sent events — primary while a task runs, never authoritative.

SSE is a convenience: it tells us sooner. Polling tells us the same
thing, for free, and always works. So this module is built around one
rule:

    **A STREAM FAILURE IS NEVER A TASK FAILURE.**

An error event, an EOF, a reset connection, a body we cannot parse,
``silence_timeout`` seconds of quiet — every one of them ends the
stream and returns ``None``, which means *go and poll*. None of them
touches the submit path, marks a slot failed, or is worth a single
credit. The only thing this module may assert is a TERMINAL snapshot it
actually received and parsed.

WHAT "SILENCE" MEANS
--------------------
The silence timeout is implemented as the socket timeout on the
streaming connection, so it measures quiet on the wire rather than
elapsed wall time. A task that is genuinely slow but sending keepalives
is not silent; a connection that a middlebox dropped without an RST
looks silent within one timeout instead of hanging until the process
dies. That is exactly the distinction we want and it is why the number
is not a deadline.

PARSING
-------
The parser is a fed buffer rather than a line loop over a socket, so
the same code path reads the wire and reads a recorded ``.sse``
fixture. All three SSE line separators (``\\n``, ``\\r\\n``, ``\\r``)
are normalised, comment lines (``:``) are ignored, and multiple
``data:`` lines in one event are joined with a newline as the spec
requires.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from factory.generation.netguard import EgressRefused
from factory.generation.remote_contract import RemoteState, RemoteTaskSnapshot

from .endpoints import MeshyProtocolError, parse_task
from .secret import MissingApiKey

#: How the stream ended. Recorded so "we polled" is explained rather
#: than looking like a design that never streams.
END_TERMINAL_EVENT = "terminal_event"
END_EOF = "eof"
END_SILENCE_TIMEOUT = "silence_timeout"
END_STREAM_ERROR = "stream_error"
END_TRANSPORT_ERROR = "transport_error"
END_EVENT_LIMIT = "event_limit"

#: A stream that never stops is a hung lane. Generous, and finite.
MAX_STREAM_EVENTS = 10_000

__all__ = [
    "SseEvent", "SseParser", "StreamOutcome", "parse_sse_text",
    "follow_stream", "MAX_STREAM_EVENTS",
    "END_TERMINAL_EVENT", "END_EOF", "END_SILENCE_TIMEOUT",
    "END_STREAM_ERROR", "END_TRANSPORT_ERROR", "END_EVENT_LIMIT",
]


@dataclass(frozen=True)
class SseEvent:
    """One dispatched event. ``data`` is text; parsing may still fail."""

    event: str
    data: str

    def json(self) -> Any:
        """The data as JSON, or ``MeshyProtocolError``."""
        try:
            return json.loads(self.data)
        except (json.JSONDecodeError, TypeError) as exc:
            raise MeshyProtocolError(
                f"stream event {self.event!r} carried data that is not "
                f"JSON: {exc}") from None


class SseParser:
    """Incremental SSE parser. Feed it bytes, take events out."""

    def __init__(self) -> None:
        self._buffer = ""
        self._event = "message"
        self._data: list[str] = []

    def feed(self, chunk: bytes | str) -> list[SseEvent]:
        text = chunk.decode("utf-8", errors="replace") \
            if isinstance(chunk, bytes) else str(chunk)
        self._buffer += text.replace("\r\n", "\n").replace("\r", "\n")
        events: list[SseEvent] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            event = self._line(line)
            if event is not None:
                events.append(event)
        return events

    def close(self) -> list[SseEvent]:
        """Flush a final event that arrived without its blank line."""
        events: list[SseEvent] = []
        if self._buffer:
            trailing, self._buffer = self._buffer, ""
            event = self._line(trailing)
            if event is not None:
                events.append(event)
        if self._data:
            events.append(SseEvent(self._event, "\n".join(self._data)))
            self._data = []
            self._event = "message"
        return events

    def _line(self, line: str) -> SseEvent | None:
        if line == "":
            if not self._data:
                # A blank line with nothing buffered is a keepalive, not
                # an event. It still counts as traffic, so it resets the
                # silence timeout at the socket layer.
                self._event = "message"
                return None
            event = SseEvent(self._event, "\n".join(self._data))
            self._event = "message"
            self._data = []
            return event
        if line.startswith(":"):
            return None                     # comment / keepalive
        name, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if name == "event":
            self._event = value or "message"
        elif name == "data":
            self._data.append(value)
        # `id` and `retry` are ignored: this client never reconnects
        # with Last-Event-ID, it polls, which is free and authoritative.
        return None


def parse_sse_text(text: str | bytes) -> list[SseEvent]:
    """Every event in a complete stream body. For fixtures and tests."""
    parser = SseParser()
    events = parser.feed(text)
    events.extend(parser.close())
    return events


@dataclass(frozen=True)
class StreamOutcome:
    """Why the stream stopped, and what it produced. Never a verdict."""

    events_seen: int
    ended_because: str
    terminal: bool
    detail: str | None = None
    #: Every non-terminal state the stream reported, in order.
    progress_states: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "events_seen": int(self.events_seen),
            "ended_because": self.ended_because,
            "terminal_snapshot_received": bool(self.terminal),
            "detail": self.detail,
            "progress_states": list(self.progress_states),
            "means": ("a terminal snapshot arrived on the stream"
                      if self.terminal else
                      "hand off to polling; a stream failure is never a "
                      "task failure"),
        }


#: The vendor states that end a stream. ``SUCCEEDED_REMOTE`` is here and
#: ``VAULTED`` is not: the stream can tell us the vendor is finished, and
#: can never tell us we hold the mesh.
_TERMINAL_REMOTE = frozenset({
    RemoteState.SUCCEEDED_REMOTE,
    RemoteState.FAILED_REMOTE,
    RemoteState.CANCELLED_REMOTE,
})


def _chunks(response, size: int = 4096) -> Iterator[bytes]:
    reader = getattr(response, "read1", None)
    while True:
        chunk = reader(size) if reader is not None else response.read(size)
        if not chunk:
            return
        yield chunk


def follow_stream(transport, url: str, *,
                  on_update: Callable[[RemoteTaskSnapshot], None] | None = None,
                  silence_timeout: float
                  ) -> tuple[RemoteTaskSnapshot | None, StreamOutcome]:
    """Follow one task's stream. Returns a TERMINAL snapshot, or ``None``.

    ``None`` always means the same thing: *poll*. It is returned for an
    EOF, a silence timeout, a vendor error event, a body we could not
    parse, and any transport failure at all.

    Two exceptions are deliberately NOT swallowed:
    :class:`~factory.generation.netguard.EgressRefused` and
    :class:`~.secret.MissingApiKey`. Those are not stream failures —
    they are this system refusing to make a call — and turning them
    into "just poll instead" would hide the refusal behind a retry.
    """
    parser = SseParser()
    seen = 0
    states: list[str] = []
    response = None

    try:
        response = transport.open_stream(url, silence_timeout=silence_timeout)
    except (EgressRefused, MissingApiKey):
        raise
    except Exception as exc:                     # noqa: BLE001 - see docstring
        return None, StreamOutcome(
            0, END_TRANSPORT_ERROR, False,
            detail=f"{type(exc).__name__}: {exc}")

    try:
        for chunk in _chunks(response):
            for event in parser.feed(chunk):
                seen += 1
                if seen > MAX_STREAM_EVENTS:
                    return None, StreamOutcome(
                        seen, END_EVENT_LIMIT, False,
                        detail=f"more than {MAX_STREAM_EVENTS} events; "
                               f"handing off to polling rather than "
                               f"following a stream that will not end",
                        progress_states=tuple(states))
                if event.event == "error":
                    return None, StreamOutcome(
                        seen, END_STREAM_ERROR, False,
                        detail="the vendor sent an error event; polling to "
                               "learn the task's real state",
                        progress_states=tuple(states))
                try:
                    snapshot = parse_task(event.json())
                except MeshyProtocolError as exc:
                    return None, StreamOutcome(
                        seen, END_STREAM_ERROR, False,
                        detail=f"unreadable stream event: {exc}",
                        progress_states=tuple(states))
                states.append(snapshot.state.value)
                if on_update is not None:
                    on_update(snapshot)
                if snapshot.state in _TERMINAL_REMOTE:
                    return snapshot, StreamOutcome(
                        seen, END_TERMINAL_EVENT, True,
                        progress_states=tuple(states))
        for event in parser.close():
            seen += 1
            try:
                snapshot = parse_task(event.json())
            except MeshyProtocolError:
                break
            states.append(snapshot.state.value)
            if on_update is not None:
                on_update(snapshot)
            if snapshot.state in _TERMINAL_REMOTE:
                return snapshot, StreamOutcome(
                    seen, END_TERMINAL_EVENT, True,
                    progress_states=tuple(states))
    except (EgressRefused, MissingApiKey):
        raise
    except Exception as exc:                     # noqa: BLE001 - see docstring
        name = type(exc).__name__
        silent = isinstance(exc, TimeoutError) or name in (
            "timeout", "TimeoutError", "ReadTimeoutError")
        return None, StreamOutcome(
            seen, END_SILENCE_TIMEOUT if silent else END_TRANSPORT_ERROR,
            False, detail=f"{name}: {exc}", progress_states=tuple(states))
    finally:
        try:
            if response is not None:
                response.close()
        except Exception:                        # noqa: BLE001
            pass

    return None, StreamOutcome(seen, END_EOF, False,
                               progress_states=tuple(states))
