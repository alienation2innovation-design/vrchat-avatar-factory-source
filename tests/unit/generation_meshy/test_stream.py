"""SSE: progress, disconnect, error, silence — and never a task verdict."""

from __future__ import annotations

import pytest

from factory.generation.netguard import EgressRefused
from factory.generation.providers.meshy import stream as stream_mod
from factory.generation.providers.meshy.endpoints import API_BASE_URL
from factory.generation.providers.meshy.stream import (
    SseParser,
    follow_stream,
    parse_sse_text,
)
from factory.generation.providers.meshy.transport import (
    Transport,
    TransportConfig,
)
from factory.generation.remote_contract import RemoteState, Secret

from .conftest import FAKE_KEY, fixture_text
from .mockserver import MockResponse

STREAM_PATH = ("/openapi/v1/multi-image-to-3d/"
               "0193f2c4-51a7-7b3e-9d20-6c1a4f8e0001/stream")


def _stream_url(base_url: str) -> str:
    return base_url + ("/multi-image-to-3d/"
                       "0193f2c4-51a7-7b3e-9d20-6c1a4f8e0001/stream")


def _chunked(text: str, *, size: int = 64, pause: float = 0.0):
    raw = text.encode("utf-8")
    return tuple((raw[i:i + size], pause if i else 0.0)
                 for i in range(0, len(raw), size))


# ---------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------


def test_the_parser_reads_the_recorded_progress_stream():
    events = parse_sse_text(fixture_text("stream_progress.sse"))
    assert [e.event for e in events] == ["message"] * 4
    assert [e.json()["status"] for e in events] == [
        "PENDING", "IN_PROGRESS", "IN_PROGRESS", "SUCCEEDED"]


def test_comment_lines_are_keepalives_not_events():
    assert parse_sse_text(": keepalive\n\n") == []


@pytest.mark.parametrize("separator", ["\n", "\r\n", "\r"])
def test_all_three_sse_line_separators_are_understood(separator):
    body = separator.join(["event: message", "data: {\"a\": 1}", "", ""])
    events = parse_sse_text(body)
    assert len(events) == 1
    assert events[0].json() == {"a": 1}


def test_multiple_data_lines_join_with_a_newline():
    events = parse_sse_text("data: one\ndata: two\n\n")
    assert events[0].data == "one\ntwo"


def test_a_final_event_without_its_blank_line_is_still_flushed():
    parser = SseParser()
    assert parser.feed("event: message\ndata: {\"a\": 1}\n") == []
    flushed = parser.close()
    assert len(flushed) == 1
    assert flushed[0].json() == {"a": 1}


def test_an_event_arriving_in_pieces_is_reassembled():
    parser = SseParser()
    out = []
    for piece in ["eve", "nt: mes", "sage\nda", "ta: {\"a\"", ": 1}\n\n"]:
        out.extend(parser.feed(piece))
    assert len(out) == 1
    assert out[0].json() == {"a": 1}


# ---------------------------------------------------------------------
# Over the wire
# ---------------------------------------------------------------------


def test_sse_progress_reaches_a_terminal_snapshot(api, transport):
    api.on("GET", STREAM_PATH, MockResponse(
        content_type="text/event-stream",
        chunks=_chunked(fixture_text("stream_progress.sse"))))
    seen = []
    snapshot, outcome = follow_stream(
        transport, _stream_url(api.base_url), on_update=seen.append,
        silence_timeout=2.0)
    assert snapshot is not None
    assert snapshot.state is RemoteState.SUCCEEDED_REMOTE
    assert snapshot.consumed_credits == 30
    assert outcome.terminal is True
    assert outcome.ended_because == stream_mod.END_TERMINAL_EVENT
    assert [s.progress for s in seen] == [0, 25, 75, 100]
    assert outcome.progress_states[-1] == "SUCCEEDED_REMOTE"


def test_an_sse_disconnect_is_not_a_task_failure(api, transport):
    """EOF mid-stream means POLL, not FAILED."""
    api.on("GET", STREAM_PATH, MockResponse(
        content_type="text/event-stream",
        chunks=_chunked(fixture_text("stream_disconnect.sse"))))
    snapshot, outcome = follow_stream(transport, _stream_url(api.base_url),
                                      silence_timeout=2.0)
    assert snapshot is None
    assert outcome.terminal is False
    assert outcome.ended_because == stream_mod.END_EOF
    assert outcome.events_seen == 2
    assert "never a task failure" in outcome.to_dict()["means"]


def test_a_vendor_error_event_is_not_a_task_failure(api, transport):
    api.on("GET", STREAM_PATH, MockResponse(
        content_type="text/event-stream",
        chunks=_chunked(fixture_text("stream_error.sse"))))
    snapshot, outcome = follow_stream(transport, _stream_url(api.base_url),
                                      silence_timeout=2.0)
    assert snapshot is None
    assert outcome.ended_because == stream_mod.END_STREAM_ERROR
    assert "polling to learn" in outcome.detail


def test_silence_hands_off_to_polling(api, transport):
    """The timeout measures quiet ON THE WIRE, not elapsed time."""
    text = fixture_text("stream_disconnect.sse")
    head = text.encode("utf-8")
    api.on("GET", STREAM_PATH, MockResponse(
        content_type="text/event-stream",
        chunks=((head, 0.0), (b": late\n\n", 3.0))))
    snapshot, outcome = follow_stream(transport, _stream_url(api.base_url),
                                      silence_timeout=0.4)
    assert snapshot is None
    assert outcome.ended_because == stream_mod.END_SILENCE_TIMEOUT
    assert outcome.events_seen == 2


def test_an_unreadable_stream_event_hands_off_rather_than_raising(api,
                                                                 transport):
    api.on("GET", STREAM_PATH, MockResponse(
        content_type="text/event-stream",
        chunks=((b"event: message\ndata: {not json}\n\n", 0.0),)))
    snapshot, outcome = follow_stream(transport, _stream_url(api.base_url),
                                      silence_timeout=1.0)
    assert snapshot is None
    assert outcome.ended_because == stream_mod.END_STREAM_ERROR


def test_a_dead_connection_hands_off_rather_than_raising(transport):
    snapshot, outcome = follow_stream(
        transport, "http://127.0.0.1:1/openapi/v1/x/stream",
        silence_timeout=0.5)
    assert snapshot is None
    assert outcome.ended_because == stream_mod.END_TRANSPORT_ERROR


def test_an_egress_refusal_is_never_swallowed_into_go_and_poll():
    """A refusal to call is not a stream that ended."""
    live = Transport(config=TransportConfig(base_url=API_BASE_URL),
                     api_key=Secret(FAKE_KEY))
    with pytest.raises(EgressRefused):
        follow_stream(live, API_BASE_URL + "/multi-image-to-3d/x/stream",
                      silence_timeout=1.0)


def test_a_stream_that_never_ends_is_abandoned_not_followed_forever():
    """Bounded by construction, so a lane cannot hang on a chatty task."""
    assert stream_mod.MAX_STREAM_EVENTS == 10_000
