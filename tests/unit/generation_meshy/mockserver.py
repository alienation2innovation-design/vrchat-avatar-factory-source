"""A loopback mock of the vendor's API. The whole lane is proved on it.

``127.0.0.1`` is exempt from every one of ``netguard``'s three
refusals, and from the root conftest's socket block, precisely so that
a lane can prove its HTTP behaviour without a live call. This module is
what makes that true rather than aspirational.

It can do the four things a plain recorded fixture cannot:

  * **lie about ``Content-Length``** and then close the socket, which
    is the only honest way to reach ``SUBMISSION_OUTCOME_UNKNOWN`` on a
    paid submit;
  * **go quiet** mid-stream, which is what a silence timeout measures;
  * **echo the ``Authorization`` header back in the error body**, which
    is how the redaction discipline is tested against something
    hostile rather than against itself;
  * **record every request**, so "the retry sent one POST" is an
    assertion about what left this process, not about what we intended.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Mapping

#: The reply body substitutes this token for the request's
#: ``Authorization`` header value. A server that echoes a credential is
#: not hypothetical, and the redactor has to survive one.
ECHO_AUTH = "<<ECHO_AUTHORIZATION>>"


@dataclass
class MockResponse:
    """One scripted reply."""

    status: int = 200
    body: Any = b""
    headers: Mapping[str, str] = field(default_factory=dict)
    content_type: str = "application/json"
    #: When set, the ``Content-Length`` header PROMISES this many bytes
    #: and the server writes fewer, then closes. That is a truncated
    #: response, and on a submit it must reach
    #: ``SUBMISSION_OUTCOME_UNKNOWN``.
    declared_length: int | None = None
    #: ``(bytes, pause_before_writing_seconds)`` pairs, for streams.
    chunks: tuple[tuple[bytes, float], ...] | None = None
    #: Seconds to wait before replying at all.
    delay: float = 0.0

    def encoded(self, auth_header: str | None) -> bytes:
        raw = self.body
        if isinstance(raw, (dict, list)):
            raw = json.dumps(raw)
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if ECHO_AUTH.encode("utf-8") in raw:
            raw = raw.replace(ECHO_AUTH.encode("utf-8"),
                              (auth_header or "").encode("utf-8"))
        return raw


@dataclass
class RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body.decode("utf-8"))


class MockApi:
    """A scripted, recording HTTP server on loopback."""

    def __init__(self) -> None:
        self._routes: dict[tuple[str, str], list[MockResponse]] = {}
        self._default: MockResponse | None = None
        self.requests: list[RecordedRequest] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # -- scripting ----------------------------------------------------

    def on(self, method: str, path: str, *responses: MockResponse) -> "MockApi":
        """Queue replies for ``method path``. The last one repeats."""
        self._routes.setdefault((method.upper(), path), []).extend(responses)
        return self

    def default(self, response: MockResponse) -> "MockApi":
        self._default = response
        return self

    def take(self, method: str, path: str) -> MockResponse | None:
        with self._lock:
            queue = self._routes.get((method.upper(), path))
            if not queue:
                return self._default
            return queue.pop(0) if len(queue) > 1 else queue[0]

    def record(self, request: RecordedRequest) -> None:
        with self._lock:
            self.requests.append(request)

    def count(self, method: str, path: str) -> int:
        return sum(1 for r in self.requests
                   if r.method == method.upper() and r.path.split("?")[0] == path)

    # -- lifecycle ----------------------------------------------------

    def start(self) -> str:
        handler = _make_handler(self)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        # A short poll interval, because the DEFAULT 0.5s is paid back on
        # every single `shutdown()` — roughly seventy times in this lane,
        # which is thirty-five seconds of a sibling wave's wall clock.
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.02},
            daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/openapi/v1"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "MockApi":
        self.base_url = self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop()


def _make_handler(api: MockApi) -> Callable[..., BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:      # keep pytest quiet
            pass

        def _handle(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else b""
            path = self.path.split("?", 1)[0]
            api.record(RecordedRequest(
                method=self.command, path=self.path,
                headers={k: v for k, v in self.headers.items()}, body=body))

            reply = api.take(self.command, path)
            if reply is None:
                self.send_response(404)
                payload = json.dumps({"message": f"no route for "
                                                 f"{self.command} {path}"}
                                     ).encode("utf-8")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if reply.delay:
                time.sleep(reply.delay)

            auth = self.headers.get("Authorization")

            if reply.chunks is not None:
                self.send_response(reply.status)
                self.send_header("Content-Type", reply.content_type)
                for key, value in reply.headers.items():
                    self.send_header(key, value)
                self.end_headers()
                try:
                    for chunk, pause in reply.chunks:
                        if pause:
                            time.sleep(pause)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                self.close_connection = True
                return

            payload = reply.encoded(auth)
            declared = (reply.declared_length if reply.declared_length
                        is not None else len(payload))
            self.send_response(reply.status)
            self.send_header("Content-Type", reply.content_type)
            self.send_header("Content-Length", str(declared))
            for key, value in reply.headers.items():
                self.send_header(key, value)
            self.end_headers()
            try:
                self.wfile.write(payload)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            if declared != len(payload):
                # Promised more than we sent. Close so the client sees a
                # truncated body rather than waiting for the rest.
                self.close_connection = True

        do_GET = _handle
        do_POST = _handle
        do_DELETE = _handle

    return Handler
