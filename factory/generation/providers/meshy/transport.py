"""The HTTP client — stdlib only, and ONE place that opens a socket.

NO NEW DEPENDENCY
-----------------
``urllib.request`` and ``http.client``, nothing else. This repository
ships ``jsonschema`` and pins Blender and its QA dependencies exactly;
adding an HTTP library to it is a cost nobody asked for, and every
behaviour that matters here is provable against a loopback
``http.server``.

THE CHOKE POINT
---------------
:meth:`Transport._open` is the only function in this package that opens
a network connection, and it calls
``netguard.assert_egress_allowed(host, allowed_hosts=(API_HOST,))``
on the line before it. One thing for an audit to read. Two consequences
that are easy to get wrong are handled there rather than left to the
default opener:

  * **redirects are refused.** A 302 to another host, followed
    automatically, would reach a host the guard never saw. The guard
    checks the URL we chose; nothing may quietly change it afterwards.
  * **proxies are disabled.** ``urllib``'s default opener reads
    ``HTTP_PROXY`` from the environment. A proxy is, by construction, a
    different host than the one we declared — and on a paid API it is a
    different host holding our ``Authorization`` header.

WHAT THIS MODULE WILL NOT DO
----------------------------
**It never retries a submit.** Not on a 5xx, not on a timeout, not on a
truncated body. A submit returns its :class:`~.errors.ErrorReading` and
the ledger decides. A transport that retried a paid POST would be
indistinguishable from one that paid twice.

Free phases — preflight, retrieve, list, stream, download — are
retried, because every one of them is idempotent and costs nothing.
Backoff is exponential with FULL jitter (``uniform(0, ceiling)``, not
``ceiling``): the vendor documents no ``Retry-After``, and several
lanes polling in lockstep is how a rate limit becomes permanent.

REDACTION
---------
Every piece of text that leaves this module — vendor messages, response
headers, exception strings — passes through the redactor built beside
the ``Authorization`` header (see ``secret.py``). A vendor that echoed
our key into an error body cannot make us record it.
"""

from __future__ import annotations

import http.client
import json
import random
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping

from factory.generation.netguard import EgressRefused, assert_egress_allowed, is_loopback
from factory.generation.remote_contract import (
    Disposition,
    RequestPhase,
    Secret,
)

from .endpoints import API_BASE_URL, API_HOST, MeshyProtocolError, host_of
from .errors import ErrorReading, RateLimitKind, read_error
from .secret import authorization_header, load_api_key

#: A response larger than this is refused rather than buffered. The
#: largest thing this client ever reads is a task JSON; asset bytes are
#: another lane's download path.
MAX_RESPONSE_BYTES = 8 * 1024 * 1024

USER_AGENT = "vrchat-avatar-factory/af-c1 (+stdlib urllib)"

__all__ = [
    "MAX_RESPONSE_BYTES", "USER_AGENT",
    "TransportConfig", "HttpOutcome", "Transport", "backoff_delay",
]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect, at every status.

    Returning ``None`` from ``redirect_request`` makes ``urllib`` stop
    and surface the 3xx as an ``HTTPError``, which this transport then
    reads as an ordinary definitive response.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


#: Built once. ``ProxyHandler({})`` overrides the environment's proxy
#: settings with "no proxies", so ``HTTP_PROXY`` cannot re-point a paid
#: request at a host the guard never checked.
_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirect,
)


#: Lifted to `factory.backoff` so the worker scheduler can share ONE jitter
#: implementation instead of growing a second one that drifts. Re-exported here
#: because this module's public surface and its tests both name it.
from factory.backoff import backoff_delay  # noqa: E402,F401  (re-export)


@dataclass(frozen=True)
class TransportConfig:
    """Timeouts, retries and backoff — all injectable, none guessed."""

    base_url: str = API_BASE_URL
    #: One socket timeout covers connect and each read. Generous for a
    #: submit, whose body carries several megabytes of data URIs.
    timeout_seconds: float = 30.0
    submit_timeout_seconds: float = 120.0
    #: Attempts for FREE phases only. A submit is attempted once, ever.
    max_attempts: int = 4
    backoff_base_seconds: float = 0.5
    backoff_cap_seconds: float = 8.0
    #: The SSE silence timeout: this much quiet hands off to polling.
    stream_silence_seconds: float = 30.0

    def check(self) -> list[str]:
        errors: list[str] = []
        if not isinstance(self.base_url, str) or not self.base_url.strip():
            errors.append("transport.base_url: required non-empty string")
        for name in ("timeout_seconds", "submit_timeout_seconds",
                     "backoff_base_seconds", "backoff_cap_seconds",
                     "stream_silence_seconds"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) \
                    or value <= 0:
                errors.append(f"transport.{name}: must be a positive number; "
                              f"got {value!r}")
        if not isinstance(self.max_attempts, int) or \
                isinstance(self.max_attempts, bool) or self.max_attempts < 1:
            errors.append(f"transport.max_attempts: must be an int >= 1; got "
                          f"{self.max_attempts!r}")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_url_host": host_of(self.base_url),
            "timeout_seconds": float(self.timeout_seconds),
            "submit_timeout_seconds": float(self.submit_timeout_seconds),
            "max_attempts_free_phases": int(self.max_attempts),
            "max_attempts_submit": 1,
            "backoff": "exponential with full jitter",
            "backoff_base_seconds": float(self.backoff_base_seconds),
            "backoff_cap_seconds": float(self.backoff_cap_seconds),
            "stream_silence_seconds": float(self.stream_silence_seconds),
        }


@dataclass(frozen=True)
class HttpOutcome:
    """One completed exchange, already read for what it means.

    ``url`` is deliberately absent: only the host and the path are
    kept. Query strings on this API carry paging, but the habit of
    recording whole URLs is how a signed asset URL ends up in a file
    that outlives it.
    """

    phase: RequestPhase
    method: str
    host: str
    path: str
    status: int | None
    complete: bool
    payload: Any | None
    reading: ErrorReading
    attempts: int
    elapsed_seconds: float
    headers: Mapping[str, str] = field(default_factory=dict)
    body_bytes: int = 0
    parse_error: str | None = None
    transport_error: str | None = None

    @property
    def ok(self) -> bool:
        return (self.status is not None and 200 <= self.status < 300
                and self.complete)

    @property
    def disposition(self) -> Disposition:
        return self.reading.disposition

    @property
    def queue_full(self) -> bool:
        return self.reading.queue_full

    @property
    def rate_limit(self) -> RateLimitKind:
        return self.reading.rate_limit

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase.value,
            "method": self.method,
            "host": self.host,
            "path": self.path,
            "status": self.status,
            "ok": self.ok,
            "complete": self.complete,
            "attempts": self.attempts,
            "elapsed_seconds": round(float(self.elapsed_seconds), 6),
            "body_bytes": int(self.body_bytes),
            "parse_error": self.parse_error,
            "transport_error": self.transport_error,
            "reading": self.reading.to_dict(),
        }


class Transport:
    """The provider's HTTP client. One instance per provider.

    The API key is loaded lazily on first use and cached as a
    :class:`Secret`. Nothing on this object is the plaintext key, so an
    accidental ``repr(transport)`` shows a Secret's mask.
    """

    def __init__(self, *, config: TransportConfig | None = None,
                 env: Mapping[str, str] | None = None,
                 sleep: Callable[[float], None] | None = None,
                 clock: Callable[[], float] | None = None,
                 rng: random.Random | None = None,
                 api_key: Secret | None = None) -> None:
        self.config = config or TransportConfig()
        errors = self.config.check()
        if errors:
            raise MeshyProtocolError("; ".join(errors))
        self._env = env
        self._sleep = sleep if sleep is not None else time.sleep
        self._clock = clock if clock is not None else time.monotonic
        self._rng = rng if rng is not None else random.Random()
        self._api_key = api_key
        #: Every exchange this transport performed, for the record.
        self.log: list[dict[str, Any]] = []

    # -- key ----------------------------------------------------------

    def api_key(self) -> Secret:
        """The key, loaded once. Raises ``MissingApiKey`` if unusable."""
        if self._api_key is None:
            self._api_key = load_api_key(self._env)
        return self._api_key

    # -- THE choke point ----------------------------------------------

    def _open(self, request: urllib.request.Request, timeout: float):
        """THE ONLY function in this package that opens a socket.

        The guard runs on the line before the connection, against the
        host of the URL we are about to use — not a host resolved
        earlier, and not one a redirect chose for us.
        """
        host = host_of(request.full_url)
        assert_egress_allowed(host, allowed_hosts=(API_HOST,))
        return _OPENER.open(request, timeout=timeout)

    # -- requests -----------------------------------------------------

    def _build(self, method: str, url: str, body: bytes | None,
               accept: str) -> tuple[urllib.request.Request,
                                     Callable[[str], str]]:
        header, redact = authorization_header(self.api_key())
        headers = {
            "Authorization": header,
            "Accept": accept,
            "User-Agent": USER_AGENT,
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(url, data=body, headers=headers,
                                         method=method.upper())
        return request, redact

    def _read_body(self, response) -> tuple[bytes, bool, str | None]:
        """Read at most :data:`MAX_RESPONSE_BYTES`. Truncation is loud."""
        try:
            body = response.read(MAX_RESPONSE_BYTES + 1)
        except http.client.IncompleteRead as exc:
            return exc.partial, False, (
                f"the response body ended early after "
                f"{len(exc.partial)} bytes")
        except (socket.timeout, TimeoutError) as exc:
            return b"", False, f"timed out reading the response body: {exc}"
        except OSError as exc:
            return b"", False, f"the connection failed mid-body: {exc}"
        if len(body) > MAX_RESPONSE_BYTES:
            return body[:MAX_RESPONSE_BYTES], False, (
                f"the response exceeded {MAX_RESPONSE_BYTES} bytes and was "
                f"refused rather than buffered")
        return body, True, None

    def _once(self, *, method: str, url: str, phase: RequestPhase,
              body: bytes | None, accept: str, timeout: float,
              expect_json: bool) -> HttpOutcome:
        started = self._clock()
        request, redact = self._build(method, url, body, accept)
        host = host_of(url)
        path = urllib.parse.urlsplit(url).path or "/"

        status: int | None = None
        raw_headers: dict[str, str] = {}
        payload: Any = None
        parse_error: str | None = None
        transport_error: str | None = None
        read_ok = False
        body_bytes = b""

        try:
            response = self._open(request, timeout)
        except urllib.error.HTTPError as exc:
            # A complete HTTP response that happens to be an error.
            status = int(exc.code)
            raw_headers = {str(k): str(v)
                           for k, v in (exc.headers or {}).items()}
            body_bytes, read_ok, parse_error = self._read_body(exc)
            exc.close()
        except (urllib.error.URLError, socket.timeout, TimeoutError,
                http.client.HTTPException, OSError) as exc:
            transport_error = redact(f"{type(exc).__name__}: {exc}")
        else:
            with response:
                status = int(getattr(response, "status", 0) or 0) or None
                raw_headers = {str(k): str(v)
                               for k, v in (response.headers or {}).items()}
                body_bytes, read_ok, parse_error = self._read_body(response)

        if read_ok and expect_json and body_bytes:
            try:
                payload = json.loads(body_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                parse_error = f"the response body is not valid JSON: {exc}"
        elif read_ok and expect_json and not body_bytes:
            parse_error = "the response body was empty where JSON was expected"

        complete = bool(read_ok and status is not None and parse_error is None)

        vendor_message = None
        if isinstance(payload, Mapping):
            message = payload.get("message")
            if isinstance(message, str) and message:
                vendor_message = redact(message)

        headers = {k: redact(v) for k, v in raw_headers.items()}
        reading = read_error(status=status, phase=phase,
                             response_complete=complete,
                             vendor_message=vendor_message,
                             headers=headers)

        return HttpOutcome(
            phase=phase, method=method.upper(), host=host, path=path,
            status=status, complete=complete, payload=payload,
            reading=reading, attempts=1,
            elapsed_seconds=self._clock() - started,
            headers=headers, body_bytes=len(body_bytes),
            parse_error=(redact(parse_error)
                         if parse_error is not None else None),
            transport_error=transport_error,
        )

    def perform(self, *, method: str, url: str, phase: RequestPhase,
                payload: Any = None, accept: str = "application/json",
                expect_json: bool = True,
                timeout: float | None = None) -> HttpOutcome:
        """Make one API call, retrying only where retrying is free.

        A ``phase=SUBMIT`` call is attempted **exactly once**. Every
        other phase is idempotent and costs nothing, so a retryable
        outcome is retried with backoff up to ``max_attempts``.
        """
        body = None
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8")

        is_submit = phase is RequestPhase.SUBMIT
        if is_submit and not is_loopback(host_of(url)):
            from factory.generation import spendgate
            try:
                spendgate.consume_paid_authorisation(host_of(url))        # a live POST needs one unspent PaidRun authorisation (ledger written, cap checked, Chronicle event read back)
            except spendgate.SpendRefused as exc:
                raise EgressRefused([str(exc)]) from None
        effective_timeout = timeout if timeout is not None else (
            self.config.submit_timeout_seconds if is_submit
            else self.config.timeout_seconds)
        attempts_allowed = 1 if is_submit else self.config.max_attempts

        outcome: HttpOutcome | None = None
        for attempt in range(attempts_allowed):
            outcome = self._once(method=method, url=url, phase=phase,
                                 body=body, accept=accept,
                                 timeout=effective_timeout,
                                 expect_json=expect_json)
            outcome = replace(outcome, attempts=attempt + 1)
            self.log.append(outcome.to_dict())
            if outcome.ok or is_submit:
                break
            if attempt + 1 >= attempts_allowed:
                break
            if outcome.disposition is not Disposition.RETRYABLE_SAME_TASK:
                break
            delay = outcome.reading.retry_after
            if delay is None:
                delay = backoff_delay(attempt,
                                      base=self.config.backoff_base_seconds,
                                      cap=self.config.backoff_cap_seconds,
                                      rng=self._rng)
            self._sleep(delay)

        assert outcome is not None       # attempts_allowed >= 1
        return outcome

    def open_stream(self, url: str, *, silence_timeout: float):
        """Open an SSE connection. Goes through the same choke point.

        The socket timeout IS the silence timeout: this much quiet on
        the wire raises, and the caller hands off to polling. A stream
        failure is never a task failure.
        """
        request, _redact = self._build("GET", url, None, "text/event-stream")
        return self._open(request, silence_timeout)

    # -- record -------------------------------------------------------

    def record(self) -> dict[str, Any]:
        """What this transport did, with nothing secret in it."""
        return {
            "config": self.config.to_dict(),
            "max_response_bytes": MAX_RESPONSE_BYTES,
            "redirects": "REFUSED. Following one would reach a host the "
                         "egress guard never approved",
            "proxies": "DISABLED. ProxyHandler({}) overrides HTTP_PROXY; a "
                       "proxy is a host we did not declare, holding our "
                       "Authorization header",
            "submit_retries": "NONE, ever. A submit returns a Disposition "
                              "and the ledger decides",
            "exchanges": list(self.log),
        }
