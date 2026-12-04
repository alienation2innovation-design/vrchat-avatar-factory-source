"""The client, proved against a loopback server that is sometimes hostile."""

from __future__ import annotations

import json
import random

import pytest

from factory.generation.netguard import EgressRefused
from factory.generation.providers.meshy import transport as transport_mod
from factory.generation.providers.meshy.endpoints import (
    API_BASE_URL,
    Endpoint,
    MeshyProtocolError,
    balance_url,
    create_url,
)
from factory.generation.providers.meshy.transport import (
    Transport,
    TransportConfig,
    backoff_delay,
)
from factory.generation.remote_contract import (
    Disposition,
    RequestPhase,
    Secret,
)

from .conftest import FAKE_KEY, fixture_bytes, fixture_json
from .mockserver import ECHO_AUTH, MockResponse

CREATE_PATH = "/openapi/v1/multi-image-to-3d"
BALANCE_PATH = "/openapi/v1/balance"


def _payload():
    return {"ai_model": "meshy-7", "should_remesh": False}


# ---------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------


def test_a_live_host_is_refused_from_this_worktree():
    """The lane cannot reach the vendor, and this is the proof."""
    live = Transport(config=TransportConfig(base_url=API_BASE_URL),
                     api_key=Secret(FAKE_KEY))
    with pytest.raises(EgressRefused) as excinfo:
        live.perform(method="GET", url=balance_url(API_BASE_URL),
                     phase=RequestPhase.PREFLIGHT)
    blob = " ".join(excinfo.value.reasons)
    # "test session" holds wherever this suite runs. The worker-lane
    # refusal is NOT asserted here: it was true while the lane ran in
    # its own worktree and is false in the main repo. Either refusal
    # alone stops the call, and the call being stopped is the property.
    assert "test session" in blob


def test_a_host_outside_the_declared_allow_list_is_refused():
    rogue = Transport(
        config=TransportConfig(base_url="https://evil.example.invalid/v1"),
        api_key=Secret(FAKE_KEY))
    with pytest.raises(EgressRefused) as excinfo:
        rogue.perform(method="GET",
                      url="https://evil.example.invalid/v1/balance",
                      phase=RequestPhase.PREFLIGHT)
    assert any("allow-list" in reason for reason in excinfo.value.reasons)


def test_loopback_is_exempt_so_the_mock_server_works(api, transport):
    api.on("GET", BALANCE_PATH, MockResponse(body=fixture_json(
        "balance.json")))
    outcome = transport.perform(method="GET",
                                url=balance_url(api.base_url),
                                phase=RequestPhase.PREFLIGHT)
    assert outcome.ok
    assert outcome.payload == {"balance": 1200}


def test_there_is_exactly_one_function_that_opens_a_connection():
    """One choke point, so an audit has one thing to read."""
    from pathlib import Path

    package = Path(transport_mod.__file__).resolve().parent
    opens = []
    for path in sorted(package.glob("*.py")):
        for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if "_OPENER.open(" in stripped or "urlopen(" in stripped:
                opens.append(f"{path.name}:{number}")
    assert len(opens) == 1, opens
    assert opens[0].startswith("transport.py:"), opens


def test_the_guard_runs_in_the_same_function_that_opens_the_socket():
    import inspect

    source = inspect.getsource(Transport._open)
    assert "assert_egress_allowed" in source
    assert "_OPENER.open" in source
    assert source.index("assert_egress_allowed") < source.index(
        "_OPENER.open")


# ---------------------------------------------------------------------
# Happy path and the log
# ---------------------------------------------------------------------


def test_a_successful_call_records_host_and_path_but_not_the_url(api,
                                                                transport):
    api.on("GET", BALANCE_PATH, MockResponse(body={"balance": 7}))
    outcome = transport.perform(method="GET", url=balance_url(api.base_url),
                                phase=RequestPhase.PREFLIGHT)
    record = outcome.to_dict()
    assert record["path"] == BALANCE_PATH
    assert record["status"] == 200
    assert record["ok"] is True
    assert "url" not in record


def test_the_authorization_header_actually_reaches_the_server(api,
                                                             transport):
    api.on("GET", BALANCE_PATH, MockResponse(body={"balance": 7}))
    transport.perform(method="GET", url=balance_url(api.base_url),
                      phase=RequestPhase.PREFLIGHT)
    assert api.requests[0].headers["Authorization"] == f"Bearer {FAKE_KEY}"


# ---------------------------------------------------------------------
# Redaction, against a server that echoes the header back
# ---------------------------------------------------------------------


def test_a_server_that_echoes_the_key_cannot_get_it_into_our_record(
        api, transport):
    api.on("GET", BALANCE_PATH, MockResponse(
        status=401, body={"message": f"bad auth: {ECHO_AUTH}"}))
    outcome = transport.perform(method="GET", url=balance_url(api.base_url),
                                phase=RequestPhase.PREFLIGHT)
    assert FAKE_KEY not in json.dumps(outcome.to_dict())
    assert FAKE_KEY not in json.dumps(transport.record())
    assert "***REDACTED***" in outcome.reading.vendor_message


def test_a_server_that_echoes_the_key_in_a_header_is_also_redacted(
        api, transport):
    api.on("GET", BALANCE_PATH, MockResponse(
        status=200, body={"balance": 1},
        headers={"X-Echoed-Auth": f"Bearer {FAKE_KEY}"}))
    outcome = transport.perform(method="GET", url=balance_url(api.base_url),
                                phase=RequestPhase.PREFLIGHT)
    assert FAKE_KEY not in json.dumps(outcome.headers)
    assert outcome.headers["X-Echoed-Auth"] == "***REDACTED***"


def test_the_whole_transport_log_is_free_of_the_key(api, transport):
    api.on("GET", BALANCE_PATH,
           MockResponse(status=500, body={"message": ECHO_AUTH}),
           MockResponse(status=200, body={"balance": 3}))
    transport.perform(method="GET", url=balance_url(api.base_url),
                      phase=RequestPhase.PREFLIGHT)
    assert FAKE_KEY not in json.dumps(transport.record())


# ---------------------------------------------------------------------
# Retries: free phases yes, submit never
# ---------------------------------------------------------------------


def test_a_free_phase_retries_a_5xx_with_backoff(api, transport):
    api.on("GET", BALANCE_PATH,
           MockResponse(status=500, body={"message": "boom"}),
           MockResponse(status=500, body={"message": "boom"}),
           MockResponse(status=200, body={"balance": 42}))
    outcome = transport.perform(method="GET", url=balance_url(api.base_url),
                                phase=RequestPhase.PREFLIGHT)
    assert outcome.ok
    assert outcome.attempts == 3
    assert api.count("GET", BALANCE_PATH) == 3


def test_a_free_phase_stops_retrying_a_definitive_client_error(api,
                                                              transport):
    api.on("GET", BALANCE_PATH, MockResponse(status=401, body=fixture_json(
        "error_401.json")))
    outcome = transport.perform(method="GET", url=balance_url(api.base_url),
                                phase=RequestPhase.PREFLIGHT)
    assert outcome.attempts == 1
    assert api.count("GET", BALANCE_PATH) == 1
    assert outcome.disposition is Disposition.NON_RETRYABLE


def test_a_submit_is_attempted_exactly_once_on_a_5xx(api, transport):
    """A retried paid POST is indistinguishable from paying twice."""
    api.on("POST", CREATE_PATH,
           MockResponse(status=500, body=fixture_json("error_500.json")),
           MockResponse(status=200, body=fixture_json("create_success.json")))
    outcome = transport.perform(
        method="POST", url=create_url(api.base_url,
                                      Endpoint.MULTI_IMAGE_TO_3D),
        phase=RequestPhase.SUBMIT, payload=_payload())
    assert api.count("POST", CREATE_PATH) == 1
    assert outcome.attempts == 1
    assert outcome.disposition is Disposition.SUBMISSION_OUTCOME_UNKNOWN


def test_a_submit_is_attempted_exactly_once_on_a_429(api, transport):
    api.on("POST", CREATE_PATH, MockResponse(
        status=429, body=fixture_json("error_429_rate_limit.json")))
    outcome = transport.perform(
        method="POST", url=create_url(api.base_url,
                                      Endpoint.MULTI_IMAGE_TO_3D),
        phase=RequestPhase.SUBMIT, payload=_payload())
    assert api.count("POST", CREATE_PATH) == 1
    assert outcome.disposition is Disposition.RETRYABLE_NO_TASK_CREATED


def test_backoff_is_exponential_with_full_jitter():
    rng = random.Random(0)
    samples = [backoff_delay(attempt, base=1.0, cap=8.0, rng=rng)
               for attempt in range(5)]
    assert all(0.0 <= value <= min(8.0, 1.0 * 2 ** i)
               for i, value in enumerate(samples))
    # Full jitter, not fixed backoff: two draws at the same attempt differ.
    rng = random.Random(0)
    a = backoff_delay(3, base=1.0, cap=8.0, rng=rng)
    b = backoff_delay(3, base=1.0, cap=8.0, rng=rng)
    assert a != b


def test_a_retry_after_header_is_honoured_when_the_vendor_sends_one(api):
    slept = []
    client = Transport(
        config=TransportConfig(base_url=api.base_url, max_attempts=2,
                               timeout_seconds=5.0),
        api_key=Secret(FAKE_KEY), sleep=slept.append,
        rng=random.Random(1))
    api.on("GET", BALANCE_PATH,
           MockResponse(status=500, body={"message": "boom"},
                        headers={"Retry-After": "0.25"}),
           MockResponse(status=200, body={"balance": 1}))
    client.perform(method="GET", url=balance_url(api.base_url),
                   phase=RequestPhase.PREFLIGHT)
    assert slept == [0.25]


# ---------------------------------------------------------------------
# Truncation, redirects, proxies
# ---------------------------------------------------------------------


def test_a_truncated_submit_response_is_submission_outcome_unknown(api,
                                                                  transport):
    partial = fixture_bytes("create_truncated.partial")
    api.on("POST", CREATE_PATH, MockResponse(
        body=partial, declared_length=len(partial) + 200))
    outcome = transport.perform(
        method="POST", url=create_url(api.base_url,
                                      Endpoint.MULTI_IMAGE_TO_3D),
        phase=RequestPhase.SUBMIT, payload=_payload())
    assert outcome.complete is False
    assert outcome.disposition is Disposition.SUBMISSION_OUTCOME_UNKNOWN
    assert outcome.parse_error


def test_a_200_with_unparseable_json_is_not_complete(api, transport):
    api.on("GET", BALANCE_PATH, MockResponse(body=b"{not json"))
    outcome = transport.perform(method="GET", url=balance_url(api.base_url),
                                phase=RequestPhase.PREFLIGHT)
    assert outcome.complete is False
    assert outcome.ok is False
    assert "not valid JSON" in outcome.parse_error


def test_a_redirect_is_refused_rather_than_followed(api, transport):
    """Following one reaches a host the guard never approved."""
    api.on("GET", BALANCE_PATH, MockResponse(
        status=302, body={"message": "moved"},
        headers={"Location": "https://api.meshy.ai/openapi/v1/balance"}))
    outcome = transport.perform(method="GET", url=balance_url(api.base_url),
                                phase=RequestPhase.PREFLIGHT)
    assert outcome.status == 302
    assert outcome.ok is False
    assert api.count("GET", BALANCE_PATH) == 1


def test_the_opener_installs_no_proxy_at_all():
    """``HTTP_PROXY`` cannot re-point a paid request at another host.

    Passing ``ProxyHandler({})`` to ``build_opener`` makes it skip the
    default, environment-reading ``ProxyHandler``; an empty one
    installs no ``*_open`` methods, so it does not appear in
    ``handlers`` either. The guarantee to assert is therefore the
    ABSENCE of any proxy handler on the opener.
    """
    import urllib.request

    assert not [h for h in transport_mod._OPENER.handlers
                if isinstance(h, urllib.request.ProxyHandler)]
    assert not [h for h in transport_mod._OPENER.handlers
                if getattr(h, "proxies", None)]


def test_an_oversized_response_is_refused_rather_than_buffered(api,
                                                              transport):
    api.on("GET", BALANCE_PATH, MockResponse(
        body=b"[" + b"0," * (transport_mod.MAX_RESPONSE_BYTES // 2) + b"0]"))
    outcome = transport.perform(method="GET", url=balance_url(api.base_url),
                                phase=RequestPhase.PREFLIGHT)
    assert outcome.complete is False
    assert "refused rather than buffered" in outcome.parse_error


def test_a_dead_port_is_a_transport_error_not_a_status(transport):
    """No status was ever received, so nothing may be inferred from one."""
    outcome = transport.perform(
        method="GET", url="http://127.0.0.1:1/openapi/v1/balance",
        phase=RequestPhase.RETRIEVE)
    assert outcome.status is None
    assert outcome.complete is False
    assert outcome.transport_error
    assert outcome.disposition is Disposition.RETRYABLE_SAME_TASK


def test_a_dead_port_on_a_submit_fails_closed(transport):
    outcome = transport.perform(
        method="POST", url="http://127.0.0.1:1/openapi/v1/multi-image-to-3d",
        phase=RequestPhase.SUBMIT, payload=_payload())
    assert outcome.disposition is Disposition.SUBMISSION_OUTCOME_UNKNOWN


def test_a_nonsense_config_is_refused_at_construction():
    with pytest.raises(MeshyProtocolError):
        Transport(config=TransportConfig(max_attempts=0))
    with pytest.raises(MeshyProtocolError):
        Transport(config=TransportConfig(timeout_seconds=0))


def test_the_transport_record_states_that_a_submit_is_never_retried():
    record = Transport(api_key=Secret(FAKE_KEY)).record()
    assert record["config"]["max_attempts_submit"] == 1
    assert "NONE, ever" in record["submit_retries"]
    assert "REFUSED" in record["redirects"]
    assert "DISABLED" in record["proxies"]
