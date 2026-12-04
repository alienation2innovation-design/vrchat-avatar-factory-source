"""The native Claude Code session bridge (factory/ops/claude_session.py) against a STUB `claude` executable.  A stub proves the bridge's own behaviour -- eligibility, relay, reconnect,
decisions, exhaustion, expiry, cancellation -- and NOTHING about a live Claude session: no test here makes a model call, and none may be cited as live integration."""
import json
import os
import sys
import textwrap
import time

import pytest

from factory.ops import claude_session as CS

STUB = textwrap.dedent('''
    import json, os, sys, time
    a = sys.argv[1:]
    mode = os.environ.get("STUB_MODE", "ok")
    if a[:2] == ["auth", "status"]:
        print(json.dumps({"loggedIn": mode != "logged-out", "authMethod": "api_key" if mode == "api-key" else "claude.ai", "apiProvider": "firstParty", "subscriptionType": "max",
                          "email": "secret@example.com", "orgId": "org-secret", "loginExpiresAt": 1 if mode == "expired" else 4102444800000}))
        sys.exit(0)
    open(os.environ["STUB_COUNT"], "a").write(" ".join(a) + "\\n")
    def out(d):
        sys.stdout.write(json.dumps(d) + "\\n"); sys.stdout.flush()
    sid = a[a.index("--resume") + 1] if "--resume" in a else "sess-1"
    out({"type": "system", "subtype": "init", "session_id": sid})
    text = json.loads(sys.stdin.readline())["message"]["content"][0]["text"]
    out({"type": "assistant", "session_id": sid, "message": {"content": [{"type": "text", "text": "working on: " + text}]}})
    if mode == "exhausted":
        out({"type": "rate_limit_event", "rate_limit_info": {"status": "rejected", "resetsAt": 1793900000, "rateLimitType": "five_hour", "isUsingOverage": False}})
        out({"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "Claude usage limit reached", "session_id": sid}); sys.exit(1)
    if mode == "auth-error":
        out({"type": "result", "subtype": "error_during_execution", "is_error": True, "result": "OAuth token has expired. Please run /login", "session_id": sid}); sys.exit(1)
    if mode == "overage":
        time.sleep(0.3)
        out({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "isUsingOverage": True}})
        time.sleep(60)
    if mode in ("decision", "hold"):
        if mode == "decision":
            out({"type": "control_request", "request_id": "perm-1", "request": {"subtype": "can_use_tool", "tool_name": "Bash", "input": {"command": "python -m tools.af.ops context --avatar lord-z"}}})
        while True:
            line = sys.stdin.readline()
            if not line: sys.exit(3)
            m = json.loads(line)
            if m.get("type") == "control_request" and m["request"]["subtype"] == "interrupt":
                out({"type": "result", "subtype": "interrupted", "is_error": False, "result": "interrupted", "session_id": sid}); sys.exit(0)
            if m.get("type") == "control_response":
                out({"type": "assistant", "session_id": sid, "message": {"content": [{"type": "text", "text": "decision: " + m["response"]["response"]["behavior"]}]}})
                break
    out({"type": "result", "subtype": "success", "is_error": False, "result": "done", "session_id": sid})
''')
VERIFIED = lambda: {"state": CS.VERIFIED_OFF, "why": "fixture: injected by a test, never a production path"}


@pytest.fixture
def stub(tmp_path):
    script = tmp_path / "stub_claude.py"
    script.write_text(STUB, encoding="utf-8")
    count = tmp_path / "launches.txt"
    count.write_text("")
    clean = {k: v for k, v in os.environ.items() if k not in CS.env_overrides()}

    def sessions(mode="ok", extra_usage=VERIFIED, **env):
        return CS.Sessions(tmp_path / "claude", cmd=[sys.executable, str(script)], env={**clean, "STUB_MODE": mode, "STUB_COUNT": str(count), **env}, extra_usage=extra_usage)
    sessions.launches = lambda: count.read_text().splitlines()
    return sessions


def until(fn, seconds=20.0):
    end = time.time() + seconds
    while time.time() < end:
        got = fn()
        if got:
            return got
        time.sleep(0.05)
    raise AssertionError("timed out")


def refused(sessions, *a, **k):
    with pytest.raises(CS.Refused) as exc:
        sessions.submit(*a, **k)
    return exc.value


# --------------------------------------------------------------------------- before any dispatch
def test_in_production_extra_usage_is_unverified_so_model_dispatch_is_disabled_and_nothing_is_launched(stub):
    assert CS.extra_usage_state()["state"] == CS.UNVERIFIED and "Gary must confirm" in CS.extra_usage_state()["why"]
    s = stub(extra_usage=CS.extra_usage_state)                       # the production verifier, with an otherwise perfectly eligible sign-in
    st = s.status()
    assert st["subscription_eligible"] is True and st["dispatch_enabled"] is False and [p["code"] for p in st["problems"]] == ["EXTRA_USAGE_UNVERIFIED"]
    assert st["auth"] == {"ok": True, "loggedIn": True, "authMethod": "claude.ai", "apiProvider": "firstParty", "subscriptionType": "max", "loginExpiresAt": 4102444800000, "organization_sha256": CS.hashlib.sha256(b"org-secret").hexdigest()}          # whitelisted fields and opaque organization binding only
    assert "secret@example.com" not in json.dumps(st) and "org-secret" not in json.dumps(st)                  # no email, no organisation id
    exc = refused(s, "rq-1", "hello")
    assert exc.code == "EXTRA_USAGE_UNVERIFIED" and exc.eligibility["dispatch_enabled"] is False and stub.launches() == [] and not (s.root / "rq-1.request.json").exists()


def test_a_credential_or_provider_override_an_api_key_sign_in_and_an_expired_login_refuse_dispatch_with_no_fallback(stub):
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_OAUTH_TOKEN", "AWS_BEARER_TOKEN_BEDROCK"):
        s = stub(**{name: "set"})
        assert s.status()["overrides"] == [name] and refused(s, "rq-o", "hello").code == "PROVIDER_OVERRIDE"
    assert "set" not in json.dumps(stub(ANTHROPIC_API_KEY="set").status()["overrides"])                       # names only, never a value
    assert refused(stub("api-key"), "rq-k", "hello").code == "NOT_SUBSCRIPTION"
    assert refused(stub("logged-out"), "rq-l", "hello").code == "LOGIN_EXPIRED"
    exc = refused(stub("expired"), "rq-e", "hello")
    assert exc.code == "LOGIN_EXPIRED" and "claude auth login" in exc.detail and stub.launches() == []


def test_a_missing_executor_is_reported_and_nothing_is_dispatched(tmp_path, monkeypatch):
    monkeypatch.setattr(CS.shutil, "which", lambda name: None)
    s = CS.Sessions(tmp_path / "claude", extra_usage=VERIFIED)
    st = s.status()
    assert st["executor"] is None and st["dispatch_enabled"] is False and st["problems"][0]["code"] == "MISSING_EXECUTOR"
    assert refused(s, "rq-1", "hello").code == "MISSING_EXECUTOR"
    gone = CS.Sessions(tmp_path / "claude", cmd=[str(tmp_path / "no-such-claude.exe")], extra_usage=VERIFIED)
    assert refused(gone, "rq-2", "hello").code == "AUTH_UNKNOWN"


def test_the_command_line_is_the_supported_programmatic_interface_never_bare_and_never_bypassing_permissions(stub):
    s = stub()
    s.submit("rq-1", "hello", resume="sess-9", mcp_config="ops.mcp.json")
    until(lambda: s.state("rq-1")["state"] == "DONE")
    argv = stub.launches()[0].split()
    assert argv[:7] == ["-p", "--output-format", "stream-json", "--input-format", "stream-json", "--verbose", "--permission-prompts"] and argv[7] == "host"
    assert argv[8:] == ["--permission-mode", "manual", "--permission-prompt-tool", "stdio", "--resume", "sess-9", "--mcp-config", "ops.mcp.json", "--strict-mcp-config"]
    assert "--bare" not in argv and not any("skip-permissions" in x or "bypass" in x.lower() for x in argv)


# --------------------------------------------------------------------------- relay, reconnect, duplicate
def test_a_stream_is_relayed_with_a_cursor_a_reconnect_resumes_it_and_a_duplicate_submission_launches_nothing(stub):
    s = stub()
    first = s.submit("rq-1", "check the cuffs")
    done = until(lambda: s.state("rq-1")["state"] == "DONE" and s.state("rq-1"))
    assert done["claude_session_id"] == "sess-1" and done["cursor_end"] == 3 and first["request_id"] == "rq-1"
    page = s.events("rq-1", after=0, limit=2)
    assert [e["cursor"] for e in page["events"]] == [1, 2] and page["next_after"] == 2 and page["events"][0]["event"]["subtype"] == "init"
    reloaded = stub()                                                 # a browser reload, or a restarted bridge: a new object over the same records
    rest = reloaded.events("rq-1", after=page["next_after"])
    assert [e["event"]["type"] for e in rest["events"]] == ["result"] and rest["next_after"] == 3 and rest["state"]["state"] == "DONE"
    assert reloaded.events("rq-1", after=3)["events"] == []            # nothing is replayed twice
    again = reloaded.submit("rq-1", "check the cuffs")                 # the duplicate: the same request, its state
    assert again["state"] == "DONE" and len(stub.launches()) == 1
    assert refused(reloaded, "rq-1", "another prompt").code == "REQUEST_ID_REUSED" and len(stub.launches()) == 1
    s.submit("rq-2", "and the collar", resume=done["claude_session_id"])                                      # the next request resumes the kept session
    assert until(lambda: s.state("rq-2")["state"] == "DONE" and s.state("rq-2"))["claude_session_id"] == "sess-1" and "--resume sess-1" in stub.launches()[1]


# --------------------------------------------------------------------------- the decision channel
def test_a_permission_prompt_is_carried_as_data_waits_for_a_person_and_is_never_answered_automatically(stub):
    s = stub("decision")
    s.submit("rq-1", "run the context operation")
    st = until(lambda: s.state("rq-1")["state"] == "WAITING_DECISION" and s.state("rq-1"))
    assert st["pending_decisions"] == [{"decision_id": "perm-1", "kind": "can_use_tool", "tool": "Bash", "input": {"command": "python -m tools.af.ops context --avatar lord-z"}}]
    time.sleep(0.6)
    assert s.state("rq-1")["state"] == "WAITING_DECISION" and s.state("rq-1")["cursor_end"] == 3               # it waits: nothing answered it
    with pytest.raises(CS.Refused):
        s.decide("rq-1", "perm-1", "always")
    with pytest.raises(CS.Refused):
        s.decide("rq-1", "perm-unknown", "allow")
    other = stub("decision")                                           # a bridge that did not start the request holds no input channel: it cannot answer, and says so
    with pytest.raises(CS.Refused) as exc:
        other.decide("rq-1", "perm-1", "allow")
    assert exc.value.code == "DECISION_CHANNEL_LOST" and s.state("rq-1")["state"] == "WAITING_DECISION"
    s.decide("rq-1", "perm-1", "deny", "not now")
    done = until(lambda: s.state("rq-1")["state"] == "DONE" and s.state("rq-1"))
    assert done["pending_decisions"] == [] and [e["event"] for e in s.events("rq-1")["events"]][-2]["message"]["content"][0]["text"] == "decision: deny"
    assert json.loads((s.root / "rq-1.decisions.jsonl").read_text().splitlines()[0])["behavior"] == "deny"


# --------------------------------------------------------------------------- exhaustion, expiry, overage, cancellation
def test_usage_exhaustion_and_an_expired_login_end_the_request_and_preserve_the_session(stub):
    s = stub("exhausted")
    s.submit("rq-1", "long job")
    st = until(lambda: s.state("rq-1")["state"] == "USAGE_EXHAUSTED" and s.state("rq-1"))
    assert st["claude_session_id"] == "sess-1" and st["usage"]["resetsAt"] == 1793900000 and "reset at 1793900000" in st["detail"] and "nothing was bought, enabled or rerouted" in st["detail"]
    assert len(stub.launches()) == 1 and s.submit("rq-1", "long job")["state"] == "USAGE_EXHAUSTED" and len(stub.launches()) == 1        # no retry, no other route
    a = stub("auth-error")
    a.submit("rq-2", "long job")
    st = until(lambda: a.state("rq-2")["state"] == "LOGIN_EXPIRED" and a.state("rq-2"))
    assert st["claude_session_id"] == "sess-1" and "claude auth login" in st["detail"] and "The session is kept" in st["detail"]
    assert refused(stub("logged-out"), "rq-3", "resume", resume="sess-1").code == "LOGIN_EXPIRED" and a.state("rq-2")["state"] == "LOGIN_EXPIRED"          # still signed out: refused, the earlier request intact


def test_a_stream_that_reports_paid_overage_is_stopped_when_it_is_observed(stub):
    s = stub("overage")
    s.submit("rq-1", "long job")
    st = until(lambda: s.state("rq-1")["usage"] and s.state("rq-1"))
    assert st["state"] == "ERROR" and "paid overage" in st["detail"]
    until(lambda: s._live["rq-1"].poll() is not None, 10)             # the process this request started was ended; nothing else was touched


def test_cancellation_stops_only_the_owned_request_and_reports_the_acknowledged_state(stub):
    s = stub("hold")
    s.submit("rq-1", "first")
    s.submit("rq-2", "second")
    until(lambda: s.state("rq-1")["cursor_end"] >= 2 and s.state("rq-2")["cursor_end"] >= 2)
    other = stub("hold")                                               # a bridge that does not own the process records the request and ends nothing
    not_mine = other.cancel("rq-2")
    assert not_mine["running"] is True and "will not end a process it does not own" in not_mine["detail"]
    st = s.cancel("rq-1")
    assert st["state"] == "CANCELLED" and st["running"] is False and st["claude_session_id"] == "sess-1"
    assert s._live["rq-2"].poll() is None                              # the other request is untouched by rq-1's cancel
    assert s.cancel("rq-2")["state"] == "CANCELLED" and s.cancel("rq-2")["state"] == "CANCELLED"                # and cancelling again is a no-op


def test_read_only_qualification_removes_native_writers_and_other_mcp_servers(stub, tmp_path):
    s = stub()
    s.read_only_repo = tmp_path
    argv = s.argv(["claude"])
    assert argv[argv.index("--tools") + 1] == ""
    assert "--restricted" in argv and "--strict-mcp-config" in argv
    assert argv[argv.index("--permission-mode") + 1] == "manual"
    assert argv[argv.index("--permission-prompt-tool") + 1] == "stdio"
    config = json.loads(argv[argv.index("--mcp-config") + 1])
    assert list(config["mcpServers"]) == ["factory"]
    args = config["mcpServers"]["factory"]["args"]
    assert args[-3:] == ["--repo", str(tmp_path), "--read-only"]
    assert json.loads(argv[argv.index("--settings") + 1])["disableAllHooks"] is True


def test_partial_stream_line_is_not_consumed_as_a_permanent_event(stub):
    s = stub()
    s.root.mkdir()
    f = s.root / "rq.stream.jsonl"
    f.write_bytes(b'{"type":"assistant",')
    assert s._lines("rq") == []
    with f.open("ab") as out:
        out.write(b'"message":{}}\n')
    assert s._lines("rq") == [{"type": "assistant", "message": {}}]


def test_no_browser_poll_is_required_to_stop_overage(stub):
    s = stub("overage")
    s.submit("rq-watch", "fixture")
    try:
        until(lambda: s._live["rq-watch"].poll() is not None, 4)
    finally:
        s.cancel("rq-watch", grace=0)


def test_one_coordinator_request_at_a_time_even_after_bridge_restart(stub):
    s = stub("hold")
    s.single_flight = True
    s.submit("rq-first", "fixture")
    try:
        until(lambda: len(stub.launches()) == 1)
        another = stub("hold")
        another.single_flight = True
        assert refused(another, "rq-second", "fixture").code == "REQUEST_ACTIVE"
        assert len(stub.launches()) == 1
    finally:
        s.cancel("rq-first", grace=0)


def test_account_billing_observation_is_rechecked_at_dispatch(stub):
    s = stub(extra_usage=None)
    s.root.mkdir()
    now = time.time()
    p = s.root / "billing-observation.json"
    doc = {"schema": "af-billing-observation/1", "organization_sha256": CS.hashlib.sha256(b"org-secret").hexdigest(),
           "usage_credits_enabled": False, "observed_at": now - 1, "expires_at": now + 60,
           "source_url": "https://claude.ai/new#settings/usage", "verified_by": "fixture observer"}
    p.write_text(json.dumps(doc))
    assert s.status()["dispatch_enabled"] is True
    p.write_text(json.dumps({**doc, "organization_sha256": "different-account"}))
    assert refused(s, "rq-account", "fixture").code == "EXTRA_USAGE_UNVERIFIED"
    assert stub.launches() == []


def test_handover_monitor_stops_owned_process_without_browser_polling(stub):
    s = stub("hold")
    owns = [True]
    s.ownership_check = lambda: owns[0]
    s.submit("rq-fence", "fixture")
    try:
        until(lambda: len(stub.launches()) == 1)
        owns[0] = False
        until(lambda: s._live["rq-fence"].poll() is not None, 4)
        assert s.state("rq-fence")["state"] == "CANCELLED"
    finally:
        s.cancel("rq-fence", grace=0)


def test_reported_overage_invalidates_same_billing_observation(stub):
    s = stub("overage", extra_usage=None)
    s.root.mkdir()
    now = time.time()
    path = s.root / "billing-observation.json"
    doc = {"schema": "af-billing-observation/1", "organization_sha256": CS.hashlib.sha256(b"org-secret").hexdigest(),
           "usage_credits_enabled": False, "observed_at": now-1, "expires_at": now+60,
           "source_url": "https://claude.ai/new#settings/usage", "verified_by": "fixture observer"}
    path.write_text(json.dumps(doc))
    s.submit("rq-overage", "fixture")
    until(lambda: s._live["rq-overage"].poll() is not None)
    assert refused(s, "rq-next", "fixture").code == "EXTRA_USAGE_UNVERIFIED"
    assert len(stub.launches()) == 1
    path.write_text(json.dumps({**doc, "observed_at": time.time(), "expires_at": time.time()+60}))
    assert s.status()["dispatch_enabled"] is True


def test_definite_launch_failure_does_not_permanently_block_coordinator(stub, monkeypatch):
    s = stub()
    s.single_flight = True
    real = CS.subprocess.Popen
    def launch(*args, **kwargs):
        if "-p" in args[0]:
            raise OSError("fixture launch failed")
        return real(*args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(CS.subprocess, "Popen", launch)
        assert refused(s, "rq-failed", "fixture").code == "LAUNCH_FAILED"
    assert s.state("rq-failed")["state"] == "LOST"
    s.submit("rq-new", "fixture")
    assert until(lambda: s.state("rq-new")["state"] == "DONE")
