"""The localhost operations bridge Studio binds to (factory/ops/service.py) and the Lead ownership rule (factory/ops/ownership.py).  The bridge serves the SAME registry: an envelope
through it is the envelope the CLI and MCP return.  State-changing operations are data until this Studio session holds writable Lead ownership.  Fixtures only (the real launchers with the
application stubbed, from test_ops_recovery.py); no model call is made and nothing here is live integration."""
import http.client
import json
import sys
import threading

import pytest

from factory.avatar import active_mission as AM
from factory.ops import claude_session as CS, ownership as OWN, registry, service
from tests.fixtures.finish_mission import toy
from tests.unit.ops.test_ops_claude_session import stub as claude_stub, until  # noqa: F401
from tests.unit.ops.test_ops_recovery import PRODUCT, cat, world  # noqa: F401  (the fixture)
from tools.mcp import factory_ops_server as S

HEADERS = {"X-AF-Ops-Bridge": "1", "Content-Type": "application/json"}


def bind_selection(sessions, repo):
    fixture = toy.make(repo, "toy", [("d-cuff", "cuffs", "gap_mm")])
    sessions.read_only_repo = repo
    return {"product": "toy", "candidate": {"tag": "t1", "sha256": fixture["sha"]}}


class Client:
    def __init__(self, repo, session="studio-test", claude=None):
        self.server, self.bridge = service.serve(repo, 0, session=session, claude=claude, read_only=False)  # legacy general-registry authority tests opt in explicitly
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def send(self, method, path, body=None, headers=None, host=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        h = dict(HEADERS if headers is None else headers)
        if host:
            h["Host"] = host
        c.request(method, path, json.dumps(body) if body is not None else None, h)
        r = c.getresponse()
        return r.status, json.loads(r.read().decode("utf-8"))

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def bridge(request):
    made = []

    def make(repo, **kw):
        made.append(Client(repo, **kw))
        return made[-1]
    yield make
    for c in made:
        c.close()


@pytest.fixture(autouse=True)
def _no_host_probe(monkeypatch):
    monkeypatch.setenv("AF_MISSION_NO_HOST_PROBE", "1")                    # the real host may have a Unity Editor open (the live preview); these fixtures have none


def declare(repo, **extra):
    (repo / "chronicle").mkdir(exist_ok=True)
    (repo / "chronicle" / "COORDINATING_CHECKOUT.json").write_text(json.dumps({"checkout": str(repo), "reason": "fixture", "declared": "2026-11-05", "declared_by": "the terminal Lead session", **extra}), "utf-8")


def test_read_only_qualification_refuses_writers_even_with_studio_ownership(world):
    (world.repo / "factory" / "ops").mkdir(parents=True)
    declare(world.repo, interface="studio", interface_session="test")
    b = service.Bridge(world.repo, session="test", read_only=True)
    assert b.ownership()["may_mutate"] is True
    rows = {r["operation"]: r for r in b.operations()["operations"]}
    assert rows["context"]["enabled"] is True
    assert rows["finish-repair"]["enabled"] is False
    doc = b.call("finish-repair", {"job": world.job, "request_id": "readonly"})
    assert cat(doc) == "CAPABILITY_UNAVAILABLE"
    assert not world.receipt.exists() and world.launches == []
    assert b.claude.read_only_repo == world.repo


def test_the_bridge_is_local_only_and_serves_the_one_registry(tmp_path, bridge):
    toy.make(tmp_path, "toy", [("d-cuff", "cuffs", "gap_mm")])
    (tmp_path / "factory" / "ops").mkdir(parents=True)
    c = bridge(tmp_path)
    assert c.server.server_address[0] == "127.0.0.1"
    status, health = c.send("GET", "/health")
    assert status == 200 and health["ok"] is True and health["operations"] == list(registry.operations()) and health["session"] == "studio-test"
    assert c.send("GET", "/health", headers={})[0] == 403                                          # a web page cannot send the header across origins, and no CORS header is offered
    assert c.send("GET", "/health", host="evil.example:80")[0] == 403                              # a rebound name is not a local caller
    assert c.send("POST", "/ops/context", {"request_id": "r1", "args": {}}, headers={"X-AF-Ops-Bridge": "1", "Content-Type": "text/plain"})[0] == 415
    assert c.send("GET", "/nothing")[0] == 404 and c.send("POST", "/ops/context", {"args": {}})[0] == 400


def test_a_read_only_operation_returns_the_registrys_envelope_and_a_reload_recovers_the_same_operation(tmp_path, bridge, monkeypatch):
    t = toy.make(tmp_path, "toy", [("d-cuff", "cuffs", "gap_mm")])
    (tmp_path / "factory" / "ops").mkdir(parents=True)
    direct = registry.call(tmp_path, "context", {"avatar": t["avatar_id"]})
    calls, real = [], registry.call
    monkeypatch.setattr(registry, "call", lambda *a, **k: calls.append(a[1]) or real(*a, **k))
    c = bridge(tmp_path)
    body = {"request_id": "9f0c1a52-7f6e-4c1d-9c55-0a1b2c3d4e5f", "args": {"avatar": t["avatar_id"]}, "wait_s": 60}
    status, rec = c.send("POST", "/ops/context", body)
    assert status == 200 and rec["state"] == "DONE" and rec["envelope"] == direct and rec["operation_id"] == direct["operation_id"]          # the same envelope as the CLI / MCP, modulo nothing
    assert direct["candidate"]["sha256"] == t["sha"] and direct["evidence"][0]["kind"] == "ship-pointer"                                    # candidate-bound evidence
    again = c.send("GET", "/requests/" + body["request_id"])[1]                                                                             # the reload
    dup = c.send("POST", "/ops/context", body)[1]                                                                                           # the double click
    assert again == rec and dup == rec and calls == ["context"]                                                                             # one call; the same operation id both times
    assert c.send("POST", "/ops/context", {**body, "args": {"avatar": "someone-else"}})[0] == 409
    status, lost = c.send("GET", "/requests/never-sent")
    assert status == 404 and lost["code"] == "NOT_IN_MEMORY" and "GET /jobs/never-sent" in lost["error"]
    assert c.send("GET", "/jobs/op-none")[1]["data"] == {"job_state": "NOT_RECORDED"}


def test_while_the_terminal_lead_holds_ownership_state_changing_operations_are_data_and_refused_like_a_read_only_surface(world, bridge):  # noqa: F811
    (world.repo / "factory" / "ops").mkdir(parents=True)
    declare(world.repo)
    c = bridge(world.repo)
    listed = c.send("GET", "/ops")[1]
    rows = {o["operation"]: o for o in listed["operations"]}
    assert [n for n, o in rows.items() if o["enabled"]] == ["context", "approval-readiness", "reference-package", "preservation-verify", "job-status", "storage-status", "job-cancel"]
    assert "held by the terminal session (the terminal Lead session)" in rows["finish-repair"]["why_disabled"] and rows["finish-repair"]["arguments"]["required"] == ["job"]
    assert listed["ownership"]["holder"]["interface"] == "terminal" and listed["ownership"]["may_mutate"] is False and listed["ownership"]["this_checkout_is_coordinating"] is True
    rec = c.send("POST", "/ops/finish-repair", {"request_id": "rq-studio", "args": {"job": world.job}, "wait_s": 60})[1]
    doc = rec["envelope"]
    same = S.Server(world.repo, read_only=True).call_tool("finish-repair", {"job": world.job, "request_id": "rq-studio"})["structuredContent"]
    assert {k: v for k, v in doc.items() if k != "data"} == same and cat(doc) == "CAPABILITY_UNAVAILABLE"                                   # the same refusal a read-only MCP surface gives
    assert doc["data"]["ownership"]["holder"]["interface"] == "terminal" and doc["data"]["request"]["operation"] == "finish-repair" and "not queued" in doc["data"]["request"]["note"]
    assert world.launches == [] and not world.receipt.exists()
    assert cat(c.send("POST", "/jobs/op-x/resume", {})[1]) == "CAPABILITY_UNAVAILABLE"


def test_a_studio_session_that_holds_ownership_runs_with_the_mission_epoch_and_is_fenced_when_the_lead_takes_it_back(world, bridge, monkeypatch):  # noqa: F811
    from tools.af import mission as MI
    (world.repo / "factory" / "ops").mkdir(parents=True)
    monkeypatch.setattr(AM, "derive", lambda repo, product=None, **k: {"status": "CURRENT", "plan": {"id": "plan-fixture"}, "candidate": {"sha256": world.job["candidate_sha256"]}})
    declare(world.repo, interface="studio", interface_session="studio-other", handed_over_by="the terminal Lead", handed_over_utc="2026-11-05T12:00:00Z")
    c = bridge(world.repo)
    own = c.send("GET", "/ownership?product=" + PRODUCT)[1]
    assert own["may_mutate"] is False and "names studio session studio-other, not this one (studio-test)" in own["why"][0]                 # another Studio session's hand-over is not this one's
    declare(world.repo, interface="studio", interface_session="studio-test", handed_over_by="the terminal Lead", handed_over_utc="2026-11-05T12:00:00Z")
    assert c.send("GET", "/ownership?product=" + PRODUCT)[1]["may_mutate"] is True and c.send("GET", "/ops")[1]["operations"][2]["enabled"] is True
    rec = c.send("POST", "/ops/finish-repair", {"request_id": "rq-own", "args": {"job": world.job}, "wait_s": 60})[1]
    assert rec["envelope"]["state"] == "OK" and rec["envelope"]["stage"] == "AWAITING_VERIFICATION" and len(world.launches) == 1
    epoch = c.bridge.epochs[PRODUCT]
    assert json.loads((world.repo / "builds" / "_missions" / PRODUCT / "owner.json").read_text())["epoch"] == epoch
    assert MI.claim_owner(world.repo, PRODUCT, 60) is None                                                                                    # the terminal cannot take the epoch by claiming it: Studio is the declared holder
    back = OWN.hand_over(world.repo, to_interface="terminal", to_session="term-1", by="the terminal Lead", reason="takes ownership back")    # the Lead takes ownership back: an explicit handover
    assert back["state"] == "TRANSFERRED", back
    assert back["epochs"][PRODUCT] == epoch + 1                                                            # ...which moves the epoch on
    nxt = json.loads(json.dumps(world.job))
    nxt["spec"].update(out_blend=str(world.repairs / "attempt-2.blend"), report=str(world.repairs / "attempt-2.report.json"))
    late = c.send("POST", "/ops/finish-repair", {"request_id": "rq-late", "args": {"job": nxt}, "wait_s": 60})[1]["envelope"]
    assert late["state"] == "REFUSED" and late["data"]["ownership"]["may_mutate"] is False and len(world.launches) == 1
    with OWN.acting_as("studio", "studio-test"):                                                                                             # and a call that slipped past the bridge is fenced at the launch step
        slipped = world.call("finish-repair", job=nxt, owner_epoch=epoch)
    assert slipped["state"] == "REFUSED" and len(world.launches) == 1


def test_ownership_needs_the_declaration_this_checkout_and_an_open_plan(tmp_path):
    assert "no chronicle/COORDINATING_CHECKOUT.json" in OWN.lead_ownership(tmp_path, session="s")["why"][0]
    (tmp_path / "chronicle").mkdir()
    (tmp_path / "chronicle" / "COORDINATING_CHECKOUT.json").write_text(json.dumps({"checkout": str(tmp_path / "elsewhere"), "reason": "r", "interface": "studio", "interface_session": "s"}), "utf-8")
    assert "the coordinating checkout is" in OWN.lead_ownership(tmp_path, session="s")["why"][0]
    declare(tmp_path, interface="studio", interface_session="s")
    assert OWN.lead_ownership(tmp_path, session="s", plan=False)["may_mutate"] is True
    own = OWN.lead_ownership(tmp_path, "toy", session="s")                                          # with a product: its open plan is required too
    assert own["may_mutate"] is False and any("no open authority-bound plan exists for toy" in w for w in own["why"])
    assert any("not CURRENT" in w for w in own["why"])                                              # audit 2026-11-12 O2: the mission's status is stated too, never only the missing plan id


def test_events_are_derived_from_the_existing_records_and_a_cursor_resumes_without_loss(world, bridge):  # noqa: F811
    (world.repo / "factory" / "ops").mkdir(parents=True)
    log = world.repo / "chronicle" / PRODUCT / "events.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("".join(json.dumps({"seq": i, "event_type": "run_started", "timestamp_utc": "2026-11-05T00:00:0%dZ" % i, "stage": "s%d" % i}) + "\n" for i in (1, 2)), "utf-8")
    c = bridge(world.repo)
    first = c.send("GET", "/events?product=" + PRODUCT)[1]
    assert [e["seq"] for e in first["events"]] == [1, 2] and first["next_after"].startswith("2.")
    assert c.send("GET", "/events?product=%s&after=%s" % (PRODUCT, first["next_after"]))[1]["events"] == []
    done = registry.call(world.repo, "finish-repair", {"job": world.job, "request_id": "rq-ev"})                                             # the terminal Lead runs a repair
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"seq": 3, "event_type": "run_started", "timestamp_utc": "2026-11-05T00:00:03Z", "stage": "s3"}) + "\n")
    page = c.send("GET", "/events?product=%s&after=%s" % (PRODUCT, first["next_after"]))[1]
    again = c.send("GET", "/events?product=%s&after=%s" % (PRODUCT, first["next_after"]))[1]                                                 # the reconnect: the same cursor, the same page
    assert page == again and [e["source"] for e in page["events"]] == ["chronicle", "repair-receipt"] and page["events"][0]["seq"] == 3
    receipt = page["events"][1]
    assert receipt["operation_id"] == done["operation_id"] and receipt["request_id"] == "rq-ev" and receipt["state"] == "AWAITING_VERIFICATION" and receipt["candidate_sha256"] == world.job["candidate_sha256"]
    assert c.send("GET", "/events?product=%s&after=%s" % (PRODUCT, page["next_after"]))[1]["events"] == [] and c.send("GET", "/events")[0] == 400
    assert c.send("GET", "/jobs/rq-ev")[1]["stage"] == "AWAITING_VERIFICATION"                                                               # and the job is found by the id a browser kept


def test_a_missing_factory_executor_is_reported_and_no_call_is_pretended(tmp_path, bridge):
    c = bridge(tmp_path / "no-such-checkout")
    assert c.send("GET", "/health")[1]["ok"] is False and "does not exist" in c.send("GET", "/health")[1]["factory"]["problem"]
    rec = c.send("POST", "/ops/context", {"request_id": "r1", "args": {"avatar": "toy"}, "wait_s": 30})[1]
    assert rec["state"] == "DONE" and rec["envelope"] is None and rec["error"]["code"] == "MISSING_EXECUTOR"
    status, doc = c.send("GET", "/jobs/op-x")
    assert status == 503 and doc["code"] == "MISSING_EXECUTOR"


def test_model_dispatch_through_the_bridge_is_disabled_until_extra_usage_is_established_off(tmp_path, bridge):
    from tests.unit.ops.test_ops_claude_session import STUB
    script, count = tmp_path / "stub_claude.py", tmp_path / "launches.txt"
    script.write_text(STUB, encoding="utf-8")
    count.write_text("")
    import os
    env = {**{k: v for k, v in os.environ.items() if k not in CS.env_overrides()}, "STUB_MODE": "ok", "STUB_COUNT": str(count)}
    declare(tmp_path, interface="studio", interface_session="studio-test")
    sessions = CS.Sessions(tmp_path / "claude", cmd=[sys.executable, str(script)], env=env)
    subject = bind_selection(sessions, tmp_path)
    c = bridge(tmp_path, claude=sessions)           # the production extra-usage verifier
    status = c.send("GET", "/claude/status")[1]
    assert status["subscription_eligible"] is True and status["dispatch_enabled"] is False and status["problems"][0]["code"] == "EXTRA_USAGE_UNVERIFIED"
    code, doc = c.send("POST", "/claude/requests", {"request_id": "rq-1", "prompt": "hello", "subject": subject})
    assert code == 409 and doc["code"] == "EXTRA_USAGE_UNVERIFIED" and doc["eligibility"]["dispatch_enabled"] is False and count.read_text() == ""
    assert c.send("GET", "/claude/requests/rq-1")[0] == 404


@pytest.mark.parametrize("holder", [{}, {"interface": "studio", "interface_session": "another-studio"}])
def test_an_eligible_claude_request_cannot_launch_without_this_studios_ownership(tmp_path, bridge, claude_stub, holder):
    sessions = claude_stub()
    assert sessions.status()["dispatch_enabled"] is True              # eligibility is not what prevents this launch
    declare(tmp_path, **holder)
    c = bridge(tmp_path, claude=sessions)
    try:
        code, doc = c.send("POST", "/claude/requests", {"request_id": "rq-owner", "prompt": "fixture only"})
        assert code == 409 and doc["code"] == "OWNERSHIP_REQUIRED"
        assert doc["ownership"]["may_mutate"] is False and doc["error"]
        assert claude_stub.launches() == [] and not sessions.root.exists()
        assert c.send("GET", "/claude/requests/rq-owner")[0] == 404
    finally:
        if (sessions.root / "rq-owner.request.json").exists():
            sessions.cancel("rq-owner")


@pytest.mark.parametrize("holder", [{}, {"interface": "studio", "interface_session": "another-studio"}])
def test_claude_status_combines_eligibility_with_the_current_ownership(tmp_path, bridge, claude_stub, holder):
    sessions = claude_stub()
    assert sessions.status()["dispatch_enabled"] is True
    declare(tmp_path, **holder)
    c = bridge(tmp_path, claude=sessions)
    code, status = c.send("GET", "/claude/status")
    assert code == 200 and status["ownership_enforced"] is True
    assert status["ownership"] == c.send("GET", "/ownership")[1]
    assert status["subscription_eligible"] is True and status["dispatch_enabled"] is False
    assert status["problems"][-1]["code"] == "OWNERSHIP_REQUIRED" and status["problems"][-1]["detail"]
    assert claude_stub.launches() == []


def test_the_owning_studio_can_submit_and_allow_a_fixture_permission(tmp_path, bridge, claude_stub):
    sessions = claude_stub("decision")
    subject = bind_selection(sessions, tmp_path)
    declare(tmp_path, interface="studio", interface_session="studio-test")
    c = bridge(tmp_path, claude=sessions)
    status = c.send("GET", "/claude/status")[1]
    assert status["ownership_enforced"] is True and status["ownership"]["may_mutate"] is True and status["dispatch_enabled"] is True
    assert c.send("POST", "/claude/requests", {"request_id": "rq-missing", "prompt": "fixture only"})[1]["code"] == "WRONG_CANDIDATE"
    assert claude_stub.launches() == []
    assert c.send("POST", "/claude/requests", {"request_id": "rq-owner", "prompt": "fixture only", "subject": subject})[0] == 202
    try:
        until(lambda: c.send("GET", "/claude/requests/rq-owner")[1]["state"] == "WAITING_DECISION")
        assert c.send("POST", "/claude/requests/rq-owner/decisions", {"decision_id": "perm-1", "behavior": "allow"})[0] == 200
        until(lambda: c.send("GET", "/claude/requests/rq-owner")[1]["state"] == "DONE")
        events = c.send("GET", "/claude/requests/rq-owner/events")[1]["events"]
        assert events[-2]["event"]["message"]["content"][0]["text"] == "decision: allow"
        assert len(claude_stub.launches()) == 1
    finally:
        sessions.cancel("rq-owner")


def test_handback_refuses_allow_but_keeps_state_events_and_deny_available(tmp_path, bridge, claude_stub):
    sessions = claude_stub("decision")
    subject = bind_selection(sessions, tmp_path)
    declare(tmp_path, interface="studio", interface_session="studio-test")
    c = bridge(tmp_path, claude=sessions)
    assert c.send("POST", "/claude/requests", {"request_id": "rq-handback", "prompt": "fixture only", "subject": subject})[0] == 202
    try:
        until(lambda: c.send("GET", "/claude/requests/rq-handback")[1]["state"] == "WAITING_DECISION")
        declare(tmp_path)                                             # terminal Lead takes ownership back
        code, refused = c.send("POST", "/claude/requests/rq-handback/decisions", {"decision_id": "perm-1", "behavior": "allow"})
        assert code == 409 and refused["code"] == "OWNERSHIP_REQUIRED" and refused["ownership"]["may_mutate"] is False
        assert c.send("GET", "/claude/requests/rq-handback")[1]["state"] == "WAITING_DECISION"
        assert c.send("GET", "/claude/requests/rq-handback/events")[0] == 200
        assert not (sessions.root / "rq-handback.decisions.jsonl").exists()
        assert c.send("POST", "/claude/requests/rq-handback/decisions", {"decision_id": "perm-1", "behavior": "deny"})[0] == 200
        until(lambda: c.send("GET", "/claude/requests/rq-handback")[1]["state"] == "DONE")
        events = c.send("GET", "/claude/requests/rq-handback/events")[1]["events"]
        assert events[-2]["event"]["message"]["content"][0]["text"] == "decision: deny"
    finally:
        sessions.cancel("rq-handback")


def test_handback_keeps_cancel_available_only_for_the_process_sessions_owns(tmp_path, bridge, claude_stub):
    sessions = claude_stub("hold")
    subject = bind_selection(sessions, tmp_path)
    declare(tmp_path, interface="studio", interface_session="studio-test")
    c = bridge(tmp_path, claude=sessions)
    assert c.send("POST", "/claude/requests", {"request_id": "rq-cancel", "prompt": "fixture only", "subject": subject})[0] == 202
    try:
        until(lambda: c.send("GET", "/claude/requests/rq-cancel")[1]["cursor_end"] >= 2)
        declare(tmp_path)
        other = bridge(tmp_path, session="another-studio", claude=claude_stub("hold"))
        code, unowned = other.send("POST", "/claude/requests/rq-cancel/cancel", {})
        assert code == 200 and unowned["running"] is True and unowned["owned_by_this_process"] is False
        assert "will not end a process it does not own" in unowned["detail"] and sessions._live["rq-cancel"].poll() is None
        code, stopped = c.send("POST", "/claude/requests/rq-cancel/cancel", {})
        assert code == 200 and stopped["state"] == "CANCELLED" and stopped["running"] is False
        assert c.send("GET", "/claude/requests/rq-cancel/events")[0] == 200
    finally:
        sessions.cancel("rq-cancel")
