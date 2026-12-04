"""One prepared operation, restricted native transport, and no replay on reconnect.

Uses the existing repair fixture: the application boundary is fake, all factory
receipts and preservation checks are real. No production model/app is launched.
"""
import copy
import hashlib
import json
import threading

import pytest

from factory.avatar import active_mission as AM
from factory.ops import claude_session as CS, registry, service
from tests.unit.ops.test_ops_recovery import cat, world  # noqa: F401
from tests.unit.ops.test_ops_studio_bridge import declare
from tools.mcp import factory_ops_server as MCP


@pytest.fixture
def prepared(world, monkeypatch):
    repo, job = world.repo, world.job
    (repo / "factory/ops").mkdir(parents=True)
    ptr = "avatar-projects/%s/ship/SHIP-CANDIDATE-t1.json" % job["product"]
    (repo / ptr).parent.mkdir(parents=True, exist_ok=True)
    (repo / ptr).write_text(json.dumps({"current": job["spec"]["blend"], "current_sha256": job["candidate_sha256"]}))
    (repo / "manifests").mkdir()
    (repo / "manifests/prepared-t1.json").write_text(json.dumps({"provenance": {"master_pointer": ptr}}))
    declare(repo, interface="studio", interface_session="fixture")
    monkeypatch.setattr(AM, "derive", lambda *a, **k: {"status": "CURRENT", "plan": {"id": "plan-fixture"}, "candidate": {"sha256": job["candidate_sha256"]}})
    subject = {"product": job["product"], "candidate": {"tag": "t1", "sha256": job["candidate_sha256"]}}
    doc = {"schema": "af-prepared-operation/1", "label": "One fixture repair", "subject": subject, "operation": "finish-repair",
           "args": {"job": job, "avatar": "prepared-t1"}, "scope": "Only the declared mutable rows", "authority_reference": "plan-fixture / collar-gap"}
    path = repo / "prepared.json"
    path.write_text(json.dumps(doc))
    world.descriptor, world.descriptor_doc, world.subject = path, doc, subject
    world.bridge = lambda: service.Bridge(repo, session="fixture", prepared_operation=path)
    return world


def run(b):
    status = b.prepared_status()
    return b.submit_prepared({}, status["descriptor_sha256"], wait_s=5)


def test_prepared_profile_is_opt_in_and_generic_mutations_remain_unavailable(prepared):
    b = prepared.bridge()
    info = b.prepared_status()
    assert info["enabled"] is True and info["subject"] == prepared.subject
    assert info["request_id"] == "prepared-" + hashlib.sha256(prepared.descriptor.read_bytes()).hexdigest()
    assert b.health()["prepared_operation"] == info
    assert all(not row["enabled"] for row in b.operations()["operations"] if row["mutating"])
    for name, args in (("finish-repair", {"job": prepared.job}), ("inspect", {"avatar": "prepared-t1", "region": "head"}), ("job-resume", {"operation_id": "none"})):
        assert cat(b.call(name, args)) == "CAPABILITY_UNAVAILABLE"
    assert prepared.launches == []


def test_default_service_has_no_writer_capability(prepared):
    b = service.Bridge(prepared.repo, session="fixture")
    assert b.read_only is True and b.claude.read_only_repo == prepared.repo
    assert b.prepared_status()["configured"] is False
    assert cat(b.call("finish-repair", {"job": prepared.job})) == "CAPABILITY_UNAVAILABLE"
    assert prepared.launches == []


@pytest.mark.parametrize("change", ["descriptor", "source", "ownership"])
def test_prepared_revalidates_before_any_acceptance(prepared, change):
    b = prepared.bridge()
    digest = b.prepared_status()["descriptor_sha256"]
    if change == "descriptor":
        prepared.descriptor.write_text(prepared.descriptor.read_text() + "\n")
    elif change == "source":
        from pathlib import Path
        Path(prepared.job["spec"]["blend"]).write_bytes(b"changed")
    else:
        declare(prepared.repo)
    assert b.prepared_status()["enabled"] is False
    with pytest.raises(service.Problem):
        b.submit_prepared({}, digest)
    assert not prepared.receipt.exists() and prepared.launches == []


@pytest.mark.parametrize("change", ["candidate", "scope", "epoch", "job_path", "output"])
def test_invalid_descriptor_never_becomes_an_execution_grant(prepared, change):
    doc = copy.deepcopy(prepared.descriptor_doc)
    if change == "candidate":
        doc["args"]["job"]["candidate_sha256"] = "a" * 64
    elif change == "scope":
        del doc["args"]["job"]["spec"]["mutable_scope"]
    elif change == "epoch":
        doc["args"]["owner_epoch"] = 99
    elif change == "job_path":
        doc["args"]["job"] = "mutable-job.json"
    else:
        doc["args"]["job"]["spec"]["report"] = str(prepared.repo / "unrecoverable.json")
    prepared.descriptor.write_text(json.dumps(doc))
    b = prepared.bridge()
    assert not b.prepared_status()["enabled"]
    with pytest.raises(service.Problem):
        run(b)
    assert prepared.launches == []


def test_prepared_rejects_caller_args_and_stale_descriptor_hash(prepared):
    b = prepared.bridge()
    for body, digest in (({"args": {"job": prepared.job}}, b.prepared_status()["descriptor_sha256"]), ({}, "a" * 64)):
        with pytest.raises(service.Problem):
            b.submit_prepared(body, digest)
    assert prepared.launches == []


def test_duplicate_and_restarted_bridge_recover_executor_without_relaunch(prepared):
    b = prepared.bridge()
    status, first = run(b)
    assert status == 200 and first["envelope"]["stage"] == "AWAITING_VERIFICATION", first
    assert len(prepared.launches) == 1
    assert b.prepared_status()["enabled"] is False
    assert run(b)[1] == first
    fresh = prepared.bridge()
    info = fresh.prepared_status()
    assert info["job"]["stage"] == "AWAITING_VERIFICATION"
    _, recovered = run(fresh)
    assert recovered["envelope"]["stage"] == "AWAITING_VERIFICATION"
    assert len(prepared.launches) == 1
    assert json.loads(prepared.receipt.read_text())["job"]["request_id"] == info["request_id"]


def test_disconnect_does_not_cancel_accepted_factory_work(prepared):
    b, entered, release = prepared.bridge(), threading.Event(), threading.Event()
    prepared.during = lambda: (entered.set(), release.wait(10))
    try:
        status, rec = b.submit_prepared({}, b.prepared_status()["descriptor_sha256"])
        assert status == 202 and entered.wait(5)
        assert run(b)[0] == 202
        assert b.prepared_status()["cancellation"]["supported"] is False
    finally:
        release.set()
    b.requests[rec["request_id"]]["_done"].wait(5)
    assert len(prepared.launches) == 1


def test_native_profile_has_no_direct_writer_and_empty_prepared_tool(prepared, monkeypatch):
    b = prepared.bridge()
    b.claude.prepared_bridge_url = "http://127.0.0.1:4318"
    argv = b.claude.argv(["claude"], subject=prepared.subject)
    assert "--restricted" in argv and argv[argv.index("--tools") + 1] == ""
    assert json.loads(argv[argv.index("--settings") + 1])["disableAllHooks"] is True
    config = json.loads(argv[argv.index("--mcp-config") + 1])
    assert list(config["mcpServers"]) == ["factory"]
    args = config["mcpServers"]["factory"]["args"]
    assert "--read-only" in args and "--prepared-sha256" in args and "--bridge-url" in args
    server = MCP.Server(prepared.repo, subject=prepared.subject, bridge_url="http://127.0.0.1:4318", prepared_sha256=b.prepared_status()["descriptor_sha256"])
    exposed = {tool["name"]: tool for tool in server.tools()}
    assert "finish-repair" not in exposed and "inspect" not in exposed and "run-prepared-operation" in exposed
    assert exposed["run-prepared-operation"]["inputSchema"]["additionalProperties"] is False
    assert cat(server.call_tool("finish-repair", {"job": prepared.job})["structuredContent"]) == "CAPABILITY_UNAVAILABLE"
    monkeypatch.setattr(registry, "call", lambda *a, **k: pytest.fail("native prepared call must go through the service"))
    calls = []
    monkeypatch.setattr(server, "_run_prepared", lambda: calls.append("http") or {"request_id": "fixture", "state": "RUNNING"})
    assert server.call_tool("run-prepared-operation", {})["structuredContent"]["state"] == "RUNNING"
    assert server.call_tool("run-prepared-operation", {"job": prepared.job})["isError"] is True
    assert calls == ["http"] and prepared.launches == []


def test_native_subject_cannot_switch_prepared_candidate(prepared, monkeypatch):
    b = prepared.bridge()
    monkeypatch.setattr(b.claude, "status", lambda: pytest.fail("wrong selection must refuse before auth or launch"))
    with pytest.raises(CS.Refused) as exc:
        b.claude.submit("wrong", "run", subject={"product": prepared.subject["product"], "candidate": None})
    assert exc.value.code == "WRONG_CANDIDATE"


def test_acceptance_is_durable_before_dispatch_and_restart_never_retries_missing_executor(prepared, monkeypatch):
    b = prepared.bridge()
    monkeypatch.setattr(b, "_run_prepared", lambda *a: None)  # process lost after acceptance, before executor entry
    status, rec = b.submit_prepared({}, b.prepared_status()["descriptor_sha256"])
    assert status == 202 and prepared.launches == []
    fresh = prepared.bridge()
    recovered = fresh.request(rec["request_id"])
    assert recovered["envelope"]["state"] == "UNKNOWN"
    assert cat(recovered["envelope"]) == "TRANSPORT_UNKNOWN_OUTCOME"
    assert fresh.prepared_status()["request"] == recovered
    assert run(fresh)[1] == recovered
    assert prepared.launches == [] and not prepared.receipt.exists()


def test_partial_acceptance_receipt_is_unknown_and_never_retried(prepared):
    b = prepared.bridge()
    path = b.prepared.acceptance_path()
    path.parent.mkdir(parents=True)
    path.write_text('{"state":')
    recovered = b.request(b.prepared.request_id)
    assert cat(recovered["envelope"]) == "TRANSPORT_UNKNOWN_OUTCOME"
    assert run(b)[1] == recovered
    assert prepared.launches == []


def test_unreadable_executor_receipt_never_claims_nothing_was_accepted(prepared):
    b = prepared.bridge()
    prepared.receipt.parent.mkdir(parents=True)
    prepared.receipt.write_text('{"job":')
    recovered = run(b)[1]
    assert cat(recovered["envelope"]) == "TRANSPORT_UNKNOWN_OUTCOME"
    assert "nothing was accepted" not in recovered["envelope"]["summary"]
    status = b.prepared_status()
    assert cat(status["job"]) == "TRANSPORT_UNKNOWN_OUTCOME"
    assert "nothing was accepted" not in status["job"]["summary"]
    assert prepared.launches == []


def test_reconnect_updates_when_executor_receipt_arrives_after_acceptance(prepared, monkeypatch):
    from factory.ops import operations as OPS
    entered, release = threading.Event(), threading.Event()
    original = OPS.B.run_repair
    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)
    monkeypatch.setattr(OPS.B, "run_repair", delayed)
    first = prepared.bridge()
    try:
        _, rec = first.submit_prepared({}, first.prepared_status()["descriptor_sha256"])
        assert entered.wait(5)
        reconnect = prepared.bridge()
        assert cat(run(reconnect)[1]["envelope"]) == "TRANSPORT_UNKNOWN_OUTCOME"
    finally:
        release.set()
    first.requests[rec["request_id"]]["_done"].wait(5)
    assert reconnect.request(rec["request_id"])["envelope"]["stage"] == "AWAITING_VERIFICATION"
    assert reconnect.prepared_status()["request"]["envelope"]["stage"] == "AWAITING_VERIFICATION"
    assert len(prepared.launches) == 1


def test_recorded_preflight_refusal_is_not_retried_after_restart(prepared, monkeypatch):
    from factory.ops import operations as OPS
    monkeypatch.setattr(OPS.B, "capacity", lambda *a: {"ok": False, "why": "fixture disk shortage"})
    _, first = run(prepared.bridge())
    assert cat(first["envelope"]) == "RESOURCE_SHORTAGE"
    monkeypatch.setattr(OPS.B, "capacity", lambda *a: pytest.fail("same accepted descriptor must not retry after restart"))
    assert run(prepared.bridge())[1] == first


@pytest.mark.parametrize("field", ["schema", "request_id", "operation", "args_sha256", "operation_id", "envelope"])
def test_recovery_does_not_trust_malformed_completed_request(prepared, monkeypatch, field):
    from factory.ops import operations as OPS
    monkeypatch.setattr(OPS.B, "capacity", lambda *a: {"ok": False, "why": "fixture disk shortage"})
    b = prepared.bridge()
    run(b)
    path = b.prepared.acceptance_path()
    saved = json.loads(path.read_text())
    if field == "schema":
        saved["schema"] = "unrelated/1"
    else:
        saved["request"][field] = "wrong"
    path.write_text(json.dumps(saved))
    fresh = prepared.bridge()
    recovered = run(fresh)[1]
    assert cat(recovered["envelope"]) == "TRANSPORT_UNKNOWN_OUTCOME"
    assert prepared.launches == []


def test_status_read_error_always_disables_run(prepared, monkeypatch):
    b = prepared.bridge()
    prepared.receipt.parent.mkdir(parents=True)
    prepared.receipt.write_text("{}")
    monkeypatch.setattr(b, "_prepared_job", lambda: (_ for _ in ()).throw(ValueError("malformed fixture receipt")))
    status = b.prepared_status()
    assert status["enabled"] is False and "malformed" in status["blocked_reason"]


@pytest.mark.parametrize("changed", ["candidate_sha256", "spec", "method"])
def test_claimed_executor_identity_cannot_relabel_another_job(prepared, changed):
    b = prepared.bridge()
    prepared.receipt.parent.mkdir(parents=True)
    prepared.out.write_bytes(b"unrelated result")
    stale = copy.deepcopy(prepared.job)
    if changed == "candidate_sha256":
        stale[changed] = "f" * 64
    elif changed == "spec":
        stale[changed]["mutable_scope"] = [{"component": "everything", "rows": "all", "data_types": ["positions"]}]
    else:
        stale[changed] = "different_method"
    stale.update(operation_id=b.prepared.operation_id, request_id=b.prepared.request_id)
    prepared.receipt.write_text(json.dumps({"job": stale, "state": "AWAITING_VERIFICATION", "output_path": str(prepared.out), "output_sha256": hashlib.sha256(prepared.out.read_bytes()).hexdigest()}))
    status = b.prepared_status()
    assert status["job"]["state"] == "UNKNOWN" and cat(status["job"]) == "WRONG_CANDIDATE"
    assert status["job"]["candidate"]["sha256"] != "f" * 64
    assert run(b)[1]["envelope"]["state"] == "UNKNOWN"
    assert prepared.launches == []


def test_ownership_handback_during_epoch_claim_prevents_dispatch(prepared, monkeypatch):
    from factory.ops import ownership as OWN
    original = OWN.claim_epoch
    def handback(*args, **kwargs):
        declare(prepared.repo)
        return original(*args, **kwargs)
    monkeypatch.setattr(OWN, "claim_epoch", handback)
    _, record = run(prepared.bridge())
    assert cat(record["envelope"]) == "CAPABILITY_UNAVAILABLE"
    assert prepared.launches == [] and not prepared.receipt.exists()


def test_recovered_output_must_be_the_descriptors_output(prepared):
    b = prepared.bridge()
    prepared.receipt.parent.mkdir(parents=True)
    other = prepared.repo / "another-output.blend"
    other.write_bytes(b"other output")
    job = {**prepared.job, "operation_id": b.prepared.operation_id, "request_id": b.prepared.request_id}
    prepared.receipt.write_text(json.dumps({"job": job, "state": "AWAITING_VERIFICATION", "output_path": str(other), "output_sha256": hashlib.sha256(other.read_bytes()).hexdigest()}))
    assert cat(b.prepared_status()["job"]) == "WRONG_CANDIDATE"
    assert prepared.launches == []


def test_real_local_http_prepared_route_uses_same_service_and_get_is_read_only(prepared):
    import http.client
    server, b = service.serve(prepared.repo, 0, session="fixture", prepared_operation=prepared.descriptor)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    native = MCP.Server(prepared.repo, bridge_url="http://127.0.0.1:%s" % port, prepared_sha256=b.prepared_status()["descriptor_sha256"])
    try:
        c = http.client.HTTPConnection("127.0.0.1", port)
        c.request("GET", "/prepared-operation", headers={"X-AF-Ops-Bridge": "1"})
        response = c.getresponse()
        assert response.status == 200 and json.loads(response.read())["enabled"] is True
        assert prepared.launches == []
        record = native.call_tool("run-prepared-operation", {})["structuredContent"]
        b.requests[record["request_id"]]["_done"].wait(5)
        assert len(prepared.launches) == 1
        assert native.call_tool("run-prepared-operation", {})["structuredContent"]["request_id"] == record["request_id"]
        assert len(prepared.launches) == 1
        c.close()
    finally:
        server.shutdown()
        server.server_close()


def test_http_native_cancel_reports_factory_work_continues(prepared):
    import http.client
    from types import SimpleNamespace
    entered, release = threading.Event(), threading.Event()
    prepared.during = lambda: (entered.set(), release.wait(10))
    native = SimpleNamespace(cancel=lambda rid: {"request_id": rid, "state": "CANCELLED"})
    server, b = service.serve(prepared.repo, 0, session="fixture", claude=native, prepared_operation=prepared.descriptor)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        _, rec = b.submit_prepared({}, b.prepared_status()["descriptor_sha256"])
        assert entered.wait(5)
        c = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
        c.request("POST", "/claude/requests/native-request/cancel", "{}", {"X-AF-Ops-Bridge": "1", "Content-Type": "application/json"})
        response = c.getresponse()
        result = json.loads(response.read())
        assert response.status == 200 and result["cancellation_scope"] == "native_claude_only"
        assert result["factory_work"]["request"]["state"] == "RUNNING"
        assert not b.requests[rec["request_id"]]["_done"].is_set()
        c.close()
    finally:
        release.set()
        server.shutdown()
        server.server_close()
    b.requests[rec["request_id"]]["_done"].wait(5)
    assert len(prepared.launches) == 1


def test_an_accepted_request_that_never_launched_is_shown_as_explicitly_resolved_and_still_never_dispatches(prepared, monkeypatch):
    """The bridge stopped after its durable acceptance and before the operation: no launch registration, no executor receipt.  Until somebody resolves it explicitly it
    is UNKNOWN; afterwards Studio shows the recorded resolution.  In neither state is anything inferred about the repair, and the descriptor never dispatches again."""
    from factory.ops import ownership as OWN
    b = prepared.bridge()
    monkeypatch.setattr(b, "_run_prepared", lambda *a: None)
    _, rec = b.submit_prepared({}, b.prepared_status()["descriptor_sha256"])
    fresh = prepared.bridge()
    assert fresh.request(rec["request_id"])["envelope"]["stage"] == "ACCEPTED_OUTCOME_UNKNOWN"
    got = OWN.resolve_request(prepared.repo, rec["request_id"], by="the terminal Lead (fixture)", reason="the bridge process ended before the operation; no executor record exists")
    assert got["state"] == "RESOLVED"
    after = prepared.bridge()
    env = after.request(rec["request_id"])["envelope"]
    assert env["state"] == "REFUSED" and env["stage"] == "RESOLVED_NOT_LAUNCHED" and "never launched" in env["summary"] and "new prepared operation" in env["summary"]
    assert run(after)[1]["envelope"]["stage"] == "RESOLVED_NOT_LAUNCHED"                # submitting the same descriptor again reads the resolution; nothing runs
    assert prepared.launches == [] and not prepared.receipt.exists()


def test_resolution_first_the_queued_dispatch_of_a_resolved_request_never_registers_or_runs(prepared, monkeypatch):
    """Codex review of update 3, order 1.  The request is accepted and its dispatch is held before the launch step; the request is resolved as never launched; the
    original dispatch then resumes.  It must be refused at the launch step: no registration, no launch, no receipt -- also after a bridge restart."""
    from factory.ops import ownership as OWN
    b = prepared.bridge()
    held = []
    real = b._run_prepared
    monkeypatch.setattr(b, "_run_prepared", lambda rec, digest: held.append((rec, digest)))        # accepted; the dispatch thread is parked before it runs
    _, rec = b.submit_prepared({}, b.prepared_status()["descriptor_sha256"])
    assert held and prepared.launches == []
    assert OWN.resolve_request(prepared.repo, rec["request_id"], by="the terminal Lead (fixture)", reason="parked dispatch; no executor record")["state"] == "RESOLVED"
    assert prepared.bridge().request(rec["request_id"])["envelope"]["stage"] == "RESOLVED_NOT_LAUNCHED"
    real(*held[0])                                                        # the original queued dispatch resumes
    env = held[0][0]["envelope"]
    assert env["state"] == "REFUSED" and "explicitly resolved" in env["failure"]["detail"] and "never dispatched" in env["failure"]["detail"]
    assert prepared.launches == [] and not prepared.receipt.exists()
    d = OWN.launch_dir(prepared.repo, prepared.job["product"])
    assert not d.is_dir() or not list(d.glob("*.json"))                   # nothing was registered either
    with OWN.acting_as("studio", "fixture"):                               # and any later dispatch of the same operation, by any path, after a restart: the record is durable
        again = prepared.call("finish-repair", job=prepared.job)
    assert again["state"] == "REFUSED" and "explicitly resolved" in again["failure"]["detail"] and prepared.launches == []


def test_registration_first_a_request_whose_dispatch_took_the_launch_step_cannot_be_resolved(prepared, monkeypatch):
    """Order 2.  The dispatch reaches the launch step first; a resolution attempted while it runs is refused and the job completes under its registration."""
    from factory.ops import operations as OPS, ownership as OWN
    b = prepared.bridge()
    seen, real = [], OPS.B.run_repair

    def run_repair(repo, job):
        seen.append(OWN.resolve_request(prepared.repo, b.prepared.request_id, by="lead", reason="looks stuck"))      # arrives after the launch step, before the writer
        return real(repo, job)
    monkeypatch.setattr(OPS.B, "run_repair", run_repair, raising=False)
    _, rec = run(b)
    assert seen[0]["state"] == "REFUSED" and "launch registration" in seen[0]["why"][0]
    assert rec["envelope"]["stage"] == "AWAITING_VERIFICATION" and len(prepared.launches) == 1
    late = OWN.resolve_request(prepared.repo, rec["request_id"], by="lead", reason="after the fact")
    assert late["state"] == "REFUSED" and OWN.resolved_operation(prepared.repo, rec["operation_id"]) is None             # a finished request has an outcome; nothing is resolved over it
