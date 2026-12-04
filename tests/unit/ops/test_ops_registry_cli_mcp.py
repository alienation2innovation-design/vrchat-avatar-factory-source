"""One registry, two transports: the CLI (tools/af/ops.py) and the MCP stdio server (tools/mcp/factory_ops_server.py) derive their schemas from factory/ops/registry.py and return the SAME
envelope for the same arguments.  The registry also STATES which operations can be resumed or cancelled; each claim is exercised in tests/unit/ops/test_ops_recovery.py and pinned here.
No application is started: the fixtures are those of test_ops_recovery.py (the real launchers with the application stubbed)."""
import io
import json
import sys
import types
from pathlib import Path

import pytest

from factory.ops import envelope as E, operations as OPS, registry
from tests.fixtures.finish_mission import toy
from tests.unit.ops.test_ops_recovery import cat, world  # noqa: F401  (the fixture)
from tools.af import ops as CLI
from tools.mcp import factory_ops_server as S

NAMES = ["context", "approval-readiness", "source-part-scan", "reference-package", "inspect", "finish-repair", "controller-repair", "preservation-verify", "preview-open", "job-status", "storage-status", "job-resume", "job-cancel"]


def test_every_operation_is_registered_with_typed_arguments_and_both_surfaces_list_the_same_schema(capsys):
    ops = registry.operations()
    assert list(ops) == NAMES
    assert [n for n, op in ops.items() if op.mutating] == ["inspect", "finish-repair", "controller-repair", "preview-open", "job-resume"]
    for op in ops.values():
        assert op.summary and all(a.type in registry.TYPES and a.description for a in op.args) and op.args[-1].name == "request_id"
    assert registry.json_schema(ops["finish-repair"])["required"] == ["job"] and registry.json_schema(ops["finish-repair"])["properties"]["job"]["type"] == ["object", "string"]
    assert CLI.main(["list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    tools = {t["name"]: t for t in S.Server(".").tools()}
    assert {o["operation"]: o["arguments"] for o in listed} == {n: t["inputSchema"] for n, t in tools.items()} == {n: registry.json_schema(op) for n, op in ops.items()}
    assert [{k: o[k] for k in ("operation", "mutating", "resume", "cancel")} for o in listed] == registry.capabilities()          # the CLI prints the capability table...
    assert all("Resume: " in t["description"] and "Cancel: " in t["description"] for t in tools.values())                         # ...and every MCP tool description states it


def test_the_registry_states_which_operations_resume_and_which_cancel_and_why_not(world):
    caps = {c["operation"]: c for c in registry.capabilities()}
    assert [n for n, c in caps.items() if c["resume"]["supported"]] == ["inspect", "finish-repair"]             # the two operations that start a job (claims exercised: interruptions (a)-(e))
    assert [n for n, c in caps.items() if c["cancel"]["supported"]] == []                                       # nothing can be cancelled, and every operation says why
    assert all(c["resume"]["how"].strip() and c["cancel"]["how"].strip() for c in caps.values())
    assert "never launched again" in caps["finish-repair"]["resume"]["how"] and "no cancel signal" in caps["finish-repair"]["cancel"]["how"]
    assert "without another Editor run" in caps["inspect"]["resume"]["how"] and "exposes no cancel signal" in caps["inspect"]["cancel"]["how"]
    with pytest.raises(TypeError):                                                                              # a new operation cannot be registered without stating both
        registry.register("x", "s", (), mutating=False)
    with pytest.raises(ValueError):
        registry.register("x", "s", (), mutating=False, resume=(True, ""), cancel=(False, "why"))(lambda repo, args: None)
    done = world.call("finish-repair", job=world.job)                                                           # the cancel answer for a real job is the operation's own stated reason, and it stops nothing
    stop = world.call("job-cancel", operation_id=done["operation_id"])
    assert stop["state"] == "REFUSED" and cat(stop) == "UNSUPPORTED" and caps["finish-repair"]["cancel"]["how"] in stop["failure"]["detail"] and stop["stage"] == "AWAITING_VERIFICATION"
    assert world.call("job-status", operation_id=done["operation_id"])["state"] == "OK" and len(world.launches) == 1
    assert world.call("job-cancel", operation_id="op-nothing")["data"] == {"job_state": "NOT_RECORDED"}


def test_the_documented_resume_and_cancel_table_says_what_the_registry_says():
    doc = (Path(__file__).resolve().parents[3] / "docs" / "FACTORY-OPERATIONS.md").read_text(encoding="utf-8")
    table = doc.split("## Resume and cancel")[1].split("## Reconciliation")[0]
    rows = {name: line for line in table.splitlines() if line.startswith("| `") for name in NAMES if "`%s`" % name in line.split("|")[1]}
    assert sorted(rows) == sorted(NAMES)                                                                        # every operation has a row
    for c in registry.capabilities():
        cells = [x.strip() for x in rows[c["operation"]].split("|")[2:4]]
        assert cells[0].startswith("**yes.**") == c["resume"]["supported"] and cells[1].startswith("**yes.**") == c["cancel"]["supported"], c["operation"]


def test_a_call_in_an_unsupported_form_runs_nothing_and_an_operations_own_bug_is_internal(tmp_path, monkeypatch):
    doc = registry.call(tmp_path, "context", {"avatar": "x", "colour": "red"})
    assert doc["state"] == "REFUSED" and cat(doc) == "UNSUPPORTED" and "colour is not an argument of context" in doc["failure"]["detail"]
    assert "avatar is required" in registry.call(tmp_path, "context", {})["failure"]["detail"]
    assert "owner_epoch must be an integer" in registry.call(tmp_path, "job-resume", {"operation_id": "x", "owner_epoch": "soon"})["failure"]["detail"]
    monkeypatch.setattr(OPS, "_fallback_context", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    doc = registry.call(tmp_path, "context", {"avatar": "x"})
    assert doc["state"] == "FAILED" and cat(doc) == "INTERNAL" and doc["failure"]["detail"] == "RuntimeError: boom" and E.validate(doc) == []


def _mcp_call(server, name, arguments, mid=7):
    return server.handle({"jsonrpc": "2.0", "id": mid, "method": "tools/call", "params": {"name": name, "arguments": arguments}})["result"]


def test_visual_readiness_has_the_same_answer_on_cli_mcp_and_studio(tmp_path, capsys):
    from factory.ops.service import Bridge
    from tests.unit.qa.test_approval_readiness import evidence
    sha, root, _ = evidence(tmp_path)
    (tmp_path / "factory/ops").mkdir(parents=True)
    args = {"product": "test-cat", "sha256": sha, "scope": "forearm"}
    bridge = Bridge(tmp_path, read_only=True)
    for expected in (True, False):
        assert CLI.main(["approval-readiness", "--product", "test-cat", "--sha256", sha,
                         "--scope", "forearm", "--repo", str(tmp_path)]) == 0
        cli = json.loads(capsys.readouterr().out)
        assert cli == _mcp_call(S.Server(tmp_path, read_only=True), "approval-readiness", args)["structuredContent"]
        assert cli == bridge.call("approval-readiness", args)
        assert cli["data"]["approval_request_allowed"] is expected
        assert cli["data"]["diagnostic_viewable"] is True
        if expected:
            (root / "independent.json").unlink()


def test_a_policy_refusal_is_identical_through_the_cli_and_through_mcp(world, capsys):
    bare = json.loads(json.dumps(world.job))
    del bare["spec"]["mutable_scope"]
    path = world.repo / "bare-job.json"
    path.write_text(json.dumps(bare), "utf-8")
    assert CLI.main(["finish-repair", "--job", str(path), "--repo", str(world.repo)]) == 1
    from_cli = json.loads(capsys.readouterr().out)
    res = _mcp_call(S.Server(world.repo), "finish-repair", {"job": str(path)})
    assert res["isError"] is True and json.loads(res["content"][0]["text"]) == res["structuredContent"] == from_cli                # same arguments -> the same envelope, modulo nothing
    assert cat(from_cli) == "POLICY_REFUSED" and from_cli["state"] == "REFUSED" and world.launches == []
    world.job["method"] = "projection_to_source"                                                       # a refusal raised by finish.run_repair itself
    path.write_text(json.dumps(world.job), "utf-8")
    assert CLI.main(["finish-repair", "--job", str(path), "--repo", str(world.repo), "--json"]) == 1
    from_cli = json.loads(capsys.readouterr().out)
    assert _mcp_call(S.Server(world.repo), "finish-repair", {"job": str(path)})["structuredContent"] == from_cli
    assert from_cli["failure"] == {"category": "POLICY_REFUSED", "detail": "method is not allowed for the declared item class and defect"} and world.launches == []


def test_the_cli_exit_code_follows_the_state_and_an_inline_job_is_the_same_operation_as_its_file(world, capsys, monkeypatch):
    path = world.repo / "job.json"
    path.write_text(json.dumps(world.job), "utf-8")
    assert CLI.main(["finish-repair", "--job", str(path), "--repo", str(world.repo)]) == 0                                          # OK
    ran = json.loads(capsys.readouterr().out)
    again = _mcp_call(S.Server(world.repo), "finish-repair", {"job": world.job})                                                    # the object itself, over MCP: the same operation, its recorded outcome
    assert again["structuredContent"] == ran and again["isError"] is False and len(world.launches) == 1
    assert CLI.main(["job-status", "--operation-id", ran["operation_id"], "--repo", str(world.repo)]) == 0
    assert json.loads(capsys.readouterr().out)["stage"] == "AWAITING_VERIFICATION"
    assert CLI.main(["job-status", "--operation_id", "op-none", "--repo", str(world.repo)]) == 1                                    # UNKNOWN
    assert json.loads(capsys.readouterr().out)["state"] == "UNKNOWN"
    monkeypatch.setattr(OPS.B, "host_locks", lambda repo: {"blender": "blender_lock: other"})
    fresh = json.loads(json.dumps(world.job))
    fresh["spec"].update(out_blend=str(world.repairs / "attempt-2.blend"), report=str(world.repairs / "attempt-2.report.json"))
    path.write_text(json.dumps(fresh), "utf-8")
    assert CLI.main(["finish-repair", "--job", str(path), "--repo", str(world.repo)]) == 0                                          # PENDING is not a failure
    assert json.loads(capsys.readouterr().out)["state"] == "PENDING"
    with pytest.raises(SystemExit) as usage:
        CLI.main(["finish-repair", "--repo", str(world.repo)])
    assert usage.value.code == 2


def test_the_stdio_server_speaks_initialize_list_and_call_and_keeps_stdout_for_the_protocol(tmp_path):
    t = toy.make(tmp_path, "toy", [("d-cuff", "cuffs", "gap_mm")])
    lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}},
             {"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
             {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "context", "arguments": {"avatar": t["avatar_id"]}}},
             {"jsonrpc": "2.0", "id": 4, "method": "ping"},
             {"jsonrpc": "2.0", "id": 5, "method": "resources/list"},
             {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "no-such-tool", "arguments": {}}}]
    out = io.StringIO()
    S.serve(io.StringIO("\n".join(json.dumps(m) for m in lines) + "\nnot json\n\n"), out, tmp_path)
    got = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [g.get("id") for g in got] == [1, 2, 3, 4, 5, 6, None]                                       # one answer per request, none for the notification
    assert got[0]["result"]["protocolVersion"] == "2025-03-26" and got[0]["result"]["capabilities"] == {"tools": {"listChanged": False}} and got[0]["result"]["serverInfo"]["name"] == "avatar-factory-ops"
    assert [x["name"] for x in got[1]["result"]["tools"]] == NAMES and all(x["inputSchema"]["type"] == "object" for x in got[1]["result"]["tools"])
    ctx = got[2]["result"]["structuredContent"]
    assert E.validate(ctx) == [] and ctx["state"] == "OK" and ctx["candidate"]["sha256"] == t["sha"] and ctx["stage"] == "NOT_COMPLETE" and got[2]["result"]["isError"] is False
    assert [d["defect_id"] for d in ctx["data"]["open_defects"]] == ["d-cuff"] and {"operation": "finish-repair", "why": "PREPARE_REPAIR d-cuff"} in ctx["next_permitted"]
    assert got[3]["result"] == {} and got[4]["error"]["code"] == -32601 and got[6]["error"]["code"] == -32700
    assert got[5]["result"]["isError"] is True and cat(got[5]["result"]["structuredContent"]) == "UNSUPPORTED"


def test_a_read_only_server_lists_only_what_changes_nothing_and_answers_the_rest_capability_unavailable(world):
    server = S.Server(world.repo, read_only=True)
    assert [t["name"] for t in server.tools()] == ["context", "approval-readiness", "source-part-scan", "reference-package", "preservation-verify", "job-status", "storage-status", "job-cancel"]
    res = _mcp_call(server, "finish-repair", {"job": world.job})
    doc = res["structuredContent"]
    assert res["isError"] is True and doc["state"] == "REFUSED" and cat(doc) == "CAPABILITY_UNAVAILABLE" and world.launches == [] and not Path(world.receipt).exists()
    assert doc["next_permitted"][0]["operation"] == "finish-repair" and "python -m tools.af.ops finish-repair" in doc["next_permitted"][0]["why"]
    assert cat(_mcp_call(server, "job-resume", {"operation_id": "x"})["structuredContent"]) == "CAPABILITY_UNAVAILABLE"            # adopting writes a record: not on a read-only surface
    assert _mcp_call(server, "job-status", {"operation_id": "op-none"})["structuredContent"]["data"] == {"job_state": "NOT_RECORDED"}


def test_the_context_operation_prefers_the_shared_context_module_when_it_is_present(tmp_path, monkeypatch):
    t = toy.make(tmp_path, "toy", [("d-cuff", "cuffs", "gap_mm")])
    own = registry.call(tmp_path, "context", {"avatar": t["avatar_id"], "region": "cuffs"})
    assert own["state"] == "OK" and own["avatar"] == {"product": "toy", "avatar_id": "toy-t1", "tag": "t1"} and own["data"]["region"] == "cuffs" and [e["kind"] for e in own["evidence"]][0] == "ship-pointer"
    assert registry.call(tmp_path, "context", {"avatar": t["avatar_id"], "region": "cuffs", "request_id": "rq-any"}) == own       # a caller's key never changes a read's identity or answer
    fake = types.ModuleType("factory.ops.context")
    fake.get_context = lambda repo, avatar, region=None: {"product": "toy", "avatar_id": avatar, "candidate": {"sha256": "9" * 64, "tag": "t9", "how": "from the shared context module"}, "state": "NOT_COMPLETE",
                                                         "next_permitted": [{"operation": "inspect", "why": "look at the cuffs"}], "extra": {"anything": 1}}
    monkeypatch.setitem(sys.modules, "factory.ops.context", fake)
    doc = registry.call(tmp_path, "context", {"avatar": "toy-t1"})
    assert doc["candidate"] == {"sha256": "9" * 64, "tag": "t9", "how": "from the shared context module"} and doc["next_permitted"] == [{"operation": "inspect", "why": "look at the cuffs"}]
    assert doc["data"]["extra"] == {"anything": 1} and E.validate(doc) == []


def test_storage_status_is_served_by_the_same_registry_and_is_read_only(tmp_path, monkeypatch):
    """The storage budget reaches every interface through the one registry: read-only (allowed on the read-only bridge), the level is the stage, a shortage is
    carried in the stage, the summary and data.shortage without the read itself failing, and an unreadable budget is UNKNOWN rather than OK."""
    from factory import storage as ST
    fake = {"schema": ST.SCHEMA, "level": "EXPOSED", "launch_ok_for_need": True, "why": "disk 24.0 GB free; EXPOSED: external writers may still take 43.0 GB", "free_gb": 24.0, "external": {}, "reservations": {"live": [], "stale": []}, "growth": {}}
    monkeypatch.setattr(ST, "status", lambda repo, record=False, need_gb=0.0: dict(fake))
    doc = registry.call(tmp_path, "storage-status", {}, read_only=True)
    assert doc["state"] == "OK" and doc["stage"] == "EXPOSED" and doc["failure"] is None and doc["data"]["free_gb"] == 24.0 and doc["next_permitted"]
    monkeypatch.setattr(ST, "status", lambda repo, record=False, need_gb=0.0: {**fake, "level": "LOW", "launch_ok_for_need": False, "why": "disk 12.0 GB free < floor 20 + estimated run peak 3.0 GB"})
    low = registry.call(tmp_path, "storage-status", {"need_gb": 3}, read_only=True)
    assert low["state"] == "OK" and low["stage"] == "LOW" and low["failure"] is None and low["data"]["shortage"] is True and "could NOT start" in low["summary"]
    monkeypatch.setattr(ST, "status", lambda *a, **k: (_ for _ in ()).throw(OSError("unreadable")))
    assert registry.call(tmp_path, "storage-status", {}, read_only=True)["state"] == "UNKNOWN"
