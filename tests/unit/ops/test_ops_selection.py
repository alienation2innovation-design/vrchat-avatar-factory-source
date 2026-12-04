"""Studio selections must read their own evidence, never the open plan's source."""
import json

import pytest

from factory.ops import registry, operations as OPS, claude_session as CS
from factory.avatar import coverage as CV
from tests.fixtures.finish_mission import toy
from tools.mcp.factory_ops_server import Server


@pytest.fixture
def selected(tmp_path):
    t = toy.make(tmp_path, "toy", [("d-cuff", "cuffs", "gap_mm")], obligations=[{"item": "cuffs", "kind": "deformation"}])
    evidence = tmp_path / "parent-measurement.json"
    evidence.write_text(json.dumps({"schema": "af-evidence/1", "type": "MEASUREMENT", "tool": "fixture.measure", "run_utc": "2026-11-05T00:00:00Z",
                                   "subject": {"candidate_sha256": t["sha"], "sources": {}}, "covers": {"cuffs|deformation": {"verdict": "PASS", "measured": {"gap_mm": 0}}}}))
    CV.record(tmp_path, {"product": "toy", "candidate_sha256": t["sha"], "obligation": "cuffs|deformation", "evidence": {"path": str(evidence), "sha256": toy.sha(evidence.read_bytes())}})
    ship = tmp_path / "avatar-projects/toy/ship"
    candidate = tmp_path / "successor.bin"
    candidate.write_bytes(b"successor")
    sha = toy.sha(candidate.read_bytes())
    (ship / "SHIP-CANDIDATE-t2.json").write_text(json.dumps({"current": str(candidate), "current_sha256": sha, "reason": "Unverified experiment; t1 remains the runtime test candidate."}))
    (tmp_path / "manifests/toy-experiment.json").write_text(json.dumps({"provenance": {"master_pointer": "avatar-projects/toy/ship/SHIP-CANDIDATE-t2.json"}}))
    return t, {"product": "toy", "candidate": {"tag": "t2", "sha256": sha}}, candidate


def test_selected_context_uses_successor_evidence_not_parent(selected):
    t, subject, _ = selected
    parent = registry.call(t["repo"], "context", {"avatar": t["avatar_id"]})
    exact = registry.call(t["repo"], "context", {"avatar": "toy-experiment"})
    bound = registry.call(t["repo"], "context", {"avatar": "toy", "selection": subject})
    assert parent["candidate"]["sha256"] != exact["candidate"]["sha256"]
    assert parent["data"]["coverage"]["covered"] == 1
    assert exact["data"]["coverage"]["covered"] == 0
    assert bound["state"] == "OK", bound
    assert bound["candidate"] == exact["candidate"]
    for field in ("coverage", "checklist", "open_defects"):
        assert bound["data"][field] == exact["data"][field]
    assert "runtime test candidate" in bound["data"]["selection"]["reason"]
    assert "not approval" in bound["summary"]


def test_context_rejects_stale_bytes_without_falling_back(selected, monkeypatch):
    t, subject, candidate = selected
    candidate.write_bytes(b"changed after selection")
    monkeypatch.setattr(OPS, "_fallback_context", lambda *a: pytest.fail("must refuse before evidence lookup"))
    result = registry.call(t["repo"], "context", {"avatar": "toy", "selection": subject})
    assert result["state"] == "REFUSED" and result["failure"]["category"] == "WRONG_CANDIDATE"
    assert result["candidate"]["sha256"] is None


def test_context_cannot_relabel_a_producers_wrong_candidate(selected, monkeypatch):
    t, subject, _ = selected
    parent = OPS._fallback_context(t["repo"], t["avatar_id"])
    monkeypatch.setattr(OPS, "_fallback_context", lambda *a: parent)
    result = registry.call(t["repo"], "context", {"avatar": "toy", "selection": subject})
    assert result["state"] == "REFUSED" and result["failure"]["category"] == "WRONG_CANDIDATE"
    assert "data" not in result


def test_request_id_cannot_be_reused_for_a_changed_selection_or_resume(selected):
    t, subject, _ = selected
    sessions = CS.Sessions(t["repo"] / "sessions", read_only_repo=t["repo"])
    sessions.root.mkdir()
    (sessions.root / "once.request.json").write_text(json.dumps({"request_id": "once", "prompt_sha256": toy.sha(b"Read"), "resume": "session-1", "subject": subject}))
    for replacement, resume in (({**subject, "candidate": None}, "session-1"), (subject, "session-2")):
        with pytest.raises(CS.Refused) as error:
            sessions.submit("once", "Read", subject=replacement, resume=resume)
        assert error.value.code == "REQUEST_ID_REUSED"


def test_bound_mcp_cannot_silently_query_old_candidate(selected):
    t, subject, _ = selected
    server = Server(t["repo"], read_only=True, subject=subject)
    result = server.call_tool("context", {"avatar": "toy"})["structuredContent"]
    assert result["candidate"]["sha256"] == subject["candidate"]["sha256"]
    rejected = server.call_tool("context", {"avatar": t["avatar_id"]})["structuredContent"]
    assert rejected["state"] == "REFUSED" and rejected["failure"]["category"] == "WRONG_CANDIDATE"


@pytest.mark.parametrize("change", ["hash", "product", "tag", "path"])
def test_selection_mismatch_is_not_a_new_production_choice(selected, change):
    t, subject, _ = selected
    if change == "product":
        subject["product"] = "other"
    elif change == "path":
        subject["candidate"]["tag"] = "../../elsewhere"
    else:
        subject["candidate"]["sha256" if change == "hash" else "tag"] = "a" * 64 if change == "hash" else "missing"
    result = registry.call(t["repo"], "context", {"avatar": "toy", "selection": subject})
    assert result["state"] == "REFUSED" and result["failure"]["category"] == "WRONG_CANDIDATE"


def test_native_mcp_receives_structured_selection_and_stale_selection_never_launches(selected, monkeypatch):
    t, subject, candidate = selected
    sessions = CS.Sessions(t["repo"] / "sessions", read_only_repo=t["repo"])
    argv = sessions.argv(["claude"], subject=subject)
    config = json.loads(argv[argv.index("--mcp-config") + 1])
    args = config["mcpServers"]["factory"]["args"]
    assert json.loads(args[args.index("--subject") + 1]) == subject
    candidate.write_bytes(b"stale")
    monkeypatch.setattr(sessions, "status", lambda: pytest.fail("stale selection must refuse before authentication or launch"))
    with pytest.raises(CS.Refused) as error:
        sessions.submit("request-1", "read", subject=subject)
    assert error.value.code == "WRONG_CANDIDATE"
    assert not sessions.root.exists()
