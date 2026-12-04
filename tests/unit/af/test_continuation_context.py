"""Continuation consumes live authority and exact bytes, never an old queue binding."""
import json
from pathlib import Path
import pytest

from tools.af import session_brief as SB
from factory.recipes import learning as L


def test_json_mode_is_one_document_even_when_project_is_unknown(tmp_path):
    import io
    out = io.StringIO()
    rc = SB.main(["--repo", str(tmp_path), "--avatar", "missing", "--json"], out=out, env={})
    doc = json.loads(out.getvalue())
    assert rc == 1 and doc["errors"]
    assert "mission" in doc


def test_invalid_mission_never_supplies_a_current_candidate(tmp_path):
    for state in ("MISMATCH", "AMBIGUOUS", "NO_ACTIVE_MISSION"):
        assert L.current_candidate(tmp_path, "p", mission={
            "status": state, "product": "p", "candidate": {"sha256": "a" * 64}}) is None


def test_json_hook_reports_broken_retained_memory_in_one_document(tmp_path, monkeypatch):
    import io
    from factory.avatar import active_mission as AM
    monkeypatch.setattr(AM, "derive", lambda *a, **k: {"status": "NO_ACTIVE_MISSION"})
    monkeypatch.setattr(SB.AP, "resolve_active", lambda *a, **k: {"product": "p", "how": "explicit"})
    monkeypatch.setattr(SB.R, "retrieve_for", lambda *a, **k: {"own": []})
    cap = tmp_path / "contracts/recipes/capabilities/software-capabilities.json"
    cap.parent.mkdir(parents=True)
    cap.write_text(json.dumps({"entries": [{"disposition": "qualification_needed"}]}))
    out = io.StringIO()
    rc = SB.main(["--repo", str(tmp_path), "--avatar", "p", "--hook", "--json"], out=out, env={})
    doc = json.loads(out.getvalue())
    assert rc == 0 and doc["errors"]
    assert doc["retained"] is None


def test_continuation_surfaces_bound_runtime_history_without_inheriting_a_verdict(tmp_path, monkeypatch):
    from tools.af import continuation as C
    import hashlib
    source = tmp_path / "source.blend"
    source.write_bytes(b"unchanged candidate")
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    ship = tmp_path / "avatar-projects/p/ship"
    ship.mkdir(parents=True)
    for tag, parent in (("a", None), ("b", "a")):
        (ship / f"SHIP-CANDIDATE-{tag}.json").write_text(json.dumps({
            "current": str(source), "current_sha256": sha, "succeeds": {"tag": parent}}))
    observation = {"schema": "af-runtime-observation/1", "candidate": "p-ship-a", "status": "reported wrist failure", "bundle_sha256": "b" * 64}
    (ship / "a-runtime-observation.json").write_text(json.dumps(observation))
    (ship / "unrelated-runtime-observation.json").write_text(json.dumps({**observation, "candidate": "p-ship-unrelated"}))
    mission = {"status": "CURRENT", "product": "p", "candidate": {"sha256": sha}}
    monkeypatch.setattr(C.AM, "derive", lambda *a, **k: mission)
    monkeypatch.setattr(C.FIN, "finish_status", lambda *a, **k: {"state": "NOT_COMPLETE", "next_actions": [{"action": "VERIFY_REGION_MECHANICS", "dispatchable": False}]})
    result = C.snapshot(tmp_path, "p")
    assert result["candidate"]["tag"] == "b"
    assert result["state"] == "LEAD_WORK_AVAILABLE"
    assert len(result["runtime_history"]) == 1
    assert result["runtime_history"][0]["candidate"] == "p-ship-a"
    assert result["runtime_history"][0]["applies_to_current_candidate"] is False
    assert result["next_actions"][0]["dispatchable"] is False
    source.write_bytes(b"changed after record")
    assert C.snapshot(tmp_path, "p")["state"] == "CONTEXT_UNVERIFIED"


def test_unresolved_authority_does_not_call_finish_or_resolve_latest(tmp_path, monkeypatch):
    from tools.af import continuation as C
    monkeypatch.setattr(C.AM, "derive", lambda *a, **k: {"status": "MISMATCH", "problems": ["stale target"]})
    monkeypatch.setattr(C.FIN, "finish_status", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not derive finish")))
    result = C.snapshot(tmp_path, "p")
    assert result["state"] == "CONTEXT_UNVERIFIED" and not result["next_actions"]


def test_return_to_earlier_blend_bytes_uses_transitive_successor(tmp_path):
    ship = tmp_path / "avatar-projects/p/ship"
    ship.mkdir(parents=True)
    for tag, sha, parent in (("a", "a" * 64, None), ("b", "b" * 64, "a"), ("c", "a" * 64, "b")):
        (ship / f"SHIP-CANDIDATE-{tag}.json").write_text(json.dumps({
            "current_sha256": sha, "succeeds": {"tag": parent}}))
    assert L._candidate_tag(tmp_path, "p", "a" * 64) == "c"
    mission = {"status": "CURRENT", "product": "p", "candidate": {"sha256": "a" * 64}}
    assert L.current_candidate(tmp_path, "p", mission=mission)["tag"] == "c"
    # The same records with a cyclic parent are not an order.
    p = ship / "SHIP-CANDIDATE-a.json"
    doc = json.loads(p.read_text())
    doc["succeeds"] = {"tag": "c"}
    p.write_text(json.dumps(doc))
    assert L._candidate_tag(tmp_path, "p", "a" * 64) is None


@pytest.mark.parametrize("shared_bytes", [True, False, "mixed"])
def test_forked_candidate_is_not_selected_by_filename(tmp_path, monkeypatch, shared_bytes):
    from tools.af import continuation as C
    import hashlib
    source = tmp_path / "source.blend"
    source.write_bytes(b"candidate")
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    later = tmp_path / "later.blend"
    later.write_bytes(b"successor")
    later_sha = hashlib.sha256(later.read_bytes()).hexdigest()
    ship = tmp_path / "avatar-projects/p/ship"
    ship.mkdir(parents=True)
    for tag, parent in (("a", None), ("b", "a"), ("c", "a")):
        same = tag == "a" or shared_bytes is True or (shared_bytes == "mixed" and tag == "c")
        (ship / f"SHIP-CANDIDATE-{tag}.json").write_text(json.dumps({
            "current": str(source if same else later), "current_sha256": sha if same else later_sha,
            "succeeds": {"tag": parent}}))
    mission = {"status": "CURRENT", "product": "p", "candidate": {"sha256": sha}}
    monkeypatch.setattr(C.FIN, "finish_status", lambda *a, **k: {"state": "NOT_COMPLETE", "next_actions": []})
    result = C.snapshot(tmp_path, "p", mission=mission)
    assert result["state"] == "CONTEXT_UNVERIFIED"
    assert not result["next_actions"]
    # A disposition removes a rejected sibling from consideration, not history.
    p = ship / "SHIP-CANDIDATE-c.json"
    doc = json.loads(p.read_text())
    doc["lead_disposition"] = {"state": L.NOT_RETAINED}
    p.write_text(json.dumps(doc))
    result = C.snapshot(tmp_path, "p", mission=mission)
    assert result["candidate"]["tag"] == "b"
    assert not result["errors"]
