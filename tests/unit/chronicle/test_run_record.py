"""The launcher-boundary recorder (factory.chronicle.run_record) and the declared-coordinator guard (factory.chronicle.writer.coordinating_refusal)."""
import json
import subprocess
from pathlib import Path

import pytest

from factory.chronicle import run_record as RR
from factory.chronicle import writer as W
from factory.chronicle.writer import Chronicle


def git(cwd, *a):
    subprocess.run(["git", "-C", str(cwd), *a], check=True, capture_output=True)


def make_repo(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    git(main, "init", "-q")
    git(main, "config", "user.email", "t@t")
    git(main, "config", "user.name", "t")
    (main / "contracts" / "pipeline").mkdir(parents=True)
    (main / "contracts" / "pipeline" / "lord-z-components.json").write_text(json.dumps({"tasks": [{"task_id": "r15-torso-back-pelvis"}, {"task_id": "r15-neck-shoulders"}]}))
    (main / "README").write_text("x")
    git(main, "add", "-A")
    git(main, "commit", "-q", "-m", "init")
    c = Chronicle(main, "lord-z")
    c.append("decided", actor_type="gary", status="REPORTED", logical_key="d:universal",
             user_quote="Apply this direction to every Lord Z visible-region writer.",
             evidence_path="chronicle/lord-z/evidence/d-universal.txt",
             scope="every Lord Z visible-region writer",
             decision={"scope": "every Lord Z visible-region writer", "verdict": "DIRECTION"})
    return main


def test_run_started_is_appended_and_read_back_with_the_decisions(tmp_path):
    main = make_repo(tmp_path)
    rec = RR.require_run_started(main, region="torso-back-pelvis", stage="s", candidate="c.blend", task_id="r15-torso-back-pelvis", authority_resolver=lambda *_a, **_k: {"glb_sha256": "a" * 64})
    assert rec["read_back"] and rec["event"]["event_type"] == "run_started" and rec["decisions"]
    assert any(e["event_id"] == rec["event"]["event_id"] for e in Chronicle(main, "lord-z").read())


def test_region_outside_every_cited_scope_stops_before_any_launch(tmp_path):
    main = make_repo(tmp_path)
    before = len(Chronicle(main, "lord-z").read())
    with pytest.raises(RR.RunRefused):
        RR.require_run_started(main, region="not-a-region", stage="s", candidate="c.blend", authority_resolver=lambda *_a, **_k: {"glb_sha256": "a" * 64})
    assert len(Chronicle(main, "lord-z").read()) == before          # a refused run records nothing


def test_no_governing_event_means_no_run(tmp_path):
    main = make_repo(tmp_path)
    (main / "chronicle" / "lord-z" / "events.jsonl").write_text("")
    with pytest.raises(RR.RunRefused):
        RR.require_run_started(main, region="torso-back-pelvis", stage="s", candidate="c.blend", authority_resolver=lambda *_a, **_k: {"glb_sha256": "a" * 64})


def test_missing_source_authority_refuses_before_run_started_append(tmp_path):
    main = make_repo(tmp_path)
    before = len(Chronicle(main, "lord-z").read())

    def refused(*_a, **_k):
        from factory.source_authority import SourceAuthorityRefused
        raise SourceAuthorityRefused("no approved Meshy body")

    with pytest.raises(RR.RunRefused, match="source authority.*no approved Meshy body"):
        RR.require_run_started(main, region="torso-back-pelvis", stage="s", candidate="c.blend", authority_resolver=refused)
    assert len(Chronicle(main, "lord-z").read()) == before


def test_superseded_decisions_do_not_govern():
    assert not RR.covers({"event_type": "decided", "status": "SUPERSEDED", "scope": "every Lord Z visible-region writer"}, "torso-back-pelvis")
    assert RR.covers({"event_type": "decided", "status": "REPORTED", "scope": "torso-back-pelvis only"}, "torso-back-pelvis")
    assert not RR.covers({"event_type": "note", "scope": "every Lord Z visible-region writer"}, "torso-back-pelvis")


def test_a_failed_recorder_stops_the_run_writer_boundary(tmp_path):
    from factory.avatar import writer_progress as WP
    touched = []
    hooks = {k: (lambda *a, **k2: touched.append(k) or None) for k in ("spawn_window", "release_viewers", "blender_processes", "spawn_writer")}

    def refuse(*a, **k):
        raise RR.RunRefused("no recorder")

    with pytest.raises(RR.RunRefused):
        WP.run_visible_writer(repo_root=tmp_path, product="lord-z", candidate_name="x", writer_cmd=["python", "-c", "0"], progress_dir=tmp_path / "p", input_path=tmp_path / "in", stage="s", operation="op", output_path=None,
                              launch={"profile": "torso", "task_id": "r15-torso-back-pelvis"}, launch_gate=lambda r, l: None, run_gate=refuse, hooks=hooks)
    assert touched == [] and not (tmp_path / "p").exists()


def test_linked_worktree_may_record_only_when_declared_and_extending_the_main_history(tmp_path):
    main = make_repo(tmp_path)
    wt = tmp_path / "wt"
    git(main, "worktree", "add", "-q", str(wt), "-b", "lane")
    c = Chronicle(wt, "lord-z")
    assert W.is_linked_worktree(wt)
    with pytest.raises(W.ChronicleError):                                       # undeclared: refused, as designed
        c.append("note", actor_type="lead", status="REPORTED", logical_key="n:1")
    (wt / "chronicle").mkdir(exist_ok=True)
    (wt / "chronicle" / "COORDINATING_CHECKOUT.json").write_text(json.dumps({"checkout": str(wt), "reason": "test"}))
    wrong = json.dumps({"checkout": str(tmp_path / "elsewhere"), "reason": "test"})
    (wt / "chronicle" / "COORDINATING_CHECKOUT.json").write_text(wrong)
    with pytest.raises(W.ChronicleError):                                       # names another checkout: refused
        c.append("note", actor_type="lead", status="REPORTED", logical_key="n:2")
    (wt / "chronicle" / "COORDINATING_CHECKOUT.json").write_text(json.dumps({"checkout": str(wt), "reason": "test"}))
    (wt / "chronicle" / "lord-z").mkdir(parents=True, exist_ok=True)
    (wt / "chronicle" / "lord-z" / "events.jsonl").write_text("")               # the worktree's copy is NOT an extension of the main checkout's: refused
    with pytest.raises(W.ChronicleError):
        c.append("note", actor_type="lead", status="REPORTED", logical_key="n:3")
    (wt / "chronicle" / "lord-z" / "events.jsonl").write_bytes((main / "chronicle" / "lord-z" / "events.jsonl").read_bytes())
    ev, created = c.append("note", actor_type="lead", status="REPORTED", logical_key="n:4")        # declared + extends the main history: allowed
    assert created
    main_before = (main / "chronicle" / "lord-z" / "events.jsonl").read_bytes()
    assert len((wt / "chronicle" / "lord-z" / "events.jsonl").read_bytes()) > len(main_before)
    assert (main / "chronicle" / "lord-z" / "events.jsonl").read_bytes() == main_before          # the main checkout is never written
