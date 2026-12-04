"""Broker lifecycle on real (throwaway) git repos: fresh-claim prepare,
pinned-environment jobs, diff-scope finish, own-resource-only cleanup,
handshake visibility. No Blender, no canonical repo mutation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import broker
import manifest as af
from factory.gitenv import git_env


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=af-test",
         "-c", "user.email=af@test", *args],
        capture_output=True, text=True, timeout=60,
        env=git_env())
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "specs").mkdir(parents=True)
    (repo / "specs" / "input.json").write_text('{"seed": 1}\n',
                                               encoding="utf-8")
    (repo / "tracked.txt").write_text("hello\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def make_task(repo: Path, task_id: str = "af-test-task") -> dict:
    base = _git(repo, "rev-parse", "HEAD")
    input_hash = __import__("hashlib").sha256(
        (repo / "specs" / "input.json").read_bytes()).hexdigest()
    m = {
        "schema_version": "af-task-0.1.0",
        "task_id": task_id,
        "milestone": "AF-A0B-TEST",
        "role": "candidate-worker",
        "status": "assigned",
        "base_sha": base,
        "branch": f"agents/{task_id}",
        "worktree_path": f"worktrees/{task_id}",
        "owned_paths": [f"builds/_agents/{task_id}/",
                        f"worker-report/{task_id}/"],
        "forbidden_paths": [],
        "input_artifact_hashes": {"specs/input.json": input_hash},
        "output_namespace": f"builds/_agents/{task_id}/",
        "required_outputs": [f"builds/_agents/{task_id}/result.json"],
        "required_tests": [],
        "canonical_write": False,
        "completion_commit": None,
        "created_resources": [],
        "qa_status": "pending",
        "integration_status": "pending",
    }
    tasks = broker.tasks_dir(repo)
    tasks.mkdir(parents=True, exist_ok=True)
    (tasks / f"{task_id}.json").write_text(
        json.dumps(m, indent=2) + "\n", encoding="utf-8")
    return m


@pytest.fixture()
def repo(tmp_path):
    return make_repo(tmp_path)


# ---- validate / prepare --------------------------------------------------

def test_validate_reports_all_problems_before_any_mutation(repo):
    m = make_task(repo)
    assert broker.validate_task("af-test-task", repo) == []
    # a stale (non-ancestor) base is refused up front
    _git(repo, "checkout", "-q", "-b", "side")
    (repo / "side.txt").write_text("s\n", encoding="utf-8")
    _git(repo, "add", "side.txt")
    _git(repo, "commit", "-q", "-m", "side")
    side = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "main")
    m["base_sha"] = side
    (broker.tasks_dir(repo) / "af-test-task.json").write_text(
        json.dumps(m, indent=2) + "\n", encoding="utf-8")
    problems = broker.validate_task("af-test-task", repo)
    assert any("stale" in p for p in problems)
    assert not (repo / "worktrees").exists()


def test_prepare_creates_worktree_branch_state_and_marker(repo):
    m = make_task(repo)
    state = broker.prepare("af-test-task", repo)
    assert state["status"] == "prepared"
    assert (repo / "worktrees/af-test-task/specs/input.json").is_file()
    assert _git(repo, "rev-parse", "refs/heads/agents/af-test-task") \
        == m["base_sha"]
    on_disk = broker.read_state(m, repo)
    assert {r["type"] for r in on_disk["resources"]} == {
        "output_namespace", "worktree", "branch", "task_marker"}
    marker = af.read_task_marker(m, repo)
    assert marker["task_id"] == "af-test-task" and marker["pid"] > 0


def test_prepare_is_a_fresh_claim_only(repo):
    make_task(repo)
    broker.prepare("af-test-task", repo)
    with pytest.raises(broker.BrokerError, match="already exists"):
        broker.prepare("af-test-task", repo)


def test_prepare_refuses_mismatched_input_hashes(repo):
    m = make_task(repo)
    m["input_artifact_hashes"]["specs/input.json"] = "0" * 64
    (broker.tasks_dir(repo) / "af-test-task.json").write_text(
        json.dumps(m, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(broker.BrokerError, match="input artifact hashes"):
        broker.prepare("af-test-task", repo)
    assert broker.read_state(m, repo)["status"] == "failed"


def test_validate_rejects_namespace_collision_with_committed_task(repo):
    make_task(repo, "af-test-task")
    other = make_task(repo, "af-other-task")
    other["output_namespace"] = "builds/_agents/af-test-task/"
    other["owned_paths"] = ["builds/_agents/af-test-task/"]
    other["required_outputs"] = []
    (broker.tasks_dir(repo) / "af-other-task.json").write_text(
        json.dumps(other, indent=2) + "\n", encoding="utf-8")
    problems = broker.validate_task("af-other-task", repo)
    assert any("output_namespace" in p or "overlapping" in p
               for p in problems)


# ---- jobs ----------------------------------------------------------------

def test_run_job_pins_cwd_and_pythonpath_and_captures_logs(repo):
    make_task(repo)
    broker.prepare("af-test-task", repo)
    job = broker.run_job(
        "af-test-task",
        [sys.executable, "-c",
         "import os; print(os.getcwd()); "
         "print(os.environ['PYTHONPATH'].split(os.pathsep)[0])"],
        repo, name="envprobe")
    assert job["exit"] == 0 and job["pid"] > 0
    lines = Path(job["stdout_log"]).read_text(encoding="utf-8").splitlines()
    worktree = str((repo / "worktrees/af-test-task").resolve())
    assert Path(lines[0]).resolve() == Path(worktree)
    assert Path(lines[1]).resolve() == Path(worktree)
    state = broker.read_state(af.load_manifest(
        broker.tasks_dir(repo) / "af-test-task.json"), repo)
    assert state["jobs"][0]["name"] == "envprobe"
    pid_resources = [r for r in state["resources"] if r["type"] == "pid"]
    assert pid_resources
    assert all({"type", "pid"} <= set(r) for r in pid_resources)


def test_run_refuses_unprepared_task(repo):
    make_task(repo)
    with pytest.raises(broker.BrokerError, match="not prepared"):
        broker.run_job("af-test-task", [sys.executable, "-c", "pass"], repo)


def test_job_timeout_is_owned_and_recorded(repo):
    make_task(repo)
    broker.prepare("af-test-task", repo)
    job = broker.run_job(
        "af-test-task",
        [sys.executable, "-c", "import time; time.sleep(60)"],
        repo, name="hang", timeout=2)
    assert job["timed_out"] is True and job["exit"] != 0


def test_blender_job_refuses_missing_script(repo):
    make_task(repo)
    broker.prepare("af-test-task", repo)
    with pytest.raises(broker.BrokerError, match="script not found"):
        broker.blender_job("af-test-task", "no-such-script.py",
                           repo_root=repo)


# ---- finish --------------------------------------------------------------

def _worker_commit(repo: Path, task_id: str, rel: str, content: str) -> str:
    wt = repo / "worktrees" / task_id
    target = wt / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git(wt, "add", "-A")
    _git(wt, "commit", "-q", "-m", f"work: {rel}")
    return _git(wt, "rev-parse", "HEAD")


def test_finish_records_commit_and_output_hashes(repo):
    m = make_task(repo)
    broker.prepare("af-test-task", repo)
    commit = _worker_commit(repo, "af-test-task",
                            "worker-report/af-test-task/r.txt", "in scope\n")
    out = repo / "builds/_agents/af-test-task/result.json"
    out.write_text('{"ok": true}\n', encoding="utf-8")
    completion = broker.finish("af-test-task", repo)
    assert completion["commit"] == commit
    assert set(completion["output_hashes"]) == {
        "builds/_agents/af-test-task/result.json"}
    assert broker.read_state(m, repo)["status"] == "finished"


def test_finish_refuses_out_of_scope_diff(repo):
    m = make_task(repo)
    broker.prepare("af-test-task", repo)
    _worker_commit(repo, "af-test-task", "tracked.txt", "tampered\n")
    (repo / "builds/_agents/af-test-task/result.json").write_text(
        "{}\n", encoding="utf-8")
    with pytest.raises(broker.BrokerError, match="outside owned_paths"):
        broker.finish("af-test-task", repo)
    assert broker.read_state(m, repo)["status"] == "failed"


def test_finish_refuses_dirty_worktree(repo):
    make_task(repo)
    broker.prepare("af-test-task", repo)
    (repo / "worktrees/af-test-task/tracked.txt").write_text(
        "dirty\n", encoding="utf-8")
    with pytest.raises(broker.BrokerError, match="uncommitted"):
        broker.finish("af-test-task", repo)


def test_finish_refuses_missing_required_outputs(repo):
    make_task(repo)
    broker.prepare("af-test-task", repo)
    with pytest.raises(broker.BrokerError, match="required outputs missing"):
        broker.finish("af-test-task", repo)


# ---- cleanup -------------------------------------------------------------

def test_cleanup_removes_worktree_and_branch_keeps_evidence(repo):
    m = make_task(repo)
    broker.prepare("af-test-task", repo)
    broker.run_job("af-test-task", [sys.executable, "-c", "pass"], repo)
    result = broker.cleanup("af-test-task", repo)
    assert {r["resource"]["type"] for r in result["removed"]} == {
        "worktree", "branch"}
    assert not (repo / "worktrees/af-test-task").exists()
    assert _git(repo, "branch", "--list", "agents/af-test-task") == ""
    assert (repo / "builds/_agents/af-test-task/task.state.json").is_file()
    assert broker.read_state(m, repo)["status"] == "cleaned"


def test_cleanup_refuses_while_recorded_process_lives(repo):
    m = make_task(repo)
    broker.prepare("af-test-task", repo)
    state = broker.read_state(m, repo)
    state["resources"].append({"type": "pid", "pid": os.getpid(),
                               "created_utc": "now"})
    broker._write_state(state, m, repo)
    with pytest.raises(broker.BrokerError, match="alive"):
        broker.cleanup("af-test-task", repo)


def test_cleanup_cannot_touch_a_siblings_worktree(repo):
    make_task(repo, "af-test-task")
    make_task(repo, "af-other-task")
    broker.prepare("af-test-task", repo)
    broker.prepare("af-other-task", repo)
    broker.cleanup("af-other-task", repo)
    # the sibling's worktree, branch, state and marker are untouched
    assert (repo / "worktrees/af-test-task").is_dir()
    assert _git(repo, "branch", "--list", "agents/af-test-task") != ""
    a = af.load_manifest(broker.tasks_dir(repo) / "af-test-task.json")
    assert broker.read_state(a, repo)["status"] == "prepared"
    assert af.read_task_marker(a, repo) is not None


def test_cleanup_without_broker_state_is_refused(repo):
    make_task(repo)
    with pytest.raises(broker.BrokerError, match="no broker state"):
        broker.cleanup("af-test-task", repo)


# ---- handshake -----------------------------------------------------------

def test_handshake_sees_live_and_dead_siblings(repo):
    make_task(repo, "af-test-task")
    make_task(repo, "af-other-task")
    broker.prepare("af-test-task", repo)
    broker.prepare("af-other-task", repo)
    # the sibling's marker carries the prepare pid (this test process —
    # alive); a doctored third marker carries a dead pid
    dead_ns = repo / "builds/_agents/af-dead-task"
    dead_ns.mkdir(parents=True)
    (dead_ns / "task.marker.json").write_text(json.dumps({
        "task_id": "af-dead-task", "pid": 999999999,
        "worktree_path": "worktrees/af-dead-task"}), encoding="utf-8")
    seen = broker.handshake("af-test-task", repo)
    by_id = {s["task_id"]: s for s in seen}
    assert by_id["af-other-task"]["alive"] is True
    assert by_id["af-dead-task"]["alive"] is False
    m = af.load_manifest(broker.tasks_dir(repo) / "af-test-task.json")
    assert broker.read_state(m, repo)["sightings"][-1]["seen"]


def test_handshake_and_status_cover_review_namespaces(repo):
    """Regression: markers/state live in each task's output_namespace,
    which may be under builds/_review/ — visibility must come from the
    manifest registry, not a builds/_agents/ glob."""
    make_task(repo, "af-test-task")
    review = make_task(repo, "af-review-task")
    review["output_namespace"] = "builds/_review/pack/X/"
    review["owned_paths"] = ["builds/_review/pack/X/"]
    review["required_outputs"] = []
    (broker.tasks_dir(repo) / "af-review-task.json").write_text(
        json.dumps(review, indent=2) + "\n", encoding="utf-8")
    broker.prepare("af-test-task", repo)
    broker.prepare("af-review-task", repo)
    seen = broker.handshake("af-test-task", repo)
    by_id = {s["task_id"]: s for s in seen}
    assert by_id["af-review-task"]["alive"] is True
    assert {r["task_id"] for r in broker.status(repo)} == {
        "af-test-task", "af-review-task"}


# ---- status --------------------------------------------------------------

def test_status_reads_only_per_task_state_files(repo):
    make_task(repo, "af-test-task")
    make_task(repo, "af-other-task")
    broker.prepare("af-test-task", repo)
    broker.prepare("af-other-task", repo)
    rows = broker.status(repo)
    assert {r["task_id"] for r in rows} == {"af-test-task", "af-other-task"}
    assert all(r["status"] == "prepared" for r in rows)
    only = broker.status(repo, "af-other-task")
    assert len(only) == 1 and only[0]["task_id"] == "af-other-task"
