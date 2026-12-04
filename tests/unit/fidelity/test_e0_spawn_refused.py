"""No E0 lane may be spawned, and refusing late is not refusing.

`require_e0_schedulable` existed before this repair and HAD NO CALLER.
A gate nothing calls is a comment. The doors that actually cut worktrees
and start processes are `broker.prepare`, `broker.run_job` and the wave
preflight, so those are where the refusal goes.

REFUSING BEFORE THE SIDE EFFECTS, NOT AFTER. A guard placed after
`git worktree add` still raises, still reads as working, and has already
created the branch, the worktree and the state file. So every test here
snapshots the surfaces BEFORE and AFTER and requires them identical --
which is what distinguishes a closed door from a loud one.

AND THE FIXTURE IS OTHERWISE LAUNCHABLE. `e0_repo_prepared` has a
registered worktree, a branch, broker state whose manifest_sha256
matches, and the lane's documents in place. If E0 were not the reason
these refuse, something else would be, and the test would pass for the
wrong reason.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "tools" / "af") not in sys.path:
    sys.path.insert(0, str(REPO / "tools" / "af"))

import broker  # noqa: E402
import wave as wavemod  # noqa: E402

from tests.unit.fidelity import e0fixtures  # noqa: E402

TASK_V1 = e0fixtures.TASK_V1
TASK_V2 = e0fixtures.TASK_V2
NS_V2 = e0fixtures.NS_V2


def _surfaces(repo: Path) -> dict:
    """Every surface prepare/run_job could touch."""
    def _git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=str(repo),
                              capture_output=True, text=True).stdout

    ns = repo / NS_V2
    state = ns / "task.state.json"
    jobs = ns / "jobs"
    return {
        "branches": _git("branch", "--list"),
        "worktrees": _git("worktree", "list"),
        "namespace_exists": ns.exists(),
        "state_bytes": state.read_bytes() if state.is_file() else None,
        "jobs_entries": sorted(p.name for p in jobs.iterdir())
                        if jobs.is_dir() else None,
    }


def test_broker_prepare_refuses_an_e0_lane(e0_git_repo: Path) -> None:
    before = _surfaces(e0_git_repo)
    with pytest.raises(broker.BrokerError, match="no durable approval"):
        broker.prepare(TASK_V2, e0_git_repo)
    assert _surfaces(e0_git_repo) == before, (
        "prepare refused but left something behind")


def test_broker_run_job_refuses_and_never_reaches_popen(
        e0_repo_prepared: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The lane here is fully prepared, so nothing else can be the reason."""
    calls: list = []

    def forbidden(*args, **kwargs):
        calls.append(args)
        raise AssertionError("Popen must not be reached")

    # THE SNAPSHOTS BRACKET THE PATCH, not the other way round.
    # `broker.subprocess` IS the global subprocess module, so patching
    # Popen through it also patches `subprocess.run` -- including the
    # `git` calls this test uses to observe the repository. Snapshotting
    # while the trap is armed makes the test spring its own trap.
    before = _surfaces(e0_repo_prepared)
    monkeypatch.setattr(broker.subprocess, "Popen", forbidden)
    try:
        with pytest.raises(broker.BrokerError, match="no durable approval"):
            broker.run_job(TASK_V2, [sys.executable, "-c", "pass"],
                           e0_repo_prepared)
    finally:
        monkeypatch.undo()

    assert calls == [], "a process was started for a quarantined lane"
    assert _surfaces(e0_repo_prepared) == before, (
        "run_job refused but wrote job state or log files first")


def test_the_refusal_names_the_task(e0_git_repo: Path) -> None:
    with pytest.raises(broker.BrokerError) as caught:
        broker.prepare(TASK_V2, e0_git_repo)
    assert TASK_V2 in str(caught.value)


def test_wave_preflight_reports_a_problem_and_does_not_raise(
        e0_repo_prepared: Path) -> None:
    """`lane_preflight` has NO `ok` key. It returns a row whose
    `problems` list is the answer, and inventing a key here would have
    made the test pass against a function that never refused."""
    lane = {"task_id": TASK_V2, "label": "e0"}
    row = wavemod.lane_preflight(lane, e0_repo_prepared, relaunch=False)
    assert "ok" not in row
    assert any("no durable approval" in problem
               for problem in row["problems"]), row["problems"]


def test_e0_is_the_only_preflight_problem(e0_repo_prepared: Path) -> None:
    """A refusal caused by a missing worktree or drifted manifest would
    look identical from outside. It must be E0 and nothing else."""
    lane = {"task_id": TASK_V2, "label": "e0"}
    row = wavemod.lane_preflight(lane, e0_repo_prepared, relaunch=False)
    assert len(row["problems"]) == 1, row["problems"]


def test_a_cutoff_legacy_lane_still_prepares_and_runs(
        legacy_git_repo: Path) -> None:
    """THE CONTROL. If this stops working the repair is an outage, and an
    outage is what gets a guard removed."""
    manifest = json.loads(
        (legacy_git_repo / "agents" / "tasks" / ("%s.json" % TASK_V1))
        .read_text(encoding="utf-8"))
    broker.prepare(TASK_V1, legacy_git_repo)
    state = broker.read_state(manifest, legacy_git_repo)
    assert state is not None and state["status"] == "prepared"

    job = broker.run_job(TASK_V1, [sys.executable, "-c", "print('ok')"],
                         legacy_git_repo)
    assert job["exit"] == 0
