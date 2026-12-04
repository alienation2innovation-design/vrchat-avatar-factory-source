"""AF-WAVE one-command fan-out: wave definition, preflight, deterministic
prompt generation, worker command construction, per-lane log separation,
recorded-process identity, own-resource shutdown and overlap arithmetic.

No test opens a terminal, launches Claude, or touches the canonical repo.
The few tests that spawn a real process spawn a STUB launcher, so the
launch path is exercised end to end without a session or a sanction.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import broker
import manifest as af
import wave as W
from factory.gitenv import git_env


WINDOWS_ONLY = pytest.mark.skipif(
    os.name != "nt", reason="the launch path is cmd.exe + gary-dev.cmd")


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
    (repo / "docs").mkdir(parents=True)
    (repo / "docs" / "protocol.md").write_text("rules\n", encoding="utf-8")
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    return repo


def make_task(repo: Path, task_id: str) -> dict:
    base = _git(repo, "rev-parse", "HEAD")
    import hashlib
    m = {
        "schema_version": "af-task-0.1.0",
        "task_id": task_id,
        "milestone": "AF-WAVE-TEST",
        "role": "candidate-worker",
        "status": "assigned",
        "base_sha": base,
        "branch": f"agents/{task_id}",
        "worktree_path": f"worktrees/{task_id}",
        "owned_paths": [f"builds/_agents/{task_id}/",
                        f"factory/{task_id}.py"],
        "forbidden_paths": ["assets/"],
        "input_artifact_hashes": {
            "specs/input.json": hashlib.sha256(
                (repo / "specs" / "input.json").read_bytes()).hexdigest()},
        "output_namespace": f"builds/_agents/{task_id}/",
        "required_outputs": [f"builds/_agents/{task_id}/result.json"],
        "required_tests": [f"python -m pytest tests/{task_id}.py -q"],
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


def stub_launcher(repo: Path, exit_code: int = 0) -> str:
    """A stand-in for gary-dev.cmd: echoes its argv, drains the prompt on
    stdin (proving the prompt was delivered), exits with a chosen code."""
    path = repo / "stub-launcher.cmd"
    path.write_text(
        "@echo off\r\n"
        "echo STUB-ARGV %*\r\n"
        "findstr /r \".*\"\r\n"
        f"exit /b {exit_code}\r\n", encoding="ascii")
    return str(path)


def write_wave(repo: Path, task_ids, wave_id: str = "test-wave",
               launcher: str | None = None, **extra) -> dict:
    waves = W.waves_dir(repo)
    waves.mkdir(parents=True, exist_ok=True)
    (waves / "worker.template.md").write_text(
        "task {{task_id}} role {{role}}\n"
        "cd \"{{worktree_abs}}\"\n"
        "branch {{branch}} base {{base_sha}}\n"
        "python \"{{broker_abs}}\" handshake {{task_id}} "
        "--watch {{handshake_watch}}\n"
        "python \"{{broker_abs}}\" finish {{task_id}}\n"
        "owned {{owned_paths}}\n"
        "forbidden {{forbidden_paths}}\n"
        "tests {{required_tests}}\n"
        "outputs {{required_outputs}}\n"
        "manifest {{manifest_rel}}\n"
        "protocol {{protocol_rel}}\n"
        "namespace {{output_namespace}}\n", encoding="utf-8")
    (waves / "smoke.template.md").write_text(
        "SMOKE {{task_id}}\ncd \"{{worktree_abs}}\"\n"
        "python \"{{broker_abs}}\" handshake {{task_id}} "
        "--watch {{handshake_watch}}\n", encoding="utf-8")
    wave = {
        "schema_version": W.WAVE_SCHEMA_VERSION,
        "wave_id": wave_id,
        "milestone": "AF-WAVE-TEST",
        "project_id": "vrchat-avatar-factory",
        "launcher": launcher or stub_launcher(repo),
        "prompt_template": "agents/waves/worker.template.md",
        "smoke_prompt_template": "agents/waves/smoke.template.md",
        "protocol_doc": "docs/protocol.md",
        "handshake_watch_seconds": 5,
        "smoke_handshake_watch_seconds": 2,
        "stagger_seconds": 0,
        "board_refresh_seconds": 1,
        "lanes": [{"task_id": t, "label": t.upper()} for t in task_ids],
    }
    wave.update(extra)
    (waves / f"{wave_id}.json").write_text(
        json.dumps(wave, indent=2) + "\n", encoding="utf-8")
    return wave


@pytest.fixture(autouse=True)
def _memory_is_not_the_subject_here(monkeypatch):
    """Pin the memory probe so this suite measures SPAWNING, not the host.

    WHY THIS EXISTS. Launch admission now consults live memory per lane,
    which is correct -- and it silently made five tests in this file
    depend on how much RAM the developer's machine happened to have
    free. They failed on a loaded workstation while asserting things
    about worker counts and log files that have nothing to do with
    memory. That is a false red today and, on a bigger machine, a false
    green tomorrow: the same tests would pass while the admission path
    they were never checking went unexercised either way.

    So the probe is pinned to a generous fixed reading for every test in
    this module. Admission itself is not skipped -- `_admits_another`
    runs in full, including the already-started charge -- it is merely
    given a machine that is not the subject of these assertions.

    THE ADMISSION BEHAVIOUR IS NOT LOST. It is covered deliberately, and
    with its own stubbed readings, in `test_launch_admission.py`: zero,
    partial and complete admission across both wait modes.
    """
    from tools.af import frontier
    monkeypatch.setattr(
        frontier, "memory_headroom",
        lambda: {"total_gib": 256.0, "free_gib": 200.0, "load_pct": 20,
                 "commit_free_gib": 200.0})
    return monkeypatch


def test_this_suite_does_not_depend_on_the_hosts_free_memory(monkeypatch):
    """The guard on the fixture above.

    An autouse fixture that quietly stopped matching would put the
    host-dependence straight back without failing anything, so the
    independence is asserted rather than trusted: under the pin, a
    machine with 200 GiB free and one with 0.2 GiB free must admit the
    same number of workers here.
    """
    from tools.af import frontier

    admits_pinned, _ = frontier.memory_admits()
    assert admits_pinned > 4, (
        "the autouse pin is not reaching frontier.memory_admits")

    monkeypatch.setattr(
        frontier, "memory_headroom",
        lambda: {"total_gib": 32.0, "free_gib": 0.2, "load_pct": 99,
                 "commit_free_gib": 0.2})
    starved, why = frontier.memory_admits()
    assert starved == 0 and "floor" in why.lower(), (
        "and the probe must still be able to say no -- a pin that "
        "admitted everything unconditionally would prove nothing")


@pytest.fixture()
def not_a_worker(monkeypatch):
    """An environment that is not inside a wave lane.

    The guard has no bypass flag and no injection point by design — it
    always reads the real environment — so a test that needs to exercise
    the spawn path clears the mark instead of asking the guard to look
    away.

    This used to clear the SANCTION markers, because the guard refused any
    Claude session at all. It does not any more: ADR-028 removed that
    guard's premise, so this suite running inside a Lead session is the
    ORDINARY case rather than something to be worked around.
    """
    monkeypatch.delenv(W.WAVE_WORKER_ENV, raising=False)
    return monkeypatch


@pytest.fixture()
def prepared(tmp_path):
    """A repo with two prepared, disjoint lanes and a wave over them."""
    repo = make_repo(tmp_path)
    ids = ["af-wave-one", "af-wave-two"]
    for t in ids:
        make_task(repo, t)
        broker.prepare(t, repo)
    wave = write_wave(repo, ids)
    return repo, wave, ids


# ---- wave definition -----------------------------------------------------

def test_real_rc1g_wave_a_definition_is_valid_and_excludes_originality():
    root = Path(__file__).resolve().parents[3]
    wave = W.load_wave("rc1g-wave-a", root)
    assert W.validate_wave(wave, root) == []
    assert [lane["task_id"] for lane in wave["lanes"]] == [
        "rc1g-reference-landmarks",
        "rc1g-reference-silhouettes",
        "rc1g-region-parameters",
        "rc1g-reference-comparator",
    ]
    excluded = [x["task_id"] for x in wave.get("excluded", [])]
    assert "rc1g-originality-audit" in excluded


def test_unknown_wave_is_rejected(prepared):
    repo, _, _ = prepared
    with pytest.raises(W.WaveError, match="no wave definition"):
        W.load_wave("no-such-wave", repo)


def test_duplicate_task_in_a_wave_is_rejected(prepared):
    repo, _, ids = prepared
    wave = write_wave(repo, [ids[0], ids[0]], wave_id="dupe")
    problems = W.validate_wave(wave, repo)
    assert any("duplicate" in p for p in problems), problems


def test_overlapping_owned_paths_between_lanes_are_rejected(prepared):
    repo, wave, ids = prepared
    m = af.load_manifest(broker.tasks_dir(repo) / f"{ids[1]}.json")
    m["owned_paths"] = sorted(set(m["owned_paths"]) | {f"factory/{ids[0]}.py"})
    (broker.tasks_dir(repo) / f"{ids[1]}.json").write_text(
        json.dumps(m, indent=2) + "\n", encoding="utf-8")
    report = W.preflight(wave, repo)
    assert not report["ok"]
    assert any("owned_paths" in p or "exclusiv" in p
               for p in report["problems"]), report["problems"]


# ---- preflight -----------------------------------------------------------

def test_preflight_passes_on_freshly_prepared_lanes(prepared):
    repo, wave, _ = prepared
    report = W.preflight(wave, repo)
    assert report["ok"], report
    assert len(report["lanes"]) == 2
    assert all(lane["problems"] == [] for lane in report["lanes"])


def test_unprepared_task_is_rejected(prepared):
    repo, wave, ids = prepared
    make_task(repo, "af-wave-three")
    wave = write_wave(repo, ids + ["af-wave-three"], wave_id="withfresh")
    report = W.preflight(wave, repo)
    assert not report["ok"]
    lane = next(x for x in report["lanes"] if x["task_id"] == "af-wave-three")
    assert any("not prepared" in p for p in lane["problems"]), lane


def test_branch_ahead_of_base_is_rejected_unless_relaunch(prepared):
    repo, wave, ids = prepared
    worktree = repo / "worktrees" / ids[0]
    (worktree / "factory").mkdir(parents=True, exist_ok=True)
    (worktree / "factory" / f"{ids[0]}.py").write_text("x=1\n",
                                                       encoding="utf-8")
    _git(worktree, "add", "-A")
    _git(worktree, "commit", "-q", "-m", "work")

    report = W.preflight(wave, repo)
    lane = next(x for x in report["lanes"] if x["task_id"] == ids[0])
    assert any("ahead of base" in p for p in lane["problems"]), lane
    assert not report["ok"]

    relaunched = W.preflight(wave, repo, relaunch=True)
    lane = next(x for x in relaunched["lanes"] if x["task_id"] == ids[0])
    assert not any("ahead of base" in p for p in lane["problems"]), lane


def test_manifest_drift_after_prepare_is_rejected(prepared):
    repo, wave, ids = prepared
    path = broker.tasks_dir(repo) / f"{ids[0]}.json"
    m = af.load_manifest(path)
    m["notes"] = "edited after prepare"
    path.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
    report = W.preflight(wave, repo)
    lane = next(x for x in report["lanes"] if x["task_id"] == ids[0])
    assert any("drift" in p for p in lane["problems"]), lane


def test_dirty_worktree_is_rejected(prepared):
    repo, wave, ids = prepared
    (repo / "worktrees" / ids[0] / "stray.txt").write_text("s\n",
                                                           encoding="utf-8")
    report = W.preflight(wave, repo)
    lane = next(x for x in report["lanes"] if x["task_id"] == ids[0])
    assert any("uncommitted" in p for p in lane["problems"]), lane


def test_missing_worktree_is_rejected(prepared):
    repo, wave, ids = prepared
    _git(repo, "worktree", "remove", "--force", f"worktrees/{ids[0]}")
    report = W.preflight(wave, repo)
    lane = next(x for x in report["lanes"] if x["task_id"] == ids[0])
    assert any("worktree" in p for p in lane["problems"]), lane


# ---- the security boundary ----------------------------------------------

def test_launch_refuses_inside_a_wave_worker(prepared, not_a_worker):
    """A wave of waves is exponential. That is the part of the old guard
    that was always independently true, and it is now the whole rule."""
    repo, wave, _ = prepared
    not_a_worker.setenv(W.WAVE_WORKER_ENV, "af-w2")
    with pytest.raises(W.WaveError, match="inside a worker"):
        W.launch("test-wave", repo, board=False)


def test_a_sanctioned_session_may_now_launch(prepared, not_a_worker):
    """THE CHANGE, STATED AS ONE ASSERTION.

    Every one of these environments used to refuse a launch outright. The
    guard's premise was that a session launching workers mints sanctions by
    proxy; ADR-028 removed the authority a sanction carried, so there is
    nothing left to launder. One-action fan-out from a Lead is the point.
    """
    repo, wave, _ = prepared
    for key, value in (("GARY_OS_DEV_SESSION", "deadbeef"),
                       ("GARY_OS_MODE", "dev"),
                       ("CLAUDECODE", "1"),
                       ("CLAUDE_CODE_ENTRYPOINT", "cli")):
        not_a_worker.setenv(key, value)
    result = W.launch("test-wave", repo, board=False)
    assert result["workers"], "a Lead session must be able to fan out"


def test_dry_run_is_permitted_anywhere_because_it_spawns_nothing(
        prepared, not_a_worker):
    repo, wave, _ = prepared
    not_a_worker.setenv(W.WAVE_WORKER_ENV, "af-w2")
    result = W.launch("test-wave", repo, dry_run=True, board=False)
    assert result["dry_run"] is True
    assert result["workers"] == []


def test_a_spawned_worker_carries_the_depth_mark():
    """The mark is what makes the guard a LINEAGE check rather than a
    guess. Without it the rule is unenforceable one level down, which is
    the only level that matters."""
    src = Path(W.__file__).read_text(encoding="utf-8")
    assert "WAVE_WORKER_ENV: wave_id" in src, (
        "_spawn must stamp the depth mark on every child")


def test_the_guard_has_no_override(prepared):
    """The refusal must not be reachable-around: no parameter, no flag.

    This used to scan the WHOLE module for the string "--force", and that
    is the mistake the repository keeps re-learning: a text scan matches
    text, not effect. `worker_argv` now passes Cursor's own `--force`
    (allow-unless-denied, without which a writing lane edits nothing and
    reports success anyway), which has nothing to do with this guard, and
    the module-wide scan failed on it.

    What the test is FOR is that `refuse_if_worker` cannot be talked out
    of refusing. So it asks the guard itself, not the file it lives in.
    """
    import inspect
    assert inspect.signature(W.refuse_if_worker).parameters == {}
    assert "env" not in inspect.signature(W.launch).parameters

    guard = inspect.getsource(W.refuse_if_worker)
    assert "--force" not in guard and "skip_guard" not in guard, (
        "the guard itself must carry no bypass")

    src = Path(W.__file__).read_text(encoding="utf-8")
    assert "skip_guard" not in src, "no module-wide bypass switch"

    # And the property itself, which no scan can express: with the worker
    # mark set, the guard raises. There is no argument to pass, so there is
    # nothing to pass that would stop it.
    import pytest as _pytest
    import os as _os
    prior = _os.environ.get(W.WAVE_WORKER_ENV)
    _os.environ[W.WAVE_WORKER_ENV] = "af-w2"
    try:
        with _pytest.raises(Exception):
            W.refuse_if_worker()
    finally:
        if prior is None:
            _os.environ.pop(W.WAVE_WORKER_ENV, None)
        else:
            _os.environ[W.WAVE_WORKER_ENV] = prior


def test_session_markers_survive_as_provenance_not_as_a_gate():
    """They still detect a session, and detecting one no longer refuses
    anything. Kept because a run's record saying who drove it is worth
    having; retired as a gate because it never described a consequence."""
    assert W.sanctioned_session_markers({"CLAUDECODE": "1"}) == ["CLAUDECODE"]
    assert W.sanctioned_session_markers(
        {"PATH": "C:\\", "GARY_OS_MODE": ""}) == []


# ---- prompt generation ---------------------------------------------------

def test_prompt_is_deterministic_and_binds_task_worktree_and_broker(prepared):
    repo, wave, ids = prepared
    m = af.load_manifest(broker.tasks_dir(repo) / f"{ids[0]}.json")
    first = W.build_prompt(wave, m, repo)
    second = W.build_prompt(wave, m, repo)
    assert first == second

    worktree_abs = str((repo / "worktrees" / ids[0]).resolve())
    assert f'cd "{worktree_abs}"' in first
    # the MAIN repo broker, by absolute path, never a worktree-local copy
    assert str((repo / "tools" / "af" / "broker.py").resolve()) in first
    assert f"handshake {ids[0]} --watch 5" in first
    assert f"finish {ids[0]}" in first
    assert f"agents/{ids[0]}" in first
    assert f"builds/_agents/{ids[0]}/" in first
    assert "assets/" in first                      # forbidden paths carried
    assert f"tests/{ids[0]}.py" in first           # required tests carried


def test_prompt_uses_the_windows_path_form_not_a_posix_one(prepared):
    repo, wave, ids = prepared
    m = af.load_manifest(broker.tasks_dir(repo) / f"{ids[0]}.json")
    prompt = W.build_prompt(wave, m, repo)
    cd_lines = [ln for ln in prompt.splitlines() if ln.strip().startswith("cd ")]
    assert cd_lines
    for line in cd_lines:
        assert "\\" in line and not line.strip().startswith("cd /")


def test_unresolved_placeholder_is_a_hard_error():
    with pytest.raises(W.WaveError, match="unresolved"):
        W.render_template("hello {{nope}}", {"task_id": "x"})


def test_smoke_prompt_is_used_in_smoke_mode_and_does_not_run_the_lane(
        prepared):
    repo, wave, ids = prepared
    m = af.load_manifest(broker.tasks_dir(repo) / f"{ids[0]}.json")
    smoke = W.build_prompt(wave, m, repo, smoke=True)
    assert smoke.startswith("SMOKE ")
    assert "--watch 2" in smoke          # the short smoke window
    assert "finish" not in smoke         # never closes a real lane


# ---- command construction -----------------------------------------------

def test_worker_argv_goes_through_the_launcher_and_carries_no_prompt(prepared):
    repo, wave, _ = prepared
    argv = W.worker_argv(wave)
    assert argv[0].lower().endswith("cmd.exe") or argv[0] == "cmd.exe"
    assert argv[1] == "/c"
    assert argv[2] == wave["launcher"]
    assert argv[3] == "vrchat-avatar-factory"
    assert "-p" in argv
    assert "--output-format" in argv and "stream-json" in argv
    # the prompt is NEVER an argument: cmd.exe would mangle % & ^ and newlines
    joined = " ".join(argv)
    assert "cd " not in joined and "\n" not in joined
    # we never bypass the launcher by spawning claude ourselves
    assert not any(a.lower().endswith("claude.exe") for a in argv)


def test_claude_worker_cannot_stall_on_a_permission_dialog(prepared):
    """A worker that blocks on an approval dialog is indistinguishable from a
    worker that is thinking, and NOTHING inside the session can see it -- only
    the human in front of the UI can. `--permission-prompts none` turns that
    invisible stall into a denial in the lane's own stream-json and a non-zero
    exit, so a permission fault is EVIDENCE rather than lost wall-clock.

    It does not replace `--permission-mode bypassPermissions`, which the
    launcher passes; it can only ever deny more than the default `host`.
    """
    repo, wave, _ = prepared
    argv = W.worker_argv(wave)
    assert "--permission-prompts" in argv
    assert argv[argv.index("--permission-prompts") + 1] == "none"


def test_cursor_worker_is_not_given_claude_only_flags(prepared):
    """af-w2 died instantly on `unknown option '--verbose'` because one argv
    shape was emitted for every launcher. `--permission-prompts` is Claude's
    and must never reach cursor-agent."""
    repo, wave, _ = prepared
    cursor = dict(wave)
    cursor["launcher"] = r"C:\Users\x\AppData\Local\cursor-agent\cursor-agent.cmd"
    argv = W.worker_argv(cursor, r"C:\wt")
    assert "--permission-prompts" not in argv
    assert "--verbose" not in argv
    assert "--print" in argv and "--force" in argv


# ---- dry run -------------------------------------------------------------

def test_dry_run_validates_everything_and_creates_no_worker(prepared):
    repo, wave, ids = prepared
    result = W.launch("test-wave", repo, dry_run=True, board=False)
    assert result["ok"] is True
    assert result["workers"] == []
    assert len(result["preflight"]["lanes"]) == 2
    for lane in result["plan"]:
        assert lane["argv"][:2] == ["cmd.exe", "/c"]
        assert Path(lane["prompt_path"]).is_file()
        assert Path(lane["stdout_log"]).name.endswith(".stdout.log")
    # a dry run leaves no process record behind
    assert not (W.wave_root(repo) / "test-wave" / result["run_id"]
                / "wave.json").exists() or result["workers"] == []


def test_dry_run_refuses_and_launches_nothing_when_a_lane_is_bad(prepared):
    repo, wave, ids = prepared
    _git(repo, "worktree", "remove", "--force", f"worktrees/{ids[0]}")
    result = W.launch("test-wave", repo, dry_run=True, board=False)
    assert result["ok"] is False
    assert result["workers"] == []


# ---- launch, logs, process identity -------------------------------------

@WINDOWS_ONLY
def test_launch_spawns_one_worker_per_lane_with_separate_logs(prepared, not_a_worker):
    repo, wave, ids = prepared
    result = W.launch("test-wave", repo, board=False, wait=True)
    assert len(result["workers"]) == 2

    logs = set()
    for worker in result["workers"]:
        out = Path(worker["stdout_log"])
        err = Path(worker["stderr_log"])
        assert out.is_file() and err.is_file()
        logs.add(out)
        logs.add(err)
        assert worker["task_id"] in out.name
        # the prompt really reached the launcher's stdin
        assert "STUB-ARGV" in out.read_text(encoding="utf-8", errors="replace")
        assert worker["task_id"] in out.read_text(encoding="utf-8",
                                                  errors="replace")
    assert len(logs) == 4, "each lane must own its own two log files"


@WINDOWS_ONLY
def test_launch_records_process_identity_and_lifecycle(prepared, not_a_worker):
    repo, wave, ids = prepared
    result = W.launch("test-wave", repo, board=False, wait=True)
    record = json.loads((Path(result["run_dir"]) / "wave.json")
                        .read_text(encoding="utf-8"))
    assert record["wave_id"] == "test-wave"
    for worker in record["workers"]:
        assert isinstance(worker["pid"], int) and worker["pid"] > 0
        assert worker["task_id"] in ids
        assert worker["worktree"].endswith(worker["task_id"])
        assert worker["started_utc"] and worker["ended_utc"]
        assert worker["exit"] == 0
        assert worker["argv"][2] == wave["launcher"]


@WINDOWS_ONLY
def test_worker_failure_is_propagated_not_swallowed(prepared, not_a_worker):
    repo, wave, ids = prepared
    write_wave(repo, ids, wave_id="test-wave",
               launcher=stub_launcher(repo, exit_code=3))
    result = W.launch("test-wave", repo, board=False, wait=True)
    assert result["ok"] is False
    assert all(w["exit"] == 3 for w in result["workers"])
    assert all(w["status"] == "FAILED" for w in result["workers"])


# ---- own-resource shutdown ----------------------------------------------

def test_stop_refuses_a_pid_this_wave_did_not_record(prepared):
    repo, _, ids = prepared
    record = {"wave_id": "test-wave", "run_id": "r",
              "workers": [{"task_id": ids[0], "pid": 4242,
                           "image": "cmd.exe", "exit": None}]}
    allowed, why = W.may_terminate(record, 4242)
    assert allowed, why
    allowed, why = W.may_terminate(record, 9999)
    assert not allowed
    assert "not recorded" in why


def test_stop_never_targets_a_process_by_image_name(prepared):
    src = (Path(W.__file__)).read_text(encoding="utf-8")
    assert "/IM" not in src and "/im" not in src, \
        "termination must use recorded PIDs only, never an image name"
    assert "taskkill" not in src.lower() or "/PID" in src


# ---- broker completion detection ----------------------------------------

def test_completion_is_read_from_broker_state(prepared):
    repo, wave, ids = prepared
    worktree = repo / "worktrees" / ids[0]
    ns = repo / "builds" / "_agents" / ids[0]
    ns.mkdir(parents=True, exist_ok=True)
    (ns / "result.json").write_text('{"ok": true}\n', encoding="utf-8")
    (worktree / "factory").mkdir(parents=True, exist_ok=True)
    (worktree / "factory" / f"{ids[0]}.py").write_text("x=1\n",
                                                       encoding="utf-8")
    _git(worktree, "add", "-A")
    _git(worktree, "commit", "-q", "-m", "work")
    broker.finish(ids[0], repo)

    rows = W.board_rows(wave, repo, {"workers": []})
    row = next(r for r in rows if r["task_id"] == ids[0])
    assert row["broker_status"] == "finished"
    assert row["commit"]
    assert row["status"] == "PASS"


# ---- overlap arithmetic --------------------------------------------------

def test_overlap_is_computed_from_lifecycle_windows():
    windows = [
        {"task_id": "a", "start": "2026-08-28T01:00:00Z",
         "end": "2026-08-28T01:10:00Z"},
        {"task_id": "b", "start": "2026-08-28T01:05:00Z",
         "end": "2026-08-28T01:20:00Z"},
    ]
    result = W.overlaps(windows)
    assert result["overlapping_pairs"] == 1
    assert result["max_overlap_seconds"] == 300.0
    assert result["verdict"] == "ACTUAL TEMPORAL PARALLELISM OBSERVED"


def test_serial_lanes_do_not_count_as_overlap():
    windows = [
        {"task_id": "a", "start": "2026-08-28T01:00:00Z",
         "end": "2026-08-28T01:10:00Z"},
        {"task_id": "b", "start": "2026-08-28T01:10:00Z",
         "end": "2026-08-28T01:20:00Z"},
    ]
    result = W.overlaps(windows)
    assert result["overlapping_pairs"] == 0
    assert "NO OVERLAP" in result["verdict"]


def test_a_lane_with_no_timestamps_is_ignored_rather_than_assumed():
    windows = [
        {"task_id": "a", "start": "2026-08-28T01:00:00Z",
         "end": "2026-08-28T01:10:00Z"},
        {"task_id": "b", "start": None, "end": None},
    ]
    assert W.overlaps(windows)["overlapping_pairs"] == 0


# ---- prepare: N lanes for ONE command ------------------------------------

@pytest.fixture()
def unprepared(tmp_path):
    """A repo with two disjoint lanes AUTHORED but not yet claimed."""
    repo = make_repo(tmp_path)
    ids = ["af-wave-one", "af-wave-two"]
    for t in ids:
        make_task(repo, t)
    wave = write_wave(repo, ids)
    return repo, wave, ids


def _claimed(repo: Path, task_id: str) -> bool:
    return (repo / "worktrees" / task_id).is_dir()


def test_prepare_claims_every_lane_in_one_call(unprepared):
    repo, wave, ids = unprepared
    result = W.prepare_wave(wave["wave_id"], repo)
    assert result["ok"], result
    assert sorted(result["prepared"]) == sorted(ids)
    assert result["already"] == [] and result["refused"] == []
    for t in ids:
        assert _claimed(repo, t)
        assert broker.read_state(af.load_manifest(
            broker.find_manifest_path(t, repo)), repo)["status"] == "prepared"


def test_a_wave_prepared_this_way_then_passes_preflight(unprepared):
    repo, wave, _ = unprepared
    assert W.prepare_wave(wave["wave_id"], repo)["ok"]
    assert W.preflight(wave, repo)["ok"]


def test_prepare_is_idempotent_and_touches_nothing_already_claimed(
        unprepared):
    repo, wave, ids = unprepared
    W.prepare_wave(wave["wave_id"], repo)
    states = {t: (repo / f"builds/_agents/{t}/task.state.json").read_bytes()
              for t in ids}
    again = W.prepare_wave(wave["wave_id"], repo)
    assert again["ok"]
    assert sorted(again["already"]) == sorted(ids)
    assert again["prepared"] == []
    for t in ids:
        assert (repo / f"builds/_agents/{t}/task.state.json"
                ).read_bytes() == states[t]


def test_dry_run_reports_the_plan_and_claims_nothing(unprepared):
    repo, wave, ids = unprepared
    result = W.prepare_wave(wave["wave_id"], repo, dry_run=True)
    assert result["ok"] and result["dry_run"]
    assert sorted(result["prepared"]) == sorted(ids)   # WOULD prepare
    for t in ids:
        assert not _claimed(repo, t)
        assert not (repo / "builds" / "_agents" / t).exists()
    heads = _git(repo, "branch", "--list", "agents/*")
    assert heads == ""


def test_a_collision_refuses_the_whole_wave_before_anything_is_claimed(
        tmp_path):
    """The reason cross-lane exclusivity is checked up front: claiming
    lane A and only then finding it collides with B would leave half a
    wave on disk and a cleanup nobody asked for."""
    repo = make_repo(tmp_path)
    ids = ["af-wave-one", "af-wave-two"]
    for t in ids:
        make_task(repo, t)
    clash = json.loads((broker.tasks_dir(repo) / f"{ids[1]}.json"
                        ).read_text(encoding="utf-8"))
    clash["owned_paths"] = [f"builds/_agents/{ids[1]}/",
                            f"factory/{ids[0]}.py"]     # A's file
    (broker.tasks_dir(repo) / f"{ids[1]}.json").write_text(
        json.dumps(clash, indent=2) + "\n", encoding="utf-8")
    wave = write_wave(repo, ids)

    result = W.prepare_wave(wave["wave_id"], repo)
    assert not result["ok"]
    assert any("both own" in p for p in result["problems"])
    for t in ids:
        assert not _claimed(repo, t), f"{t} was claimed despite the clash"


def test_a_finished_lane_is_refused_with_the_command_that_frees_it(
        unprepared):
    repo, wave, ids = unprepared
    W.prepare_wave(wave["wave_id"], repo)
    m = af.load_manifest(broker.find_manifest_path(ids[0], repo))
    state = broker.read_state(m, repo)
    state["status"] = "finished"
    broker._write_state(state, m, repo)

    result = W.prepare_wave(wave["wave_id"], repo)
    assert not result["ok"]
    assert result["refused"] == [ids[0]]
    assert result["already"] == [ids[1]]
    problems = " ".join(result["lanes"][0]["problems"])
    assert "not preparable" in problems and "cleanup" in problems


def test_an_unknown_lane_name_refuses_rather_than_silently_narrowing(
        unprepared):
    repo, wave, ids = unprepared
    result = W.prepare_wave(wave["wave_id"], repo, lanes=[ids[0], "nope"])
    assert not result["ok"]
    assert any("'nope' is not in wave" in p for p in result["problems"])
    assert not _claimed(repo, ids[0])


def test_lanes_selects_a_subset_and_leaves_the_rest_unclaimed(unprepared):
    repo, wave, ids = unprepared
    result = W.prepare_wave(wave["wave_id"], repo, lanes=[ids[0]])
    assert result["ok"] and result["prepared"] == [ids[0]]
    assert _claimed(repo, ids[0])
    assert not _claimed(repo, ids[1])


def test_prepare_is_permitted_inside_a_session_because_it_spawns_nothing(
        unprepared, monkeypatch):
    """The asymmetry with `launch` is the whole point. `launch` mints
    sanctioned worker sessions, and a sanctioned session was not allowed
    to mint sanctions by proxy. ADR-028 removed that premise, so BOTH are
    Lead work now; this is the weaker half of a pair with
    test_a_sanctioned_session_may_now_launch."""
    repo, wave, ids = unprepared
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("GARY_OS_DEV_SESSION", "yes")
    assert W.sanctioned_session_markers()
    result = W.prepare_wave(wave["wave_id"], repo)
    assert result["ok"] and sorted(result["prepared"]) == sorted(ids)


def test_cli_prepare_exits_nonzero_when_a_lane_is_refused(unprepared,
                                                          capsys):
    repo, wave, ids = unprepared
    W.prepare_wave(wave["wave_id"], repo, lanes=[ids[0]])
    m = af.load_manifest(broker.find_manifest_path(ids[0], repo))
    state = broker.read_state(m, repo)
    state["status"] = "failed"
    broker._write_state(state, m, repo)

    code = W.main(["--repo-root", str(repo), "prepare", wave["wave_id"]])
    assert code == 1
    assert "not preparable" in capsys.readouterr().out


def test_cli_prepare_exits_zero_and_names_launch_as_the_next_step(
        unprepared, capsys):
    repo, wave, _ = unprepared
    code = W.main(["--repo-root", str(repo), "prepare", wave["wave_id"]])
    assert code == 0
    out = capsys.readouterr().out
    assert "prepared 2" in out
    assert f"launch {wave['wave_id']}" in out


def test_the_bare_argv_shim_does_not_swallow_a_subcommand():
    """`af-wave.cmd` always passes --repo-root first, so the shim is dead
    there; it is alive for `python tools/af/wave.py <wave-id>`, and it
    must not turn a verb into a wave id."""
    import inspect
    source = inspect.getsource(W.main)
    for verb in ("launch", "prepare", "collect", "status", "stop"):
        assert f'"{verb}"' in source


# ---- collect: N lanes into ONE report the Lead can act on ----------------

import laneresult as LR  # noqa: E402


def _conforming_result(task_id: str, **over) -> dict:
    doc = {
        "schema_version": LR.SCHEMA_VERSION,
        "task_id": task_id,
        "role": "candidate-worker",
        "outcome": "DELIVERED",
        "headline": "The lane built the thing and measured it twice.",
        "produced": [{"path": f"builds/_agents/{task_id}/result.json",
                      "what": "this report"}],
        "tests": [{"command": "pytest -q", "exit_code": 0}],
        "assumptions": ["nothing unusual"],
        "deliberately_not_done": ["did not touch canonical data"],
        "open_for_the_lead": [],
        "blockers": [],
        "approves": "NOTHING. Gary is the visual gate.",
        "rights": "no third-party content",
    }
    doc.update(over)
    return doc


def _deliver(repo: Path, task_id: str, result_doc=None) -> str:
    """Commit a lane's work and finish it through the broker."""
    m = af.load_manifest(broker.find_manifest_path(task_id, repo))
    ns = repo / m["output_namespace"]
    ns.mkdir(parents=True, exist_ok=True)
    (ns / "result.json").write_text(
        json.dumps(result_doc if result_doc is not None
                   else _conforming_result(task_id), indent=2),
        encoding="utf-8")
    worktree = repo / m["worktree_path"]
    (worktree / f"factory/{task_id}.py").parent.mkdir(parents=True,
                                                      exist_ok=True)
    (worktree / f"factory/{task_id}.py").write_text("x = 1\n",
                                                    encoding="utf-8")
    _git(worktree, "add", "-A")
    _git(worktree, "commit", "-q", "-m", f"{task_id} work")
    return broker.finish(task_id, repo)["commit"]


@pytest.fixture()
def delivered(prepared):
    repo, wave, ids = prepared
    for t in ids:
        _deliver(repo, t)
    return repo, wave, ids


def test_collect_reads_every_lane_into_one_report(delivered):
    repo, wave, ids = delivered
    report = W.collect_wave(wave["wave_id"], repo)
    assert report["ok"], report
    assert sorted(report["integration_ready"]) == sorted(ids)
    assert all(r["conformance"] == LR.CONFORMS for r in report["lanes"])
    assert all(r["outcome"] == "DELIVERED" for r in report["lanes"])
    assert all(r["broker_status"] == "finished" for r in report["lanes"])


def test_collect_detects_an_output_that_changed_after_finish(delivered):
    """`finish` records a sha256 per required output and nothing ever
    looked at it again, so an output edited afterwards read as the
    finished artifact. Measured, not trusted."""
    repo, wave, ids = delivered
    victim = repo / f"builds/_agents/{ids[0]}/result.json"
    doc = json.loads(victim.read_text(encoding="utf-8"))
    doc["headline"] = "Someone rewrote this after the lane finished."
    victim.write_text(json.dumps(doc, indent=2), encoding="utf-8")

    report = W.collect_wave(wave["wave_id"], repo)
    assert not report["ok"]
    row = next(r for r in report["lanes"] if r["task_id"] == ids[0])
    assert row["drifted_outputs"]
    assert row["drifted_outputs"][0]["at_finish"] != \
        row["drifted_outputs"][0]["now"]
    assert not row["integration_ready"]
    assert any("changed since finish" in p for p in row["problems"])
    other = next(r for r in report["lanes"] if r["task_id"] == ids[1])
    assert other["integration_ready"]


def test_collect_detects_a_required_output_that_vanished(delivered):
    repo, wave, ids = delivered
    (repo / f"builds/_agents/{ids[0]}/result.json").unlink()
    report = W.collect_wave(wave["wave_id"], repo)
    row = next(r for r in report["lanes"] if r["task_id"] == ids[0])
    assert row["missing_outputs"] == [
        f"builds/_agents/{ids[0]}/result.json"]
    assert not row["integration_ready"]


def test_collect_aggregates_the_decisions_no_lane_may_make(prepared):
    repo, wave, ids = prepared
    _deliver(repo, ids[0], _conforming_result(
        ids[0], open_for_the_lead=[
            {"item": "which arm-length convention wins",
             "why": "the two profiles disagree by 76 mm and only a "
                    "person may choose"}]))
    _deliver(repo, ids[1], _conforming_result(ids[1]))
    report = W.collect_wave(wave["wave_id"], repo)
    assert len(report["open_for_the_lead"]) == 1
    assert report["open_for_the_lead"][0]["task_id"] == ids[0]
    assert "76 mm" in report["open_for_the_lead"][0]["why"]
    # A decision to make is not a reason to hold integration.
    assert report["ok"]


def test_collect_aggregates_blockers(prepared):
    repo, wave, ids = prepared
    _deliver(repo, ids[0], _conforming_result(
        ids[0], outcome="BLOCKED", produced=[], tests=[],
        blockers=[{"what": "the pinned Blender is absent",
                   "why": "config/factory.toml names a missing exe"}]))
    _deliver(repo, ids[1], _conforming_result(ids[1]))
    report = W.collect_wave(wave["wave_id"], repo)
    assert len(report["blockers"]) == 1
    assert report["blockers"][0]["task_id"] == ids[0]


def test_a_legacy_report_is_collected_by_hand_and_does_not_fail(prepared):
    """The 41 pre-contract results must not become a wall of failures."""
    repo, wave, ids = prepared
    _deliver(repo, ids[0], {"task_id": ids[0], "status": "PASS",
                            "deliberately_not_done": ["nothing"]})
    _deliver(repo, ids[1], _conforming_result(ids[1]))
    report = W.collect_wave(wave["wave_id"], repo)
    row = next(r for r in report["lanes"] if r["task_id"] == ids[0])
    assert row["conformance"] == LR.LEGACY
    assert row["integration_ready"]
    assert report["ok"]


def test_an_unfinished_lane_holds_rather_than_being_read(prepared):
    repo, wave, ids = prepared
    _deliver(repo, ids[0])
    report = W.collect_wave(wave["wave_id"], repo)
    row = next(r for r in report["lanes"] if r["task_id"] == ids[1])
    assert row["broker_status"] == "prepared"
    assert not row["integration_ready"]
    assert any("only a finished lane" in p for p in row["problems"])
    assert not report["ok"]


def test_collect_never_mutates_anything(delivered):
    repo, wave, ids = delivered
    before = {p: p.read_bytes() for p in
              (repo / "builds" / "_agents").rglob("*.json")}
    W.collect_wave(wave["wave_id"], repo)
    after = {p: p.read_bytes() for p in
             (repo / "builds" / "_agents").rglob("*.json")}
    assert before == after


def test_cli_collect_exits_nonzero_when_a_lane_holds(delivered, capsys):
    repo, wave, ids = delivered
    (repo / f"builds/_agents/{ids[0]}/result.json").unlink()
    code = W.main(["--repo-root", str(repo), "collect", wave["wave_id"]])
    assert code == 1
    out = capsys.readouterr().out
    assert "HOLD" in out and "integration-ready 1" in out


def test_cli_collect_says_it_does_not_judge_the_findings(delivered, capsys):
    repo, wave, _ = delivered
    assert W.main(["--repo-root", str(repo), "collect",
                   wave["wave_id"]]) == 0
    out = capsys.readouterr().out
    assert "Lead's judgement" in out


# ---- broker finish holds the lane to its own declared contract -----------

def test_finish_refuses_a_result_that_claims_the_contract_and_fails_it(
        prepared):
    repo, _, ids = prepared
    bad = _conforming_result(ids[0], approves="Gary approved this")
    with pytest.raises(broker.BrokerError, match="af-lane-result/1"):
        _deliver(repo, ids[0], bad)
    m = af.load_manifest(broker.find_manifest_path(ids[0], repo))
    assert broker.read_state(m, repo)["status"] == "failed"


def test_finish_accepts_a_pre_contract_result_untouched(prepared):
    """A lane that never claimed the contract is not held to it."""
    repo, _, ids = prepared
    _deliver(repo, ids[0], {"task_id": ids[0], "status": "PASS"})
    m = af.load_manifest(broker.find_manifest_path(ids[0], repo))
    state = broker.read_state(m, repo)
    assert state["status"] == "finished"
    assert state["completion"]["lane_result"] == "legacy-or-absent"


def test_finish_records_that_the_result_conformed(prepared):
    repo, _, ids = prepared
    _deliver(repo, ids[0])
    m = af.load_manifest(broker.find_manifest_path(ids[0], repo))
    assert broker.read_state(m, repo)["completion"]["lane_result"] == \
        LR.SCHEMA_VERSION


# ---- --no-wait: the flag that removes the wave barrier -------------------
#
# `launch` already took `wait=True` and already honoured it; the CLI
# simply never exposed it, so every launch blocked until the SLOWEST lane
# exited. Three fast lanes finished and their worker slots sat idle
# waiting on a fourth they had nothing to do with. That is batch
# behaviour enforced by a missing flag.


@WINDOWS_ONLY
def test_no_wait_spawns_every_lane_and_returns_without_polling(
        prepared, not_a_worker):
    repo, wave, ids = prepared
    result = W.launch("test-wave", repo, board=False, wait=False)

    assert len(result["workers"]) == 2
    for worker in result["workers"]:
        assert isinstance(worker["pid"], int) and worker["pid"] > 0
        assert worker["started_utc"]
        # nothing was waited on, so nothing was observed to end
        assert worker["exit"] is None and worker["ended_utc"] is None
        assert worker["status"] == "RUNNING"


@WINDOWS_ONLY
def test_no_wait_ok_means_spawned_not_succeeded(prepared, not_a_worker):
    """The companion bug.

    `ok = all(w["exit"] == 0)` ran for BOTH modes. Under wait=False every
    exit is still None by construction, so a perfectly healthy detached
    launch recorded ok:False and the CLI returned 1 -- an operator
    reading that would kill the wave and go back to waiting, which
    reinstates the barrier through a bug rather than a decision.
    """
    repo, wave, ids = prepared
    result = W.launch("test-wave", repo, board=False, wait=False)
    assert result["ok"] is True, (
        "a launch that spawned every lane must not report failure merely "
        "because nobody has waited for an exit code yet")

    record = json.loads((Path(result["run_dir"]) / "wave.json")
                        .read_text(encoding="utf-8"))
    assert record["ok"] is True
    assert all(w["exit"] is None for w in record["workers"])


@WINDOWS_ONLY
def test_no_wait_does_not_claim_success_for_a_lane_that_fails_later(
        prepared, not_a_worker):
    """`ok` is a claim about SPAWNING. The exit code is `status`'s job,
    and this test pins the boundary so nobody later widens `ok` into a
    success claim it cannot support."""
    repo, wave, ids = prepared
    write_wave(repo, ids, wave_id="test-wave",
               launcher=stub_launcher(repo, exit_code=3))
    result = W.launch("test-wave", repo, board=False, wait=False)
    assert result["ok"] is True
    assert all(w["exit"] is None for w in result["workers"])
    assert all(w["status"] == "RUNNING" for w in result["workers"])


@WINDOWS_ONLY
def test_waiting_still_reports_a_real_failure(prepared, not_a_worker):
    """The fix must not have loosened the WAITING path."""
    repo, wave, ids = prepared
    write_wave(repo, ids, wave_id="test-wave",
               launcher=stub_launcher(repo, exit_code=3))
    result = W.launch("test-wave", repo, board=False, wait=True)
    assert result["ok"] is False
    assert all(w["exit"] == 3 for w in result["workers"])


def test_cli_exposes_no_wait_and_defaults_to_waiting(prepared, monkeypatch):
    repo, wave, ids = prepared
    seen = {}

    def fake_launch(wave_id, root, **kwargs):
        seen.update(kwargs)
        return {"wave_id": wave_id, "run_id": "R", "run_dir": str(repo),
                "ok": True, "preflight": {"ok": True, "problems": [],
                                          "lanes": []},
                "plan": [], "workers": []}

    monkeypatch.setattr(W, "launch", fake_launch)
    assert W.main(["--repo-root", str(repo), "launch", "test-wave"]) == 0
    assert seen["wait"] is True, "waiting stays the default"

    seen.clear()
    assert W.main(["--repo-root", str(repo), "launch", "test-wave",
                   "--no-wait"]) == 0
    assert seen["wait"] is False


def test_no_wait_survives_the_bare_argv_shim(prepared, monkeypatch):
    """`af-wave.cmd <wave-id> --no-wait` must reach launch(wait=False)."""
    repo, wave, ids = prepared
    seen = {}

    def fake_launch(wave_id, root, **kwargs):
        seen["wave_id"] = wave_id
        seen.update(kwargs)
        return {"wave_id": wave_id, "run_id": "R", "run_dir": str(repo),
                "ok": True, "preflight": {"ok": True, "problems": [],
                                          "lanes": []},
                "plan": [], "workers": []}

    # The shim only fires when the WAVE ID is the first token, which is
    # the real `af-wave.cmd <wave-id> --no-wait` shape. `--repo-root`
    # is a top-level flag and must precede a subcommand, so the repo is
    # injected rather than passed -- putting it first would defeat the
    # very shim under test.
    monkeypatch.setattr(W, "REPO_ROOT", repo)
    monkeypatch.setattr(W, "launch", fake_launch)
    assert W.main(["test-wave", "--no-wait"]) == 0
    assert seen["wave_id"] == "test-wave" and seen["wait"] is False


def test_no_wait_with_dry_run_still_launches_nothing(prepared):
    repo, wave, ids = prepared
    result = W.launch("test-wave", repo, dry_run=True, board=False,
                      wait=False)
    assert result["workers"] == [] and result["ok"] is True


@WINDOWS_ONLY
def test_a_failed_preflight_is_not_reported_ok_under_no_wait(prepared,
                                                            not_a_worker):
    """`ok` means spawned. A wave that spawned nothing spawned nothing."""
    repo, wave, ids = prepared
    _git(repo, "worktree", "remove", "--force", f"worktrees/{ids[0]}")
    result = W.launch("test-wave", repo, board=False, wait=False)
    assert result["ok"] is False and result["workers"] == []
