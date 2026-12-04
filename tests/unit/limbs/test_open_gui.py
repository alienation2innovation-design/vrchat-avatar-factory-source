"""tools.af.unity_review.open_gui: --help and --dry-run are side-effect free, unknown arguments are rejected, the environment is honoured, and launching is a separate function."""
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from tools.af.unity_review import open_gui

REPO = Path(__file__).resolve().parents[3]


def test_help_displays_usage_and_starts_nothing():
    done = subprocess.run([sys.executable, "-m", "tools.af.unity_review.open_gui", "--help"], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and "usage:" in done.stdout.lower() and "--dry-run" in done.stdout
    assert "launched" not in done.stdout and "waiting" not in done.stdout and "launched" not in done.stderr


def test_unknown_arguments_are_rejected_without_launching():
    done = subprocess.run([sys.executable, "-m", "tools.af.unity_review.open_gui", "--frobnicate"], cwd=REPO, capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "unrecognized arguments" in done.stderr and "launched" not in done.stdout


def test_importing_the_module_has_no_side_effects(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("import-time launch")
    monkeypatch.setattr(subprocess, "Popen", boom)
    importlib.reload(open_gui)                                  # no editor lookup, no lease, no Popen at import


def test_build_command_honours_identity_and_no_play():
    base = open_gui.build_command("Unity.exe", "proj", "work")
    assert base[:3] == ["Unity.exe", "-projectPath", "proj"] and "-afReviewIdentity" not in base and "-afReviewNoPlay" not in base
    assert "AFReview.OpenReview.Open" in base and base[base.index("-afReviewOut") + 1].replace("\\", "/").endswith("work/out")
    cmd = open_gui.build_command("Unity.exe", "proj", "work", identity="Assets/AFReview/Data/identity-face.json", no_play=True)
    assert cmd[cmd.index("-afReviewIdentity") + 1] == "Assets/AFReview/Data/identity-face.json" and cmd[-1] == "-afReviewNoPlay"


@pytest.fixture
def fake_env(monkeypatch):
    from factory.avatar import bridge
    monkeypatch.setattr(bridge, "find_editor", lambda repo: {"path": "Unity.exe"})
    monkeypatch.setattr(open_gui, "launch", lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not launch")))
    return monkeypatch


def test_dry_run_prints_the_command_and_never_launches_or_takes_a_lease(fake_env, capsys):
    assert open_gui.main(["--dry-run"], env={}) == 0
    out = capsys.readouterr().out
    assert "AFReview.OpenReview.Open" in out and "-afReviewIdentity" not in out


def test_the_environment_identity_is_honoured_and_the_flag_wins(fake_env, capsys):
    open_gui.main(["--dry-run"], env={"AF_REVIEW_IDENTITY": "Assets/env.json"})
    assert "-afReviewIdentity Assets/env.json" in capsys.readouterr().out
    open_gui.main(["--dry-run", "--identity", "Assets/flag.json", "--no-play"], env={"AF_REVIEW_IDENTITY": "Assets/env.json"})
    out = capsys.readouterr().out
    assert "Assets/flag.json" in out and "Assets/env.json" not in out and "-afReviewNoPlay" in out


def test_main_launches_through_the_separate_launch_function(monkeypatch):
    from factory.avatar import bridge
    monkeypatch.setattr(bridge, "find_editor", lambda repo: {"path": "Unity.exe"})
    seen = {}
    monkeypatch.setattr(open_gui, "launch", lambda cmd, project, work, repo, **k: seen.update(cmd=cmd) or 4242)
    assert open_gui.main([], env={"AF_REVIEW_IDENTITY": "Assets/x.json"}) == 0
    assert seen["cmd"][0] == "Unity.exe" and "Assets/x.json" in seen["cmd"]


class State:
    def __init__(self, ok):
        self.may_launch = ok

    def as_dict(self):
        return {"may_launch": self.may_launch}


class Lease:
    busy = 0

    def __init__(self, repo, **kw):
        self.kw = kw

    def __enter__(self):
        if Lease.busy > 0:
            Lease.busy -= 1
            raise RuntimeError("lease busy")
        return self

    def __exit__(self, *a):
        return False


class Proc:
    pid = 777


def test_launch_starts_one_detached_editor_under_the_lease():
    calls = []
    pid = open_gui.launch(["Unity.exe"], "proj", "work", "repo", lease_cls=Lease, observe=lambda p, w: State(True), popen=lambda cmd, **kw: calls.append((cmd, kw)) or Proc(), out=lambda m: None, preflight=lambda *a: None, watch=lambda *a: None)
    assert pid == 777 and len(calls) == 1 and calls[0][1]["creationflags"] == open_gui.DETACHED and calls[0][1]["stdin"] == subprocess.DEVNULL


def test_launch_refuses_when_an_editor_already_holds_the_project_and_does_not_retry():
    popen_calls = []
    with pytest.raises(SystemExit, match="already holds the project"):
        open_gui.launch(["Unity.exe"], "proj", "work", "repo", lease_cls=Lease, observe=lambda p, w: State(False), popen=lambda *a, **k: popen_calls.append(1), sleep=lambda s: None, out=lambda m: None, preflight=lambda *a: None, watch=lambda *a: None)
    assert not popen_calls


def test_launch_waits_for_a_busy_lease_and_the_wait_can_be_bounded():
    Lease.busy = 2
    slept = []
    assert open_gui.launch(["u"], "p", "w", "r", lease_cls=Lease, observe=lambda p, w: State(True), popen=lambda *a, **k: Proc(), sleep=slept.append, out=lambda m: None, preflight=lambda *a: None, watch=lambda *a: None) == 777
    assert slept == [20, 20]
    Lease.busy = 99
    with pytest.raises(RuntimeError, match="lease busy"):
        open_gui.launch(["u"], "p", "w", "r", lease_cls=Lease, observe=lambda p, w: State(True), popen=lambda *a, **k: Proc(), sleep=lambda s: None, max_attempts=3, out=lambda m: None, preflight=lambda *a: None, watch=lambda *a: None)
    Lease.busy = 0


def test_a_project_that_does_not_compile_never_opens_the_viewer():
    popen_calls = []
    bad = {"status": "COMPILE_ERROR", "message": "scripts do not compile", "errors": ["Assets/X.cs(1,1): error CS1002: ; expected"]}
    with pytest.raises(SystemExit, match="NOT opened.*COMPILE_ERROR"):
        open_gui.launch(["u"], "p", "w", "r", lease_cls=Lease, observe=lambda p, w: State(True), popen=lambda *a, **k: popen_calls.append(1) or Proc(), out=lambda m: None, preflight=lambda *a: bad, watch=lambda *a: None)
    assert not popen_calls


def test_the_viewer_that_enters_safe_mode_in_its_launch_window_is_closed_and_reported():
    stopped = {"status": "COMPLETION_UNCONFIRMED", "cause": "SAFE_MODE", "errors": []}
    with pytest.raises(SystemExit, match="SAFE_MODE"):
        open_gui.launch(["u"], "p", "w", "r", lease_cls=Lease, observe=lambda p, w: State(True), popen=lambda *a, **k: Proc(), out=lambda m: None, preflight=lambda *a: None, watch=lambda pid, log: stopped)
