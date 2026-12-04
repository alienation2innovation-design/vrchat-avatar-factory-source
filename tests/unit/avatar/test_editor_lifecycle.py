"""Who owns the project's Unity editor, and what a handoff means.

Two failures sit behind these tests, and both looked like something
else at the time:

  * Gary got Unity's "another Unity instance is running with this
    project open" dialog, because a previous run had left a visible
    editor behind and the factory launched another anyway.
  * A consent probe exited 0 after 42 log lines at "Successfully
    changed project path", wrote no report, and was recorded as a run
    that produced nothing. It had not produced nothing -- it had never
    started.
"""
import json

import pytest

from factory.avatar import editor_lock


def _project(tmp_path):
    root = tmp_path / "proj"
    (root / "Temp").mkdir(parents=True)
    return root


def _fake_editors(monkeypatch, rows):
    monkeypatch.setattr(editor_lock, "_running_editors",
                        lambda: list(rows))


# --- classification --------------------------------------------------

def test_no_editor_at_all(tmp_path, monkeypatch):
    root = _project(tmp_path)
    _fake_editors(monkeypatch, [])
    state = editor_lock.observe(root, tmp_path / "ev")
    assert state.kind == editor_lock.NONE
    assert state.may_launch
    assert not state.must_refuse


def test_a_lockfile_with_no_process_is_stale_not_a_refusal(
        tmp_path, monkeypatch):
    """A crashed editor leaves its lockfile behind. Unity itself treats
    that as recoverable, and refusing on it would block every run after
    any crash."""
    root = _project(tmp_path)
    (root / editor_lock.LOCKFILE).write_text("", encoding="utf-8")
    _fake_editors(monkeypatch, [])
    state = editor_lock.observe(root, tmp_path / "ev")
    assert state.kind == editor_lock.STALE
    assert state.may_launch
    assert state.lockfile_present


def test_a_factory_editor_is_recognised_by_its_command_line(
        tmp_path, monkeypatch):
    root = _project(tmp_path)
    _fake_editors(monkeypatch, [{
        "pid": 4242,
        "command_line": f'Unity.exe -projectPath "{root}" '
                        f'-executeMethod AvatarFactory.Bridge.Test',
    }])
    state = editor_lock.observe(root, tmp_path / "ev")
    assert state.kind == editor_lock.FACTORY
    assert state.started_by_factory is True
    assert state.pid == 4242
    assert not state.must_refuse


def test_a_user_editor_is_refused_never_killed(tmp_path, monkeypatch):
    """THE INVARIANT. An editor the factory did not start may hold
    unsaved work. It is reported, with its pid, and left alone."""
    root = _project(tmp_path)
    _fake_editors(monkeypatch, [{
        "pid": 777,
        "command_line": f'Unity.exe -projectPath "{root}"',
    }])
    state = editor_lock.observe(root, tmp_path / "ev")
    assert state.kind == editor_lock.USER
    assert state.must_refuse
    assert not state.may_launch

    message = editor_lock.refusal(state, root)
    assert "777" in message
    assert "unsaved work" in message
    # It must not even suggest killing it.
    assert "kill" not in message.lower()


def test_an_editor_on_a_different_project_is_not_ours_to_mind(
        tmp_path, monkeypatch):
    root = _project(tmp_path)
    _fake_editors(monkeypatch, [{
        "pid": 5,
        "command_line": 'Unity.exe -projectPath "D:/somebody/else"',
    }])
    state = editor_lock.observe(root, tmp_path / "ev")
    assert state.kind == editor_lock.NONE


def test_paths_match_regardless_of_separator_or_case(
        tmp_path, monkeypatch):
    """Unity is handed a Windows path and echoes it back in whichever
    form it likes; a mismatch here would call our own editor somebody
    else's and refuse forever."""
    root = _project(tmp_path)
    odd = str(root.resolve()).replace("\\", "/").upper()
    _fake_editors(monkeypatch, [{
        "pid": 9,
        "command_line": f'Unity.exe -projectPath "{odd}" '
                        f'-executeMethod AvatarFactory.Bridge.Build',
    }])
    assert editor_lock.observe(root, tmp_path / "ev").kind == \
        editor_lock.FACTORY


# --- the launcher handoff --------------------------------------------

HANDOFF_LOG = (
    "COMMAND LINE ARGUMENTS:\n"
    "Successfully changed project path to: C:\\proj\n"
    "Exiting without the bug reporter. Application will terminate "
    "with return code 0\n")


def test_a_handoff_is_detected_and_is_not_a_completed_run():
    assert editor_lock.looks_like_handoff(0, False, HANDOFF_LOG)


def test_a_run_that_wrote_a_report_is_never_a_handoff():
    """A real run's log contains the same marker, so the marker alone
    cannot decide it."""
    assert not editor_lock.looks_like_handoff(0, True, HANDOFF_LOG)


def test_a_failing_run_is_not_a_handoff():
    assert not editor_lock.looks_like_handoff(1, False, HANDOFF_LOG)


def test_an_ordinary_empty_run_is_not_a_handoff():
    assert not editor_lock.looks_like_handoff(
        0, False, "some other log with no project path change")


def test_the_bridge_refuses_before_launching_and_retries_a_handoff():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[3] / "factory"
              / "avatar" / "bridge.py").read_text(encoding="utf-8")
    # Ownership is decided BEFORE the command is built.
    assert source.index("editor_lock.observe") < source.index(
        "command = argv(")
    assert "editor_lock.refusal" in source
    assert "looks_like_handoff" in source


def test_the_upload_verdict_survives_a_recovered_error():
    """The real Android upload emitted two OnSdkUploadError events, then
    retried and reported OnSdkUploadSuccess. Collecting the events as
    errors made a probably-successful upload read as FAIL."""
    import cshelpers
    from pathlib import Path

    code = cshelpers.code_only(
        Path(__file__).resolve().parents[3] / "unity" / "bridge"
        / "Upload.cs")
    assert "_uploadErrors" in code
    assert "recovered_errors" in code
    # The events must not go straight into Errors any more.
    assert 'Errors.Add("OnSdkUploadError: " + m)' not in code
