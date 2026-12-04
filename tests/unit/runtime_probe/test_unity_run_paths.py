"""A path handed to a Unity Editor job is resolved by the EDITOR against the project it opened, never against the
Python caller's cwd.  2026-11-03: the finish mission, started with repo='.', passed relative -afCaptureOut values;
AFFace.Run executed, exited 0 and wrote its 25 mouth close-ups under builds/_unity/<project>/builds/... where no
audit looked, so every capture adapter reported 'missing outputs' and the controller re-dispatched engineering
until its budget was exhausted.  The boundary now absolutises path-valued arguments for every caller."""
from pathlib import Path

from tools.runtime_probe import unity_run as UR


def test_relative_capture_paths_are_absolutised_against_the_callers_cwd(tmp_path):
    extra, log = UR.absolutise_args(["-afCaptureOut", "builds/_avatar/x/captures/mouth", "-afScene", "Assets/LordZ/x.unity", "-afDump", "builds/_avatar/x/dump"],
                                    log="builds/_avatar/x/captures/mouth.log", cwd=tmp_path)
    assert extra[1] == str((tmp_path / "builds/_avatar/x/captures/mouth").resolve())
    assert extra[5] == str((tmp_path / "builds/_avatar/x/dump").resolve())
    assert extra[3] == "Assets/LordZ/x.unity"           # an asset path inside the project is the Editor's, not ours
    assert log == (tmp_path / "builds/_avatar/x/captures/mouth.log").resolve()


def test_absolute_and_non_path_values_are_untouched(tmp_path):
    absolute = str(tmp_path / "out")
    extra, log = UR.absolutise_args(["-afCaptureOut", absolute, "-afFrames", "10", "-afPoses", "rest,crouch"], log=tmp_path / "u.log", cwd=tmp_path)
    assert extra == ["-afCaptureOut", absolute, "-afFrames", "10", "-afPoses", "rest,crouch"]
    assert log == tmp_path / "u.log"


def test_repo_dot_from_another_cwd_resolves_to_that_cwd(tmp_path, monkeypatch):
    """The exact failing shape: handlers built outputs from Path('.') while the launcher ran elsewhere."""
    monkeypatch.chdir(tmp_path)
    extra, _ = UR.absolutise_args(["-afCaptureOut", str(Path(".") / "builds" / "cap")])
    assert Path(extra[1]).is_absolute() and Path(extra[1]) == (tmp_path / "builds" / "cap").resolve()


def test_the_bridge_command_line_carries_the_same_closed_list_of_editor_flags(tmp_path, monkeypatch):
    """2026-11-19: Build & Test goes through factory.avatar.bridge, which assembled its own command line; a candidate run with the no-Burst switch must carry it there too,
    and nothing outside the closed list may be passed that way."""
    import pytest
    from factory.avatar import bridge
    kw = dict(report_path=tmp_path / "r.json", log_path=tmp_path / "l.log")
    monkeypatch.delenv("AF_UNITY_EDITOR_FLAGS", raising=False)
    assert "--burst-disable-compilation" not in bridge.argv("Unity.exe", tmp_path, "X.Y", **kw)
    monkeypatch.setenv("AF_UNITY_EDITOR_FLAGS", "--burst-disable-compilation")
    out = bridge.argv("Unity.exe", tmp_path, "X.Y", **kw)
    assert out[0] == "Unity.exe" and out[1] == "--burst-disable-compilation"
    monkeypatch.setenv("AF_UNITY_EDITOR_FLAGS", "-executeMethod Evil.Run")
    with pytest.raises(ValueError):
        bridge.argv("Unity.exe", tmp_path, "X.Y", **kw)

