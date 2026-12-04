"""The `test` verb: how Unity is launched, and what counts as passing.

Nothing here runs Unity. What it pins is the pair of decisions that
took two live runs to get right: a verb whose work happens AFTER the
Editor method returns must not be given `-quit`, and `Success` is not
the SDK's final build state.
"""
from pathlib import Path
import re

import pytest

from factory.avatar import bridge as bridge_mod

REPO = Path(__file__).resolve().parents[3]


def project(tmp_path):
    root = tmp_path / "builds/_unity/p"
    (root / "Assets").mkdir(parents=True, exist_ok=True)
    return root


# --- launching -------------------------------------------------------

def test_test_is_registered_as_self_exiting():
    """`BuildAndTest` completes from the editor loop, not the stack."""
    assert "test" in bridge_mod.SELF_EXITING
    assert "assemble" not in bridge_mod.SELF_EXITING
    assert bridge_mod.ENTRY_POINTS["test"] \
        == "AvatarFactory.Bridge.Test"


def test_a_self_exiting_verb_never_gets_quit(tmp_path):
    """`-quit` ends the editor when the method returns -- which for
    this verb is before the build has even started building."""
    argv = bridge_mod.argv(
        "u.exe", project(tmp_path), "AvatarFactory.Bridge.Test",
        report_path=tmp_path / "r.json", log_path=tmp_path / "u.log",
        quit_after=False)

    assert "-quit" not in argv
    assert "-batchmode" in argv
    assert "-nographics" in argv


def test_an_ordinary_verb_still_quits(tmp_path):
    argv = bridge_mod.argv(
        "u.exe", project(tmp_path), "AvatarFactory.Bridge.Assemble",
        report_path=tmp_path / "r.json", log_path=tmp_path / "u.log")
    assert "-quit" in argv


def test_the_build_deadline_is_passed_to_the_bridge(tmp_path):
    """The bridge exits itself, so it must know when to give up."""
    argv = bridge_mod.argv(
        "u.exe", project(tmp_path), "E",
        report_path=tmp_path / "r.json", log_path=tmp_path / "u.log",
        quit_after=False, build_timeout=900.0)

    assert "-afBuildTimeout" in argv
    assert argv[argv.index("-afBuildTimeout") + 1] == "900"


def test_the_bridge_deadline_is_shorter_than_the_process_timeout(
        tmp_path, monkeypatch):
    """Otherwise the runner kills Unity before the bridge can write a
    report, and a build failure looks like a hang."""
    project(tmp_path)
    (tmp_path / "manifests").mkdir()
    seen = {}

    monkeypatch.setattr(
        bridge_mod, "find_editor",
        lambda r, pins_path=None: {"version": "v", "path": "u.exe"})
    monkeypatch.setattr(bridge_mod, "sync_bridge",
                        lambda r, p: {"files": []})
    monkeypatch.setattr(bridge_mod, "_vrchat_pids", lambda: set())
    monkeypatch.setattr(
        bridge_mod.stage, "checkpoint", lambda r, m: {"saved": []})
    monkeypatch.setattr(
        bridge_mod.stage, "stage_sources", lambda r, m: {"assets": []})

    class Ran:
        def __init__(self, argv):
            self.argv = tuple(argv)
            self.returncode = 0
            self.stdout = self.stderr = ""

    def runner(argv, **kwargs):
        seen["argv"] = argv
        seen["timeout"] = kwargs.get("timeout")
        Path(argv[argv.index("-afOut") + 1]).write_text(
            '{"result": "PASS"}', encoding="utf-8")
        return Ran(argv)

    manifest = {"avatar": {"id": "an-avatar"},
                "unity": {"project": "builds/_unity/p"},
                "_path": str(tmp_path / "manifests/an-avatar.json")}
    bridge_mod.run(tmp_path, manifest, verb="test", runner=runner,
                   timeout=1000.0)

    argv = seen["argv"]
    deadline = float(argv[argv.index("-afBuildTimeout") + 1])
    assert deadline < seen["timeout"], (
        "the bridge must give up before the runner does")


# --- the VRChat client -----------------------------------------------

def test_only_clients_this_run_started_are_attributed(monkeypatch,
                                                      tmp_path):
    """A PID that existed before the run is somebody else's session."""
    project(tmp_path)
    (tmp_path / "manifests").mkdir()

    pids = iter([{111, 222}, {111, 222, 999}])
    monkeypatch.setattr(bridge_mod, "_vrchat_pids",
                        lambda: next(pids))
    monkeypatch.setattr(
        bridge_mod, "find_editor",
        lambda r, pins_path=None: {"version": "v", "path": "u.exe"})
    monkeypatch.setattr(bridge_mod, "sync_bridge",
                        lambda r, p: {"files": []})

    class Ran:
        def __init__(self, argv):
            self.argv = tuple(argv)
            self.returncode = 0
            self.stdout = self.stderr = ""

    def runner(argv, **kwargs):
        Path(argv[argv.index("-afOut") + 1]).write_text(
            '{"result": "PASS"}', encoding="utf-8")
        return Ran(argv)

    manifest = {"avatar": {"id": "an-avatar"},
                "unity": {"project": "builds/_unity/p"},
                "_path": str(tmp_path / "manifests/an-avatar.json")}
    record = bridge_mod.run(tmp_path, manifest, verb="inspect",
                            runner=runner)

    client = record["vrchat_client"]
    assert client["started_by_this_run"] == [999]
    assert client["launched"] is True
    assert 111 not in client["started_by_this_run"]


def test_nothing_is_ever_killed():
    """There is no terminate path, and there must not be one: a build
    is not worth ending somebody's VRChat session over."""
    source = (REPO / "factory" / "avatar" / "bridge.py").read_text(
        encoding="utf-8")
    for forbidden in ("taskkill", ".kill(", ".terminate(",
                      "TerminateProcess"):
        assert forbidden not in source, forbidden


# --- what the bridge treats as success -------------------------------

def test_success_is_observed_not_final(monkeypatch):
    """Measured: the SDK ends every build Building -> Success -> Idle.

    Requiring the LAST state to be Success failed a build that had just
    written a 7 MB .vrca, so the C# asserts that Success was seen.
    """
    source = (REPO / "unity" / "bridge" / "Test.cs").read_text(
        encoding="utf-8")
    assert "_sawSuccess" in source
    assert 'Errors.Add("the SDK never reported a successful ' in source
    assert '_lastState == "Success"' not in source, (
        "the final-state check is the bug this test exists for")


def test_a_stale_bundle_cannot_pass():
    """Unity's asset bundle cache makes a leftover .vrca a real risk."""
    source = (REPO / "unity" / "bridge" / "Test.cs").read_text(
        encoding="utf-8")
    assert "written_during_this_run" in source


def test_every_declared_sdk_exception_is_named():
    """The SDK declares seven; a generic failure loses which one."""
    source = (REPO / "unity" / "bridge" / "Test.cs").read_text(
        encoding="utf-8")
    for name in ("ValidationException", "BuildBlockedException",
                 "OwnershipException", "UploadException",
                 "BundleExistsException", "BuilderException"):
        assert name in source, name


def test_the_test_verb_never_uploads():
    """This milestone needs no account, and must not acquire one."""
    source = (REPO / "unity" / "bridge" / "Test.cs").read_text(
        encoding="utf-8")
    assert "BuildAndUpload" not in source
    assert "BuildAndTest" in source


def _assert_performance_initialised_before_builder(source):
    # Match code, not the explanatory comment that names the missing call.
    # Mask strings too: a diagnostic message must not satisfy this guard.
    code = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', '', source,
                  flags=re.DOTALL)
    start = code.index('private static bool StartBuild()')
    builder = code.index('TryGetBuilder(out builder)', start)
    assert re.search(r'\bAvatarPerformanceStats\s*\.\s*Initialize\s*\(\s*\)\s*;',
                     code[start:builder]), (
        'Initialize must execute in StartBuild before the builder starts validating')


def test_build_initialises_the_performance_stats_before_the_sdk_validates():
    """Regression: every `build`/`test` faulted after "Build Complete".

    The SDK validates the processed avatar inside Build(), and scoring
    performance needs the stats level set that only the PUBLIC static
    AvatarPerformanceStats.Initialize() loads. Uninitialised, the SDK's
    swallowed NullReferenceException surfaced as a bare BuilderException
    "Object reference not set to an instance of an object", with a
    bundle already written and no path reported. Assemble made the call
    (Save.cs); the build path did not.
    """
    source = (REPO / "unity" / "bridge" / "Test.cs").read_text(
        encoding="utf-8")
    _assert_performance_initialised_before_builder(source)


@pytest.mark.parametrize('replacement', ['', '// removed initializer',
    '/* VRC.SDKBase.Validation.Performance.Stats.AvatarPerformanceStats.Initialize(); */',
    'Report("AvatarPerformanceStats.Initialize();");'])
def test_performance_guard_rejects_missing_executable_initializer(replacement):
    source = (REPO / 'unity' / 'bridge' / 'Test.cs').read_text(encoding='utf-8')
    broken, count = re.subn(
        r'VRC\.SDKBase\.Validation\.Performance\.Stats\s*'
        r'\.AvatarPerformanceStats\.Initialize\(\);', replacement, source)
    assert count == 1, 'fixture must remove exactly the executable call'
    with pytest.raises(AssertionError, match='Initialize must execute'):
        _assert_performance_initialised_before_builder(broken)

