"""Launching Unity, and reading what came back.

No test here starts Unity. What they pin is the contract around it: the
switches, where evidence lands, and -- most importantly -- what the
factory concludes when the bridge writes nothing at all.
"""
import json
from pathlib import Path

import pytest

from factory.avatar import bridge as bridge_mod

REPO = Path(__file__).resolve().parents[3]


class Ran:
    def __init__(self, argv, returncode):
        self.argv = tuple(argv)
        self.returncode = returncode
        self.stdout = ""
        self.stderr = ""


def project(tmp_path):
    root = tmp_path / "builds/_unity/p"
    (root / "Assets").mkdir(parents=True, exist_ok=True)
    return root


def manifest(tmp_path):
    return {"avatar": {"id": "an-avatar"},
            "unity": {"project": "builds/_unity/p"},
            "_path": str(tmp_path / "manifests/an-avatar.json")}


# --- the command line ------------------------------------------------

def test_headless_uses_unitys_own_switches(tmp_path):
    argv = bridge_mod.argv(
        r"C:\Unity.exe", project(tmp_path), "AvatarFactory.Bridge.Inspect",
        report_path=tmp_path / "r.json", log_path=tmp_path / "u.log")

    assert argv[0] == r"C:\Unity.exe"
    for switch in ("-batchmode", "-nographics", "-projectPath",
                   "-executeMethod", "-logFile", "-quit"):
        assert switch in argv, switch
    assert "AvatarFactory.Bridge.Inspect" in argv


def test_gui_mode_drops_batch_and_quit(tmp_path):
    """A window a human is watching must not close under them."""
    argv = bridge_mod.argv(
        "u.exe", project(tmp_path), "E",
        report_path=tmp_path / "r.json", log_path=tmp_path / "u.log",
        batch=False)
    assert "-batchmode" not in argv
    assert "-nographics" not in argv
    assert "-quit" not in argv


def test_the_panel_probe_is_opt_in(tmp_path):
    base = dict(report_path=tmp_path / "r.json",
                log_path=tmp_path / "u.log")
    assert "-afOpenPanel" not in bridge_mod.argv(
        "u.exe", project(tmp_path), "E", **base)
    assert "-afOpenPanel" in bridge_mod.argv(
        "u.exe", project(tmp_path), "E", open_panel=True, **base)


def test_the_manifest_is_passed_by_path(tmp_path):
    """The bridge reads the file on disk, not a re-serialised copy."""
    argv = bridge_mod.argv(
        "u.exe", project(tmp_path), "E",
        report_path=tmp_path / "r.json", log_path=tmp_path / "u.log",
        manifest_path=tmp_path / "m.json")
    assert "-afManifest" in argv
    assert str(tmp_path / "m.json") in argv


# --- the bridge sources ----------------------------------------------

def test_the_repo_owns_the_bridge(tmp_path):
    """`builds/` is a build artefact; the C# must come from the repo."""
    target = project(tmp_path)
    synced = bridge_mod.sync_bridge(REPO, target)

    landed = target / bridge_mod.BRIDGE_TARGET
    assert (landed / "Bridge.cs").is_file()
    assert (landed / "AvatarFactory.Bridge.asmdef").is_file()
    assert "Bridge.cs" in synced["files"]


def test_a_stale_bridge_is_replaced_not_merged(tmp_path):
    target = project(tmp_path)
    stale = target / bridge_mod.BRIDGE_TARGET / "Old.cs"
    stale.parent.mkdir(parents=True)
    stale.write_text("// left over", encoding="utf-8")

    bridge_mod.sync_bridge(REPO, target)

    assert not stale.exists(), (
        "a stale Editor script survived, and would compile into the "
        "next build")


# --- reading the answer ----------------------------------------------

def test_no_report_is_a_distinct_result(tmp_path, monkeypatch):
    """The method never ran: a compile error, a missing entry point.

    Reporting that as a plain failure would send someone looking in the
    wrong place. It has its own result and carries the log.
    """
    project(tmp_path)
    (tmp_path / "manifests").mkdir()

    def fake_editor(repo_root, pins_path=None):
        return {"version": "2022.3.22f1", "path": "u.exe"}

    monkeypatch.setattr(bridge_mod, "find_editor", fake_editor)
    monkeypatch.setattr(bridge_mod, "sync_bridge",
                        lambda r, p: {"files": []})

    def runner(argv, **kwargs):
        log = Path(argv[argv.index("-logFile") + 1])
        log.write_text(
            "Assets/AvatarFactory/Editor/Bridge.cs(12,5): error CS0103: "
            "The name 'Nope' does not exist\n", encoding="utf-8")
        return Ran(argv, 1)

    record = bridge_mod.run(tmp_path, manifest(tmp_path), runner=runner)

    assert record["result"] == "NO_REPORT"
    assert record["report"] is None
    assert any("error CS0103" in e for e in record["errors"])


def test_a_stale_report_is_never_read_as_this_run(tmp_path,
                                                  monkeypatch):
    """The most dangerous failure: yesterday's PASS, today."""
    project(tmp_path)
    (tmp_path / "manifests").mkdir()
    evidence = tmp_path / bridge_mod.EVIDENCE_DIR / "an-avatar"
    evidence.mkdir(parents=True)
    (evidence / "inspect-report.json").write_text(
        json.dumps({"result": "PASS", "stale": True}), encoding="utf-8")

    monkeypatch.setattr(
        bridge_mod, "find_editor",
        lambda r, pins_path=None: {"version": "v", "path": "u.exe"})
    monkeypatch.setattr(bridge_mod, "sync_bridge",
                        lambda r, p: {"files": []})

    record = bridge_mod.run(tmp_path, manifest(tmp_path),
                            runner=lambda argv, **kw: Ran(argv, 1))

    assert record["result"] == "NO_REPORT", (
        "a previous run's report was read as this run's answer")


def test_a_good_report_is_returned_whole(tmp_path, monkeypatch):
    project(tmp_path)
    (tmp_path / "manifests").mkdir()
    monkeypatch.setattr(
        bridge_mod, "find_editor",
        lambda r, pins_path=None: {"version": "v", "path": "u.exe"})
    monkeypatch.setattr(bridge_mod, "sync_bridge",
                        lambda r, p: {"files": []})

    def runner(argv, **kwargs):
        out = Path(argv[argv.index("-afOut") + 1])
        out.write_text(json.dumps(
            {"result": "PASS", "sdk": {"packages": {"a": "3.10.4"}}}),
            encoding="utf-8")
        return Ran(argv, 0)

    record = bridge_mod.run(tmp_path, manifest(tmp_path), runner=runner)

    assert record["result"] == "PASS"
    assert record["report"]["sdk"]["packages"]["a"] == "3.10.4"


def test_an_unknown_verb_is_refused(tmp_path):
    with pytest.raises(bridge_mod.BridgeError):
        bridge_mod.run(tmp_path, manifest(tmp_path), verb="upload")


def test_compile_errors_are_deduplicated(tmp_path):
    log = tmp_path / "u.log"
    log.write_text("x.cs(1,1): error CS0103: nope\n" * 3,
                   encoding="utf-8")
    assert bridge_mod.compile_errors(log) == [
        "x.cs(1,1): error CS0103: nope"]
