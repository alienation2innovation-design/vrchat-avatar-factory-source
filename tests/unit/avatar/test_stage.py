"""Checkpoint before writing; copy by digest, never by hope."""
import json
from pathlib import Path

import pytest

from factory.avatar import bridge as bridge_mod
from factory.avatar import stage


def project(tmp_path):
    root = tmp_path / "builds/_unity/p"
    (root / "Assets").mkdir(parents=True, exist_ok=True)
    return root


def manifest(tmp_path, **over):
    data = {
        "avatar": {"id": "an-avatar", "name": "An Avatar"},
        "unity": {"project": "builds/_unity/p",
                  "import_root": "Assets/AF/an-avatar/Source",
                  "scene": "Assets/AF/an-avatar/a.unity",
                  "prefab": "Assets/AF/an-avatar/a.prefab"},
        "source_assets": {"fbx": "src/model.fbx",
                          "textures": ["src/skin.png"]},
    }
    data.update(over)
    return data


def sources(tmp_path):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    (src / "model.fbx").write_bytes(b"FBX-BYTES" * 100)
    (src / "skin.png").write_bytes(b"PNG-BYTES" * 50)


# --- staging ---------------------------------------------------------

def test_sources_are_copied_into_the_project(tmp_path):
    project(tmp_path)
    sources(tmp_path)

    record = stage.stage_sources(tmp_path, manifest(tmp_path))

    landed = (tmp_path / "builds/_unity/p"
              / "Assets/AF/an-avatar/Source")
    assert (landed / "model.fbx").is_file()
    assert (landed / "skin.png").is_file()
    kinds = [a["kind"] for a in record["assets"]]
    assert kinds == ["fbx", "texture"]


def test_the_copy_is_verified_by_digest(tmp_path):
    project(tmp_path)
    sources(tmp_path)

    record = stage.stage_sources(tmp_path, manifest(tmp_path))

    fbx = record["assets"][0]
    assert fbx["sha256"] == stage.sha256(tmp_path / "src/model.fbx")
    assert fbx["bytes"] == (tmp_path / "src/model.fbx").stat().st_size


def test_a_missing_source_stops_the_run(tmp_path):
    """Better here than forty minutes into a Unity import."""
    project(tmp_path)
    with pytest.raises(stage.StageError) as exc:
        stage.stage_sources(tmp_path, manifest(tmp_path))
    assert "fbx is missing" in str(exc.value)


def test_an_unchanged_source_is_not_recopied(tmp_path):
    """A needless recopy is a needless Unity reimport."""
    project(tmp_path)
    sources(tmp_path)
    stage.stage_sources(tmp_path, manifest(tmp_path))

    landed = (tmp_path / "builds/_unity/p"
              / "Assets/AF/an-avatar/Source/model.fbx")
    before = landed.stat().st_mtime_ns

    stage.stage_sources(tmp_path, manifest(tmp_path))

    assert landed.stat().st_mtime_ns == before


def test_a_changed_source_is_recopied(tmp_path):
    project(tmp_path)
    sources(tmp_path)
    stage.stage_sources(tmp_path, manifest(tmp_path))

    (tmp_path / "src/model.fbx").write_bytes(b"DIFFERENT" * 100)
    record = stage.stage_sources(tmp_path, manifest(tmp_path))

    landed = (tmp_path / "builds/_unity/p"
              / "Assets/AF/an-avatar/Source/model.fbx")
    assert landed.read_bytes() == b"DIFFERENT" * 100
    assert record["assets"][0]["sha256"] == stage.sha256(landed)


def test_the_frozen_source_is_never_written_to(tmp_path):
    project(tmp_path)
    sources(tmp_path)
    before = stage.sha256(tmp_path / "src/model.fbx")

    stage.stage_sources(tmp_path, manifest(tmp_path))

    assert stage.sha256(tmp_path / "src/model.fbx") == before


# --- the checkpoint --------------------------------------------------

def test_the_first_checkpoint_has_nothing_to_save(tmp_path):
    project(tmp_path)
    record = stage.checkpoint(tmp_path, manifest(tmp_path))

    assert record["saved"] == []
    assert Path(record["path"]).is_dir()
    assert (Path(record["path"]) / "checkpoint.json").is_file()


def test_a_checkpoint_preserves_what_would_be_overwritten(tmp_path):
    root = project(tmp_path)
    earlier = root / "Assets/AF/an-avatar/Source"
    earlier.mkdir(parents=True)
    (earlier / "old.fbx").write_bytes(b"the previous assembly")

    record = stage.checkpoint(tmp_path, manifest(tmp_path))

    kept = (Path(record["path"])
            / "Assets/AF/an-avatar/Source/old.fbx")
    assert kept.read_bytes() == b"the previous assembly"


def test_checkpoints_never_overwrite_each_other(tmp_path):
    root = project(tmp_path)
    (root / "Assets/AF/an-avatar/Source").mkdir(parents=True)

    first = stage.checkpoint(tmp_path, manifest(tmp_path))
    second = stage.checkpoint(tmp_path, manifest(tmp_path))

    # Same second or not, one run must never erase another's evidence.
    assert Path(first["path"]).is_dir()
    assert Path(second["path"]).is_dir()
    assert json.loads(
        (Path(first["path"]) / "checkpoint.json").read_text(
            encoding="utf-8"))["avatar_id"] == "an-avatar"


# --- the verb --------------------------------------------------------

def test_assemble_is_a_writing_verb():
    """Anything that writes must checkpoint first."""
    assert "assemble" in bridge_mod.WRITES_TO_PROJECT
    assert "inspect" not in bridge_mod.WRITES_TO_PROJECT
    assert bridge_mod.ENTRY_POINTS["assemble"] \
        == "AvatarFactory.Bridge.Assemble"


def test_a_writing_run_checkpoints_and_stages(tmp_path, monkeypatch):
    project(tmp_path)
    sources(tmp_path)
    (tmp_path / "manifests").mkdir()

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
        out = Path(argv[argv.index("-afOut") + 1])
        out.write_text('{"result": "PASS"}', encoding="utf-8")
        return Ran(argv)

    record = bridge_mod.run(tmp_path, manifest(tmp_path),
                            verb="assemble", runner=runner)

    assert record["result"] == "PASS"
    assert record["checkpoint"] is not None
    assert record["staged"]["assets"][0]["kind"] == "fbx"
