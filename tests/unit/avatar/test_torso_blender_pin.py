from pathlib import Path
from types import SimpleNamespace

from factory.avatar import torso_board
from tools import base_v1_torso_derive_build as build


def test_torso_launchers_resolve_factory_pin(tmp_path):
    seen = []

    def locator(config):
        seen.append(Path(config))
        return SimpleNamespace(exe=Path("X:/approved/blender.exe"), version="4.5.12")

    assert torso_board.pinned_blender(tmp_path, locator) == str(Path("X:/approved/blender.exe"))
    assert build.pinned_blender(tmp_path, locator) == str(Path("X:/approved/blender.exe"))
    assert seen == [tmp_path / "config" / "factory.toml"] * 2
