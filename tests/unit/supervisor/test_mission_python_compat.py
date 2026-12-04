"""The authority reader must load in the pinned Blender Python too."""
from pathlib import Path
import subprocess
import tomllib

import pytest


def test_mission_imports_in_pinned_blender_python():
    root = Path(__file__).resolve().parents[3]
    config = tomllib.loads((root / "config/factory.toml").read_text())
    blender = Path(config["blender"]["exe"])
    version = ".".join(config["blender"]["required_version"].split(".")[:2])
    python = blender.parent / version / "python/bin/python.exe"
    if not python.is_file():
        pytest.skip("pinned Blender Python is not installed")
    result = subprocess.run(
        [str(python), "-c", "from factory.chronicle.iteration import _mission_for; "
         "assert _mission_for('relay') == (None, None); "
         "assert _mission_for('lord-z')[0] == 'AF-R15'"],
        cwd=root, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
