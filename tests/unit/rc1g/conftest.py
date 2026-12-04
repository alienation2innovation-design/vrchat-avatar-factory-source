"""Unit tests for AF-RC1G, the pixel-grounding layer.

`factory.rc1g` is part of the installed `factory` package; the
comparator and parameter lanes also reach into `blender_scripts`,
which runs inside Blender and is not installed, so it goes on
sys.path the way `entry.py` does it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
BLENDER_SCRIPTS = REPO_ROOT / "blender_scripts"
for candidate in (str(REPO_ROOT), str(BLENDER_SCRIPTS)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def sheet(repo_root: Path) -> Path:
    """The tracked PRIMARY concept sheet. READ-ONLY — `assets/` is
    NEVER_OWNABLE and no test may write there."""
    from factory.rc1g import views
    return views.sheet_path()


@pytest.fixture
def rc1g_tmp(tmp_path: Path) -> Path:
    """Scratch root. AF-RC1G tests never write into the repo."""
    return tmp_path
