"""Unit tests for AF-RC1, the reference-conditioned convergence engine.

`factory.rc1` is part of the installed `factory` package, but the
target-spec and dry-run layers also reach into `blender_scripts`
(which runs inside Blender and is not installed), so those are put on
sys.path the same way `entry.py` does it.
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
def beeruz_reference_dir(repo_root: Path) -> Path:
    """The tracked Lord Beeruz reference package directory."""
    return repo_root / "assets" / "reference" / "lord-beeruz"


@pytest.fixture(scope="session")
def beeruz_manifest(beeruz_reference_dir: Path) -> Path:
    return beeruz_reference_dir / "MANIFEST.json"


@pytest.fixture
def rc1_tmp(tmp_path: Path) -> Path:
    """A scratch root. AF-RC1 tests never write into the repo: every
    campaign, ledger and artefact a test produces goes here."""
    return tmp_path
