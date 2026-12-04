"""Unit tests for the AFGEN reference pack.

`factory.generation.reference` is Lane B's single file inside
`factory/generation/`. Lane A owns `__init__.py` and everything else in
that package, so these tests must pass whether or not Lane A has
landed — nothing here imports a sibling lane's module.

Nothing here writes into the repository. `assets/` is NEVER_OWNABLE and
every test that needs a mutated reference builds a COPY under `tmp_path`
and points the module at it.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def pack_dir(tmp_path_factory) -> Path:
    """The pack, built once. Every read-only assertion shares it."""
    from factory.generation import reference as R

    out = tmp_path_factory.mktemp("pack")
    R.build_pack(out)
    return out


@pytest.fixture(scope="session")
def pack(pack_dir: Path) -> dict:
    from factory.generation import reference as R

    return R.load_pack(pack_dir / "reference_pack.json")


@pytest.fixture(scope="session")
def sheet_pixels():
    """The tracked sheet, read once, READ-ONLY."""
    from factory.generation import reference as R

    return R.sheet_rgb(R.open_reference())


@pytest.fixture
def reference_copy(tmp_path: Path) -> tuple:
    """A writable COPY of the tracked reference records.

    Yields `(manifest_path, registry_path)`. The originals are never
    touched: `assets/` is read-only provenance and a test that mutated
    it would corrupt every downstream measurement in the project.
    """
    from factory.generation import reference as R

    source = REPO_ROOT / "assets" / "reference" / "lord-beeruz"
    target = tmp_path / "reference" / "lord-beeruz"
    shutil.copytree(source, target)
    registry = tmp_path / "REGISTRY.json"
    shutil.copy2(REPO_ROOT / R.REGISTRY_RELATIVE, registry)
    return target / "MANIFEST.json", registry
