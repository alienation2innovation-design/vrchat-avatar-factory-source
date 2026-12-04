"""Shared plumbing for the AFGEN lane-A unit tests.

Nothing here touches the real ``builds/_gpu/`` lease or the real output
namespace: every lease and every output directory is a ``tmp_path``. A
test that grabbed the machine's single GPU slot would stall whichever
sibling lane is actually using the card.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

# This worktree must WIN the `factory` import, not merely be present.
# An editable install and an inherited PYTHONPATH both put the MAIN repo
# on sys.path AHEAD of the worktree, and then the suite silently tests
# the wrong checkout. Move it to the front unconditionally, and assert
# it below.
while str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import factory  # noqa: E402

if Path(factory.__file__).resolve().parent.parent != REPO_ROOT:
    raise RuntimeError(
        f"`factory` resolved to {factory.__file__}, outside this worktree "
        f"({REPO_ROOT}). The suite would be testing another checkout.")

from .helpers import FIXTURE_MESH, make_pack, make_request  # noqa: E402


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def fixture_mesh() -> Path:
    if not FIXTURE_MESH.is_file():
        pytest.fail(
            f"the committed AFGEN fixture mesh is missing at {FIXTURE_MESH}; "
            f"it is Lead-owned and this lane must not create it")
    return FIXTURE_MESH


@pytest.fixture
def pack():
    return make_pack()


@pytest.fixture
def request_obj():
    return make_request()
