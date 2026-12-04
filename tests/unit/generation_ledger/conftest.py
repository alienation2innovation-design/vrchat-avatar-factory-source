"""Fixtures for the AF-C1 ledger lane.

Every ledger root is a ``tmp_path``. Nothing here reaches the real
``builds/`` tree, and nothing opens a socket — the only ``RemoteDriver``
in this lane is the in-memory fake in ``helpers.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]

# This worktree must WIN the `factory` import, not merely be present.
# An editable install and an inherited PYTHONPATH both put the MAIN repo
# on sys.path AHEAD of the worktree, and then the suite silently tests
# the wrong checkout.
while str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

import factory  # noqa: E402

if Path(factory.__file__).resolve().parent.parent != REPO_ROOT:
    raise RuntimeError(
        f"`factory` resolved to {factory.__file__}, outside this worktree "
        f"({REPO_ROOT}). The suite would be testing another checkout.")

from factory.generation.ledger import CampaignLedger  # noqa: E402

from .helpers import CAMPAIGN, Clock  # noqa: E402


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def ledger_root(tmp_path: Path) -> Path:
    return tmp_path / "ledger"


@pytest.fixture
def make_ledger(ledger_root: Path, clock: Clock):
    """Build a ledger — or a SECOND one over the same root, which is how
    "after a process restart" is expressed in a test: a fresh object
    with no memory, reading the same files."""

    def _build(**kwargs: Any) -> CampaignLedger:
        params: dict[str, Any] = dict(root=ledger_root, clock=clock,
                                      factory_commit="0" * 40,
                                      docs_version="c1-test")
        params.update(kwargs)
        campaign = params.pop("campaign_id", CAMPAIGN)
        return CampaignLedger(campaign, **params)

    return _build


@pytest.fixture
def ledger(make_ledger) -> CampaignLedger:
    return make_ledger()
