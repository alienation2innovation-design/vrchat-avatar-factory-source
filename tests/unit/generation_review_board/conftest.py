"""Fixtures for the AFGEN lane-B review-board tests, and nothing else.

The helpers live in `afgen_review_board_support.py`; see that module's
docstring for why they are not in here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import afgen_review_board_support as support        # noqa: E402


@pytest.fixture(scope="session")
def module():
    return support.RB


@pytest.fixture(scope="session")
def frozen():
    """The module lane B imports and must not edit."""
    return support.AR


@pytest.fixture(scope="session")
def accepted() -> dict:
    return support.accepted()


@pytest.fixture(scope="session")
def fixture_column() -> dict:
    return support.fixture_column("A")


@pytest.fixture(scope="session")
def columns(fixture_column) -> list:
    return [fixture_column, support.shrunken(fixture_column)]
