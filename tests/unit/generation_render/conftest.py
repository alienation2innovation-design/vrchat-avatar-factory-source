"""Fixtures for the AFGEN lane-C render tests, and nothing else.

The helpers live in `afgen_render_support.py`, not here. Several test
directories in this repo each have a `conftest.py`, and a test that
does `from conftest import ...` gets whichever one was imported first
when more than one directory is collected in the same run -- which
passes when this directory is run alone and fails when the whole suite
runs. A uniquely named module cannot be shadowed that way.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import afgen_render_support as support        # noqa: E402


@pytest.fixture(scope="session")
def module():
    return support.AR


@pytest.fixture(scope="session")
def fixture_path() -> Path:
    return support.FIXTURE_GLB


@pytest.fixture(scope="session")
def fixture_facts() -> dict:
    return support.fixture_facts()


@pytest.fixture(scope="session")
def fixture_mesh() -> dict:
    return support.load_fixture()


@pytest.fixture(scope="session")
def fixture_placement(fixture_mesh) -> dict:
    return support.place_fixture(fixture_mesh)
