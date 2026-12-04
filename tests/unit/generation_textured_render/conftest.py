"""Fixtures for the AF-C1 lane E textured-render tests, and nothing
else. The helpers live in `afgen_textured_support.py`."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import afgen_textured_support as support        # noqa: E402


@pytest.fixture(scope="session")
def module():
    return support.TR


@pytest.fixture(scope="session")
def frozen_board():
    return support.ARB


@pytest.fixture(scope="session")
def frozen_render():
    return support.AR


@pytest.fixture(scope="session")
def namespace(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("textured_ns")


@pytest.fixture(scope="session")
def synthetic_column(namespace) -> dict:
    return support.synthetic_column(namespace)


@pytest.fixture(scope="session")
def untextured_column(namespace) -> dict:
    return support.untextured_column(namespace)


@pytest.fixture(scope="session")
def rendered(tmp_path_factory) -> dict:
    """ONE full run, shared by every blender-marked test.

    Session-scoped because a full run launches Blender twice -- once
    for EEVEE and once for the frozen Workbench companion -- and doing
    that per test would make the suite unusable. The tests that consume
    it are all marked `blender`, so on a machine without the pinned
    executable this fixture is never built.
    """
    if not support.blender_available():
        pytest.skip("the pinned Blender is absent")
    root = tmp_path_factory.mktemp("textured_run")
    result = support.run_job(root)
    result["namespace"] = root
    return result
