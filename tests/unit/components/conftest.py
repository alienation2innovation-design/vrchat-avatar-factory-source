"""Fixtures for the component contract tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import lordz_synthetic  # noqa: E402


@pytest.fixture
def contract_fixture_root(tmp_path):
    return lordz_synthetic.write_contract_tree(tmp_path)
