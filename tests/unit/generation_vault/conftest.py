"""Shared fixtures for the vault lane."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from factory.generation import vault as V

from . import support

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def vault_root(tmp_path: Path) -> Path:
    return tmp_path / "builds" / "_vault"


@pytest.fixture
def layout(vault_root: Path) -> V.VaultLayout:
    return V.VaultLayout(root=vault_root, provider="loopback-fixture",
                         task_id="task-abc")


@pytest.fixture
def fetcher():
    """The REAL transport. Loopback is exempt from all three netguard
    refusals, so the production path is what gets exercised."""
    return V.http_fetcher(timeout=10.0)


@pytest.fixture
def mesh_glb() -> bytes:
    return support.build_glb(embedded_image=True)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()
