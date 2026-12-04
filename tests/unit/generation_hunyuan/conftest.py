"""Fixtures for the runtime-provider lane.

The `gpu` marker is what keeps this suite honest on a machine with no
card: everything GPU-touching skips, and nothing is ever faked or
forced. A skipped GPU test is a true report about the machine; a
mocked one is a false report about the model.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.generation.providers.hunyuan import runtime_env, weights

WORKTREE = Path(__file__).resolve().parents[3]


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "gpu: needs the isolated runtime AND a working CUDA device; "
        "skipped, never faked, when either is absent")


@pytest.fixture(scope="session")
def env_report():
    return runtime_env.probe_environment()


@pytest.fixture(scope="session")
def gpu_ready(env_report):
    if not env_report.get("gate_passed"):
        pytest.skip(
            f"STEP ZERO gate not passed: {env_report.get('reason')}")
    return env_report


@pytest.fixture
def sample_lock(tmp_path):
    """A structurally valid lock over two real, tiny files."""
    root = tmp_path / "models" / "demo-model"
    root.mkdir(parents=True)
    files = {}
    for name, payload in (("config.json", b'{"a": 1}'),
                          ("weights.safetensors", b"\x00\x01\x02\x03")):
        path = root / name
        path.write_bytes(payload)
        files[name] = {
            "sha256": weights.file_sha256(path),
            "bytes": len(payload),
            "url": f"https://example.invalid/{name}",
        }
    lock = {
        "lock_version": weights.LOCK_VERSION,
        "models": {
            "demo-model": {
                "model_key": "demo-model",
                "source": "https://example.invalid/demo-model",
                "revision": "0" * 40,
                "licence_key": "demo-licence",
                "install_subdir": "demo-model",
                "files": files,
            },
        },
    }
    lock_path = tmp_path / "MODELS.lock.json"
    weights.write_lock(lock_path, lock)
    return {"lock": lock, "path": lock_path, "root": root,
            "models_root": tmp_path / "models"}


@pytest.fixture
def real_lock_path():
    return weights.default_lock_path()


@pytest.fixture
def sample_pack(tmp_path):
    """A minimal pack that passes the gate, plus its root directory."""
    root = tmp_path / "pack"
    root.mkdir()
    views = {}
    for role in ("front", "left"):
        path = root / f"{role}.png"
        path.write_bytes(b"not-a-real-png-but-a-real-file")
        views[role] = {
            "path": path.name,
            "sha256": "a" * 64 if role == "front" else "b" * 64,
            "source_sha256": "c" * 64,
            "alpha_cut": True,
        }
    pack = {
        "pack_version": "test-pack",
        "sheet_sha256": "c" * 64,
        "views": views,
        "rights": {
            "reference_ownership": "OWNED_ORIGINAL",
            "exact_reproduction": False,
            "neural_reconstruction_authorization":
                "allowed from owned project reference",
            "commercial_clearance":
                "PENDING - Beeruz protected-character + naming review "
                "(LB-17)",
        },
        "excluded_views_proven_absent": [
            {"path": "graffiti.png", "sha256": "9eac8bff" + "0" * 56,
             "classification": "EXCLUDED_FROM_DESIGN_TARGET"},
        ],
    }
    (root / "reference_pack.json").write_text(
        json.dumps(pack, indent=2, sort_keys=True), encoding="utf-8")
    return {"pack": pack, "root": root}
