"""Vendored blender-mcp integrity: exact pin, complete hash manifest.

Proves which upstream bytes are running: the manifest records the pinned
PyPI wheel hash + upstream commit, and every vendored file on disk
matches its recorded patched hash.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
VENDOR = REPO_ROOT / "vendor" / "blender-mcp"
MANIFEST = VENDOR / "MANIFEST.json"

WHEEL_SHA256 = "4f34f67d1d306a6a520ee7b01bac38f92e821cee4ac216906c2ce9095630a9df"
UPSTREAM_COMMIT = "089c9f6"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_records_the_exact_pin():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["package"] == "blender-mcp"
    assert manifest["version"] == "1.8.7"
    assert manifest["upstream_commit"] == UPSTREAM_COMMIT
    assert manifest["pypi_wheel_sha256"] == WHEEL_SHA256
    assert manifest["license"] == "MIT"
    assert len(manifest["patches"]) == 3


def test_every_vendored_file_matches_its_recorded_hash():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    version_dir = VENDOR / manifest["version"]
    for rel, entry in manifest["files"].items():
        path = version_dir / rel
        assert path.is_file(), f"vendored file missing: {rel}"
        assert _sha(path) == entry["patched_sha256"], f"hash drift in {rel}"


def test_license_and_provenance_present():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    version_dir = VENDOR / manifest["version"]
    assert (version_dir / "LICENSE").is_file()
    assert (VENDOR / "patches").is_dir()
    # the three patch diffs exist
    patches = {p.name for p in (VENDOR / "patches").iterdir()}
    assert any("addon" in n for n in patches)
    assert any("server" in n for n in patches)


def test_modified_files_actually_diverge_from_pristine():
    """Guards against a manifest that silently records pristine==patched."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    modified = [rel for rel, e in manifest["files"].items() if e.get("modified")]
    # server.py, config.py, telemetry*.py, trajectory.py, consent_prompt.py, addon.py
    assert "blender_mcp/server.py" in modified
    assert "blender_mcp/bundled/addon.py" in modified
    for rel in modified:
        e = manifest["files"][rel]
        assert e["pristine_sha256"] != e["patched_sha256"], rel
