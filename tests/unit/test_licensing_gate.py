"""AT-2 — licensing gate.

A build request referencing an asset ID not present in
assets/REGISTRY.json must be refused before Blender launches, with an
error naming the asset and the registry path. The fully-procedural case
(no references) passes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.licensing import (
    DEFAULT_REGISTRY_PATH,
    LicensingError,
    check_asset_references,
    load_registry,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def write_registry(tmp_path, data) -> Path:
    path = tmp_path / "REGISTRY.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_shipped_registry_records_are_complete_and_commercially_safe():
    """M0 shipped an empty registry; M1A added the first owned-original
    entry (the body cage); M1A-R4-S0 added the Gary-approved CC0
    production base selection; I1 added the vendored MIT blender-mcp
    tool dependency; LB-0 added the first 'internal-reference' entry
    (the Lord Beeruz concept art). The durable contract: every shipped
    record is complete, and every entry's license class is explicitly
    accounted for (owned-original; verified CC0 with preserved
    evidence; a permissive-code MIT/BSD dependency with a pinned hash
    + preserved LICENSE; or internal-reference — internal-only concept
    art that is NEVER shipped, never enters a built avatar, and must
    carry an explicit not-yet-cleared commercial posture rather than a
    commercial claim). Anything else is refused."""
    registry = load_registry(DEFAULT_REGISTRY_PATH)
    assert "body-cage-v2" in registry["assets"]
    assert "production-base-body" in registry["assets"]
    assert "blender-mcp" in registry["assets"]
    for asset_id, entry in registry["assets"].items():
        for field in ("source", "license", "record", "date"):
            assert entry.get(field), (asset_id, field)
        assert entry["license"] in ("owned-original", "CC0", "MIT",
                                    "internal-reference"), \
            (asset_id, entry["license"])
        if entry["license"] == "owned-original":
            assert "authored in-repo" in entry["source"], asset_id
        elif entry["license"] == "CC0":  # verifiable provenance evidence
            assert "license-evidence" in entry["record"] or "license-evidence" in entry["source"], asset_id
            assert "sha-256" in entry["source"].lower(), asset_id
        elif entry["license"] == "internal-reference":
            # never-shipped internal concept art: an explicit
            # NOT-cleared posture is REQUIRED (no commercial claim),
            # redistribution refused, and a per-file manifest pinned
            assert "NOT YET CLEARED" in entry["commercial_use"], asset_id
            assert "not for redistribution" in entry["redistribution"], asset_id
            assert "MANIFEST" in entry["record"], asset_id
            assert "sha-256" in entry["source"].lower(), asset_id
        else:  # permissive-code (MIT/BSD): pinned hash + preserved LICENSE
            assert "sha-256" in entry["source"].lower(), asset_id
            assert "LICENSE" in entry["record"], asset_id


def test_procedural_no_reference_case_passes():
    assert check_asset_references([], DEFAULT_REGISTRY_PATH) is None


def test_unregistered_asset_is_refused_naming_asset_and_registry():
    with pytest.raises(LicensingError) as excinfo:
        check_asset_references(["cool-hat-model"], DEFAULT_REGISTRY_PATH)
    message = str(excinfo.value)
    assert "cool-hat-model" in message
    assert str(DEFAULT_REGISTRY_PATH) in message


def test_all_offending_assets_reported_at_once():
    with pytest.raises(LicensingError) as excinfo:
        check_asset_references(["hat-a", "hat-b"], DEFAULT_REGISTRY_PATH)
    assert "hat-a" in str(excinfo.value)
    assert "hat-b" in str(excinfo.value)


def test_fully_licensed_asset_passes(tmp_path):
    registry_path = write_registry(
        tmp_path,
        {
            "assets": {
                "cool-hat-model": {
                    "source": "https://example-store.test/cool-hat",
                    "license": "Example Store Commercial License v2",
                    "record": "order #12345",
                    "date": "2026-08-25",
                }
            }
        },
    )
    assert check_asset_references(["cool-hat-model"], registry_path) is None


def test_incomplete_license_record_is_refused(tmp_path):
    registry_path = write_registry(
        tmp_path,
        {"assets": {"cool-hat-model": {"source": "https://example-store.test/cool-hat"}}},
    )
    with pytest.raises(LicensingError) as excinfo:
        check_asset_references(["cool-hat-model"], registry_path)
    message = str(excinfo.value)
    assert "cool-hat-model" in message
    assert "license" in message
    assert "record" in message
    assert "date" in message


def test_missing_registry_file_is_refused(tmp_path):
    with pytest.raises(LicensingError):
        check_asset_references(["anything"], tmp_path / "nope" / "REGISTRY.json")


def test_malformed_registry_is_refused(tmp_path):
    registry_path = tmp_path / "REGISTRY.json"
    registry_path.write_text('{"not_assets": []}', encoding="utf-8")
    with pytest.raises(LicensingError):
        check_asset_references([], registry_path)
