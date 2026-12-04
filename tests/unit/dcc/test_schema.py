"""The DCC exchange and return contracts.

Every test here is a REFUSAL fixture: a manifest that would have been
accepted by a validator that only checked shape, asserted to be refused
now. A schema that merely parses is not a contract.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.dcc.model import Artifact, ToolState
from factory.dcc.schema import DccContractError, load_and_validate

DIGEST = "a" * 64


def write_json(path: Path, document: dict) -> Path:
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")
    return path


def valid_exchange(tmp_path: Path) -> dict:
    return {
        "schema": "af-dcc-exchange/1",
        "operation_id": "lord-z-dcc-pilot-20260919T000000Z",
        "avatar_id": "lord-z",
        "mission_id": "lord-z-phase-2",
        "lineage_id": "lord-z-full-rebuild-v1",
        "candidate_id": "lord-z-dcc-pilot-candidate",
        "parent_candidate_sha256": "b" * 64,
        "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED",
        "units": "METERS",
        "tool_capability": "TOPOLOGY_TRANSFER",
        "tool_version_required": "unpinned-evaluation",
        "permitted_changes": ["VERTEX_POSITIONS"],
        "frozen_properties": ["VERTEX_ORDER", "OBJECT_OWNERSHIP"],
        "artifacts": [
            {"role": "target", "path": "builds/_work/target.obj",
             "sha256": DIGEST, "bytes": 1024},
        ],
        "review_images": ["builds/_work/boards/target-front-clay.png"],
    }


def valid_return(tmp_path: Path) -> dict:
    return {
        "schema": "af-dcc-return/1",
        "exchange_sha256": DIGEST,
        "attempt_id": "attempt-001",
        "operator": "gary",
        "topology_mode": "PRESERVED",
        "authoring_note": "Restored the collar silhouette the reducer flattened.",
        "artifacts": [
            {"role": "game_resolution_mesh", "path": "builds/_work/out.obj",
             "sha256": DIGEST, "bytes": 2048},
        ],
        "review_images": ["builds/_work/boards/candidate-front-clay.png"],
    }


def test_tool_state_is_closed():
    assert {s.value for s in ToolState} == {
        "ABSENT", "INSTALLED_UNVERIFIED", "READY",
        "VERSION_MISMATCH", "LICENSE_ACTION_REQUIRED", "REFUSED",
    }


def test_artifact_is_immutable():
    row = Artifact(role="target", path="a/b.obj", sha256=DIGEST, bytes=1)
    with pytest.raises(Exception):
        row.path = "elsewhere.obj"


def test_a_valid_exchange_loads(tmp_path: Path):
    path = write_json(tmp_path / "exchange.json", valid_exchange(tmp_path))
    assert load_and_validate(path, "exchange")["avatar_id"] == "lord-z"


def test_exchange_refuses_path_escape(tmp_path: Path):
    manifest = valid_exchange(tmp_path)
    manifest["artifacts"][0]["path"] = "../source.obj"
    path = write_json(tmp_path / "exchange.json", manifest)
    with pytest.raises(DccContractError, match="repository-relative"):
        load_and_validate(path, "exchange")


def test_exchange_refuses_absolute_path(tmp_path: Path):
    manifest = valid_exchange(tmp_path)
    manifest["artifacts"][0]["path"] = "C:/Windows/system32/target.obj"
    path = write_json(tmp_path / "exchange.json", manifest)
    with pytest.raises(DccContractError, match="repository-relative"):
        load_and_validate(path, "exchange")


def test_exchange_refuses_short_digest(tmp_path: Path):
    manifest = valid_exchange(tmp_path)
    manifest["artifacts"][0]["sha256"] = "abc123"
    path = write_json(tmp_path / "exchange.json", manifest)
    with pytest.raises(DccContractError):
        load_and_validate(path, "exchange")


def test_exchange_refuses_uppercase_digest(tmp_path: Path):
    manifest = valid_exchange(tmp_path)
    manifest["artifacts"][0]["sha256"] = "A" * 64
    path = write_json(tmp_path / "exchange.json", manifest)
    with pytest.raises(DccContractError):
        load_and_validate(path, "exchange")


def test_exchange_refuses_zero_bytes(tmp_path: Path):
    manifest = valid_exchange(tmp_path)
    manifest["artifacts"][0]["bytes"] = 0
    path = write_json(tmp_path / "exchange.json", manifest)
    with pytest.raises(DccContractError):
        load_and_validate(path, "exchange")


def test_exchange_refuses_an_unknown_field(tmp_path: Path):
    manifest = valid_exchange(tmp_path)
    manifest["sneaky_override"] = True
    path = write_json(tmp_path / "exchange.json", manifest)
    with pytest.raises(DccContractError):
        load_and_validate(path, "exchange")


def test_exchange_requires_a_parent_candidate(tmp_path: Path):
    manifest = valid_exchange(tmp_path)
    manifest.pop("parent_candidate_sha256")
    path = write_json(tmp_path / "exchange.json", manifest)
    with pytest.raises(DccContractError, match="parent_candidate_sha256"):
        load_and_validate(path, "exchange")


def test_exchange_requires_review_images(tmp_path: Path):
    manifest = valid_exchange(tmp_path)
    manifest["review_images"] = []
    path = write_json(tmp_path / "exchange.json", manifest)
    with pytest.raises(DccContractError):
        load_and_validate(path, "exchange")


def test_a_valid_return_loads(tmp_path: Path):
    path = write_json(tmp_path / "return.json", valid_return(tmp_path))
    assert load_and_validate(path, "return")["topology_mode"] == "PRESERVED"


def test_return_requires_parent_exchange_digest(tmp_path: Path):
    manifest = valid_return(tmp_path)
    manifest.pop("exchange_sha256")
    path = write_json(tmp_path / "return.json", manifest)
    with pytest.raises(DccContractError, match="exchange_sha256"):
        load_and_validate(path, "return")


def test_return_refuses_an_undeclared_topology_mode(tmp_path: Path):
    manifest = valid_return(tmp_path)
    manifest["topology_mode"] = "PROBABLY_FINE"
    path = write_json(tmp_path / "return.json", manifest)
    with pytest.raises(DccContractError):
        load_and_validate(path, "return")


def test_return_refuses_path_escape(tmp_path: Path):
    manifest = valid_return(tmp_path)
    manifest["artifacts"][0]["path"] = "../../escaped.obj"
    path = write_json(tmp_path / "return.json", manifest)
    with pytest.raises(DccContractError, match="repository-relative"):
        load_and_validate(path, "return")


def test_return_requires_an_authoring_note(tmp_path: Path):
    manifest = valid_return(tmp_path)
    manifest["authoring_note"] = ""
    path = write_json(tmp_path / "return.json", manifest)
    with pytest.raises(DccContractError):
        load_and_validate(path, "return")


def test_an_unknown_schema_name_is_refused(tmp_path: Path):
    path = write_json(tmp_path / "exchange.json", valid_exchange(tmp_path))
    with pytest.raises(DccContractError, match="unknown schema"):
        load_and_validate(path, "not-a-schema")
