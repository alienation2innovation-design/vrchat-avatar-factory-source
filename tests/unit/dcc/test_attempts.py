"""Isolated attempts and sealed returns.

An attempt is the only place an external application may write. Every
test here is a refusal fixture for a way a return could be attached to
the wrong parent, escape its namespace, or be quietly rewritten after
it was sealed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.dcc.attempts import (AttemptRecord, create_attempt, seal_return,
                                  verify_return)
from factory.dcc.exchange import build_exchange, sha256_file
from factory.dcc.model import DccContractError


def _operation(operation_id: str = "op-a") -> dict:
    return {
        "operation_id": operation_id,
        "avatar_id": "lord-z",
        "mission_id": "lord-z-phase-2",
        "lineage_id": "lord-z-full-rebuild-v1",
        "candidate_id": "lord-z-dcc-pilot",
        "parent_candidate_sha256": "b" * 64,
        "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED",
        "units": "METERS",
        "tool_capability": "TOPOLOGY_TRANSFER",
        "tool_version_required": "unpinned-evaluation",
        "permitted_changes": ["VERTEX_POSITIONS"],
        "frozen_properties": ["VERTEX_ORDER"],
    }


def _sources(tmp_path: Path) -> list[dict]:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    target = src / "target.obj"
    target.write_text("v 0 0 0\nv 1 0 0\n", encoding="utf-8")
    board = src / "target-front-clay.png"
    board.write_bytes(b"\x89PNG target board")
    return [
        {"role": "target_mesh", "source": target},
        {"role": "target_board", "source": board},
    ]


def _exchange(tmp_path: Path, operation_id: str = "op-a"):
    destination = tmp_path / "packages" / operation_id / "exchange"
    return build_exchange(tmp_path, _operation(operation_id),
                          _sources(tmp_path), destination)


def _returned(tmp_path: Path, name: str = "out.obj") -> Path:
    out = tmp_path / "from-wrap"
    out.mkdir(exist_ok=True)
    path = out / name
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n", encoding="utf-8")
    return path


def _returned_files(tmp_path: Path) -> dict:
    """A mesh AND a capture.

    The return contract requires review images, because the spec says
    the operator hands back front/rear/side captures with the target as
    the visible comparison. A return with no picture of what was
    authored is exactly what this refuses.
    """
    out = tmp_path / "from-wrap"
    out.mkdir(exist_ok=True)
    board = out / "candidate-front-clay.png"
    board.write_bytes(b"PNG candidate board")
    return {"game_resolution_mesh": _returned(tmp_path),
            "candidate_board": board}


def _return_manifest(exchange_sha256: str, **over) -> dict:
    document = {
        "schema": "af-dcc-return/1",
        "exchange_sha256": exchange_sha256,
        "attempt_id": "attempt-001",
        "operator": "gary",
        "topology_mode": "PRESERVED",
        "authoring_note": "Restored the collar the reducer flattened.",
    }
    document.update(over)
    return document


# ------------------------------------------------------------- attempts

def test_attempt_is_fresh_and_bound_to_its_exchange(tmp_path: Path):
    record = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, record.manifest_path, "wrap",
                             "attempt-001")
    assert isinstance(attempt, AttemptRecord)
    assert attempt.attempt_id == "attempt-001"
    assert attempt.exchange_sha256 == sha256_file(record.manifest_path)
    assert attempt.path.name == "attempt-001"
    assert attempt.state == "OPEN"
    assert (attempt.path / "attempt.json").is_file()


def test_a_second_attempt_with_the_same_id_is_refused(tmp_path: Path):
    record = _exchange(tmp_path)
    create_attempt(tmp_path, record.manifest_path, "wrap", "attempt-001")
    with pytest.raises(DccContractError):
        create_attempt(tmp_path, record.manifest_path, "wrap", "attempt-001")


def test_a_retry_is_a_new_attempt_id(tmp_path: Path):
    record = _exchange(tmp_path)
    first = create_attempt(tmp_path, record.manifest_path, "wrap", "a-1")
    second = create_attempt(tmp_path, record.manifest_path, "wrap", "a-2")
    assert first.path != second.path
    assert first.exchange_sha256 == second.exchange_sha256


def test_attempt_refuses_a_tampered_exchange(tmp_path: Path):
    record = _exchange(tmp_path)
    victim = record.file("target_mesh")
    victim.write_text("v 9 9 9\n", encoding="utf-8")
    with pytest.raises(DccContractError):
        create_attempt(tmp_path, record.manifest_path, "wrap", "attempt-001")


# -------------------------------------------------------------- returns

def test_a_sealed_return_round_trips(tmp_path: Path):
    record = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, record.manifest_path, "wrap", "a-1")
    manifest = _return_manifest(attempt.exchange_sha256, attempt_id="a-1")
    sealed = seal_return(attempt, manifest,
                         _returned_files(tmp_path))
    assert sealed.is_file()
    document = json.loads(sealed.read_text(encoding="utf-8"))
    assert document["topology_mode"] == "PRESERVED"
    roles = {row["role"] for row in document["artifacts"]}
    assert roles == {"game_resolution_mesh", "candidate_board"}
    assert document["review_images"] == [
        row["path"] for row in document["artifacts"]
        if row["role"] == "candidate_board"]
    assert verify_return(tmp_path, sealed)["attempt_id"] == "a-1"


def test_return_from_another_exchange_is_refused(tmp_path: Path):
    record = _exchange(tmp_path, "op-a")
    attempt = create_attempt(tmp_path, record.manifest_path, "wrap", "a-1")
    manifest = _return_manifest("0" * 64, attempt_id="a-1")
    with pytest.raises(DccContractError, match="wrong exchange"):
        seal_return(attempt, manifest,
                    _returned_files(tmp_path))


def test_return_cannot_write_outside_its_namespace(tmp_path: Path):
    record = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, record.manifest_path, "wrap", "a-1")
    manifest = _return_manifest(attempt.exchange_sha256, attempt_id="a-1")
    with pytest.raises(DccContractError, match="attempt namespace"):
        seal_return(attempt, manifest,
                    {"game_resolution_mesh": Path("../escaped.obj")})


def test_a_sealed_return_is_immutable(tmp_path: Path):
    record = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, record.manifest_path, "wrap", "a-1")
    manifest = _return_manifest(attempt.exchange_sha256, attempt_id="a-1")
    seal_return(attempt, manifest,
                _returned_files(tmp_path))
    with pytest.raises(DccContractError):
        seal_return(attempt, manifest,
                    dict(_returned_files(tmp_path),
                         game_resolution_mesh=_returned(tmp_path, "b.obj")))


def test_seal_does_not_modify_the_returned_source(tmp_path: Path):
    record = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, record.manifest_path, "wrap", "a-1")
    source = _returned(tmp_path)
    before = (sha256_file(source), source.stat().st_size)
    seal_return(attempt,
                _return_manifest(attempt.exchange_sha256, attempt_id="a-1"),
                dict(_returned_files(tmp_path),
                     game_resolution_mesh=source))
    assert (sha256_file(source), source.stat().st_size) == before


def test_verify_return_rereads_the_bytes(tmp_path: Path):
    record = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, record.manifest_path, "wrap", "a-1")
    sealed = seal_return(
        attempt, _return_manifest(attempt.exchange_sha256, attempt_id="a-1"),
        _returned_files(tmp_path))
    document = json.loads(sealed.read_text(encoding="utf-8"))
    victim = Path(tmp_path) / document["artifacts"][0]["path"]
    victim.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(DccContractError):
        verify_return(tmp_path, sealed)


def test_an_undeclared_topology_change_is_refused(tmp_path: Path):
    record = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, record.manifest_path, "wrap", "a-1")
    manifest = _return_manifest(attempt.exchange_sha256, attempt_id="a-1",
                                topology_mode="PROBABLY_FINE")
    with pytest.raises(DccContractError):
        seal_return(attempt, manifest,
                    _returned_files(tmp_path))


def test_a_return_with_no_files_is_refused(tmp_path: Path):
    record = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, record.manifest_path, "wrap", "a-1")
    with pytest.raises(DccContractError):
        seal_return(attempt,
                    _return_manifest(attempt.exchange_sha256,
                                     attempt_id="a-1"), {})


def test_the_attempt_id_in_the_manifest_must_match_the_attempt(
        tmp_path: Path):
    record = _exchange(tmp_path)
    attempt = create_attempt(tmp_path, record.manifest_path, "wrap", "a-1")
    manifest = _return_manifest(attempt.exchange_sha256,
                                attempt_id="somebody-elses-attempt")
    with pytest.raises(DccContractError, match="attempt"):
        seal_return(attempt, manifest,
                    _returned_files(tmp_path))
