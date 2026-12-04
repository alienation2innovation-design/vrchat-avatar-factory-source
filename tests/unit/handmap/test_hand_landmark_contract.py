from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from factory.handmap import (
    DIGITS,
    PAD_SURFACES,
    SIDES,
    SURFACE_REGIONS,
    load_contract,
    validate_contract,
    validate_record,
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _contract():
    return load_contract(
        _repo_root() / "contracts" / "hand-landmarks" / "zyvrax-hand-5.json"
    )


def _make_side(contract, side: str, subject_digest: str) -> list[dict]:
    rows: list[dict] = []
    n = 0
    for digit in DIGITS:
        for joint in contract.digit_joints[digit]:
            n += 1
            rows.append(
                {
                    "id": f"{side}.digit.{digit}.{joint}",
                    "kind": "digit_joint",
                    "digit": digit,
                    "joint": joint,
                    "position_m": [n * 0.001, n * 0.001 + 0.0001, n * 0.001 + 0.0002],
                    "provenance": "MEASURED",
                    "confidence": 0.95,
                    "source_mesh_sha256": subject_digest,
                }
            )
    for surface in SURFACE_REGIONS:
        n += 1
        rows.append(
            {
                "id": f"{side}.surface.{surface}",
                "kind": "surface",
                "surface": surface,
                "position_m": [n * 0.001, n * 0.001 + 0.0001, n * 0.001 + 0.0002],
                "provenance": "DERIVED",
                "confidence": 0.8,
            }
        )
    for pad in PAD_SURFACES:
        n += 1
        rows.append(
            {
                "id": f"{side}.surface.{pad}",
                "kind": "surface",
                "surface": pad,
                "position_m": [n * 0.001, n * 0.001 + 0.0001, n * 0.001 + 0.0002],
                "contact_normal": [0.0, -1.0, 0.0],
                "provenance": "MEASURED",
                "confidence": 0.9,
                "source_mesh_sha256": subject_digest,
            }
        )
    rows.append(
        {
            "id": f"{side}.wrist.attachment_ring",
            "kind": "wrist_interface",
            "source_kind": "ANATOMY",
            "anatomical_provenance": True,
            "position_m": [0.02, 0.0, 0.01],
            "provenance": "MEASURED",
            "confidence": 0.92,
            "source_mesh_sha256": subject_digest,
        }
    )
    return rows


def _make_record(contract):
    subject_digest = "a" * 64
    return {
        "schema": "af-hand-landmark-record/1",
        "subject": {"mesh_sha256": subject_digest},
        "mirrored": False,
        "bilateral_requirement": True,
        "sides": {
            side: {"landmarks": _make_side(contract, side, subject_digest)}
            for side in SIDES
        },
    }


def _landmark(record: dict, side: str, landmark_id: str) -> dict:
    for row in record["sides"][side]["landmarks"]:
        if row["id"] == landmark_id:
            return row
    raise AssertionError(f"missing landmark {landmark_id}")


def test_contract_validates_against_its_declared_schema():
    contract = _contract()
    assert validate_contract(contract.data) == []


def test_well_formed_both_side_record_passes():
    contract = _contract()
    assert validate_record(_make_record(contract), contract) == []


def test_substituted_landmark_is_refused_by_name():
    contract = _contract()
    record = _make_record(contract)
    bad = _landmark(record, "Left", "Left.digit.Thumb.CMC")
    bad["substituted"] = True
    problems = validate_record(record, contract)
    assert any("Left.digit.Thumb.CMC" in p and "substituted" in p for p in problems)


def test_undeclared_mirror_is_refused():
    contract = _contract()
    record = _make_record(contract)
    mirrored = _landmark(record, "Right", "Right.digit.Index.MCP")
    mirrored["mirrored_from"] = "Left.digit.Index.MCP"
    problems = validate_record(record, contract)
    assert any("Right.digit.Index.MCP" in p and "mirrored" in p for p in problems)


def test_borrowed_vertex_index_is_refused():
    contract = _contract()
    record = _make_record(contract)
    bad = _landmark(record, "Right", "Right.digit.Middle.PIP")
    bad["borrowed_vertex_index"] = 4912
    problems = validate_record(record, contract)
    assert any("Right.digit.Middle.PIP" in p and "borrowed vertex" in p for p in problems)


def test_cuff_sourced_wrist_cannot_claim_anatomical_provenance():
    contract = _contract()
    record = _make_record(contract)
    wrist = _landmark(record, "Left", "Left.wrist.attachment_ring")
    wrist["source_kind"] = "COSTUME_BOUNDARY"
    wrist["anatomical_provenance"] = True
    problems = validate_record(record, contract)
    assert any("Left.wrist.attachment_ring" in p and "anatomical" in p for p in problems)


def test_thumb_given_pip_is_refused():
    contract = _contract()
    record = _make_record(contract)
    thumb = _landmark(record, "Right", "Right.digit.Thumb.MCP")
    thumb["joint"] = "PIP"
    problems = validate_record(record, contract)
    assert any("thumb may not declare PIP" in p for p in problems)


def test_measured_landmark_from_other_subject_digest_is_refused():
    contract = _contract()
    record = deepcopy(_make_record(contract))
    bad = _landmark(record, "Left", "Left.digit.Index.PIP")
    bad["source_mesh_sha256"] = "b" * 64
    problems = validate_record(record, contract)
    assert any("Left.digit.Index.PIP" in p and "subject mesh digest" in p for p in problems)
