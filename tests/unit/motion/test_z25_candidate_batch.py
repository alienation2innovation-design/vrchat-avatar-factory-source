"""Reproducible conversion of the historical pose into explicit samples."""
from __future__ import annotations

import json

import pytest

from factory.motion import probeconfig
from tools.af import z25_candidate_batch as batch


def _pose(sign):
    return {
        "cmc_axis_palm": [0.7, 0.5 * sign, -0.4], "cmc_deg": 59.0 * sign,
        "mcp_axis_palm": [0.1 * sign, 0.7, 0.7 * sign], "mcp_deg": 40.0,
        "ip_axis_palm": [0.1 * sign, 0.7, 0.7 * sign], "ip_deg": 80.0,
        "host_proxy_gap_mm": 2.0,
    }


def _legacy():
    return {
        "finger_table": {
            "axis_palm": [0.0, 1.0, 0.0], "sign": -1.0,
            "Proximal": 35.0, "Intermediate": 45.0, "Distal": 30.0,
        },
        "Left": _pose(1.0),
        "Right": _pose(-1.0),
    }


def test_generator_preserves_independent_side_fractions_and_pose_components():
    plan = {"schema": "af-z25-refinement-fractions/1", "sides": {
        "Left": [0.0, 0.25, 1.0], "Right": [0.0, 0.75, 1.0]}}

    document = batch.make_batch(_legacy(), plan,
                                source_config_sha256="a" * 64)
    normal = probeconfig.normalise(document)

    assert normal["sides"]["Left"][0]["fractions"] == [0.0, 0.25, 1.0]
    assert normal["sides"]["Right"][0]["fractions"] == [0.0, 0.75, 1.0]
    assert normal["sides"]["Left"][0]["pose"]["cmc_deg"] == 59.0
    assert normal["sides"]["Right"][0]["pose"]["cmc_deg"] == -59.0
    assert "host_proxy_gap_mm" not in normal["sides"]["Left"][0]["pose"]
    assert document["provenance"]["bilateral_derivation"] == "INDEPENDENT"


def test_generator_refuses_a_fraction_plan_missing_either_side():
    plan = {"schema": "af-z25-refinement-fractions/1",
            "sides": {"Left": [0.0, 1.0]}}

    with pytest.raises(ValueError, match="Right"):
        batch.make_batch(_legacy(), plan, source_config_sha256="a" * 64)


def test_writer_refuses_to_overwrite_an_existing_batch(tmp_path):
    output = tmp_path / "batch.json"
    output.write_text("keep me", encoding="utf-8")
    document = batch.make_batch(
        _legacy(), {"schema": "af-z25-refinement-fractions/1",
                    "sides": {"Left": [0.0, 1.0],
                              "Right": [0.0, 1.0]}},
        source_config_sha256="a" * 64)

    with pytest.raises(FileExistsError):
        batch.write_new(output, document)
    assert output.read_text(encoding="utf-8") == "keep me"


def test_writer_emits_stable_sorted_json(tmp_path):
    output = tmp_path / "batch.json"
    document = batch.make_batch(
        _legacy(), {"schema": "af-z25-refinement-fractions/1",
                    "sides": {"Left": [0.0, 1.0],
                              "Right": [0.0, 1.0]}},
        source_config_sha256="a" * 64)

    batch.write_new(output, document)

    assert json.loads(output.read_text(encoding="utf-8")) == document
    assert output.read_bytes().endswith(b"\n")
