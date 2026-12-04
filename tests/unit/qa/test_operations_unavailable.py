"""Codex review of 5b8c9d99, items 2 and 3: operations that do not exist stay explicit and fail closed. A schema, a state-machine table or a record-shape
validator must never be read as the operation it describes."""
from __future__ import annotations

import pytest

from factory.qa import face_assembly as FA
from factory.qa import operations as OPS

NAMES = ["complete_face_producer", "fidelity_measurement_tool", "mission_card_emitter", "vrchat_runtime_audits"]
# implemented 2026-10-08 (factory.qa.face_records) and therefore no longer registered unavailable; their negatives live in test_face_records_live.py
IMPLEMENTED = ["region_accept", "verified_complete_baseline_receipt", "verified_complete_baseline_transition"]


def test_exactly_the_named_operations_are_registered_unavailable():
    assert sorted(OPS.UNAVAILABLE) == sorted(NAMES)
    assert all(OPS.available(n) is False for n in NAMES)
    assert {d["gap"] for d in OPS.describe()} == {"GAP-1", "GAP-3", "GAP-5", "GAP-6"}


@pytest.mark.parametrize("name", NAMES)
def test_every_unavailable_operation_raises_and_names_its_gap(name):
    with pytest.raises(OPS.OperationUnavailable, match="not implemented") as ei:
        OPS.require(name)
    assert OPS.UNAVAILABLE[name][0] in str(ei.value) and "Nothing was produced, recorded or verified" in str(ei.value)


def test_an_unknown_operation_name_is_an_error_not_availability():
    with pytest.raises(KeyError):
        OPS.available("region_acept")
    with pytest.raises(KeyError):
        OPS.require("region_acept")


def test_implemented_operations_are_not_registered_and_their_old_stubs_are_gone():
    assert not set(IMPLEMENTED) & set(OPS.UNAVAILABLE)
    assert not hasattr(FA, "accept_region") and not hasattr(FA, "record_verified_complete_baseline")
    from factory.qa import face_records as FR
    for fn in ("region_accept", "baseline_review", "baseline_verify", "resolve_baseline", "resolve_region_acceptance", "resolve_verdict"):
        assert callable(getattr(FR, fn))


def test_the_complete_face_producer_still_raises():
    with pytest.raises(OPS.OperationUnavailable, match="GAP-3"):
        FA.produce_complete_face()


def test_a_state_machine_edge_is_a_table_entry_and_the_table_alone_records_nothing():
    """The edge exists in the table; only face_records.baseline_verify applies it, and only with a live review row and Gary's live verdict."""
    assert FA.transition_allowed("assembly", "COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "VERIFIED_COMPLETE_BASELINE") is True


def test_a_non_synthetic_completion_claim_is_refused_because_no_producer_exists():
    names = ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"]
    evidence = {k: True for k in FA.BASELINE_PRECONDITIONS}
    real = FA.baseline_construction_report(names, evidence=evidence, synthetic_control=False, candidate_sha256="b" * 64)
    assert real["ok"] is False and "state" not in real and real["producer_available"] is False
    assert any("complete_face_producer" in p for p in real["problems"])
    synth = FA.baseline_construction_report(names, evidence=evidence, synthetic_control=True, candidate_sha256="b" * 64)
    assert synth["ok"] is True and synth["state"] == "COMPLETE_ASSEMBLY_REVIEW_REQUIRED" and synth["synthetic_control"] is True
    assert synth["producer_available"] is False and synth["preconditions_are_caller_asserted"] is True
    assert synth["authority"] == {"current": False, "certified": False, "promoted": False}


def test_the_mission_card_schema_has_no_emitter_and_the_registry_says_so():
    import importlib.util
    assert importlib.util.find_spec("tools.af.mission_card") is None
    with pytest.raises(OPS.OperationUnavailable, match="GAP-1"):
        OPS.require("mission_card_emitter")


def test_the_avatar_cli_wires_the_face_record_commands_to_face_records_only():
    from pathlib import Path
    src = (Path(__file__).resolve().parents[3] / "factory/avatar/cli.py").read_text("utf-8")
    for cmd in ("face-verdict", "region-accept", "baseline-review", "baseline-verify", "baseline-status", "fidelity-record"):
        assert f'"{cmd}"' in src
    assert "FR.region_accept(" in src and "FR.baseline_verify(" in src and "FR.record_gary_verdict(" in src
    assert "--producer-receipt" in src and "FR.record_fidelity_receipt(" in src and "left_packet" not in src
