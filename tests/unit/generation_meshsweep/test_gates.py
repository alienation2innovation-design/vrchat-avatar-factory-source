"""The two controls, and the fact that they are NOT symmetric.

`N3-M0` is a HARD GATE because the run it reproduces recorded complete
conditioning provenance. `N3-S0` is NOT, because the run it
reconstructs recorded `image_sha256: null` on its one slot. Treating
the second like the first would manufacture a regression out of an
absence of evidence, which is the failure this whole milestone is
written against.

These tests are about the SHAPE of the two claims, not about any
particular measured outcome — a later wave that regenerates at a
different seed must not be able to quietly turn one into the other.
"""

from __future__ import annotations

import re

import pytest

from factory.generation import meshsweep as MS


def test_the_control_conditioning_gate_is_declared_hard():
    document = {"recipes": {MS.MV_RECIPE_ID: {"images": {
        slot: {"sha256": sha}
        for slot, sha in MS.N2C_SLOT_SHA256.items()}}}}
    gate = MS.verify_control_conditioning(document)
    assert gate["hard"] is True
    assert gate["matched"] is True
    assert set(gate["slots"]) == set(MS.N2C_SLOT_SHA256)


def test_a_single_changed_conditioning_byte_fails_the_control_gate():
    """The gate must fail on the SLOT that moved, and name it."""
    images = {slot: {"sha256": sha}
              for slot, sha in MS.N2C_SLOT_SHA256.items()}
    images["left"] = {"sha256": "0" * 64}
    document = {"recipes": {MS.MV_RECIPE_ID: {"images": images}}}
    gate = MS.verify_control_conditioning(document)
    assert gate["matched"] is False
    assert gate["slots"]["front"]["match"] is True
    assert gate["slots"]["left"]["match"] is False


def test_a_missing_slot_fails_the_control_gate_rather_than_passing():
    """Absence of evidence is not success: a slot that was not emitted
    at all must not read as agreement."""
    document = {"recipes": {MS.MV_RECIPE_ID: {"images": {
        "front": {"sha256": MS.N2C_SLOT_SHA256["front"]}}}}}
    gate = MS.verify_control_conditioning(document)
    assert gate["matched"] is False
    assert gate["slots"]["left"]["actual"] is None


def test_the_two_pinned_digests_are_well_formed_and_distinct():
    for sha in (MS.N2C_MESH_SHA256, MS.N1B_MESH_SHA256,
                *MS.N2C_SLOT_SHA256.values()):
        assert re.fullmatch(r"[0-9a-f]{64}", sha), sha
    assert MS.N2C_MESH_SHA256 != MS.N1B_MESH_SHA256


def test_the_single_view_row_carries_its_limitation_in_words():
    """The limitation must travel with the row, not live in a report
    somebody may not read. It must say the difference is expected, and
    it must NOT claim the question has been settled."""
    note = MS.S0_IS_NOT_A_GATE.lower()
    assert "not a regression" in note
    assert "image_sha256: null" in note
    assert "cannot be settled" in note
    assert "reconstructs" in note


def test_nothing_in_this_module_approves_anything():
    approves = MS.APPROVES.lower()
    assert approves.startswith("nothing")
    assert "gary is the visual gate" in approves


def test_a_refused_setting_stays_on_the_ledger_with_its_reason():
    """A row whose extractor cannot run is a RESULT, not a gap. It must
    keep its identity, carry the verbatim rejection, and never be
    silently swapped for a different variable."""
    probe = {"importable": {"backend-x": "ModuleNotFoundError: nope"}}
    verdict = MS.backend_verdict(probe, "other-extractor", "backend-x")
    assert verdict["usable"] is False
    assert "ModuleNotFoundError" in verdict["reason"]

    row = MS.rows_by_id()["N3-M3"]
    entry = MS.ledger_row(row, None, None,
                          refused={"reason": verdict["reason"],
                                   "evidence": probe})
    assert entry["candidate_id"] == "N3-M3"
    assert entry["refused"] is True
    assert "ModuleNotFoundError" in entry["refused_reason"]
    assert entry["ok"] is False
    assert entry["mesh_sha256"] is None
    assert entry["solidity"] is None


def test_only_the_row_whose_value_needs_the_backend_is_refused():
    """The refusal must land on the row that moved the setting, and on
    no other. A probe result is not a licence to fail the sweep."""
    probe = {"method": "probe", "importable": {"backend-x": "no"},
             "verdicts": {"dmc": {"usable": False,
                                  "reason": "backend-x is absent"}}}
    refused = {row["id"] for row in MS.ROWS
               if MS.refusal_for(row, probe) is not None}
    assert refused == {"N3-M3"}


def test_a_row_is_not_refused_when_the_probe_found_the_backend():
    probe = {"verdicts": {"dmc": {"usable": True, "reason": "present"}}}
    assert all(MS.refusal_for(row, probe) is None for row in MS.ROWS)


def test_assembled_rows_report_absence_rather_than_inventing_a_value(
        tmp_path):
    probe = {"verdicts": {"dmc": {"usable": False, "reason": "absent"}}}
    entries = {e["candidate_id"]: e
               for e in MS.assemble_rows(MS.ROWS[:6],
                                         candidates_dir=tmp_path,
                                         probe=probe)}
    assert entries["N3-M3"]["refused"] is True
    for entry in entries.values():
        assert entry["mesh_sha256"] is None
        assert entry["solidity"] is None
        assert entry["ok"] is False


def test_an_importable_backend_is_usable_and_an_unknown_one_is_unknown():
    assert MS.backend_verdict(
        {"importable": {"b": True}}, "s", "b")["usable"] is True
    unknown = MS.backend_verdict({"importable": {}}, "s", "b")
    assert unknown["usable"] is None, "absent evidence is not a False"


@pytest.mark.parametrize("field", ["mean_wall_from_volume_mm",
                                   "thin_area_fraction",
                                   "vertex_components",
                                   "manifold_edge_shells"])
def test_an_unmeasured_row_reports_none_and_never_a_default(field):
    row = MS.rows_by_id()["N3-M1"]
    entry = MS.ledger_row(row, {"ok": True}, {"units": {}})
    assert entry["solidity"][field] is None
