"""The 47 required mappings against what Unity actually imported.

`unity-humanoid-parity` existed only as a **dangling `unlocks` target**
until 2026-09-04 — `z9-humanoid-producer` had named it since it was
written and no such node was ever in the DAG, so the comparison it
demands had never been made. It is made here, from a real Unity run.

**Mapping parity passes. Muscle parity is NOT claimed**, and the
contract's own `muscle_groups_status` is why: `muscle_groups` is 46
names with no values and no tolerance, and it forbids claiming muscle
parity while that is true. This file covers the mapping only, and says
so where a reader might otherwise generalise.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = (REPO_ROOT / "docs" / "r14" / "evidence" / "unity-humanoid-parity"
            / "parity.json")
PARITY = REPO_ROOT / "contracts" / "avatar-parity" / "lord-zyvrax.json"
MANIFEST = REPO_ROOT / "manifests" / "lord-zyvrax.json"

RING_SLOTS = {
    "LeftRingProximal", "LeftRingIntermediate", "LeftRingDistal",
    "RightRingProximal", "RightRingIntermediate", "RightRingDistal",
}


@pytest.fixture(scope="module")
def measured():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def contract():
    return json.loads(PARITY.read_text(encoding="utf-8"))["unity_humanoid"]


def test_every_required_slot_was_actually_mapped(measured, contract):
    """The question the node exists to answer.

    `HumanoidFacts` reports which slots Unity MAPPED, not which ones were
    asked for -- its own docstring records why those are different
    questions: "a bone the importer silently declined to map is a bone
    the retargeter will not drive, and nothing downstream would notice."
    """
    assert measured["results"]["required_but_unity_did_not_map"] == []
    assert measured["results"]["required_mappings"] == len(
        contract["required_mappings"]) == 47
    assert measured["results"]["avatar_valid"] is True
    assert measured["results"]["is_human"] is True


def test_the_manifest_and_unity_agree_slot_for_slot_and_bone_for_bone(measured):
    """Not just the same COUNT. The same names, on both sides.

    A manifest that lists 49 mappings and a Unity import that makes 49
    could still disagree about which bone fills which slot, and the
    campaign has a recorded case of the importer silently declining a
    duplicated bone name.
    """
    r = measured["results"]
    assert r["manifest_slots_vs_unity_slots"] == "IDENTICAL (49)"
    assert r["manifest_bone_names_vs_unity_bone_names"] == (
        "IDENTICAL, slot for slot")


def test_ring_is_absent_by_design_in_all_three_places(measured):
    """Four-digit anatomy, evidenced rather than assumed.

    The brief asked whether Ring is left unmapped or silently filled.
    Answer: unmapped, and declared so in the contract, the manifest AND
    Unity's own report -- with zero undeclared empty slots, so an absent
    Ring cannot read as an accident and an accidental gap could not hide
    among the intentional ones.
    """
    r = measured["results"]
    assert r["intentionally_unmapped_vs_unity_declared_unmapped"] == "IDENTICAL (6 Ring)"
    assert r["manifest_unmapped_vs_contract_unmapped"] == "IDENTICAL"
    assert r["undeclared_empty_slots"] == 0
    assert r["ring_slots_anywhere_in_unity_map"] == []
    assert not (set(measured["unity_mapped_slots"]) & RING_SLOTS)


def test_the_two_extra_slots_are_the_contracts_own_known_gap(measured, contract):
    """Unity maps Jaw and UpperChest; `required_mappings` omits them.

    That is a gap in the REQUIRED LIST, not a defect in the rig, and the
    contract already says so in `required_mappings_gap`. Asserted so a
    later reader does not rediscover it as a parity failure.
    """
    assert measured["results"]["unity_mapped_not_in_required"] == [
        "Jaw", "UpperChest"]
    gap = contract["required_mappings_gap"]
    assert "47" in json.dumps(gap) and "53" in json.dumps(gap)


def test_muscle_parity_is_explicitly_not_claimed(measured, contract):
    """The carve-out, kept loud.

    `muscle_groups` is 46 names with no values. Claiming mapping parity
    must never be read as claiming muscle parity, and the contract's own
    status block forbids the latter.
    """
    assert "MUSCLE PARITY IS NOT CLAIMED" in measured["the_carve_out"]
    status = contract["muscle_groups_status"]
    assert "UNMEASURED" in status["status"]
    assert status["declared_muscle_names"] == 46
