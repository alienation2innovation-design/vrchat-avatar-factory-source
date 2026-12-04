"""Anatomy and motion contracts, and the promise they make.

THE PROMISE: a new archetype is a new contract, not a new code branch.
Three archetypes are exercised here -- Lord Zyvrax's four-digit paw, a
conventional five-finger humanoid and an awkward three-digit clawed
hand with one digit that has no Humanoid slot and one that exists on a
single side. If any of them needed a branch in the loader, the
abstraction would be wrong, and these tests would be the place it
showed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion import contracts
from factory.motion.contracts import ContractError
from factory.motion.gates import NOT_APPLICABLE, UNMEASURED

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "contracts"


@pytest.fixture
def synthetic_root(tmp_path):
    """A repo root where the synthetic archetypes are the real ones.

    The loader takes a root rather than reading a global, so a test
    archetype lives beside the shipped one without either being
    special-cased.
    """
    for kind in ("anatomy", "motion"):
        target = tmp_path / "contracts" / kind
        target.mkdir(parents=True)
        for path in (FIXTURES / kind).glob("*.json"):
            (target / path.name).write_text(
                path.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "schema").mkdir()
    for name in (contracts.ANATOMY_SCHEMA, contracts.MOTION_SCHEMA):
        (tmp_path / "schema" / name).write_text(
            (REPO_ROOT / "schema" / name).read_text(encoding="utf-8"),
            encoding="utf-8")
    manifests = tmp_path / "tests" / "fixtures" / "contracts"
    manifests.mkdir(parents=True)
    for path in FIXTURES.glob("*-manifest.json"):
        (manifests / path.name).write_text(
            path.read_text(encoding="utf-8"), encoding="utf-8")
    return tmp_path


# --------------------------------------------------------------------
# The shipped contract
# --------------------------------------------------------------------

def test_zyvrax_declares_four_digits_and_no_fifth_is_invented():
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    assert anatomy.digits() == ("Thumb", "Index", "Middle", "Little")
    assert "Ring" not in anatomy.digits()
    assert len(anatomy.digit_bones("Left")) == 12
    assert not any("Ring" in bone
                   for bone in anatomy.digit_bones())


def test_zyvrax_cites_its_unmapped_slots_rather_than_copying_them():
    """The contract carries the reason; the manifest carries the list.

    Two copies of one list is two things to keep in step, and the copy
    that drifts is the one nobody is looking at.
    """
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    raw = anatomy.data["unmapped_slots"]
    text = json.dumps(raw)
    assert "LeftRingProximal" not in text, (
        "the contract has copied the slot list instead of citing it")

    resolved = anatomy.unmapped_slots(REPO_ROOT)
    manifest = json.loads(
        (REPO_ROOT / "manifests" / "lord-zyvrax.json")
        .read_text(encoding="utf-8"))
    assert list(resolved) == manifest["rig"]["unmapped_bones"]
    assert len(resolved) == 6


def test_a_slot_that_quietly_appears_is_a_refusal(tmp_path):
    """The cross-check that makes the citation worth having."""
    root = tmp_path
    (root / "schema").mkdir()
    for name in (contracts.ANATOMY_SCHEMA, contracts.MOTION_SCHEMA):
        (root / "schema" / name).write_text(
            (REPO_ROOT / "schema" / name).read_text(encoding="utf-8"),
            encoding="utf-8")
    (root / "contracts" / "anatomy").mkdir(parents=True)
    anatomy = json.loads(
        (REPO_ROOT / "contracts" / "anatomy" / "lord-zyvrax.json")
        .read_text(encoding="utf-8"))
    anatomy["unmapped_slots"]["cite"] = "drifted.json#/rig/unmapped_bones"
    (root / "contracts" / "anatomy" / "lord-zyvrax.json").write_text(
        json.dumps(anatomy), encoding="utf-8")
    (root / "drifted.json").write_text(json.dumps(
        {"rig": {"unmapped_bones": ["LeftRingProximal"]}}),
        encoding="utf-8")

    loaded = contracts.load_anatomy(root, "lord-zyvrax")
    with pytest.raises(ContractError) as caught:
        loaded.unmapped_slots(root)
    assert "expects 6" in str(caught.value)


def test_zyvrax_carries_the_measurement_behind_its_paw():
    """`opposable: "measured"` means the number travels with it."""
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    thumb = anatomy.opposability("Thumb")
    assert thumb["declared"] == "measured"
    evidence = thumb["evidence"]
    assert evidence["opposable"] is False
    lengths = evidence["lengths_mm"]
    # Thumb and Little exactly equal, and the thumb is not shortest.
    # That is what makes this a parallel paw rather than a hand.
    assert lengths["Thumb"] == lengths["Little"]
    assert lengths["Index"] < lengths["Thumb"]
    assert evidence["measured_by"].endswith("q10_hand_forensics.py")


def test_zyvrax_viewpoint_provenance_is_readable_from_the_contract():
    """The viewpoint is a MOTION input, so certification must be able
    to read both the value and the space it was declared in."""
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    viewpoint = anatomy.viewpoint(REPO_ROOT)
    assert viewpoint["declared"] is True
    assert viewpoint["space"] == "blender"
    assert viewpoint["value"] == [0.0, -0.106327, 1.613712]


def test_the_shipped_pair_loads_and_binds():
    anatomy, motion = contracts.load_pair(REPO_ROOT, "lord-zyvrax")
    binding = contracts.binding(anatomy, motion)
    assert binding["anatomy_contract"]["sha256"] == anatomy.digest
    assert binding["motion_contract"]["sha256"] == motion.digest
    assert len(anatomy.digest) == 64


def test_a_contract_hash_moves_when_the_contract_moves():
    """A certificate names the hash so an edit cannot be invisible."""
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    edited = json.loads(json.dumps(anatomy.data))
    edited["version"] = "1.0.1"
    assert contracts.digest(edited) != anatomy.digest


def test_zyvrax_now_requires_thumb_opposition_rather_than_waiving_it():
    """INVERTED by Gary's ruling of 2026-09-04.

    This asserted the repository's own expectation that Zyvrax's
    `thumb_opposition` was NOT_APPLICABLE "because paw". That is the
    assertion the ruling overturns: Zyvrax is a four-digit humanoid
    hand with one functional opposable thumb, and the gate is REQUIRED.

    It must NOT be NOT_APPLICABLE. It is expected to be unsatisfied
    today -- the thumb does not oppose yet and z12-thumb-solver exists
    to build one -- and an unsatisfied REQUIRED gate is the honest
    state. A waived gate was not.
    """
    _, motion = contracts.load_pair(REPO_ROOT, "lord-zyvrax")
    assert "thumb_opposition" in motion.required_gates
    results = motion.gate_set().evaluate({})
    assert results["thumb_opposition"]["status"] != NOT_APPLICABLE, (
        "the paw waiver is still binding for Zyvrax")


def test_the_paws_reach_gate_is_not_the_owners_tape_measure():
    """`reach_ratio` scored the avatar against one person's body. It
    must not be a release requirement for a commercial avatar."""
    _, motion = contracts.load_pair(REPO_ROOT, "lord-zyvrax")
    assert "reach_ratio" not in motion.required_gates
    assert "reach_ratio" not in [g.name for g in motion.gate_set().gates]


def test_the_two_open_arm_gates_are_still_required_not_waived():
    _, motion = contracts.load_pair(REPO_ROOT, "lord-zyvrax")
    assert "elbow_fraction" in motion.required_gates
    assert "min_reach" in motion.required_gates
    tolerated = {row["gate"]
                 for row in motion.data.get("tolerated_unmeasured", [])}
    assert "elbow_fraction" not in tolerated
    assert "min_reach" not in tolerated


def test_the_provisional_hand_gate_stays_provisional():
    _, motion = contracts.load_pair(REPO_ROOT, "lord-zyvrax")
    rows = {row["gate"]: row
            for row in motion.data["tolerated_unmeasured"]}
    row = rows["posed_cross_digit_aspect"]
    assert row["provisional"] is True
    assert row["expires_when"]
    assert "posed_cross_digit_aspect" not in motion.required_gates


# --------------------------------------------------------------------
# Other archetypes, no code branch
# --------------------------------------------------------------------

def test_a_five_finger_archetype_loads_through_the_same_machinery(
        synthetic_root):
    anatomy, motion = contracts.load_pair(
        synthetic_root, "synthetic-five-finger")
    assert anatomy.digits() == (
        "Thumb", "Index", "Middle", "Ring", "Little")
    assert len(anatomy.digit_bones()) == 30
    assert anatomy.unmapped_slots(synthetic_root) == ()
    assert "thumb_opposition" in motion.required_gates
    # The SAME gate the paw declares not-applicable is required here.
    assert "thumb_opposition" in [g.name for g in motion.gate_set().gates]


def test_a_three_digit_archetype_loads_through_the_same_machinery(
        synthetic_root):
    anatomy, motion = contracts.load_pair(
        synthetic_root, "synthetic-three-digit")
    # `Ring` is declared and NOT physical, so it is not a digit any
    # measurement can be taken on -- but the reason it is absent is
    # written down rather than merely omitted.
    assert anatomy.digits() == ("Claw", "Index", "Middle", "Spur")
    assert "Ring" in [d["name"] for d in anatomy.data["hands"]["digits"]]

    # `Spur` exists on the right hand only.
    assert "Spur" in anatomy.digits("Right")
    assert "Spur" not in anatomy.digits("Left")

    # `Claw` is physical and deliberately not driven by the Humanoid
    # rig, so it has bones and no slot.
    bones = anatomy.digit_bones("Left")
    slots = anatomy.humanoid_slots("Left")
    assert "LeftClawProximal" in bones
    assert not any(name.startswith("LeftClaw") for name in slots)


def test_a_moved_threshold_in_a_contract_reaches_the_gate(
        synthetic_root):
    _, motion = contracts.load_pair(
        synthetic_root, "synthetic-three-digit")
    gate = {g.name: g for g in motion.gate_set().gates}["no_webbing"]
    assert gate.limit == 0.30
    # And the shipped paw contract still sees the default.
    _, paw = contracts.load_pair(REPO_ROOT, "lord-zyvrax")
    paw_gate = {g.name: g for g in paw.gate_set().gates}["no_webbing"]
    assert paw_gate.limit == 0.15


def test_no_thumb_is_not_applicable_and_a_missing_gap_is_unmeasured(
        synthetic_root):
    """Two different silences, told apart.

    There is no thumb on this hand, so a thumb gate cannot be
    measured and nobody should go and look: NOT_APPLICABLE. The
    clearance gate CAN be measured and has not been: UNMEASURED, and
    the contract argues the tolerance with an expiry.
    """
    _, motion = contracts.load_pair(
        synthetic_root, "synthetic-three-digit")
    results = motion.gate_set().evaluate({})
    assert results["thumb_opposition"]["status"] == NOT_APPLICABLE
    assert results["distal_digit_gap"]["status"] == UNMEASURED
    assert results["distal_digit_gap"]["tolerated"] is True


# --------------------------------------------------------------------
# Refusals
# --------------------------------------------------------------------

def test_a_missing_anatomy_contract_refuses_rather_than_assuming():
    with pytest.raises(ContractError) as caught:
        contracts.load_anatomy(REPO_ROOT, "an-avatar-nobody-authored")
    assert "five-finger" in str(caught.value)


def test_measured_opposability_without_evidence_is_refused(
        synthetic_root):
    path = (synthetic_root / "contracts" / "anatomy"
            / "synthetic-five-finger.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["hands"]["digits"][0]["opposable"] = "measured"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError) as caught:
        contracts.load_anatomy(synthetic_root, "synthetic-five-finger")
    assert any("evidence" in p for p in caught.value.problems)


def test_a_non_physical_digit_may_not_claim_a_humanoid_slot(
        synthetic_root):
    """No code may invent a bone to fill a slot, and no contract may
    declare one that was never modelled."""
    path = (synthetic_root / "contracts" / "anatomy"
            / "synthetic-three-digit.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    for digit in data["hands"]["digits"]:
        if digit["name"] == "Ring":
            digit["humanoid_slot"] = "{side}{name}{joint}"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError) as caught:
        contracts.load_anatomy(synthetic_root, "synthetic-three-digit")
    assert any("invent a bone" in p for p in caught.value.problems)


def test_every_schema_violation_is_reported_not_just_the_first(
        synthetic_root):
    path = (synthetic_root / "contracts" / "anatomy"
            / "synthetic-five-finger.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["kind"]
    del data["rest_pose"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError) as caught:
        contracts.load_anatomy(synthetic_root, "synthetic-five-finger")
    assert len(caught.value.problems) >= 2


def test_an_archetype_may_not_certify_a_kind_it_does_not_apply_to(
        synthetic_root):
    path = (synthetic_root / "contracts" / "anatomy"
            / "synthetic-five-finger.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["kind"] = "non_humanoid"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ContractError) as caught:
        contracts.load_pair(synthetic_root, "synthetic-five-finger")
    assert "does not apply" in str(caught.value)


def test_a_motion_contract_naming_a_missing_gate_fails_at_load(
        synthetic_root):
    """At LOAD time, not at certification time -- where a missing rule
    would look exactly like a rule that passed."""
    path = (synthetic_root / "contracts" / "motion"
            / "synthetic-humanoid-hand-5.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["required_gates"].append("a_gate_nobody_wrote")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(Exception) as caught:
        contracts.load_motion(synthetic_root, "synthetic-humanoid-hand-5")
    assert "do not exist" in str(caught.value)
