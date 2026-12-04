"""Semantic parity — Blender meaning must survive Unity import.

Tests the semantic layer that parity.check_unity_import() does not
cover: digit structure, measurement landmarks, skeleton inventory,
and humanoid mapping. The acceptance test is a deliberate FAIL on
a manifest that declares ring-finger geometry.

ABSENCE OF EVIDENCE IS FAILURE. Three of the four families used to
return `[]` for a producer that supplied nothing, so an export of
`{schema, generation}` certified CURRENT. The fixtures below now model a
COMPLIANT PRODUCER rather than a trimmed copy of the contract: every
required measurement, each carrying `value_mm`, `landmark_used` and
`measured_generation`, because that is what the contract's
`_producer_requirements` asks a producer for. Trimming the fixtures back
would be tuning the test to the code.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory.avatar import semantics as semantics_mod

REPO_ROOT = Path(__file__).resolve().parents[3]

CANARY_GENERATION = "7fb2dbdbed07"
CANARY_SHA = (
    "7fb2dbdbed076747ad6e50d527b18a27dd95f3ad06aae725c4ec9b3d648d9f5c")

#: The landmark that is NOT the joint quantity. Feeding this surface
#: tape into shoulder_joint_separation_mm pushed the shoulder joints
#: apart and collapsed the deltoid volume; catching it is the reason
#: this contract exists. Hardcoded on purpose — a known-bad control
#: that derived its wrong value from the contract would be circular.
ACROMION_SURFACE_LANDMARK = (
    "acromion_lateral_point_to_acromion_lateral_point")
JOINT_LANDMARK = "upper_arm_head_to_upper_arm_head"

#: SYNTHETIC FIXTURE VALUES — NOT MEASUREMENTS OF ANY BUILD.
#: These exercise the validator's plumbing and are deliberately not the
#: repo's real figures (shoulder_joint_separation_mm measures 410.9003
#: on 7fb2dbdbed07 against a band of [339.5, 340.5]). 513.621 is
#: inherited from the previous fixture. acromion_surface_width_mm and
#: arm_span_mm are UNMEASURED in the contract and no real number for
#: either exists anywhere in the committed evidence, so inventing one
#: here as anything but an obvious test constant would be the exact
#: landmark-aliasing defect this file guards against.
SYNTHETIC_MM = {
    "shoulder_joint_separation_mm": 513.621,
    "biacromial_mm": 513.621,
    "acromion_surface_width_mm": 561.4,
    "arm_span_mm": 1402.5,
}


def _contract():
    return semantics_mod.load_contract("lord-zyvrax", REPO_ROOT)


def _required_measurements(contract: dict) -> list:
    reqs = semantics_mod.producer_requirements(contract, "measurements")
    return list(reqs.get("required_measurements") or [])


def _compliant_measurements(contract: dict, generation: str) -> dict:
    """What a producer that actually measured everything would emit.

    Landmarks are read from the contract's own declarations so the
    fixture cannot silently drift out of compliance; the VALUES are
    synthetic constants. `landmark_used` is what a producer supplies —
    `landmark` is the contract's definition of the quantity and is not
    a producer's field to echo back.
    """
    defs = contract.get("measurements") or {}
    supplied = {}
    for name in _required_measurements(contract):
        supplied[name] = {
            "value_mm": SYNTHETIC_MM[name],
            "landmark_used": (defs.get(name) or {}).get("landmark"),
            "measured_generation": generation,
        }
    return supplied


def _adopting_contract(contract: dict) -> dict:
    """The same contract, with hands/skeleton/blocks requirements added.

    The live `contracts/avatar-parity/lord-zyvrax.json` declares
    `_producer_requirements` for its measurements family only, so the
    hands and skeleton families are enforceable but not yet enforced.
    Adopting the block is a contract edit and therefore a Lead step;
    this fixture proves the MECHANISM is generic and fires, without
    that edit and without hardcoding either family into the module.
    """
    adopted = copy.deepcopy(contract)
    adopted["_producer_requirements"] = {
        "required_blocks": ["skeleton", "hands", "measurements"],
    }
    adopted["hands"]["_producer_requirements"] = {
        "required_entries": ["Left", "Right"],
        "required_fields_per_entry": [
            "digits_declared", "digit_geometry_count",
        ],
    }
    adopted["skeleton"]["_producer_requirements"] = {
        "required_fields": ["bone_count", "bones"],
    }
    return adopted


def _clean_hand(side: str) -> dict:
    return {
        "digits_declared": 4,
        "digit_geometry_count": 4,
        "ring_bones": [],
        "ring_vertex_groups": [],
        "ring_vertices": 0,
        "orphan_weight_groups": [],
        "geometry_regions": [],
    }


def _clean_export(**overrides) -> dict:
    contract = _contract()
    generation = overrides.get("generation", "test0001")
    base = {
        "schema": semantics_mod.EXPORT_SCHEMA,
        "generation": "test0001",
        "source_sha256": "a" * 64,
        "hands": {"Left": _clean_hand("Left"),
                  "Right": _clean_hand("Right")},
        "skeleton": {
            "bone_count": 48,
            "bones": ["Hips", "LeftHand", "RightHand"],
        },
        "measurements": _compliant_measurements(contract, generation),
    }
    base.update(overrides)
    return base


def _all_humanoid_mappings(contract: dict) -> dict:
    required = ((contract.get("unity_humanoid") or {})
                .get("required_mappings") or [])
    return {slot: slot for slot in required}


def _clean_import(**overrides) -> dict:
    contract = _contract()
    generation = overrides.get("generation", "test0001")
    base = {
        "schema": semantics_mod.IMPORT_SCHEMA,
        "fbx_sha256": "b" * 64,
        "hands": {"Left": _clean_hand("Left"),
                  "Right": _clean_hand("Right")},
        "skeleton": {
            "bone_count": 48,
            "bones": ["Hips", "LeftHand", "RightHand"],
        },
        "humanoid": {
            "animation_type": "Humanoid",
            "mapped_bones": _all_humanoid_mappings(contract),
        },
        "measurements": _compliant_measurements(contract, generation),
    }
    base.update(overrides)
    return base


def _ring_hand_export() -> dict:
    """SYNTHETIC known-bad: rig four-digit, mesh carrying ring geometry.

    This is a fabricated negative control, NOT a measured build. It was
    previously labelled "the 7fb2dbdbed07 hand state"; that attribution
    was wrong. Direct measurement of the promoted master itself
    (docs/r14/evidence/z-blender-1/p0_inventory.json, on
    5.0.0-pc-chainrepair/c15_solved.blend) records
    armature_has_ring_bones: [] and ring_geometry: {} over 59 bones.
    The control is kept because a gate that cannot fail proves
    nothing; only the false attribution is removed.

    Its measurements are COMPLIANT so that the control isolates what it
    is a control for: this manifest must fail on digit geometry, not
    because it also happened to omit a measurement.
    """
    contract = _contract()
    return {
        "schema": semantics_mod.EXPORT_SCHEMA,
        "generation": CANARY_GENERATION,
        "source_sha256": CANARY_SHA,
        "hands": {
            "Left": {
                "digits_declared": 4,
                "digit_geometry_count": 5,
                "ring_bones": [],
                "ring_vertex_groups": ["Ring1.L", "Ring2.L", "Ring3.L"],
                "ring_vertices": 150,
                "orphan_weight_groups": ["Ring1.L", "Ring2.L", "Ring3.L"],
                "geometry_regions": ["digit-ring"],
            },
            "Right": {
                "digits_declared": 4,
                "digit_geometry_count": 5,
                "ring_bones": [],
                "ring_vertex_groups": ["Ring1.R", "Ring2.R", "Ring3.R"],
                "ring_vertices": 150,
                "orphan_weight_groups": ["Ring1.R", "Ring2.R", "Ring3.R"],
                "geometry_regions": ["digit-ring"],
            },
        },
        "skeleton": {
            "bone_count": 48,
            "bones": ["Hips", "LeftHand", "RightHand"],
        },
        "measurements": _compliant_measurements(
            contract, CANARY_GENERATION),
    }


# --------------------------------------------------------------------
# Contract
# --------------------------------------------------------------------


def test_contract_loads():
    contract = _contract()
    assert contract["schema"] == semantics_mod.SCHEMA
    assert contract["hands"]["digit_count"] == 4


def test_contract_declares_measurement_landmarks():
    contract = _contract()
    shoulder = contract["measurements"]["shoulder_joint_separation_mm"]
    acromion = contract["measurements"]["acromion_surface_width_mm"]
    assert shoulder["landmark"] != acromion["landmark"]
    assert "biacromial_mm" in contract["measurements"]


# --------------------------------------------------------------------
# Four-digit structure
# --------------------------------------------------------------------


def test_clean_hands_pass():
    contract = _contract()
    report = semantics_mod.compare_semantics(
        _clean_export(), _clean_import(), contract)
    assert report["pass"] is True, report["findings"]
    assert report["verdict"] == semantics_mod.CURRENT


def test_ring_vertices_fail():
    contract = _contract()
    export = _ring_hand_export()
    report = semantics_mod.compare_semantics(export, {}, contract)
    assert report["pass"] is False
    assert any("ring-finger vertices" in f for f in report["findings"])
    assert any("ring vertex groups" in f for f in report["findings"])
    assert any("digit_geometry_count" in f for f in report["findings"])


def test_orphan_ring_weights_fail():
    contract = _contract()
    hand = _clean_hand("Left")
    hand["orphan_weight_groups"] = ["Ring1.L"]
    export = _clean_export(hands={"Left": hand, "Right": _clean_hand("Right")})
    findings = semantics_mod.check_export_hands(export, contract)
    assert any("orphan ring weight" in f for f in findings)


# --------------------------------------------------------------------
# Measurement semantics — the alias control
# --------------------------------------------------------------------


def test_acromion_fed_as_biacromial_fails():
    """THE known-bad control: a surface tape fed into a joint quantity.

    Asserted on the SPECIFIC alias finding, not on the substring
    "landmark". Presence findings also contain that word, so the loose
    assertion this test used to make would have kept reporting green
    even if the alias comparison were deleted outright.
    """
    contract = _contract()
    export = _clean_export(measurements={
        "shoulder_joint_separation_mm": {
            "value_mm": 580.0,
            "landmark_used": ACROMION_SURFACE_LANDMARK,
            "measured_generation": "test0001",
        },
    })
    findings = semantics_mod.check_measurement_semantics(
        export["measurements"], contract)
    assert any(
        f"landmark_used is {ACROMION_SURFACE_LANDMARK!r}, contract "
        f"requires {JOINT_LANDMARK!r}" in f
        for f in findings), findings


def test_the_alias_control_fires_through_either_landmark_field():
    """Neither field is a hiding place for the substitution.

    `landmark` is the contract's declared definition and `landmark_used`
    is what the producer used. A checker reading only one of them can be
    walked past by a producer that writes the other. Before this change
    the module read `landmark` alone, so a producer reporting the
    acromion tape in `landmark_used` — the field the contract actually
    requires — produced ZERO findings.
    """
    contract = _contract()
    for field in ("landmark", "landmark_used"):
        findings = semantics_mod.check_measurement_semantics(
            {"shoulder_joint_separation_mm": {
                "value_mm": 580.0,
                field: ACROMION_SURFACE_LANDMARK,
                "measured_generation": "test0001",
            }},
            contract)
        assert any(
            f"{field} is {ACROMION_SURFACE_LANDMARK!r}, contract "
            f"requires {JOINT_LANDMARK!r}" in f
            for f in findings), (field, findings)


def test_a_producer_that_contradicts_itself_is_a_finding():
    """Declaring one landmark and using another is the cheapest smuggle."""
    contract = _contract()
    findings = semantics_mod.check_measurement_semantics(
        {"shoulder_joint_separation_mm": {
            "value_mm": 580.0,
            "landmark": JOINT_LANDMARK,
            "landmark_used": ACROMION_SURFACE_LANDMARK,
            "measured_generation": "test0001",
        }},
        contract)
    assert any("contradicts" in f for f in findings), findings


def test_measurement_drift_between_engines_fails():
    contract = _contract()
    export = _clean_export()
    imp = _clean_import(measurements={
        "shoulder_joint_separation_mm": {
            "value_mm": 520.0,
            "landmark_used": JOINT_LANDMARK,
            "measured_generation": "test0001",
        },
    })
    findings = semantics_mod.compare_numeric_measurements(
        export, imp, contract)
    assert any(
        "exceeds" in f and "shoulder_joint_separation_mm" in f
        for f in findings), findings


# --------------------------------------------------------------------
# Absence of evidence is failure
# --------------------------------------------------------------------


def test_absence_of_evidence_is_not_a_pass():
    """The reproduction from docs/r14/OPEN-absence-of-evidence-passes.md.

    Export carries `{schema, generation}` and nothing else; import
    carries a complete humanoid block and nothing else. This returned
    `pass: True, verdict: CURRENT, findings: []` — a run that measured
    nothing certifying as current.
    """
    contract = _contract()
    export = {"schema": semantics_mod.EXPORT_SCHEMA,
              "generation": "test0001"}
    imp = {"schema": semantics_mod.IMPORT_SCHEMA,
           "humanoid": {
               "animation_type": "Humanoid",
               "mapped_bones": _all_humanoid_mappings(contract)}}
    report = semantics_mod.compare_semantics(export, imp, contract)
    assert report["pass"] is False
    assert report["verdict"] == semantics_mod.BLENDER_UNITY_PARITY_FAIL
    assert report["export_findings"]
    assert report["import_findings"]


def test_a_silent_producer_is_faulted_once_per_required_measurement():
    contract = _contract()
    required = _required_measurements(contract)
    assert required, "the contract must declare required_measurements"
    findings = semantics_mod.check_measurement_semantics(None, contract)
    for name in required:
        assert any(name in f and "absent" in f for f in findings), name


def test_status_unmeasured_never_satisfies_a_required_measurement():
    """`rule_unmeasured_is_never_pass`, enforced rather than declared."""
    contract = _contract()
    supplied = _compliant_measurements(contract, "test0001")
    supplied["arm_span_mm"] = {
        "value_mm": "UNMEASURED",
        "landmark_used": "UNMEASURED",
        "measured_generation": None,
        "status": "UNMEASURED",
    }
    findings = semantics_mod.check_measurement_semantics(
        supplied, contract)
    assert any("arm_span_mm" in f for f in findings), findings


def test_landmark_alone_does_not_satisfy_required_landmark_used():
    """Requiring is strict even though detecting is permissive.

    A producer echoing the contract's `landmark` has restated what it
    was SUPPOSED to measure. `landmark_used` is what it DID. The finding
    says so, because this is the exact ambiguity that backed out the
    first attempt at this fix.
    """
    contract = _contract()
    supplied = _compliant_measurements(contract, "test0001")
    entry = supplied["biacromial_mm"]
    entry["landmark"] = entry.pop("landmark_used")
    findings = semantics_mod.check_measurement_semantics(
        supplied, contract)
    assert any(
        "biacromial_mm" in f and "landmark_used" in f for f in findings), \
        findings


def test_a_contract_without_producer_requirements_is_unchanged():
    """Backward compatibility — a NEW avatar is not blocked by a rule
    its own contract has never adopted."""
    contract = _contract()
    naive = copy.deepcopy(contract)
    naive["measurements"].pop("_producer_requirements", None)

    assert semantics_mod.check_measurement_semantics(None, naive) == []
    assert semantics_mod.check_measurement_semantics({}, naive) == []
    assert semantics_mod.check_export_hands({}, naive) == []
    assert semantics_mod.compare_skeleton({}, {}, naive) == []
    assert semantics_mod.check_producer_blocks({}, naive) == []

    export = {"schema": semantics_mod.EXPORT_SCHEMA,
              "generation": "test0001"}
    imp = {"schema": semantics_mod.IMPORT_SCHEMA,
           "humanoid": {
               "animation_type": "Humanoid",
               "mapped_bones": _all_humanoid_mappings(naive)}}
    assert semantics_mod.compare_semantics(export, imp, naive)["pass"] is True


def test_presence_enforcement_is_generic_across_families():
    """Hands and skeleton fail closed the moment a contract asks them to.

    Nothing about either family is hardcoded in the module: the same
    `_producer_requirements` reader drives all three, and the live
    contract adopting the block for hands and skeleton is a Lead edit to
    a file this lane does not own.
    """
    adopted = _adopting_contract(_contract())

    assert semantics_mod.compare_skeleton({}, {}, adopted)
    assert semantics_mod.check_export_hands({}, adopted)
    assert semantics_mod.check_import_hands({}, adopted)

    blocks = semantics_mod.check_producer_blocks(
        {"schema": semantics_mod.IMPORT_SCHEMA}, adopted, "import")
    for name in ("skeleton", "hands", "measurements"):
        assert any(name in f for f in blocks), (name, blocks)

    partial = {"Left": _clean_hand("Left"),
               "Right": {"ring_bones": []}}
    findings = semantics_mod.check_required_presence(
        partial, adopted, "hands", "export")
    assert any("Right" in f and "digits_declared" in f
               for f in findings), findings

    # and a compliant pair still passes under the adopting contract
    report = semantics_mod.compare_semantics(
        _clean_export(), _clean_import(), adopted)
    assert report["pass"] is True, report["findings"]


def test_zero_is_a_measurement_not_an_absence():
    """0 ring vertices is evidence. Only sentinels are absences."""
    assert semantics_mod._is_missing(0) is False
    assert semantics_mod._is_missing(0.0) is False
    assert semantics_mod._is_missing(False) is False
    assert semantics_mod._is_missing(None) is True
    assert semantics_mod._is_missing("UNMEASURED") is True
    assert semantics_mod._is_missing("  unmeasured  ") is True
    assert semantics_mod._is_missing("UNSOURCED") is True
    assert semantics_mod._is_missing("") is True


# --------------------------------------------------------------------
# Unity semantics link
# --------------------------------------------------------------------


def test_unity_semantics_link_uses_parity_vocabulary():
    contract = _contract()
    link = semantics_mod.evaluate_unity_semantics(
        _clean_export(), _clean_import(), contract)
    assert link["link"] == semantics_mod.SEMANTIC_LINK
    assert link["status"] == semantics_mod.CURRENT


def test_unity_semantics_link_reports_broken_on_ring():
    contract = _contract()
    link = semantics_mod.evaluate_unity_semantics(
        _ring_hand_export(), {}, contract)
    assert link["status"] == semantics_mod.BROKEN
    assert semantics_mod.BLENDER_UNITY_PARITY_FAIL in link["why"]


def test_absent_manifest_is_absent_not_pass():
    contract = _contract()
    link = semantics_mod.evaluate_unity_semantics(None, None, contract)
    assert link["status"] == semantics_mod.ABSENT


# --------------------------------------------------------------------
# Canary — MUST fail on a manifest declaring forbidden geometry
# --------------------------------------------------------------------


def test_canary_fails_on_current_generation():
    """The acceptance test for this lane: catch the ring finger."""
    contract = _contract()
    canary = semantics_mod.run_canary(
        CANARY_GENERATION,
        _ring_hand_export(),
        None,
        contract)
    assert canary["expected_fail"] is True
    assert canary["canary_ok"] is True
    assert canary["comparison"]["pass"] is False
    assert canary["link"]["status"] == semantics_mod.BROKEN


def test_canary_passes_on_clean_redesign():
    contract = _contract()
    canary = semantics_mod.run_canary(
        "deadbeef0001",
        _clean_export(generation="deadbeef0001"),
        _clean_import(),
        contract)
    assert canary["expected_fail"] is False
    assert canary["canary_ok"] is True, canary["comparison"]["findings"]


# --------------------------------------------------------------------
# Humanoid mapping
# --------------------------------------------------------------------


def test_missing_humanoid_mapping_fails():
    contract = _contract()
    imp = _clean_import(humanoid={
        "animation_type": "Humanoid",
        "mapped_bones": {"Hips": "Hips"},
    })
    findings = semantics_mod.compare_humanoid(imp, contract)
    assert any("mappings missing" in f for f in findings)


def test_ring_slot_mapped_fails():
    contract = _contract()
    imp = _clean_import(humanoid={
        "animation_type": "Humanoid",
        "mapped_bones": {
            "Hips": "Hips",
            "LeftRingProximal": "Ring1.L",
        },
    })
    findings = semantics_mod.compare_humanoid(imp, contract)
    assert any("requires it empty" in f for f in findings)


# --------------------------------------------------------------------
# Regression — the retracted ring finding must not return as code
# --------------------------------------------------------------------


def test_canary_expectation_is_read_from_geometry_not_from_a_generation_id():
    """A generation id must never decide what a mesh contains.

    run_canary used to hardcode generation.startswith("7fb2dbdbed07")
    and demand that build FAIL the four-digit assertion. The premise was
    the retracted ring finding, which came from the procedural lb1-r9
    five-digit body -- a different character. Direct measurement of the
    promoted master itself records zero ring bones and zero ring
    geometry, so the old canary would have demanded a failure from a
    compliant build and reported the parity layer as broken.

    Same id, opposite geometry, opposite expectation.
    """
    contract = _contract()

    dirty = semantics_mod.run_canary(
        CANARY_GENERATION, _ring_hand_export(), None, contract)
    assert dirty["expected_fail"] is True

    clean = semantics_mod.run_canary(
        CANARY_GENERATION,
        _clean_export(generation=CANARY_GENERATION),
        _clean_import(),
        contract)
    assert clean["expected_fail"] is False, (
        "the generation id must not force an expectation; this manifest "
        "declares no forbidden geometry")
    assert clean["canary_ok"] is True, clean["comparison"]["findings"]
    assert "manifest" in clean["expectation_basis"]


def test_declares_forbidden_digit_geometry_matches_the_measured_master():
    """The promoted master's measured hand state declares nothing forbidden."""
    measured = {
        "schema": semantics_mod.EXPORT_SCHEMA,
        "generation": CANARY_GENERATION,
        "hands": {
            side: {
                "digits_declared": 4,
                "digit_geometry_count": 4,
                "ring_bones": [],
                "ring_vertex_groups": [],
                "ring_vertices": 0,
                "orphan_weight_groups": [],
                "geometry_regions": [],
            }
            for side in ("Left", "Right")
        },
    }
    assert semantics_mod.declares_forbidden_digit_geometry(measured) is False
    assert semantics_mod.declares_forbidden_digit_geometry(
        _ring_hand_export()) is True
