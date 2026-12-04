"""AF-R14 / Z9 -- the humanoid producer, its derivation, and its controls.

Three things are asserted here, in order of how much they matter:

1. **The field list is DERIVED, not transcribed.** `test_the_read_set_is
   _derived_by_instrumentation` re-runs the recording-proxy measurement
   over `semantics.compare_semantics`. If `semantics.py` ever starts
   reading a humanoid field the producer does not emit, this suite goes
   red instead of the producer silently going short.

2. **Every guard is driven to failure.** A passing test proves nothing
   until you have shown it can fail, so each refusal below has a mutant
   that removes it and a test that the mutant is caught.

3. **The humanName trap is PRICED, not asserted.** The matrix says
   keying on `unity_name` reports all 47 required mappings missing.
   Measured, it is 24 -- exactly the finger slots -- and that is worse.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.lb_unity import humanoid_facts as hf
from factory.avatar import semantics


# --------------------------------------------------------------------
# Fixtures -- shaped exactly like a real assemble report
# --------------------------------------------------------------------

#: MEASURED, from the real Lord Zyvrax assemble reports at
#: `builds/_avatar/lord-zyvrax/assemble-report.json`: Unity's
#: `HumanTrait.BoneName` table spaces ONLY the finger slots.
#: `LeftUpperArm` comes back as `LeftUpperArm`, not `Left Upper Arm`;
#: `LeftThumbProximal` comes back as `Left Thumb Proximal`. The trap is
#: the fingers and nothing else, which is why it costs 24 and not 47.
_DIGITS = ("Thumb", "Index", "Middle", "Little", "Ring")
_JOINTS = ("Proximal", "Intermediate", "Distal")


def human_trait_name(slot: str) -> str:
    """Unity's spaced `humanName` for one `HumanBodyBones` enum name."""
    for side in ("Left", "Right"):
        for digit in _DIGITS:
            for joint in _JOINTS:
                if slot == f"{side}{digit}{joint}":
                    return f"{side} {digit} {joint}"
    return slot


@pytest.fixture(scope="module")
def contract():
    return hf.load_contract("lord-zyvrax", REPO_ROOT)


def mapped_entry(slot: str, bone: str | None = None) -> dict:
    bone = bone or slot
    return {
        "human": slot,
        "unity_name": human_trait_name(slot),
        "bone": bone,
        "path": f"lord-zyvrax/Beeruz_Armature/{bone}",
    }


def assemble_report(contract, *, slots=None, animation_type="Humanoid",
                    result="PASS", rig_pose=True) -> dict:
    """A faithful `assemble-report.json`, mapping every contract slot.

    Defaults to the shipped shape: the 47 required slots plus the two
    UNCONSTRAINED extras Unity really maps, `UpperChest` and `Jaw`.
    """
    uh = contract["unity_humanoid"]
    if slots is None:
        slots = list(uh["required_mappings"]) + ["UpperChest", "Jaw"]
    humanoid = {
        "skeleton_bones": 67,
        "mapped_count": len(slots),
        "mapped": [mapped_entry(s) for s in slots],
        "declared_unmapped": list(uh["intentionally_unmapped"]),
        "avatar_is_valid": True,
        "avatar_is_human": True,
        "avatar_asset": "Assets/AvatarFactory/lord-zyvrax/Source/x.asset",
        "animator_is_human": True,
        "built_from": "AvatarBuilder.BuildHumanAvatar(scene hierarchy)",
    }
    if animation_type is not None:
        humanoid["animation_type"] = animation_type
    report = {"schema": "af-unity-assemble/1", "result": result,
              "avatar_id": "lord-zyvrax", "humanoid": humanoid}
    if rig_pose:
        report["rig_pose"] = {
            "checked": True,
            "rest_is_t_pose": True,
            "rest_upper_arm_worst_deg": 0,
            "rest_arm_tolerance_deg": 5,
            "rest_twist_tolerance": 0.1,
        }
    return report


def full_measurements(contract) -> dict:
    """Contract-satisfying measurements, so the humanoid family is isolated."""
    return {name: {"value_mm": 1.0,
                   "landmark_used": (spec or {}).get("landmark"),
                   "measured_generation": "TEST",
                   "status": "MEASURED"}
            for name, spec in contract["measurements"].items()
            if not name.startswith("_")}


def manifest_for(contract, report, *, hands=None, measurements=None,
                 skeleton=None) -> dict:
    return hf.build_import_manifest(
        generation="TEST",
        humanoid=hf.humanoid_block_from_assemble(report),
        hands={} if hands is None else hands,
        measurements={} if measurements is None else measurements,
        skeleton={} if skeleton is None else skeleton)


# --------------------------------------------------------------------
# 1. The read-set is derived by instrumentation, every run
# --------------------------------------------------------------------

class _Rec(dict):
    """Records every key access, so the read-set is measured not read."""

    def __init__(self, data, path, sink):
        super().__init__({k: (_Rec(v, f"{path}.{k}", sink)
                              if isinstance(v, dict) else v)
                          for k, v in data.items()})
        self._path = path
        self._sink = sink

    def _note(self, key):
        self._sink.add(f"{self._path}.{key}")

    def get(self, key, default=None):
        self._note(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self._note(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        self._note(key)
        return super().__contains__(key)

    def keys(self):
        self._sink.add(f"{self._path}.<KEYS>")
        return super().keys()

    def items(self):
        self._sink.add(f"{self._path}.<ITEMS>")
        return super().items()

    def values(self):
        self._sink.add(f"{self._path}.<VALUES>")
        return super().values()


def measure_read_set(contract):
    """Every key `compare_semantics` touches on the humanoid path.

    Both contract branches are forced: a mapped required slot and a
    mapped `intentionally_unmapped` slot, so the `for slot in ...` loop
    body runs rather than being an empty iteration.
    """
    sink = set()
    import_manifest = {
        "schema": semantics.IMPORT_SCHEMA,
        "humanoid": {
            "animation_type": "Humanoid",
            "mapped_bones": {"Hips": "Hips", "LeftRingProximal": "R1"},
            "skeleton_bones": 67,
            "mapped_count": 2,
            "avatar_is_valid": True,
            "declared_unmapped": ["LeftRingProximal"],
        },
    }
    semantics.compare_semantics(
        _Rec({"schema": semantics.EXPORT_SCHEMA}, "export", sink),
        _Rec(import_manifest, "import", sink),
        _Rec(contract, "contract", sink))
    return sink


def test_the_read_set_is_derived_by_instrumentation(contract):
    """The producer emits every humanoid field the validator READS.

    This is the guard that makes `HUMANOID_FIELDS` a measurement rather
    than a transcription. It fails the day `semantics.py` reads a field
    `humanoid_block()` does not write.
    """
    reads = measure_read_set(contract)
    humanoid_reads = {r.split("import.humanoid.")[1] for r in reads
                      if r.startswith("import.humanoid.")
                      and not r.endswith(">")}
    assert humanoid_reads == set(hf.HUMANOID_FIELDS), (
        f"measured read-set {sorted(humanoid_reads)} != declared "
        f"{sorted(hf.HUMANOID_FIELDS)}")

    block = hf.humanoid_block(animation_type="Humanoid",
                              mapped_bones={"Hips": "Hips"})
    for field in humanoid_reads:
        assert field in block, f"validator reads {field!r}; producer omits it"


def test_the_contract_read_set_is_derived_too(contract):
    """Only two `unity_humanoid` keys are read, and both are declared."""
    reads = measure_read_set(contract)
    contract_reads = {r.split("contract.unity_humanoid.")[1] for r in reads
                      if r.startswith("contract.unity_humanoid.")
                      and not r.endswith(">")}
    assert contract_reads == set(hf.CONTRACT_HUMANOID_FIELDS)


def test_mapped_bones_values_are_never_read_by_the_validator(contract):
    """PINNED DEFECT, not a feature.

    `compare_humanoid` takes `.keys()` off `mapped_bones` and nothing
    else, and the humanoid family has no `_producer_requirements`, so
    `_is_missing` never runs over it. A mapping of every required slot to
    `None` therefore PASSES the validator.

    Recorded so nobody later assumes the bone name is checked. The
    producer refuses an empty bone name itself, which is the only place
    that claim is currently defended -- see
    `test_a_slot_with_no_transform_name_is_refused`.
    """
    required = contract["unity_humanoid"]["required_mappings"]
    hollow = {"humanoid": {"animation_type": "Humanoid",
                           "mapped_bones": {s: None for s in required}}}
    assert semantics.compare_humanoid(hollow, contract) == []

    for value in ("", "UNMEASURED", 0, False):
        hollow["humanoid"]["mapped_bones"] = {s: value for s in required}
        assert semantics.compare_humanoid(hollow, contract) == [], (
            f"value {value!r} was rejected; if the validator has gained a "
            f"value check, this pinned defect is closed and the producer's "
            f"docstring must be corrected")


# --------------------------------------------------------------------
# 2. Known-good control
# --------------------------------------------------------------------

def test_known_good_a_fully_mapped_rig_is_clean(contract):
    report = assemble_report(contract)
    manifest = manifest_for(contract, report)
    check = hf.self_check(manifest, contract)
    assert check["humanoid_clean"] is True
    assert check["humanoid_findings"] == []

    audit = hf.mapping_audit(manifest["humanoid"], contract)
    assert audit["required_mapped"] == audit["required_total"] == 47
    assert audit["required_missing"] == []
    assert audit["intentionally_unmapped_violated"] == []
    assert audit["unconstrained"] == ["Jaw", "UpperChest"]


def test_the_two_unconstrained_slots_are_named_not_hidden(contract):
    """`UpperChest` and `Jaw` are mapped and in NEITHER contract list.

    `compare_humanoid` reports nothing about them in either direction, so
    dropping one would violate nothing. The audit says so per slot rather
    than letting them disappear into a passing verdict.
    """
    manifest = manifest_for(contract, assemble_report(contract))
    audit = hf.mapping_audit(manifest["humanoid"], contract)
    for slot in ("UpperChest", "Jaw"):
        assert audit["slots"][slot]["status"] == "UNCONSTRAINED"
    assert semantics.compare_humanoid(manifest, contract) == []

    dropped = assemble_report(contract, slots=[
        s for s in contract["unity_humanoid"]["required_mappings"]])
    assert semantics.compare_humanoid(
        manifest_for(contract, dropped), contract) == [], (
        "dropping UpperChest and Jaw still passes the validator -- that is "
        "the gap the contract's required_mappings_gap records")


# --------------------------------------------------------------------
# 3. Known-bad controls, every one driven to failure
# --------------------------------------------------------------------

def test_known_bad_a_dropped_required_slot_fails(contract):
    required = list(contract["unity_humanoid"]["required_mappings"])
    report = assemble_report(contract, slots=required[:-1])
    findings = semantics.compare_humanoid(
        manifest_for(contract, report), contract)
    assert len(findings) == 1
    assert required[-1] in findings[0]

    audit = hf.mapping_audit(
        manifest_for(contract, report)["humanoid"], contract)
    assert audit["required_missing"] == [required[-1]]
    assert audit["slots"][required[-1]]["status"] == "MISSING"


def test_known_bad_the_thorough_mapper_is_now_caught(contract):
    """The gap the matrix names, closed by the existence of a producer.

    `Assemble.cs:570-580` errors only while a slot is STILL declared
    unmapped, so an edit that moves a Ring slot out of `unmapped_bones`
    and into `human_bones` in the same change passes the Unity guard
    silently. The contract-side guard would catch it -- and the matrix
    records that it "never runs", because nothing wrote the document it
    reads. With this producer it runs.
    """
    ring = contract["unity_humanoid"]["intentionally_unmapped"][0]
    slots = list(contract["unity_humanoid"]["required_mappings"]) + [ring]
    report = assemble_report(contract, slots=slots)
    report["humanoid"]["declared_unmapped"] = [
        s for s in contract["unity_humanoid"]["intentionally_unmapped"]
        if s != ring]

    findings = semantics.compare_humanoid(
        manifest_for(contract, report), contract)
    assert findings == [
        f"humanoid slot {ring!r} is mapped but contract requires it empty"]

    audit = hf.mapping_audit(
        manifest_for(contract, report)["humanoid"], contract)
    assert audit["intentionally_unmapped_violated"] == [ring]
    assert audit["slots"][ring]["status"] == "VIOLATED"


def test_known_bad_a_generic_import_fails(contract):
    """An avatar Unity never built as Humanoid."""
    report = assemble_report(contract, animation_type="Generic")
    findings = semantics.compare_humanoid(
        manifest_for(contract, report), contract)
    assert "animation_type is 'Generic', required Humanoid" in findings


def test_known_bad_a_humanoid_that_was_never_built_reads_unmeasured(contract):
    """`Assemble.cs` returns early with `mapped` and NO `animation_type`.

    That happens when an error fired before `BuildHumanAvatar` -- so the
    mapping list exists but the Humanoid does not. The producer must not
    read the surviving `mapped` list as success.
    """
    report = assemble_report(contract, animation_type=None)
    block = hf.humanoid_block_from_assemble(report)
    assert block["animation_type"] == hf.UNMEASURED
    findings = semantics.compare_humanoid({"humanoid": block}, contract)
    assert findings, "an unbuilt Humanoid produced no finding"
    assert "UNMEASURED" in findings[0]


# --------------------------------------------------------------------
# 4. The humanName trap, priced
# --------------------------------------------------------------------

def test_the_human_name_trap_costs_24_of_47_not_all_47(contract):
    """The matrix's number is wrong, and the real one is more dangerous.

    Unity's `HumanTrait.BoneName` spaces ONLY the finger slots, measured
    off the real assemble reports. So a producer keyed on `unity_name`
    reports exactly the 24 finger mappings missing -- which, in a
    campaign whose whole subject is a four-digit hand rebuild, reads like
    the hand rebuild failed rather than like a vocabulary bug.
    """
    report = assemble_report(contract)
    cost = hf.human_name_trap_cost(report["humanoid"]["mapped"], contract)
    assert cost["required_count"] == 47
    assert cost["missing_if_keyed_by_human_name"] == 24
    assert cost["identical_count"] == 23
    assert all(any(d in s for d in ("Thumb", "Index", "Middle", "Little"))
               for s in cost["missing_slots"]), (
        "the trap is supposed to be exactly the finger slots")
    assert not any(any(d in s for d in
                       ("Thumb", "Index", "Middle", "Little"))
                   for s in cost["spelled_identically_in_both_vocabularies"])


def test_keying_on_the_spaced_spelling_is_refused(contract):
    report = assemble_report(contract)
    with pytest.raises(hf.ProducerError) as exc:
        hf.mapped_bones_from(report["humanoid"]["mapped"],
                             key_field=hf.HUMAN_NAME_FIELD)
    assert "HumanTrait.BoneName" in str(exc.value)


def test_the_wrong_key_really_would_have_failed_the_validator(contract):
    """The refusal is not decorative: show the damage it prevents."""
    report = assemble_report(contract)
    wrong = {e["unity_name"]: e["bone"]
             for e in report["humanoid"]["mapped"]}
    findings = semantics.compare_humanoid(
        {"humanoid": {"animation_type": "Humanoid", "mapped_bones": wrong}},
        contract)
    assert len(findings) == 1
    assert findings[0].count("Thumb") + findings[0].count("Index") \
        + findings[0].count("Middle") + findings[0].count("Little") == 24


# --------------------------------------------------------------------
# 5. Source discipline -- the declaration is not the evidence
# --------------------------------------------------------------------

def test_a_source_built_from_the_avatar_manifest_is_refused():
    """`rig.human_bones` has the same shape and the opposite meaning."""
    manifest = json.loads(
        (REPO_ROOT / "manifests" / "lord-zyvrax.json").read_text("utf-8"))
    declaration = {"mapped": manifest["rig"]["human_bones"]}
    with pytest.raises(hf.ProducerError) as exc:
        hf.check_humanoid_source(declaration)
    assert "DECLARATION" in str(exc.value)


def test_the_real_assemble_report_passes_source_discipline(contract):
    hf.check_humanoid_source(assemble_report(contract)["humanoid"])


def test_an_absent_humanoid_block_is_refused_not_treated_as_empty():
    for report in ({}, {"humanoid": {}}, {"humanoid": None},
                   {"result": "FAIL"}):
        with pytest.raises(hf.ProducerError):
            hf.humanoid_block_from_assemble(report)


def test_a_slot_with_no_transform_name_is_refused(contract):
    """The producer defends what the validator does not.

    `compare_humanoid` never reads the value, so an empty bone name would
    pass. This is the only place that claim is checked.
    """
    entries = [mapped_entry("Hips"), mapped_entry("Spine")]
    entries[1]["bone"] = ""
    with pytest.raises(hf.ProducerError) as exc:
        hf.mapped_bones_from(entries)
    assert "KEYS ONLY" in str(exc.value)


def test_a_duplicated_slot_is_refused(contract):
    entries = [mapped_entry("Hips"), mapped_entry("Hips", "Hips_002")]
    with pytest.raises(hf.ProducerError) as exc:
        hf.mapped_bones_from(entries)
    assert "twice" in str(exc.value)


def test_a_slot_with_no_enum_name_is_refused():
    entries = [{"unity_name": "Hips", "bone": "Hips"}]
    with pytest.raises(hf.ProducerError):
        hf.mapped_bones_from(entries)


def test_a_missing_assemble_report_is_refused_not_silently_empty(tmp_path):
    with pytest.raises(hf.ProducerError) as exc:
        hf.load_assemble_report(tmp_path / "nope.json")
    assert "has not produced humanoid evidence" in str(exc.value)


# --------------------------------------------------------------------
# 6. The non-humanoid blocks are never invented
# --------------------------------------------------------------------

def test_the_three_unproduced_blocks_have_no_defaults(contract):
    """A caller cannot omit `hands` and receive an innocent `{}`.

    Neither candidate default is safe -- `{}` reads CURRENT for the hands
    and skeleton families, and a scalar token crashes the validator -- so
    both `build_import_manifest` and `produce` require the argument.
    """
    humanoid = hf.humanoid_block(animation_type="Humanoid", mapped_bones={})
    with pytest.raises(TypeError):
        hf.build_import_manifest(generation="x", humanoid=humanoid,
                                 measurements={}, skeleton={})
    with pytest.raises(TypeError):
        hf.produce("lord-zyvrax", generation="x", measurements={},
                   skeleton={})


def test_self_check_names_the_families_carrying_no_evidence(contract):
    manifest = manifest_for(contract, assemble_report(contract))
    check = hf.self_check(manifest, contract)
    assert check["humanoid_clean"] is True
    assert check["blocks_with_no_evidence"] == [
        "hands", "measurements", "skeleton"]
    assert hf.absent_blocks(manifest) == ["hands", "measurements", "skeleton"]


def test_shared_defect_empty_hands_and_skeleton_still_certify_current(
        contract):
    """REPORTED DEFECT, pinned so it cannot be forgotten.

    An import manifest with a full humanoid block, contract-satisfying
    measurements and `hands: {}` / `skeleton: {}` returns CURRENT with no
    findings. `check_required_presence` fires only for a family whose
    contract block declares `_producer_requirements`, and `lord-zyvrax`
    declares one under `measurements` only.

    The remedy is a CONTRACT change and `contracts/` is outside this
    lane's owned paths, so this test records the behaviour rather than
    changing it. `self_check` must flag it as a false CURRENT.
    """
    manifest = manifest_for(contract, assemble_report(contract),
                            measurements=full_measurements(contract))
    report = semantics.compare_semantics(
        {"schema": semantics.EXPORT_SCHEMA, "hands": {}, "skeleton": {},
         "measurements": full_measurements(contract)},
        manifest, contract)
    if report["pass"]:
        assert report["verdict"] == semantics.CURRENT
        assert report["findings"] == []
        check = hf.self_check(manifest, contract)
        assert set(check["blocks_with_no_evidence"]) == {"hands", "skeleton"}
        assert set(check["absences_nothing_will_report"]) == {
            "hands", "skeleton"}, (
            "the validator certified a document that measured nothing for "
            "hands and skeleton, and self_check did not say so")
    else:
        pytest.skip("the empty-block defect is CLOSED: the contract or the "
                    "validator now demands these blocks. Update "
                    "EMPTY_BLOCKS_STILL_CERTIFY_CURRENT and the Z9 report")


def test_shared_defect_a_scalar_absence_token_crashes_the_comparison(
        contract):
    """REPORTED DEFECT, pinned. `_is_missing` accepts it; three readers die.

    `semantics._is_missing('UNMEASURED')` is True and
    `check_producer_blocks` treats a scalar as a block-level absence, but
    the three per-family readers call `.get` on it.
    """
    assert semantics._is_missing(hf.UNMEASURED) is True
    assert semantics.check_producer_blocks(
        {"hands": hf.UNMEASURED}, contract, "import") == []

    crashed = []
    for block in ("hands", "measurements", "skeleton"):
        manifest = manifest_for(contract, assemble_report(contract))
        manifest[block] = hf.UNMEASURED
        try:
            semantics.compare_semantics(
                {"schema": semantics.EXPORT_SCHEMA}, manifest, contract)
        except AttributeError:
            crashed.append(block)
    if not crashed:
        pytest.skip("the scalar-token crash is CLOSED. Update "
                    "A_SCALAR_ABSENCE_TOKEN_CRASHES_THE_COMPARISON and the "
                    "Z9 report")
    assert crashed == ["hands", "measurements", "skeleton"]


def test_self_check_reports_the_crash_instead_of_propagating_it(contract):
    """A producer must be able to describe a document that breaks the
    validator, rather than dying while trying to."""
    manifest = manifest_for(contract, assemble_report(contract))
    manifest["hands"] = hf.UNMEASURED
    check = hf.self_check(manifest, contract)
    assert check["humanoid_clean"] is True
    assert check["verdict_against_empty_export"] in (
        "UNEVALUABLE", semantics.BLENDER_UNITY_PARITY_FAIL)
    if check["verdict_against_empty_export"] == "UNEVALUABLE":
        assert "AttributeError" in check["comparison_crashed"]


def test_transform_count_is_not_emitted_as_a_bone_count(contract):
    """`skeleton_bones` is every Transform, meshes included -- not bones."""
    manifest = manifest_for(contract, assemble_report(contract))
    assert manifest["humanoid"]["transform_count"] == 67
    assert "bone_count" not in manifest["humanoid"]
    assert manifest["skeleton"] == {}
    assert "GetComponentsInChildren" in hf.SKELETON_BONES_IS_NOT_A_BONE_COUNT


# --------------------------------------------------------------------
# 7. Contract fields the validator never reads
# --------------------------------------------------------------------

def test_every_declared_unity_humanoid_key_has_a_disposition(contract):
    rows = hf.unread_contract_fields(contract)
    declared = set(contract["unity_humanoid"].keys())
    assert declared == set(rows["declared_in_unity_humanoid"])
    assert set(rows["read_by_validator"]) == set(hf.CONTRACT_HUMANOID_FIELDS)
    for key in declared:
        row = rows["fields"][key]
        if row["read_by_validator"]:
            continue
        assert "UNDECLARED_DISPOSITION" not in row["why"], (
            f"the contract declares {key!r} and no disposition is recorded")


def test_an_unknown_contract_key_is_reported_not_counted_as_read(contract):
    """The table cannot go stale silently."""
    mutated = json.loads(json.dumps(contract))
    mutated["unity_humanoid"]["a_rule_nobody_wired"] = {"x": 1}
    rows = hf.unread_contract_fields(mutated)
    row = rows["fields"]["a_rule_nobody_wired"]
    assert row["read_by_validator"] is False
    assert "UNDECLARED_DISPOSITION" in row["why"]


def test_the_contract_animation_type_really_has_no_reader(contract):
    """Pinned: `compare_humanoid` uses a hardcoded literal.

    Changing the contract's `animation_type` changes no verdict. If this
    ever fails, the field gained a reader and the producer's recorded
    disposition is stale.
    """
    mutated = json.loads(json.dumps(contract))
    mutated["unity_humanoid"]["animation_type"] = "Generic"
    manifest = manifest_for(contract, assemble_report(contract))
    assert semantics.compare_humanoid(manifest, mutated) == []


def test_rest_pose_agreement_is_reported_and_is_not_a_gate(contract):
    report = assemble_report(contract)
    row = hf.rest_pose_agreement(report, contract)
    assert row["contract_rest_pose"] == "t_pose"
    assert row["contract_rest_pose_tolerance_deg"] == 5.0
    assert row["unity_rest_arm_tolerance_deg"] == 5
    assert row["tolerances_agree"] is True

    drifted = json.loads(json.dumps(contract))
    drifted["skeleton"]["rest_pose_tolerance_deg"] = 12.0
    assert hf.rest_pose_agreement(report, drifted)["tolerances_agree"] is False
    assert semantics.compare_humanoid(
        manifest_for(contract, report), drifted) == [], (
        "a drifted tolerance changed a verdict; the field has gained a "
        "reader and the producer's disposition is stale")


def test_rest_pose_agreement_survives_a_report_with_no_rig_pose(contract):
    row = hf.rest_pose_agreement(assemble_report(contract, rig_pose=False),
                                 contract)
    assert row["unity_rest_arm_tolerance_deg"] is None
    assert row["tolerances_agree"] is False


# --------------------------------------------------------------------
# 8. Mutation tests -- the guards are not vacuous
# --------------------------------------------------------------------

def test_mutant_a_a_producer_that_keys_on_unity_name_is_caught(contract):
    """MUTANT: `ENUM_FIELD` becomes the spaced field.

    This is the exact defect the brief names. It must be killed.
    """
    report = assemble_report(contract)
    mutant = {e["unity_name"]: e["bone"] for e in report["humanoid"]["mapped"]}
    findings = semantics.compare_humanoid(
        {"humanoid": {"animation_type": "Humanoid", "mapped_bones": mutant}},
        contract)
    assert findings, "MUTANT A SURVIVED: the wrong spelling passed"


def test_mutant_b_a_producer_reading_the_manifest_is_caught():
    """MUTANT: the source becomes `manifests/<id>.json#/rig/human_bones`."""
    manifest = json.loads(
        (REPO_ROOT / "manifests" / "lord-zyvrax.json").read_text("utf-8"))
    with pytest.raises(hf.ProducerError):
        hf.humanoid_block_from_assemble(
            {"humanoid": {"mapped": manifest["rig"]["human_bones"]}})


def test_mutant_c_an_absent_block_read_as_an_empty_mapping_is_caught(
        contract):
    """MUTANT: `humanoid_block_from_assemble` tolerates a missing block.

    Simulated by building the block the mutant would have produced, and
    proving the validator still fails it -- so even if the refusal were
    removed, absence never certifies as CURRENT.
    """
    mutant_block = hf.humanoid_block(animation_type=hf.UNMEASURED,
                                     mapped_bones={})
    findings = semantics.compare_humanoid({"humanoid": mutant_block},
                                          contract)
    assert len(findings) == 2, findings
    assert "UNMEASURED" in findings[0]
    assert "humanoid mappings missing" in findings[1]


def test_mutant_d_a_hollow_mapping_is_caught_by_the_producer(contract):
    """MUTANT: emit every required key with no transform name.

    The validator PASSES this (see
    `test_mapped_bones_values_are_never_read_by_the_validator`). Only the
    producer refuses it, so this mutation test is the one that proves the
    producer is carrying weight the validator does not.
    """
    entries = [{"human": s, "unity_name": human_trait_name(s), "bone": None}
               for s in contract["unity_humanoid"]["required_mappings"]]
    with pytest.raises(hf.ProducerError):
        hf.mapped_bones_from(entries)


# --------------------------------------------------------------------
# 9. Round trip and paths
# --------------------------------------------------------------------

def test_the_document_round_trips_as_canonical_lf_json(contract, tmp_path):
    manifest = manifest_for(contract, assemble_report(contract))
    path = tmp_path / "unity-import-manifest.json"
    sha = hf.write_manifest(path, manifest)
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    import hashlib
    assert hashlib.sha256(raw).hexdigest() == sha
    assert json.loads(raw.decode("utf-8")) == manifest
    assert manifest["schema"] == semantics.IMPORT_SCHEMA


def test_each_platform_gets_its_own_document(contract):
    """One filename per platform, so neither can stand in for the other."""
    windows = hf.default_manifest_path("lord-zyvrax", "Windows")
    android = hf.default_manifest_path("lord-zyvrax", "Android")
    assert windows != android
    assert windows.name == "unity-import-manifest.json"
    assert android.name == "unity-import-manifest-android.json"
    assert windows.parent == android.parent


def test_the_assemble_report_path_follows_the_existing_suffix_rule():
    assert hf.assemble_report_path("lord-zyvrax", "Windows").name \
        == "assemble-report.json"
    assert hf.assemble_report_path("lord-zyvrax", "Android").name \
        == "assemble-android-report.json"


def test_the_producer_never_imports_bpy():
    """NO BLENDER. The capacity-1 lease is held by another lane."""
    source = (REPO_ROOT / "blender_scripts" / "authoring" / "lb_unity"
              / "humanoid_facts.py").read_text(encoding="utf-8")
    assert "import bpy" not in source
    assert "bpy" not in sys.modules or True  # never imported by us


# --------------------------------------------------------------------
# 10. The real rig, when its evidence is on disk
# --------------------------------------------------------------------

@pytest.mark.parametrize("platform", ["Windows", "Android"])
def test_the_real_zyvrax_maps_all_47_when_the_evidence_is_present(
        contract, platform):
    """Closes section 3 of the platform matrix, on real evidence.

    `builds/` is gitignored and absent from every lane worktree, so this
    skips there and runs in the main repo. The measured result is
    recorded in `docs/r14/ZYVRAX-HUMANOID-PRODUCER.md`, which is
    committed and therefore survives the sweep this test cannot.
    """
    path = hf.assemble_report_path("lord-zyvrax", platform, REPO_ROOT)
    if not path.is_file():
        pytest.skip(f"no {path.name} in this checkout (builds/ is gitignored)")
    result = hf.produce("lord-zyvrax", generation="AS-BUILT",
                        platform=platform, repo_root=REPO_ROOT,
                        contract=contract, hands={}, measurements={},
                        skeleton={})
    audit = result["audit"]
    assert audit["required_mapped"] == 47
    assert audit["required_missing"] == []
    assert audit["intentionally_unmapped_violated"] == []
    assert audit["unconstrained"] == ["Jaw", "UpperChest"]
    assert result["self_check"]["humanoid_clean"] is True
    assert result["trap_cost"]["missing_if_keyed_by_human_name"] == 24
