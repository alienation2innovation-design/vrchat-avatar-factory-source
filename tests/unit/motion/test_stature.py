"""Stature: what counts as this avatar's height, and what does not.

THE DEFECT THIS FILE RECORDS. `c9_verify` takes the maximum Z of the
body mesh and calls it `skull_top`. Lord Zyvrax is a feline: 1328 of
his shell's 28,353 vertices are dominated by the four Ear bones, and
they stand 158.9mm above his crown. So every stature-normalised ratio
was divided by a pair of ears.

    513.621 / 1900.31 (ear tips) = 0.27028
    513.621 / 1741.38 (crown)    = 0.29495

The gate's limit is 0.28. One substitution, and the frozen master
passed a limit it fails. Nobody edited a number to make this come out;
it was measured in Blender on the pinned 4.5.12 and both readings are
frozen in `zyvrax-shoulder-width.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.motion import contracts as contracts_mod
from factory.motion import envelope
from factory.motion.gates import FAIL, GATE_LIBRARY, PASS

REPO_ROOT = Path(__file__).resolve().parents[3]
MEASURED = (REPO_ROOT / "tests" / "fixtures" / "motion"
            / "zyvrax-shoulder-width.json")
GOLDEN = (REPO_ROOT / "tests" / "fixtures" / "motion"
          / "zyvrax-gate-verdicts.json")


@pytest.fixture(scope="module")
def measured():
    return json.loads(MEASURED.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


# --------------------------------------------------------------------
# The measurement
# --------------------------------------------------------------------

def test_the_numerator_was_never_in_dispute(measured):
    """Both readings use the same 513.621mm between the two UpperArm
    bone heads, on all three PC masters. Only the denominator moved."""
    widths = {tag: report["numerators_mm"]["upper_arm_head_separation"]
              for tag, report in measured["reports"].items()}
    assert set(widths) == {"pc_frozen", "pc_corrected_published",
                           "pc_repaired"}
    assert set(widths.values()) == {513.621}


def test_the_ears_are_the_whole_disagreement(measured):
    report = measured["reports"]["pc_frozen"]
    crown = report["denominators_m"]["crown_excluding_ears"]
    top = report["denominators_m"]["shell_top_including_ears"]
    assert crown == pytest.approx(1.74138)
    assert top == pytest.approx(1.90031)
    assert (top - crown) * 1000 == pytest.approx(158.93, abs=0.1)
    assert report["ear_vertices"] == 1328
    assert report["shell_vertices"] == 28353


def test_only_the_crown_reproduces_the_claimed_value(measured):
    """The pair that produces 0.2947 identifies itself."""
    report = measured["reports"]["pc_frozen"]
    for name in report["pairs_matching_the_claim"]:
        assert "crown" in name or "head_region_top" in name
    for name in report["pairs_matching_the_record"]:
        assert "including_ears" in name or "floor_to_top" in name


def test_the_two_independent_measurements_agree(measured, golden):
    """`c9_verify` and the forensic probe are separate code paths that
    walk the rig differently. They agree to the last recorded digit on
    every number they both take, which is what makes the crown figure
    trustworthy rather than merely new."""
    probe = measured["reports"]["pc_frozen"]
    stage = golden["facts"]["pc_frozen"]["arms"]
    assert probe["numerators_mm"]["upper_arm_head_separation"] == \
        stage["biacromial_mm"]
    assert probe["denominators_m"]["shell_top_including_ears"] == \
        stage["skull_top_m"]
    assert probe["denominators_m"]["eye_height"] == \
        stage["eye_height_m"]
    assert probe["ratios"][
        "upper_arm_head_separation / shell_top_including_ears"] == \
        stage["biacromial_over_height"]


# --------------------------------------------------------------------
# What the correction changes
# --------------------------------------------------------------------

def test_the_corrected_gate_fails_the_build_the_old_one_passed(golden):
    assert GATE_LIBRARY["shoulder_width_ratio"].evaluate(
        golden["facts"]["pc_frozen"])["status"] == PASS
    assert GATE_LIBRARY["shoulder_width_over_crown"].evaluate(
        {"arms": {"biacromial_over_crown": 0.29495}})["status"] == FAIL


def test_the_corrected_gate_names_every_master_as_a_control():
    """All three measure 0.29495, so all three are controls."""
    gate = GATE_LIBRARY["shoulder_width_over_crown"]
    assert set(gate.fails_on) == {
        "pc_frozen", "pc_corrected_published", "pc_repaired"}
    assert set(gate.fails_on.values()) == {0.29495}


def test_the_eye_height_ratio_was_wrong_by_more_than_the_shoulder_one():
    """The trap: 0.84865 looked like the obvious consequence of being
    a feline. Measured to the crown it is 0.9261 -- very nearly the
    human 0.936, and the 'tall crown' explanation was the ears."""
    ears = 1.6127 / 1.90031
    crown = 1.6127 / 1.74138
    assert ears == pytest.approx(0.84865, abs=1e-4)
    assert crown == pytest.approx(0.9261, abs=1e-4)
    assert crown - ears > 0.07


# --------------------------------------------------------------------
# The contract is the authority
# --------------------------------------------------------------------

def test_zyvrax_declares_its_crown_and_what_it_excludes():
    anatomy = contracts_mod.load_anatomy(REPO_ROOT, "lord-zyvrax")
    stature = anatomy.stature()
    assert stature["declared"] is True
    assert stature["datum"] == "crown"
    assert stature["excludes"] == ("Ear",)
    assert stature["crown_m"] == pytest.approx(1.74138)
    assert stature["mesh_top_m"] == pytest.approx(1.90031)
    assert anatomy.stature_m() == pytest.approx(1.74138)
    assert "shoulder_width_probe" in stature["measured_by"]


def test_an_undeclared_stature_falls_back_and_says_so():
    """The honest default: it says the bounding box was used and that
    nobody has ruled on whether anything sits above the head."""
    anatomy = contracts_mod.load_anatomy(
        REPO_ROOT, "synthetic-five-finger",
        path=REPO_ROOT / "tests" / "fixtures" / "contracts"
        / "anatomy" / "synthetic-five-finger.json")
    stature = anatomy.stature()
    assert stature["declared"] is False
    assert stature["datum"] == "mesh_top"
    assert stature["excludes"] == ()
    assert "only the contract can say" in stature["why"]


# --------------------------------------------------------------------
# The envelope divides by the crown
# --------------------------------------------------------------------

def test_the_envelope_prefers_the_crown():
    ratios = envelope.avatar_ratios({
        "biacromial_mm": 513.621, "skull_top_m": 1.90031,
        "crown_m": 1.74138, "eye_height_m": 1.6127})
    assert ratios["_stature_datum"] == "crown"
    assert ratios["_stature_m"] == pytest.approx(1.74138)
    assert ratios["_mesh_top_m"] == pytest.approx(1.90031)
    assert ratios["shoulder_width_over_stature"] == pytest.approx(
        0.29495, abs=1e-4)


def test_the_fallback_is_recorded_rather_than_silent():
    """A ratio divided by an ear that does not say so is the defect
    being fixed."""
    ratios = envelope.avatar_ratios({
        "biacromial_mm": 513.621, "skull_top_m": 1.90031,
        "eye_height_m": 1.6127})
    assert ratios["_stature_datum"] == "mesh_top"
    assert ratios["shoulder_width_over_stature"] == pytest.approx(
        0.27028, abs=1e-4)
    assert "may include ears" in ratios["_stature_note"]


# --------------------------------------------------------------------
# A contract must stay readable inside Blender
# --------------------------------------------------------------------

def test_a_contract_loads_without_jsonschema(monkeypatch):
    """Blender ships its own Python and has no `jsonschema`. A harness
    that could not read the contract there would go back to
    hard-coding the anatomy, which is the thing all of this exists to
    stop."""
    import builtins

    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "jsonschema":
            raise ImportError("no jsonschema in this interpreter")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    anatomy = contracts_mod.load_anatomy(REPO_ROOT, "lord-zyvrax")
    assert anatomy.stature_m() == pytest.approx(1.74138)
    assert contracts_mod.loaded_structurally(anatomy.path)


def test_the_structural_fallback_still_catches_a_missing_key(
        monkeypatch, tmp_path):
    """It is not pretending to be the validator; it catches the
    mistakes that make a contract unusable rather than merely wrong."""
    import builtins

    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "jsonschema":
            raise ImportError("no jsonschema in this interpreter")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    schema = json.loads(
        (REPO_ROOT / "schema" / contracts_mod.ANATOMY_SCHEMA)
        .read_text(encoding="utf-8"))
    (tmp_path / "schema").mkdir()
    (tmp_path / "schema" / contracts_mod.ANATOMY_SCHEMA).write_text(
        json.dumps(schema), encoding="utf-8")

    with pytest.raises(contracts_mod.ContractError) as caught:
        contracts_mod.validate_against(
            {"schema": "af-anatomy-contract/1"},
            contracts_mod.ANATOMY_SCHEMA, tmp_path, "x.json")
    assert "structural check only" in str(caught.value)
    assert any("missing required key" in problem
               for problem in caught.value.problems)
