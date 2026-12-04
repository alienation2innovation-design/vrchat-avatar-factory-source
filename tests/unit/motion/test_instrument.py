"""The Measurement Instrument Certificate, and the bug it was built
for.

THE ACCEPTANCE IS THE DELIVERABLE. If this machinery cannot refuse the
Wave 0 `arm_range_sweep` -- seven muscle groups, five of them
reporting exactly 35.538 degrees, deterministic, mirroring to a gap of
exactly 0, running cleanly, worthless -- then it does not ship. Both
directions are proved on the recorded numbers: the broken sweep is
REFUSED with the refusal naming `discrimination`, `sensitivity` and
the constant, and the repaired sweep is CERTIFIED on the corrected
readings from `docs/ARM-HAND-WAVE0-FINDINGS.md`.

WHERE THE FIXTURE LIVES, AND WHY HERE. `contracts/` belongs to the
Lead for this wave, so no `contracts/instruments/arm.range.json` is
written. The specimen is module data in this file instead -- tracked
in git, reviewable, and regenerable into
`builds/_agents/af-f1-instruments/wave0_replay.json` by running this
module directly:

    python tests/unit/motion/test_instrument.py

The tests deliberately do NOT write that artifact. A unit suite that
rewrites a finished lane's evidence in place is how evidence stops
being evidence.

EVERY OBSERVATION CARRIES ITS PROVENANCE. `recorded` means the number
is in `docs/ARM-HAND-WAVE0-FINDINGS.md` as measured; `reconstructed`
means this lane derived what the control WOULD have read from a
described mechanism, and it is labelled so nobody mistakes it for a
measurement. Wave 0 declared no controls at all, so a replay of what
they would have said is the only thing that can exist.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# RUNNABLE AS A SCRIPT, so the replay artifact regenerates in one
# command. pytest puts the repo root on `sys.path` itself; `python
# tests/unit/motion/test_instrument.py` does not, and an installed
# `factory` would otherwise shadow the tree this lane was built
# against -- which is the same "invisible to an installed build"
# failure `pyproject.toml` documents for `factory.generation`.
#
# INSERTED AT THE FRONT UNCONDITIONALLY, not "if absent": this
# worktree is already further down `sys.path` than the main checkout,
# so a presence check would leave the main tree winning and the script
# would silently measure somebody else's bytes.
if __name__ == "__main__":
    sys.path.insert(0, str(REPO_ROOT))

import pytest                                              # noqa: E402

from factory.motion import controls as C                   # noqa: E402
from factory.motion import instrument as I                 # noqa: E402
from factory.motion import store as store_mod              # noqa: E402
from factory.motion.gates import UNMEASURED                # noqa: E402


# =====================================================================
# The Wave 0 specimen
# =====================================================================

#: The constant. `neutral_offset_from_rest_deg` -- the gap between
#: Unity's relaxed pose and the T-pose -- reported as though it were a
#: range of motion, by five of seven muscle groups.
CONSTANT = 35.538

#: `unity/bridge/RigPose.cs` is the measure. It is listed UNPINNED
#: (`sha256: null`) because Wave 0 pinned nothing: that is the state
#: the sweep shipped in, and pinning it retroactively would make the
#: replay describe an instrument that never existed.
ARM_RANGE_CONTRACT = {
    "schema": "af-instrument-contract/1",
    "instrument_id": "arm.range",
    "version": "0.1.0",
    "title": "Arm and hand range of motion, per muscle group",
    "implementation": {
        "language": "csharp",
        "entry_point": "RigPose.ArmRangeSweep",
        "files": [{"path": "unity/bridge/RigPose.cs",
                   "sha256": None,
                   "role": "the swept measurement"}],
    },
    "produces": {
        "sweeps": ["arm_range_sweep"],
        "fact_keys": ["arms.range.flexion_deg",
                      "arms.range.axial_roll_deg",
                      "arms.worst_mirror_gap_deg"],
    },
    "criticality": "CRITICAL",
    "controls": [
        {
            "control_id": "positive__a_roll_group_reports_zero_flexion",
            "kind": "positive",
            "input": {"source": "replay",
                      "ref": "docs/ARM-HAND-WAVE0-FINDINGS.md#1"},
            "expect": {"law": "within_tolerance", "value": 0.0,
                       "tolerance": 0.001},
            "why": "a group that turns a bone about its OWN LONG AXIS "
                   "moves no endpoint out of the flexion plane, so its "
                   "flexion is analytically zero. sweep.py measured the "
                   "same thing from the other side: '+/-Y does not move "
                   "the wrist at all, because that is the bone's own "
                   "length'. The tolerance is the sweep's own reporting "
                   "resolution, which prints three decimals (0.007, "
                   "159.993).",
        },
        {
            "control_id": "sensitivity__travel_tracks_the_driven_angle",
            "kind": "sensitivity",
            "input": {"source": "synthetic",
                      "perturbation": {
                          "quantity": "driven muscle value",
                          "fractions": [-0.10, -0.05, 0.0, 0.05, 0.10]}},
            "expect": {"law": "moves_at_least", "min_response": 1.0},
            "why": "drive the muscle harder and the reported travel "
                   "must change. A floor of 1 degree sits far above "
                   "the 0.001 degree reporting resolution and far "
                   "below the 4.5 degrees a 5% perturbation of a 90 "
                   "degree drive actually produces, so it can only "
                   "catch a measure that ignores its input -- which "
                   "is precisely what Wave 0 did.",
        },
        {
            "control_id": "discrimination__seven_groups_seven_readings",
            "kind": "discrimination",
            "input": {"source": "replay",
                      "ref": "docs/ARM-HAND-WAVE0-FINDINGS.md#1"},
            "expect": {"law": "all_distinct", "min_margin": 1.0},
            "why": "seven anatomically different muscle groups must "
                   "report seven different travels. The closest pair "
                   "in the repaired sweep is 5.002 degrees apart "
                   "(Hand In-Out 39.998 against Forearm Twist 45.0), "
                   "so a margin of 1 degree is five times below the "
                   "real separation and a thousand times above the "
                   "reporting resolution. Five groups returning one "
                   "constant fails this BY CONSTRUCTION.",
        },
        {
            "control_id": "invariance__mirror_negates_the_roll",
            "kind": "invariance",
            "input": {"source": "replay",
                      "ref": "docs/ARM-HAND-WAVE0-FINDINGS.md#6"},
            "expect": {"law": "mirror_axis_negate_angle",
                       "tolerance": 0.001,
                       "quantity_is_rotational": True},
            "why": "a rotation is a pseudo-vector: reflecting R across "
                   "a plane with matrix M gives M R M, a rotation "
                   "about the axis M.a by MINUS the angle. So the "
                   "right side must report the NEGATIVE of the left, "
                   "and contracts/anatomy/lord-zyvrax.json records "
                   "left -Z against right +Z for exactly this reason. "
                   "Wave 0's worst_mirror_gap_deg was 0 on garbage.",
        },
    ],
    "known_limitations": [
        {"what": "no negative control names a build with a genuinely "
                 "immobile joint",
         "why": "no build in this lineage has one. Recording a control "
                "build that does not exist would claim a build fails "
                "that does not, which is the argument no_webbing "
                "already makes in the gate library."},
        {"what": "no independent_path control is declared",
         "why": "no second implementation of arm.range exists. The "
                "Blender-side elbow_flexion_probe measures a DISTANCE "
                "(431.084mm at rest closing to 112.396mm) and "
                "converting it to an angle needs an error model this "
                "lane does not have; the law of cosines on the "
                "recorded 256.761/175.587mm segments gives 158.9032 "
                "degrees against the sweep's 159.993, and 1.09 "
                "degrees is not a tolerance anybody has derived."},
        {"what": "the observable was angle-from-horizontal",
         "why": "a world-space scalar nearly blind to twist and to "
                "elbow flexion in a T-pose, because that motion "
                "happens IN the horizontal plane. This is the "
                "limitation that made the constant invisible."},
    ],
}

#: THE SEVEN GROUPS, before and after. Both columns are recorded in
#: `docs/ARM-HAND-WAVE0-FINDINGS.md`; the repaired figure is the
#: larger of the group's two travel directions, which for the two
#: twist groups is the LowerArm axial roll.
BROKEN_TRAVEL = {
    "Arm Down-Up": 95.037,
    "Arm Front-Back": 70.286,
    "Arm Twist In-Out": CONSTANT,
    "Forearm Stretch": CONSTANT,
    "Forearm Twist In-Out": CONSTANT,
    "Hand Down-Up": CONSTANT,
    "Hand In-Out": CONSTANT,
}

REPAIRED_TRAVEL = {
    "Arm Down-Up": 82.266,
    "Arm Front-Back": 108.848,
    "Arm Twist In-Out": 94.2,
    "Forearm Stretch": 159.993,
    "Forearm Twist In-Out": 45.0,
    "Hand Down-Up": 56.696,
    "Hand In-Out": 39.998,
}

BROKEN_OBSERVATIONS = {
    "positive__a_roll_group_reports_zero_flexion": {
        "provenance": "recorded -- the before table reports +/-35.538 "
                      "for Arm Twist In-Out and Forearm Twist In-Out",
        "measured": [
            {"label": "Arm Twist In-Out flexion", "measured": CONSTANT},
            {"label": "Forearm Twist In-Out flexion",
             "measured": CONSTANT}],
    },
    "sensitivity__travel_tracks_the_driven_angle": {
        "provenance": "reconstructed -- no perturbation sweep was run "
                      "in Wave 0. The reading is the constant at every "
                      "fraction because bodyRotation was reset to "
                      "identity INSIDE the sweep, which threw away the "
                      "baseline and injected neutral_offset_from_rest "
                      "into every group regardless of what was driven.",
        "baseline": CONSTANT,
        "points": [{"fraction": -0.10, "value": CONSTANT},
                   {"fraction": -0.05, "value": CONSTANT},
                   {"fraction": 0.0, "value": CONSTANT},
                   {"fraction": 0.05, "value": CONSTANT},
                   {"fraction": 0.10, "value": CONSTANT}],
    },
    "discrimination__seven_groups_seven_readings": {
        "provenance": "recorded -- the before column of the Wave 0 "
                      "findings table",
        "outputs": dict(BROKEN_TRAVEL),
    },
    "invariance__mirror_negates_the_roll": {
        "provenance": "recorded -- worst_mirror_gap_deg was exactly 0, "
                      "which on a rotational quantity means the two "
                      "sides reported the SAME signed angle",
        "pairs": [
            {"label": "Arm Twist In-Out roll", "value": CONSTANT,
             "transformed": CONSTANT},
            {"label": "Forearm Twist In-Out roll", "value": CONSTANT,
             "transformed": CONSTANT}],
    },
}

REPAIRED_OBSERVATIONS = {
    "positive__a_roll_group_reports_zero_flexion": {
        "provenance": "recorded -- the corrected table reports flexion "
                      "0 for both twist groups",
        "measured": [
            {"label": "Arm Twist In-Out flexion", "measured": 0.0},
            {"label": "Forearm Twist In-Out flexion", "measured": 0.0}],
    },
    "sensitivity__travel_tracks_the_driven_angle": {
        "provenance": "reconstructed -- the repaired instrument "
                      "measures joint flexion against each bone's own "
                      "parent and axial roll by swing-twist about the "
                      "bone's own long axis, both of which are linear "
                      "in the driven muscle value. The points are that "
                      "linearity, not a measured sweep.",
        "baseline": 90.0,
        "points": [{"fraction": -0.10, "value": 81.0},
                   {"fraction": -0.05, "value": 85.5},
                   {"fraction": 0.0, "value": 90.0},
                   {"fraction": 0.05, "value": 94.5},
                   {"fraction": 0.10, "value": 99.0}],
    },
    "discrimination__seven_groups_seven_readings": {
        "provenance": "recorded -- the corrected table, section 6",
        "outputs": dict(REPAIRED_TRAVEL),
    },
    "invariance__mirror_negates_the_roll": {
        "provenance": "recorded -- 'the roll figures are precise "
                      "negatives of each other'",
        "pairs": [
            {"label": "forearm roll", "value": 45.0,
             "transformed": -45.0},
            {"label": "hand roll", "value": 84.6, "transformed": -84.6},
            {"label": "upper arm roll", "value": 47.5,
             "transformed": -47.5}],
    },
}


def wave0_replay(repo_root=REPO_ROOT, at_utc="1970-01-01T00:00:00Z"
                 ) -> dict:
    """Both verdicts side by side, with the control rows that produced
    each.

    It exists so the result is legible without running anything: a
    brief that asks for evidence only in prose lets a lane build the
    right thing and show nobody.
    """
    broken = I.evaluate(ARM_RANGE_CONTRACT, BROKEN_OBSERVATIONS,
                        repo_root=repo_root, at_utc=at_utc)
    repaired = I.evaluate(ARM_RANGE_CONTRACT, REPAIRED_OBSERVATIONS,
                          repo_root=repo_root, at_utc=at_utc)
    refusals = " ".join(broken["refusals"])
    return {
        "schema": "af-instrument-wave0-replay/1",
        "task_id": "af-f1-instruments",
        "instrument_id": ARM_RANGE_CONTRACT["instrument_id"],
        "the_constant": CONSTANT,
        "why": (
            "arm_range_sweep reported measured: true for seven muscle "
            "groups and five of them returned exactly 35.538 degrees, "
            "which is neutral_offset_from_rest_deg -- the gap between "
            "Unity's relaxed pose and the T-pose. It was "
            "deterministic, it mirrored to a gap of exactly 0, it ran "
            "cleanly, and it was worthless. This repository could "
            "refuse stale evidence, refuse UNMEASURED as PASS and "
            "refuse a gate that stopped failing its own negative "
            "control, and it had no way at all to refuse an "
            "instrument that reports a constant. This document is the "
            "two verdicts the machinery now returns on the recorded "
            "numbers."),
        "provenance_note": (
            "Wave 0 declared no controls at all, so this is a replay "
            "of what they WOULD have said. Every observation block "
            "carries its own `provenance`: `recorded` means the "
            "number is in docs/ARM-HAND-WAVE0-FINDINGS.md as "
            "measured, `reconstructed` means this lane derived what "
            "the control would have read from a described mechanism. "
            "The two sensitivity blocks are the only reconstructed "
            "ones, and no sensitivity sweep exists for either side."),
        "implementation_note": (
            "the two sides differ in the bytes of "
            "unity/bridge/RigPose.cs -- before and after the four "
            "compounding fixes -- but Wave 0 pinned nothing, so the "
            "contract lists that file UNPINNED and the generation "
            "digest resolves from the tree as it stands. The replay "
            "is about the CONTROLS, not about the pinning."),
        "contract": ARM_RANGE_CONTRACT,
        "sides": {
            "broken": {
                "what": "the Wave 0 sweep as it shipped",
                "observations": BROKEN_OBSERVATIONS,
                "result": broken["result"],
                "refusals": broken["refusals"],
                "control_rows": broken["controls"]["rows"],
                "certificate_id": broken["certificate_id"],
                "certificate_sha256": broken["certificate_sha256"],
            },
            "repaired": {
                "what": "the corrected sweep, section 6 of the "
                        "findings",
                "observations": REPAIRED_OBSERVATIONS,
                "result": repaired["result"],
                "refusals": repaired["refusals"],
                "control_rows": repaired["controls"]["rows"],
                "certificate_id": repaired["certificate_id"],
                "certificate_sha256": repaired["certificate_sha256"],
            },
        },
        "acceptance": {
            "broken_is_refused":
                broken["result"] == I.REFUSED,
            "refusal_names_discrimination":
                "discrimination__seven_groups_seven_readings"
                in refusals,
            "refusal_names_sensitivity":
                "sensitivity__travel_tracks_the_driven_angle"
                in refusals,
            "refusal_names_the_constant": "35.538" in refusals,
            "repaired_is_certified":
                repaired["result"] == I.CERTIFIED,
        },
        "human_broken": I.human(broken),
        "human_repaired": I.human(repaired),
    }


# =====================================================================
# 1. THE ACCEPTANCE -- both directions, on the recorded numbers
# =====================================================================

@pytest.fixture(scope="module")
def replay():
    return wave0_replay()


def test_the_broken_wave0_sweep_is_refused(replay):
    """IF THE MACHINERY CANNOT REFUSE THE BUG IT WAS BUILT FOR, IT
    DOES NOT SHIP."""
    broken = replay["sides"]["broken"]
    assert broken["result"] == I.REFUSED
    refusals = " ".join(broken["refusals"])
    assert "discrimination__seven_groups_seven_readings" in refusals
    assert "sensitivity__travel_tracks_the_driven_angle" in refusals
    assert "35.538" in refusals


def test_the_refusal_names_the_constant_and_the_five_groups(replay):
    rows = replay["sides"]["broken"]["control_rows"]
    fault = rows["discrimination__seven_groups_seven_readings"][
        "stopped_firing"][0]
    assert fault["repeated_values"] == [CONSTANT]
    assert fault["outputs_involved"] == [
        "Arm Twist In-Out", "Forearm Stretch",
        "Forearm Twist In-Out", "Hand Down-Up", "Hand In-Out"]


def test_the_broken_sweep_fails_all_four_of_its_controls(replay):
    """Deterministic, symmetric, clean -- and every control it would
    have declared fires."""
    report = replay["sides"]["broken"]["control_rows"]
    assert all(row["demonstrated"] is False
               for row in report.values())
    # The measure is at fault on three of them; on the positive
    # control the declared value and the reading disagree, which is a
    # different repair.
    assert report["positive__a_roll_group_reports_zero_flexion"][
        "control_value_disagrees"]
    for name in ("sensitivity__travel_tracks_the_driven_angle",
                 "discrimination__seven_groups_seven_readings",
                 "invariance__mirror_negates_the_roll"):
        assert report[name]["stopped_firing"], name


def test_the_mirror_gap_of_zero_is_what_fires_the_invariance_control(
        replay):
    """The symmetry that made the garbage look clean is the finding."""
    row = replay["sides"]["broken"]["control_rows"][
        "invariance__mirror_negates_the_roll"]
    fault = row["stopped_firing"][0]
    assert fault["expected_transformed"] == pytest.approx(-CONSTANT)
    assert "EQUALS the original" in fault["why"]


def test_the_repaired_sweep_is_certified(replay):
    repaired = replay["sides"]["repaired"]
    assert repaired["result"] == I.CERTIFIED, repaired["refusals"]
    assert repaired["refusals"] == []
    assert all(row["demonstrated"] is True
               for row in repaired["control_rows"].values())


def test_the_corrected_numbers_are_the_ones_the_findings_record(
        replay):
    """A replay that quietly drifted off the recorded evidence would
    be no acceptance at all."""
    outputs = replay["sides"]["repaired"]["observations"][
        "discrimination__seven_groups_seven_readings"]["outputs"]
    assert outputs["Forearm Stretch"] == 159.993
    assert outputs["Hand Down-Up"] == 56.696
    assert outputs["Hand In-Out"] == 39.998
    assert outputs["Forearm Twist In-Out"] == 45.0
    closest = replay["sides"]["repaired"]["control_rows"][
        "discrimination__seven_groups_seven_readings"][
        "closest_pair_distance"]
    assert closest == pytest.approx(5.002)


def test_every_acceptance_claim_in_the_replay_holds(replay):
    assert replay["acceptance"] == {
        "broken_is_refused": True,
        "refusal_names_discrimination": True,
        "refusal_names_sensitivity": True,
        "refusal_names_the_constant": True,
        "repaired_is_certified": True,
    }


# =====================================================================
# 2. Loading a contract -- every violation at once
# =====================================================================

def _write(tmp_path, contract, name="arm.range.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(contract, indent=2), encoding="utf-8")
    return path


def test_the_specimen_contract_loads_clean(tmp_path):
    path = _write(tmp_path, ARM_RANGE_CONTRACT)
    loaded = I.load_contract("arm.range", REPO_ROOT, path=path)
    assert loaded["instrument_id"] == "arm.range"
    assert I.check_semantics(ARM_RANGE_CONTRACT) == []


def test_a_missing_contract_is_a_refusal_that_says_why(tmp_path):
    with pytest.raises(I.InstrumentError) as caught:
        I.load_contract("nope", tmp_path)
    assert "no instrument contract at" in str(caught.value)


def test_a_law_of_equal_on_a_rotation_is_refused_by_the_validator(
        tmp_path):
    """THE RULE THAT CARRIES THE WEIGHT.

    A rotation is a pseudo-vector, so its mirror is about the mirrored
    axis by the OPPOSITE angle. A control demanding the two sides be
    EQUAL passes exactly when both are driven the same wrong way --
    Wave 0's mirror gap was exactly 0 on garbage.
    """
    broken = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    broken["controls"][3]["expect"]["law"] = "equal"
    problems = I.check_semantics(broken)
    assert len(problems) == 1
    assert "REFUSED on a rotational quantity" in problems[0]
    assert "pseudo-vector" in problems[0]

    path = _write(tmp_path, broken)
    with pytest.raises(I.InstrumentError) as caught:
        I.load_contract("arm.range", REPO_ROOT, path=path)
    assert any("pseudo-vector" in p for p in caught.value.problems)


def test_law_equal_on_a_non_rotational_quantity_is_allowed(tmp_path):
    """The refusal is about rotations, not about equality. A length
    that must survive a rigid motion is a legitimate `equal`."""
    fine = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    fine["controls"][3]["expect"] = {
        "law": "equal", "tolerance": 0.001,
        "quantity_is_rotational": False}
    assert I.check_semantics(fine) == []


def test_a_sensitivity_control_must_declare_its_own_floor(tmp_path):
    """Inventing a plausible number is the exact failure this whole
    milestone exists to refuse."""
    naked = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    del naked["controls"][1]["expect"]["min_response"]
    problems = I.check_semantics(naked)
    assert len(problems) == 1
    assert "expect.min_response" in problems[0]


def test_every_missing_declaration_is_reported_at_once(tmp_path):
    """ALL ERRORS AT ONCE, never the first."""
    naked = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    del naked["controls"][0]["expect"]["tolerance"]
    del naked["controls"][1]["expect"]["min_response"]
    del naked["controls"][2]["expect"]["min_margin"]
    naked["controls"][3]["expect"]["law"] = "equal"
    problems = I.check_semantics(naked)
    assert len(problems) == 4


def test_a_duplicated_control_id_is_refused():
    doubled = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    doubled["controls"].append(
        json.loads(json.dumps(doubled["controls"][0])))
    problems = I.check_semantics(doubled)
    assert any("declared twice" in p for p in problems)


def test_an_invariance_control_may_not_borrow_another_kinds_law():
    borrowed = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    borrowed["controls"][3]["expect"]["law"] = "all_distinct"
    problems = I.check_semantics(borrowed)
    assert any("is not an invariance law" in p for p in problems)


def test_a_contract_filed_under_another_instrument_id_is_refused(
        tmp_path):
    path = _write(tmp_path, ARM_RANGE_CONTRACT)
    with pytest.raises(I.InstrumentError) as caught:
        I.load_contract("hand.forensics", REPO_ROOT, path=path)
    assert any("was loaded as 'hand.forensics'" in p
               for p in caught.value.problems)


def test_a_schema_violation_reports_every_field_at_once(tmp_path):
    bad = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    del bad["criticality"]
    del bad["produces"]["fact_keys"]
    bad["controls"][0]["kind"] = "vibes"
    bad["version"] = "one"
    path = _write(tmp_path, bad)
    with pytest.raises(I.InstrumentError) as caught:
        I.load_contract("arm.range", REPO_ROOT, path=path)
    assert len(caught.value.problems) >= 3


# =====================================================================
# 3. WHICH BYTES -- the certificate binds to an implementation
# =====================================================================

def test_an_instrument_edited_after_certification_is_refused(
        tmp_path):
    """Refused BY COMPARISON rather than by trust, the same discipline
    the motion certificate applies to a contract's sha256."""
    source = tmp_path / "measure.py"
    source.write_text("def measure():\n    return 1\n",
                      encoding="utf-8")
    pinned = hashlib.sha256(source.read_bytes()).hexdigest()
    contract = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    contract["implementation"]["files"] = [
        {"path": "measure.py", "sha256": pinned}]
    assert I.verify_implementation(
        contract, tmp_path)["all_pinned_files_match"] is True

    source.write_text("def measure():\n    return 35.538\n",
                      encoding="utf-8")
    check = I.verify_implementation(contract, tmp_path)
    assert check["all_pinned_files_match"] is False
    issued = I.evaluate(contract, REPAIRED_OBSERVATIONS,
                        repo_root=tmp_path)
    assert issued["result"] == I.REFUSED
    assert any("no longer hashes to what this contract pins"
               in line for line in issued["refusals"])


def test_the_generation_is_the_implementation_digest(tmp_path):
    """Two implementations are two generations, so a certificate for
    one never satisfies the other."""
    source = tmp_path / "measure.py"
    contract = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    contract["implementation"]["files"] = [
        {"path": "measure.py", "sha256": None}]

    source.write_text("a", encoding="utf-8")
    first = I.evaluate(contract, REPAIRED_OBSERVATIONS,
                       repo_root=tmp_path)
    source.write_text("b", encoding="utf-8")
    second = I.evaluate(contract, REPAIRED_OBSERVATIONS,
                        repo_root=tmp_path)
    assert first["generation"] != second["generation"]
    assert second["generation"] == I.implementation_digest(
        contract, tmp_path)
    # And a certificate issued against the first bytes does not
    # satisfy the second.
    I.write(tmp_path, first)
    assert I.current(tmp_path, "arm.range",
                     generation=second["generation"]) is None


def test_a_named_implementation_file_that_is_not_there_is_refused(
        tmp_path):
    contract = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    contract["implementation"]["files"] = [
        {"path": "not_written_yet.py", "sha256": None}]
    issued = I.evaluate(contract, REPAIRED_OBSERVATIONS,
                        repo_root=tmp_path)
    assert issued["result"] == I.REFUSED
    assert any("not there" in line for line in issued["refusals"])


def test_an_unpinned_file_is_reported_rather_than_refused():
    """A real weakness, said out loud. Whether a CRITICAL instrument
    may leave one unpinned is a policy decision this module does not
    get to make."""
    check = I.verify_implementation(ARM_RANGE_CONTRACT, REPO_ROOT)
    assert [row["path"] for row in check["unpinned"]] == [
        "unity/bridge/RigPose.cs"]
    assert check["all_pinned_files_match"] is True


# =====================================================================
# 4. RULE 1 -- UNDEMONSTRATED is never PASS
# =====================================================================

def test_a_critical_instrument_without_the_three_kinds_cannot_certify():
    """It can be nothing better than UNDEMONSTRATED, however cleanly
    it ran. Wave 0 carried none of the three and reported
    `measured: true`."""
    thin = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    thin["controls"] = [thin["controls"][3]]        # invariance only
    issued = I.evaluate(thin, {
        "invariance__mirror_negates_the_roll":
            REPAIRED_OBSERVATIONS[
                "invariance__mirror_negates_the_roll"]},
        repo_root=REPO_ROOT)
    assert issued["result"] == I.UNDEMONSTRATED
    assert issued["refusals"] == []
    assert issued["critical_kinds_missing"] == [
        "positive", "sensitivity", "discrimination"]
    assert any("CRITICAL instrument must carry" in line
               for line in issued["undemonstrated_because"])


def test_an_undemonstrated_instrument_forces_unmeasured(replay):
    thin = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    thin["controls"] = [thin["controls"][3]]
    issued = I.evaluate(thin, {}, repo_root=REPO_ROOT)
    admits = I.admissibility(issued)
    assert admits["admits_facts"] is False
    assert admits["forced_status"] == UNMEASURED
    assert admits["forced"] == {
        "arms.range.flexion_deg": UNMEASURED,
        "arms.range.axial_roll_deg": UNMEASURED,
        "arms.worst_mirror_gap_deg": UNMEASURED}
    assert "never PASS" in admits["why"]


def test_a_certified_instrument_forces_nothing(replay):
    repaired = I.evaluate(ARM_RANGE_CONTRACT, REPAIRED_OBSERVATIONS,
                          repo_root=REPO_ROOT)
    admits = I.admissibility(repaired)
    assert admits["admits_facts"] is True
    assert admits["forced_status"] is None
    assert admits["forced"] == {}


def test_a_refused_instrument_also_forces_unmeasured():
    broken = I.evaluate(ARM_RANGE_CONTRACT, BROKEN_OBSERVATIONS,
                        repo_root=REPO_ROOT)
    assert I.admissibility(broken)["forced_status"] == UNMEASURED


def test_a_declared_control_nobody_ran_is_undemonstrated_not_passed():
    issued = I.evaluate(ARM_RANGE_CONTRACT, {
        key: value for key, value in REPAIRED_OBSERVATIONS.items()
        if key != "invariance__mirror_negates_the_roll"},
        repo_root=REPO_ROOT)
    assert issued["result"] == I.UNDEMONSTRATED
    assert issued["undemonstrated_controls"] == [
        "invariance__mirror_negates_the_roll"]


def test_evidence_for_a_control_nobody_declared_is_refused():
    issued = I.evaluate(ARM_RANGE_CONTRACT, {
        **REPAIRED_OBSERVATIONS,
        "a_control_nobody_wrote": {"measured": 1.0}},
        repo_root=REPO_ROOT)
    assert issued["result"] == I.REFUSED
    assert any("does not declare" in line
               for line in issued["refusals"])


def test_a_supporting_instrument_is_held_to_what_it_declares():
    supporting = json.loads(json.dumps(ARM_RANGE_CONTRACT))
    supporting["criticality"] = "SUPPORTING"
    supporting["controls"] = [supporting["controls"][3]]
    issued = I.evaluate(supporting, {
        "invariance__mirror_negates_the_roll":
            REPAIRED_OBSERVATIONS[
                "invariance__mirror_negates_the_roll"]},
        repo_root=REPO_ROOT)
    assert issued["result"] == I.CERTIFIED
    assert issued["critical_kinds_missing"] == [
        "positive", "sensitivity", "discrimination"]


# =====================================================================
# 5. The certificate itself
# =====================================================================

def test_the_certificate_hashes_itself(replay):
    from factory.motion.contracts import digest

    issued = I.evaluate(ARM_RANGE_CONTRACT, REPAIRED_OBSERVATIONS,
                        repo_root=REPO_ROOT,
                        at_utc="1970-01-01T00:00:00Z")
    body = {key: value for key, value in issued.items()
            if key not in ("certificate_sha256", "certificate_id")}
    assert digest(body) == issued["certificate_sha256"]
    assert issued["certificate_id"].startswith("arm.range@0.1.0:")
    assert issued["certificate_sha256"][:12] in issued[
        "certificate_id"]


def test_the_same_evidence_hashes_the_same_twice():
    kwargs = dict(repo_root=REPO_ROOT, at_utc="1970-01-01T00:00:00Z")
    first = I.evaluate(ARM_RANGE_CONTRACT, REPAIRED_OBSERVATIONS,
                       **kwargs)
    second = I.evaluate(ARM_RANGE_CONTRACT, REPAIRED_OBSERVATIONS,
                        **kwargs)
    assert first == second


def test_summarise_and_human_carry_the_verdict(replay):
    broken = I.evaluate(ARM_RANGE_CONTRACT, BROKEN_OBSERVATIONS,
                        repo_root=REPO_ROOT)
    assert I.summarise(broken)["result"] == I.REFUSED
    text = "\n".join(I.human(broken))
    assert "INSTRUMENT_REFUSED" in text
    assert "REFUSED BECAUSE" in text
    assert "35.538" in text


# =====================================================================
# 6. Storage -- store.py, unchanged
# =====================================================================

def test_a_certificate_is_written_through_the_existing_store(
        tmp_path):
    """No second store. `store.py` is already content-addressed,
    never-mutated, with a `current` pointer and an append-only
    history."""
    issued = I.evaluate(ARM_RANGE_CONTRACT, REPAIRED_OBSERVATIONS,
                        repo_root=REPO_ROOT,
                        at_utc="1970-01-01T00:00:00Z")
    row = I.write(tmp_path, issued)
    assert row["artifact"] == "arm.range"
    assert row["generation"] == issued["generation"]
    stored = I.current(tmp_path, "arm.range")
    assert stored["certificate_sha256"] == issued["certificate_sha256"]
    assert (tmp_path / "builds" / "_avatar" / I.INSTRUMENT_SCOPE
            / "motion").is_dir()


def test_a_certificate_for_another_generation_is_not_current(
        tmp_path):
    """Stale evidence never satisfies a newer implementation, by the
    same comparison that stops it satisfying a newer master."""
    issued = I.evaluate(ARM_RANGE_CONTRACT, REPAIRED_OBSERVATIONS,
                        repo_root=REPO_ROOT)
    I.write(tmp_path, issued)
    assert I.current(tmp_path, "arm.range",
                     generation=issued["generation"]) is not None
    assert I.current(tmp_path, "arm.range",
                     generation="a" * 64) is None


def test_a_superseded_certificate_is_kept_exactly_as_issued(tmp_path):
    broken = I.evaluate(ARM_RANGE_CONTRACT, BROKEN_OBSERVATIONS,
                        repo_root=REPO_ROOT,
                        at_utc="1970-01-01T00:00:00Z")
    repaired = I.evaluate(ARM_RANGE_CONTRACT, REPAIRED_OBSERVATIONS,
                          repo_root=REPO_ROOT,
                          at_utc="1970-01-01T00:00:01Z")
    I.write(tmp_path, broken)
    first_path = tmp_path / store_mod.history(
        tmp_path, I.INSTRUMENT_SCOPE)[0]["path"]
    before = first_path.read_text(encoding="utf-8")
    I.write(tmp_path, repaired)
    assert first_path.read_text(encoding="utf-8") == before
    assert len(I.history(tmp_path)) == 2
    assert I.current(tmp_path, "arm.range")["result"] == I.CERTIFIED


# =====================================================================
# 7. This lane changed no existing verdict
# =====================================================================

def test_no_existing_gate_reads_an_instrument():
    """ADDITIVE ONLY. A gate with no instrument behaves exactly as it
    does today, and wiring one is F2's job, not this lane's."""
    from factory.motion import gates

    source = Path(gates.__file__).read_text(encoding="utf-8")
    assert "instrument" not in source
    cert_source = (Path(gates.__file__).parent
                   / "certificate.py").read_text(encoding="utf-8")
    assert "from factory.motion import instrument" not in cert_source


def test_the_certificate_still_owns_its_own_copy_for_now():
    """The extraction is proved WITHOUT flipping the import, because
    this lane does not own `certificate.py`.

    `test_controls.py` runs both implementations over all 42 gates and
    compares the whole document; this asserts the state that proof
    leaves the tree in, so the day F2 flips the import the change is
    deliberate rather than incidental.
    """
    from factory.motion import certificate as cert

    source = Path(cert.__file__).read_text(encoding="utf-8")
    assert "from factory.motion import controls" not in source
    assert callable(cert.check_negative_controls)
    assert callable(C.check_negative_controls)


if __name__ == "__main__":                       # pragma: no cover
    # Regenerates the lane's replay artifact. Deliberately NOT done by
    # a test: a unit suite that rewrites a finished lane's evidence in
    # place is how evidence stops being evidence.
    #
    # The output directory is an ARGUMENT because `builds/` is
    # gitignored and therefore does not exist inside a lane worktree
    # at all -- the broker reads required_outputs from the MAIN repo,
    # so that is where they have to land. The contract itself is still
    # evaluated against THIS tree, which is the one the lane was built
    # against.
    out_dir = (Path(sys.argv[1]) if len(sys.argv) > 1
               else REPO_ROOT / "builds" / "_agents"
               / "af-f1-instruments")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "wave0_replay.json"
    out.write_text(
        json.dumps(wave0_replay(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(out)
