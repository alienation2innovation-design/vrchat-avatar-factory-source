"""Each rest-state gate has ONE subject, and it is the SUPPLIED HUMANOID
REFERENCE -- not the imported bind (R3 2026-09-29, work package A).

    rest_is_t_pose           arms.rest_worst_from_horizontal_deg
    twist_consumed_at_rest   arms.rest_twist_consumed_fraction

In `modelled` mode the reference IS the bind, so the bind is read (and
Lord Z's A-pose still FAILS). With a computed reference the gated facts
read the verified reference skeleton, and the A-pose bind is filed only as
the ungated `arms.bind_*` diagnostics.

The controls are REAL Unity output, committed as excerpts (values as Unity
wrote them) in tests/fixtures/humanoid_reference/:

* unity-reference-2-lord-z-365a8304.report-excerpt.json -- computed_tpose,
  reference-2, check MATCH, bind 46.718 deg (verify-...T010505Z)
* unity-modelled-lord-z-365a8304.report-excerpt.json -- the SAME export
  built with the A-pose supplied as the reference (verify-...T003951Z)
* unity-reference-1-lord-z-365a8304.block.json -- the reference-1 block
  that folded both arms across the chest

No Unity run has produced `reference_muscle_readback` yet. The tests that
exercise a PRESENT readback say so and use values that are marked
SYNTHETIC; they prove the reader, not an avatar.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory.avatar import certify as certify_mod
from factory.avatar import humanoid_reference as hr
from factory.motion import gates as gates_mod
from factory.motion import rigpose_facts as rp

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "humanoid_reference"
FBX = "876c7ee71c31194eca30d72d36ac71db0bcddab5431426ac82f6023a9f19124a"
OTHER_FBX = "2" * 64
CANDIDATE = "365a8304" + "0" * 56
AVATAR = "lord-z-replay-r1"
REST = gates_mod.GATE_LIBRARY["rest_is_t_pose"]
TWIST = gates_mod.GATE_LIBRARY["twist_consumed_at_rest"]


def load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def computed_report():
    return load("unity-reference-2-lord-z-365a8304.report-excerpt.json")


def modelled_report():
    return load("unity-modelled-lord-z-365a8304.report-excerpt.json")


def manifest(mode):
    return {"manifest_version": "0.1.0", "avatar": {"id": AVATAR},
            "rig": {"animation_type": "Humanoid", "humanoid_reference": mode}}


def with_readback(report, *, twist=None, bit_exact=True, measured=True, drop=None):
    """A `reference_muscle_readback` block in the shape TPoseReference.cs
    writes. VALUES ARE SYNTHETIC: no Unity run has produced one yet."""
    report = copy.deepcopy(report)
    twist = dict(twist or {"Left Arm Twist In-Out": 0.031, "Right Arm Twist In-Out": -0.029,
                           "Left Forearm Twist In-Out": 0.044, "Right Forearm Twist In-Out": -0.052})
    muscles = dict(twist, **{"Left Arm Down-Up": 0.41, "Right Arm Down-Up": 0.41})
    if drop:
        del muscles[drop]
    report["humanoid_reference"][hr.READBACK_KEY] = {
        "at": "SYNTHETIC test block", "measured_by": "tests (synthetic)",
        "measured": measured, "reason": None if measured else "no valid humanoid Avatar",
        "muscles": muscles,
        "restore": {"transforms": 73, "rotations_posed": 12, "bit_exact": bit_exact,
                    "mismatched": [] if bit_exact else ["LeftUpperArm"]},
    }
    return report


def facts(report, **kw):
    return rp.facts_from_assemble_report(report, export_sha256=FBX, **kw)


# --------------------------------------------------------------------
# the fixtures are what they say they are
# --------------------------------------------------------------------

def test_the_real_reference_2_block_matches_and_the_bind_is_the_a_pose():
    report = computed_report()
    assert hr.check(report, manifest("computed_tpose"))["result"] == "MATCH"
    assert report["rig_pose"]["rest_upper_arm_worst_deg"] == 46.718
    assert hr.READBACK_KEY not in report["humanoid_reference"]     # predates the measurement
    assert hr.check(modelled_report(), manifest("modelled"))["result"] == "MATCH"


def test_the_reference_skeletons_arm_angles_are_measured_from_its_own_positions():
    per_bone = hr.reference_arms_from_horizontal(computed_report()["humanoid_reference"])
    assert set(per_bone) == set(rp.ARM_BONES)
    assert all(abs(v) < 0.05 for v in per_bone.values()), per_bone
    # and the same function on the MODELLED positions reproduces the bind
    # RigPose.cs measured (UpperArm -30.6, LowerArm -46.7): one instrument,
    # two poses, the difference being the subject
    block = copy.deepcopy(computed_report()["humanoid_reference"])
    block["solver"]["tpose_world_positions_m"] = block["solver"]["modelled_world_positions_m"]
    bind = hr.reference_arms_from_horizontal(block)
    table = computed_report()["rig_pose"]["rest_arm_from_horizontal_deg"]
    for bone in rp.ARM_BONES:
        assert bind[bone] == pytest.approx(table[bone], abs=0.01)


# --------------------------------------------------------------------
# POSITIVE: a valid A-pose bind plus a valid computed reference
# --------------------------------------------------------------------

def test_a_valid_a_pose_bind_with_a_verified_reference_passes_rest_is_t_pose():
    out = facts(computed_report(), manifest=manifest("computed_tpose"), avatar_id=AVATAR)
    arms = out["arms"]
    assert arms["rest_worst_from_horizontal_deg"] < 0.05
    assert REST.evaluate(out)["status"] == gates_mod.PASS
    # the A-pose is recorded, as ITSELF, and gated by nothing
    assert arms["bind_worst_from_horizontal_deg"] == 46.718
    assert arms["bind_twist_readback_fraction"] == 0.8296
    derived = out["provenance"]["rigpose"]["facts"]["rest_worst_from_horizontal_deg"]
    assert derived["subject"] == "supplied humanoid reference skeleton (computed_tpose)"
    assert derived["from"] == "humanoid_reference.solver.tpose_world_positions_m"
    assert derived["declaration_joined"] is True
    assert out["provenance"]["rigpose"]["facts"]["bind_worst_from_horizontal_deg"]["subject"].startswith(
        "imported bind")


@pytest.mark.record_not_live
def test_the_twist_at_the_reference_is_absent_until_unity_measures_it():
    """The report's only twist reading is the BIND read against the T-pose
    reference (0.8296): the A-pose's palm roll, a pose -- not range the
    reference spends. It is not substituted; the gate is UNMEASURED."""
    out = facts(computed_report(), manifest=manifest("computed_tpose"))
    assert "rest_twist_consumed_fraction" not in out["arms"]
    reason = out["provenance"]["rigpose"]["absent"]["rest_twist_consumed_fraction"]
    assert "reference_muscle_readback" in reason and "not substituted" in reason
    assert TWIST.evaluate(out)["status"] == gates_mod.UNMEASURED
    assert out["arms"]["bind_twist_readback_fraction"] == 0.8296            # still on record


def test_a_measured_reference_readback_is_the_twist_fact_not_the_bind():
    out = facts(with_readback(computed_report()), manifest=manifest("computed_tpose"))
    assert out["arms"]["rest_twist_consumed_fraction"] == 0.052            # SYNTHETIC readback
    assert out["arms"]["bind_twist_readback_fraction"] == 0.8296
    assert TWIST.evaluate(out)["status"] == gates_mod.PASS
    derived = out["provenance"]["rigpose"]["facts"]["rest_twist_consumed_fraction"]
    assert derived["from"] == "humanoid_reference.reference_muscle_readback.muscles"
    assert derived["restore_bit_exact"] is True


def test_the_twist_gate_does_not_demand_all_zero_muscles_at_a_t_pose():
    """Only the Twist muscles are the subject: Arm Down-Up at 0.41 on the
    reference is Unity's relaxed-pose origin, not twist spent."""
    out = facts(with_readback(computed_report()), manifest=manifest("computed_tpose"))
    assert TWIST.evaluate(out)["status"] == gates_mod.PASS


def test_a_reference_that_spends_its_twist_still_fails():
    """A readback past the limit at the reference FAILS -- the correction
    moves the subject, it waives nothing."""
    twist = {"Left Arm Twist In-Out": 0.02, "Right Arm Twist In-Out": 0.02,
             "Left Forearm Twist In-Out": 0.35, "Right Forearm Twist In-Out": 0.01}
    out = facts(with_readback(computed_report(), twist=twist), manifest=manifest("computed_tpose"))
    assert TWIST.evaluate(out)["status"] == gates_mod.FAIL


# --------------------------------------------------------------------
# NEGATIVE: the A-pose supplied AS the reference
# --------------------------------------------------------------------

def test_modelled_mode_still_gates_the_bind_and_fails_it():
    """The same export built with the A-pose as the reference: the bind IS
    the reference, so the bind is read, and it fails."""
    out = facts(modelled_report(), manifest=manifest("modelled"), avatar_id=AVATAR)
    assert out["arms"]["rest_worst_from_horizontal_deg"] == 46.718
    assert out["arms"]["rest_twist_consumed_fraction"] == 1.3612
    assert REST.evaluate(out)["status"] == gates_mod.FAIL
    assert TWIST.evaluate(out)["status"] == gates_mod.FAIL


@pytest.mark.record_not_live
def test_an_a_pose_labelled_as_a_computed_reference_is_not_a_t_pose():
    """A block that SAYS computed_tpose applied while the skeleton it
    recorded is the A-pose: the Python geometry refuses it, and neither
    the 0-degree claim nor the bind angle is filed."""
    report = computed_report()
    solver = report["humanoid_reference"]["solver"]
    solver["tpose_world_positions_m"] = copy.deepcopy(solver["modelled_world_positions_m"])
    out = facts(report, manifest=manifest("computed_tpose"))
    assert not (rp.GATED_FACTS[0] in out["arms"] or rp.GATED_FACTS[1] in out["arms"])
    reason = out["provenance"]["rigpose"]["absent"]["rest_worst_from_horizontal_deg"]
    assert "does not MATCH" in reason and "exceeds" in reason
    assert REST.evaluate(out)["status"] == gates_mod.UNMEASURED


@pytest.mark.record_not_live
def test_the_folded_reference_1_skeleton_reads_horizontal_and_is_still_refused():
    """reference-1 put each arm across the chest: HORIZONTAL, so its
    from-horizontal angle is ~0 and would have PASSED rest_is_t_pose. The
    fact is filed only on a MATCH, and this block does not match."""
    block = load("unity-reference-1-lord-z-365a8304.block.json")
    per_bone = hr.reference_arms_from_horizontal(block)
    assert max(abs(v) for v in per_bone.values()) < 0.05                   # the trap
    report = computed_report()
    report["humanoid_reference"] = block
    out = facts(report, manifest=manifest("computed_tpose"))
    assert "rest_worst_from_horizontal_deg" not in out["arms"]
    assert REST.evaluate(out)["status"] == gates_mod.UNMEASURED


# --------------------------------------------------------------------
# NEGATIVE: missing or mismatched reference evidence -> ABSENT
# --------------------------------------------------------------------

@pytest.mark.record_not_live
def test_no_reference_block_means_no_gated_fact_never_the_bind():
    report = computed_report()
    del report["humanoid_reference"]
    out = facts(report)
    assert set(out["arms"]) == set(rp.DIAGNOSTIC_FACTS)
    for fact in rp.GATED_FACTS:
        assert "does not record which skeleton" in out["provenance"]["rigpose"]["absent"][fact]
    assert REST.evaluate(out)["status"] == gates_mod.UNMEASURED
    assert TWIST.evaluate(out)["status"] == gates_mod.UNMEASURED


@pytest.mark.record_not_live
def test_a_computed_declaration_against_a_modelled_build_is_absent_not_the_bind():
    out = facts(modelled_report(), manifest=manifest("computed_tpose"))
    for fact in rp.GATED_FACTS:
        assert fact not in out["arms"]
        assert "built with 'modelled'" in out["provenance"]["rigpose"]["absent"][fact]
    assert out["arms"]["bind_worst_from_horizontal_deg"] == 46.718


@pytest.mark.record_not_live
def test_a_modelled_declaration_against_a_computed_build_is_absent():
    out = facts(computed_report(), manifest=manifest("modelled"))
    assert not set(rp.GATED_FACTS) & set(out["arms"])


@pytest.mark.record_not_live
def test_a_scene_that_moved_during_the_build_is_absent():
    report = computed_report()
    report["humanoid_reference"]["live_transforms_after_build"]["changed"] = True
    out = facts(report, manifest=manifest("computed_tpose"))
    assert not set(rp.GATED_FACTS) & set(out["arms"])


@pytest.mark.record_not_live
@pytest.mark.parametrize("mutation, needle", [
    (dict(bit_exact=False), "bit_exact is False"),
    (dict(bit_exact=None), "bit_exact is None"),
    (dict(measured=False), "measured is False"),
    (dict(drop="Right Forearm Twist In-Out"), "Right Forearm Twist In-Out"),
])
def test_an_unproved_reference_readback_is_absent(mutation, needle):
    out = facts(with_readback(computed_report(), **mutation), manifest=manifest("computed_tpose"))
    assert "rest_twist_consumed_fraction" not in out["arms"]
    assert needle in out["provenance"]["rigpose"]["absent"]["rest_twist_consumed_fraction"]
    assert TWIST.evaluate(out)["status"] == gates_mod.UNMEASURED


def test_without_a_manifest_the_report_is_joined_against_its_own_mode_and_says_so():
    out = facts(computed_report())
    join = out["provenance"]["rigpose"]["reference_join"]
    assert join["result"] == "MATCH" and join["declaration_joined"] is False
    assert out["provenance"]["rigpose"]["facts"]["rest_worst_from_horizontal_deg"][
        "declaration_joined"] is False


# --------------------------------------------------------------------
# NEGATIVE: stale candidate facts
# --------------------------------------------------------------------

@pytest.mark.record_not_live
def test_a_report_for_another_fbx_is_refused():
    with pytest.raises(rp.RigPoseRefused, match="not the export"):
        rp.facts_from_assemble_report(computed_report(), export_sha256=OTHER_FBX)


@pytest.mark.record_not_live
def test_a_report_for_another_avatar_is_refused():
    with pytest.raises(rp.RigPoseRefused, match="built for avatar 'lord-z-replay-r1'"):
        facts(computed_report(), avatar_id="kairo")


def _report_file(tmp_path, report):
    path = tmp_path / "unity-parity" / "assemble-report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


@pytest.mark.record_not_live
def test_an_earlier_bind_reading_is_withdrawn_when_the_reference_is_computed(tmp_path):
    """facts.json already holds the MODELLED filing's bind readings (46.718,
    1.3612) for this candidate. A computed-reference report replaces the
    rest fact with the reference's and cannot establish the twist fact --
    the old 1.3612 may not stand in for it."""
    repo = tmp_path / "repo"
    directory = certify_mod.candidate_evidence_dir(repo, AVATAR, CANDIDATE)
    directory.mkdir(parents=True)
    (directory / "facts.json").write_text(json.dumps({
        "arms": {"rest_worst_from_horizontal_deg": 46.718,
                 "rest_twist_consumed_fraction": 1.3612, "biacromial_mm": 547.46}}),
        encoding="utf-8")
    result = rp.write_facts(repo, avatar_id=AVATAR, candidate_sha256=CANDIDATE,
                            assemble_report=_report_file(tmp_path, computed_report()),
                            export_sha256=FBX, manifest=manifest("computed_tpose"))
    run_dir = Path(result["run_dir"])
    merged = json.loads((run_dir / "facts.json").read_text(encoding="utf-8"))
    assert merged["arms"]["rest_worst_from_horizontal_deg"] < 0.05
    assert "rest_twist_consumed_fraction" not in merged["arms"]
    assert merged["arms"]["biacromial_mm"] == 547.46                        # other facts untouched
    withdrawn = merged["provenance"]["rigpose"]["withdrawn"]
    assert withdrawn["rest_twist_consumed_fraction"]["value"] == 1.3612
    assert result["withdrawn"] == {"arms.rest_twist_consumed_fraction": 1.3612}
    # the legacy flat file still carries the withdrawn 1.3612; the run's
    # withdrawal wins when both are read (flat first, run last)
    loaded = certify_mod.load_facts(repo, AVATAR, [directory, run_dir])
    assert TWIST.evaluate(loaded)["status"] == gates_mod.UNMEASURED
    assert REST.evaluate(loaded)["status"] == gates_mod.PASS


def test_write_reads_the_manifest_from_a_path(tmp_path):
    repo = tmp_path / "repo"
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest("modelled")), encoding="utf-8")
    result = rp.write_facts(repo, avatar_id=AVATAR, candidate_sha256=CANDIDATE,
                            assemble_report=_report_file(tmp_path, computed_report()),
                            export_sha256=FBX, manifest=mpath)
    assert result["reference_join"] == "MISMATCH"
    assert not {"arms.rest_worst_from_horizontal_deg",
                "arms.rest_twist_consumed_fraction"} & set(result["facts"])


def test_cli_takes_the_manifest_and_exits_1_when_no_gated_fact_is_filed(tmp_path, capsys):
    repo = tmp_path / "repo"
    report = _report_file(tmp_path, computed_report())
    mpath = tmp_path / "m.json"
    mpath.write_text(json.dumps(manifest("modelled")), encoding="utf-8")
    argv = ["write", "--assemble-report", str(report), "--export-sha", FBX,
            "--candidate-sha", CANDIDATE, "--avatar", AVATAR, "--repo-root", str(repo),
            "--manifest", str(mpath)]
    assert rp.main(argv) == 1                    # bind diagnostics alone are not a filing
    printed = json.loads(capsys.readouterr().out)
    assert printed["result"] == "WRITTEN_NO_FACTS"
    assert "arms.bind_worst_from_horizontal_deg" in printed["facts"]
    mpath.write_text(json.dumps(manifest("computed_tpose")), encoding="utf-8")
    assert rp.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["result"] == "WRITTEN"
