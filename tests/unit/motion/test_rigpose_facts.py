"""`factory.motion.rigpose_facts`: Unity's rest-pose measurement, filed onto
the two EXISTING fact names the motion contract already reads.

The positive case uses the numbers Unity actually measured on the Replay
R1 candidate 16e0b1eb (verify-16e0b1eb-20260926T224517Z): a rig resting
46.718 degrees from horizontal with 1.3611 of the twist range spent. That
report predates the `humanoid_reference` block, so `real_report` gives it
the MODELLED block Unity wrote for 365a8304 on the same kind of build
(tests/fixtures/humanoid_reference/unity-modelled-lord-z-365a8304.report-
excerpt.json): in modelled mode the bind IS the supplied reference, which
is what makes the bind angle the gated fact here. The negative cases are
`record_not_live` members: reports that WOULD have read as a measurement,
asserted to yield no fact. The reference-vs-bind subject controls are in
test_rest_state_subjects.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.avatar import certify as certify_mod
from factory.motion import gates as gates_mod
from factory.motion import rigpose_facts as rp

FBX = "28414d673b353fa24b41fa91b41850067c30e13fb5fd95a9a6d8d57eea9e08d8"
OTHER_FBX = "1" * 64
CANDIDATE = "16e0b1eb7bee6fcc487d73fa6df78f227df6babe3b8caf00d1880539d7bb0217"
MODELLED_EXCERPT = (Path(__file__).resolve().parents[2] / "fixtures" / "humanoid_reference"
                    / "unity-modelled-lord-z-365a8304.report-excerpt.json")
GATED = {"rest_worst_from_horizontal_deg", "rest_twist_consumed_fraction"}
ALL_FOUR = GATED | {"bind_worst_from_horizontal_deg", "bind_twist_readback_fraction"}


def modelled_block():
    return json.loads(MODELLED_EXCERPT.read_text(encoding="utf-8"))["humanoid_reference"]


def real_report(**rig_pose_overrides):
    """The shape `unity/bridge/RigPose.cs` wrote on 2026-09-26."""
    rig_pose = {
        "checked": True,
        "rest_arm_from_horizontal_deg": {
            "LeftUpperArm": -30.574, "RightUpperArm": -30.731,
            "LeftLowerArm": -46.616, "RightLowerArm": -46.718},
        "rest_arm_muscles": {
            "Left Arm Down-Up": 0.3934, "Left Arm Front-Back": 0.3217,
            "Left Arm Twist In-Out": -0.7289, "Left Forearm Stretch": 0.7944,
            "Left Forearm Twist In-Out": 1.3611, "Left Hand Down-Up": 0.024,
            "Left Hand In-Out": 0.0419,
            "Right Arm Down-Up": 0.393, "Right Arm Front-Back": 0.3218,
            "Right Arm Twist In-Out": -0.7288, "Right Forearm Stretch": 0.8014,
            "Right Forearm Twist In-Out": 1.361, "Right Hand Down-Up": 0.0252,
            "Right Hand In-Out": 0.0434},
        "rest_arm_muscle_worst": 1.3611,
        "rest_upper_arm_worst_deg": 46.718,
        "rest_is_t_pose": False,
        "rest_twist_worst": 1.3611,
        "rest_twist_centred": False,
        "rest_arm_tolerance_deg": 5,
        "rest_twist_tolerance": 0.1,
        "neutral_upper_arm_worst_deg": 64.745,
    }
    rig_pose.update(rig_pose_overrides)
    return {
        "schema": "af-assemble-report/1",
        "generated_utc": "2026-09-26T22:45:17Z",
        "avatar_id": "lord-z-replay-r1",
        "unity": {"version": "2022.3.22f1"},
        "import": {"digests": {
            "Assets/AvatarFactory/lord-z-replay-r1/Source/lord-z-replay-r1.fbx": FBX,
            "Assets/AvatarFactory/lord-z-replay-r1/Source/beeruz_basecolor.png": "a" * 64}},
        "humanoid_reference": modelled_block(),
        "rig_pose": rig_pose,
    }


# --------------------------------------------------------------------
# the mapping
# --------------------------------------------------------------------

def test_the_two_existing_facts_are_produced_with_their_provenance():
    out = rp.facts_from_assemble_report(real_report(), export_sha256=FBX,
                                        report_sha256="b" * 64)
    assert out["arms"] == {"rest_worst_from_horizontal_deg": 46.718,
                           "rest_twist_consumed_fraction": 1.3611,
                           "bind_worst_from_horizontal_deg": 46.718,
                           "bind_twist_readback_fraction": 1.3611}
    prov = out["provenance"]["rigpose"]
    assert prov["reference_join"]["mode"] == "modelled"
    assert prov["reference_join"]["result"] == "MATCH"
    assert prov["source"] == "assemble-report.json#/rig_pose"
    assert prov["measured_by"] == "unity/bridge/RigPose.cs"
    assert prov["report_sha256"] == "b" * 64
    assert prov["imported_fbx_sha256"] == FBX
    assert prov["imported_fbx"] == ["Assets/AvatarFactory/lord-z-replay-r1/Source/lord-z-replay-r1.fbx"]
    assert prov["absent"] == {}
    # WHICH BONES: the C# summary says "upper" and covers the lower arms too
    rest = prov["facts"]["rest_worst_from_horizontal_deg"]
    assert rest["bones"] == ["LeftUpperArm", "RightUpperArm", "LeftLowerArm", "RightLowerArm"]
    assert rest["worst_bone"] == "RightLowerArm"
    assert rest["subject"].startswith("supplied humanoid reference skeleton = the imported bind")
    twist = prov["facts"]["rest_twist_consumed_fraction"]
    assert twist["worst_muscle"] == "Left Forearm Twist In-Out"
    assert set(twist["muscles"]) == set(rp.TWIST_MUSCLES)


def test_no_fact_name_outside_the_contracts_vocabulary_is_invented():
    """The gated facts are the library's own names; the bind diagnostics
    are named so that NO gate reads them -- the A-pose bind angle may never
    become a gate's input by a rename elsewhere."""
    out = rp.facts_from_assemble_report(real_report(), export_sha256=FBX)
    library_needs = {need for gate in gates_mod.GATE_LIBRARY.values() for need in gate.needs}
    assert set(out["arms"]) == ALL_FOUR
    for key in rp.GATED_FACTS:
        assert f"arms.{key}" in library_needs, key
    for key in rp.DIAGNOSTIC_FACTS:
        assert f"arms.{key}" not in library_needs, key


def test_the_existing_gates_read_the_facts_and_fail_on_the_real_numbers():
    """No gate is added: the two library gates that already exist read
    these facts and reach the verdict the Unity report implied."""
    out = rp.facts_from_assemble_report(real_report(), export_sha256=FBX)
    t_pose = gates_mod.GATE_LIBRARY["rest_is_t_pose"].evaluate(out)
    twist = gates_mod.GATE_LIBRARY["twist_consumed_at_rest"].evaluate(out)
    assert t_pose["status"] == gates_mod.FAIL and t_pose["measured"] == pytest.approx(46.718)
    assert twist["status"] == gates_mod.FAIL and twist["measured"] == pytest.approx(1.3611)


# --------------------------------------------------------------------
# record_not_live: reports that look measured and are not
# --------------------------------------------------------------------

@pytest.mark.record_not_live
def test_a_report_with_checked_false_yields_no_facts_and_says_why():
    report = real_report(checked=False, reason="no valid humanoid Avatar to measure")
    out = rp.facts_from_assemble_report(report, export_sha256=FBX)
    assert out["arms"] == {}
    absent = out["provenance"]["rigpose"]["absent"]
    assert set(absent) == ALL_FOUR
    assert "no valid humanoid Avatar" in absent["rest_worst_from_horizontal_deg"]
    # and the gates read UNMEASURED, not PASS and not FAIL
    for name in ("rest_is_t_pose", "twist_consumed_at_rest"):
        assert gates_mod.GATE_LIBRARY[name].evaluate(out)["status"] == gates_mod.UNMEASURED


@pytest.mark.record_not_live
def test_checked_must_be_literally_true():
    out = rp.facts_from_assemble_report(real_report(checked="true"), export_sha256=FBX)
    assert out["arms"] == {}


@pytest.mark.record_not_live
def test_a_report_for_another_export_is_refused():
    with pytest.raises(rp.RigPoseRefused, match="not the export"):
        rp.facts_from_assemble_report(real_report(), export_sha256=OTHER_FBX)


@pytest.mark.record_not_live
def test_a_report_with_no_imported_fbx_digest_is_refused():
    report = real_report()
    report["import"] = {"fbx_asset": "Assets/x.fbx"}
    with pytest.raises(rp.RigPoseRefused, match="no imported FBX digest"):
        rp.facts_from_assemble_report(report, export_sha256=FBX)


@pytest.mark.record_not_live
def test_a_missing_arm_bone_leaves_the_rest_fact_absent_never_zero():
    table = dict(real_report()["rig_pose"]["rest_arm_from_horizontal_deg"])
    del table["RightLowerArm"]
    # RigPose.cs substitutes 0 for a bone it did not measure when it forms
    # its summary; this reader does not accept that
    out = rp.facts_from_assemble_report(
        real_report(rest_arm_from_horizontal_deg=table, rest_upper_arm_worst_deg=46.616),
        export_sha256=FBX)
    assert "rest_worst_from_horizontal_deg" not in out["arms"]
    assert "RightLowerArm" in out["provenance"]["rigpose"]["absent"]["rest_worst_from_horizontal_deg"]
    # the other fact is independent and still filed
    assert out["arms"]["rest_twist_consumed_fraction"] == 1.3611


@pytest.mark.record_not_live
def test_a_summary_that_contradicts_its_own_table_files_neither_number():
    out = rp.facts_from_assemble_report(real_report(rest_upper_arm_worst_deg=30.731),
                                        export_sha256=FBX)
    assert "rest_worst_from_horizontal_deg" not in out["arms"]
    assert "disagrees" in out["provenance"]["rigpose"]["absent"]["rest_worst_from_horizontal_deg"]


@pytest.mark.record_not_live
def test_a_twist_summary_without_the_twist_muscles_behind_it_is_not_a_measurement():
    """The pre-2026-09-15 RigPose.cs shape: `rest_twist_worst` published
    while no wrist muscle had matched, so `rest_arm_muscles` carried no
    Forearm entry at all."""
    muscles = {k: v for k, v in real_report()["rig_pose"]["rest_arm_muscles"].items()
               if "Forearm" not in k and "Hand" not in k}
    out = rp.facts_from_assemble_report(
        real_report(rest_arm_muscles=muscles, rest_twist_worst=0.7289), export_sha256=FBX)
    assert "rest_twist_consumed_fraction" not in out["arms"]
    assert "Forearm Twist In-Out" in out["provenance"]["rigpose"]["absent"]["rest_twist_consumed_fraction"]
    assert out["arms"]["rest_worst_from_horizontal_deg"] == 46.718


@pytest.mark.record_not_live
def test_a_report_with_no_rig_pose_block_yields_no_facts():
    report = real_report()
    del report["rig_pose"]
    out = rp.facts_from_assemble_report(report, export_sha256=FBX)
    assert out["arms"] == {}
    assert "no rig_pose block" in out["provenance"]["rigpose"]["absent"]["rest_twist_consumed_fraction"]


# --------------------------------------------------------------------
# filing
# --------------------------------------------------------------------

def _write_report(tmp_path, report):
    p = tmp_path / "unity-parity" / "assemble-report.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(report), encoding="utf-8")
    return p


def test_write_files_facts_where_certify_motion_reads_a_candidate(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    report = _write_report(tmp_path, real_report())
    result = rp.write_facts(repo, avatar_id="lord-z-replay-r1", candidate_sha256=CANDIDATE,
                            assemble_report=report, export_sha256=FBX, lineage="lord-z-replay-r1")
    expected_dir = certify_mod.candidate_evidence_dir(repo, "lord-z-replay-r1", CANDIDATE)
    # Unity filings are fresh immutable RUNS under <evidence dir>/unity-filings
    # (2026-09-30), not a flat facts.json a rerun overwrites.
    run_dir = Path(result["run_dir"])
    assert result["written"] == (run_dir / "facts.json").as_posix()
    assert run_dir.parent.parent == (expected_dir / "unity-filings").resolve()
    assert not (expected_dir / "facts.json").exists()
    assert expected_dir.relative_to(repo).as_posix().startswith("builds/_avatar/lord-z-replay-r1/motion/")
    assert result["facts"] == {"arms.rest_worst_from_horizontal_deg": 46.718,
                               "arms.rest_twist_consumed_fraction": 1.3611,
                               "arms.bind_worst_from_horizontal_deg": 46.718,
                               "arms.bind_twist_readback_fraction": 1.3611}
    assert result["reference_join"] == "MATCH" and result["withdrawn"] == {}
    assert result["report_sha256"] == rp.sha256_file(report)
    # and `load_facts` -- the reader certify_motion uses -- sees exactly that
    facts = certify_mod.load_facts(repo, "lord-z-replay-r1", run_dir)
    assert facts["arms"]["rest_worst_from_horizontal_deg"] == 46.718
    prov = facts["provenance"]["rigpose"]
    assert prov["candidate_sha256"] == CANDIDATE and prov["generation"] == CANDIDATE[:12]
    assert prov["lineage"] == "lord-z-replay-r1"
    assert prov["report_path"].endswith("unity-parity/assemble-report.json")


def test_write_merges_into_an_existing_facts_json_without_dropping_sections(tmp_path):
    repo = tmp_path / "repo"
    directory = certify_mod.candidate_evidence_dir(repo, "lord-z-replay-r1", CANDIDATE)
    directory.mkdir(parents=True)
    (directory / "facts.json").write_text(json.dumps({
        "hands": {"stray_weight_vertices": 0},
        "arms": {"biacromial_mm": 513.6, "rest_worst_from_horizontal_deg": 0.1},
        "identity": {"avatar_id": "lord-z", "ok": True}}), encoding="utf-8")
    report = _write_report(tmp_path, real_report())
    result = rp.write_facts(repo, avatar_id="lord-z-replay-r1", candidate_sha256=CANDIDATE,
                            assemble_report=report, export_sha256=FBX)
    assert result["merged_into_existing"] is True
    merged = json.loads((Path(result["run_dir"]) / "facts.json").read_text(encoding="utf-8"))
    assert merged["hands"] == {"stray_weight_vertices": 0}
    assert merged["identity"] == {"avatar_id": "lord-z", "ok": True}
    assert merged["arms"]["biacromial_mm"] == 513.6
    assert merged["arms"]["rest_worst_from_horizontal_deg"] == 46.718   # replaced, with provenance
    assert merged["provenance"]["rigpose"]["report_sha256"] == rp.sha256_file(report)


@pytest.mark.record_not_live
def test_write_does_not_erase_an_earlier_instruments_fact_when_this_one_is_absent(tmp_path):
    repo = tmp_path / "repo"
    directory = certify_mod.candidate_evidence_dir(repo, "lord-z-replay-r1", CANDIDATE)
    directory.mkdir(parents=True)
    (directory / "facts.json").write_text(json.dumps({"arms": {"rest_twist_consumed_fraction": 0.02}}))
    report = _write_report(tmp_path, real_report(checked=False, reason="x"))
    result = rp.write_facts(repo, avatar_id="lord-z-replay-r1", candidate_sha256=CANDIDATE,
                            assemble_report=report, export_sha256=FBX)
    merged = json.loads((Path(result["run_dir"]) / "facts.json").read_text(encoding="utf-8"))
    assert merged["arms"] == {"rest_twist_consumed_fraction": 0.02}
    assert set(merged["provenance"]["rigpose"]["absent"]) == ALL_FOUR
    # a MODELLED report withdraws nothing: the earlier instrument measured
    # the same subject (the bind is the reference); see
    # test_rest_state_subjects.py for the computed case, which does
    assert merged["provenance"]["rigpose"]["withdrawn"] == {}


@pytest.mark.record_not_live
def test_write_refuses_another_exports_report_and_writes_nothing(tmp_path):
    repo = tmp_path / "repo"
    report = _write_report(tmp_path, real_report())
    with pytest.raises(rp.RigPoseRefused):
        rp.write_facts(repo, avatar_id="lord-z-replay-r1", candidate_sha256=CANDIDATE,
                       assemble_report=report, export_sha256=OTHER_FBX)
    assert not (repo / "builds").exists()


def test_write_refuses_a_short_candidate_sha(tmp_path):
    report = _write_report(tmp_path, real_report())
    with pytest.raises(rp.RigPoseRefused, match="full sha256"):
        rp.write_facts(tmp_path / "repo", avatar_id="lord-z-replay-r1", candidate_sha256=CANDIDATE[:12],
                       assemble_report=report, export_sha256=FBX)


def test_cli_exit_codes_are_the_verdict(tmp_path, capsys):
    repo = tmp_path / "repo"
    repo.mkdir()
    report = _write_report(tmp_path, real_report())
    argv = ["write", "--assemble-report", str(report), "--export-sha", FBX,
            "--candidate-sha", CANDIDATE, "--avatar", "lord-z-replay-r1",
            "--lineage", "lord-z-replay-r1", "--repo-root", str(repo)]
    assert rp.main(argv) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["result"] == "WRITTEN" and printed["facts"]["arms.rest_twist_consumed_fraction"] == 1.3611
    # another export: refused, exit 2, nothing more written
    assert rp.main(argv[:3] + ["--export-sha", OTHER_FBX] + argv[5:]) == 2
    assert json.loads(capsys.readouterr().out)["result"] == "REFUSED"
    # nothing measurable: written (the absence is recorded) but exit 1
    unchecked = _write_report(tmp_path / "b", real_report(checked=False))
    assert rp.main(["write", "--assemble-report", str(unchecked)] + argv[3:]) == 1
    assert json.loads(capsys.readouterr().out)["result"] == "WRITTEN_NO_FACTS"
