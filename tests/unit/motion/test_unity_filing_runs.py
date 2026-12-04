"""Unity evidence filing is versioned (Gary, 2026-09-30).

The Unity sweep (`unity_humanoid_sweep.json`) and the Unity rest facts
(`facts.json` from `factory.motion.rigpose_facts`) used to be written FLAT
and overwritten by every rerun, so a certificate issued from one run could
silently come to describe another. Each fixture below is a way that would
have gone unnoticed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from factory.avatar import certify as certify_mod  # noqa: E402
from factory.avatar import cli as cli_mod  # noqa: E402
from factory.avatar import ledger as ledger_mod  # noqa: E402
from factory.motion import rigpose_facts as rp  # noqa: E402
from factory.motion import runs as runs_mod  # noqa: E402

LINEAGE = "unity-lineage"
CAND = "c" * 64
OTHER = "d" * 64
FBX = "f" * 64
REP = "e" * 64
GEN = ledger_mod.generation_id(CAND)
MANIFEST = {"avatar": {"id": LINEAGE}}


def _sweep(generation=GEN, value=1.0, sha=CAND):
    return {"sweep": "unity.humanoid_sweep", "generation": generation,
            "report_sha256": "r" * 64, "samples": [], "sample_count": 0,
            "facts": {"unity": {"filed_under_sha256": sha, "probe": value}}}


def _facts(sha=CAND):
    return {"provenance": {"rigpose": {"candidate_sha256": sha,
                                       "avatar_id": LINEAGE}},
            "arms": {"rest_worst_from_horizontal_deg": 0.1}}


@pytest.fixture
def named(tmp_path):
    return certify_mod.candidate_evidence_dir(tmp_path, LINEAGE, CAND)


def _file(base, tmp_path, files, sha=CAND, run_id=None):
    return runs_mod.file_unity_run(
        base, tmp_path, files, candidate_sha256=sha, imported_fbx_sha256=FBX,
        assemble_report_sha256=REP, avatar_id=LINEAGE, artifact="master",
        run_id=run_id)


def _tree(run_dir):
    return {p.relative_to(run_dir).as_posix(): p.read_bytes()
            for p in sorted(Path(run_dir).rglob("*")) if p.is_file()}


def _sources(tmp_path, sha=CAND):
    return certify_mod.evidence_sources(tmp_path, MANIFEST, sha)


# ----------------------------------------------------------- filing

def test_a_filing_is_a_hashed_run_bound_to_candidate_fbx_and_report(tmp_path, named):
    filed = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep()}, run_id="A")
    manifest = json.loads((filed["run_dir"] / runs_mod.MANIFEST_NAME)
                          .read_text(encoding="utf-8"))
    assert manifest["blend_sha256"] == CAND
    binding = manifest["extra"]["unity_filing"]
    assert (binding["candidate_sha256"], binding["imported_fbx_sha256"],
            binding["assemble_report_sha256"]) == (CAND, FBX, REP)
    assert runs_mod.verify_run(filed["run_dir"], filed["manifest_sha256"]) == []
    assert runs_mod.unity_binding_problems(filed["run_dir"], CAND) == []
    assert not list(named.glob("*.json"))           # nothing flat


def test_a_rerun_leaves_the_earlier_run_byte_identical_and_moves_the_pointer(tmp_path, named):
    a = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep(value=1.0)}, run_id="A")
    snap = _tree(a["run_dir"])
    b = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep(value=2.0)}, run_id="B")
    assert _tree(a["run_dir"]) == snap
    assert runs_mod.verify_run(a["run_dir"], a["manifest_sha256"]) == []
    ub = runs_mod.unity_base(named)
    assert json.loads((ub / runs_mod.POINTER_NAME).read_text())["run_id"] == "B"
    assert [r["run_id"] for r in runs_mod.history(ub)] == ["A", "B"]
    with pytest.raises(SystemExit, match="already exists"):
        _file(named, tmp_path, {"x.json": {}}, run_id="A")


def test_sweep_and_facts_filings_carry_each_other_forward(tmp_path, named):
    a = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep()}, run_id="A")
    b = _file(named, tmp_path, {"facts.json": _facts()}, run_id="B")
    assert b["filing"]["carried_from"] == "A"
    assert set(_tree(b["run_dir"])) == {"unity_humanoid_sweep.json", "facts.json",
                                        runs_mod.MANIFEST_NAME}
    assert "facts.json" not in _tree(a["run_dir"])


def test_a_first_filing_is_seeded_from_legacy_flat_files_and_says_so(tmp_path, named):
    named.mkdir(parents=True)
    (named / "facts.json").write_text(json.dumps(_facts()), encoding="utf-8")
    filed = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep()}, run_id="A")
    assert filed["filing"]["seeded_from_legacy_flat"] == ["facts.json"]
    assert (named / "facts.json").is_file()         # legacy file untouched


@pytest.mark.parametrize("kwargs", [
    {"candidate_sha256": CAND[:12]},
    {"imported_fbx_sha256": None},
    {"assemble_report_sha256": None},               # and no probe report either
])
def test_a_filing_not_bound_to_full_hashes_is_refused_and_writes_nothing(tmp_path, named, kwargs):
    args = dict(candidate_sha256=CAND, imported_fbx_sha256=FBX,
                assemble_report_sha256=REP, probe_report_sha256=None,
                avatar_id=LINEAGE, artifact="master")
    args.update(kwargs)
    with pytest.raises(runs_mod.RunRefused):
        runs_mod.file_unity_run(named, tmp_path, {"facts.json": {}}, **args)
    assert not runs_mod.unity_base(named).exists()


def test_write_facts_files_a_run_and_a_second_write_does_not_alter_the_first(tmp_path):
    report = tmp_path / "assemble-report.json"
    report.write_text(json.dumps({
        "import": {"digests": {"x.fbx": FBX}},
        "rig_pose": {"checked": True,
                     "rest_arm_from_horizontal_deg": {"LeftUpperArm": 1.0, "RightUpperArm": -2.0,
                                                      "LeftLowerArm": 3.0, "RightLowerArm": -4.5},
                     "rest_upper_arm_worst_deg": 4.5,
                     "rest_arm_muscles": {"Left Arm Twist In-Out": 0.1, "Right Arm Twist In-Out": -0.2,
                                          "Left Forearm Twist In-Out": 0.3, "Right Forearm Twist In-Out": 0.05},
                     "rest_twist_worst": 0.3}}), encoding="utf-8")
    kw = dict(avatar_id=LINEAGE, candidate_sha256=CAND, assemble_report=report,
              export_sha256=FBX, lineage=LINEAGE)
    one = rp.write_facts(tmp_path, **kw)
    snap = _tree(one["run_dir"])
    two = rp.write_facts(tmp_path, **kw)
    assert one["run_id"] != two["run_id"] and _tree(one["run_dir"]) == snap
    assert two["carried_from"] == one["run_id"] and two["merged_into_existing"] is True
    binding = json.loads((Path(two["run_dir"]) / runs_mod.MANIFEST_NAME)
                         .read_text(encoding="utf-8"))["extra"]["unity_filing"]
    assert binding["assemble_report_sha256"] == rp.sha256_file(report)
    assert binding["imported_fbx_sha256"] == FBX


# ------------------------------------------- the CLI's sweep filing

def _probe_record(tmp_path):
    report = tmp_path / "probe-report.json"
    report.write_text(json.dumps({"schema": "x", "result": "PASS"}), encoding="utf-8")
    return {"report": json.loads(report.read_text()), "evidence": {"report": str(report)}}, report


def test_the_cli_files_the_unity_sweep_as_a_bound_run_never_flat(tmp_path, monkeypatch):
    blend = tmp_path / "builds" / "cand.blend"
    blend.parent.mkdir(parents=True)
    blend.write_bytes(b"CANDIDATE")
    fbx = tmp_path / "builds" / "x.fbx"
    fbx.write_bytes(b"FBX")
    manifest = {"avatar": {"id": LINEAGE, "blend_source": "builds/cand.blend"},
                "source_assets": {"fbx": "builds/x.fbx"}}
    record, report = _probe_record(tmp_path)
    from factory.motion import unity_parity as unity_mod
    monkeypatch.setattr(unity_mod, "humanoid_sweep_samples", lambda r: [])
    monkeypatch.setattr(unity_mod, "humanoid_sweep_facts", lambda r: {})
    args = type("A", (), {"platform": "pc"})()
    cli_mod._record_unity_sweep(tmp_path, manifest, args, record)
    filing = cli_mod.sweep_filing(tmp_path, manifest)
    base = filing["candidate_dir"]
    assert not list(base.glob("*.json"))
    found = runs_mod.resolve(runs_mod.unity_base(base))
    assert found["kind"] == runs_mod.VERSIONED and not found["problems"]
    binding = runs_mod.unity_binding(json.loads(
        (found["run_dir"] / runs_mod.MANIFEST_NAME).read_text(encoding="utf-8")))
    assert binding["candidate_sha256"] == filing["candidate_sha256"]
    assert binding["imported_fbx_sha256"] == runs_mod.sha256_file(fbx)
    assert binding["probe_report_sha256"] == runs_mod.sha256_file(report)
    sweep = json.loads((found["run_dir"] / "unity_humanoid_sweep.json").read_text())
    assert sweep["facts"]["unity"]["probe_report_sha256"] == binding["probe_report_sha256"]


def test_the_cli_refuses_to_file_a_sweep_it_cannot_bind_to_an_fbx(tmp_path, capsys, monkeypatch):
    blend = tmp_path / "cand.blend"
    blend.write_bytes(b"CANDIDATE")
    manifest = {"avatar": {"id": LINEAGE, "blend_source": "cand.blend"}}   # no FBX
    record, _ = _probe_record(tmp_path)
    from factory.motion import unity_parity as unity_mod
    monkeypatch.setattr(unity_mod, "humanoid_sweep_samples", lambda r: [])
    monkeypatch.setattr(unity_mod, "humanoid_sweep_facts", lambda r: {})
    cli_mod._record_unity_sweep(tmp_path, manifest,
                                type("A", (), {"platform": "pc"})(), record)
    assert "UNITY_SWEEP_NOT_FILED" in capsys.readouterr().err
    assert not (tmp_path / "builds").exists()


# ------------------------------------- the certificate reads and names

def test_certify_reads_and_names_the_current_unity_run(tmp_path, named):
    _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep(), "facts.json": _facts()},
          run_id="A")
    found = _sources(tmp_path)
    assert found["rejected"] == []
    rows = [r for r in found["runs"]["runs"] if r.get("filing") == "unity"]
    assert len(rows) == 1 and rows[0]["run_id"] == "A"
    assert rows[0]["imported_fbx_sha256"] == FBX
    assert found["runs"]["all_versioned"] is True and found["runs"]["legacy_unversioned"] == []
    facts = certify_mod.load_facts(tmp_path, LINEAGE, found["dirs"])
    assert facts["arms"]["rest_worst_from_horizontal_deg"] == 0.1


def test_a_legacy_flat_unity_filing_is_still_read_and_flagged(tmp_path, named):
    named.mkdir(parents=True)
    (named / "unity_humanoid_sweep.json").write_text(json.dumps(_sweep()), encoding="utf-8")
    found = _sources(tmp_path)
    assert found["dirs"] == [named] and found["runs"]["all_versioned"] is False
    assert found["runs"]["legacy_unversioned"] == [named.as_posix()]


def test_a_certificate_issued_from_run_a_still_names_a_after_b_exists(tmp_path, named):
    a = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep(value=1.0)}, run_id="A")
    issued = _sources(tmp_path)["runs"]["runs"]
    b = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep(value=2.0)}, run_id="B")
    assert [r["run_id"] for r in issued] == ["A"]              # what the certificate recorded
    now = _sources(tmp_path)["runs"]["runs"]
    assert [r["run_id"] for r in now] == ["B"]
    # A is still intact and still matches the manifest hash the certificate named
    assert runs_mod.verify_run(a["run_dir"], issued[0]["manifest_sha256"]) == []
    assert issued[0]["manifest_sha256"] != b["manifest_sha256"]


# ----------------------------------------------------------- negatives

def test_a_run_filed_for_a_foreign_candidate_is_rejected(tmp_path, named):
    # the run sits in this candidate's directory but binds ANOTHER sha256
    _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep(sha=OTHER),
                            "facts.json": _facts(OTHER)}, sha=OTHER, run_id="A")
    found = _sources(tmp_path)
    assert found["dirs"] == []
    assert "does not bind the candidate" in found["rejected"][0]["why"]


def test_a_file_edited_after_the_manifest_is_rejected_not_read(tmp_path, named):
    filed = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep(value=1.0)}, run_id="A")
    (filed["run_dir"] / "unity_humanoid_sweep.json").write_text(
        json.dumps(_sweep(value=99.0)), encoding="utf-8")
    found = _sources(tmp_path)
    assert found["dirs"] == []
    assert "failed verification" in found["rejected"][0]["why"]
    assert "changed after the run was closed" in found["rejected"][0]["why"]


def test_a_mispointed_pointer_is_rejected(tmp_path, named):
    _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep()}, run_id="A")
    b = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep(value=2.0)}, run_id="B")
    pointer_path = runs_mod.unity_base(named) / runs_mod.POINTER_NAME
    pointer = json.loads(pointer_path.read_text())
    pointer["run_id"] = "A"                      # names A, keeps B's manifest hash
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    found = _sources(tmp_path)
    assert found["dirs"] == [] and "failed verification" in found["rejected"][0]["why"]
    pointer["run_id"] = "ghost"
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    assert "absent" in _sources(tmp_path)["rejected"][0]["why"]
    assert b["run_id"] == "B"


def test_a_tampered_previous_run_is_not_carried_forward(tmp_path, named):
    a = _file(named, tmp_path, {"facts.json": _facts()}, run_id="A")
    (a["run_dir"] / "facts.json").write_text(json.dumps({"arms": {"x": 1}}), encoding="utf-8")
    b = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep()}, run_id="B")
    assert b["filing"]["carried"] == [] and "failed verification" in b["filing"]["not_carried"]


def test_a_filing_for_another_candidate_does_not_carry_the_previous_candidates_files(tmp_path, named):
    _file(named, tmp_path, {"facts.json": _facts()}, run_id="A")
    b = _file(named, tmp_path, {"unity_humanoid_sweep.json": _sweep(sha=OTHER)},
              sha=OTHER, run_id="B")
    assert b["filing"]["carried"] == []
    assert b["filing"]["not_carried"] == "previous run binds another candidate"


def test_a_withdrawn_fact_stays_withdrawn_over_an_older_flat_file(tmp_path, named):
    named.mkdir(parents=True)
    (named / "facts.json").write_text(json.dumps(
        {"provenance": {"rigpose": {"candidate_sha256": CAND, "avatar_id": LINEAGE}},
         "arms": {"rest_twist_consumed_fraction": 1.36}}), encoding="utf-8")
    facts = _facts()
    facts["provenance"]["rigpose"]["withdrawn"] = {"rest_twist_consumed_fraction": {"value": 1.36}}
    _file(named, tmp_path, {"facts.json": facts}, run_id="A")
    found = _sources(tmp_path)
    loaded = certify_mod.load_facts(tmp_path, LINEAGE, found["dirs"])
    assert "rest_twist_consumed_fraction" not in loaded["arms"]


# ------------------------------- the FBX must be THIS candidate's export

def _export_fixture(tmp_path, monkeypatch, *, recorded_source, recorded_fbx=None):
    blend = tmp_path / "builds" / "cand.blend"
    blend.parent.mkdir(parents=True)
    blend.write_bytes(b"CANDIDATE")
    fbx = tmp_path / "builds" / "x.fbx"
    fbx.write_bytes(b"FBX")
    (tmp_path / "builds" / "u0_export.json").write_text(json.dumps({
        "source_sha256": recorded_source,
        "export": {"sha256": recorded_fbx or runs_mod.sha256_file(fbx)}}),
        encoding="utf-8")
    manifest = {"avatar": {"id": LINEAGE, "blend_source": "builds/cand.blend"},
                "source_assets": {"fbx": "builds/x.fbx"},
                "provenance": {"export_record": "builds/u0_export.json",
                               "export_source_sha_pointer": "/source_sha256"}}
    from factory.motion import unity_parity as unity_mod
    monkeypatch.setattr(unity_mod, "humanoid_sweep_samples", lambda r: [])
    monkeypatch.setattr(unity_mod, "humanoid_sweep_facts", lambda r: {})
    return manifest, runs_mod.sha256_file(blend)


def test_a_stale_fbx_whose_export_names_another_blend_is_not_filed(tmp_path, capsys, monkeypatch):
    manifest, _ = _export_fixture(tmp_path, monkeypatch, recorded_source=OTHER)
    record, _ = _probe_record(tmp_path)
    cli_mod._record_unity_sweep(tmp_path, manifest, type("A", (), {"platform": "pc"})(), record)
    err = capsys.readouterr().err
    assert "UNITY_SWEEP_NOT_FILED" in err and "not the candidate" in err
    assert not list((tmp_path / "builds").rglob("unity-filings"))


def test_an_fbx_that_differs_from_its_export_record_is_not_filed(tmp_path, capsys, monkeypatch):
    manifest, sha = _export_fixture(tmp_path, monkeypatch, recorded_source="0" * 64,
                                    recorded_fbx=OTHER)
    manifest["provenance"]["export_source_sha_pointer"] = None   # only the FBX is in question
    record, _ = _probe_record(tmp_path)
    cli_mod._record_unity_sweep(tmp_path, manifest, type("A", (), {"platform": "pc"})(), record)
    assert "describes" in capsys.readouterr().err


def test_a_matching_export_record_is_filed_and_says_it_was_verified(tmp_path, monkeypatch):
    manifest, sha = _export_fixture(tmp_path, monkeypatch, recorded_source="")
    (tmp_path / "builds" / "u0_export.json").write_text(json.dumps({
        "source_sha256": sha,
        "export": {"sha256": runs_mod.sha256_file(tmp_path / "builds" / "x.fbx")}}),
        encoding="utf-8")
    record, _ = _probe_record(tmp_path)
    cli_mod._record_unity_sweep(tmp_path, manifest, type("A", (), {"platform": "pc"})(), record)
    base = cli_mod.sweep_filing(tmp_path, manifest)["candidate_dir"]
    run_dir = runs_mod.resolve(runs_mod.unity_base(base))["run_dir"]
    sweep = json.loads((run_dir / "unity_humanoid_sweep.json").read_text(encoding="utf-8"))
    assert sweep["facts"]["unity"]["export_record_verified"] is True
