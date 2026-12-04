"""The Unity sweep is filed under sha256(avatar.blend_source) -- so
`blend_source` has to be the candidate under test, and the verify chain
has to re-point it.

Found 2026-09-27. `tools/af/lord_z_replay_verify.py` step 4 re-pointed
`source_assets.fbx`, `source_assets.textures` and `provenance` at each
run's export and never `avatar.blend_source`, which stayed on the first
prepared candidate (`verify-997bc803/prepared3/candidate.blend`,
db4d9fe4). `factory.avatar.cli._record_unity_sweep` filed every later
candidate's Unity humanoid sweep under that stale hash, while
`factory.motion.rigpose_facts` filed the same candidate's rest-pose facts
under its own -- two evidence directories for one candidate, and
`certify-motion --candidate` reading only one of them.

The negative fixtures below are the record_not_live members
(`manifest_blend_source_read_as_the_candidate`): a manifest whose
`blend_source` names a stale file, asserted to no longer route a new
candidate's evidence to the stale sha once the verify's re-point has run,
and asserted to land the sweep and the facts in ONE directory.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from factory.avatar import certify as certify_mod
from factory.avatar import cli as cli_mod
from factory.avatar import ledger as ledger_mod
from factory.motion import rigpose_facts as rp
from tools.af import lord_z_replay_verify as V

REPO = Path(__file__).resolve().parents[3]
LINEAGE = "lord-z-replay-r1"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _manifest(blend_source):
    return {"avatar": {"id": LINEAGE, "name": "Lord Z Replay R1", "blend_source": blend_source},
            "source_assets": {"fbx": "builds/_work/x/old.fbx", "textures": [], "fbx_as": "x.fbx"},
            "provenance": {"export_record": "builds/_work/x/u0_export.json"}}


def _write(repo, rel, data: bytes) -> Path:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


# --------------------------------------------------------------------
# the filing helper, on a manifest fixture
# --------------------------------------------------------------------

def test_a_candidate_blend_source_files_under_its_own_sha(tmp_path):
    repo = tmp_path / "repo"
    blend = _write(repo, "builds/_work/lz/prepared/candidate.blend", b"CANDIDATE-A")
    filing = cli_mod.sweep_filing(repo, _manifest("builds/_work/lz/prepared/candidate.blend"))
    assert filing["filed_as"] == "candidate"
    assert filing["candidate_sha256"] == _sha(blend)
    assert filing["candidate_dir"] == certify_mod.candidate_evidence_dir(repo, LINEAGE, _sha(blend))
    assert filing["generation"] == ledger_mod.generation_id(_sha(blend))
    assert filing["blend_source"] == "builds/_work/lz/prepared/candidate.blend"


def test_a_blend_source_that_is_the_promoted_master_files_under_the_master(tmp_path):
    repo = tmp_path / "repo"
    blend = _write(repo, "builds/_work/lz/master.blend", b"THE-MASTER")
    filing = cli_mod.sweep_filing(repo, _manifest("builds/_work/lz/master.blend"), _sha(blend))
    assert filing["filed_as"] == "master"
    assert filing["candidate_dir"] is None and filing["candidate_sha256"] is None


def test_no_blend_source_files_under_the_master(tmp_path):
    manifest = _manifest(None)
    del manifest["avatar"]["blend_source"]
    filing = cli_mod.sweep_filing(tmp_path, manifest)
    assert filing["filed_as"] == "master" and filing["candidate_dir"] is None


# --------------------------------------------------------------------
# the verify's re-point, and the record it corrects
# --------------------------------------------------------------------

def _export(repo, run: str, prepared: bytes):
    """One run's prepared candidate and export, laid out as the chain
    lays them out under builds/_work/<lineage>/."""
    cand = _write(repo, f"builds/_work/{LINEAGE}/verify-{run}/prepared/candidate.blend", prepared)
    export_dir = repo / "builds" / "_work" / LINEAGE / f"export-{run}"
    fbx = _write(repo, f"builds/_work/{LINEAGE}/export-{run}/lord-beeruz-0.5.0-unity.fbx", b"FBX-" + prepared)
    _write(repo, f"builds/_work/{LINEAGE}/export-{run}/lord-beeruz-0.5.0-unity.fbm/beeruz_basecolor.png", b"png")
    _write(repo, f"builds/_work/{LINEAGE}/export-{run}/u0_export.json", json.dumps(
        {"source_sha256": _sha(cand), "source_blend": str(cand), "export": {"sha256": _sha(fbx)}}).encode())
    return cand, fbx, export_dir


@pytest.mark.record_not_live
def test_manifest_blend_source_read_as_the_candidate__a_repointed_manifest_files_under_this_run(tmp_path):
    """THE NEGATIVE FIXTURE. The manifest's blend_source names the FIRST
    run's prepared candidate; a SECOND run exports a different candidate.
    Before, step 4 left blend_source alone and the second run's sweep was
    filed under the first run's sha. After `repoint_manifest`, the filing
    helper routes to this run's candidate and the FBX, export record and
    blend_source all name the same run."""
    repo = tmp_path / "repo"
    stale, _, _ = _export(repo, "997bc803", b"FIRST-PREPARED-CANDIDATE")
    current, fbx, export_dir = _export(repo, "e98e90a6", b"SECOND-PREPARED-CANDIDATE")
    manifest = _manifest(f"builds/_work/{LINEAGE}/verify-997bc803/prepared/candidate.blend")

    # the record, as the chain left it before the fix
    before = cli_mod.sweep_filing(repo, manifest)
    assert before["candidate_sha256"] == _sha(stale)

    V.repoint_manifest(manifest, prepared=current, fbx=fbx, export_dir=export_dir, repo_root=repo)

    after = cli_mod.sweep_filing(repo, manifest)
    assert after["candidate_sha256"] == _sha(current)
    assert after["candidate_sha256"] != _sha(stale)
    assert after["candidate_dir"] == certify_mod.candidate_evidence_dir(repo, LINEAGE, _sha(current))
    assert manifest["avatar"]["blend_source"] == f"builds/_work/{LINEAGE}/verify-e98e90a6/prepared/candidate.blend"
    assert manifest["source_assets"]["fbx"] == f"builds/_work/{LINEAGE}/export-e98e90a6/lord-beeruz-0.5.0-unity.fbx"
    assert manifest["provenance"]["export_record"] == f"builds/_work/{LINEAGE}/export-e98e90a6/u0_export.json"
    # and the export record the manifest now cites binds the SAME blend
    record = json.loads((repo / manifest["provenance"]["export_record"]).read_text(encoding="utf-8"))
    assert record["source_sha256"] == after["candidate_sha256"]


@pytest.mark.record_not_live
def test_manifest_blend_source_read_as_the_candidate__sweep_and_facts_share_one_directory(tmp_path):
    """The sweep (keyed by blend_source) and the rest-pose facts (keyed by
    `--candidate-sha`) for one candidate land in ONE directory when both
    are keyed by the prepared candidate the export was bound to."""
    repo = tmp_path / "repo"
    _export(repo, "997bc803", b"FIRST-PREPARED-CANDIDATE")
    current, fbx, export_dir = _export(repo, "e98e90a6", b"SECOND-PREPARED-CANDIDATE")
    manifest = _manifest(f"builds/_work/{LINEAGE}/verify-997bc803/prepared/candidate.blend")
    V.repoint_manifest(manifest, prepared=current, fbx=fbx, export_dir=export_dir, repo_root=repo)
    filing = cli_mod.sweep_filing(repo, manifest)

    evidence = V.evidence_candidate(certified=repo / "certified.blend", prepared=current)
    assert evidence == current
    report = tmp_path / "assemble-report.json"
    report.write_text(json.dumps({
        "import": {"digests": {"lord-z-replay-r1.fbx": _sha(fbx)}},
        "rig_pose": {"checked": True,
                     "rest_arm_from_horizontal_deg": {"LeftUpperArm": 1.0, "RightUpperArm": -2.0,
                                                      "LeftLowerArm": 3.0, "RightLowerArm": -4.5},
                     "rest_upper_arm_worst_deg": 4.5,
                     "rest_arm_muscles": {"Left Arm Twist In-Out": 0.1, "Right Arm Twist In-Out": -0.2,
                                          "Left Forearm Twist In-Out": 0.3, "Right Forearm Twist In-Out": 0.05},
                     "rest_twist_worst": 0.3}}), encoding="utf-8")
    written = rp.write_facts(repo, avatar_id=LINEAGE, candidate_sha256=_sha(evidence),
                             assemble_report=report, export_sha256=_sha(fbx), lineage=LINEAGE)
    assert Path(written["evidence_dir"]) == filing["candidate_dir"].resolve()
    # filed as an immutable run under the candidate's evidence directory
    run_dir = Path(written["run_dir"])
    assert (run_dir / "facts.json").is_file()
    assert run_dir.parent.parent == (filing["candidate_dir"] / "unity-filings").resolve()


def test_the_chain_keys_facts_and_certificate_by_the_evidence_candidate():
    """`main()` runs Blender and Unity, so the binding is read off its
    source: both step-8 commands take the evidence candidate, and neither
    takes the certified rig `C` any more."""
    source = (REPO / "tools" / "af" / "lord_z_replay_verify.py").read_text(encoding="utf-8")
    assert re.search(r'"--candidate-sha",\s*ev_sha', source)
    assert re.search(r'"--candidate",\s*str\(ev\)', source)
    assert not re.search(r'"--candidate",\s*str\(C\)', source)
    assert not re.search(r'"--candidate-sha",\s*csha', source)
    assert "ev = evidence_candidate(certified=C, prepared=cand)" in source
    # and step 4 goes through the function under test above
    assert "repoint_manifest(" in source.split("def main(")[1]


def test_evidence_candidate_is_the_prepared_blend(tmp_path):
    certified = tmp_path / "rigged.blend"
    prepared = tmp_path / "prepared" / "candidate.blend"
    assert V.evidence_candidate(certified=certified, prepared=prepared) == prepared


def test_the_humanoid_reference_is_written_explicitly_every_run(tmp_path):
    """M1 of the calibration matrix is ONE variable per run: a computed
    T-pose left in the manifest by an earlier run must not ride into the
    next verification, so the mode is always written, "modelled" by default,
    and an unknown mode refuses."""
    import pytest
    repo = tmp_path
    prepared = repo / "c.blend"; prepared.write_bytes(b"x")
    fbx = repo / "e" / "a.fbx"; fbm = repo / "e" / "lord-beeruz-0.5.0-unity.fbm"
    fbm.mkdir(parents=True); fbx.write_bytes(b"f")
    m = {"avatar": {}, "source_assets": {}, "rig": {"humanoid_reference": "computed_tpose"}}
    V.repoint_manifest(m, prepared=prepared, fbx=fbx, export_dir=repo / "e", repo_root=repo)
    assert m["rig"]["humanoid_reference"] == "modelled"
    V.repoint_manifest(m, prepared=prepared, fbx=fbx, export_dir=repo / "e", repo_root=repo,
                       humanoid_reference="computed_tpose")
    assert m["rig"]["humanoid_reference"] == "computed_tpose"
    with pytest.raises(SystemExit):
        V.repoint_manifest(m, prepared=prepared, fbx=fbx, export_dir=repo / "e", repo_root=repo,
                           humanoid_reference="t_pose")
    # the twist distribution: declared for the run or removed, never inherited
    m["rig"]["humanoid_twist"] = {"lower_arm": 0.0}
    V.repoint_manifest(m, prepared=prepared, fbx=fbx, export_dir=repo / "e", repo_root=repo)
    assert "humanoid_twist" not in m["rig"]
    V.repoint_manifest(m, prepared=prepared, fbx=fbx, export_dir=repo / "e", repo_root=repo,
                       humanoid_twist={"lower_arm": 1.0})
    assert m["rig"]["humanoid_twist"] == {"lower_arm": 1.0}
    # helpers: this candidate's declarations or none, never inherited
    m["rig"]["helper_constraints"] = [{"bone": "old"}]
    V.repoint_manifest(m, prepared=prepared, fbx=fbx, export_dir=repo / "e", repo_root=repo)
    assert "helper_constraints" not in m["rig"]
    V.repoint_manifest(m, prepared=prepared, fbx=fbx, export_dir=repo / "e", repo_root=repo,
                       helper_constraints=[{"bone": "ZLeftLowerArmTwist", "kind": "aim"}])
    assert m["rig"]["helper_constraints"][0]["bone"] == "ZLeftLowerArmTwist"


def test_a_run_without_t1_declares_no_helpers_and_a_broken_t1_refuses(tmp_path):
    import json as _json
    import pytest
    assert V.candidate_helpers(tmp_path) == ([], "the run has no t1_twist_helpers stage")
    (tmp_path / "t1_twist_helpers").mkdir()
    (tmp_path / "t1_twist_helpers" / "twist_helpers.json").write_text(
        _json.dumps({"verdict": "REFUSED", "helper_constraints": []}), encoding="utf-8")
    with pytest.raises(SystemExit):
        V.candidate_helpers(tmp_path)
