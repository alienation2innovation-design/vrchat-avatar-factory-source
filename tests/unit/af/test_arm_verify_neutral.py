"""arm_process_verify is avatar-neutral: a second, synthetic avatar resolves its
own mappings, and foreign evidence / inherited approvals are refused before any
launch. Uses a tmp repo; touches no Lord Z file and launches nothing."""
from __future__ import annotations

import copy
import hashlib
import json
import subprocess

import pytest

from tools.af import arm_process_verify as APV
from tools.af import lord_z_replay_verify as LZ
from tools.af import verify_common as C
from tools.af import verify_profile as P

AV = "test-avatar-b"


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _put(root, rel, data):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data if isinstance(data, bytes) else (json.dumps(data) + "\n").encode())
    return {"path": rel, "sha256": _sha(p.read_bytes())}


def _build(root, *, approval_over=None, approval_dir=AV, candidate_dir=AV, record_extra=None,
           checkpoint_over=None, avatar_id=AV, contract_name=AV):
    """A self-consistent minimal record for AV; overrides make one thing wrong."""
    (root / "contracts" / "anatomy").mkdir(parents=True)
    (root / "contracts" / "anatomy" / (AV + ".json")).write_text("{}")
    (root / "contracts" / "anatomy" / "lord-z.json").write_text("{}")  # another avatar exists in the repo
    cand = _put(root, "builds/_work/%s/cand/candidate.blend" % candidate_dir, b"candidate-bytes-b")
    ck_out = _put(root, "builds/_work/%s/ck/review.blend" % AV, b"checkpoint-bytes-b")
    ck_doc = {"schema": "af-arm-chain-checkpoint/1", "refusals": [], "candidate": cand, "output": ck_out}
    ck_doc.update(checkpoint_over or {})
    ck = _put(root, "builds/_work/%s/ck/checkpoint.json" % AV, ck_doc)
    ap_doc = {"schema": "af-arm-visual-approval/1", "verdict": "APPROVED", "scope": "arm_mechanics",
              "candidate_sha256": cand["sha256"], "checkpoint_sha256": ck_out["sha256"]}
    ap_doc.update(approval_over or {})
    ap = _put(root, "docs/evidence/%s/approval.json" % approval_dir, ap_doc)
    authoring = _put(root, "builds/_work/%s/cand/arm_chain.json" % AV, {"schema": "af-explicit-arm-chain/1"})
    process = {"schema": "af-arm-mechanics-process/1", "candidate": cand, "authoring": authoring,
               "checkpoint": ck, "visual_approval": ap, "prepared_exports": []}
    process.update(record_extra or {})
    proc_ref = _put(root, "builds/_work/%s/process.json" % AV, process)
    manifest = {"avatar": {"id": avatar_id, "blend_source": cand["path"]},
                "rig": {"animation_type": "Humanoid", "anatomy_contract": "contracts/anatomy/%s.json" % contract_name},
                "arm_mechanics": proc_ref}
    return manifest, process, cand


def test_mappings_resolve_without_lord_z_names(tmp_path):
    manifest, process, _ = _build(tmp_path)
    prov = P.check_provenance(tmp_path, manifest)
    profile = P.resolve_profile(tmp_path, manifest, prov["process"])
    assert profile["source"] == "neutral default"
    assert profile["digit_deform"] is None  # never borrows Lord Z's instrument
    blob = json.dumps(profile).lower()
    for token in ("lord_z", "lord-z", "beeruz", "zyvrax"):
        assert token not in blob
    assert profile["arm_board"]["poses"] == P.NEUTRAL_POSES


def test_declared_digit_instrument_is_used_and_lord_z_script_is_refused(tmp_path):
    manifest, process, _ = _build(tmp_path)
    script = tmp_path / "blender_scripts" / "qa" / "b_digit_deform.py"
    script.parent.mkdir(parents=True)
    script.write_text("pass\n")
    process["verification"] = {"digit_deform": {"stage_launcher": ["-m", "tools.b.stage"],
                                                "script": "blender_scripts/qa/b_digit_deform.py",
                                                "instrument": "b_digit_deform"}}
    got = P.resolve_profile(tmp_path, manifest, process)
    assert got["digit_deform"]["instrument"] == "b_digit_deform"
    process["verification"]["digit_deform"]["stage_launcher"] = ["-m", "tools.af.lord_z_replay", "stage"]
    with pytest.raises(P.ProvenanceError, match="another avatar"):
        P.resolve_profile(tmp_path, manifest, process)


def test_lord_z_profile_only_for_the_lord_z_anatomy_contract(tmp_path):
    manifest, process, _ = _build(tmp_path)
    (tmp_path / "blender_scripts" / "qa").mkdir(parents=True)
    (tmp_path / "blender_scripts" / "qa" / "lord_z_digit_deform.py").write_text("pass\n")
    lz = copy.deepcopy(manifest)
    lz["avatar"]["id"] = "lord-z-arm-v4"
    lz["rig"]["anatomy_contract"] = P.LORD_Z_ANATOMY
    got = P.resolve_profile(tmp_path, lz, process)
    assert got["digit_deform"]["instrument"] == "lord_z_digit_deform"
    assert P.resolve_profile(tmp_path, manifest, process)["digit_deform"] is None


@pytest.mark.parametrize("doc", ["approval", "checkpoint"])
def test_foreign_evidence_declaring_another_owner_is_rejected(tmp_path, doc):
    over = {"lineage": "lord-z-replay-r1"}
    kw = {"approval_over": over} if doc == "approval" else {"checkpoint_over": over}
    manifest, _, _ = _build(tmp_path, **kw)
    with pytest.raises(P.ProvenanceError, match="foreign evidence"):
        P.check_provenance(tmp_path, manifest)


def test_a_path_that_merely_spells_another_avatar_is_not_that_avatars_evidence(tmp_path):
    """Foreignness is a DECLARED owner, not a spelling in a path: hash-bound files under a
    directory NAMED for another avatar are still bound by their hashes."""
    manifest, _, cand = _build(tmp_path, candidate_dir="lord-z-replay-r1", approval_dir="lord-z")
    assert P.check_provenance(tmp_path, manifest)["candidate_sha256"] == cand["sha256"]


def test_record_declaring_another_avatar_is_rejected(tmp_path):
    manifest, _, _ = _build(tmp_path, record_extra={"avatar": "lord-z"})
    with pytest.raises(P.ProvenanceError, match="belongs to avatar"):
        P.check_provenance(tmp_path, manifest)


def test_approval_document_for_another_avatar_is_rejected(tmp_path):
    manifest, _, _ = _build(tmp_path, approval_over={"avatar_id": "lord-z"})
    with pytest.raises(P.ProvenanceError, match="foreign evidence"):
        P.check_provenance(tmp_path, manifest)


def test_evidence_outside_the_repository_is_rejected(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    manifest, process, _ = _build(repo)
    outside = tmp_path / "elsewhere" / "candidate.blend"
    outside.parent.mkdir()
    outside.write_bytes(b"candidate-bytes-b")
    process["candidate"]["path"] = str(outside)
    manifest["arm_mechanics"] = _put(repo, "builds/_work/%s/process.json" % AV, process)
    with pytest.raises(P.ProvenanceError, match="outside this repository"):
        P.check_provenance(repo, manifest)


@pytest.mark.parametrize("field,expect", [("candidate_sha256", "inherited approval"),
                                          ("checkpoint_sha256", "inherited approval")])
def test_inherited_approval_is_rejected(tmp_path, field, expect):
    manifest, _, _ = _build(tmp_path, approval_over={field: "ab" * 32})
    with pytest.raises(P.ProvenanceError, match=expect):
        P.check_provenance(tmp_path, manifest)


def test_manifest_candidate_not_bound_to_the_approved_one_is_rejected(tmp_path):
    manifest, _, _ = _build(tmp_path)
    other = _put(tmp_path, "builds/_work/%s/other/candidate.blend" % AV, b"a different export")
    manifest["avatar"]["blend_source"] = other["path"]
    with pytest.raises(P.ProvenanceError, match="not bound to this candidate"):
        P.check_provenance(tmp_path, manifest)


def test_consistent_record_passes(tmp_path):
    manifest, _, cand = _build(tmp_path)
    assert P.check_provenance(tmp_path, manifest)["candidate_sha256"] == cand["sha256"]


def test_evidence_dir_must_be_bound_to_candidate_and_avatar(tmp_path):
    sha = "c" * 64
    d = tmp_path / ("%s-%s-run" % (AV, sha[:8]))
    d.mkdir()
    (d / "a.json").write_text(json.dumps({"avatar_id": AV, "candidate_sha256": sha}))
    P.check_evidence_dir(d, AV, sha, must_name_sha=True)
    (d / "b.json").write_text(json.dumps({"candidate_sha256": "d" * 64}))
    with pytest.raises(P.ProvenanceError, match="another candidate"):
        P.check_evidence_dir(d, AV, sha)
    (d / "b.json").write_text(json.dumps({"avatar_id": "lord-z-arm-v4"}))
    with pytest.raises(P.ProvenanceError, match="another avatar"):
        P.check_evidence_dir(d, AV, sha)
    with pytest.raises(P.ProvenanceError, match="not named for candidate"):
        P.check_evidence_dir(tmp_path / "unbound-run", AV, sha, must_name_sha=True)


def test_main_exits_nonzero_before_any_launch_on_foreign_evidence(tmp_path, monkeypatch):
    manifest, _, _ = _build(tmp_path, approval_over={"candidate_sha256": "ab" * 32})
    mpath = tmp_path / "manifests" / (AV + ".json")
    mpath.parent.mkdir()
    mpath.write_text(json.dumps(manifest))
    monkeypatch.setattr(APV, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("a subprocess was launched"))
    with pytest.raises(SystemExit) as e:
        APV.main([str(mpath)])
    assert "PROVENANCE REFUSED" in str(e.value.code)


def test_lord_z_verifier_reexports_the_shared_helpers():
    assert LZ.Chain is C.Chain
    assert LZ._sha is C._sha and LZ._first_json_object is C._first_json_object
    assert LZ.motion_certificate_summary is C.motion_certificate_summary
    assert LZ.verdict_lines is C.verdict_lines
    assert LZ.CERTIFIED == C.CERTIFIED


def test_neutral_deformation_reader_labels_the_digit_instrument_by_parameter(tmp_path):
    rows = C.deformation_failures(tmp_path, digit_instrument="b_digit")
    assert {r["instrument"] for r in rows} == {"b_digit", "arm_deformation_board"}
    lz = LZ.deformation_failures(tmp_path)
    assert {r["instrument"] for r in lz} == {"lord_z_digit_deform", "arm_deformation_board"}
