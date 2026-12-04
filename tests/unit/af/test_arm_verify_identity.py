"""Explicit identity relationships for the per-avatar arm-process verifier.

Who a record belongs to is a DECLARED relation (`identity` block read by
factory.limbs.armprocess.Identity), accepted by exact membership -- never by
substring. Also: evidence records must name the candidate sha256 and lineage as
subject (factory.avatar.certify._record_problems), and the deformation board's
garment prefix is a per-avatar mapping. Tmp repos only; nothing is launched.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tests.unit.af.test_arm_verify_neutral import AV, _build
from tools.af import verify_profile as P

REPO = Path(__file__).resolve().parents[3]
LORD_Z_IDENTITY = {"lineage": "lord-z-arm-v4", "product": "lord-z", "anatomy_contract": P.LORD_Z_ANATOMY,
                   "relations": [{"subject": "lord-z-arm-v4", "relation": "test_lineage_of", "object": "lord-z"}]}


def _identity(**over):
    block = {"lineage": AV, "product": "product-b", "anatomy_contract": "contracts/anatomy/%s.json" % AV,
             "relations": [{"subject": AV, "relation": "test_lineage_of", "object": "product-b"}]}
    block.update(over)
    return block


def test_another_avatar_resolves_through_explicit_relationships_without_lord_z_names(tmp_path):
    manifest, _, _ = _build(tmp_path, record_extra={"identity": _identity(), "avatar": "product-b"},
                            approval_over={"product": "product-b", "lineage": AV})
    prov = P.check_provenance(tmp_path, manifest)
    profile = P.resolve_profile(tmp_path, manifest, prov["process"])
    assert profile["identity"]["source"] == "declared by the arm_mechanics record"
    assert profile["identity"]["product"] == "product-b" and AV in profile["identity"]["lineages"]
    assert profile["source"] == "neutral default" and profile["digit_deform"] is None
    for token in ("lord_z", "lord-z", "beeruz", "zyvrax"):
        assert token not in json.dumps(profile).lower()


def test_a_lineage_added_by_relation_is_accepted_and_an_undeclared_one_is_not(tmp_path):
    ident = _identity(relations=[{"subject": AV, "relation": "test_lineage_of", "object": "product-b"},
                                 {"subject": "test-avatar-b-v2", "relation": "lineage_of", "object": AV}])
    manifest, _, _ = _build(tmp_path, record_extra={"identity": ident},
                            approval_over={"lineage": "test-avatar-b-v2"})
    assert P.check_provenance(tmp_path, manifest)["identity"].accepts("lineage", "test-avatar-b-v2")
    manifest2, _, _ = _build(tmp_path / "second", record_extra={"identity": _identity()},
                             approval_over={"lineage": "test-avatar-b-v2"})
    with pytest.raises(P.ProvenanceError, match="foreign evidence"):
        P.check_provenance(tmp_path / "second", manifest2)


@pytest.mark.parametrize("lookalike", ["lord-z-arm-v4-evil", "not-lord-z", "lord-z-", "xlord-z", "Lord-Z-arm-v4"])
def test_a_substring_lookalike_is_not_accepted_as_lord_z(tmp_path, lookalike):
    manifest, _, _ = _build(tmp_path, record_extra={"identity": LORD_Z_IDENTITY}, avatar_id=lookalike,
                            contract_name="lord-z")
    with pytest.raises(P.ProvenanceError, match="not declared by this record's identity"):
        P.check_provenance(tmp_path, manifest)


@pytest.mark.parametrize("lookalike", ["lord-z-arm-v4-evil", "not-lord-z"])
def test_a_lookalike_owner_in_evidence_is_foreign_though_it_contains_a_declared_name(tmp_path, lookalike):
    manifest, _, _ = _build(tmp_path, record_extra={"identity": LORD_Z_IDENTITY}, avatar_id="lord-z-arm-v4",
                            contract_name="lord-z", approval_over={"avatar_id": lookalike})
    with pytest.raises(P.ProvenanceError, match="foreign evidence"):
        P.check_provenance(tmp_path, manifest)


def test_legacy_record_accepts_only_the_manifest_lineage_never_a_containing_name(tmp_path):
    manifest, _, _ = _build(tmp_path, avatar_id="lord-z-arm-v4", contract_name="lord-z",
                            approval_over={"product": "lord-z"})   # contained in the lineage id, but undeclared
    with pytest.raises(P.ProvenanceError, match="foreign evidence"):
        P.check_provenance(tmp_path, manifest)
    ok, _, _ = _build(tmp_path / "ok", avatar_id="lord-z-arm-v4", contract_name="lord-z")
    got = P.check_provenance(tmp_path / "ok", ok)
    assert "legacy" in got["identity_source"]
    assert got["identity"].accepts("lineage", "lord-z-arm-v4") and not got["identity"].accepts_any("lord-z")


def test_lord_z_profile_needs_the_exact_declared_contract_not_a_lookalike(tmp_path):
    manifest, process, _ = _build(tmp_path)
    script = tmp_path / "blender_scripts" / "qa" / "lord_z_digit_deform.py"
    script.parent.mkdir(parents=True)
    script.write_text("pass\n")
    for contract in ("contracts/anatomy/lord-z.json.evil", "contracts/anatomy/not-lord-z.json",
                     "contracts/anatomy/Lord_Z.json"):
        m = copy.deepcopy(manifest)
        m["rig"]["anatomy_contract"] = contract
        assert P.resolve_profile(tmp_path, m, process)["digit_deform"] is None, contract
    m = copy.deepcopy(manifest)
    m["rig"]["anatomy_contract"] = P.LORD_Z_ANATOMY
    assert P.resolve_profile(tmp_path, m, process)["digit_deform"]["instrument"] == "lord_z_digit_deform"


def test_a_record_declaring_a_contract_the_manifest_does_not_share_is_refused(tmp_path):
    manifest, _, _ = _build(tmp_path, record_extra={"identity": _identity(anatomy_contract=P.LORD_Z_ANATOMY)})
    with pytest.raises(P.ProvenanceError, match="anatomy contract"):
        P.check_provenance(tmp_path, manifest)


def test_malformed_identity_is_refused_not_repaired(tmp_path):
    manifest, _, _ = _build(tmp_path, record_extra={"identity": {"lineage": AV}})
    with pytest.raises(P.ProvenanceError, match="identity"):
        P.check_provenance(tmp_path, manifest)


def test_inherited_approval_is_rejected_even_with_a_declared_identity(tmp_path):
    manifest, _, _ = _build(tmp_path, record_extra={"identity": _identity()},
                            approval_over={"candidate_sha256": "ab" * 32})
    with pytest.raises(P.ProvenanceError, match="inherited approval"):
        P.check_provenance(tmp_path, manifest)


def test_foreign_documents_are_rejected_with_a_declared_identity(tmp_path):
    manifest, _, _ = _build(tmp_path, record_extra={"identity": _identity()},
                            checkpoint_over={"product": "lord-z"})
    with pytest.raises(P.ProvenanceError, match="foreign evidence"):
        P.check_provenance(tmp_path, manifest)


# ---- evidence records must name the candidate sha256 and lineage as subject ----

def _rigpose_dir(root, *, sha, avatar_id):
    d = root / "ev"
    d.mkdir(parents=True)
    (d / "facts.json").write_text(json.dumps({"provenance": {"rigpose": {"candidate_sha256": sha,
                                                                        "avatar_id": avatar_id}}}))
    return d


def test_rigpose_subject_must_name_this_candidate_and_this_lineage(tmp_path):
    sha = "c" * 64
    P.check_evidence_dir(_rigpose_dir(tmp_path / "ok", sha=sha, avatar_id=AV), AV, sha)
    with pytest.raises(P.ProvenanceError, match="not the candidate"):
        P.check_evidence_dir(_rigpose_dir(tmp_path / "a", sha="d" * 64, avatar_id=AV), AV, sha)
    with pytest.raises(P.ProvenanceError, match="not 'test-avatar-b'"):
        P.check_evidence_dir(_rigpose_dir(tmp_path / "b", sha=sha, avatar_id="lord-z-arm-v4"), AV, sha)


def test_facts_without_a_subject_or_generation_do_not_bind_to_the_candidate(tmp_path):
    d = tmp_path / "ev"
    d.mkdir()
    (d / "facts.json").write_text(json.dumps({"arms": {}}))
    with pytest.raises(P.ProvenanceError, match="nothing binds it to the candidate"):
        P.check_evidence_dir(d, AV, "c" * 64)


def test_certificate_evidence_refuses_a_rejected_candidate_directory(tmp_path):
    from factory.avatar import certify
    sha = "c" * 64
    named = certify.candidate_evidence_dir(tmp_path, AV, sha)
    named.mkdir(parents=True)
    facts = named / "facts.json"
    facts.write_text(json.dumps({"provenance": {"rigpose": {"candidate_sha256": "d" * 64, "avatar_id": AV}}}))
    with pytest.raises(P.ProvenanceError, match="rejected"):
        P.certificate_evidence(tmp_path, {"avatar": {"id": AV}}, sha)
    facts.write_text(json.dumps({"provenance": {"rigpose": {"candidate_sha256": sha, "avatar_id": AV}}}))
    got = P.certificate_evidence(tmp_path, {"avatar": {"id": AV}}, sha)
    assert got["rejected"] == [] and got["admitted"] == [named.as_posix()]


# ---- the garment prefix is a per-avatar mapping ----

def test_garment_prefix_comes_from_the_profile_and_the_board_default_is_unchanged(tmp_path):
    manifest, process, _ = _build(tmp_path)
    assert P.resolve_profile(tmp_path, manifest, process)["arm_board"]["garment_prefix"] is None
    process["verification"] = {"arm_board": {"garment_prefix": "TB_Arm,TB_Cuff"}}
    assert P.resolve_profile(tmp_path, manifest, process)["arm_board"]["garment_prefix"] == "TB_Arm,TB_Cuff"
    process["verification"] = {"arm_board": {"garment_prefix": ""}}
    with pytest.raises(P.ProvenanceError, match="garment_prefix"):
        P.resolve_profile(tmp_path, manifest, process)
    lz = copy.deepcopy(manifest)
    lz["rig"]["anatomy_contract"] = P.LORD_Z_ANATOMY
    process.pop("verification")
    script = tmp_path / "blender_scripts" / "qa" / "lord_z_digit_deform.py"
    script.parent.mkdir(parents=True)
    script.write_text("pass" + chr(10))
    assert P.resolve_profile(tmp_path, lz, process)["arm_board"]["garment_prefix"] == "Beeruz_Arm"


def test_board_script_and_driver_thread_the_prefix():
    board = (REPO / "blender_scripts" / "qa" / "arm_deformation_board.py").read_text(encoding="utf-8")
    assert 'args.get("garment-prefix") or "Beeruz_Arm"' in board       # default preserves current behaviour
    assert 'startswith("Beeruz_Arm")' not in board                      # no hard-coded prefix left
    driver = (REPO / "tools" / "af" / "arm_process_verify.py").read_text(encoding="utf-8")
    assert '"--garment-prefix"' in driver
