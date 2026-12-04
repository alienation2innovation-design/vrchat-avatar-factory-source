"""Candidate evidence routing (Lord Z arm-v4, 2026-09-29).

Blender sweeps were filed under the artifact directory (the test lineage's
master pointer named the candidate) while the Unity sweep and the Unity rest
facts sat under the directory named for the candidate's hash. The
certificate read one of them, and where it read both the Blender arm sweep
summary's bind reading (57.97 degrees, arms down) overwrote the Unity
reference reading (0.0). Certificates were also stored under the anatomy
contract's id while human-test reads under the lineage id.

Every test is a NEGATIVE fixture: a record that would have fooled the code.
"""
import json

import pytest

from factory.avatar import certify as certify_mod
from factory.avatar import humantest as humantest_mod
from factory.avatar import ledger as ledger_mod
from factory.motion import store as store_mod

LINEAGE = "test-lineage"
SHA = "a" * 64
OTHER = "b" * 64
GEN = ledger_mod.generation_id(SHA)
MANIFEST = {"avatar": {"id": LINEAGE}}


def _write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")


def _sweep(name, facts, generation=GEN):
    return {"sweep": name, "generation": generation, "facts": facts,
            "samples": [], "sample_count": 0}


def _attest(directory, sha):
    _write(directory / "_attest" / "run_sweeps.child-attestation.json",
           {"schema": "af-transaction-attestation/1", "source_sha256": sha})


def _layout(tmp_path, shared_sha=SHA):
    shared = certify_mod.motion_evidence_dir(tmp_path, LINEAGE, "master")
    named = certify_mod.candidate_evidence_dir(tmp_path, LINEAGE, SHA)
    _write(shared / "arm_sweep_summary.json", _sweep(
        "arm.summary", {"arms": {"rest_worst_from_horizontal_deg": 57.97,
                                 "worst_backward_elbow_deg": 15.7,
                                 "chain_mm": 494.5}}))
    _write(shared / "facts.json", {"generation": GEN, "budget": {"bones": 65}})
    _attest(shared, shared_sha)
    _write(named / "unity_humanoid_sweep.json", _sweep("unity.humanoid_sweep",
                                                       {"unity": {"platform": "pc"}}))
    _write(named / "facts.json", {
        "arms": {"rest_worst_from_horizontal_deg": 0.0,
                 "bind_worst_from_horizontal_deg": 57.97},
        "provenance": {"rigpose": {"facts": {"rest_worst_from_horizontal_deg": {}},
                                    "candidate_sha256": SHA, "avatar_id": LINEAGE}}})
    return shared, named


def test_blender_and_unity_evidence_for_one_candidate_are_both_read(tmp_path):
    shared, named = _layout(tmp_path)
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == [shared, named] and found["rejected"] == []
    names = {r["sweep"] for r in certify_mod.load_sweeps(tmp_path, LINEAGE, found["dirs"])}
    assert names == {"arm.summary", "unity.humanoid_sweep"}
    # reading only the hash-named directory (the old candidate path) misses Blender
    only = {r["sweep"] for r in certify_mod.load_sweeps(tmp_path, LINEAGE, [named])}
    assert "arm.summary" not in only


@pytest.mark.record_not_live
def test_a_bind_reading_from_the_sweep_does_not_override_the_unity_reference(tmp_path):
    _layout(tmp_path)
    dirs = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)["dirs"]
    facts = certify_mod.load_facts(tmp_path, LINEAGE, dirs)
    assert facts["arms"]["rest_worst_from_horizontal_deg"] == 0.0
    assert facts["arms"]["chain_mm"] == 494.5                         # other (non-aggregate) sweep facts survive
    # `worst_backward_elbow_deg` is a WHOLE-SWEEP aggregate: this report is not the run's `arm.sweep_summary` and carries no samples to show it, so it is
    # withheld (UNMEASURED) with the reason recorded, never read as though a pose's value were the sweep's (see test_certify_arm_aggregate.py)
    assert "worst_backward_elbow_deg" not in facts["arms"]
    assert "no arm.sweep_summary" in facts["provenance"]["arm_sweep_aggregate"]["why"]
    conflict = facts["provenance"]["rest_subject_conflicts"]["rest_worst_from_horizontal_deg"]
    assert conflict == {"sweep_reading": 57.97, "unity_reference": 0.0}


@pytest.mark.record_not_live
def test_a_directory_attested_for_another_blend_is_rejected_not_read(tmp_path):
    shared, named = _layout(tmp_path, shared_sha=OTHER)
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == [named]
    assert "another blend" in found["rejected"][0]["why"]
    names = {r["sweep"] for r in certify_mod.load_sweeps(tmp_path, LINEAGE, found["dirs"])}
    assert "arm.summary" not in names


@pytest.mark.record_not_live
def test_an_unattested_directory_needs_the_candidates_generation(tmp_path):
    shared, named = _layout(tmp_path)
    (shared / "_attest" / "run_sweeps.child-attestation.json").unlink()
    _write(shared / "facts.json", {"generation": ledger_mod.generation_id(OTHER)})
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == [named]
    assert "nothing binds it" in found["rejected"][0]["why"]


def _certificate(source_sha, artifact, candidate=None):
    body = {"avatar_id": "anatomy-id", "lineage_id": LINEAGE, "artifact": artifact,
            "generation": GEN, "certificate_sha256": "c" * 64,
            "certificate_id": "x:" + artifact, "result": "MOTION_REFUSED",
            "source_sha256": source_sha}
    if candidate:
        body["candidate"] = {"sha256": candidate}
    return body


def test_a_certificate_is_stored_under_the_lineage_that_human_test_reads(tmp_path):
    cert = _certificate(SHA, certify_mod.candidate_artifact(SHA), SHA)
    store_mod.write(tmp_path, cert)
    assert store_mod.current(tmp_path, "anatomy-id", cert["artifact"], GEN) is None
    got, rejected = humantest_mod.current_motion_certificate(tmp_path, LINEAGE, "Windows", GEN, SHA)
    assert got["certificate_id"] == cert["certificate_id"] and rejected == []


@pytest.mark.record_not_live
def test_a_certificate_for_other_bytes_is_rejected_by_the_gate(tmp_path):
    store_mod.write(tmp_path, _certificate(OTHER, "master"))                 # same generation stamp, other bytes
    store_mod.write(tmp_path, _certificate(SHA, certify_mod.candidate_artifact(SHA), OTHER))
    got, rejected = humantest_mod.current_motion_certificate(tmp_path, LINEAGE, "Windows", GEN, SHA)
    assert got is None
    assert len(rejected) == 2 and "not the candidate" in rejected[0]


@pytest.mark.record_not_live
@pytest.mark.parametrize("field,value", [("candidate_sha256", OTHER), ("avatar_id", "some-other-avatar"),
                                         ("candidate_sha256", None), ("avatar_id", None)])
def test_foreign_or_unbound_facts_in_the_hash_named_directory_are_rejected(tmp_path, field, value):
    """The directory NAME is the candidate's; the record inside is another
    candidate's (or names nobody). A name alone is not a binding."""
    shared, named = _layout(tmp_path)
    facts = json.loads((named / "facts.json").read_text(encoding="utf-8"))
    facts["provenance"]["rigpose"][field] = value
    _write(named / "facts.json", facts)
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert named not in found["dirs"] and found["dirs"] == [shared]
    assert field in found["rejected"][0]["why"]


@pytest.mark.record_not_live
def test_facts_with_neither_a_rigpose_subject_nor_the_generation_are_rejected(tmp_path):
    shared, named = _layout(tmp_path)
    _write(named / "facts.json", {"arms": {"rest_worst_from_horizontal_deg": 0.0}})
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert named not in found["dirs"] and "nothing binds it" in found["rejected"][0]["why"]


@pytest.mark.record_not_live
def test_a_sweep_stamped_with_another_generation_rejects_its_directory(tmp_path):
    shared, named = _layout(tmp_path)
    _write(shared / "arm_late.json", _sweep("arm.late", {}, generation=ledger_mod.generation_id(OTHER)))
    found = certify_mod.evidence_sources(tmp_path, MANIFEST, SHA)
    assert found["dirs"] == [named] and "arm_late.json" in found["rejected"][0]["why"]


@pytest.mark.record_not_live
def test_certify_motion_reads_nothing_when_every_source_is_rejected(tmp_path, monkeypatch):
    """The old `found["dirs"] or sources` fallback re-admitted the rejected shared
    directory exactly when nothing else was left."""
    from factory.avatar import parity as parity_mod
    from tests.unit.motion.test_certify_verbs import REPO_ROOT
    manifest = certify_mod.load_manifest(REPO_ROOT, "lord-z")
    candidate = tmp_path / "candidate.blend"
    candidate.write_bytes(b"FOREIGN-EVIDENCE-CANDIDATE")
    sha = parity_mod.sha256_file(candidate)
    monkeypatch.setattr(certify_mod, "motion_evidence_dir",
                        lambda repo_root, avatar_id, artifact="master": (
                            tmp_path / "builds" / "_avatar" / avatar_id / "motion" / "evidence" / artifact))
    shared = certify_mod.motion_evidence_dir(tmp_path, "lord-z", "master")
    _write(shared / "arm_rest.json", _sweep("arm.rest", {"arms": {"worst_backward_elbow_deg": 0.0}}))
    _attest(shared, OTHER)
    certificate = certify_mod.certify_motion(REPO_ROOT, manifest, "master", write=False, candidate=candidate)
    assert certificate["evidence_sources"]["admitted"] == []
    assert certificate["evidence_sources"]["rejected"][0]["dir"] == shared.as_posix()
    assert "arm.rest" not in certificate["sweeps"]
    assert certificate["satisfied"] is False
