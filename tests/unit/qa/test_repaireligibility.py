"""Technical eligibility is a pure function of attested records. Every
fixture below is a record that WOULD have looked eligible to a reader
that trusted fields; each is asserted to refuse."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.qa import repaireligibility as RE

SHA = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
SRC = b"SOURCE-CANDIDATE"


def _receipt(tmp: Path, **over):
    ns = tmp / "builds/_work/lord-z-phase2/untangle-op"; ns.mkdir(parents=True, exist_ok=True)
    src = tmp / "source.blend"; src.write_bytes(SRC)
    out = ns / "candidate.blend"; out.write_bytes(b"REPAIRED-CANDIDATE")
    doc = {"schema": RE.REPAIR_SCHEMA, "action": RE.REPAIR_ACTION, "operation_id": "untangle-op", "lineage_id": "lord-z-full-rebuild-v1",
           "transaction_owner_sha256": "a" * 64, "verdict": RE.REPAIR_OK, "problems": [],
           "input": {"blend": str(src), "sha256": SHA(SRC)}, "output": {"blend": str(out), "sha256": SHA(b"REPAIRED-CANDIDATE"), "object": "af_candidate", "is_repaired": True},
           "limits": {"ceiling": 70000, "needle_limit": 0.02, "relief_limit_m": 0.002},
           "materials": ["Material_0"], "writer_provenance": {"head": "0" * 40, "dirty": [], "clean": True},
           "result": {"route": "A", "rings": 2, "problems": [], "target_crossing_gone": True, "new_crossings_elsewhere": [],
                      "after": {"added_by_location": [], "inherited_by_location": 1},
                      "topology": {"disconnected_shards": {"components": 1}, "open_borders": {"boundary_edges": 0}, "non_manifold": {"edges": 0}},
                      "triangles": 68000, "needle_share": 0.008, "freeze_proof": {"unchanged": True, "boundary_pinned_exactly": True},
                      "relief_to_master": {"after": {"max_mm": 0.9}}}}
    for k, v in over.items():
        cur = doc; parts = k.split(".")
        for p in parts[:-1]:
            cur = cur[p]
        cur[parts[-1]] = v
    rp = ns / "receipt.json"; data = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode(); rp.write_bytes(data)
    (ns / "receipt.json.launch.json").write_text(json.dumps({"schema": RE.LAUNCH_SCHEMA, "receipt_sha256": SHA(data), "attestation": "PASS",
                                                             "leases": [{"path": "x", "sha256": "y", "enforced": True}]}), encoding="utf-8")
    return rp, out


def test_an_attested_passing_repair_is_eligible(tmp_path):
    rp, out = _receipt(tmp_path)
    got = RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    assert got["candidate_sha256"] == SHA(b"REPAIRED-CANDIDATE") and got["candidate_object"] == "af_candidate" and got["route"] == "A"


def test_an_edited_receipt_is_not_attested(tmp_path):
    rp, out = _receipt(tmp_path)
    rp.write_bytes(rp.read_bytes().replace(b'"untangle-op"', b'"untangle-op2"'))
    with pytest.raises(RE.EligibilityError, match="NOT_ATTESTED"):
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))


@pytest.mark.parametrize("over,code", [
    ({"verdict": "REFUSED"}, "REPAIR_REFUSED"),
    ({"problems": ["1 added crossings remain"]}, "REPAIR_REFUSED"),
    ({"result.problems": ["needles"]}, "REPAIR_REFUSED"),
    ({"input.sha256": "1" * 64}, "WRONG_SOURCE"),
    ({"output.is_repaired": False}, "OUTPUT_DRIFT"),
    ({"result.after.added_by_location": [{"faces": [1, 2]}]}, "CROSSINGS"),
    ({"result.target_crossing_gone": False}, "CROSSINGS"),
    ({"result.new_crossings_elsewhere": [[0, 0, 0]]}, "CROSSINGS"),
    ({"result.topology.open_borders.boundary_edges": 3}, "TOPOLOGY"),
    ({"result.topology.non_manifold.edges": 1}, "TOPOLOGY"),
    ({"result.topology.disconnected_shards.components": 2}, "TOPOLOGY"),
    ({"result.triangles": 70001}, "BUDGET"),
    ({"result.needle_share": 0.05}, "NEEDLES"),
    ({"result.freeze_proof.unchanged": False}, "FREEZE"),
    ({"result.freeze_proof.boundary_pinned_exactly": False}, "FREEZE"),
    ({"result.relief_to_master.after.max_mm": 3.5}, "RELIEF"),
    ({"materials": []}, "MATERIALS"),
    ({"writer_provenance.dirty": [{"path": RE.DISPATCHER_MODULE, "git": "MODIFIED_UNCOMMITTED"}]}, "PROVENANCE"),
    ({"writer_provenance.head": ""}, "PROVENANCE"),
    ({"transaction_owner_sha256": ""}, "NOT_ATTESTED"),
    ({"schema": "af-lord-z-micro-patch/1"}, "NOT_A_REPAIR_RECEIPT"),
])
def test_each_failed_gate_refuses(tmp_path, over, code):
    rp, out = _receipt(tmp_path, **over)
    with pytest.raises(RE.EligibilityError) as err:
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    assert err.value.code == code


def test_the_output_blend_must_hash_to_the_receipt(tmp_path):
    rp, out = _receipt(tmp_path)
    out.write_bytes(b"REPAIRED-CANDIDATE-EDITED")
    with pytest.raises(RE.EligibilityError, match="OUTPUT_DRIFT"):
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))


def test_the_expected_source_is_the_callers_not_the_receipts(tmp_path):
    rp, out = _receipt(tmp_path)
    with pytest.raises(RE.EligibilityError, match="WRONG_SOURCE"):
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256="e" * 64)


def test_a_launch_without_a_lease_or_with_a_failed_attestation_refuses(tmp_path):
    rp, out = _receipt(tmp_path)
    lp = rp.with_name("receipt.json.launch.json"); doc = json.loads(lp.read_text())
    doc["leases"] = []; lp.write_text(json.dumps(doc))
    with pytest.raises(RE.EligibilityError, match="NOT_ATTESTED"):
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    doc["leases"] = [{"path": "x"}]; doc["attestation"] = "FAIL"; lp.write_text(json.dumps(doc))
    with pytest.raises(RE.EligibilityError, match="NOT_ATTESTED"):
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))


def test_gary_decisions_are_tracked_records_quoting_him_and_never_converted(tmp_path):
    sha = "c" * 64
    d = tmp_path / Path(*RE.ACCEPTANCE_DIR.split("/")); d.mkdir(parents=True)
    with pytest.raises(RE.EligibilityError, match="NO_GARY_DECISION"):
        RE.gary_decision(tmp_path, sha, RE.MEDALLION_DECISION)
    p = d / f"{sha[:16]}.json"
    rec = {"schema": RE.ACCEPTANCE_SCHEMA, "candidate_sha256": sha, "evidence_source": "SESSION_TRANSCRIPT", "status": "REPORTED",
           "decisions": [{"decision": "PENDANT_VISUAL_REFUSED", "by": "Gary Barrios", "quoted_words": "not visually accepted"},
                         {"decision": RE.MEDALLION_DECISION, "by": "Gary Barrios", "quoted_words": "may proceed autonomously only if independent", "conditions": {"independent": True}}]}
    p.write_text(json.dumps(rec))
    assert RE.gary_decision(tmp_path, sha, RE.MEDALLION_DECISION)["conditions"] == {"independent": True}
    with pytest.raises(RE.EligibilityError, match="NO_GARY_DECISION"):        # a refusal beside it is NOT an acceptance
        RE.visual_acceptance(tmp_path, sha)
    rec["decisions"][1]["by"] = "A Lead"; p.write_text(json.dumps(rec))
    with pytest.raises(RE.EligibilityError):
        RE.gary_decision(tmp_path, sha, RE.MEDALLION_DECISION)
    rec["candidate_sha256"] = "d" * 64; p.write_text(json.dumps(rec))
    with pytest.raises(RE.EligibilityError):
        RE.gary_decision(tmp_path, sha, RE.MEDALLION_DECISION)


def test_a_dirty_module_outside_the_instrument_closure_is_reported_not_refused(tmp_path):
    rp, out = _receipt(tmp_path, **{"writer_provenance.dirty": [{"path": "blender_scripts/authoring/lord_z/t4_manual.py", "git": "MODIFIED_UNCOMMITTED"}]})
    got = RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    assert got["provenance"]["unrelated_dirty_modules"] == ["blender_scripts/authoring/lord_z/t4_manual.py"]
    assert got["provenance"]["dirty_in_closure"] == []


def test_the_real_instrument_closure_excludes_the_protected_dirty_module():
    repo = Path(__file__).resolve().parents[3]
    closure = RE.instrument_closure(repo, RE.INSTRUMENT_MODULE)
    assert RE.INSTRUMENT_MODULE in closure
    assert "blender_scripts/authoring/lord_z/micro_patch.py" in closure and "blender_scripts/authoring/lord_z/render_common.py" in closure
    assert "blender_scripts/authoring/lord_z/t4_manual.py" not in closure


def test_the_real_launch_record_shape_attests_via_run_stage(tmp_path):
    """Built from the shape of a REAL receipt.json.launch.json (2026-09-22): no
    top-level attestation; the verdict sits at run_stage.transaction_attestation."""
    from factory.qa import launchrecord
    rp, out = _receipt(tmp_path)
    lp = rp.with_name("receipt.json.launch.json"); doc = json.loads(lp.read_text())
    real = {"schema": RE.LAUNCH_SCHEMA, "receipt_sha256": doc["receipt_sha256"], "result": "BUILT", "why": None,
            "leases": [{"path": "x", "sha256": "y", "enforced": True}],
            "run_stage": {"ok": True, "returncode": 0, "stage_outcome": "PASS", "transaction_attestation": "PASS",
                          "attestation": {"schema": "af-transaction-attestation/1", "problems": [], "evidence_contradicts": [],
                                          "correlated": True, "transaction_attestation": "PASS"}}}
    lp.write_text(json.dumps(real))
    assert launchrecord.attestation_verdict(real) == "PASS"
    assert RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))["route"] == "A"
    real["run_stage"]["attestation"]["problems"] = ["launcher pid not correlated"]; lp.write_text(json.dumps(real))
    with pytest.raises(RE.EligibilityError, match="NOT_ATTESTED"):
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    real["run_stage"] = {"transaction_attestation": "FAIL"}; lp.write_text(json.dumps(real))
    with pytest.raises(RE.EligibilityError, match="NOT_ATTESTED"):
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))


def test_a_reconstruct_receipt_is_eligible_under_its_own_schema_and_closure(tmp_path):
    """The lower-drop reconstruction (Gary 2026-09-22) is a second autonomous repair
    instrument; its receipt resolves by ITS schema/action/verdict/closure, never by
    the untangle's, and an untangle verdict on a reconstruct schema refuses."""
    rp, out = _receipt(tmp_path, **{"schema": "af-lord-z-pendant-reconstruct/1", "action": "pendant-reconstruct",
                                     "verdict": "PENDANT_RECONSTRUCTED_AWAITING_GARY", "result.route": "RECONSTRUCT"})
    got = RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    assert got["route"] == "RECONSTRUCT"
    rp, out = _receipt(tmp_path, **{"schema": "af-lord-z-pendant-reconstruct/1", "action": "pendant-reconstruct",
                                     "verdict": RE.REPAIR_OK, "result.route": "RECONSTRUCT"})
    with pytest.raises(RE.EligibilityError, match="REPAIR_REFUSED"):
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    rp, out = _receipt(tmp_path, **{"schema": "af-lord-z-pendant-reconstruct/1", "action": "pendant-untangle",
                                     "verdict": "PENDANT_RECONSTRUCTED_AWAITING_GARY", "result.route": "RECONSTRUCT"})
    with pytest.raises(RE.EligibilityError, match="NOT_A_REPAIR_RECEIPT"):
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    rp, out = _receipt(tmp_path, **{"schema": "af-lord-z-pendant-reconstruct/1", "action": "pendant-reconstruct",
                                     "verdict": "PENDANT_RECONSTRUCTED_AWAITING_GARY", "result.route": "RECONSTRUCT",
                                     "limits.relief_limit_m": 0.001, "result.relief_to_master.after.max_mm": 1.4})
    with pytest.raises(RE.EligibilityError, match="RELIEF"):        # the receipt's OWN tighter limit governs
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    repo = Path(__file__).resolve().parents[3]
    closure = RE.instrument_closure(repo, "blender_scripts/authoring/lord_z/pendant_reconstruct.py")
    assert "blender_scripts/authoring/lord_z/micro_patch.py" in closure and "blender_scripts/authoring/lord_z/pendant_untangle.py" in closure
    assert "blender_scripts/authoring/lord_z/t4_manual.py" not in closure


def _diagnostic_receipt(tmp: Path, **over):
    """A DIAGNOSTIC_ONLY receipt (Gary 2026-09-22): two fit gates refused, every hard gate held."""
    rp, out = _receipt(tmp, **{"schema": "af-lord-z-pendant-reconstruct/1", "action": "pendant-reconstruct", "operation_id": "diag-op",
                               "verdict": RE.DIAGNOSTIC_VERDICT, "result": None, "output.is_repaired": False, "output.diagnostic_only": True})
    doc = json.loads(rp.read_text(encoding="utf-8"))
    attempt = {"route": "RECONSTRUCT", "method": "refine", "spacing_m": 0.003, "target_crossing_gone": True, "new_crossings_elsewhere": [],
               "problems": ["master drop samples sit 1.176 mm from the rebuilt surface (p95 0.370), beyond 1.0 mm", "a master sample lost 0.762 mm of fit, beyond 0.5 mm"],
               "after": {"added_by_location": [], "inherited_by_location": 1},
               "topology": {"disconnected_shards": {"components": 1}, "open_borders": {"boundary_edges": 0}, "non_manifold": {"edges": 0}},
               "triangles": 69578, "needle_share": 0.0082, "freeze_proof": {"unchanged": True, "boundary_pinned_exactly": True},
               "relief_to_master": {"after": {"max_mm": 0.857}},
               "silhouette": {"master_to_rebuilt_max_mm": 1.176, "worsening": {"max_mm": 0.762}}}
    doc["diagnostic_only"] = {"param_m": 0.003, "refused_gates": list(attempt["problems"]), "attempt": attempt}
    doc["limits"]["relief_limit_m"] = 0.001
    for k, v in over.items():
        cur = doc; parts = k.split(".")
        for p in parts[:-1]:
            cur = cur[p]
        cur[parts[-1]] = v
    data = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode(); rp.write_bytes(data)
    lp = rp.with_name("receipt.json.launch.json"); ld = json.loads(lp.read_text()); ld["receipt_sha256"] = SHA(data); lp.write_text(json.dumps(ld))
    return rp, out, doc["output"]["sha256"]


def _exception_record(tmp: Path, sha: str, **over):
    d = tmp / Path(*RE.ACCEPTANCE_DIR.split("/")); d.mkdir(parents=True, exist_ok=True)
    rec = {"schema": RE.ACCEPTANCE_SCHEMA, "candidate_sha256": sha, "evidence_source": "SESSION_TRANSCRIPT", "status": "REPORTED",
           "decisions": [{"decision": "VISUAL_ACCEPTED_FOR_V1", "by": "Gary Barrios", "quoted_words": "ACCEPT THE 3.0 MM LOWER-PENDANT RESULT FOR V1"},
                         {"decision": RE.SCOPED_EXCEPTION_DECISION, "by": "Gary Barrios", "quoted_words": "two narrowly scoped LOWER-PENDANT-ONLY exceptions",
                          "binding": {"operation_id": "diag-op", "candidate_sha256": sha, "reconstruction_target_m": 0.003},
                          "exceptions": {"master_to_rebuilt_max_mm": 1.25, "worst_single_sample_loss_mm": 0.80}}]}
    for k, v in over.items():
        cur = rec; parts = k.split(".")
        for p in parts[:-1]:
            cur = cur[int(p)] if p.isdigit() else cur[p]
        cur[parts[-1]] = v
    (d / f"{sha[:16]}.json").write_text(json.dumps(rec), encoding="utf-8")


def test_a_diagnostic_candidate_is_adopted_only_through_garys_bound_scoped_exception(tmp_path):
    rp, out, sha = _diagnostic_receipt(tmp_path)
    with pytest.raises(RE.EligibilityError, match="NO_GARY_DECISION"):          # no exception on record: refused
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    _exception_record(tmp_path, sha)
    got = RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    assert got["candidate_sha256"] == sha and got["route"] == "RECONSTRUCT"
    assert [c["tolerance"] for c in got["adopted_diagnostic"]["covered"]] == ["master_to_rebuilt_max_mm", "worst_single_sample_loss_mm"]
    assert RE.visual_acceptance(tmp_path, sha)["decision"] == "VISUAL_ACCEPTED_FOR_V1"


@pytest.mark.parametrize("over,code", [
    ({"decisions.1.binding.operation_id": "another-op"}, "EXCEPTION_NOT_BOUND"),
    ({"decisions.1.binding.candidate_sha256": "f" * 64}, "EXCEPTION_NOT_BOUND"),
    ({"decisions.1.binding.reconstruction_target_m": 0.0025}, "EXCEPTION_NOT_BOUND"),
    ({"decisions.1.exceptions.master_to_rebuilt_max_mm": 1.1}, "EXCEPTION_DOES_NOT_COVER"),    # measured 1.176 > granted 1.1
    ({"decisions.1.exceptions": {"master_to_rebuilt_max_mm": 1.25}}, "EXCEPTION_DOES_NOT_COVER"),  # the loss gate is not named
    ({"decisions.1.by": "A Lead"}, "NO_GARY_DECISION"),
])
def test_an_exception_that_does_not_bind_or_cover_refuses(tmp_path, over, code):
    rp, out, sha = _diagnostic_receipt(tmp_path)
    _exception_record(tmp_path, sha, **over)
    with pytest.raises(RE.EligibilityError) as err:
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    assert err.value.code == code


@pytest.mark.parametrize("over,code", [
    ({"diagnostic_only.attempt.after.added_by_location": [{"faces": [1, 2]}]}, "CROSSINGS"),        # a hard gate is never excused
    ({"diagnostic_only.attempt.topology.non_manifold.edges": 2}, "TOPOLOGY"),
    ({"diagnostic_only.attempt.triangles": 70001}, "BUDGET"),
    ({"diagnostic_only.attempt.freeze_proof.unchanged": False}, "FREEZE"),
    ({"diagnostic_only.refused_gates": ["master drop samples sit 1.176 mm from the rebuilt surface (p95 0.370), beyond 1.0 mm",
                                         "a master sample lost 0.762 mm of fit, beyond 0.5 mm", "rebuilt vertices sit 1.5 mm from the master, beyond 1.0 mm"]}, "EXCEPTION_DOES_NOT_COVER"),
    ({"output.is_repaired": True}, "OUTPUT_DRIFT"),                                                 # a diagnostic that claims repair is drift
    ({"diagnostic_only.refused_gates": []}, "REPAIR_REFUSED"),
])
def test_adoption_never_excuses_a_hard_gate_or_an_unnamed_fit_gate(tmp_path, over, code):
    rp, out, sha = _diagnostic_receipt(tmp_path, **over)
    _exception_record(tmp_path, sha)
    with pytest.raises(RE.EligibilityError) as err:
        RE.resolve_repaired_candidate(tmp_path, rp, expected_source_sha256=SHA(SRC))
    assert err.value.code == code
