"""The false-green PROOF must not itself be able to finish green while reporting a failed check (Codex review of ed0a06ea, P1).

The contradiction: in the main checkout the real preview ledger records 9f03d8ed as a DIAGNOSTIC preview, so the older preview-record guard refuses every downstream stage FIRST with
"... is a DIAGNOSTIC preview candidate ...". The proof recorded `refused: "REJECTED" in message` -> false, and `main` returned 0 unconditionally.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory.avatar import livepreview as lp
from tools.af import false_green_proof as FGP

REPO = Path(__file__).resolve().parents[3]
SHA = json.loads((REPO / "tests/fixtures/relay/eye_must_fail_9f03d8ed.json").read_text("utf-8"))["candidate_sha256"]


# ------------------------------------------------------------------ the exact condition: a real preview ledger that records the rejected bytes

def _ledger_records_the_candidate(monkeypatch):
    """Replace only the DATA SOURCE of the preview-record guard (what the ledger returns); the guard itself, `require_production_inputs`, runs for real."""
    rec = {"preview_id": "pv-2a07bb7a5db3", "identity": {"candidate_sha256": SHA, "kind": "DIAGNOSTIC", "candidate_path": "builds/_dev/relay/eye-author/x/relay-eye-author.glb"}}
    monkeypatch.setattr(lp, "previews", lambda repo_root, product: [rec])
    monkeypatch.setattr(lp, "events", lambda repo_root, product: [])


def test_a_ledger_that_records_the_candidate_makes_the_preview_guard_fire_first_and_that_is_still_a_refusal(monkeypatch):
    _ledger_records_the_candidate(monkeypatch)
    out = FGP.check_downstream_stages(REPO, "relay", SHA, lp.DOWNSTREAM_STAGES)
    assert sorted(out) == sorted(lp.DOWNSTREAM_STAGES)
    for stage, row in out.items():
        assert row["refused"] is True, (stage, row)                          # ANY caught SystemExit is a refusal
        assert row["guard"] == "preview_record_guard", (stage, row)           # ... and the reason is recorded separately
        assert "DIAGNOSTIC preview candidate" in row["message"] and "REJECTED" not in row["message"], row   # the message the OLD proof mistook for 'not refused'


def test_the_rejected_hash_is_confirmed_independently_of_whichever_guard_fired(monkeypatch):
    _ledger_records_the_candidate(monkeypatch)
    out = FGP.ruling_join_confirms(REPO, "relay", SHA)
    assert out["confirmed"] is True and any(r.startswith("REJECTED") for r in out["reasons"])
    assert FGP.ruling_join_confirms(REPO, "relay", "f" * 64)["confirmed"] is False       # an unknown hash is not confirmed rejected


def test_without_a_ledger_the_ruling_join_is_the_guard_that_refuses(monkeypatch):
    monkeypatch.setattr(lp, "previews", lambda repo_root, product: [])
    monkeypatch.setattr(lp, "events", lambda repo_root, product: [])
    out = FGP.check_downstream_stages(REPO, "relay", SHA, lp.DOWNSTREAM_STAGES)
    assert all(r["refused"] is True and r["guard"] == "ruling_join" for r in out.values()), out


def test_a_stage_that_does_not_refuse_is_recorded_as_not_refused(monkeypatch):
    from tools import lb_qa
    monkeypatch.setattr(lb_qa, "require_product_authority", lambda *a, **k: None)
    out = FGP.check_downstream_stages(REPO, "relay", SHA, ["relay_rig"])
    assert out["relay_rig"] == {"refused": False, "guard": None, "message": None}


@pytest.mark.parametrize("message,guard", [
    ("REFUSED: relay_rig: input 9f03d8edeffb is a DIAGNOSTIC preview candidate, not a designated production input", "preview_record_guard"),
    ("REFUSED: relay_rig: input 9f03d8edeffb is not an eligible production input: REJECTED: Codex", "ruling_join"),
    ("REFUSED: relay_rig job: x is a REGION_ONLY diagnostic packet", "region_only_guard"),
    ("REFUSED: something unforeseen", "other"),
])
def test_the_guard_is_classified_but_never_decides_the_refusal(message, guard):
    assert FGP.classify_stage_refusal(message) == guard


# ------------------------------------------------------------------ the verdict and the exit code

def _good_proof() -> dict:
    stage = {"refused": True, "guard": "preview_record_guard", "message": "REFUSED: ..."}
    return {
        "real_artifact_present": True, "real_sha256_matches_fixture": True, "real_relay_verified_baseline": "NONE",
        "checks": {
            "missing_left_eye": {"refused": True},
            "eligibility_of_the_real_bytes": {"eligible": False},
            "certification_guard_on_the_original_path": {"refused": True},
            "copy_outside_builds_dev": {"eligibility": {"eligible": False}},
            "whole_face_preview_of_the_real_run": {"refused": True, "published": False},
            "selected_side_success": {"result_kind_now": "FOCUSED_DIAGNOSTIC_PASS", "is_avatar_readiness": False},
            "downstream_stage_gates_by_hash": {s: dict(stage) for s in sorted(lp.DOWNSTREAM_STAGES)},
            "ruling_join_confirms_the_rejection": {"confirmed": True, "reasons": ["REJECTED: x"]},
            "rejected_hashes_refused_by_live_rulings": {"9f03d8ed": True, "face v6": True},
            "synthetic_bootstrap_control": {"reaches": "COMPLETE_ASSEMBLY_REVIEW_REQUIRED", "authority": {"current": False, "certified": False, "promoted": False},
                                            "satisfies_source_fidelity": False, "satisfies_visual_review": False,
                                            "rejected_predecessors_refused": {"face v6": {"ok": False}, "9f03d8ed": {"ok": False}}},
            "state_machines": {"region_allowed": [list(e) for e in FGP.EXPECTED_REGION_EDGES], "assembly_allowed": [list(e) for e in FGP.EXPECTED_ASSEMBLY_EDGES]},
            "complete_preview_gate_is_fail_closed": {"refused": True, "candidate_readable": True, "refused_for_authority": True},
            "non_synthetic_completion_claim": {"ok": False, "producer_available": False},
        }}


def test_a_proof_in_which_everything_holds_is_pass():
    v = FGP.evaluate(_good_proof())
    assert v["verdict"] == "PASS" and v["failed"] == [] and v["unmeasured"] == [] and all(r["ok"] is True for r in v["assertions"])


def _set(path, value):
    def mutate(d):
        cur = d
        for k in path[:-1]:
            cur = cur[k]
        cur[path[-1]] = value
    return mutate


@pytest.mark.parametrize("mutate,failed_id", [
    (_set(("checks", "downstream_stage_gates_by_hash", "relay_rig", "refused"), False), "every_downstream_stage_refuses_the_rejected_hash"),
    (_set(("checks", "ruling_join_confirms_the_rejection", "confirmed"), False), "ruling_join_independently_confirms_the_rejection"),
    (_set(("checks", "missing_left_eye", "refused"), False), "missing_left_eye_refused"),
    (_set(("checks", "whole_face_preview_of_the_real_run", "published"), True), "whole_face_preview_refused_and_not_published"),
    (_set(("checks", "selected_side_success", "is_avatar_readiness"), True), "selected_side_success_is_focused_not_readiness"),
    (_set(("checks", "complete_preview_gate_is_fail_closed", "refused"), False), "complete_preview_gate_is_fail_closed"),
    (_set(("checks", "complete_preview_gate_is_fail_closed", "refused_for_authority"), False), "complete_preview_gate_is_fail_closed"),
    (_set(("checks", "complete_preview_gate_is_fail_closed", "candidate_readable"), False), "complete_preview_gate_is_fail_closed"),
    (_set(("checks", "synthetic_bootstrap_control", "authority", "current"), True), "synthetic_control_reaches_review_state_without_authority"),
    (_set(("checks", "state_machines", "region_allowed"), []), "state_machines_have_exactly_the_approved_edges"),
    (_set(("checks", "rejected_hashes_refused_by_live_rulings", "face v6"), False), "every_rejected_hash_is_ruled"),
    (_set(("real_sha256_matches_fixture",), False), "real_bytes_match_the_fixture"),
])
def test_any_failed_assertion_makes_the_verdict_fail(mutate, failed_id):
    d = _good_proof()
    mutate(d)
    v = FGP.evaluate(d)
    assert v["verdict"] == "FAIL" and failed_id in v["failed"], v["failed"]


def test_missing_evidence_is_a_failed_assertion_not_a_skipped_one():
    d = _good_proof()
    del d["checks"]["ruling_join_confirms_the_rejection"]
    v = FGP.evaluate(d)
    assert v["verdict"] == "FAIL" and "ruling_join_independently_confirms_the_rejection" in v["failed"]


def test_an_absent_artifact_is_unmeasured_never_pass():
    d = _good_proof()
    d["real_artifact_present"] = False
    for k in ("missing_left_eye", "eligibility_of_the_real_bytes", "certification_guard_on_the_original_path", "copy_outside_builds_dev",
              "whole_face_preview_of_the_real_run", "selected_side_success"):
        del d["checks"][k]
    v = FGP.evaluate(d)
    assert v["verdict"] == "UNMEASURED" and v["failed"] == [] and "missing_left_eye_refused" in v["unmeasured"]


@pytest.mark.parametrize("make,code", [(lambda d: d, 0), (lambda d: _set(("checks", "downstream_stage_gates_by_hash", "relay_rig", "refused"), False)(d) or d, 1),
                                       (lambda d: d.update(real_artifact_present=False) or d, 2)])
def test_the_exit_code_follows_the_verdict_and_is_never_unconditionally_zero(monkeypatch, capsys, tmp_path, make, code):
    d = make(_good_proof())
    monkeypatch.setattr(FGP, "build_proof", lambda *a, **k: copy.deepcopy(d))
    out = tmp_path / "proof.json"
    rc = FGP.main(["--out", str(out)])
    assert rc == code
    doc = json.loads(out.read_text("utf-8"))
    assert doc["verdict"]["verdict"] == {0: "PASS", 1: "FAIL", 2: "UNMEASURED"}[code]      # the verdict is written into the proof document itself
    assert f"PROOF VERDICT: {doc['verdict']['verdict']}" in capsys.readouterr().err


def test_main_has_no_unconditional_zero_return():
    src = (REPO / "tools/af/false_green_proof.py").read_text("utf-8")
    body = src[src.index("def main("):]
    assert "return EXIT_CODES[" in body and "    return 0\n" not in body


@pytest.mark.skipif(FGP._find(json.loads((REPO / "tests/fixtures/relay/eye_must_fail_9f03d8ed.json").read_text("utf-8"))["candidate_path_local"]) is None,
                    reason="the rejected 9f03d8ed artifact is not on this host (builds/ is local state)")
def test_the_real_proof_in_this_environment_passes_by_its_own_verdict(capsys):
    """Run in the real environment (the main checkout has the real preview ledger): the verdict, not an unconditional zero, decides."""
    rc = FGP.main([])
    err = capsys.readouterr().err
    assert rc == 0 and "PROOF VERDICT: PASS" in err, err


def test_the_real_gate_check_uses_a_readable_candidate_and_refuses_for_authority(tmp_path):
    """Codex finding 4: the control must not pass because the file is missing."""
    import hashlib
    from tools import relay_eye_author_preview as pub
    glb = tmp_path / "c.glb"
    sha = FGP._write_complete_glb(glb)
    assert hashlib.sha256(glb.read_bytes()).hexdigest() == sha
    from factory.qa import packet_guard as PG
    from factory.qa import face_assembly as FA
    assert FA.inventory_problems(FA.glb_node_names(glb)) == [] and PG.read_marker(glb) is None     # a complete-looking, unmarked, readable face
    with pytest.raises(lp.PreviewRefused) as ei:
        pub.require_complete_assembly_gate({"kind": "COMPLETE"}, glb)
    assert "cannot read" not in str(ei.value) and "not currently a COMPLETE_ASSEMBLY_REVIEW_REQUIRED" in str(ei.value)
