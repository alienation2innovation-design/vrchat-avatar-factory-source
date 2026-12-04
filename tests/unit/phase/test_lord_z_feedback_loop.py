"""The feedback-loop gaps of the 2026-10-29 audit as negative fixtures: a texture repair keeps its identity through the bound blend; an unbound or stopped integration RESUMES instead of spending another writer; an outcome is judged only on
matched parent/output inspections (an unrelated document never turns worse into improved; no matched pair = unknown, nothing recorded); a missing parent baseline blocks rebinding and asks for the baseline; a missing adapter or fidelity
producer becomes a coding assignment with code ownership, and a module the assignment registers is what MEASURE then calls."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from factory.avatar import coverage as CV, defect_inventory as DI, finish as FIN
from tools.af import engineering_worker as EW
from tools.phase import cloth_measure as CM, lord_z_mission_handlers as H, repair_cycle as RC

PNG, BLEND, PARENT, SUCC = "c" * 64, "b" * 64, "a" * 64, "d" * 64
DID = "lz-eyelid-sheet"


def _ctx(tmp, did=DID, avatar="lord-z-ship-x"):
    return {"repo": tmp, "spec": {"defect_id": did, "lineage": "synthetic", "avatar_id": avatar, "candidate_sha256": BLEND, "product": "lord-z"}, "config": {"auto_integrate": True}}


def _row(attempts, did=DID, crit=None):
    return {"defect_id": did, "product": "lord-z", "component": "face", "closure_criterion": crit or {"text": "t", "inspection": True, "obligation": "face_neutral|appearance", "views": ["rest_front"]}, "attempts": attempts}


def _patch_candidate(tmp, sha=BLEND):
    return patch.object(H, "_candidate", return_value=("lord-z", "x", sha, tmp / "cand.blend"))


# ---- F1: texture identity -------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_bound_texture_attempt_passes_the_guard_and_is_evaluated(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    (tmp_path / "avatar-projects" / "lord-z" / "repair-plans.json").write_text(json.dumps({"plans": {}}), encoding="utf-8")
    attempts = [{"outcome": "unverified", "output_sha256": PNG, "method": "albedo_despeckle", "hypothesis_rev": "one", "candidate_sha256": PARENT},
                {"outcome": "unverified", "output_sha256": BLEND, "derived_from_sha256": PNG, "stage": "bound", "method": "albedo_despeckle", "hypothesis_rev": "one", "candidate_sha256": PARENT}]
    with _patch_candidate(tmp_path), patch.object(H, "_row", return_value=(_row(attempts), "lord-z", "x", BLEND, tmp_path / "cand.blend")), patch.object(H, "_jload", return_value={}):
        res = H._prepare(_ctx(tmp_path))
    # the bound blend IS the current candidate: the guard does not refuse it as a foreign PNG; what it needs is the evaluation (VERIFY), not another writer
    assert res["status"] == "failed" and "has not been evaluated" in res["detail"] and "AWAITING" not in res["detail"]


def test_an_unbound_written_output_resumes_integration_instead_of_a_new_writer(tmp_path):
    out = tmp_path / "attempt-0.png"
    out.write_bytes(b"png")
    attempts = [{"outcome": "unverified", "output_sha256": PNG, "output_path": str(out), "method": "albedo_despeckle", "hypothesis_rev": "one"}]
    with _patch_candidate(tmp_path), patch.object(H, "_row", return_value=(_row(attempts), "lord-z", "x", BLEND, tmp_path / "cand.blend")), patch.object(H, "_jload", return_value={}):
        res = H._prepare(_ctx(tmp_path))
    assert res["status"] == "needs_engineering" and res["defect_id"] == DID + "|integrate"


def test_an_attempt_with_no_recorded_output_is_unresolvable_and_blocks(tmp_path):
    attempts = [{"outcome": "unverified", "output_sha256": PNG, "method": "albedo_despeckle", "hypothesis_rev": "one"}]
    with _patch_candidate(tmp_path), patch.object(H, "_row", return_value=(_row(attempts), "lord-z", "x", BLEND, tmp_path / "cand.blend")), patch.object(H, "_jload", return_value={}):
        res = H._prepare(_ctx(tmp_path))
    assert res["status"] == "failed" and "unresolvable" in res["detail"]


# ---- F1b: a stopped integration is recorded and resumed from the written output ---------------------------------------------------------------------------------------------------
def test_integration_failure_is_recorded_and_resumed_without_another_writer(tmp_path):
    plan = {"method": "albedo_despeckle", "item_class": "face", "defect_kind": "technical", "hypothesis_rev": "one", "spec": {"blend": "{candidate_blend}", "out_atlas": "{out_blend}", "report": "{report}"}}
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    (tmp_path / "avatar-projects" / "lord-z" / "repair-plans.json").write_text(json.dumps({"plans": {DID: [plan]}}), encoding="utf-8")
    out = tmp_path / "attempt-0.png"
    out.write_bytes(b"repaired")
    events, runs = [], []
    written = {"outcome": "unverified", "output_sha256": H._sha(out), "method": "albedo_despeckle", "hypothesis_rev": "one", "fingerprint": "fp1", "candidate_sha256": BLEND, "evidence": [{"path": str(tmp_path / "r.execution.json"), "sha256": "x"}]}
    (tmp_path / "r.execution.json").write_text(json.dumps({"output_path": str(out)}), encoding="utf-8")
    rows = iter([(_row([]), "lord-z", "x", BLEND, tmp_path / "cand.blend"), (_row([written]), "lord-z", "x", BLEND, tmp_path / "cand.blend")])
    jl = H._jload
    with _patch_candidate(tmp_path), patch.object(H, "_row", side_effect=lambda *a: next(rows)), patch.object(H.FIN, "repair_fingerprint", return_value="fp-new"), \
         patch.object(H.FIN, "run_repair", side_effect=lambda repo, job: runs.append(job) or {"state": "AWAITING_VERIFICATION", "output_path": str(out)}), \
         patch.object(H, "integrate", side_effect=H.IntegrationError("z9z", "build", RuntimeError("compile error"))), patch.object(RC, "append_event", side_effect=lambda ev, **kw: events.append(ev) or {"id": "e"}), \
         patch.object(H, "_jload", side_effect=lambda p, default=None: {"implemented": {}} if "repair-methods" in str(p) else jl(p, default)):
        res = H._prepare(_ctx(tmp_path))
    assert res["status"] == "needs_engineering" and res["defect_id"] == DID + "|integrate" and len(runs) == 1
    rec = events[-1]["attempt"]
    assert rec["stage"] == "integration_failed" and rec["successor_tag"] == "z9z" and rec["failed_stage"] == "build" and rec["outcome"] == "unverified" and rec["output_path"] == str(out)
    # resume: the same output, the same tag, no writer
    pending = dict(written, stage="integration_failed", successor_tag="z9z", failed_stage="build", output_path=str(out), plan_entry=0)
    calls = []

    def ok_integrate(repo, cfg, spec, path, did, tpl, resume_tag=None, on_bound=None):
        calls.append((path, resume_tag, tpl["method"]))
        return {"avatar_id": "lord-z-ship-z9z", "fbx": str(out), "blend_sha256": SUCC, "stages": "resumed", "regressions": []}
    with _patch_candidate(tmp_path), patch.object(H, "_row", return_value=(_row([pending]), "lord-z", "x", BLEND, tmp_path / "cand.blend")), patch.object(H, "integrate", side_effect=ok_integrate), \
         patch.object(H.FIN, "run_repair", side_effect=AssertionError("no writer may run on resume")), patch.object(H, "_single_flight") as sf:
        sf.return_value.__enter__.return_value = None
        res = H.resume_integration(_ctx(tmp_path), DID)
    assert res["status"] == "done" and res["successor_avatar"] == "lord-z-ship-z9z" and calls == [(str(out), "z9z", "albedo_despeckle")]


# ---- F2: outcomes come from matched documents only -----------------------------------------------------------------------------------------------------------------------------------
def _doc(tmp, name, sha, obligation, findings, mode="standard", views=("rest_front",)):
    d = tmp / "builds" / "_missions" / "lord-z" / "inspections"
    d.mkdir(parents=True, exist_ok=True)
    p = d / ("inspection-%s.json" % name)
    p.write_text(json.dumps({"schema": "af-inspection/1", "candidate_sha256": sha, "obligation": obligation, "mode": mode,
                             "views": [{"view": v, "verdict": "DEFECT" if findings else "CLEAN", "findings": [{"category": "CONFIRMED_DEFECT", "defect": DID} for _ in range(findings)]} for v in views]}), encoding="utf-8")
    return p


def test_an_unrelated_document_cannot_turn_worse_into_improved(tmp_path):
    _doc(tmp_path, "1-parent", PARENT, "face_neutral|appearance", 2)
    _doc(tmp_path, "2-output", BLEND, "face_neutral|appearance", 4)
    _doc(tmp_path, "3-unrelated", BLEND, "collar|appearance", 0)                                   # later, about something else, zero findings
    events = []
    row = _row([{"outcome": "unverified", "output_sha256": BLEND, "method": "m", "hypothesis_rev": "one"}])
    with patch.object(CV, "finding_resolves_to", side_effect=lambda repo, doc, f: f.get("defect")), patch.object(H, "_parent_sha", return_value=PARENT), \
         patch.object(RC, "append_event", side_effect=lambda ev, **kw: events.append(ev) or {"id": "e"}):
        assert H.record_outcome(tmp_path, row, BLEND, {"lineage": "synthetic"}) == "worse"
    rec = events[0]["attempt"]
    assert rec["outcome"] == "worse" and rec["parent_sha256"] == PARENT and rec["pairs"][0]["before"] == 2 and rec["pairs"][0]["now"] == 4
    assert {e["role"] for e in rec["evidence"]} == {"parent_doc", "output_doc"} and all(e["sha256"] for e in rec["evidence"])


def test_no_matched_pair_is_unknown_and_records_nothing(tmp_path):
    _doc(tmp_path, "2-output", BLEND, "face_neutral|appearance", 0)
    _doc(tmp_path, "9-wrong-parent", "e" * 64, "face_neutral|appearance", 3)                       # some other candidate is not the parent
    _doc(tmp_path, "4-parent-other-mode", PARENT, "face_neutral|appearance", 3, mode="adversarial")   # the parent in another mode does not pair with the output's standard look
    events = []
    row = _row([{"outcome": "unverified", "output_sha256": BLEND, "method": "m", "hypothesis_rev": "one"}])
    with patch.object(CV, "finding_resolves_to", side_effect=lambda repo, doc, f: f.get("defect")), patch.object(H, "_parent_sha", return_value=PARENT), \
         patch.object(RC, "append_event", side_effect=lambda ev, **kw: events.append(ev)):
        assert H.record_outcome(tmp_path, row, BLEND, {"lineage": "synthetic"}) == "unknown"
    assert events == []
    pairs, missing = H.matched_pairs(tmp_path, row, BLEND, PARENT)
    assert pairs == [] and any(m["parent"] and m["mode"] == "standard" for m in missing)


def test_a_matched_clean_pair_records_improved_and_a_missing_view_does_not_pair(tmp_path):
    _doc(tmp_path, "1-parent", PARENT, "face_neutral|appearance", 2)
    _doc(tmp_path, "2-output", BLEND, "face_neutral|appearance", 0)
    _doc(tmp_path, "3-output-adv-no-view", BLEND, "face_neutral|appearance", 5, mode="adversarial", views=("rest_side",))
    _doc(tmp_path, "4-parent-adv", PARENT, "face_neutral|appearance", 0, mode="adversarial")
    events = []
    row = _row([{"outcome": "unverified", "output_sha256": BLEND, "method": "m", "hypothesis_rev": "one"}])
    with patch.object(CV, "finding_resolves_to", side_effect=lambda repo, doc, f: f.get("defect")), patch.object(H, "_parent_sha", return_value=PARENT), \
         patch.object(RC, "append_event", side_effect=lambda ev, **kw: events.append(ev) or {"id": "e"}):
        assert H.record_outcome(tmp_path, row, BLEND, {"lineage": "synthetic"}) == "improved"
    assert [(p["mode"], p["before"], p["now"]) for p in events[0]["attempt"]["pairs"]] == [("standard", 2, 0)]


# ---- F3: a missing parent baseline is a prerequisite, never an empty regression list -----------------------------------------------------------------------------------------------
def test_a_missing_parent_pass_is_a_required_regression_and_blocks_rebinding(tmp_path):
    cur = tmp_path / "builds" / "_avatar" / "succ" / "regression" / "dump"
    (cur / "dump").mkdir(parents=True)
    (cur / "garment.json").write_text("{}", encoding="utf-8")
    (cur / "dump" / "crouch_driven_V.f32").write_bytes(b"")
    with patch.object(H, "parent_avatar", return_value="parent"), patch.object(CM, "crouch_metrics", return_value={"metrics": {}, "guards": {}}):
        after, before, regs = H.measure_cloth(tmp_path, {"avatar_id": "succ"}, {}, None)
    assert before is None and regs and regs[0][0] == H.NO_BASELINE and H.baseline_missing(regs)
    with patch.object(H, "parent_avatar", return_value=None), patch.object(CM, "crouch_metrics", return_value={"metrics": {}, "guards": {}}):
        assert H.measure_cloth(tmp_path, {"avatar_id": "succ"}, {}, None)[2] == []                   # a ROOT candidate has nothing to regress against
    # the integration path: a successor whose parent has no baseline is built but NOT rebound; the baseline is asked for
    events = []
    out = tmp_path / "a.blend"
    out.write_bytes(b"x")
    last = {"outcome": "unverified", "output_sha256": H._sha(out), "method": "m", "hypothesis_rev": "one", "fingerprint": "fp"}
    with _patch_candidate(tmp_path), patch.object(H, "integrate", return_value={"avatar_id": "lord-z-ship-y", "fbx": str(out), "blend_sha256": SUCC, "stages": "s", "regressions": [(H.NO_BASELINE, "lord-z-ship-y", "lord-z-ship-x")]}), \
         patch.object(RC, "append_event", side_effect=lambda ev, **kw: events.append(ev) or {"id": "e"}):
        res = H._integrate_and_record(tmp_path, {}, _ctx(tmp_path)["spec"], _row([last]), last, str(out), DID, {"method": "m", "plan_entry": 0}, {"status": "done", "detail": "ran", "produced": []})
    assert res["status"] == "needs_engineering" and res["defect_id"] == DID + "|measure" and "successor_avatar" not in res
    assert events[-1]["attempt"]["stage"] == "integrated_unmeasured" and events[-1]["attempt"]["successor_avatar"] == "lord-z-ship-y" and events[-1]["attempt"]["outcome"] == "unverified"
    # and a measured regression is rejected (recorded worse), a matched acceptable result continues
    with _patch_candidate(tmp_path), patch.object(H, "integrate", return_value={"avatar_id": "lord-z-ship-y", "fbx": str(out), "blend_sha256": SUCC, "stages": "s", "regressions": [("inside-body fraction in crouch", 0.07, 0.06)]}), \
         patch.object(RC, "append_event", side_effect=lambda ev, **kw: events.append(ev) or {"id": "e"}):
        res = H._integrate_and_record(tmp_path, {}, _ctx(tmp_path)["spec"], _row([last]), last, str(out), DID, {"method": "m"}, {"status": "done", "detail": "ran", "produced": []})
    assert "successor_avatar" not in res and events[-1]["attempt"]["outcome"] == "worse"
    with _patch_candidate(tmp_path), patch.object(H, "integrate", return_value={"avatar_id": "lord-z-ship-y", "fbx": str(out), "blend_sha256": SUCC, "stages": "s", "regressions": []}):
        res = H._integrate_and_record(tmp_path, {}, _ctx(tmp_path)["spec"], _row([last]), last, str(out), DID, {"method": "m"}, {"status": "done", "detail": "ran", "produced": []})
    assert res["successor_avatar"] == "lord-z-ship-y"


def test_the_pending_guard_waits_for_the_baseline_of_an_unmeasured_successor():
    last = {"outcome": "unverified", "output_sha256": SUCC, "stage": "integrated_unmeasured", "successor_avatar": "lord-z-ship-y", "method": "m"}
    res = H._pending(last, BLEND, DID)
    assert res["status"] == "needs_engineering" and res["defect_id"] == DID + "|measure"


# ---- F4: a missing capability is coding work with code ownership; a registered module is what the mission calls -----------------------------------------------------------------------
def test_a_missing_adapter_kind_becomes_a_capability_assignment_not_a_plan(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    briefs = []
    with _patch_candidate(tmp_path), patch.object(EW, "run", side_effect=lambda repo, b: briefs.append(b) or {"status": "failed", "detail": "not now"}):
        res = H.engineer(_ctx(tmp_path, did="toggle:anklets|toggle"))
        res2 = H.engineer(_ctx(tmp_path, did="lz-collar-profile|fidelity"))
    assert res["status"] == "failed" and briefs[0]["id"] == "cap-toggle"
    assert "tools/phase/lord_z_measure_toggle.py" in briefs[0]["owner_paths"] and "tests/unit/phase/test_lord_z_measure_toggle.py" in briefs[0]["owner_paths"] and H.REGISTRY in briefs[0]["owner_paths"]
    assert "probe-adapter" in briefs[0]["acceptance"] and "repair-plans.json" not in " ".join(briefs[0]["owner_paths"])
    assert briefs[1]["id"] == "cap-fidelity" and "tools/phase/fidelity_compare.py" in briefs[1]["owner_paths"] and "af-fidelity/1" in briefs[1]["deliverable"]
    assert res2["status"] == "failed"


def test_a_registered_module_adapter_is_probed_and_used_by_measure(tmp_path, monkeypatch):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    (tmp_path / "fake_toggle_adapter.py").write_text("def measure(repo, spec, cfg):\n    return ['%s']\n" % (tmp_path / 'toggle.json').as_posix(), encoding="utf-8")
    (tmp_path / "toggle.json").write_text("{}", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    reg = tmp_path / H.REGISTRY
    reg.write_text(json.dumps({"schema": "af-mission-adapters/1", "adapters": {}, "modules": {"toggle": "fake_toggle_adapter:measure"}}), encoding="utf-8")
    ok, why = H.probe_adapter(tmp_path, "toggle")
    assert ok, why
    assert H.probe_adapter(tmp_path, "nothing")[0] is False
    with _patch_candidate(tmp_path):
        assert H.measure(_ctx(tmp_path, did="toggle:anklets|toggle"))["status"] == "needs_engineering"           # registered but not audited: INACTIVE
        res = H.engineer(_ctx(tmp_path, did="toggle:anklets|toggle"))                                                # the audit runs it on the candidate and activates it
    assert res["status"] == "done" and json.loads(reg.read_text(encoding="utf-8"))["adapters"]["toggle"]["active"] and json.loads(reg.read_text(encoding="utf-8"))["adapters"]["toggle"]["function"] == "fake_toggle_adapter:measure"
    with _patch_candidate(tmp_path):
        assert H.measure(_ctx(tmp_path, did="toggle:anklets|toggle"))["status"] == "done"
    assert H.probe_adapter(tmp_path, "toggle")[0] is False                                                            # an assignment that activated the adapter itself is refused


def test_a_reference_match_defect_needs_the_fidelity_capability_not_a_plan(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    row = _row([], did="lz-collar-profile", crit={"text": "t", "inspection": True, "obligation": "collar|appearance", "views": ["rest_collar_front"], "reference_match": True})
    with _patch_candidate(tmp_path), patch.object(DI, "inventory", return_value={"defects": [row]}):
        res = H.verify(_ctx(tmp_path, did="lz-collar-profile"))
    assert res["status"] == "needs_engineering" and res["defect_id"] == "lz-collar-profile|fidelity"


# ---- matched views per obligation; legacy attempts that already became a candidate; an executed hypothesis is not re-run on the successor ------------------------------------------------
def test_criterion_views_spanning_two_obligations_match_per_obligation(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    crit = {"text": "t", "inspection": True, "obligation": "m|appearance", "obligations": ["m|appearance", "mc|appearance"], "views": ["aa_mouth", "aa_mouthclose"]}
    row = _row([{"outcome": "unverified", "output_sha256": BLEND, "method": "m", "hypothesis_rev": "one"}], crit=crit)
    _doc(tmp_path, "1-parent", PARENT, "m|appearance", 1, views=("aa_mouth",))
    _doc(tmp_path, "2-output", BLEND, "m|appearance", 0, views=("aa_mouth",))
    with patch.object(CV, "obligations", return_value=([{"id": "m|appearance", "needs": {"views": ["aa_mouth"]}}, {"id": "mc|appearance", "needs": {"views": ["aa_mouthclose"]}}], None)):
        pairs, missing = H.matched_pairs(tmp_path, row, BLEND, PARENT)
    assert [(p["obligation"], p["mode"]) for p in pairs] == [("m|appearance", "standard")]           # the mouth documents hold the mouth view; the mouth-close obligation is simply missing, not a mismatch
    assert any(m["obligation"] == "mc|appearance" for m in missing)


def test_a_legacy_attempt_that_became_a_candidate_is_evaluated_not_reintegrated(tmp_path):
    ship = tmp_path / "avatar-projects" / "lord-z" / "ship"
    ship.mkdir(parents=True)
    (tmp_path / "avatar-projects" / "lord-z" / "repair-plans.json").write_text(json.dumps({"plans": {}}), encoding="utf-8")
    (ship / "SHIP-CANDIDATE-z1.json").write_text(json.dumps({"current_sha256": PARENT, "succeeds": {"current_sha256": "9" * 64}}), encoding="utf-8")
    (ship / "SHIP-CANDIDATE-z2.json").write_text(json.dumps({"current_sha256": BLEND, "succeeds": {"current_sha256": PARENT}}), encoding="utf-8")
    _doc(tmp_path, "0-grand", "9" * 64, "face_neutral|appearance", 3)
    _doc(tmp_path, "1-parent", PARENT, "face_neutral|appearance", 1)
    events = []
    legacy = {"outcome": "unverified", "output_sha256": PARENT, "method": "old", "hypothesis_rev": "h1", "candidate_sha256": "9" * 64, "fingerprint": "fp-old"}
    rows = iter([(_row([legacy]), "lord-z", "z2", BLEND, tmp_path / "c.blend"), (_row([legacy, {"outcome": "improved", "output_sha256": PARENT, "method": "old", "hypothesis_rev": "h1"}]), "lord-z", "z2", BLEND, tmp_path / "c.blend")])
    with patch.object(H, "_candidate", return_value=("lord-z", "z2", BLEND, tmp_path / "c.blend")), patch.object(H, "_row", side_effect=lambda *a: next(rows)), \
         patch.object(CV, "finding_resolves_to", side_effect=lambda repo, doc, f: f.get("defect")), patch.object(RC, "append_event", side_effect=lambda ev, **kw: events.append(ev) or {"id": "e"}), \
         patch.object(H, "_jload", side_effect=lambda p, default=None: json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else default):
        res = H._prepare(_ctx(tmp_path, avatar="lord-z-ship-z2"))
    assert events and events[0]["attempt"]["outcome"] == "improved" and events[0]["attempt"]["output_sha256"] == PARENT and events[0]["attempt"]["parent_sha256"] == "9" * 64
    assert res["status"] == "needs_engineering" and "no unexecuted plan entry" in res["detail"]           # evaluated, then the plan loop ran (nothing to run): never |integrate for an output that is already a candidate


def test_an_executed_hypothesis_is_not_rerun_on_the_successor(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    plan = {"method": "m", "item_class": "x", "defect_kind": "y", "hypothesis_rev": "h1", "spec": {"blend": "{candidate_blend}", "out_blend": "{out_blend}", "report": "{report}"}}
    (tmp_path / "avatar-projects" / "lord-z" / "repair-plans.json").write_text(json.dumps({"plans": {DID: [plan]}}), encoding="utf-8")
    done = {"outcome": "improved", "output_sha256": PARENT, "method": "m", "hypothesis_rev": "h1", "fingerprint": "fp-on-the-parent"}
    runs = []
    with _patch_candidate(tmp_path), patch.object(H, "_row", return_value=(_row([done]), "lord-z", "x", BLEND, tmp_path / "cand.blend")), patch.object(H.FIN, "repair_fingerprint", return_value="fp-on-the-successor"), \
         patch.object(H.FIN, "run_repair", side_effect=lambda repo, job: runs.append(job)), patch.object(H, "_jload", side_effect=lambda p, default=None: json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).is_file() else ({"implemented": {}} if "repair-methods" in str(p) else default)):
        res = H._prepare(_ctx(tmp_path))
    assert runs == [] and res["status"] == "needs_engineering"


def test_a_pair_is_compared_on_the_views_both_documents_examined_and_records_the_rest(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    crit = {"text": "t", "inspection": True, "obligation": "m|appearance", "views": ["aa_mouth", "oh_mouth", "ih_mouth"]}
    row = _row([{"outcome": "unverified", "output_sha256": BLEND, "method": "m", "hypothesis_rev": "one"}], crit=crit)
    _doc(tmp_path, "1-parent", PARENT, "m|appearance", 2, views=("aa_mouth",))                            # the older capture had fewer views
    _doc(tmp_path, "2-output", BLEND, "m|appearance", 1, views=("aa_mouth", "oh_mouth", "ih_mouth"))      # 1 finding on EACH of three views
    with patch.object(CV, "obligations", return_value=([{"id": "m|appearance", "needs": {"views": ["aa_mouth", "oh_mouth", "ih_mouth"]}}], None)), patch.object(CV, "finding_resolves_to", side_effect=lambda repo, doc, f: f.get("defect")):
        pairs, missing = H.matched_pairs(tmp_path, row, BLEND, PARENT)
    assert len(pairs) == 1 and pairs[0]["views_compared"] == ["aa_mouth"] and pairs[0]["views_not_compared"] == ["ih_mouth", "oh_mouth"]
    assert pairs[0]["before"] == 2 and pairs[0]["now"] == 1                                                  # counted on the compared view only, not on views the parent never had


def test_an_inconclusive_view_the_defect_does_not_name_does_not_block_its_verdict(tmp_path):
    """The closed-lips close-up (PP) could not be judged; the tongue's own views were examined and clean of it in both looks: the tongue is judged (and the capture request for the obligation still stands)."""
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    crit = {"text": "t", "inspection": True, "obligation": "mc|appearance", "views": ["aa_mouthclose"]}
    row = _row([{"outcome": "unverified", "output_sha256": BLEND, "method": "m", "hypothesis_rev": "one"}], crit=crit)
    d = tmp_path / "builds" / "_missions" / "lord-z" / "inspections"
    d.mkdir(parents=True)
    docs = {}
    for mode in ("standard", "adversarial"):
        p = d / ("inspection-%s.json" % mode)
        p.write_text(json.dumps({"schema": "af-inspection/1", "candidate_sha256": BLEND, "obligation": "mc|appearance", "mode": mode, "views": [
            {"view": "aa_mouthclose", "verdict": "CLEAN", "findings": []}, {"view": "PP_mouthclose", "verdict": "INCONCLUSIVE", "findings": [{"category": "CAPTURE_FAILURE", "symptom": "framed too close"}]}]}), encoding="utf-8")
        docs[mode] = str(p)
    closures = []
    with _patch_candidate(tmp_path), patch.object(DI, "inventory", return_value={"defects": [row]}), \
         patch.object(H, "inspect", side_effect=lambda ctx: {"status": "needs_engineering", "defect_id": "mc|appearance", "detail": "capture inadequate", "produced": [docs[ctx["spec"]["mode"]]]}), \
         patch.object(CV, "view_passes_for", side_effect=lambda repo, doc, v, did: v["verdict"] == "CLEAN"), patch.object(H, "record_outcome", return_value="unknown"), \
         patch.object(H.FIN, "record_repair_result", side_effect=lambda repo, ev: closures.append(ev)):
        res = H.verify(_ctx(tmp_path))
    assert res["status"] == "done" and closures and closures[0]["defect_id"] == DID
    # but an INCONCLUSIVE view the defect DOES name blocks it
    crit2 = dict(crit, views=["PP_mouthclose"])
    row2 = _row([], crit=crit2)
    with _patch_candidate(tmp_path), patch.object(DI, "inventory", return_value={"defects": [row2]}), \
         patch.object(H, "inspect", side_effect=lambda ctx: {"status": "needs_engineering", "defect_id": "mc|appearance", "detail": "capture inadequate", "produced": [docs[ctx["spec"]["mode"]]]}), \
         patch.object(CV, "view_passes_for", side_effect=lambda repo, doc, v, did: v["verdict"] == "CLEAN"):
        res2 = H.verify(_ctx(tmp_path))
    assert res2["status"] == "needs_engineering" and res2["defect_id"] == "mc|appearance"
