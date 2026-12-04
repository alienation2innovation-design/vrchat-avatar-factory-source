"""The repair loop's decisions are the PRODUCTION decisions (c971): a full replay's qualification is repair_cycle.stage_status over the complete stage-defined inventory with the visual review read from the registry for the replay's exact candidate bytes;
a repair step is judged by repair_cycle.decide and retained in the history; a full replay is refused until the complete local checks were accepted for exactly its invocation and code; every revision is disclosed in the allowance ledger.
Saved evidence: the committed m15 / m16 replay reports and the committed visual registry.  Synthetic evidence: tmp registries, differently proportioned and posed fixtures.  Nothing here runs another avatar."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tests.unit.pipeline import test_visual_review as TVR
from tests.unit.pipeline.test_visual_review import approved_references      # noqa: F401  (autouse fixture)
from tests.unit.pipeline.test_trousers_full_replay import _qualified_full_report
from tests.unit.pipeline.test_fit_ops import POSES, ellipsoid, pose
from tools.phase import local_checks as LC, repair_cycle as RC, repair_launch_gate as RLG, repair_step as RS, s6t_checks as CK, trousers_full_replay as FULL, visual_review as VR
from tools.phase import postfit_replay_acceptance as PRA, repair_bound as RB

REPO = Path(__file__).resolve().parents[3]
EVID = REPO / "docs/r14/evidence/f4/support-trace"


def _sha_report(report, sha):
    """Re-bind a synthetic qualified report to a candidate whose bytes the registry fixtures know."""
    text = json.dumps(report).replace("a" * 64, sha)
    return json.loads(text)


def _review_all(tmp_path, monkeypatch, cand=TVR.CAND):
    monkeypatch.setattr(TVR, "LIN", CK.VISUAL_LINEAGE)
    for v in VR.REQUIRED_VIEWS:
        TVR._review(tmp_path, v, cand=cand)


# ---- the replay's qualification IS stage_status -----------------------------------------------------------------------------------------------------------------------------------------------------------
def test_a_replay_with_every_number_green_is_qualified_only_with_a_review_of_its_exact_bytes(tmp_path, monkeypatch):
    report = _sha_report(_qualified_full_report(), TVR.CAND)
    assert FULL.assess(report, tmp_path)["qualified_for_attempt"] is False                       # nobody looked
    _review_all(tmp_path, monkeypatch)
    a = FULL.assess(report, tmp_path)
    assert a["qualified_for_attempt"] is True and a["stage_status"]["overall"] == "QUALIFIED_FOR_ATTEMPT" and a["stage_status"]["gary_approval"] == "NOT_GRANTED"
    assert set(a["stage_status"]["later_stage_pending"]) == set(PRA.LATER_STAGE)                  # later stages stay pending, never implied
    other = _sha_report(_qualified_full_report(), TVR.NEXT)                                       # the same numbers on other bytes: the review does not carry over
    assert FULL.assess(other, tmp_path)["qualified_for_attempt"] is False


def test_a_serious_visible_defect_blocks_a_replay_whose_numbers_all_pass(tmp_path, monkeypatch):
    report = _sha_report(_qualified_full_report(), TVR.CAND)
    _review_all(tmp_path, monkeypatch)
    TVR._obs(tmp_path, "front")
    a = FULL.assess(report, tmp_path)
    assert a["geometry_qualified"] is True and a["qualified_for_attempt"] is False and a["stage_status"]["overall"] == "BLOCKED_VISIBLE_DEFECT"


def test_t12_and_every_other_required_gate_are_in_the_inventory_and_a_missing_one_is_unmeasured_not_a_pass(tmp_path, monkeypatch):
    _review_all(tmp_path, monkeypatch)
    assert "T12_crotch_profile" in PRA.REQUIRED
    failing = _sha_report(_qualified_full_report(), TVR.CAND)
    failing["measurements"]["gates"]["T12_crotch_profile"] = False
    failing["measurements"]["T12_crotch_profile"] = {"pass": False, "status": "FAIL", "join_z_m": 0.8162}
    a = FULL.assess(failing, tmp_path)
    assert a["qualified_for_attempt"] is False and a["failed_required_gates"] == ["T12_crotch_profile"] and a["stage_status"]["failed_gates"] == ["T12_crotch_profile"]
    for gate in PRA.REQUIRED:                                                                    # dropping ANY required gate from the evidence can never qualify (review present)
        missing = _sha_report(_qualified_full_report(), TVR.CAND)
        missing["measurements"]["gates"].pop(gate)
        r = FULL.assess(missing, tmp_path)
        assert r["qualified_for_attempt"] is False, gate
        assert r["stage_status"]["unmeasured_gates"] == [gate]


@pytest.mark.parametrize("tag, geometry_ok, failed", [("m15", True, []), ("m16", False, ["T12_crotch_profile"])])
def test_the_saved_m15_and_m16_replays_cannot_qualify_automatically(tag, geometry_ok, failed):
    """m15 passed every number and still carries the registry's open serious observations; m16 fails T12 AND carries them.  Both against the COMMITTED registry; no human step is involved."""
    report = json.loads((EVID / ("full-replay-%s.json" % tag)).read_text(encoding="utf-8"))
    a = FULL.assess(report)
    assert a["geometry_qualified"] is geometry_ok and a["failed_required_gates"] == failed
    assert a["qualified_for_attempt"] is False
    assert a["stage_status"]["overall"] == "BLOCKED_VISIBLE_DEFECT" and a["stage_status"]["automated_visual"] == "BLOCKED"
    assert a["stage_status"]["candidate_sha256"] == report["candidate_in_memory_sha256"]
    assert a["stage_status"]["gary_approval"] == "NOT_GRANTED"


def test_the_launch_gate_reads_the_same_decision_and_ignores_a_saved_success_summary(tmp_path):
    report = json.loads((EVID / "full-replay-m15.json").read_text(encoding="utf-8"))
    forged = copy.deepcopy(report)
    forged["qualification"] = {"qualified_for_attempt": True, "problems": []}                   # the saved summary of the m15 report said True on the numbers
    assert FULL.assess(forged)["qualified_for_attempt"] is False


# ---- the retained history: method choice, decision, ledger -------------------------------------------------------------------------------------------------------------------------------------------------
def _rec(sha, **gate_overrides):
    """A complete synthetic measurement record (every required gate measured) for candidate bytes `sha`."""
    m = _qualified_full_report()["measurements"]
    m["candidate"] = {"npz_sha256": sha, "derivation_sha256": "b" * 64}
    m["T5_fidelity"]["candidate"] = {"sha256": sha}
    for g, ok in gate_overrides.items():
        m["gates"][g] = ok
        key = "T4_push" if g == "T4_push_cap" else g
        m[key] = {"pass": ok, "status": "PASS" if ok else "FAIL", "samples": 1} if g != "T2_cuff_rings" else m[key]
    return m


def _ledger_repo(tmp_path):
    disp = {"schema": "af-repair-disposition/1"}
    c = tmp_path / "contracts" / "pipeline"
    c.mkdir(parents=True)
    (c / "repair-ledger-binding.json").write_text(json.dumps({"schema": RLG.SCHEMA, "bindings": [{
        "avatar_id": "lord-z", "product": "lord-z", "component": "trousers", "lineage": "L", "ledger_id": "f-series", "writer_scripts": ["tools/phase/s6t_run.py"], "local_repairs_max": 2, "route_reconsiderations_max": 1,
        "baseline_seq": None, "store": "builds/_work/repair-ledgers/lord-z/trousers.jsonl", "disposition": {"path": "docs/disp.json", "logical_key": "k"}, "preconditions": [],
        "revision_evidence_globs": ["ev/full-replay-*.json"]}]}), encoding="utf-8")
    (tmp_path / "ev").mkdir()
    return tmp_path


def _evidence(tmp_path, name, content=b"{}"):
    p = tmp_path / "ev" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(content)
    return str(p.relative_to(tmp_path)).replace("\\", "/")


def _stat(p95):
    return {"fine3mm_p95": p95, "p95": 1.0}


def _step(tmp_path, label, sha, regions, **kw):
    ev = _evidence(tmp_path, label + ".json", label.encode())
    base = dict(product="lord-z", component="trousers", lineage="L", label=label, kind="local_candidate", rec=_rec(sha), regions=regions, targets=("hip",), evidence=[ev], repo=tmp_path)
    base.update(kw)
    return RS.record_step(**base)


def test_the_first_step_is_the_baseline_and_a_gate_it_breaks_rolls_the_next_back(tmp_path):
    _ledger_repo(tmp_path)
    a = _step(tmp_path, "a", "1" * 64, {"hip": _stat(0.60)}, ledger=False)
    assert a["decision"] == "BASELINE" and a["numeric_readiness"] == "PASS" and a["gary_approval"] == "NOT_GRANTED"
    better = _step(tmp_path, "b", "2" * 64, {"hip": _stat(0.40)}, ledger=False, parent="a")
    assert better["decision"] == "ACCEPT_AS_BEST"
    breaks = _step(tmp_path, "c", "3" * 64, {"hip": _stat(0.30)}, ledger=False, parent="b", rec=_rec("3" * 64, T12_crotch_profile=False))      # smoother, but T12 fails: the m16 situation
    assert breaks["decision"] == "ROLLBACK" and breaks["failed_gates"] == ["T12_crotch_profile"] and any("T12_crotch_profile" in r for r in breaks["reasons"])
    assert RS.best_step(RS.read(tmp_path), "trousers", product="lord-z", lineage="L")["label"] == "b"                                                                          # the best stays the last ACCEPTED step
    useless = _step(tmp_path, "d", "4" * 64, {"hip": _stat(0.399)}, ledger=False, parent="b")
    assert useless["decision"] == "ROLLBACK" and any("no target region improved" in r for r in useless["reasons"])


def test_a_gate_absent_from_the_measurement_is_recorded_unmeasured_and_blocks_the_replay(tmp_path):
    rec = _rec("5" * 64)
    rec["gates"].pop("T12_crotch_profile")
    ev = _evidence(tmp_path, "x.json")
    before = RS.read(tmp_path)
    # an absent gate is UNMEASURED (None), never True: the step records numeric_readiness UNMEASURED and cannot satisfy a replay's readiness
    row = RS.record_step(product="lord-z", component="trousers", lineage="L", label="x", kind="local_candidate", rec=rec, regions={"hip": _stat(0.5)}, targets=("hip",), evidence=[ev], repo=tmp_path, ledger=False)
    assert before == [] and row["numeric_readiness"] == "UNMEASURED" and row["unmeasured_gates"] == ["T12_crotch_profile"]
    assert any("not numerically ready" in p for p in RS.replay_readiness("trousers", "fp", "cd", tmp_path, product="lord-z", lineage="L"))


def test_methods_come_from_the_policy_by_item_class_and_are_never_repeated(tmp_path):
    policy = json.loads((REPO / RS.POLICY).read_text(encoding="utf-8"))
    with pytest.raises(RC.MethodProposed):                                                    # the shipped policy names methods that have no executor yet: reported, never chosen
        RS.choose_method("trousers", "cloth", "CRUMPLE", tmp_path, policy, product="lord-z", lineage="L")
    policy["implemented"] = {m: "tools.phase.repair_cycle:next_method" for m in policy["implemented"]}       # history-based selection is tested with every method executable
    ev = _evidence(tmp_path, "m.json")
    def tried(method):
        RS.record_step(product="lord-z", component="trousers", lineage="L", label=method, kind="local_candidate", rec=_rec(hashlib.sha256(method.encode()).hexdigest()), regions={"hip": _stat(0.5)}, targets=("hip",), method=method,
                       defect_kind="CRUMPLE", evidence=[ev], repo=tmp_path, ledger=False)
    assert RS.choose_method("trousers", "cloth", "CRUMPLE", tmp_path, policy, product="lord-z", lineage="L") == "relax_displacement_field"
    tried("relax_displacement_field")
    assert RS.choose_method("trousers", "cloth", "CRUMPLE", tmp_path, policy, product="lord-z", lineage="L") == "outlier_relax"
    tried("outlier_relax")
    tried("membrane_fair")
    tried("projection_to_source")
    with pytest.raises(RC.MethodsExhausted):
        RS.choose_method("trousers", "cloth", "CRUMPLE", tmp_path, policy, product="lord-z", lineage="L")
    for m in ("relax_displacement_field", "outlier_relax", "rim_fair", "membrane_fair", "projection_to_source", "slit_preserving_decimation"):      # a rigid item is never offered a cloth operation
        assert m in policy["rigid_jewelry"]["forbidden"]
    seen = []
    while True:
        try:
            seen.append(RC.next_method(policy, "rigid_jewelry", "JOIN_HEIGHT", seen))
        except RC.MethodsExhausted:
            break
    assert seen == ["rigid_refit", "local_boolean_cleanup"]


def test_a_full_replay_is_refused_until_the_complete_local_checks_were_accepted_for_this_invocation_and_code(tmp_path):
    assert RS.replay_readiness("trousers", "fp", "cd", tmp_path, product="lord-z", lineage="L")[0].startswith("no local candidate has been measured")
    _step(tmp_path, "a", "1" * 64, {"hip": _stat(0.6)}, ledger=False, fingerprint="fp", code_digest="cd")
    assert RS.replay_readiness("trousers", "fp", "cd", tmp_path, product="lord-z", lineage="L") == []
    assert any("different invocation" in p for p in RS.replay_readiness("trousers", "other", "cd", tmp_path, product="lord-z", lineage="L"))
    assert any("different code" in p for p in RS.replay_readiness("trousers", "fp", "edited", tmp_path, product="lord-z", lineage="L"))
    _step(tmp_path, "b", "3" * 64, {"hip": _stat(0.3)}, ledger=False, rec=_rec("3" * 64, T12_crotch_profile=False), fingerprint="fp", code_digest="cd", parent="a")
    problems = RS.replay_readiness("trousers", "fp", "cd", tmp_path, product="lord-z", lineage="L")
    assert any("rolled back" in p for p in problems) and any("T12_crotch_profile" in p for p in problems)             # the m16 situation: the replay would have been refused


def test_the_cli_and_the_keeper_call_the_readiness_check(monkeypatch, tmp_path):
    import inspect
    assert "local_evidence_problems" in inspect.getsource(FULL.main)
    assert "local_evidence_problems" in (EVID / "replay_and_keep.py").read_text(encoding="utf-8")
    monkeypatch.setattr(FULL, "invocation_fingerprint", lambda kw: "fp")
    assert FULL.local_evidence_problems({"piece": "trousers"}, tmp_path)                         # an empty history refuses
    assert FULL.code_digest() == FULL.code_digest() and len(FULL.code_digest()) == 64


# ---- the allowance ledger ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def test_revisions_are_disclosed_in_the_ledger_without_resetting_or_consuming_the_allowance(tmp_path):
    repo = _ledger_repo(tmp_path)
    store = RB.AttemptStore(tmp_path / "builds" / "_work" / "repair-ledgers" / "lord-z" / "trousers.jsonl")
    b = RLG.load_binding(repo)["bindings"][0]
    before = RLG.status(b, repo, lambda: [], store)
    ev = _evidence(repo, "c3.json", b"c3")
    entry = {"path": ev, "sha256": hashlib.sha256(b"c3").hexdigest()}
    for rid, what in (("c3-v1", "uncapped rim smoothing"), ("c3-v2", "capped 3.0"), ("c3", "final")):                  # refinements under ONE candidate label are three revisions
        RLG.record_local_revision(revision_id=rid, label="c3", what=what, geometry_changing=True, evidence=[entry], authority="cycle", repo_root=repo, store=store)
    assert RLG.record_local_revision(revision_id="c3", label="c3", what="again", geometry_changing=True, evidence=[entry], authority="cycle", repo_root=repo, store=store) is None       # idempotent
    after = RLG.status(b, repo, lambda: [], store)
    assert after["local_revisions"]["total"] == 3 and after["local_revisions"]["geometry_changing"] == 3 and after["local_revisions"]["counted_against_cap"] == 0
    for k in ("local_used", "local_cap", "local_remaining", "cycle_index", "ledger_id", "route_used"):
        assert after[k] == before[k]                                                                                    # no reset, no consumption: the hold stays what it was
    with pytest.raises(RLG.LaunchRefused):
        RLG.record_local_revision(revision_id="x", label="x", what="x", geometry_changing=True, evidence=[{"path": ev, "sha256": "0" * 64}], authority="cycle", repo_root=repo, store=store)      # evidence must match


def test_a_diagnostic_replay_report_with_no_ledger_record_holds_the_next_launch(tmp_path):
    repo = _ledger_repo(tmp_path)
    store = RB.AttemptStore()
    b = RLG.load_binding(repo)["bindings"][0]
    ev = _evidence(repo, "full-replay-m99.json", b"m99")
    s = RLG.status(b, repo, lambda: [], store)
    assert s["unreconciled_revision_evidence"] == ["ev/full-replay-m99.json"]
    with pytest.raises(RLG.LaunchRefused, match="no allowance-ledger record"):
        RLG.enforce("tools/phase/s6t_run.py", repo, lambda: [], store)
    RLG.record_local_revision(revision_id="replay-m99", label="m99", what="diagnostic replay", geometry_changing=True, evidence=[{"path": ev, "sha256": hashlib.sha256(b"m99").hexdigest()}], authority="test", repo_root=repo, store=store)
    assert RLG.status(b, repo, lambda: [], store)["unreconciled_revision_evidence"] == []


def test_every_committed_replay_report_is_reconciled_in_the_committed_manifest():
    """The committed manifest + history cover every full-replay report under the binding's glob (the real contracts; the real ledger store lives outside git and is checked by `repair_launch_gate status`)."""
    manifest = json.loads((REPO / "docs/r14/evidence/f4/ledger-reconciliation-2026-10-26.json").read_text(encoding="utf-8"))
    covered = {e["path"] for r in manifest["revisions"] for e in [{"path": p} for p in r["evidence"]]}
    covered |= {e["path"] for row in RS.read(REPO) for e in row["evidence"]}
    b = RLG.load_binding(REPO)["bindings"][0]
    reports = sorted(str(f.relative_to(REPO)).replace("\\", "/") for pat in b["revision_evidence_globs"] for f in REPO.glob(pat))
    assert reports and [r for r in reports if r not in covered] == []


# ---- shared behaviour on differently proportioned and posed fixtures (synthetic) -------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("prop", [(0.10, 0.07, 0.55), (0.22, 0.16, 0.30)])
@pytest.mark.parametrize("pz", POSES)
def test_the_step_decision_is_the_same_for_any_proportion_and_pose(prop, pz, tmp_path):
    """The region measure feeds the decision; a rigid motion of the candidate and its region must not change which step is accepted (the region is an input, not a Lord Z constant)."""
    V, F = ellipsoid(*prop, nu=120, nv=80)
    centre = V[np.argmax(V[:, 0])]
    R, t = POSES[pz]
    rad = 0.03 * max(prop) / 0.15 + 0.02
    rng = np.random.default_rng(3)
    d = V - V.mean(0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rough = V + d * rng.normal(0, 0.0004, len(V))[:, None]
    def regs(X):
        return RC.evaluate_regions(pose(X, pz), F, {"hip": {"centre": R @ centre + t, "radius_m": rad}})
    _ledger_repo(tmp_path)
    first = _step(tmp_path, "rough", "6" * 64, regs(rough), ledger=False)
    second = _step(tmp_path, "smooth", "7" * 64, regs(V), ledger=False, parent="rough")
    third = _step(tmp_path, "worse", "8" * 64, regs(rough), ledger=False, parent="smooth")
    assert (first["decision"], second["decision"], third["decision"]) == ("BASELINE", "ACCEPT_AS_BEST", "ROLLBACK")


# ---- local checks reproduce the replay (needs the saved scratch artifacts of m16; skipped where they are absent) --------------------------------------------------------------------------------
M16_PKL = Path("C:/Users/developer/AppData/Local/Temp/claude/cycle3/m16_artifacts.pkl")


@pytest.mark.skipif(not M16_PKL.is_file(), reason="m16 scratch artifacts not present")
def test_the_local_checks_reproduce_the_m16_replays_candidate_and_every_gate_including_t12():
    import io
    import pickle
    report = json.loads((EVID / "full-replay-m16.json").read_text(encoding="utf-8"))
    art = pickle.loads(M16_PKL.read_bytes())
    z = np.load(io.BytesIO(art["trousers.npz"]))
    rec = LC.measure(z["V"].astype(float), z["F"], report["receipt"]["fit"], report["receipt"], art, report["parameters"]["body_npz"])
    assert LC.candidate_sha(rec) == report["candidate_in_memory_sha256"]
    gates, not_true = LC.gates(rec)
    assert not_true == ["T12_crotch_profile"] and gates == FULL.required_gate_values(report["measurements"])[0]
    assert abs(LC.numbers(rec)["T12"]["join_z_m"] - 0.8162) < 1e-9
    assert LC.local_status(rec)["overall"] == "BLOCKED_VISIBLE_DEFECT"                                  # numeric FAIL and the committed registry's open serious observations
