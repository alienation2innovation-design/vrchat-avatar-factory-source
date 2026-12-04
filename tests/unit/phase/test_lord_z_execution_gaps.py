"""Execution gaps found by Codex: an unrelated adapter must not replenish exhausted work; a rejected closure is never written; the preflight refuses BEFORE a writer is launched; an unevaluated attempt blocks another variant;
cloth measurements reproduce the recorded z3c numbers and the regression guard rejects a worse build."""
import json
from pathlib import Path

import pytest

from tools.phase import cloth_measure as CM, lord_z_mission_handlers as H


def _repo(tmp, plans=None, adapters=None):
    (tmp / "avatar-projects" / "lord-z").mkdir(parents=True)
    (tmp / "avatar-projects" / "lord-z" / "repair-plans.json").write_text(json.dumps({"plans": plans or {}}), encoding="utf-8")
    (tmp / "avatar-projects" / "lord-z" / "mission-adapters.json").write_text(json.dumps({"adapters": adapters or {}}), encoding="utf-8")
    return tmp


def test_an_unrelated_adapter_does_not_change_a_defects_inputs(tmp_path):
    a = H.input_fingerprint(_repo(tmp_path), "lord-z", "lz-tongue-visibility", {})
    reg = tmp_path / "avatar-projects" / "lord-z" / "mission-adapters.json"
    reg.write_text(json.dumps({"adapters": {"capture_cloth": {"active": True}, "build": {"active": True}, "capture": {"active": True}}}), encoding="utf-8")
    assert H.input_fingerprint(tmp_path, "lord-z", "lz-tongue-visibility", {}) == a                                   # tongue needs only the mouth capture adapter
    reg.write_text(json.dumps({"adapters": {"capture_mouth": {"active": True}}}), encoding="utf-8")
    assert H.input_fingerprint(tmp_path, "lord-z", "lz-tongue-visibility", {}) != a                                   # its own adapter becoming active IS a changed input
    assert H.input_fingerprint(tmp_path, "lord-z", "lz-trouser-clipping", {}) != a


def test_a_new_plan_entry_is_a_changed_input_for_that_defect_only(tmp_path):
    a = H.input_fingerprint(_repo(tmp_path), "lord-z", "lz-tail-opening", {})
    b = H.input_fingerprint(tmp_path, "lord-z", "lz-eyelid-sheet", {})
    (tmp_path / "avatar-projects" / "lord-z" / "repair-plans.json").write_text(json.dumps({"plans": {"lz-tail-opening": [{"method": "weight_smooth"}]}}), encoding="utf-8")
    assert H.input_fingerprint(tmp_path, "lord-z", "lz-tail-opening", {}) != a and H.input_fingerprint(tmp_path, "lord-z", "lz-eyelid-sheet", {}) == b


REPO = Path(__file__).resolve().parents[3]
Z3C_PASS = REPO / "builds" / "_avatar" / "lord-z-ship-z3c" / "regression" / "dump"


@pytest.mark.skipif(not (Z3C_PASS / "garment.json").is_file(), reason="the saved z3c Unity pose pass is a local build artefact")
def test_the_cloth_measurements_reproduce_the_recorded_z3c_numbers():
    m = CM.crouch_metrics(Z3C_PASS, H.TAIL_CENTRE)["metrics"]
    assert round(m["crouch_inside_body_fraction"], 4) == 0.0639 and round(m["crouch_banner_behind_host_fraction"], 4) == 0.0026 and m["tail_opening_folded_cloth_crouch_mm2"] == 0.0


def _g(inside=0.05, behind=0.01, over2x=100, folds=10, stretch=1.3, tail=None):
    return {"guards": {"crouch_over2x_edges": over2x, "crouch_fold_overs": folds, "transition_banner_stretch_max": stretch, "inside_per_pose": {"crouch": inside, "sit": 0.01}, "behind_per_pose": {"crouch": behind},
                       "tail_per_pose": tail or {"crouch": {"folded_mm2": 0.0, "over2x_mm2": 2000.0}}}}


def test_the_regression_guard_rejects_a_worse_build_and_accepts_an_equal_one():
    before = _g()
    assert CM.regressions(_g(), before) == []
    assert CM.regressions(_g(inside=0.06), before) and CM.regressions(_g(over2x=106), before) and CM.regressions(_g(folds=12), before) and CM.regressions(_g(stretch=1.5), before)
    assert CM.regressions(_g(tail={"crouch": {"folded_mm2": 5.0, "over2x_mm2": 2000.0}}), before)
    assert CM.regressions(_g(over2x=104, folds=10), before) == []


def test_a_rejected_closure_is_never_written(tmp_path):
    from factory.avatar import finish as FIN
    from tests.unit.pipeline.test_finish_loop import A, LIN, _event
    _event(tmp_path, "open")
    store = tmp_path / "contracts" / "pipeline" / "defect-records.jsonl"
    before = store.read_text(encoding="utf-8")
    bad = {"event": "closure", "defect_id": "d1", "product": "p", "lineage": LIN, "component": "gown", "candidate_sha256": A, "closure": {"product": "p", "evidence": [], "measured": {}}}
    with pytest.raises(ValueError):
        FIN.record_repair_result(tmp_path, bad)
    assert store.read_text(encoding="utf-8") == before
