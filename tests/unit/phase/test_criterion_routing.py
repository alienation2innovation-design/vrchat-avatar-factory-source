"""A defect's NAMED criterion goes to its own registered measurer (audit 2026-11-05 finding 7).  Before: a numeric criterion without an inspection flag always ended as 'needs engineering', and every
numeric clause was treated as a cloth figure.  External boundaries (inventory, candidate, evidence writer, closure store, repair path) are faked; no Unity, no worker."""
from unittest import mock

from factory.avatar import defect_inventory as DI, finish as FIN
from tools.phase import finish_evidence as FE
from tools.phase import lord_z_mission_handlers as H

SHA = "a" * 64
CALLS = []


def measure_zero(repo, spec, cfg, row):
    CALLS.append("zero")
    return {"metrics": {"hand_edges_over_3x_max": 0}, "tool": "fake gesture measure", "configuration": {"assembly_sha256": "1" * 64, "classes": {"model": "m"}}, "produced": ["gesture.json"]}


def measure_many(repo, spec, cfg, row):
    return {"metrics": {"hand_edges_over_3x_max": 31}, "tool": "fake gesture measure", "produced": []}


def measure_nothing(repo, spec, cfg, row):
    return {"metrics": {}, "tool": "fake", "produced": []}


def _run(crit, criteria, cfg=None):
    row = {"defect_id": "d-hand", "closure_criterion": crit, "component": "hands", "product": "lord-z", "lineage": "L", "reference_views": []}
    ctx = {"repo": ".", "spec": {"defect_id": "d-hand", "lineage": "L", "avatar_id": "lord-z-ship-t"}, "config": cfg or {}}
    events, written = [], []
    with mock.patch.object(H, "_candidate", return_value=("lord-z", "t", SHA, "cand.blend")), \
            mock.patch.object(DI, "inventory", return_value={"defects": [row]}), \
            mock.patch.object(H, "_registry", return_value={"adapters": {}, "criteria": criteria}), \
            mock.patch.object(H, "record_outcome", return_value="unknown"), \
            mock.patch.object(H, "prepare", return_value={"status": "done", "detail": "REPAIR PATH"}) as prep, \
            mock.patch.object(H, "measure_cloth", side_effect=AssertionError("a named criterion is not a cloth measurement")), \
            mock.patch.object(FE, "write_evidence", side_effect=lambda repo, out, **kw: written.append(kw) or {"path": "ev.json", "sha256": "e" * 64}), \
            mock.patch.object(FIN, "record_repair_result", side_effect=lambda repo, ev: events.append(ev)):
        res = H.verify(ctx)
    return res, events, written, prep


HAND = {"metric": "hand_edges_over_3x_max", "op": "<=", "value": 0}
HERE = "tests.unit.phase.test_criterion_routing:"


def test_a_satisfied_named_criterion_reaches_a_valid_closure_with_its_own_measurement():
    res, events, written, prep = _run(HAND, {"hand_edges_over_3x_max": HERE + "measure_zero"})
    assert res["status"] == "done" and "closure recorded" in res["detail"] and not prep.called
    assert len(events) == 1 and events[0]["event"] == "closure" and events[0]["candidate_sha256"] == SHA and events[0]["closure"]["measured"] == {"hand_edges_over_3x_max": 0}
    assert written[0]["measured"] == {"hand_edges_over_3x_max": 0} and written[0]["extra"]["configuration"]["classes"] == {"model": "m"}      # the evidence records the assembly it was measured on


def test_a_failed_named_criterion_stays_open_and_goes_to_its_repair_path():
    res, events, written, prep = _run(HAND, {"hand_edges_over_3x_max": HERE + "measure_many"})
    assert prep.called and res["detail"] == "REPAIR PATH" and events == [] and written == []
    res, events, written, prep = _run(HAND, {"hand_edges_over_3x_max": HERE + "measure_many"}, cfg={"verify_only": True})
    assert res["status"] == "failed" and "NOT met" in res["detail"] and not prep.called and events == []


def test_a_metric_nobody_measures_is_a_named_missing_check_not_a_pass_and_not_a_cloth_figure():
    res, events, written, prep = _run({"metric": "cuff_radial_clearance_mm", "op": "<=", "value": 4.0}, {"hand_edges_over_3x_max": HERE + "measure_zero"})
    assert res["status"] == "needs_engineering" and "no measurer is registered for cuff_radial_clearance_mm" in res["detail"] and events == []
    res, events, written, prep = _run(HAND, {"hand_edges_over_3x_max": "tests.unit.phase.test_criterion_routing:does_not_exist"})
    assert res["status"] == "needs_engineering" and events == []


def test_a_measurer_that_produces_no_figure_closes_nothing():
    res, events, written, prep = _run(HAND, {"hand_edges_over_3x_max": HERE + "measure_nothing"})
    assert res["status"] == "needs_engineering" and res["defect_id"] == "d-hand|measure" and events == [] and not prep.called


def test_every_clause_needs_its_own_measurer_and_one_measurer_runs_once():
    import importlib
    calls = importlib.import_module("tests.unit.phase.test_criterion_routing").CALLS      # the measurer is resolved by its registered module path, which may be another module object than this file
    calls.clear()
    crit = {"metric": "hand_edges_over_3x_max", "op": "<=", "value": 0, "all_of": [{"metric": "hand_edges_over_3x_max", "op": "<=", "value": 0}]}
    res, events, written, prep = _run(crit, {"hand_edges_over_3x_max": HERE + "measure_zero"})
    assert res["status"] == "done" and calls == ["zero"]
    crit = {"metric": "hand_edges_over_3x_max", "op": "<=", "value": 0, "all_of": [{"metric": "another_metric", "op": "<=", "value": 1}]}
    res, events, written, prep = _run(crit, {"hand_edges_over_3x_max": HERE + "measure_zero"})
    assert res["status"] == "needs_engineering" and "another_metric" in res["detail"] and events == []


def test_a_criterion_with_no_number_and_no_inspection_says_so():
    res, events, written, prep = _run({"text": "looks right"}, {})
    assert res["status"] == "needs_engineering" and "neither an inspection requirement nor a numeric clause" in res["detail"]
