"""An INCONCLUSIVE / capture-failed observation is not a clean one (Codex, a33e8786): such views are excluded from a comparison, a partial comparison is recorded as partial and never as improved/unchanged, a regression on an observed
view is still worse, and VERIFY asks for the missing evidence."""
import json
from unittest.mock import patch

from factory.avatar import coverage as CV, defect_inventory as DI
from tools.phase import lord_z_mission_handlers as H, repair_cycle as RC
from tests.unit.phase.test_lord_z_feedback_loop import BLEND, PARENT, DID, _ctx, _patch_candidate, _row


def _doc2(tmp, name, sha, views, mode="standard", ob="m|appearance"):
    d = tmp / "builds" / "_missions" / "lord-z" / "inspections"
    d.mkdir(parents=True, exist_ok=True)
    p = d / ("inspection-%s.json" % name)
    out = []
    for v, verdict, n, cat in views:
        fs = [{"category": "CONFIRMED_DEFECT", "defect": DID} for _ in range(n)] if verdict == "DEFECT" else ([{"category": cat, "symptom": "x"}] if cat else [])
        out.append({"view": v, "verdict": verdict, "findings": fs})
    p.write_text(json.dumps({"schema": "af-inspection/1", "candidate_sha256": sha, "obligation": ob, "mode": mode, "views": out}), encoding="utf-8")
    return p


def _outcome(tmp, row, events):
    with patch.object(CV, "finding_resolves_to", side_effect=lambda repo, doc, f: f.get("defect")), patch.object(H, "_parent_sha", return_value=PARENT), \
         patch.object(CV, "obligations", return_value=([{"id": "m|appearance", "needs": {"views": ["a", "b"]}}], None)), \
         patch.object(RC, "append_event", side_effect=lambda ev, **kw: events.append(ev) or {"id": "e"}):
        return H.record_outcome(tmp, row, BLEND, {"lineage": "synthetic"})


def _row2(views):
    crit = {"text": "t", "inspection": True, "obligation": "m|appearance", "views": views}
    return _row([{"outcome": "unverified", "output_sha256": BLEND, "method": "m", "hypothesis_rev": "one"}], crit=crit)


def test_an_inconclusive_successor_view_cannot_make_two_findings_read_as_improved(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    row = _row2(["a"])
    _doc2(tmp_path, "1", PARENT, [("a", "DEFECT", 2, None)])
    _doc2(tmp_path, "2", BLEND, [("a", "INCONCLUSIVE", 0, "CAPTURE_FAILURE")])
    events = []
    assert _outcome(tmp_path, row, events) == "unknown"                                       # no view both looks observed: nothing to compare
    assert events == []
    with patch.object(CV, "obligations", return_value=([{"id": "m|appearance", "needs": {"views": ["a", "b"]}}], None)):
        pairs, missing = H.matched_pairs(tmp_path, row, BLEND, PARENT)
    assert pairs == [] and any(m.get("views_inconclusive") == ["a"] for m in missing)


def test_a_capture_failure_finding_on_a_view_marked_clean_still_counts_as_not_observed(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    row = _row2(["a"])
    _doc2(tmp_path, "1", PARENT, [("a", "DEFECT", 2, None)])
    _doc2(tmp_path, "2", BLEND, [("a", "CLEAN", 0, "CAPTURE_FAILURE")])
    assert _outcome(tmp_path, row, []) == "unknown"


def test_a_partial_comparison_is_recorded_as_partial_and_never_as_improved(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    row = _row2(["a", "b"])
    _doc2(tmp_path, "1", PARENT, [("a", "DEFECT", 2, None), ("b", "DEFECT", 1, None)])
    _doc2(tmp_path, "2", BLEND, [("a", "CLEAN", 0, None), ("b", "INCONCLUSIVE", 0, "CAPTURE_FAILURE")])      # a improved, b could not be judged
    events = []
    assert _outcome(tmp_path, row, events) == "partial"
    rec = events[0]["attempt"]
    assert rec["outcome"] == "unverified" and rec["stage"] == "partial_comparison"
    assert rec["pairs"][0]["views_compared"] == ["a"] and rec["pairs"][0]["views_not_compared"] == ["b"] and rec["pairs"][0]["views_inconclusive"] == ["b"] and rec["pairs"][0]["complete"] is False


def test_a_regression_on_an_observed_view_is_worse_even_when_the_comparison_is_partial(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    row = _row2(["a", "b"])
    _doc2(tmp_path, "1", PARENT, [("a", "DEFECT", 1, None), ("b", "DEFECT", 1, None)])
    _doc2(tmp_path, "2", BLEND, [("a", "DEFECT", 3, None), ("b", "INCONCLUSIVE", 0, "CAPTURE_FAILURE")])
    events = []
    assert _outcome(tmp_path, row, events) == "worse" and events[0]["attempt"]["outcome"] == "worse"


def test_a_complete_conclusive_pair_still_records_improved(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    row = _row2(["a", "b"])
    _doc2(tmp_path, "1", PARENT, [("a", "DEFECT", 2, None), ("b", "DEFECT", 1, None)])
    _doc2(tmp_path, "2", BLEND, [("a", "CLEAN", 0, None), ("b", "CLEAN", 0, None)])
    events = []
    assert _outcome(tmp_path, row, events) == "improved" and events[0]["attempt"]["pairs"][0]["complete"] is True


def test_verify_asks_for_the_missing_evidence_on_a_partial_comparison(tmp_path):
    (tmp_path / "avatar-projects" / "lord-z").mkdir(parents=True)
    row = _row2(["a", "b"])
    pair = {"obligation": "m|appearance", "mode": "standard", "views_not_compared": ["b"], "complete": False}
    with _patch_candidate(tmp_path), patch.object(DI, "inventory", return_value={"defects": [row]}), \
         patch.object(H, "inspect", return_value={"status": "done", "produced": [None], "doc": None}), patch.object(H, "record_outcome", return_value="partial"), \
         patch.object(H, "matched_pairs", return_value=([pair], [])), patch.object(H, "_parent_sha", return_value=PARENT):
        res = H.verify(_ctx(tmp_path))
    assert res["status"] == "needs_engineering" and res["defect_id"] == "m|appearance" and "PARTIAL" in res["detail"]
