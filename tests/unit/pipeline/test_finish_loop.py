"""The finish loop: scoped repair history, defect record v2 + the DERIVED inventory, finish status, wiring into the human-test known-defect list and successor records, and executable-only repair methods.

Everything runs through the real entry points on tmp copies of the stores; the real append-only stores are only read (their bytes are asserted unchanged).  Records are evidence, live state is derived: the negative fixtures marked
`record_not_live` are records that WOULD have fooled a reader that believes what it sees."""
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from factory.avatar import defect_inventory as DI, finish as FIN, humantest as HT
from tools.phase import repair_cycle as RC, repair_step as RS, successor_records as SR

REPO = Path(__file__).resolve().parents[3]
STORES = ("contracts/pipeline/defect-records.jsonl", "contracts/pipeline/repair-history.jsonl", "contracts/pipeline/visual-observations.jsonl", "contracts/pipeline/repair-ledger-binding.json")
A, B, C = (hashlib.sha256(data).hexdigest() for data in (b"a", b"b", b"c"))
LIN = "p/line"


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _view(tmp, name="v.png", data=b"png"):
    p = Path(tmp) / "views" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return {"path": "views/" + name, "sha256": hashlib.sha256(data).hexdigest()}


def _event(tmp, event, defect_id="d1", cand=A, product="p", lineage=LIN, **kw):
    base = dict(event=event, defect_id=defect_id, product=product, lineage=lineage, component="gown", candidate_sha256=cand)
    if event == "open":
        base.update(region="hem", symptom="hem clips", kind="technical", measured={"clip_mm": 4.0}, hypotheses=["weights"], owner="lane-1", dependencies=["T-1"], authority={"scope": "z2x-mission", "citation": "Gary 2026-10-28"},
                    closure_criterion={"text": "no clip", "metric": "clip_mm", "op": "<=", "value": 1.0}, reference_views=[_view(tmp, "ref.png", b"ref")], candidate_views=[_view(tmp)])
    base.update(kw)
    return RC.append_event(base, repo=tmp)


def _close(tmp, defect_id="d1", cand=A, measured=None, **kw):
    product, lineage = kw.get("product", "p"), kw.get("lineage", LIN)
    rows = [json.loads(line) for line in (Path(tmp) / RC.STORE).read_text(encoding="utf-8").splitlines() if line.strip()]
    base = [r for r in rows if r.get("event") == "open" and r.get("product") == product and r.get("lineage") == lineage and r.get("defect_id") == defect_id][-1]
    candidate = Path(tmp) / (cand + ".blend")
    candidate.write_bytes({A: b"a", B: b"b", C: b"c"}[cand])
    doc = {"schema": "af-evidence/1", "type": "MEASUREMENT", "tool": "test.finish_measurement", "run_utc": "2026-10-29T00:00:00Z",
           "subject": {"product": product, "lineage": lineage, "component": base["component"], "defect_id": defect_id, "candidate_sha256": cand,
                       "candidate": {"path": str(candidate), "sha256": cand}, "sources": {r["path"]: r["sha256"] for r in base["reference_views"]}},
           "covers": {defect_id: {"verdict": "PASS", "measured": {"clip_mm": .4} if measured is None else measured,
                                  "criterion_sha256": DI.criterion_sha256(base["closure_criterion"])}}}
    ref = _view(tmp, "close-%s-%s-%s.json" % (cand[:4], defect_id, len(rows)), json.dumps(doc).encode())
    return _event(tmp, "closure", defect_id, cand, closure={"evidence": [ref], "measured": {}}, **kw)


def _attempt(tmp, defect_id="d1", cand=A, outcome="unchanged", method="m1", **kw):
    return _event(tmp, "attempt", defect_id, cand, attempt={"method": method, "writer": "lane-1", "outcome": outcome, "evidence": "ev.json"}, **kw)


def _pointer(tmp, product, tag, sha, **extra):
    p = Path(tmp) / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"current_sha256": sha, "still_open": {}, "supersedes": None, **extra}), encoding="utf-8")
    (p.parent.parent / "coverage.json").write_text(json.dumps({"require_build": False}), encoding="utf-8")        # these tests are about DEFECT semantics; coverage has its own tests (test_finish_coverage.py)


# ---- 1. scope: (product, lineage, component) ------------------------------------------------------------------------------------------------------------------------------------------------------
def _gown_contract(sha, ok=True):
    gates = {"G1": ok, "G2": True}
    return {"candidate_sha256": sha, "gates": gates, "status": {"numeric_readiness": "PASS" if ok else "FAIL", "failed_gates": [] if ok else ["G1"], "unmeasured_gates": [], "later_stage_pending": [], "automated_visual": "UNVERIFIED",
            "overall": "NOT_QUALIFIED_VISUAL_UNVERIFIED", "gary_approval": "NOT_GRANTED"}, "numbers": {"x": 1}}


def _step(tmp, product, lineage, label, sha, p95, **kw):
    ev = Path(tmp) / "ev" / (label + ".json")
    ev.parent.mkdir(exist_ok=True)
    ev.write_text(label, encoding="utf-8")
    args = dict(product=product, component="gown", lineage=lineage, label=label, kind="local_candidate", rec={}, regions={"hip": {"fine3mm_p95": p95}}, targets=("hip",), evidence=["ev/%s.json" % label], repo=tmp, ledger=False,
                contract=_gown_contract(sha), method=kw.pop("method", None), defect_kind="CRUMPLE")
    args.update(kw)
    return RS.record_step(**args)


def test_other_components_never_run_the_trouser_checks(tmp_path):
    with pytest.raises(RS.RepairStepError, match="no measurement contract"):
        RS.record_step(product="p", component="gown", lineage=LIN, label="x", kind="local_candidate", rec={}, repo=tmp_path, ledger=False)
    assert _step(tmp_path, "p", LIN, "a", A, 0.5)["decision"] == "BASELINE"


@pytest.mark.parametrize("scope", ["product", "lineage"])
def test_a_scope_never_inherits_another_scopes_methods_best_or_readiness(tmp_path, scope):
    other = ("q", LIN) if scope == "product" else ("p", "p/other-line")
    _step(tmp_path, "p", LIN, "a", A, 0.5, method="relax", fingerprint="fp", code_digest="cd")
    rows = RS.read(tmp_path)
    mine = dict(product="p", lineage=LIN)
    theirs = dict(product=other[0], lineage=other[1])
    assert RS.tried_methods(rows, "gown", "CRUMPLE", **mine) == ["relax"] and RS.tried_methods(rows, "gown", "CRUMPLE", **theirs) == []
    assert RS.best_step(rows, "gown", **mine)["label"] == "a" and RS.best_step(rows, "gown", **theirs) is None
    assert RS.replay_readiness("gown", "fp", "cd", tmp_path, **mine) == []
    assert RS.replay_readiness("gown", "fp", "cd", tmp_path, **theirs)[0].startswith("no local candidate has been measured")
    policy = {"cloth": {"allowed": {"*": ["relax", "fair"]}, "forbidden": []}}
    assert RS.choose_method("gown", "cloth", "CRUMPLE", tmp_path, policy, **mine) == "fair"
    assert RS.choose_method("gown", "cloth", "CRUMPLE", tmp_path, policy, **theirs) == "relax"
    # the other scope's first step is a BASELINE: it is not judged against this scope's best
    assert _step(tmp_path, other[0], other[1], "b", B, 0.9)["decision"] == "BASELINE"


def test_the_append_only_stores_are_byte_identical_after_use(tmp_path):
    before = {s: _sha_file(REPO / s) for s in STORES}
    copies = {}
    for s in STORES:
        d = tmp_path / s
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO / s, d)
        copies[s] = d.read_bytes()
    _step(tmp_path, "p", LIN, "a", A, 0.5)                                   # ledger=False: only the allowance ledger is skipped, the history is still appended
    _event(tmp_path, "open")
    for s in STORES:
        now = (tmp_path / s).read_bytes()
        assert now.startswith(copies[s]), s
        if s.endswith("repair-ledger-binding.json") or s.endswith("visual-observations.jsonl"):
            assert now == copies[s], s
    assert len((tmp_path / STORES[1]).read_bytes()) > len(copies[STORES[1]]) and len((tmp_path / STORES[0]).read_bytes()) > len(copies[STORES[0]])
    assert before == {s: _sha_file(REPO / s) for s in STORES}                # the real stores were never touched


# ---- 2. defect record v2 + derived inventory ------------------------------------------------------------------------------------------------------------------------------------------------
def test_v1_rows_are_still_read_as_history_and_never_as_open_v2_defects():
    inv = DI.inventory(REPO, "lord-z")
    ids_v1 = ["dr-0001", "dr-0002", "dr-0003", "dr-0004"]
    assert [h["defect_id"] for h in inv["history"]][:4] == ids_v1 and all(h["status"] == "history" for h in inv["history"])
    assert not any(d["defect_id"] in ids_v1 for d in inv["defects"])                         # a v1 trouser row is never an open v2 defect
    assert FIN.finish_status(REPO, "lord-z", A)["state"] != FIN.COMPLETE                     # an unknown candidate is never complete


def test_event_validation_is_strict(tmp_path):
    with pytest.raises(RC.RepairCycleError, match="authority"):
        _event(tmp_path, "open", authority={"scope": "s"})
    with pytest.raises(RC.RepairCycleError, match="kind"):
        _event(tmp_path, "open", kind="done")
    with pytest.raises(RC.RepairCycleError, match="numeric closure_criterion"):
        _event(tmp_path, "open", closure_criterion={"text": "t", "metric": "m"})
    with pytest.raises(RC.RepairCycleError, match="missing or does not match"):
        _event(tmp_path, "open", candidate_views=[{"path": "views/none.png", "sha256": "d" * 64}])
    with pytest.raises(RC.RepairCycleError, match="evidence"):
        _event(tmp_path, "closure", closure={"evidence": [], "measured": {}})
    with pytest.raises(RC.RepairCycleError, match="authority citation"):
        _event(tmp_path, "disposition", disposition={"status": "blocked", "authority": {}})
    assert not (tmp_path / RC.STORE).exists()


def test_the_inventory_folds_events_and_a_matching_closure_closes(tmp_path):
    _event(tmp_path, "open")
    assert DI.inventory(tmp_path, "p", candidate_sha256=A)["defects"][0]["status"] == "unattempted"
    _attempt(tmp_path, outcome="improved")
    assert DI.inventory(tmp_path, "p", candidate_sha256=A)["defects"][0]["status"] == "attempted"
    _close(tmp_path)
    d = DI.inventory(tmp_path, "p", candidate_sha256=A)["defects"][0]
    assert d["status"] == "closed" and d["failed_attempts"] == 0
    _pointer(tmp_path, "p", "a", A)
    assert FIN.finish_status(tmp_path, "p", A, tag="a")["state"] == FIN.COMPLETE


@pytest.mark.record_not_live
def test_a_closure_bound_to_a_stale_candidate_is_ignored(tmp_path):
    _event(tmp_path, "open", cand=A)
    _close(tmp_path, cand=A)
    d = DI.inventory(tmp_path, "p", candidate_sha256=B)["defects"][0]                              # asked about a successor that nothing links to A
    assert d["status"] == "unattempted" or d["status"] == "open"
    assert d["status"] != "closed" and any("different candidate" in x for x in d["ignored"])
    assert FIN.finish_status(tmp_path, "p", B)["state"] == FIN.NOT_COMPLETE


@pytest.mark.record_not_live
def test_a_closure_written_for_another_product_is_not_read(tmp_path):
    _event(tmp_path, "open", product="p")
    _event(tmp_path, "open", product="q", cand=A)
    _close(tmp_path, product="q")                                                              # same defect id, same bytes, other product
    assert DI.inventory(tmp_path, "p", candidate_sha256=A)["defects"][0]["status"] == "unattempted"
    assert DI.inventory(tmp_path, "q", candidate_sha256=A)["defects"][0]["status"] == "closed"
    # a closure whose evidence block names another product is ignored too
    _event(tmp_path, "open", defect_id="d2")
    _event(tmp_path, "closure", "d2", A, closure={"evidence": [_view(tmp_path, "x.png", b"x")], "measured": {"clip_mm": 0.1}, "product": "q"})
    assert [d for d in DI.inventory(tmp_path, "p", candidate_sha256=A)["defects"] if d["defect_id"] == "d2"][0]["status"] != "closed"


@pytest.mark.record_not_live
def test_an_unrelated_metric_or_a_missing_measurement_is_unmeasured_not_a_closure(tmp_path):
    _event(tmp_path, "open")
    _close(tmp_path, measured={"triangles": 100})                                              # a green number about something else
    d = DI.inventory(tmp_path, "p", candidate_sha256=A)["defects"][0]
    assert d["status"] != "closed" and any("UNMEASURED" in x for x in d["ignored"])
    _close(tmp_path, measured={"clip_mm": 4.0})                                                # the right metric, not satisfied (equal to the predecessor's value)
    d = DI.inventory(tmp_path, "p", candidate_sha256=A)["defects"][0]
    assert d["status"] != "closed" and any("does not satisfy" in x for x in d["ignored"])
    assert FIN.finish_status(tmp_path, "p", A)["state"] == FIN.NOT_COMPLETE


@pytest.mark.record_not_live
def test_a_closure_whose_evidence_changed_or_vanished_does_not_close(tmp_path):
    _event(tmp_path, "open")
    _close(tmp_path)
    for f in (tmp_path / "views").glob("close-*"):
        f.write_bytes(b"edited after the fact")
    assert DI.inventory(tmp_path, "p", candidate_sha256=A)["defects"][0]["status"] != "closed"


@pytest.mark.record_not_live
def test_a_status_relabel_without_evidence_closes_nothing(tmp_path):
    _event(tmp_path, "open")
    p = tmp_path / RC.STORE
    with open(p, "a", encoding="utf-8", newline="\n") as fh:                                   # a hand-written row that merely says "closed"
        fh.write(json.dumps({"schema": RC.SCHEMA_V2, "event": "closure", "defect_id": "d1", "product": "p", "lineage": LIN, "component": "gown", "candidate_sha256": A, "status": "closed", "closure": {"measured": {"clip_mm": 0.1}}}) + "\n")
        fh.write(json.dumps({"schema": RC.SCHEMA_V2, "event": "measure", "defect_id": "d1", "product": "p", "lineage": LIN, "component": "gown", "candidate_sha256": A, "status": "closed", "measured": {"clip_mm": 0.1}}) + "\n")
    d = DI.inventory(tmp_path, "p", candidate_sha256=A)["defects"][0]
    assert d["status"] != "closed"
    with pytest.raises(RC.RepairCycleError):
        RC.append_event({"event": "closure", "defect_id": "d1", "product": "p", "lineage": LIN, "component": "gown", "candidate_sha256": A, "closure": {"measured": {}}}, repo=tmp_path)


@pytest.mark.parametrize("status", ["blocked", "accepted-limitation", "needs_gary"])
def test_blocked_limited_and_technical_needs_gary_refuse_completion(tmp_path, status):
    _event(tmp_path, "open")
    _event(tmp_path, "disposition", disposition={"status": status, "authority": {"scope": "s", "citation": "Gary 2026-10-28"}})
    out = FIN.finish_status(tmp_path, "p", A)
    assert out["state"] == FIN.NOT_COMPLETE and out["technical_open"][0]["status"] == status and any(status in r for r in out["reasons"])
    p = tmp_path / RC.STORE                                                                      # and a disposition row with no citation is not even read
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps({"schema": RC.SCHEMA_V2, "event": "disposition", "defect_id": "d1", "product": "p", "lineage": LIN, "component": "gown", "candidate_sha256": A, "disposition": {"status": "accepted-limitation", "authority": {}}}) + "\n")
    assert DI.inventory(tmp_path, "p", candidate_sha256=A)["defects"][0]["status"] == status


def test_only_aesthetic_choices_and_runtime_unverified_items_may_remain(tmp_path):
    _event(tmp_path, "open")
    _close(tmp_path)
    _event(tmp_path, "open", defect_id="a1", kind="aesthetic_choice", symptom="hem colour", closure_criterion={"text": "Gary decides"})
    _pointer(tmp_path, "p", "a", A, runtime_unverified=["eye look in VRChat"])
    out = FIN.finish_status(tmp_path, "p", A, tag="a")
    assert out["state"] == FIN.COMPLETE and [r["defect_id"] for r in out["aesthetic_choices"]] == ["a1"] and out["runtime_unverified"] == ["eye look in VRChat"] and out["technical_open"] == []


def test_a_diagnostic_build_never_yields_completion_and_stays_available(tmp_path):
    _event(tmp_path, "open")
    out = FIN.finish_status(tmp_path, "p", A)                                                    # the build passed; the defect is open
    assert out["state"] == FIN.NOT_COMPLETE and out["diagnostic"] == FIN.DIAGNOSTIC_ONLY
    assert FIN.finish_status(tmp_path, "nobody", A)["diagnostic"] == FIN.DIAGNOSTIC_ONLY and FIN.finish_status(tmp_path, "nobody", A)["state"] == FIN.UNKNOWN


def test_three_failed_attempts_demand_a_causal_reassessment_and_are_never_completion(tmp_path):
    _event(tmp_path, "open")
    for i in range(3):
        _attempt(tmp_path, outcome="worse" if i else "unchanged", method="m%d" % i)
    out = FIN.finish_status(tmp_path, "p", A)
    assert out["state"] == FIN.NOT_COMPLETE and any("causal reassessment or a different supported method required" in r for r in out["reasons"])


def test_inventories_are_scoped_by_product_and_lineage(tmp_path):
    _event(tmp_path, "open", product="p", lineage=LIN)
    _event(tmp_path, "open", product="p", lineage="p/other", defect_id="d9")
    _event(tmp_path, "open", product="q", defect_id="d7")
    assert [d["defect_id"] for d in DI.inventory(tmp_path, "p", lineage=LIN)["defects"]] == ["d1"]
    assert sorted(d["defect_id"] for d in DI.inventory(tmp_path, "p")["defects"]) == ["d1", "d9"]
    assert [d["defect_id"] for d in DI.inventory(tmp_path, "q")["defects"]] == ["d7"]
    assert DI.inventory(tmp_path, "r")["present"] is False and DI.inventory(tmp_path, "p", mission_scope="nope")["defects"] == []


@pytest.mark.record_not_live
def test_a_defect_on_a_superseded_candidate_is_history_only_when_it_was_closed_there(tmp_path):
    _pointer(tmp_path, "p", "a", A)
    _pointer(tmp_path, "p", "b", B, succeeds={"tag": "a", "current_sha256": A})
    _event(tmp_path, "open", defect_id="done", cand=A)
    _close(tmp_path, "done", cand=A)
    _event(tmp_path, "open", defect_id="undone", cand=A)
    got = {d["defect_id"]: d for d in DI.inventory(tmp_path, "p", candidate_sha256=B)["defects"]}
    assert got["done"]["status"] == "superseded" and got["done"]["superseded"]
    assert got["undone"]["status"] == "unattempted" and got["undone"]["carried_forward_required"]           # not silently dropped
    out = FIN.finish_status(tmp_path, "p", B, tag="b")
    assert out["state"] == FIN.NOT_COMPLETE and {r["defect_id"] for r in out["technical_open"]} == {"done", "undone"}      # even the closed-on-predecessor one needs evidence bound to THIS candidate
    assert DI.carried_forward(tmp_path, "p", A) == {"undone": "hem clips"}


def test_release_prose_must_name_every_open_defect(tmp_path):
    _event(tmp_path, "open", defect_id="hem-1")
    _event(tmp_path, "open", defect_id="lid-2")
    prose = tmp_path / "docs" / "release" / "P-WINDOWS-CANDIDATE-a.md"
    prose.parent.mkdir(parents=True)
    prose.write_text("Open: hem-1 only.", encoding="utf-8")
    problems = DI.reconcile_release_prose(tmp_path, "p", tag="a", candidate_sha256=A)
    assert len(problems) == 1 and "lid-2" in problems[0]
    prose.write_text("hem-1 and lid-2", encoding="utf-8")
    assert DI.reconcile_release_prose(tmp_path, "p", tag="a", candidate_sha256=A) == []
    assert DI.reconcile_release_prose(tmp_path, "p", tag="zz", candidate_sha256=A)[0].endswith("does not exist")


# ---- 4. wiring -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
MANIFEST = {"provenance": {"master_pointer": "avatar-projects/p/ship/SHIP-CANDIDATE-a.json"}}


@pytest.mark.record_not_live
def test_prose_that_lists_defects_while_the_inventory_omits_them_is_unknown_not_clean(tmp_path):
    pointer = {"current_sha256": A, "still_open": {"hem": "the hem clips"}}                    # the pointer's prose names a defect; the inventory has none
    rows = HT.known_defects(tmp_path, MANIFEST, master_pointer=pointer)
    assert {"defect": "source:hem", "state": "OPEN", "source": "CURRENT-PC-MASTER.json still_open", "why": "the hem clips"} in rows
    assert [r for r in rows if r["defect"] == "inventory:MISSING"][0]["state"] == "UNKNOWN"
    assert HT.known_defects(tmp_path, MANIFEST, master_pointer={"still_open": {}})[-1]["defect"] == "inventory:MISSING"    # no pointer hash at all: also unknown
    assert HT.known_defects(tmp_path, {}, master_pointer={"current_sha256": A, "still_open": {}})[-1]["defect"] == "inventory:MISSING"


def test_known_defects_list_the_derived_open_rows_and_omit_closed_ones(tmp_path):
    _event(tmp_path, "open")
    _event(tmp_path, "open", defect_id="done")
    _close(tmp_path, "done")
    rows = HT.known_defects(tmp_path, MANIFEST, master_pointer={"current_sha256": A, "still_open": {}})
    assert [r["defect"] for r in rows] == ["inventory:d1"] and rows[0]["state"] == "UNATTEMPTED" and rows[0]["source"] == "defect-records v2" and "hem clips" in rows[0]["why"]


def _ship_repo(tmp_path):
    _pointer(tmp_path, "p", "a", A)
    return tmp_path


def test_successor_still_open_is_derived_from_the_inventory(tmp_path):
    _ship_repo(tmp_path)
    _event(tmp_path, "open")
    _event(tmp_path, "open", defect_id="done")
    _close(tmp_path, "done")
    got = SR.derive_still_open(tmp_path, "p", "a")
    assert got == {"open": {"d1": "hem clips"}, "_from_sha256": A}


@pytest.mark.record_not_live
def test_successor_refuses_an_empty_still_open_while_the_inventory_has_open_technical_defects(tmp_path, monkeypatch):
    _ship_repo(tmp_path)
    _event(tmp_path, "open")
    monkeypatch.setattr(DI, "carried_forward", lambda *a, **k: {})                              # a hand-emptied list
    with pytest.raises(SystemExit, match="would omit open technical defects"):
        SR.derive_still_open(tmp_path, "p", "a")


def test_a_defect_closed_on_the_successor_candidate_is_not_still_open_on_it(tmp_path):
    """The z2y wiring bug: a successor's pointer listed defects it had already CLOSED with evidence bound to its own hash, so the human-test gate printed closed defects as open."""
    _ship_repo(tmp_path)
    _event(tmp_path, "open")
    _event(tmp_path, "open", defect_id="d2")
    _close(tmp_path, "d2", cand=B)                                                              # closed on the SUCCESSOR candidate B
    got = SR.derive_still_open(tmp_path, "p", "a", new_sha=B)
    assert set(got["open"]) == {"d1"}                                                           # d2 is closed there, d1 is carried forward
    assert set(SR.derive_still_open(tmp_path, "p", "a")["open"]) == {"d1", "d2"}                # without the successor hash nothing is subtracted


@pytest.mark.record_not_live
def test_a_closure_on_another_candidate_does_not_remove_a_defect_from_the_successors_still_open(tmp_path):
    _ship_repo(tmp_path)
    _event(tmp_path, "open")
    _close(tmp_path, "d1", cand=C)                                                              # closed on some OTHER candidate C, not on B
    assert set(SR.derive_still_open(tmp_path, "p", "a", new_sha=B)["open"]) == {"d1"}


def test_successor_main_refuses_through_the_real_entry_point(tmp_path):
    argv = ["--from", "a", "--to", "b", "--avatar", "p", "--note", "n", "--title", "T"]
    with pytest.raises(SystemExit, match="predecessor's pointer"):
        SR.main(argv, repo=tmp_path)
    _ship_repo(tmp_path)
    with pytest.raises(SystemExit, match="no defect inventory exists"):                       # an absent inventory is unknown, not an empty list
        SR.main(argv, repo=tmp_path)
    assert not (tmp_path / "manifests").exists()                                                 # refused before anything was written


# ---- 5. executable methods -----------------------------------------------------------------------------------------------------------------------------------------------------------------
def _policy():
    return json.loads((REPO / RS.POLICY).read_text(encoding="utf-8"))


def test_a_proposed_method_is_reported_never_chosen():
    pol = _policy()
    assert pol["implemented"]["relax_displacement_field"] is None
    with pytest.raises(RC.MethodProposed) as e:
        RC.next_method(pol, "cloth", "CRUMPLE", [])
    assert e.value.method == "relax_displacement_field" and "PROPOSED_NOT_EXECUTABLE" in str(e.value)
    for cls, method in (("rigid_yoke", "yoke_rebuild"), ("cloth_hem", "hem_weave"), ("eyelid_texture", "lid_texel_fill")):
        assert pol[cls]["allowed"]["*"] == [method]
        ok, why = RC.executable(pol, method)
        assert ok, why                                                                       # the finish methods have verified importable executors (tools/phase/finish_methods.py)
        assert RC.next_method(pol, cls, "ANY", []) == method


def test_only_verified_importable_executors_are_chosen():
    pol = {"cloth": {"allowed": {"*": ["real", "ghost", "stub"]}, "forbidden": []}, "implemented": {"real": "tools.phase.repair_cycle:next_method", "ghost": "tools.phase.no_such_module:main", "stub": {"module": "x:y", "status": "planned"}}}
    assert RC.next_method(pol, "cloth", "K", []) == "real"
    with pytest.raises(RC.MethodProposed) as e:
        RC.next_method(pol, "cloth", "K", ["real"])
    assert e.value.method == "ghost" and "does not import" in str(e.value)
    pol["implemented"]["ghost"] = "tools.phase.repair_cycle:missing_fn"
    with pytest.raises(RC.MethodProposed, match="no callable"):
        RC.next_method(pol, "cloth", "K", ["real"])
    assert RC.next_method({"cloth": {"allowed": {"*": ["m"]}}}, "cloth", "K", []) == "m"            # a policy with no `implemented` map predates it (legacy callers)


def test_every_non_null_implemented_entry_in_the_shipped_policy_imports():
    for m, v in _policy()["implemented"].items():
        if isinstance(v, str):
            assert RC.executable(_policy(), m)[0], m
