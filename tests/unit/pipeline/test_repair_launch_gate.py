"""R6 enforced at the launch of a geometry writer (2026-10-24): the allowance is counted from durable records, a restart or an intent change never resets it, a precondition with no Chronicle record holds the writer,
and a refused launch consumes nothing.  Every test is a negative fixture (a launch that WOULD have started before) except the control that proves the gate lets a legitimate launch through."""
import json
from pathlib import Path

import pytest

from tools.phase import repair_bound as RB
from tools.phase import repair_launch_gate as RLG
from tools.phase import writer_gate as WG

SCRIPT = "tools/phase/s6t_run.py"
REPO = Path(__file__).resolve().parents[3]


def _binding(tmp_path, preconditions=(("p1", "key-p1"),), baseline=None):
    disp = {"schema": RB.DISPOSITION_SCHEMA, "product": "lord-z", "component": "trousers", "lineage": "L", "parent_ledger_id": "x",
            "parent_ledger": {"id": "f-series"}, "allowance": {"local_repairs_remaining": 2, "reconsiderations_remaining": 0, "paid_retry": False}, "counting_baseline_seq": 700}
    d = tmp_path / "docs" / "disp.json"
    d.parent.mkdir(parents=True)
    d.write_text(json.dumps(disp), encoding="utf-8")
    b = {"schema": RLG.SCHEMA, "bindings": [{"avatar_id": "lord-z", "product": "lord-z", "component": "trousers", "lineage": "L", "ledger_id": "f-series", "writer_scripts": [SCRIPT],
                                             "local_repairs_max": 2, "route_reconsiderations_max": 1, "baseline_seq": baseline, "store": "builds/_work/repair-ledgers/lord-z/trousers.jsonl",
                                             "disposition": {"path": "docs/disp.json", "logical_key": "disp-note"},
                                             "preconditions": [{"id": i, "logical_key": k, "requirement": "r"} for i, k in preconditions]}]}
    c = tmp_path / "contracts" / "pipeline"
    c.mkdir(parents=True)
    (c / "repair-ledger-binding.json").write_text(json.dumps(b), encoding="utf-8")
    return b["bindings"][0]


def _route_used(store, ledger_id="f-series"):
    """The single route reconsideration, recorded as a fact (RepairLedger.record_route_event): without it the old allowance is NOT exhausted and a disposition is refused."""
    store.append({"kind": "route_event", "product": "lord-z", "component": "trousers", "lineage": "L", "ledger_id": ledger_id, "cause": "test"})


def _runs(*seqs):
    return [{"seq": s, "event_type": "run_started", "run_id": "%s-2026-%d" % (SCRIPT, s), "actor_type": "supervisor"} for s in seqs]


def _note(seq, key, actor="lead"):
    return {"seq": seq, "event_type": "note", "logical_key": key, "actor_type": actor, "evidence_path": ""}


def test_a_cycle_whose_allowance_is_used_up_refuses_the_launch_and_a_restart_does_not_reset_it(tmp_path):
    _binding(tmp_path)
    path = tmp_path / "builds" / "_work" / "repair-ledgers" / "lord-z" / "trousers.jsonl"
    events = lambda: _runs(10, 11, 12) + [_note(13, "key-p1")]
    with pytest.raises(RLG.LaunchRefused, match="used up: 3 of 2"):
        RLG.enforce(SCRIPT, tmp_path, events, RB.AttemptStore(path))
    with pytest.raises(RLG.LaunchRefused):                                                              # a new process: a fresh object over the same durable file
        RLG.enforce(SCRIPT, tmp_path, events, RB.AttemptStore(path))


def test_a_precondition_without_a_chronicle_record_holds_the_writer_even_with_allowance_left(tmp_path):
    _binding(tmp_path)
    store = RB.AttemptStore()
    with pytest.raises(RLG.LaunchRefused, match="preconditions with no qualifying Chronicle record: p1"):
        RLG.enforce(SCRIPT, tmp_path, lambda: [], store)
    with pytest.raises(RLG.LaunchRefused, match="p1"):
        RLG.enforce(SCRIPT, tmp_path, lambda: [_note(1, "key-p1", actor="supervisor")], store)         # an instrument or supervisor row is not a ruling
    ok = RLG.enforce(SCRIPT, tmp_path, lambda: [_note(1, "key-p1")], store)
    assert ok["local_remaining"] == 2 and ok["preconditions_open"] == []                             # the control: a legitimate launch passes


def test_the_allowance_counts_every_run_started_row_after_the_baseline_and_a_launch_needs_one_left(tmp_path):
    _binding(tmp_path, baseline=5)
    store = RB.AttemptStore()
    ev = lambda: _runs(3, 4) + [_note(9, "key-p1")] + _runs(6)
    assert RLG.enforce(SCRIPT, tmp_path, ev, store)["local_used"] == 1                                # rows 3 and 4 are before the baseline
    ev2 = lambda: _runs(3, 4, 6, 7) + [_note(9, "key-p1")]
    with pytest.raises(RLG.LaunchRefused, match="used up: 2 of 2"):
        RLG.enforce(SCRIPT, tmp_path, ev2, store)                                                      # the third launch is refused BEFORE its run_started row would exist


def test_an_unbound_script_is_not_gated_and_an_absent_binding_gates_nothing(tmp_path):
    _binding(tmp_path)
    assert RLG.enforce("tools/phase/other_writer.py", tmp_path, lambda: _runs(1, 2, 3, 4), RB.AttemptStore()) is None
    assert RLG.enforce(SCRIPT, tmp_path / "empty", lambda: [], RB.AttemptStore()) is None


def test_the_disposition_opens_the_next_cycle_from_its_declared_baseline_and_only_once(tmp_path):
    _binding(tmp_path, preconditions=())
    store = RB.AttemptStore()
    _route_used(store)
    events = lambda: _runs(10, 11, 12) + [_note(701, "disp-note")]
    r = RLG.apply_disposition(tmp_path, events, store)
    assert r.status == "APPLIED", r.reason
    s = RLG.status(RLG.load_binding(tmp_path)["bindings"][0], tmp_path, events, store)
    assert s["cycle_index"] == 1 and s["start_seq"] == 700 and s["local_cap"] == 2 and s["route_cap"] == 0 and s["local_used"] == 0           # the declared counting baseline, not the note seq
    assert RLG.enforce(SCRIPT, tmp_path, events, store)["local_remaining"] == 2
    assert RLG.apply_disposition(tmp_path, events, store).status == "REFUSED"                          # one disposition authorizes one cycle (and the cycle is not exhausted)
    runs2 = lambda: _runs(10, 11, 12, 702, 703) + [_note(701, "disp-note")]
    with pytest.raises(RLG.LaunchRefused, match="used up: 2 of 2"):
        RLG.enforce(SCRIPT, tmp_path, runs2, store)


def test_a_disposition_before_the_old_allowance_is_used_up_is_refused(tmp_path):
    _binding(tmp_path, preconditions=())
    r = RLG.apply_disposition(tmp_path, lambda: _runs(10) + [_note(701, "disp-note")], RB.AttemptStore())
    assert r.status == "REFUSED" and "not exhausted" in r.reason
    only_local = RB.AttemptStore()
    r2 = RLG.apply_disposition(tmp_path, lambda: _runs(10, 11, 12) + [_note(701, "disp-note")], only_local)           # local attempts used up, the route reconsideration never recorded: still open
    assert r2.status == "REFUSED" and "route 0/1" in r2.reason


def test_writer_gate_begin_refuses_a_bound_writer_before_any_run_started_row(monkeypatch, tmp_path):
    called = []
    monkeypatch.setattr(WG, "_run_started", lambda *a, **k: called.append(a) or {"decisions": []})

    def refuse(name, repo_root=None, events=None, store=None):
        raise RLG.LaunchRefused("LAUNCH REFUSED (test)")
    monkeypatch.setattr(RLG, "enforce", refuse)
    with pytest.raises(WG.GateRefused, match="LAUNCH REFUSED"):
        WG.begin(SCRIPT, region="garments-lower", candidate=str(tmp_path / "out"), derivation={"kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": "a" * 64})
    assert called == []                                                                                 # a refused launch consumes nothing


def test_the_committed_binding_is_well_formed_and_its_disposition_is_applicable_to_the_real_chronicle():
    doc = RLG.load_binding(REPO)
    b = doc["bindings"][0]
    assert b["ledger_id"] == "f-series-2026-10-24" and b["writer_scripts"] == [SCRIPT] and (REPO / b["disposition"]["path"]).is_file()
    ev = RB.chronicle_events_provider(REPO, "lord-z")
    if not ev():
        pytest.skip("no Chronicle in this checkout")
    s = RLG.status(b, REPO, ev, RB.AttemptStore())
    assert s["cycle_index"] == 0 and s["local_remaining"] == 0                                         # the F-series allowance is exhausted: the hold is mechanical, not a sentence
    assert RLG.apply_disposition(REPO, ev, RB.AttemptStore()).status == "REFUSED"                       # the route reconsideration (r6-reconciliation.md: consumed by the intent-level change) is not yet a ledger row
    mem = RB.AttemptStore()
    mem.append({"kind": "route_event", "product": b["product"], "component": b["component"], "lineage": b["lineage"], "ledger_id": b["ledger_id"], "cause": "INTENT_LEVEL_WAISTBAND_DETERMINATION"})
    r = RLG.apply_disposition(REPO, ev, mem)                                                           # the committed binding now names the CYCLE-3 disposition, whose parent is cycle 2: not applicable to the F-series ledger
    assert r.status == "REFUSED" and "parent_ledger.id" in r.reason
    mem.append({"kind": "disposition", "product": b["product"], "component": b["component"], "lineage": b["lineage"], "ledger_id": b["ledger_id"], "path": "docs/r14/evidence/f4/r6-disposition-cycle-2.json", "file_sha256": __import__("hashlib").sha256((REPO / "docs/r14/evidence/f4/r6-disposition-cycle-2.json").read_bytes()).hexdigest(), "parent_ledger_id": b["ledger_id"], "new_ledger_id": "rl-a769b15b3ed9",
                "local_repairs_remaining": 2, "reconsiderations_remaining": 0, "start_seq": 613, "chronicle_logical_key": "r6-disposition-cycle-2-2026-10-24"})     # cycle 2 as the durable store holds it
    r = RLG.apply_disposition(REPO, ev, mem)
    assert r.status == "REFUSED" and "parent_ledger.id" in r.reason                                    # still not applicable: the committed disposition continues CYCLE 3, which this store has not opened
    import hashlib
    mem.append({"kind": "disposition", "product": b["product"], "component": b["component"], "lineage": b["lineage"], "ledger_id": "rl-a769b15b3ed9", "path": "docs/r14/evidence/f4/r6-disposition-cycle-3.json",
                "file_sha256": hashlib.sha256((REPO / "docs/r14/evidence/f4/r6-disposition-cycle-3.json").read_bytes()).hexdigest(), "parent_ledger_id": "rl-a769b15b3ed9", "new_ledger_id": "rl-5933dc78382d",
                "local_repairs_remaining": 2, "reconsiderations_remaining": 1, "start_seq": 630, "chronicle_logical_key": "r6-disposition-cycle-3-2026-10-25"})
    mem.append({"kind": "route_event", "product": b["product"], "component": b["component"], "lineage": b["lineage"], "ledger_id": "rl-5933dc78382d", "cause": "METHOD_RECONSIDERATION_CYCLE3"})
    r = RLG.apply_disposition(REPO, ev, mem)                                                           # an in-memory store: nothing durable is recorded
    assert r.status == "APPLIED", r.reason
