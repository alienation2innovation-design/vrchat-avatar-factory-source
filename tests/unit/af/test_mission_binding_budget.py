"""The mission follows the candidate it was validly asked to follow, reserves its launch allowance one launch at a time, spends a restricted allowance only on what it was granted for, and does not
dispatch an unchanged refusal again (audit 2026-11-05 findings 6 and 8).  No worker process is started: the launcher is a fake that records the launch in the ledger exactly as the real one does."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tests.fixtures.finish_mission import toy                       # noqa: E402
from tools.af import mission as M                                    # noqa: E402

THREE = [("b-sleeve", "sleeve", "sleeve_clip"), ("b-eyes", "eyes", "eye_gap"), ("b-tail", "tail", "tail_fold")]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("AF_MISSION_NO_HOST_PROBE", "1")


def _launcher(log):
    def launcher(repo, b, t, cfg):
        log.append((t["_action"], t["_defect"]))
        M.ledger_append(repo, b["product"], "launched", task_id=t["task_id"], key=t["_key"], worker={"pid": 0, "proc_start": 0}, candidate_sha256=b["candidate_sha256"], requirements_rev=b["requirements_rev"],
                        attempt_rev=t["_attempt_rev"])
        return 0
    return launcher


# --------------------------------------------------------------------------- budget
def test_one_remaining_launch_and_a_frontier_of_three_launches_exactly_one(tmp_path):
    t = toy.make(tmp_path, "toy-b", THREE, cfg={"max_total_launches": 1, "worker_slots": 6})
    log = []
    res = M.cycle(t["repo"], t["product"], t["avatar_id"], launcher=_launcher(log))
    assert len(log) == 1 and len(res["launched"]) == 1                                  # the old loop launched the whole frontier: 3 against a ceiling of 1
    st = M.budget_state(M.config(t["repo"], t["product"]), M.ledger(t["repo"], t["product"]))
    assert st["launched"] == 1 and st["remaining"] == 0
    refused = [r for r in M.ledger(t["repo"], t["product"]) if r["event"] == "launch_refused"]
    assert len(refused) == 2 and all("reached the mission budget" in r["detail"] for r in refused)


def test_a_restricted_extension_pays_only_for_the_actions_it_names_and_counts_from_the_real_total(tmp_path):
    t = toy.make(tmp_path, "toy-b", THREE[:2], cfg={"max_total_launches": 1, "worker_slots": 6}, obligations=[{"item": "sleeve", "kind": "appearance", "views": ["front"]}])
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    M.ledger_append(r, p, "launched", task_id="earlier", key="X|earlier", worker={"pid": 0, "proc_start": 0})
    with pytest.raises(ValueError, match="does not exceed"):
        M.extend_budget(r, p, 2, "an absolute ceiling below the current one is refused", absolute_ceiling=1)
    M.extend_budget(r, p, 2, "inspection and capture launches for the final successor only", absolute_ceiling=3, allowed_actions=["INSPECT", "ENGINEER:*|appearance"], authority="docs/x.md")
    st = M.budget_state(M.config(r, p), M.ledger(r, p))
    assert st == {"launched": 1, "ceiling": 3, "remaining": 2, "bands": [{"above": 1, "upto": 3, "allowed_actions": ["INSPECT", "ENGINEER:*|appearance"], "excluded_avatars": []}]}
    log = []
    M.cycle(r, p, a, launcher=_launcher(log))
    assert log == [("INSPECT", "sleeve|appearance")]                                   # the two repair tasks were ready too, and were not paid for
    refused = [x for x in M.ledger(r, p) if x["event"] == "launch_refused"]
    assert len(refused) == 2 and all("granted only for INSPECT" in x["detail"] for x in refused)
    M.cycle(r, p, a, launcher=_launcher(log))
    assert len([x for x in M.ledger(r, p) if x["event"] == "launch_refused"]) == 2      # the same refusal is recorded once


def test_a_restricted_extension_can_exclude_the_candidates_it_was_not_granted_for(tmp_path):
    t = toy.make(tmp_path, "toy-b", THREE[:1], cfg={"max_total_launches": 1, "worker_slots": 6}, obligations=[{"item": "sleeve", "kind": "appearance", "views": ["front"]}])
    r, p, a = t["repo"], t["product"], t["avatar_id"]
    M.ledger_append(r, p, "launched", task_id="earlier", key="X|earlier", worker={"pid": 0, "proc_start": 0})
    M.extend_budget(r, p, 2, "inspection launches for the final successor, not for this candidate", absolute_ceiling=3, allowed_actions=["INSPECT"], excluded_avatars=[a])
    log = []
    res = M.cycle(r, p, a, launcher=_launcher(log))
    assert log == [] and res["state"] == "BUDGET_EXHAUSTED" and "not granted for %s" % a in res["detail"]


def test_an_unrestricted_extension_still_adds_and_never_resets_the_count(tmp_path):
    t = toy.make(tmp_path, "toy-b", THREE[:1], cfg={"max_total_launches": 2})
    r, p = t["repo"], t["product"]
    for i in range(3):
        M.ledger_append(r, p, "launched", task_id="e%d" % i, key="X|e%d" % i, worker={"pid": 0, "proc_start": 0})
    assert M._budget(M.config(r, p), M.ledger(r, p)) == "3 task launches reached the mission budget"
    M.extend_budget(r, p, 2, "a plain logged extension of two more launches")
    st = M.budget_state(M.config(r, p), M.ledger(r, p))
    assert (st["launched"], st["ceiling"], st["remaining"]) == (3, 4, 1) and M._budget(M.config(r, p), M.ledger(r, p)) is None


# --------------------------------------------------------------------------- the bound candidate
def _pointers(repo, product, chain):
    d = repo / "avatar-projects" / product / "ship"
    d.mkdir(parents=True, exist_ok=True)
    prev = None
    for tag in chain:
        (d / ("SHIP-CANDIDATE-%s.json" % tag)).write_text(json.dumps({"current_sha256": "0" * 64, **({"succeeds": {"tag": prev}} if prev else {})}), encoding="utf-8")
        prev = tag


def test_an_explicit_valid_successor_is_followed_and_the_old_binding_is_not_silently_kept(tmp_path):
    _pointers(tmp_path, "p", ["t1", "t2", "t3", "t4"])
    M.ledger_append(tmp_path, "p", "mission_started", avatar_id="p-ship-t1")
    M.ledger_append(tmp_path, "p", "rebound_avatar", avatar_id="p-ship-t2", previous="p-ship-t1")
    assert M.current_avatar(tmp_path, "p", "p-ship-t4") == "p-ship-t2"                 # the audit's finding: the requested t4 lost to the last historical rebind
    assert M.lineage_relation(tmp_path, "p", "p-ship-t4", "p-ship-t2") == "descendant"
    assert M.bind_requested(tmp_path, "p", "p-ship-t4") == "p-ship-t4"
    assert M.current_avatar(tmp_path, "p", None) == "p-ship-t4"
    ev = [r for r in M.ledger(tmp_path, "p") if r["event"] == "candidate_requested"]
    assert len(ev) == 1 and ev[0]["previous"] == "p-ship-t2" and ev[0]["relation"] == "descendant"
    assert M.bind_requested(tmp_path, "p", "p-ship-t4") == "p-ship-t4" and len([r for r in M.ledger(tmp_path, "p") if r["event"] == "candidate_requested"]) == 1     # asking again records nothing


def test_an_ancestor_an_unrelated_and_an_unknown_candidate_are_refused(tmp_path):
    _pointers(tmp_path, "p", ["t1", "t2", "t3"])
    _pointers(tmp_path / "other", "p", ["x1"])
    (tmp_path / "avatar-projects/p/ship/SHIP-CANDIDATE-x1.json").write_text(json.dumps({"current_sha256": "1" * 64}), encoding="utf-8")      # a root of another line
    M.ledger_append(tmp_path, "p", "rebound_avatar", avatar_id="p-ship-t2", previous="p-ship-t1")
    for bad, word in (("p-ship-t1", "an ancestor"), ("p-ship-x1", "unrelated"), ("p-ship-nowhere", "of unknown relation")):
        with pytest.raises(M.LineageRefused, match=word):
            M.bind_requested(tmp_path, "p", bad)
    assert M.current_avatar(tmp_path, "p", None) == "p-ship-t2" and not [r for r in M.ledger(tmp_path, "p") if r["event"] == "candidate_requested"]


def test_a_later_integrated_successor_still_wins_over_an_earlier_request(tmp_path):
    _pointers(tmp_path, "p", ["t1", "t2", "t3"])
    M.ledger_append(tmp_path, "p", "rebound_avatar", avatar_id="p-ship-t1")
    M.bind_requested(tmp_path, "p", "p-ship-t2")
    M.ledger_append(tmp_path, "p", "rebound_avatar", avatar_id="p-ship-t3", previous="p-ship-t2")
    assert M.current_avatar(tmp_path, "p", "p-ship-t2") == "p-ship-t3"


# --------------------------------------------------------------------------- unchanged refusals
def _task(key, state="READY"):
    action, defect = key.split("|", 1)
    return {"_action": action, "_defect": defect, "_key": key, "state": state, "task_id": "t-" + defect}


def test_a_refusal_whose_engineering_changed_nothing_is_not_dispatched_again(tmp_path):
    cfg = {"input_fingerprint": "x:y"}
    win = {"d1": [{"event": "collected", "key": "VERIFY_REPAIR|d1", "status": "needs_engineering"}, {"event": "engineering_requested", "defect_id": "d1"}, {"event": "engineering_done", "defect_id": "d1"}],
           "d2": [{"event": "collected", "key": "VERIFY_REPAIR|d2", "status": "needs_engineering"}, {"event": "engineering_requested", "defect_id": "d2"}],
           "d3": [{"event": "collected", "key": "VERIFY_REPAIR|d3", "status": "done"}],
           "d4": []}                                                                    # d4: its inputs changed after the refusal, so its window is empty again
    plan = {"tasks": [_task("VERIFY_REPAIR|d1"), _task("VERIFY_REPAIR|d2"), _task("VERIFY_REPAIR|d3"), _task("VERIFY_REPAIR|d4"), _task("ENGINEER|d1")]}
    held = M._unchanged_refusals(tmp_path, "p", plan, win, cfg)
    assert held == ["VERIFY_REPAIR|d1"] and [t["state"] for t in plan["tasks"]] == ["REJECTED", "READY", "READY", "READY", "READY"]
    ev = [r for r in M.ledger(tmp_path, "p") if r["event"] == "unchanged_refusal"]
    assert len(ev) == 1 and ev[0]["defect_id"] == "d1"
    plan = {"tasks": [_task("VERIFY_REPAIR|d1")]}
    assert M._unchanged_refusals(tmp_path, "p", plan, win, {}) == [] and plan["tasks"][0]["state"] == "READY"      # a product that declares no input fingerprint keeps the older bounded rule
