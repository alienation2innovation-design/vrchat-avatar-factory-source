"""The task DAG: the plan contract, evidence-driven reconciliation, and
the frontier's arithmetic.

`test_no_silent_idle.py` holds the six properties Gary named. This file
holds everything underneath them, and shares its fixtures with that one.
"""

from __future__ import annotations

import json

import pytest

import broker
import plan as P


# ---- fixtures shared with test_no_silent_idle.py -------------------------

def task(task_id: str, **over) -> dict:
    t = {
        "task_id": task_id,
        "avatar": "zyvrax",
        "mission": f"the {task_id} mission",
        "priority": "P1",
        "depends_on": [],
        "capabilities": ["python"],
        "read_or_write": "write",
        "owned_paths": [f"builds/_agents/{task_id}/"],
        "resource_profile": {"class": "LIGHT", "locks": []},
        "backend": "claude",
        "expected_outputs": [f"builds/_agents/{task_id}/result.json"],
        "verification": ["python -m pytest tests/unit/af -q"],
        "timeout": 3600,
        "human_boundary": False,
        "state": "READY",
    }
    t.update(over)
    return t


def make_plan(tasks: list[dict], plan_id: str = "test-plan", **over) -> dict:
    doc = {
        "schema_version": P.PLAN_SCHEMA_VERSION,
        "plan_id": plan_id,
        "milestone": "AF-R3-TEST",
        "project_id": "vrchat-avatar-factory",
        "launchers": {"claude": "C:\\Projects\\gary-os\\gary-dev.cmd",
                      "cursor": "C:\\cursor-agent.cmd"},
        "tasks": tasks,
    }
    doc.update(over)
    return doc


def caps(**over) -> dict:
    c = {"worker_slots": 4, "live_workers": 0, "heavy_slots": 1,
         "live_heavy": 0,
         "backends": {"claude": True, "cursor": True},
         "locks_held": {}}
    c.update(over)
    return c


# ---- the contract --------------------------------------------------------

def test_a_well_formed_plan_validates():
    assert P.validate_plan(make_plan([task("aa"), task("bb")])) == []


def test_every_violation_is_reported_at_once():
    bad = make_plan([task("aa", priority="URGENT", state="COOKING",
                          backend="gpt", timeout=0)])
    problems = P.validate_plan(bad)
    joined = " ".join(problems)
    assert "priority" in joined and "state" in joined
    assert "backend" in joined and "timeout" in joined
    assert len(problems) >= 4, "all-errors-at-once, not first-error-only"


def test_human_boundary_must_be_stated_explicitly():
    t = task("aa")
    del t["human_boundary"]
    assert any("human_boundary" in p for p in P.validate_plan(make_plan([t])))


def test_an_unscoped_lock_is_refused():
    """`blender` would serialise every avatar against every other one."""
    bad = task("aa", resource_profile={"class": "HEAVY",
                                      "locks": ["blender"]})
    problems = P.validate_plan(make_plan([bad]))
    assert any("blender:zyvrax" in p for p in problems)
    ok = task("aa", resource_profile={"class": "HEAVY",
                                     "locks": ["blender:zyvrax"]})
    assert P.validate_plan(make_plan([ok])) == []


def test_a_dependency_on_an_unknown_task_is_refused():
    problems = P.validate_plan(make_plan([task("aa", depends_on=["ghost"])]))
    assert any("ghost" in p for p in problems)


def test_a_dependency_cycle_is_refused_rather_than_blocked_forever():
    doc = make_plan([task("aa", depends_on=["bb"]), task("bb", depends_on=["cc"]),
                     task("cc", depends_on=["aa"])])
    assert any("cycle" in p for p in P.validate_plan(doc))


def test_absolute_and_escaping_owned_paths_are_refused():
    for bad_path in ("C:/Projects/x", "/etc/passwd", "../../secrets"):
        doc = make_plan([task("aa", owned_paths=[bad_path])])
        assert any("repo-relative" in p for p in P.validate_plan(doc)), bad_path


def test_require_valid_raises_with_every_problem_attached():
    with pytest.raises(P.PlanError) as exc:
        P.require_valid(make_plan([task("aa", priority="NOPE")]))
    assert exc.value.problems


# ---- ready ---------------------------------------------------------------

def test_a_dependency_is_satisfied_by_accepted_or_integrated():
    for state in ("ACCEPTED", "INTEGRATED"):
        doc = make_plan([task("aa", state=state),
                         task("bb", depends_on=["aa"])])
        assert [t["task_id"] for t in P.ready(doc)] == ["bb"]


def test_partial_does_not_satisfy_a_dependant():
    doc = make_plan([task("aa", state="PARTIAL"), task("bb", depends_on=["aa"])])
    assert P.ready(doc) == []


def test_a_human_boundary_task_is_never_ready():
    doc = make_plan([task("aa", human_boundary=True)])
    assert P.ready(doc) == []


def test_terminal_and_in_flight_tasks_are_not_ready():
    for state in ("INTEGRATED", "REJECTED", "RUNNING", "VERIFYING"):
        assert P.ready(make_plan([task("aa", state=state)])) == [], state


# ---- reconcile, from injected evidence -----------------------------------

def _ev(**rows) -> dict:
    base = {"manifest": None, "integration_status": None,
            "completion_commit": None, "merged": None,
            "broker_status": None, "problems": []}
    return {tid: {**base, **row} for tid, row in rows.items()}


def test_an_integrated_manifest_is_never_re_readied():
    doc = make_plan([task("aa", state="READY")])
    out = P.reconcile(doc, evidence=_ev(aa={"integration_status": "integrated"}))
    assert out["tasks"][0]["state"] == "INTEGRATED"


def test_a_merged_completion_commit_is_integration_even_without_the_field():
    doc = make_plan([task("aa", state="RUNNING")])
    out = P.reconcile(doc, evidence=_ev(
        aa={"completion_commit": "f" * 40, "merged": True}))
    assert out["tasks"][0]["state"] == "INTEGRATED"


def test_an_unmerged_completion_commit_is_verifying_not_accepted():
    doc = make_plan([task("aa", state="RUNNING")])
    out = P.reconcile(doc, evidence=_ev(
        aa={"completion_commit": "a" * 40, "merged": False}))
    assert out["tasks"][0]["state"] == "VERIFYING"


def test_a_broker_running_lane_is_running():
    doc = make_plan([task("aa", state="READY")])
    out = P.reconcile(doc, evidence=_ev(aa={"broker_status": "running"}))
    assert out["tasks"][0]["state"] == "RUNNING"


def test_a_lane_the_plan_thinks_is_running_but_disk_does_not_is_freed():
    """Otherwise a crashed worker holds its slot and its locks forever."""
    doc = make_plan([task("aa", state="RUNNING")])
    out = P.reconcile(doc, evidence=_ev(aa={"broker_status": "prepared"}))
    assert out["tasks"][0]["state"] == "READY"
    assert out["transitions"][0]["from"] == "RUNNING"


def test_a_failed_lane_is_rejected_not_retried_silently():
    doc = make_plan([task("aa", state="RUNNING")])
    out = P.reconcile(doc, evidence=_ev(aa={"broker_status": "failed"}))
    assert out["tasks"][0]["state"] == "REJECTED"


def test_reconcile_recomputes_dependency_blocking():
    doc = make_plan([task("aa", state="READY"),
                     task("bb", state="READY", depends_on=["aa"])])
    out = P.reconcile(doc, evidence=_ev(aa={}, bb={}))
    states = {t["task_id"]: t["state"] for t in out["tasks"]}
    assert states == {"aa": "READY", "bb": "BLOCKED_DEPENDENCY"}


def test_reconcile_parks_a_human_boundary_task():
    doc = make_plan([task("aa", human_boundary=True, state="READY")])
    out = P.reconcile(doc, evidence=_ev(aa={}))
    assert out["tasks"][0]["state"] == "WAITING_HUMAN"


def test_reconcile_never_mutates_the_caller_s_plan():
    doc = make_plan([task("aa", state="READY")])
    before = json.dumps(doc, sort_keys=True)
    P.reconcile(doc, evidence=_ev(aa={"integration_status": "integrated"}))
    assert json.dumps(doc, sort_keys=True) == before


def test_every_transition_carries_its_reason():
    doc = make_plan([task("aa", state="READY")])
    out = P.reconcile(doc, evidence=_ev(aa={"broker_status": "running"}))
    assert out["transitions"] and all(t["why"] for t in out["transitions"])


# ---- reconcile against a REAL repo ---------------------------------------

def test_reconcile_reads_git_and_broker_rather_than_the_plan_file(tmp_path):
    from test_af_wave import _git, make_repo, make_task    # noqa: PLC0415
    repo = make_repo(tmp_path)
    make_task(repo, "recon-live")
    make_task(repo, "recon-merged")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "manifests")
    broker.prepare("recon-live", repo)
    broker.prepare("recon-merged", repo)

    # one lane really is running, per the broker
    m, _ = broker.load_task("recon-live", repo)
    state = broker.read_state(m, repo)
    state["status"] = "running"
    broker._write_state(state, m, repo)

    # the other really is merged: its completion commit is HEAD's ancestor
    head = _git(repo, "rev-parse", "HEAD")
    m2, path2 = broker.load_task("recon-merged", repo)
    m2["completion_commit"] = head
    path2.write_text(json.dumps(m2, indent=2) + "\n", encoding="utf-8")

    doc = make_plan([task("recon-live", state="READY"),
                     task("recon-merged", state="READY")])
    out = P.reconcile(doc, repo)
    states = {t["task_id"]: t["state"] for t in out["tasks"]}
    assert states["recon-live"] == "RUNNING"
    assert states["recon-merged"] == "INTEGRATED"


# ---- frontier arithmetic -------------------------------------------------

def test_priority_orders_the_frontier():
    doc = make_plan([task("low", priority="P3"), task("high", priority="P0"),
                     task("mid", priority="P1")])
    result = P.frontier(doc, caps(worker_slots=2))
    assert result["chosen"] == ["high", "mid"]
    assert [r["task_id"] for r in result["not_chosen"]] == ["low"]


def test_an_unavailable_backend_is_named_not_silently_skipped():
    doc = make_plan([task("aa", backend="cursor")])
    result = P.frontier(doc, caps(backends={"claude": True, "cursor": False}))
    assert result["chosen"] == []
    assert result["not_chosen"][0]["reason"] == P.BACKEND_UNAVAILABLE


def test_a_lock_held_outside_this_plan_still_blocks():
    doc = make_plan([task("aa", resource_profile={"class": "HEAVY",
                                                 "locks": ["blender:zyvrax"]})])
    result = P.frontier(doc, caps(locks_held={"blender:zyvrax": "z-a-master"}))
    assert result["chosen"] == []
    assert "z-a-master" in result["not_chosen"][0]["detail"]


def test_a_running_lane_holds_its_lock():
    doc = make_plan([
        task("running", state="RUNNING",
             resource_profile={"class": "HEAVY", "locks": ["blender:zyvrax"]}),
        task("waiting",
             resource_profile={"class": "HEAVY", "locks": ["blender:zyvrax"]}),
    ])
    result = P.frontier(doc, caps(heavy_slots=4, live_heavy=1))
    assert result["chosen"] == []
    assert result["in_flight"] == ["running"]
    assert result["not_chosen"][0]["reason"] == P.RESOURCE_BLOCKED


def test_a_running_lane_is_in_flight_not_unselected():
    doc = make_plan([task("aa", state="RUNNING")])
    result = P.frontier(doc, caps())
    assert result["in_flight"] == ["aa"] and result["not_chosen"] == []


def test_slot_exhaustion_defers_by_name():
    doc = make_plan([task("aa"), task("bb"), task("cc")])
    result = P.frontier(doc, caps(worker_slots=3, live_workers=2))
    assert len(result["chosen"]) == 1
    assert all(r["reason"] == P.RESOURCE_BLOCKED
               for r in result["not_chosen"])
    assert all("no free worker slot" in r["detail"]
               for r in result["not_chosen"])


def test_a_blocked_dependency_carries_the_names_it_waits_on():
    doc = make_plan([task("aa", state="RUNNING"), task("bb", depends_on=["aa"])])
    result = P.frontier(doc, caps())
    row = next(r for r in result["not_chosen"] if r["task_id"] == "bb")
    assert row["reason"] == P.BLOCKED_DEPENDENCY and "aa" in row["detail"]


def test_terminal_tasks_are_neither_chosen_nor_deferred():
    doc = make_plan([task("done", state="INTEGRATED"), task("aa")])
    result = P.frontier(doc, caps())
    assert result["chosen"] == ["aa"]
    assert [r["task_id"] for r in result["not_chosen"]] == []


def test_reasons_are_complete_accepts_a_well_formed_frontier():
    doc = make_plan([task("aa"), task("bb", human_boundary=True),
                     task("cc", depends_on=["aa"]), task("dd", state="RUNNING"),
                     task("ee", state="INTEGRATED")])
    result = P.frontier(doc, caps())
    assert P.reasons_are_complete(doc, result) == []


def test_reasons_are_complete_catches_a_task_nobody_accounted_for():
    doc = make_plan([task("aa"), task("bb")])
    result = P.frontier(doc, caps())
    result["not_chosen"] = []
    result["chosen"] = ["aa"]
    problems = P.reasons_are_complete(doc, result)
    assert any("bb" in p for p in problems)


def test_summarise_counts_states():
    doc = make_plan([task("aa"), task("bb", state="RUNNING"),
                     task("cc", state="RUNNING")])
    assert P.summarise(doc) == {"READY": 1, "RUNNING": 2}
