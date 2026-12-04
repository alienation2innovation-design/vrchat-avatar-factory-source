"""The Lead may not read an EMPTY SCHEDULER as a FINISHED PRODUCT.

    record_not_live class: deferred_board_reads_as_finished
    (sibling: empty_withheld_list)

AF-R15 is executed CANONICAL_LEAD_DIRECT. Its scheduler authority is
UNRESOLVED and every direct step is projected into the DAG as DEFERRED,
so the frontier has nothing startable, nothing running, nothing
withheld and nothing awaiting review -- by construction. `verdict.
decide()` then falls through to READY_FOR_GARY, "the board is finished;
nothing is left to do", and `af-lead` exits 0.

Measured on this checkout at 04525dd5 before the fix:

    python -m tools.af.lead --milestone af-r15 --avatar-id lord-z
    verdict   READY_FOR_GARY
    why       the board is finished; nothing is left to do
    EXIT=0

while 19 of the direct plan's 25 tasks have no required evidence on
disk. An empty projection says the SCHEDULER found nothing to start; it
says nothing about whether the MISSION is done. Completion is derived
from the direct mission's own evidence, joined -- never from the
absence of scheduler rows.

These are NEGATIVE fixtures: each is a state that fooled the Lead, run
through the REAL CLI entrypoint, asserted to no longer fool it. The last
one is the positive control, so a reader that refuses everything cannot
pass either.
"""
from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from factory.supervisor import verdict as V
from tools.af import frontier
from tools.af import lead as L

REPO_ROOT = Path(__file__).resolve().parents[3]
PLAN_REL = Path("contracts") / "pipeline" / "lord-z-components.json"

FINISHED_WORDS = ("nothing is left to do", "board is finished")


def _deferred_projection(plan_doc):
    """The AF-R15 shape: every direct step projected, every one DEFERRED."""
    return {
        "milestone": "AF-R15",
        "resource_classes": {"blender": {"capacity": 1},
                             "unity": {"capacity": 1},
                             "host": {"capacity": 12}},
        "nodes": [{"task_id": t["task_id"], "state": "DEFERRED",
                   "resource": "host", "writes": True,
                   "depends_on": list(t.get("depends_on") or []),
                   "weight": "small",
                   "execution": {"mode": "CANONICAL_LEAD_DIRECT",
                                 "scheduler_authority": "UNRESOLVED",
                                 "broker_launch": False}}
                  for t in plan_doc["tasks"]],
    }


def _empty_projection():
    return {"milestone": "AF-R15",
            "resource_classes": {"host": {"capacity": 12}},
            "nodes": []}


@contextlib.contextmanager
def _quiet_frontier(dag):
    """Pin the HOST, never the logic: the DAG traversal, the board, the
    verdict ladder and the Lead's derivation are all the real code."""
    pins = [
        mock.patch.object(frontier, "load_dag", lambda m: dag),
        mock.patch.object(frontier, "live_workers_detail", lambda: []),
        mock.patch.object(frontier, "_live_workers", lambda: 0),
        mock.patch.object(frontier, "memory_headroom",
                          lambda: {"total_gib": 64.0, "free_gib": 32.0,
                                   "load_pct": 20, "commit_free_gib": 32.0}),
        mock.patch.object(frontier, "_blender_busy", lambda: False),
        mock.patch.object(frontier, "_lane_outcome", lambda t: None),
        mock.patch.object(frontier, "_has_worktree", lambda t: False),
        mock.patch.object(frontier, "lane_blockers",
                          lambda repo=None: {"human_ruling": [],
                                             "unclassified": [],
                                             "malformed": [],
                                             "unclassified_count": 0,
                                             "malformed_count": 0}),
    ]
    with contextlib.ExitStack() as stack:
        for pin in pins:
            stack.enter_context(pin)
        yield


def _mission_repo(tmp_path, *, present=()):
    """A repo holding the REAL committed direct plan and none of its
    evidence, except the task evidence named in `present`."""
    plan_doc = json.loads((REPO_ROOT / PLAN_REL).read_text(encoding="utf-8"))
    (tmp_path / PLAN_REL).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO_ROOT / PLAN_REL, tmp_path / PLAN_REL)
    for row in plan_doc["tasks"]:
        if row["task_id"] in present or present == "ALL":
            target = tmp_path / row["evidence"]
            if row["evidence"].endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                (target / "fixture.json").write_text("{}", encoding="utf-8")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("{}", encoding="utf-8")
    return plan_doc


def _run_lead(tmp_path, capsys, dag, *extra):
    with _quiet_frontier(dag):
        code = L.main(["--milestone", "af-r15", "--avatar-id", "lord-z",
                       "--repo-root", str(tmp_path), *extra])
    return code, capsys.readouterr().out


@pytest.mark.record_not_live
@pytest.mark.parametrize("projection", ["deferred", "empty"])
def test_an_incomplete_direct_mission_is_not_reported_finished(
        tmp_path, capsys, projection):
    """THE REGRESSION. The real CLI, a deferred (or wholly empty)
    scheduler projection, and a direct mission with no evidence."""
    plan_doc = _mission_repo(tmp_path)
    dag = (_deferred_projection(plan_doc) if projection == "deferred"
           else _empty_projection())

    code, text = _run_lead(tmp_path, capsys, dag)
    for words in FINISHED_WORDS:
        assert words not in text, text
    assert not text.startswith("verdict   " + V.READY_FOR_GARY), text
    assert code != L.EXIT_TERMINAL, (
        f"exit {code}: an incomplete mission may not stop the Lead")

    code, text = _run_lead(tmp_path, capsys, dag, "--json")
    payload = json.loads(text)
    assert payload["verdict"] != V.READY_FOR_GARY
    for words in FINISHED_WORDS:
        assert words not in payload["verdict_row"]["why"]
    status = payload["direct_mission"]
    assert status["product_state"] == "MISSION_INCOMPLETE"
    assert status["complete"] is False
    assert len(status["evidence_absent"]) == len(plan_doc["tasks"])


@pytest.mark.record_not_live
def test_an_unresolved_scheduler_is_named_and_is_not_completion(
        tmp_path, capsys):
    plan_doc = _mission_repo(tmp_path)
    code, text = _run_lead(tmp_path, capsys, _deferred_projection(plan_doc))
    assert "scheduler UNRESOLVED" in text, text
    assert "says nothing about completion" in text, text

    code, text = _run_lead(tmp_path, capsys, _deferred_projection(plan_doc),
                           "--json")
    payload = json.loads(text)
    sched = payload["direct_mission"]["scheduler"]
    assert sched["authority"] == "UNRESOLVED"
    assert sched["is_completion_evidence"] is False


@pytest.mark.record_not_live
def test_present_evidence_without_a_join_is_still_not_completion(
        tmp_path, capsys):
    """Every evidence locator exists -- and that is still only a record.
    A file being there says nothing about whether it belongs to this
    lineage, is current, or was accepted; no such join exists for the
    direct mission yet, so completion is NOT derived."""
    plan_doc = _mission_repo(tmp_path, present="ALL")
    code, text = _run_lead(tmp_path, capsys, _deferred_projection(plan_doc),
                           "--json")
    payload = json.loads(text)
    status = payload["direct_mission"]
    assert status["evidence_absent"] == []
    assert status["product_state"] == "MISSION_COMPLETION_UNJOINED"
    assert status["complete"] is False
    assert payload["verdict"] != V.READY_FOR_GARY
    assert code != L.EXIT_TERMINAL


def test_positive_control_a_joined_complete_mission_leaves_the_verdict(
        tmp_path):
    """POSITIVE CONTROL. When every task's evidence is present AND a
    join confirms it, the direct status says so and the Lead does not
    invent work: the ladder's own verdict stands."""
    from factory.components import mission as M
    from factory.supervisor import board as B

    _mission_repo(tmp_path, present="ALL")
    plan = M.load_direct_plan(tmp_path / PLAN_REL)
    status = M.derive_direct_status(plan, tmp_path,
                                    join=lambda task_id, path: True)
    assert status["product_state"] == "MISSION_COMPLETE"
    assert status["complete"] is True

    with _quiet_frontier(_empty_projection()):
        assessment = B.assess(tmp_path, "af-r15", "lord-z")
    before = assessment["verdict"]
    bound = B.bind_direct_mission(assessment, status)
    assert bound["verdict"] == before
    assert bound["direct_mission"]["complete"] is True


def test_a_milestone_without_a_direct_plan_is_untouched(tmp_path):
    """The derivation binds only the milestone the direct plan names."""
    from factory.components import mission as M

    _mission_repo(tmp_path)
    assert M.governing_plan(tmp_path, "af-r15") is not None
    assert M.governing_plan(tmp_path, "AF-R15") is not None
    assert M.governing_plan(tmp_path, "af-r14") is None
    assert M.governing_plan(tmp_path / "nowhere", "af-r15") is None


def test_the_live_lead_does_not_call_af_r15_finished():
    """LIVE, through the real process: the committed plan, the committed
    AF-R15 projection, this checkout's evidence."""
    done = subprocess.run(
        [sys.executable, "-m", "tools.af.lead", "--milestone", "af-r15",
         "--avatar-id", "lord-z"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
    for words in FINISHED_WORDS:
        assert words not in done.stdout, done.stdout
    assert "verdict   " + V.READY_FOR_GARY not in done.stdout, done.stdout
    assert done.returncode != L.EXIT_TERMINAL, done.stdout
