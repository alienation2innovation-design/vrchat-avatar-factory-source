from pathlib import Path

import pytest

from factory.avatar import mission_check as M

ROOT = Path(__file__).resolve().parents[3]
GOOD = {"milestone": "AF-R15", "lineage": "lord-z-full-rebuild-v1", "task_ids": [], "chronicle_seq_order": None}


def dag(**kw):
    d = {"milestone": "AF-R15", "lineage_id": "lord-z-full-rebuild-v1", "mission_state": "ACTIVE",
         "mission_status": {"active_subset": "lord-z-full-rebuild-v1: the full rebuild"}, "nodes": [{"task_id": "r15a-x"}, {"task_id": "body-1"}]}
    d.update(kw)
    return d


def test_real_dag_allows_the_active_lineage():
    assert M.mission_problems(M.load_dag(ROOT), GOOD) == []


def test_real_dag_refuses_the_historical_hands_first_lineage():
    d = M.load_dag(ROOT)
    ids = [n["task_id"] for n in d["nodes"] if str(n["task_id"]).startswith("r15a-")]
    assert ids
    assert M.mission_problems(d, dict(GOOD, task_ids=ids[:1]))


def test_deferred_mission_cannot_launch_a_body_job():
    assert M.mission_problems(dag(mission_state="DEFERRED"), GOOD)


def test_unreactivated_subset_cannot_launch():
    assert M.mission_problems(dag(mission_status={"active_subset": ""}), GOOD)


def test_foreign_lineage_milestone_and_unknown_task_refused():
    assert M.mission_problems(dag(), dict(GOOD, lineage="other"))
    assert M.mission_problems(dag(), dict(GOOD, milestone="AF-R14"))
    assert M.mission_problems(dag(), dict(GOOD, task_ids=["nope"]))


def test_seq_438_is_not_a_scheduling_order():
    assert M.mission_problems(dag(), dict(GOOD, chronicle_seq_order=438))


def test_require_launchable_raises():
    with pytest.raises(RuntimeError):
        M.require_launchable(ROOT, dict(GOOD, lineage="x"))
