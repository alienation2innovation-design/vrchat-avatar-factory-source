"""Mechanics-only incompleteness stays visible Lead work without fictitious workers.

All candidates, records and mission ledgers are disposable toy files. These tests
exercise the real finish reader and mission planner; no application is launched.
"""
import hashlib
import json

import pytest

from factory.avatar import coverage as CV, finish as FIN, region_mechanics as RM
from tests.fixtures.finish_mission import handlers, toy
from tests.unit.avatar.test_region_mechanics import (
    _declare_anatomy,
    _write,
    good_record,
    repo as mechanics_repo,
)
from tools.af import mission as M

pytestmark = pytest.mark.record_not_live


@pytest.fixture(autouse=True)
def no_host_probe(monkeypatch):
    monkeypatch.setenv("AF_MISSION_NO_HOST_PROBE", "1")


def _toy(repo, *, condition="missing", obligations=None):
    t = toy.make(repo, "avatar-a", [], aesthetic=[("style", "style")], obligations=obligations)
    rec = good_record(repo)
    t["sha"] = rec["candidate"]["sha256"]
    t["candidate"] = repo / "assets/candidate.blend"
    if condition == "stale":
        t["candidate"] = repo / "assets/candidate_b.blend"
        t["sha"] = hashlib.sha256(t["candidate"].read_bytes()).hexdigest()
    pointer = repo / "avatar-projects/avatar-a/ship/SHIP-CANDIDATE-t1.json"
    data = json.loads(pointer.read_text(encoding="utf-8"))
    data.update(current_sha256=t["sha"], candidate_path=str(t["candidate"]))
    pointer.write_text(json.dumps(data), encoding="utf-8")
    if condition != "undeclared":
        _declare_anatomy(repo, "avatar-a", {
            "kind": "creature", "arm_chains": [], "hands": {},
            "additional_regions": [{"region": "hip-left", "structure_kind": "ball_joint", "human_mechanics": True}],
        })
    if condition == "failed":
        rec["joints"][0]["existing"]["location_m"] = [0.3, 0.0, 0.5]
    if condition != "missing":
        _write(repo, rec)
    return t


def _status(t):
    return FIN.finish_status(t["repo"], t["product"], t["sha"])


def _forbidden_launcher(*args):
    pytest.fail("Lead-owned verification was dispatched as an executable worker")


@pytest.mark.parametrize("condition", ["missing", "stale", "failed"])
def test_mechanics_blockers_yield_exact_candidate_lead_actions(mechanics_repo, condition):
    t = _toy(mechanics_repo, condition=condition)
    st = _status(t)
    assert st["state"] == FIN.NOT_COMPLETE
    assert st["technical_open"] == [] and st["coverage"]["unverified"] == []
    assert len(st["next_actions"]) == 1
    action = st["next_actions"][0]
    assert action["action"] == "VERIFY_REGION_MECHANICS"
    assert action["obligation"] == "region-mechanics|hip-left"
    assert action["region"] == "hip-left"
    assert action["candidate_sha256"] == t["sha"] and action["product"] == "avatar-a"
    assert action["owner"] == "Lead" and action["dispatchable"] is False
    assert action["evidence_problems"]
    assert action["criterion"]["text"]
    assert st["waiting_human"] == []


def test_undeclared_anatomy_yields_coverage_work_without_invented_regions(mechanics_repo):
    t = _toy(mechanics_repo, condition="undeclared")
    st = _status(t)
    assert st["state"] == FIN.NOT_COMPLETE
    assert len(st["next_actions"]) == 1
    action = st["next_actions"][0]
    assert action["action"] == "DECLARE_ANATOMY_COVERAGE"
    assert action["obligation"] == "region-mechanics|anatomy"
    assert action["owner"] == "Lead" and action["dispatchable"] is False
    assert action["candidate_sha256"] == t["sha"] and action["product"] == "avatar-a"
    assert action["evidence_problems"] == [st["region_mechanics_coverage"]["coverage_gap"]]


def test_verified_mechanics_create_no_work_and_allow_technical_completion(mechanics_repo):
    t = _toy(mechanics_repo, condition="good")
    st = _status(t)
    assert st["state"] == FIN.COMPLETE
    assert st["region_mechanics"]["hip-left"]["overall"] == RM.VERIFIED
    assert st["next_actions"] == [] and st["reasons"] == []


def test_finish_uses_one_mechanics_snapshot_for_reasons_and_actions(mechanics_repo, monkeypatch):
    t = _toy(mechanics_repo)
    original = RM.product_status
    reads = []

    def once(*args, **kwargs):
        assert not reads, "mechanics evidence was reread while deriving one finish result"
        reads.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(RM, "product_status", once)
    st = _status(t)
    assert st["state"] == FIN.NOT_COMPLETE
    assert st["next_actions"][0]["obligation"] == "region-mechanics|hip-left"


def test_explicit_nondispatchable_work_stays_with_lead_even_with_engineering_history(mechanics_repo):
    t = _toy(mechanics_repo)
    st = _status(t)
    # This also protects callers other than finish_status: the explicit flag is
    # the boundary, independent of an action name or a configured handler.
    action = {"action": "MEASURE", "obligation": "manual-check", "owner": "Lead", "dispatchable": False}
    st["next_actions"] = [action]
    led = [{"event": "engineering_requested", "defect_id": "manual-check", "ts": "2026-11-21T00:00:00Z"}]
    plan = M.plan_from_status(t["repo"], M.binding(t["repo"], t["product"], t["avatar_id"]), st, led, M.config(t["repo"], t["product"]))
    assert plan["tasks"] == []
    assert plan["lead_work"] == [action]


def test_mechanics_only_cycles_surface_lead_work_without_launcher_or_engineering(mechanics_repo):
    t = _toy(mechanics_repo)
    for _ in range(2):
        result = M.cycle(t["repo"], t["product"], t["avatar_id"], launcher=_forbidden_launcher)
        assert result["state"] == "LEAD_DECISION_NEEDED"
        assert result["launched"] == []
        assert result["detail"]["lead_work"][0]["obligation"] == "region-mechanics|hip-left"
    assert not any(r["event"] in ("launched", "engineering_requested") for r in M.ledger(t["repo"], t["product"]))


def test_lead_work_does_not_become_a_human_wait_when_a_separate_human_item_exists(mechanics_repo, monkeypatch):
    t = _toy(mechanics_repo)
    st = _status(t)
    st["next_actions"].append({"action": "RESOLVE_RECORDED_DISPOSITION", "defect_id": "human-choice", "owner": "Gary"})
    monkeypatch.setattr(M.FIN, "finish_status", lambda *args, **kwargs: st)
    result = M.cycle(t["repo"], t["product"], t["avatar_id"], launcher=_forbidden_launcher)
    assert result["state"] == "LEAD_DECISION_NEEDED"
    assert result["detail"]["lead_work"][0]["owner"] == "Lead"
    assert not result["launched"]


@pytest.mark.parametrize("relationship, expected", [
    ("independent", "LEAD_DECISION_NEEDED"),
    ("same_obligation", "BLOCKED_ENGINEERING"),
    ("dependent", "BLOCKED_ENGINEERING"),
])
def test_exhausted_engineering_does_not_hide_independent_lead_work(mechanics_repo, monkeypatch, relationship, expected):
    t = _toy(mechanics_repo)
    r, p, avatar = t["repo"], t["product"], t["avatar_id"]
    st = _status(t)
    exhausted = "region-mechanics|hip-left" if relationship == "same_obligation" else "unrelated-exhausted-defect"
    if relationship == "dependent":
        st["next_actions"][0]["unresolved_dependencies"] = [exhausted]
    monkeypatch.setattr(M.FIN, "finish_status", lambda *args, **kwargs: st)
    b, cfg = M.binding(r, p, avatar), M.config(r, p)
    M.ledger_append(r, p, "inputs_changed", defect_id=exhausted, fp=M._input_fp(r, p, exhausted, b, cfg))
    for _ in range(4):
        M.ledger_append(r, p, "engineering_requested", defect_id=exhausted)

    for _ in range(2):
        result = M.cycle(r, p, avatar, launcher=_forbidden_launcher)
        assert result["state"] == expected
        assert result["detail"]["lead_work"][0]["obligation"] == "region-mechanics|hip-left"
        assert result["detail"]["exhausted"] == [exhausted]
        assert result["launched"] == []
    led = M.ledger(r, p)
    assert sum(row["event"] == "engineering_requested" for row in led) == 4
    assert sum(row["event"] == "exhausted" for row in led) == 1
    assert sum(row["event"] == "inputs_changed" for row in led) == 1
    assert not any(row["event"] == "launched" for row in led)


def test_independent_executable_work_finishes_while_mechanics_stays_with_lead(mechanics_repo):
    t = _toy(mechanics_repo, obligations=[{"item": "hem", "kind": "deformation"}])

    def execute_toy_measurement(repo, binding, task, cfg):
        assert task["_action"] == "MEASURE" and task["_defect"] == "hem|deformation"
        result = handlers.cover({"repo": repo, "config": cfg, "spec": {
            "product": binding["product"], "lineage": binding["lineage"],
            "candidate_sha256": binding["candidate_sha256"], "defect_id": task["_defect"],
        }})
        assert result["status"] == "done"
        M.ledger_append(repo, binding["product"], "collected", task_id=task["task_id"], key=task["_key"], status="done")
        return 0

    first = M.cycle(t["repo"], t["product"], t["avatar_id"], launcher=execute_toy_measurement)
    assert first["state"] == "WORKING" and len(first["launched"]) == 1
    assert first["detail"]["lead_work"][0]["obligation"] == "region-mechanics|hip-left"
    assert CV.status(t["repo"], t["product"], t["sha"])["unverified"] == []
    second = M.cycle(t["repo"], t["product"], t["avatar_id"], launcher=_forbidden_launcher)
    assert second["state"] == "LEAD_DECISION_NEEDED" and second["launched"] == []
    assert second["detail"]["lead_work"][0]["candidate_sha256"] == t["sha"]
    assert not any(r["event"] == "engineering_requested" for r in M.ledger(t["repo"], t["product"]))
