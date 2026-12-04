"""AF-R15 as the Lord Z mission record, executed DIRECTLY by the Lead.

WHY DIRECT, and why this file says so out loud. Every newly committed
`/1` task manifest classifies `LEGACY_UNBOUND_NEW` and every `/2`
manifest classifies `E0_QUARANTINED`; `frontier._QUARANTINED_CLASSES`
excludes both before a worker outcome can close an edge. There is
therefore no honest way for a new broker lane to advance this avatar,
and a scheduling-scope filter or the missing-manifest fallback would be
a fail-open bypass. So the sprint's executable sequencing lives in
`contracts/pipeline/lord-z-components.json`, read by the canonical Lead,
and AF-R15 carries the same nodes as an AUDIT PROJECTION whose every
new node is `DEFERRED` -- the operative fail-closed scheduler state --
so the live frontier can neither start nor complete one of them.

The negative half matters more than the positive: AF-R14's ten declared
READY nodes and every `r15a-*` node are byte-preserved history and must
never satisfy, close or schedule into the new lineage.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.components import mission as M
from factory.components.mission import (
    DirectMissionError,
    DirectMissionPlan,
    load_direct_plan,
    resolve_intake,
)
from tools.af import frontier

REPO_ROOT = Path(__file__).resolve().parents[3]
PLAN_PATH = REPO_ROOT / "contracts" / "pipeline" / "lord-z-components.json"

AF_R14_SHA256 = "0cfff1ef5b0bef1890d0e8995d6463877e02da1ca78138cb5feda2aff7ffdd9d"

EXPECTED_COMPONENT_IDS = {
    "head-face-ears", "neck-shoulders", "torso-back-pelvis",
    "upper-arms-elbows", "forearms-wrists", "hands-digits", "thighs-knees",
    "lower-legs-ankles-feet", "tail", "upper-garments",
    "trousers-sash-panels", "accessories",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def repo_root():
    return REPO_ROOT


@pytest.fixture(scope="module")
def direct_plan():
    return load_direct_plan(PLAN_PATH)


@pytest.fixture(scope="module")
def AF_R14_READY_IDS():
    """Derived from the DAG's own declared states, not typed here."""
    dag = json.loads(
        (REPO_ROOT / "agents/dag/af-r14.json").read_text(encoding="utf-8"))
    derived = {n["task_id"] for n in dag["nodes"] if n.get("state") == "READY"}
    pinned = {
        "z14-parity-130", "z14-mirror-asymmetry", "z12-thumb-flesh",
        "z35-coverage-at-acceptance", "z36-lead-integration-backlog",
        "z37-hand-form-and-uv", "zh5-five-digit-downstream",
        "zh6-request-safety-review", "zh7-retopo-rig-uv-prep",
        "zh8-reference-image-audit",
    }
    assert derived == pinned, (
        "the AF-R14 READY set moved; this fixture pins the ten historical "
        "ids the design isolates and the file must still declare them")
    return derived


# --- isolation of history --------------------------------------------

def test_af_r14_is_byte_identical_and_its_ready_nodes_are_not_direct_work(
        repo_root, AF_R14_READY_IDS):
    assert sha256_file(repo_root / "agents/dag/af-r14.json") == AF_R14_SHA256
    plan = load_direct_plan(repo_root / "contracts/pipeline/lord-z-components.json")
    assert set(plan.task_ids).isdisjoint(AF_R14_READY_IDS)
    for deps in plan.dependencies.values():
        assert set(deps).isdisjoint(AF_R14_READY_IDS)


def test_no_r15a_node_enters_the_direct_plan(direct_plan):
    assert not any(t.startswith("r15a-") for t in direct_plan.task_ids)
    for deps in direct_plan.dependencies.values():
        assert not any(d.startswith("r15a-") for d in deps)
        assert not any(d.startswith("HUMAN_BOUNDARY:r15-generation")
                       for d in deps)


def test_direct_plan_cannot_claim_e0_or_broker_rights(direct_plan):
    assert direct_plan.execution_mode == "CANONICAL_LEAD_DIRECT"
    assert direct_plan.scheduler_authority == "UNRESOLVED"
    assert direct_plan.broker_launch is False
    assert direct_plan.automatic_refill is False


def test_direct_plan_binds_the_exact_mission_and_lineage(direct_plan):
    assert direct_plan.milestone == "AF-R15"
    assert direct_plan.avatar_id == "lord-z"
    assert direct_plan.lineage_id == "lord-z-full-rebuild-v1"
    assert direct_plan.intake_checkpoint_path == (
        "runtime/lord-z/active-intake.json")


def test_live_frontier_cannot_schedule_or_complete_any_direct_lord_z_node():
    direct_ids = set(load_direct_plan(
        REPO_ROOT / "contracts/pipeline/lord-z-components.json").task_ids)
    dag = frontier.load_dag("AF-R15")
    direct_nonhuman = {
        row["task_id"] for row in dag["nodes"]
        if row["task_id"] in direct_ids and row["resource"] != "human"
    }
    assert direct_nonhuman, "the projection must carry the direct nodes"
    result = frontier.evaluate("AF-R15")
    assert direct_ids.isdisjoint(result["ready"])
    assert direct_ids.isdisjoint(result["startable_now"])
    assert direct_ids.isdisjoint(result["done"])
    assert direct_nonhuman <= set(result["closed"])


def test_every_direct_node_is_projected_into_af_r15_as_deferred(direct_plan):
    dag = frontier.load_dag("AF-R15")
    nodes = {n["task_id"]: n for n in dag["nodes"]}
    for tid in direct_plan.task_ids:
        assert tid in nodes, f"{tid} is not projected into AF-R15"
        node = nodes[tid]
        if node["resource"] == "human":
            assert node["state"] in ("NOT_ASKED", "DEFERRED")
            continue
        assert node["state"] == "DEFERRED", tid
        execution = node.get("execution") or {}
        assert execution.get("mode") == "CANONICAL_LEAD_DIRECT", tid
        assert execution.get("scheduler_authority") == "UNRESOLVED", tid
        assert execution.get("broker_launch") is False, tid
    assert dag["avatar_id"] == "lord-z"
    assert dag["lineage_id"] == "lord-z-full-rebuild-v1"
    assert dag["mission_state"] == "ACTIVE"
    assert dag["execution_mode"] == "CANONICAL_LEAD_DIRECT"


def test_the_paid_generation_boundary_is_disconnected_from_the_new_lineage():
    dag = frontier.load_dag("AF-R15")
    nodes = {n["task_id"]: n for n in dag["nodes"]}
    spend = nodes["HUMAN_BOUNDARY:r15-generation-spend"]
    assert spend["state"] == "DEFERRED"
    assert spend.get("lineage") == "HISTORICAL"
    for tid, node in nodes.items():
        assert "HUMAN_BOUNDARY:r15-generation-spend" not in node.get(
            "depends_on", []), f"{tid} still depends on the paid boundary"
    inspection = nodes["r15-generated-master-inspection"]
    assert inspection["state"] == "DEFERRED"
    bound = inspection["bound_sources"]
    assert bound["full_body_master_sha256"] == (
        "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037")
    assert bound["right_hand_master_sha256"] == (
        "4dfb9985181c00bc8fd10c04b56407b0a777f6167ad9fd283d261e9765805aa0")


def test_remaining_r15a_nodes_are_historical_and_unschedulable():
    dag = frontier.load_dag("AF-R15")
    result = frontier.evaluate("AF-R15")
    for node in dag["nodes"]:
        tid = node["task_id"]
        if not tid.startswith("r15a-") and not tid.startswith(
                "HUMAN_BOUNDARY:r15a-"):
            continue
        assert node.get("lineage") == "HISTORICAL", tid
        assert tid not in result["ready"], tid
        assert tid not in result["startable_now"], tid
        if node["resource"] != "human" and node["state"] != "DELIVERED":
            assert node["state"] == "DEFERRED", tid


def test_mutating_a_direct_node_off_deferred_makes_it_schedulable(
        tmp_path, monkeypatch, direct_plan):
    """The regression that proves DEFERRED is doing the work."""
    dag = frontier.load_dag("AF-R15")
    target = next(t for t in direct_plan.task_ids
                  if not direct_plan.dependencies[t]
                  and next(n for n in dag["nodes"]
                           if n["task_id"] == t)["resource"] == "host")
    for node in dag["nodes"]:
        if node["task_id"] == target:
            node["state"] = "READY"
    path = tmp_path / "agents" / "dag" / "af-r15.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dag), encoding="utf-8")
    monkeypatch.setattr(frontier, "REPO", tmp_path)
    result = frontier.evaluate("AF-R15")
    assert target in result["ready"] or target in result["running"], (
        "a direct node taken off DEFERRED must become schedulable, or the "
        "isolation this file asserts is not what keeps it off the board")
    assert target not in result["closed"]


# --- the loader ------------------------------------------------------------

def _doc(**over) -> dict:
    base = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    base.update(over)
    return base


def _write(tmp_path, doc) -> Path:
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_the_plan_is_a_frozen_dataclass_with_tuples(direct_plan):
    assert isinstance(direct_plan, DirectMissionPlan)
    assert isinstance(direct_plan.task_ids, tuple)
    assert all(isinstance(v, tuple) for v in direct_plan.dependencies.values())
    with pytest.raises(Exception):
        direct_plan.broker_launch = True  # type: ignore[misc]


def test_the_twelve_components_are_present_once_each(direct_plan):
    components = [direct_plan.component_of[t] for t in direct_plan.task_ids
                  if direct_plan.component_of.get(t)]
    assert set(components) == EXPECTED_COMPONENT_IDS
    assert len(components) == 12


def test_the_order_is_topological_and_hands_follow_forearms(direct_plan):
    seen = set()
    for tid in direct_plan.task_ids:
        assert set(direct_plan.dependencies[tid]) <= seen, tid
        seen.add(tid)
    by_component = {v: k for k, v in direct_plan.component_of.items()}
    assert by_component["forearms-wrists"] in direct_plan.dependencies[
        by_component["hands-digits"]]
    assert by_component["neck-shoulders"] in direct_plan.dependencies[
        by_component["head-face-ears"]]
    assert by_component["torso-back-pelvis"] in direct_plan.dependencies[
        by_component["neck-shoulders"]]
    assembly = next(t for t in direct_plan.task_ids
                    if t == direct_plan.final_assembly_task_id)
    assert set(by_component.values()) <= set(direct_plan.dependencies[assembly])


@pytest.mark.parametrize("field,value,match", [
    ("milestone", "AF-R16", "milestone"),
    ("avatar_id", "lord-zyvrax", "avatar_id"),
    ("lineage_id", "lord-z-full-rebuild-v2", "lineage_id"),
    ("execution_mode", "BROKER", "execution_mode"),
    ("scheduler_authority", "GRANTED", "scheduler_authority"),
    ("broker_launch", True, "broker_launch"),
    ("automatic_refill", True, "automatic_refill"),
    ("intake_checkpoint_path", "runtime/lord-z/latest.json",
     "intake_checkpoint_path"),
])
def test_loader_refuses_any_other_identity_or_authority(tmp_path, field,
                                                        value, match):
    with pytest.raises(DirectMissionError, match=match):
        load_direct_plan(_write(tmp_path, _doc(**{field: value})))


def test_loader_refuses_duplicate_ids_unknown_deps_and_cycles(tmp_path):
    doc = _doc()
    dup = dict(doc["tasks"][0])
    with pytest.raises(DirectMissionError, match="duplicate"):
        load_direct_plan(_write(tmp_path, _doc(tasks=doc["tasks"] + [dup])))
    doc = _doc()
    doc["tasks"][1]["depends_on"] = ["never-declared"]
    with pytest.raises(DirectMissionError, match="unknown"):
        load_direct_plan(_write(tmp_path, doc))
    doc = _doc()
    a, b = doc["tasks"][0]["task_id"], doc["tasks"][1]["task_id"]
    doc["tasks"][0]["depends_on"] = [b]
    doc["tasks"][1]["depends_on"] = [a]
    with pytest.raises(DirectMissionError, match="cycle"):
        load_direct_plan(_write(tmp_path, doc))


@pytest.mark.parametrize("dep", ["z14-parity-130", "zh8-reference-image-audit",
                                 "r15a-arm-connectors",
                                 "HUMAN_BOUNDARY:r15a-visual-approval"])
def test_loader_refuses_a_dependency_on_history(tmp_path, dep):
    doc = _doc()
    doc["tasks"][1]["depends_on"] = list(doc["tasks"][1]["depends_on"]) + [dep]
    with pytest.raises(DirectMissionError, match="AF-R14|r15a"):
        load_direct_plan(_write(tmp_path, doc), repo_root=REPO_ROOT)


def test_loader_does_not_require_the_ignored_intake_file(direct_plan):
    """A fresh checkout and CI must load the static plan."""
    assert direct_plan.intake_checkpoint_path.startswith("runtime/")
    assert M.INTAKE_CHECKPOINT_PATH == "runtime/lord-z/active-intake.json"
    assert direct_plan.intake_checkpoint_path == M.INTAKE_CHECKPOINT_PATH


# --- the runtime intake resolver ----------------------------------------

def _synthetic_intake(tmp_path, *, tamper=None, selection_over=None):
    record_dir = tmp_path / "builds" / "_lead" / "lord-z-intake" / "20260911T000000"
    record_dir.mkdir(parents=True)
    record = {
        "schema": "af-lord-z-intake/1",
        "repo_root": str(tmp_path),
        "branch": "m1",
        "git_sha": "a" * 40,
        "tracked_status": [],
        "untracked": [{"path": "x.py", "sha256": "b" * 64}],
        "worktrees": [], "process_snapshot": [], "current_status": {},
        "frontiers": {}, "baselines": {},
    }
    record_path = record_dir / "intake.json"
    record_path.write_bytes(json.dumps(record).encode("utf-8"))
    selection = {
        "schema": "af-lord-z-intake-selection/1",
        "intake_record_path": "builds/_lead/lord-z-intake/20260911T000000/intake.json",
        "intake_record_sha256": sha256_file(record_path),
    }
    if selection_over:
        selection.update(selection_over)
    if tamper:
        tamper(record_path)
    sel_path = tmp_path / "runtime" / "lord-z" / "active-intake.json"
    sel_path.parent.mkdir(parents=True)
    sel_path.write_bytes(json.dumps(selection).encode("utf-8"))
    return sel_path


def test_resolve_intake_reopens_the_exact_selected_record(tmp_path):
    sel = _synthetic_intake(tmp_path)
    resolved = resolve_intake(tmp_path, "runtime/lord-z/active-intake.json")
    assert resolved.selection_path == sel
    assert resolved.intake_record_path == (
        tmp_path / "builds/_lead/lord-z-intake/20260911T000000/intake.json")
    assert resolved.intake_record_sha256 == sha256_file(
        resolved.intake_record_path)
    assert resolved.git_sha == "a" * 40
    assert resolved.untracked == (("x.py", "b" * 64),)


def test_resolve_intake_refuses_a_changed_record(tmp_path):
    def tamper(path):
        path.write_bytes(path.read_bytes() + b" ")
    _synthetic_intake(tmp_path, tamper=tamper)
    with pytest.raises(DirectMissionError, match="sha256"):
        resolve_intake(tmp_path, "runtime/lord-z/active-intake.json")


def test_resolve_intake_refuses_a_wrong_schema_or_missing_selection(tmp_path):
    _synthetic_intake(tmp_path, selection_over={"schema": "af-other/1"})
    with pytest.raises(DirectMissionError, match="schema"):
        resolve_intake(tmp_path, "runtime/lord-z/active-intake.json")
    with pytest.raises(DirectMissionError, match="absent"):
        resolve_intake(tmp_path, "runtime/lord-z/missing.json")


def test_resolve_intake_never_scans_for_a_latest_intake(tmp_path):
    _synthetic_intake(tmp_path)
    newer = tmp_path / "builds" / "_lead" / "lord-z-intake" / "20260912T000000"
    newer.mkdir(parents=True)
    (newer / "intake.json").write_bytes(b"{}")
    resolved = resolve_intake(tmp_path, "runtime/lord-z/active-intake.json")
    assert resolved.intake_record_path.parent.name == "20260911T000000"
