"""The AF-DCC pilot graph, and the authority it must not claim.

WHY THE PROOFS ARE RUN DIRECTLY. `compile_workflow` takes over five
minutes because it indexes the whole tree, which is not an inner-loop
cost. These tests apply the same nine proof functions to the pilot's
own nodes, so a proof that starts failing is caught here rather than at
a release boundary.

WHY ONLY ONE NODE IS DECLARED. Proof 9 says it in its own words: "a
stage that has never run has no evidence, so it cannot round-trip. That
is the correct answer, not a gap to paper over." Five of the six pilot
stages have never run and four cannot until two uninstalled
applications are installed and licensed. Declaring them as `nodes`
would add five permanently-uncompiled stages to a repository-wide count
that is already FAIL, and prove nothing. They live in `planned_nodes`,
which the compiler does not read.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.workflow import compile as W

REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT = (REPO_ROOT / "contracts" / "pipeline"
            / "professional-dcc-pilot.json")
DAG = REPO_ROOT / "agents" / "dag" / "af-dcc.json"

GRAPH = json.loads(CONTRACT.read_text(encoding="utf-8"))
MISSION = json.loads(DAG.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def world():
    """Everything the nine proofs need, indexed once."""
    from factory.supervisor import lease

    parsed, statuses = W._contract_facts(REPO_ROOT)
    return {
        "invoked": W._invocation_index(REPO_ROOT),
        "evidence": W._evidence_index(REPO_ROOT),
        "parsed": parsed,
        "statuses": statuses,
        "superseded": W._superseded_paths(REPO_ROOT),
        "unleased": set(lease.unleased_blend_writers(REPO_ROOT)),
        "registries": W._gate_registries(REPO_ROOT),
    }


def _proofs(node, world) -> list:
    return [
        W._prove_entrypoint_resolves(REPO_ROOT, node),
        W._prove_reachable(REPO_ROOT, node, world["invoked"]),
        W._prove_contracts_parsed(REPO_ROOT, node, world["parsed"]),
        W._prove_gates_registered(node, world["registries"]),
        W._prove_resource_enforced(REPO_ROOT, node, world["unleased"]),
        W._prove_evidence_producible(REPO_ROOT, node),
        W._prove_authority_ratified(REPO_ROOT, node, world["statuses"]),
        W._prove_not_superseded(node, world["superseded"]),
        W._prove_round_trip(REPO_ROOT, node, world["invoked"],
                            world["evidence"]),
    ]


# ------------------------------------------------- the declared node

@pytest.mark.parametrize("node", GRAPH["nodes"],
                         ids=[n["node_id"] for n in GRAPH["nodes"]])
def test_every_declared_node_satisfies_all_nine_proofs(node, world):
    failures = [(p["proof"], p.get("why")) for p in _proofs(node, world)
                if not p["ok"]]
    assert failures == [], (
        f"{node['node_id']} is declared as a compilable node and does not "
        f"compile. Either make the stage produce what it claims, or move "
        f"it to planned_nodes: {failures}")


def test_the_declared_node_actually_ran(world):
    """Its evidence exists and names the stage back."""
    node = GRAPH["nodes"][0]
    assert node["node_id"] == "dcc_capability_ready"
    for pattern in node["produces_paths"]:
        matches = list(REPO_ROOT.glob(pattern))
        assert matches, f"{pattern} does not exist; the stage never ran"
        document = json.loads(matches[0].read_text(encoding="utf-8"))
        assert document["stage"] == node["node_id"]
        assert document["exit_code"] == 1, (
            "both tools are ABSENT on this machine, so the probe exits 1; "
            "a 0 here would mean the evidence was not produced by the run")


# --------------------------------------------- the undeclared five

def test_the_planned_nodes_are_not_compiled_and_say_why():
    planned = GRAPH["planned_nodes"]
    assert len(planned) == 5
    for node in planned:
        assert node["blocked_by"], node["node_id"]


def test_a_planned_node_would_not_compile_if_declared(world):
    """The negative fixture for the split.

    If a planned node WOULD compile, leaving it out understates the
    pipeline. This proves the split is measured rather than assumed.
    """
    node = dict(GRAPH["planned_nodes"][0])
    node.setdefault("produces_paths", [
        "builds/_work/af-dcc-pilot/never-produced/*.json"])
    failures = [p["proof"] for p in _proofs(node, world) if not p["ok"]]
    assert failures, (
        "a planned node compiles; move it into `nodes` rather than "
        "leaving the pipeline understated")


def test_the_two_halves_name_the_same_six_stages():
    """The contract and the mission graph agree, by test."""
    contract_ids = {n["node_id"] for n in GRAPH["nodes"]}
    contract_ids |= {n["node_id"] for n in GRAPH["planned_nodes"]}
    mission_ids = {n["task_id"].replace("-", "_") for n in MISSION["nodes"]}
    assert contract_ids == mission_ids


# ------------------------------------------- what may never be claimed

def test_the_pilot_never_claims_repository_authority():
    assert GRAPH["repository_authority"]["workflow_authoritative"].startswith(
        "FAIL")
    assert MISSION["repository_authority"]["workflow_authoritative"] == "FAIL"
    assert "cite the measured number" in \
        MISSION["repository_authority"]["the_rule"]


def test_the_contract_claims_no_ratification():
    assert GRAPH["status"] == "PROPOSED_NOT_RATIFIED"
    assert "carries no authority of its own" in GRAPH["ruled_by"]


def test_the_pipeline_approves_nothing():
    assert GRAPH["approves"].startswith("NOTHING")
    for word in ("visual approval", "promotion", "publishing",
                 "HUMAN_TEST_READY"):
        assert word.lower() in GRAPH["approves"].lower()


def test_the_visual_review_stage_has_no_machine_exit():
    terminal = [n for n in GRAPH["planned_nodes"] if n.get("terminal")]
    assert len(terminal) == 1
    node = terminal[0]
    assert node["node_id"] == "dcc_visual_review_required"
    assert node["entrypoint"] is None
    assert node["resource"] == "human"


def test_exactly_one_node_takes_the_blender_lease():
    everything = GRAPH["nodes"] + GRAPH["planned_nodes"]
    blender = [n for n in everything if n.get("resource") == "blender"]
    assert [n["node_id"] for n in blender] == ["dcc_candidate_ingested"]


def test_the_mission_graph_is_not_schedulable():
    """Nothing here is startable, and that is not 'finished'."""
    states = {n["state"] for n in MISSION["nodes"]}
    assert states <= {"DELIVERED", "BLOCKED"}
    for node in MISSION["nodes"]:
        if node["state"] == "BLOCKED":
            assert node["idle_reason"]
            assert node["blocked_by"]
    assert "not evidence that the milestone is finished" in \
        MISSION["scheduling_policy"]["note"]


def test_the_open_ruling_is_recorded_as_not_asked():
    open_ones = {d["id"]: d for d in MISSION["human_decisions_outstanding"]}
    assert open_ones["declared-replacement-convention"]["asked"] is False
    assert "commit message is not a ratification" in \
        open_ones["declared-replacement-convention"]["why_it_is_open"]
