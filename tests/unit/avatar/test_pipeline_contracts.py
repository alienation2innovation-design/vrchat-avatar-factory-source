"""Identity is not validity, and the graph now says which it measured.

AF-F1 Lane D delivered a dependency graph that agrees with
`parity.chain()` link for link, and then spent four of its five open
items telling the Lead what that agreement does NOT mean. Every one of
them is settled here, and each is driven to fire rather than merely
observed.

    "A digest engine cannot see the FLOOR GATE ... a build node CURRENT
     in this graph is current in IDENTITY ONLY. The agreement holds
     today because those gates happen to pass on the live tree -- which
     is precisely the shape of the defect that cost a physical test."

    "Two of the six parity rows compare a status with itself ...
     Agreement on 4 of 6 is the real result; the Lead should not read
     6/6 as six checks."

    "The two engines' vocabularies genuinely differ on BROKEN, and this
     graph never emits BROKEN from its own digest path."

    "contracts/pipeline/<pipeline-id>.json does not exist and only the
     Lead may create it."
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.avatar import depgraph as D

import pipelinecontracts

REPO = Path(__file__).resolve().parents[3]
CONTRACT_DIR = REPO / "contracts" / "pipeline"


# ---------------------------------------------------------------------
# DECISION 13 -- the contract exists, and cannot drift
# ---------------------------------------------------------------------

@pytest.mark.parametrize("pipeline_id", [D.PARITY_PIPELINE_ID,
                                         D.INTENTION_PIPELINE_ID])
def test_the_contract_file_exists_where_the_loader_looks(pipeline_id):
    """`contract_path` and `load_graph` were built for a file nobody
    was allowed to write. It is written."""
    path = D.contract_path(pipeline_id, REPO)
    assert path.is_file(), path
    assert path.parent == CONTRACT_DIR


@pytest.mark.parametrize("pipeline_id", [D.PARITY_PIPELINE_ID,
                                         D.INTENTION_PIPELINE_ID])
def test_the_contract_loads_to_the_same_graph_as_the_module(pipeline_id):
    """THE DRIFT GUARD, on the LOADED GRAPH rather than the bytes.

    The file carries operator-facing annotations the loader ignores --
    `domain_gates`, `digest_blind_spots`, the prose. Comparing bytes
    would forbid those; comparing the loaded graph is what actually
    matters, because that is the object every consumer gets.
    """
    from_file = D.load_graph(pipeline_id, REPO)
    from_module = (D.parity_graph() if pipeline_id == D.PARITY_PIPELINE_ID
                   else D.intention_graph())
    assert from_file["nodes"] == from_module["nodes"]
    assert from_file["order"] == from_module["order"]
    assert from_file["externals"] == from_module["externals"]


def test_the_generator_check_mode_agrees():
    assert pipelinecontracts.main(["--check"]) == 0


def test_the_contract_carries_the_gates_a_digest_cannot_see():
    """The annotation is the point: an operator reading the contract
    must be able to see which facts the digest engine is blind to."""
    document = json.loads(
        (CONTRACT_DIR / f"{D.PARITY_PIPELINE_ID}.json").read_text(
            encoding="utf-8"))
    nodes = {n["node_id"]: n for n in document["nodes"]}
    assert nodes["build"]["domain_gates"] == [
        "floor_placement", "assemble_result", "bundle_present"]
    assert any("FLOOR GATE" in s
               for s in nodes["build"]["digest_blind_spots"])
    assert "server_verified" in nodes["server"]["domain_gates"]
    # A node with nothing hidden from a digest declares no gates.
    assert "domain_gates" not in nodes["source"]


def test_the_contract_is_written_with_lf():
    for path in CONTRACT_DIR.glob("*.json"):
        assert b"\r\n" not in path.read_bytes(), path


# ---------------------------------------------------------------------
# DECISIONS 10 and 12 -- composition, each rule driven to fire
# ---------------------------------------------------------------------

def test_a_gated_node_with_no_domain_verdict_is_never_current():
    """THE RULE THAT MATTERS.

    "nobody measured the floor" and "the floor is fine" must not
    produce the same answer. A build whose digest is perfectly current
    is UNPROVEN until an adapter says otherwise.
    """
    verdict = D.compose_status(D.CURRENT, None, gated=True)
    assert verdict["status"] == D.UNPROVEN
    assert verdict["decided_by"] == D.DOMAIN_LAYER
    assert "unmeasured gate is not a passed gate" in verdict["why"]


def test_an_ungated_node_with_a_current_identity_is_current():
    """The control. Without it the rule above would just be 'nothing is
    ever current', which is not a check."""
    verdict = D.compose_status(D.CURRENT, None, gated=False)
    assert verdict["status"] == D.CURRENT
    assert verdict["decided_by"] == D.IDENTITY_LAYER


def test_a_domain_adapter_may_contribute_broken():
    """The digest path can never emit BROKEN, because it only knows
    that identity moved. An adapter that MEASURED a contradiction can,
    and it outranks a current digest."""
    verdict = D.compose_status(D.CURRENT, D.BROKEN, gated=True)
    assert verdict["status"] == D.BROKEN
    assert verdict["decided_by"] == D.DOMAIN_LAYER


def test_broken_outranks_a_stale_identity_too():
    verdict = D.compose_status(D.STALE, D.BROKEN, gated=True)
    assert verdict["status"] == D.BROKEN


def test_a_moved_identity_beats_a_passing_gate():
    """A gate that passed was measured on DIFFERENT BYTES.

    This is the direction the old ad-hoc mechanisms got wrong: a
    behavioural PASS recorded against an older master is not evidence
    about the current one.
    """
    verdict = D.compose_status(D.STALE, D.CURRENT, gated=True)
    assert verdict["status"] == D.STALE
    assert verdict["decided_by"] == D.IDENTITY_LAYER
    assert "measured on different bytes" in verdict["why"]


def test_current_requires_both_layers_to_agree():
    verdict = D.compose_status(D.CURRENT, D.CURRENT, gated=True)
    assert verdict["status"] == D.CURRENT
    assert verdict["decided_by"] == "identity+domain"


@pytest.mark.parametrize("domain", [D.UNPROVEN, D.ABSENT])
def test_a_current_identity_does_not_survive_an_unsatisfied_gate(domain):
    verdict = D.compose_status(D.CURRENT, domain, gated=True)
    assert verdict["status"] == domain
    assert "not permission to ship" in verdict["why"]


def test_an_unknown_domain_status_is_refused_not_downgraded():
    """Silently treating 'CURRRENT' as not-current would hide a typo as
    a failure, which reads as a working check for as long as nobody
    looks -- the same argument `_check_facts` already makes."""
    graph = D.parity_graph()
    facts = _all_current_facts(graph)
    with pytest.raises(D.GraphError) as exc:
        D.evaluate_composed(graph, facts,
                            domain={"build": {"status": "CURRRENT"}})
    assert any("CURRRENT" in p for p in exc.value.problems)


def test_a_domain_verdict_for_a_node_outside_the_graph_is_refused():
    graph = D.parity_graph()
    facts = _all_current_facts(graph)
    with pytest.raises(D.GraphError) as exc:
        D.evaluate_composed(graph, facts,
                            domain={"nowhere": {"status": D.CURRENT}})
    assert any("nowhere" in p for p in exc.value.problems)


# ---------------------------------------------------------------------
# The composed report, end to end on the parity graph
# ---------------------------------------------------------------------

def _all_current_facts(graph):
    """A fact set in which every identity digest is current."""
    values = {
        "master.sha256": "a" * 64,
        "fbx.sha256": "b" * 64,
        "textures.digest": "c" * 64,
        "unity_import.sha256": "d" * 64,
    }
    return D.all_current_facts(graph, values)


def test_every_gated_node_is_unproven_when_no_adapter_speaks():
    """THE HEADLINE. A graph whose digests are ALL current still
    reports four nodes not-current, because four nodes carry gates a
    digest cannot see and nobody measured them.

    Under `evaluate` alone every one of these is CURRENT -- which is
    exactly the reading that would let a green report describe an
    avatar whose floor placement was never checked.
    """
    graph = D.parity_graph()
    facts = _all_current_facts(graph)

    identity_only = D.evaluate(graph, facts)
    assert all(row["status"] == D.CURRENT
               for row in identity_only["nodes"].values()), \
        "the fixture must be identity-current, or this proves nothing"

    composed = D.evaluate_composed(graph, facts)
    assert composed["current"] == ["fbx", "source"]
    assert composed["not_current"] == [
        "build", "physical_qa", "server", "unity_import"]
    for node_id in composed["not_current"]:
        row = composed["nodes"][node_id]
        assert row["identity_status"] == D.CURRENT
        assert row["status"] == D.UNPROVEN
        assert row["domain_gates"]


def test_the_floor_gate_is_what_holds_the_build_node_back():
    graph = D.parity_graph()
    facts = _all_current_facts(graph)
    composed = D.evaluate_composed(graph, facts)
    build = composed["nodes"]["build"]
    assert "floor_placement" in build["domain_gates"]
    assert any("FLOOR GATE" in s for s in build["digest_blind_spots"])


def test_a_satisfied_adapter_lets_the_chain_go_current():
    """Both halves, so the gate is a gate and not a wall."""
    graph = D.parity_graph()
    facts = _all_current_facts(graph)
    domain = {node: {"status": D.CURRENT, "why": "measured and satisfied"}
              for node in D.DOMAIN_GATES}
    composed = D.evaluate_composed(graph, facts, domain=domain)
    assert composed["not_current"] == []
    assert composed["nodes"]["build"]["composed_by"] == "identity+domain"


def test_one_failed_floor_gate_breaks_the_build_and_says_so():
    graph = D.parity_graph()
    facts = _all_current_facts(graph)
    domain = {node: {"status": D.CURRENT} for node in D.DOMAIN_GATES}
    domain["build"] = {"status": D.BROKEN,
                       "why": "placement measured: the avatar is not "
                              "standing on the floor"}
    composed = D.evaluate_composed(graph, facts, domain=domain)
    assert composed["nodes"]["build"]["status"] == D.BROKEN
    assert composed["nodes"]["build"]["identity_status"] == D.CURRENT
    assert "not standing" in composed["nodes"]["build"]["domain_why"]


def test_the_identity_only_report_is_preserved_beside_the_composed_one():
    """`agreement()` compares the IDENTITY answer against parity, and
    that number is already recorded in the lane's evidence. Composition
    must not move it."""
    graph = D.parity_graph()
    facts = _all_current_facts(graph)
    composed = D.evaluate_composed(graph, facts)
    assert set(composed["identity_only"]) == set(composed["nodes"])
    assert all(row["status"] == D.CURRENT
               for row in composed["identity_only"].values())


# ---------------------------------------------------------------------
# DECISION 11 -- four independent comparisons, not six
# ---------------------------------------------------------------------

def test_the_blind_spots_name_the_two_rows_that_are_not_comparable():
    """Server and physical QA are adapter/status nodes, not digest
    checks. VRChat publishes no bundle hash and an attestation is a
    ledger row, so comparing them with parity compares a value with
    itself."""
    assert "not digest-comparable at all" in \
        D.DIGEST_BLIND_SPOTS["server"][0]
    assert "not digest-comparable at all" in \
        D.DIGEST_BLIND_SPOTS["physical_qa"][0]
    for node in ("source", "fbx", "unity_import", "build"):
        assert not any("not digest-comparable" in s
                       for s in D.DIGEST_BLIND_SPOTS[node])


def test_every_node_that_is_not_digest_comparable_carries_a_gate():
    """The two claims must agree: a row that a digest cannot check at
    all is exactly a row whose verdict has to come from an adapter.

    UPDATED, not weakened. `gates_for` takes the node rather than a
    node_id now -- a bare id could only ever be answered from the
    global registry, and that lookup is what reported eighteen gated
    limb nodes as ungated. The assertion is unchanged in substance and
    is now made against the LOADED graph, so it covers the contract's
    declaration as well as the registry floor instead of the floor
    alone.
    """
    graph = D.parity_graph()
    for node_id, spots in D.DIGEST_BLIND_SPOTS.items():
        if any("not digest-comparable at all" in s for s in spots):
            assert D.gates_for(graph["nodes"][node_id]), node_id


def test_the_gate_registry_is_a_floor_a_contract_can_never_lower():
    """A contract may ADD gates to a node and may never remove one the
    engine already knows.

    The alternative -- letting the contract override -- would mean a
    pipeline could drop `floor_placement` from `build` by declaring a
    shorter list, which is a written softening of the gate that exists
    because an avatar once shipped without anyone measuring whether it
    stood on the floor. `gates_for` unions, so the only direction a
    contract can move a node is stricter. Driven to fire on a node
    that tries.
    """
    node = {"node_id": "build", "domain_gates": ["bundle_present"]}
    gates = D.gates_for(node)
    assert "floor_placement" in gates
    assert "assemble_result" in gates
    assert "bundle_present" in gates

    adds = D.gates_for({"node_id": "build",
                        "domain_gates": ["floor_is_visibly_flat"]})
    assert "floor_is_visibly_flat" in adds
    assert "floor_placement" in adds
