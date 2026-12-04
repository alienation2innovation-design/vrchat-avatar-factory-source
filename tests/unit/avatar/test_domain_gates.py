"""Domain gates reach the engine, or the engine says CURRENT for nothing.

THE DEFECT THIS FILE EXISTS FOR. `depgraph.DOMAIN_GATES` is a global
registry keyed by bare node_id holding four entries -- `build`,
`physical_qa`, `server`, `unity_import`. `graph_from_document` dropped
each node's `domain_gates` on load, so `gates_for` could only ever
answer from that registry. Every one of the eighteen nodes of
`contracts/pipeline/lord-zyvrax-limb.json` declares `domain_gates`; the
registry knows none of them; so `evaluate_composed` composed all
eighteen as UNGATED and `compose_status` returned CURRENT.

A limb report generated on that engine calls `rig_landmarks` CURRENT
with `shoulder_root_placement` unmeasured. The landmark artifact can
hash perfectly while the shoulder root sits 243 mm from where the
reference silhouette puts it, and only the gate can see that. It is
`compose_status` rule 4 -- "an unmeasured gate is not a passed gate" --
inverted, not by softening the rule but by where the registry lived.

HOW THIS FILE IS BUILT, AND WHY IT IS NOT A SKIP-SHAPED HOLE.

`factory/avatar/depgraph.py` is permanently owned by lane
af-f1-depgraph and forbidden to lane z-domain-gates, so the fix ships
as a proposed replacement for the Lead to apply rather than as an edit.
That means this file has to be truthful on BOTH engines: the committed
one it is committed beside, and the proposed one it is written for.

The Lead has since applied it. The pre-fix branch that measured the
defect has been deleted -- that behaviour can no longer exist, and a
permanently-skipped test reads like coverage without being any.

What remains is `test_the_engine_still_carries_the_fix`, which ASSERTS
the capability instead of branching on it. Every test below asserts
post-fix behaviour, so a revert of `depgraph.py` fails them loudly;
had the branch marker been left in place, the same revert would have
turned this file green by skipping everything -- the precise shape of
the defect this lane exists to close.

The invariants above the branch hold on every engine and are not
conditional at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.avatar import depgraph as D

REPO = Path(__file__).resolve().parents[3]
LIMB_PIPELINE_ID = "lord-zyvrax-limb"
CONTRACT = REPO / "contracts" / "pipeline" / f"{LIMB_PIPELINE_ID}.json"

#: The node the brief names, and the gate a digest cannot see there.
WITNESS_NODE = "rig_landmarks"
WITNESS_GATE = "shoulder_root_placement"


@pytest.fixture(scope="module")
def document() -> dict:
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def graph() -> dict:
    return D.load_graph(LIMB_PIPELINE_ID, REPO)


@pytest.fixture(scope="module")
def green_facts(graph) -> dict:
    """A fact set in which every declared identity input is unmoved.

    THE CONTROL'S PRECONDITION. If the fixture is not identity-current
    then a not-current verdict downstream proves nothing about gates --
    it would just be the digest layer doing its ordinary job. Every
    test that uses this asserts the precondition before drawing a
    conclusion from it.
    """
    values = {name: "unmoved"
              for node in graph["nodes"].values()
              for name in node["identity_inputs"]}
    return D.all_current_facts(graph, values, fingerprint_before="fp")


def _engine_carries_the_fix() -> bool:
    """Does the INSTALLED engine read gates from the loaded contract?

    Measured, not assumed from a version string or a `hasattr` on a
    helper that could exist for another reason: load the real contract
    and look for the declaration on the loaded node.
    """
    try:
        loaded = D.load_graph(LIMB_PIPELINE_ID, REPO)
    except Exception:                                # pragma: no cover
        return False
    return bool(loaded["nodes"][WITNESS_NODE].get("domain_gates"))


ENGINE_CARRIES_THE_FIX = _engine_carries_the_fix()


# =====================================================================
# TRUE ON EVERY ENGINE -- not conditional, and not about the patch
# =====================================================================

def test_the_engine_still_carries_the_fix():
    """The alarm that stops this file from testing nothing.

    Until the Lead applied it, this file branched on
    `ENGINE_CARRIES_THE_FIX` and asserted BOTH engines. The patch is in
    the tree now, so the pre-fix branch has been deleted -- it measured
    behaviour that can no longer exist and would have rotted into
    permanently-skipped noise a reader mistakes for coverage.

    What must not be deleted with it is the guard. Every test below
    asserts post-fix behaviour, so if `depgraph.py` were ever reverted
    they would fail -- but a `skipif` in their place would instead turn
    the whole file green while asserting nothing, which is the exact
    shape of the defect this lane exists to close. So the capability is
    asserted rather than branched on, and a revert is a loud red here
    before it is a quiet CURRENT on eighteen unmeasured nodes.
    """
    assert ENGINE_CARRIES_THE_FIX, (
        "factory/avatar/depgraph.py no longer reads domain_gates from "
        "the loaded contract, so gates_for() has fallen back to the "
        "four-entry global registry and every limb node composes "
        "CURRENT with its declared gates unmeasured. The engine has "
        "been reverted; this is not a test that should be relaxed.")


def test_every_limb_node_declares_the_gates_a_digest_cannot_see(document):
    """The contract's side of the bargain, independent of any engine.

    Eighteen nodes, every one declaring at least one gate. This is what
    makes the defect a defect: the declaration was never missing, it
    was never read.
    """
    nodes = document["nodes"]
    assert len(nodes) == 18
    for node in nodes:
        assert node["domain_gates"], node["node_id"]
        for gate in node["domain_gates"]:
            assert isinstance(gate, str) and gate.strip()

    declared = {n["node_id"]: n["domain_gates"] for n in nodes}
    assert WITNESS_GATE in declared[WITNESS_NODE]
    assert "gary_approved" in declared["gary_visual_approval"]


def test_compose_status_rule_four_is_intact(document):
    """THE RULE THE DEFECT ROUTED AROUND, driven to fire directly.

    `compose_status` was never wrong. Told a node is gated and given no
    verdict it returns UNPROVEN, on both engines. The defect was
    entirely in what `gated` was computed from -- which is why fixing
    this by touching `compose_status` would have been fixing the one
    part that worked.
    """
    ungated = D.compose_status(D.CURRENT, None, gated=False)
    assert ungated["status"] == D.CURRENT

    gated = D.compose_status(D.CURRENT, None, gated=True)
    assert gated["status"] == D.UNPROVEN
    assert gated["decided_by"] == D.DOMAIN_LAYER
    assert "unmeasured gate is not a passed gate" in gated["why"]

    # And a measured, satisfied gate lets the node through, so this is
    # a gate and not a wall.
    satisfied = D.compose_status(D.CURRENT, D.CURRENT, gated=True)
    assert satisfied["status"] == D.CURRENT


def test_the_global_registry_holds_only_the_four_parity_nodes():
    """The registry's shape, pinned.

    Not because four is correct in itself, but because the number is
    the measure of the defect: a global keyed by bare node_id can only
    ever describe the pipelines whose ids someone remembered to add.
    `lord-zyvrax-limb` has eighteen nodes and `bone-move-intention` has
    thirteen, and between them the registry knows nothing about
    thirty-one nodes -- including `build_pc`, `build_android`,
    `local_human_test_pc` and `live_human_test_pc`.

    If this list ever grows a limb node id, someone has taken the
    option this lane rejected: padding the registry per pipeline, which
    fixes one contract and leaves the next author to rediscover the
    same failure.
    """
    assert sorted(D.DOMAIN_GATES) == [
        "build", "physical_qa", "server", "unity_import"]
    assert D.DOMAIN_GATES["build"] == (
        "floor_placement", "assemble_result", "bundle_present")

    document = json.loads(CONTRACT.read_text(encoding="utf-8"))
    limb_ids = {n["node_id"] for n in document["nodes"]}
    assert not (limb_ids & set(D.DOMAIN_GATES)), (
        "a limb node id is in the global registry; the fix is supposed "
        "to be the contract declaration, not a longer global")


def test_the_identity_layer_alone_calls_the_whole_limb_graph_current(
        graph, green_facts):
    """The precondition every gate claim in this file rests on.

    `evaluate` answers the identity question only, and on an unmoved
    fact set it says CURRENT for all eighteen -- correctly. That is
    exactly why the composition layer has to exist: identity-current is
    not permission to ship, and on this graph the two answers must
    differ.
    """
    identity = D.evaluate(graph, green_facts)
    assert len(identity["nodes"]) == 18
    assert all(row["status"] == D.CURRENT
               for row in identity["nodes"].values())


# =====================================================================
# THE POST-FIX ENGINE -- the same controls, answered correctly
# =====================================================================

def test_no_limb_node_composes_current_with_its_gates_unmeasured(
        graph, green_facts):
    """THE CONTROL, answered. Eighteen CURRENT becomes zero.

    Identity is unmoved and every node says so; not one gate has been
    measured; so every node is UNPROVEN and the report says which layer
    decided and which gate is missing. "Nobody measured the shoulder
    root" and "the shoulder root is fine" have stopped producing the
    same answer.
    """
    composed = D.evaluate_composed(graph, green_facts)
    assert composed["current"] == []
    assert len(composed["not_current"]) == 18

    witness = composed["nodes"][WITNESS_NODE]
    assert witness["identity_status"] == D.CURRENT
    assert witness["status"] == D.UNPROVEN
    assert witness["composed_by"] == D.DOMAIN_LAYER
    assert WITNESS_GATE in witness["domain_gates"]
    assert WITNESS_GATE in witness["unmeasured_gates"]


def test_a_measured_gate_still_lets_the_node_through(graph, green_facts):
    """The other half, so the fix is a gate and not a wall.

    An adapter that measures every gate and finds them satisfied gets
    its CURRENT back, decided by both layers together. A change that
    only ever refuses is not a gate, it is an outage.
    """
    domain = {node_id: {"status": D.CURRENT,
                        "why": "measured and satisfied",
                        "gates": {gate: True for gate
                                  in D.gates_for(node)}}
              for node_id, node in graph["nodes"].items()}
    composed = D.evaluate_composed(graph, green_facts, domain=domain)

    assert composed["not_current"] == []
    witness = composed["nodes"][WITNESS_NODE]
    assert witness["status"] == D.CURRENT
    assert witness["composed_by"] == "identity+domain"
    assert witness["unmeasured_gates"] == []


def test_one_unmeasured_gate_is_enough_to_hold_a_node(graph, green_facts):
    """Driven at the granularity that matters.

    Everything measured except `rig_landmarks`, so the refusal cannot
    be blamed on the fixture being empty. One node is held, it is the
    right one, and the report names the gate.
    """
    domain = {node_id: {"status": D.CURRENT}
              for node_id in graph["nodes"]
              if node_id != WITNESS_NODE}
    composed = D.evaluate_composed(graph, green_facts, domain=domain)

    assert composed["not_current"] == [WITNESS_NODE]
    held = composed["nodes"][WITNESS_NODE]
    assert held["status"] == D.UNPROVEN
    assert WITNESS_GATE in held["unmeasured_gates"]


def test_a_contract_may_add_gates_and_may_never_remove_one():
    """THE NON-WEAKENABLE DIRECTION.

    `gates_for` unions the registry floor with the contract's
    declaration instead of letting the contract override it. If a
    contract could override, a pipeline would drop `floor_placement`
    from `build` by declaring a shorter list -- a written softening of
    the gate that exists because an avatar once shipped without anyone
    measuring whether it stood on the floor.

    Both directions are driven: a contract that tries to shorten keeps
    the floor, and a contract that adds keeps its addition.
    """
    shortened = D.gates_for({"node_id": "build",
                             "domain_gates": ["bundle_present"]})
    assert "floor_placement" in shortened
    assert "assemble_result" in shortened
    assert "bundle_present" in shortened

    extended = D.gates_for({"node_id": "build",
                            "domain_gates": ["floor_is_visibly_flat"]})
    assert "floor_is_visibly_flat" in extended
    assert "floor_placement" in extended

    # An id the registry does not know is answered entirely by the
    # contract -- which is the whole point.
    assert D.registry_gates("rig_landmarks") == ()
    assert D.gates_for({"node_id": "rig_landmarks",
                        "domain_gates": [WITNESS_GATE]}) == (WITNESS_GATE,)


def test_a_bare_node_id_is_refused_rather_than_answered_wrongly():
    """The lookup that caused the defect cannot be made by accident.

    `gates_for("rig_landmarks")` had a plausible, wrong answer: `()`.
    That is how the defect survived review -- nothing raised, a real
    tuple came back, and it was empty for a node with three gates. The
    bare-id lookup is still available under a name that says what it
    is, so a caller who genuinely wants the floor can ask for it.
    """
    with pytest.raises(TypeError) as caught:
        D.gates_for("rig_landmarks")
    assert "node mapping" in str(caught.value)

    assert D.registry_gates("rig_landmarks") == ()
    assert D.registry_gates("build") == (
        "floor_placement", "assemble_result", "bundle_present")


def test_a_human_result_is_gated_even_if_it_declares_no_gate(graph):
    """A human result is by construction something no digest can see.

    `gary_visual_approval` declares `gary_approved`, so it is gated
    either way. `bone-move-intention`'s `local_human_test_pc` and
    `live_human_test_pc` declare NOTHING and are in no registry -- and
    those are the rows that model sending a person to a headset. On
    the pre-fix engine both composed CURRENT with nobody having tested
    anything.

    So `is_gated` treats `human_result` as a gate in its own right.
    Someone either looked or they did not, and a digest cannot tell.
    """
    approval = graph["nodes"]["gary_visual_approval"]
    assert approval["human_result"] is True
    assert D.is_gated(approval)

    bare_human = {"node_id": "live_human_test_pc", "human_result": True}
    assert D.gates_for(bare_human) == ()
    assert D.is_gated(bare_human), (
        "a human_result node with no declared gate composes on its "
        "digest alone; that is a green row asserting a human verdict "
        "nobody gave")

    intention = D.load_graph("bone-move-intention", REPO)
    for node_id in ("local_human_test_pc", "live_human_test_pc"):
        assert D.is_gated(intention["nodes"][node_id]), node_id


def test_the_report_names_this_graphs_gated_nodes_not_the_registrys(
        graph, green_facts):
    """The cross-pipeline leak, closed.

    `gated_nodes` is derived from the graph being reported on, so a
    limb report names limb nodes. Previously it published the global
    registry verbatim and a reader of a limb report was told about
    `build`, `server` and `physical_qa`.
    """
    composed = D.evaluate_composed(graph, green_facts)
    assert set(composed["gated_nodes"]) == set(composed["nodes"])
    assert not (set(composed["gated_nodes"]) & set(D.DOMAIN_GATES))
    assert WITNESS_GATE in composed["gated_nodes"][WITNESS_NODE]


def test_gate_coverage_names_the_silence_instead_of_implying_safety(
        graph, green_facts):
    """Absence made visible, because the engine cannot infer it.

    Nothing can tell the engine that an undeclared node OUGHT to carry
    a gate, so it does not guess -- it names which rows composed on
    their digest alone. On the limb graph that list is empty, which is
    a claim worth being able to read. On `bone-move-intention` it is
    not empty, and that is the finding.
    """
    coverage = D.gate_coverage(graph)
    assert set(coverage["gated"]) == set(graph["nodes"])
    assert coverage["ungated"] == []
    assert coverage["undeclared"] == []

    intention = D.load_graph("bone-move-intention", REPO)
    intention_coverage = D.gate_coverage(intention)
    assert "build_pc" in intention_coverage["undeclared"], (
        "bone-move-intention declares no gates and the registry is "
        "keyed `build`, not `build_pc`; that silence is the point")
    assert set(intention_coverage["implicitly_gated_human_results"]) == {
        "local_human_test_pc", "live_human_test_pc"}


def test_the_blind_spot_prose_survives_the_load(graph, green_facts):
    """Eighteen nodes of hand-written prose about what a digest misses,
    and the report was printing an empty list beside every one.

    Not a status bug -- no verdict moved -- but the same false
    reassurance in reader-facing form: "the digest sees everything
    here" and "nobody wrote down what it misses" must not read alike.
    """
    composed = D.evaluate_composed(graph, green_facts)
    for node_id, row in composed["nodes"].items():
        assert row["digest_blind_spots"], node_id
    assert any("243" in spot for spot
               in composed["nodes"][WITNESS_NODE]["digest_blind_spots"])


def test_the_carry_forward_refusal_is_undisturbed():
    """The one rule this change must not touch.

    A `human_result` node bound to a candidate_id and a receipt_sha256
    cannot inherit a PASS across generations, and a contract that
    declared both `human_result` and `carry_forward` is refused at
    load. Gating human results more strictly must not have opened a
    way to carry one forward instead.
    """
    document = {
        "schema": D.GRAPH_SCHEMA,
        "pipeline_id": "control-carry-forward",
        "nodes": [{"node_id": "approval",
                   "produces": "a human verdict",
                   "depends_on": [],
                   "identity_inputs": [],
                   "human_result": True,
                   "domain_gates": ["someone_looked"],
                   "carry_forward": D.MOTION_FINGERPRINT}],
    }
    with pytest.raises(D.GraphError) as caught:
        D.graph_from_document(document, "control-carry-forward")
    assert any("does not inherit the older PASS" in problem
               for problem in caught.value.problems)


def test_an_unusable_gate_name_is_refused_at_load():
    """A gate is matched by name, so a name that cannot match is a gate
    that can never be measured -- and would sit in a contract looking
    like protection.

    Every problem in one pass, the way the rest of this validator
    reports.
    """
    document = {
        "schema": D.GRAPH_SCHEMA,
        "pipeline_id": "control-gate-names",
        "nodes": [{"node_id": "thing",
                   "produces": "a thing",
                   "depends_on": [],
                   "identity_inputs": [],
                   "domain_gates": ["Floor Placement", "ok_gate",
                                    "ok_gate"]}],
    }
    with pytest.raises(D.GraphError) as caught:
        D.graph_from_document(document, "control-gate-names")
    problems = " ".join(caught.value.problems)
    assert "Floor Placement" in problems
    assert "repeats a gate" in problems
