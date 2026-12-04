"""The dependency graph, and every rule in it shown FIRING.

A check that cannot be made to fail is not a check. That is the lesson
Wave 0 taught and the reason F1 exists, so every rule below has a test
that demonstrates the refusal, not merely a test that passes while the
rule sits inert.

The three that matter most, named so a later reader looks for them:

  * `test_intact_bytes_under_a_moved_ancestor_are_stale` -- propagation,
    the thing nothing in this repository computed.
  * `test_a_human_result_never_carries_forward_even_on_a_hand_built_graph`
    -- the rule that may not be softened, refused at evaluate time and
    not only at load time.
  * `test_the_documented_intention_is_computed_from_one_moved_digest`
    -- "a bone moved, therefore ... are all stale", as a computation.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest

from factory.avatar import depgraph
from factory.avatar import parity
from factory.motion import fingerprint as fingerprint_mod

REPO = Path(__file__).resolve().parents[3]


# --------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------

def _document(*nodes, pipeline_id="p"):
    return {"schema": depgraph.GRAPH_SCHEMA, "pipeline_id": pipeline_id,
            "nodes": list(nodes)}


def _node(node_id, depends_on=(), identity_inputs=(), **extra):
    row = {"node_id": node_id, "produces": f"artefact/{node_id}",
           "depends_on": list(depends_on),
           "identity_inputs": list(identity_inputs)}
    row.update(extra)
    return row


def _linear_graph():
    """source -> middle -> leaf, each binding the one above it."""
    return depgraph.graph_from_document(_document(
        _node("source", identity_inputs=["master.sha256"]),
        _node("middle", ["source"], ["master.sha256"]),
        _node("leaf", ["middle"], ["middle.sha256"])))


def _current_facts(graph, values):
    return depgraph.all_current_facts(graph, values)


# --------------------------------------------------------------------
# the statuses are parity's, by import
# --------------------------------------------------------------------

def test_the_five_statuses_are_parity_s_and_only_current_satisfies():
    assert depgraph.CURRENT == parity.CURRENT
    assert depgraph.STALE == parity.STALE
    assert depgraph.BROKEN == parity.BROKEN
    assert depgraph.UNPROVEN == parity.UNPROVEN
    assert depgraph.ABSENT == parity.ABSENT
    # The half people drop. Absence of evidence is failure.
    assert depgraph.SATISFIED == parity.SATISFIED == (parity.CURRENT,)
    assert set(depgraph.STATUSES) == {
        parity.CURRENT, parity.STALE, parity.BROKEN, parity.UNPROVEN,
        parity.ABSENT}


def test_identity_digest_uses_the_repo_canonical_json():
    values = {"b": 2, "a": 1}
    assert depgraph.identity_digest(values) == depgraph.identity_digest(
        {"a": 1, "b": 2})
    assert fingerprint_mod.canonical(values) == '{"a":1,"b":2}'


# --------------------------------------------------------------------
# the contract refuses
# --------------------------------------------------------------------

def test_a_cycle_is_refused_and_the_cycle_is_named():
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.graph_from_document(_document(
            _node("a", ["c"]), _node("b", ["a"]), _node("c", ["b"])))
    problems = " ".join(caught.value.problems)
    assert "cycle" in problems
    for node_id in ("'a'", "'b'", "'c'"):
        assert node_id in problems


def test_an_edge_to_an_undeclared_node_is_refused():
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.graph_from_document(_document(
            _node("a"), _node("b", ["a", "ghost"])))
    problems = " ".join(caught.value.problems)
    assert "'ghost'" in problems
    assert "no node declares" in problems


def test_a_duplicate_node_id_is_refused():
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.graph_from_document(_document(
            _node("a"), _node("a")))
    assert any("declared twice" in p for p in caught.value.problems)


def test_a_node_that_depends_on_itself_is_refused():
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.graph_from_document(_document(_node("a", ["a"])))
    assert any("depends on itself" in p for p in caught.value.problems)


def test_a_node_that_produces_nothing_is_refused():
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.graph_from_document(_document(
            {"node_id": "a", "produces": "  ", "depends_on": []}))
    assert any("produces" in p for p in caught.value.problems)


def test_every_contract_violation_is_reported_at_once():
    """All errors in one pass. A validator that stops at the first
    fault costs the author one round trip per fault."""
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.graph_from_document({
            "schema": "not-the-schema",
            "pipeline_id": "p",
            "nodes": [
                _node("a", ["ghost"]),
                _node("a"),
                {"node_id": "UPPER", "produces": "x"},
                _node("b", ["b"]),
                _node("c", identity_inputs=["x", "x"]),
            ]})
    problems = caught.value.problems
    assert len(problems) >= 5, problems
    joined = " ".join(problems)
    assert "schema" in joined
    assert "'ghost'" in joined
    assert "declared twice" in joined
    assert "UPPER" in joined
    assert "depends on itself" in joined
    assert "repeats an input" in joined


def test_a_malformed_external_reference_is_refused():
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.graph_from_document(_document(
            _node("a", ["Instrument:Arm Range"])))
    assert any("malformed" in p for p in caught.value.problems)


def test_a_well_formed_external_reference_is_accepted_and_listed():
    graph = depgraph.graph_from_document(_document(
        _node("a", ["instrument:arm.range"])))
    assert graph["externals"] == ["instrument:arm.range"]


def test_a_contract_filed_under_another_name_is_a_filing_error():
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.graph_from_document(
            _document(_node("a"), pipeline_id="written-as"),
            pipeline_id="loaded-as")
    assert any("filing error" in p for p in caught.value.problems)


def test_an_unknown_carry_forward_discriminator_is_refused():
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.graph_from_document(_document(
            _node("a", carry_forward="vibes")))
    assert any("'vibes'" in p for p in caught.value.problems)


def test_a_human_result_node_may_not_declare_carry_forward():
    """The softening, refused in writing. A contract cannot even
    EXPRESS 'this human result carries forward'."""
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.graph_from_document(_document(
            _node("qa", human_result=True,
                  carry_forward=depgraph.MOTION_FINGERPRINT)))
    joined = " ".join(caught.value.problems)
    assert "receipt_sha256" in joined
    assert "does not inherit the older PASS" in joined


# --------------------------------------------------------------------
# load_graph
# --------------------------------------------------------------------

def test_load_graph_reads_the_lead_authored_contract(tmp_path):
    target = tmp_path / depgraph.CONTRACT_DIR / "demo.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(_document(
        _node("a"), _node("b", ["a"]), pipeline_id="demo")),
        encoding="utf-8")
    graph = depgraph.load_graph("demo", tmp_path)
    assert graph["order"] == ["a", "b"]
    assert graph["source"].endswith("demo.json")


def test_load_graph_refuses_a_contract_that_is_not_there(tmp_path):
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.load_graph("nothing-here", tmp_path)
    assert any("unreadable" in p for p in caught.value.problems)


def test_load_graph_refuses_a_contract_that_is_not_json(tmp_path):
    target = tmp_path / depgraph.CONTRACT_DIR / "demo.json"
    target.parent.mkdir(parents=True)
    target.write_text("{not json", encoding="utf-8")
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.load_graph("demo", tmp_path)
    assert any("not valid JSON" in p for p in caught.value.problems)


# --------------------------------------------------------------------
# own evidence
# --------------------------------------------------------------------

def test_a_node_with_no_evidence_is_absent_never_assumed_good():
    graph = _linear_graph()
    report = depgraph.evaluate(graph, {"values": {}, "nodes": {}})
    assert report["statuses"]["source"] == depgraph.ABSENT
    assert "absence of evidence" in report["nodes"]["source"]["why"]
    assert report["all_current"] is False


def test_a_node_whose_artefact_is_gone_is_absent():
    graph = _linear_graph()
    report = depgraph.evaluate(graph, {
        "values": {"master.sha256": "a" * 64},
        "nodes": {"source": {"exists": False, "why": "not on disk"}}})
    assert report["statuses"]["source"] == depgraph.ABSENT
    assert report["nodes"]["source"]["why"] == "not on disk"


def test_an_unmeasured_identity_input_is_unproven_not_unchanged():
    graph = _linear_graph()
    report = depgraph.evaluate(graph, {
        "values": {},
        "nodes": {"source": {"exists": True,
                             "input_digest": "d" * 64}}})
    row = report["nodes"]["source"]
    assert row["status"] == depgraph.UNPROVEN
    assert row["missing_inputs"] == ["master.sha256"]
    assert "unmeasured input is not an unchanged one" in row["why"]


def test_a_node_that_records_no_input_digest_is_unproven():
    graph = _linear_graph()
    report = depgraph.evaluate(graph, {
        "values": {"master.sha256": "a" * 64},
        "nodes": {"source": {"exists": True}}})
    assert report["statuses"]["source"] == depgraph.UNPROVEN
    assert "records no input_digest" in report["nodes"]["source"]["why"]


def test_a_node_bound_to_nothing_is_unproven():
    """No identity inputs and no adapter status. A thing bound to
    nothing cannot be shown to be of this generation."""
    graph = depgraph.graph_from_document(_document(_node("free")))
    report = depgraph.evaluate(graph, {
        "values": {}, "nodes": {"free": {"exists": True}}})
    assert report["statuses"]["free"] == depgraph.UNPROVEN
    assert "binds it to any generation" in report["nodes"]["free"]["why"]


def test_a_moved_identity_input_is_stale_and_names_which_one_moved():
    graph = depgraph.graph_from_document(_document(
        _node("cert", identity_inputs=["master.sha256",
                                       "contract.sha256"])))
    facts = {
        "values": {"master.sha256": "b" * 64,
                   "contract.sha256": "c" * 64},
        "nodes": {"cert": {
            "exists": True,
            "input_digest": depgraph.identity_digest(
                {"master.sha256": "a" * 64,
                 "contract.sha256": "c" * 64}),
            "recorded_inputs": {"master.sha256": "a" * 64,
                                "contract.sha256": "c" * 64}}}}
    row = depgraph.evaluate(graph, facts)["nodes"]["cert"]
    assert row["status"] == depgraph.STALE
    assert [m["input"] for m in row["moved_inputs"]] == ["master.sha256"]
    assert "master.sha256" in row["why"]
    assert "contract.sha256" not in row["why"]


def test_a_digest_alone_cannot_name_the_input_and_says_so():
    graph = depgraph.graph_from_document(_document(
        _node("cert", identity_inputs=["master.sha256"])))
    row = depgraph.evaluate(graph, {
        "values": {"master.sha256": "b" * 64},
        "nodes": {"cert": {"exists": True,
                           "input_digest": "0" * 64}}})["nodes"]["cert"]
    assert row["status"] == depgraph.STALE
    assert row["moved_inputs"] == []
    assert "cannot be named from a digest alone" in row["why"]


def test_an_identity_that_has_not_moved_is_current():
    graph = _linear_graph()
    values = {"master.sha256": "a" * 64, "middle.sha256": "m" * 64}
    report = depgraph.evaluate(graph, _current_facts(graph, values))
    assert report["all_current"] is True
    assert report["not_current"] == []


# --------------------------------------------------------------------
# the fact set is validated too
# --------------------------------------------------------------------

def test_a_status_typo_in_the_fact_set_is_refused_not_downgraded():
    """A status this engine does not know would otherwise read as
    not-current, hiding a typo as a failure."""
    graph = _linear_graph()
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.evaluate(graph, {
            "values": {},
            "nodes": {"source": {"exists": True, "status": "CURRRENT"}}})
    assert any("CURRRENT" in p for p in caught.value.problems)


def test_evidence_for_a_node_the_pipeline_does_not_declare_is_refused():
    graph = _linear_graph()
    with pytest.raises(depgraph.GraphError) as caught:
        depgraph.evaluate(graph, {
            "values": {}, "nodes": {"stranger": {"exists": True}}})
    assert any("does not declare" in p for p in caught.value.problems)


# --------------------------------------------------------------------
# PROPAGATION -- the thing nothing in this repository computed
# --------------------------------------------------------------------

def test_intact_bytes_under_a_moved_ancestor_are_stale():
    graph = _linear_graph()
    values = {"master.sha256": "a" * 64, "middle.sha256": "m" * 64}
    facts = _current_facts(graph, values)
    moved = depgraph.invalidate(facts,
                                values={"master.sha256": "z" * 64})
    report = depgraph.evaluate(graph, moved)

    leaf = report["nodes"]["leaf"]
    # The leaf's own bytes are perfectly intact ...
    assert leaf["own_status"] == depgraph.CURRENT
    # ... and it is STALE anyway, which is the whole point.
    assert leaf["status"] == depgraph.STALE
    assert leaf["decided_by"] == "propagation"
    assert leaf["because"]["node"] == "middle"
    assert report["statuses"] == {
        "source": depgraph.STALE, "middle": depgraph.STALE,
        "leaf": depgraph.STALE}


def test_the_report_names_which_ancestor_moved():
    graph = _linear_graph()
    facts = _current_facts(graph, {"master.sha256": "a" * 64,
                                   "middle.sha256": "m" * 64})
    report = depgraph.evaluate(graph, depgraph.invalidate(
        facts, values={"master.sha256": "z" * 64}))
    told = depgraph.explain(report, "leaf")
    assert [step["node_id"] for step in told["path"]] == [
        "source", "middle", "leaf"]
    assert told["root_origin"] == "source"
    assert told["origin"] == "middle"
    assert "source -> middle -> leaf" in told["sentence"]


def test_own_evidence_outranks_propagation():
    """A node that is ABSENT is not made more informative by being
    called STALE. This is the live parity shape: physical_qa is ABSENT
    under an UNPROVEN server, and parity says ABSENT."""
    graph = depgraph.graph_from_document(_document(
        _node("server"), _node("qa", ["server"])))
    report = depgraph.evaluate(graph, {
        "values": {},
        "nodes": {
            "server": {"exists": True, "status": depgraph.UNPROVEN,
                       "why": "the record lacks the binding"},
            "qa": {"exists": False, "why": "no attestation exists"}}})
    assert report["statuses"] == {"server": depgraph.UNPROVEN,
                                  "qa": depgraph.ABSENT}
    row = report["nodes"]["qa"]
    assert row["self_caused"] is True
    # And the reader is still told the fix will not be enough on its own.
    assert row["also_not_current"] == ["server"]


def test_an_unanswered_external_reference_is_unproven_and_propagates():
    graph = depgraph.graph_from_document(_document(
        _node("cert", ["instrument:arm.range"],
              ["master.sha256"])))
    facts = _current_facts(graph, {"master.sha256": "a" * 64})
    facts["external"] = {}                 # the instrument never ran
    report = depgraph.evaluate(graph, facts)
    assert report["externals"]["instrument:arm.range"]["status"] == \
        depgraph.UNPROVEN
    assert report["statuses"]["cert"] == depgraph.STALE
    assert report["nodes"]["cert"]["because"]["node"] == \
        "instrument:arm.range"


def test_an_answered_external_reference_satisfies_its_dependant():
    graph = depgraph.graph_from_document(_document(
        _node("cert", ["instrument:arm.range"], ["master.sha256"])))
    facts = _current_facts(graph, {"master.sha256": "a" * 64})
    report = depgraph.evaluate(graph, facts)
    assert report["all_current"] is True


def test_descendants_are_everything_downstream():
    graph = depgraph.intention_graph()
    downstream = depgraph.descendants(graph, "source")
    assert "live_human_test_pc" in downstream
    assert "source" not in downstream
    assert set(downstream) == set(graph["order"]) - {"source"}


# --------------------------------------------------------------------
# carry-forward: the graph CALLS may_carry_forward
# --------------------------------------------------------------------

def _attestation_graph():
    return depgraph.graph_from_document(_document(
        _node("build", identity_inputs=["fbx.sha256"]),
        _node("attestation", ["build"],
              carry_forward=depgraph.MOTION_FINGERPRINT)))


def _attestation_facts(before, after, viewpoint_before=(0, 1, 0),
                       viewpoint_after=(0, 1, 0)):
    return {
        "values": {"fbx.sha256": "moved" * 12},
        "nodes": {
            "build": {"exists": True,
                      "input_digest": depgraph.identity_digest(
                          {"fbx.sha256": "original" * 8}),
                      "recorded_inputs": {
                          "fbx.sha256": "original" * 8}},
            "attestation": {"exists": True, "status": depgraph.CURRENT,
                            "why": "a person wore it"}},
        "carry_forward": {"attestation": {
            "before": {"motion_fingerprint": before},
            "after": {"motion_fingerprint": after},
            "viewpoint_before": list(viewpoint_before),
            "viewpoint_after": list(viewpoint_after)}}}


def test_an_attestation_carries_forward_over_an_unchanged_fingerprint():
    graph = _attestation_graph()
    report = depgraph.evaluate(
        graph, _attestation_facts("fp" * 32, "fp" * 32))
    assert report["statuses"]["build"] == depgraph.STALE
    row = report["nodes"]["attestation"]
    assert row["status"] == depgraph.CURRENT
    assert row["decided_by"] == "carry_forward"
    # The discriminator was ASKED, not reimplemented.
    assert row["carry_forward"]["asked"] is True
    assert row["carry_forward"]["verdict"]["rule"] == \
        fingerprint_mod.may_carry_forward(
            {"motion_fingerprint": "fp" * 32},
            {"motion_fingerprint": "fp" * 32})["rule"]
    assert row["carried_forward_over"] == ["build"]


def test_a_moved_fingerprint_refuses_carry_forward():
    graph = _attestation_graph()
    report = depgraph.evaluate(
        graph, _attestation_facts("fp" * 32, "ZZ" * 32))
    row = report["nodes"]["attestation"]
    assert row["status"] == depgraph.STALE
    assert "articulation changed" in row["why"]


def test_a_changed_viewpoint_refuses_carry_forward_at_the_same_hash():
    """The one that put this avatar under the floor. VRChat scales a
    wearer from the viewpoint, so unchanged geometry cannot vouch for
    it."""
    graph = _attestation_graph()
    report = depgraph.evaluate(graph, _attestation_facts(
        "fp" * 32, "fp" * 32,
        viewpoint_before=(0, 1.6, 0.1), viewpoint_after=(0, 1.2, 0.1)))
    row = report["nodes"]["attestation"]
    assert row["status"] == depgraph.STALE
    assert "viewpoint changed" in row["why"]


def test_carry_forward_without_before_and_after_evidence_is_refused():
    graph = _attestation_graph()
    facts = _attestation_facts("fp" * 32, "fp" * 32)
    facts["carry_forward"] = {}
    row = depgraph.evaluate(graph, facts)["nodes"]["attestation"]
    assert row["status"] == depgraph.STALE
    assert row["carry_forward"]["asked"] is False
    assert "nothing can be shown unchanged" in row["why"]


# --------------------------------------------------------------------
# THE RULE THAT MAY NOT BE SOFTENED
# --------------------------------------------------------------------

def test_a_human_result_never_carries_forward_even_on_a_hand_built_graph():
    """`load_graph` refuses the combination in writing. This proves the
    refusal again at EVALUATE time, on a graph assembled by hand so it
    never went past the contract validator -- because a guard that lives
    only in a loader is a guard a caller can walk around."""
    graph = _attestation_graph()
    smuggled = copy.deepcopy(graph)
    smuggled["nodes"]["attestation"]["human_result"] = True
    smuggled["nodes"]["attestation"]["carry_forward"] = \
        depgraph.MOTION_FINGERPRINT

    facts = _attestation_facts("fp" * 32, "fp" * 32)   # IDENTICAL hash
    row = depgraph.evaluate(smuggled, facts)["nodes"]["attestation"]

    assert row["status"] == depgraph.STALE
    assert row["carry_forward"]["asked"] is False
    assert "receipt_sha256" in row["carry_forward"]["why"]
    assert "older PASS is not inherited" in row["carry_forward"]["why"]
    assert "No fingerprint may carry it forward" in \
        row["carry_forward"]["why"]

    # And the same graph WITHOUT the human_result flag does carry it,
    # so the test is discriminating between the two and not merely
    # observing that everything is stale.
    permitted = copy.deepcopy(graph)
    assert depgraph.evaluate(permitted, facts)["nodes"][
        "attestation"]["status"] == depgraph.CURRENT


def test_a_new_receipt_at_an_identical_fingerprint_still_invalidates():
    """A `human_test_result` binds candidate_id + receipt_sha256. A
    newer generation has a different receipt, so the older PASS is not
    inherited -- whatever the articulation did."""
    graph = depgraph.graph_from_document(_document(
        _node("server"),
        _node("human_test", ["server"], ["candidate.receipt_sha256"],
              human_result=True)))
    facts = {
        "values": {"candidate.receipt_sha256": "new" * 21 + "x"},
        "nodes": {
            "server": {"exists": True, "status": depgraph.CURRENT,
                       "why": "VRChat holds this package"},
            "human_test": {
                "exists": True,
                "input_digest": depgraph.identity_digest(
                    {"candidate.receipt_sha256": "old" * 21 + "x"}),
                "recorded_inputs": {
                    "candidate.receipt_sha256": "old" * 21 + "x"}}}}
    row = depgraph.evaluate(graph, facts)["nodes"]["human_test"]
    assert row["status"] == depgraph.STALE
    assert [m["input"] for m in row["moved_inputs"]] == [
        "candidate.receipt_sha256"]


def test_the_parity_pipeline_does_not_mark_physical_qa_a_human_result():
    """physical_qa is `ledger.attestation` -- a generation-scoped
    `platform_attested` row that `may_carry_forward` governs. A
    `human_test_result` is a different, stricter row. Conflating them
    would make the carry-forward rule unreachable, so the distinction is
    asserted rather than left to a comment."""
    graph = depgraph.parity_graph()
    node = graph["nodes"]["physical_qa"]
    assert node["human_result"] is False
    assert node["carry_forward"] == depgraph.MOTION_FINGERPRINT
    intention = depgraph.intention_graph()
    assert intention["nodes"]["live_human_test_pc"]["human_result"]
    assert intention["nodes"]["live_human_test_pc"]["carry_forward"] \
        is None


# --------------------------------------------------------------------
# invalidate is pure
# --------------------------------------------------------------------

def test_invalidate_does_not_touch_the_fact_set_it_was_given():
    graph = _linear_graph()
    facts = _current_facts(graph, {"master.sha256": "a" * 64,
                                   "middle.sha256": "m" * 64})
    frozen = copy.deepcopy(facts)
    depgraph.invalidate(
        facts, values={"master.sha256": "z" * 64},
        carry_forward={"leaf": {"after": {"motion_fingerprint": "x"}}})
    assert facts == frozen
    assert depgraph.evaluate(graph, facts)["all_current"] is True


# --------------------------------------------------------------------
# the six parity nodes, and the documented intention
# --------------------------------------------------------------------

def test_the_parity_pipeline_is_the_six_parity_links_in_order():
    graph = depgraph.parity_graph()
    assert graph["order"] == list(parity.LINKS)


def test_the_documented_intention_is_computed_from_one_moved_digest():
    """'A bone moved, therefore the rig certificate, the reach
    certificate, the export, both Unity imports, both builds, local
    physical QA, the server row and live physical QA are all stale.'

    That sentence was an intention. Here it is as a computation, from
    ONE changed value, with nothing else in the fact set touched."""
    graph = depgraph.intention_graph()
    values = {
        "master.sha256": "a" * 64,
        "anatomy_contract.sha256": "c1" * 32,
        "motion_contract.sha256": "c2" * 32,
        "fbx_pc.sha256": "f1" * 32, "fbx_android.sha256": "f2" * 32,
        "textures_pc.digest": "t1" * 32,
        "textures_android.digest": "t2" * 32,
        "unity_import_pc.sha256": "u1" * 32,
        "unity_import_android.sha256": "u2" * 32,
        "candidate_pc.receipt_sha256": "r1" * 32,
        "live_candidate_pc.receipt_sha256": "r2" * 32,
    }
    green = depgraph.all_current_facts(graph, values, "fp" * 32)
    assert depgraph.evaluate(graph, green)["all_current"] is True

    after = depgraph.evaluate(graph, depgraph.invalidate(
        green,
        values={"master.sha256": depgraph.MOVED_MASTER_SHA256},
        carry_forward={"live_attestation_pc": {
            "after": {"motion_fingerprint": "moved!" * 8}}}))

    assert after["current"] == []
    for node_id in ("rig_certificate", "reach_certificate",
                    "export_fbx_pc", "export_fbx_android",
                    "unity_import_pc", "unity_import_android",
                    "build_pc", "build_android",
                    "local_human_test_pc", "server_pc",
                    "live_attestation_pc", "live_human_test_pc"):
        assert after["statuses"][node_id] == depgraph.STALE, node_id
        assert depgraph.explain(after, node_id)["root_origin"] == \
            "source", node_id


def test_a_texture_swap_spares_the_certificates_and_the_other_platform():
    """The counterpart. If every change invalidated everything, the
    graph would be a very expensive way of saying 'rebuild'."""
    graph = depgraph.intention_graph()
    values = {
        "master.sha256": "a" * 64,
        "anatomy_contract.sha256": "c1" * 32,
        "motion_contract.sha256": "c2" * 32,
        "fbx_pc.sha256": "f1" * 32, "fbx_android.sha256": "f2" * 32,
        "textures_pc.digest": "t1" * 32,
        "textures_android.digest": "t2" * 32,
        "unity_import_pc.sha256": "u1" * 32,
        "unity_import_android.sha256": "u2" * 32,
        "candidate_pc.receipt_sha256": "r1" * 32,
        "live_candidate_pc.receipt_sha256": "r2" * 32,
    }
    green = depgraph.all_current_facts(graph, values, "fp" * 32)
    after = depgraph.evaluate(graph, depgraph.invalidate(
        green, values={"textures_pc.digest": "77" * 32}))

    for spared in ("source", "rig_certificate", "reach_certificate",
                   "export_fbx_pc", "export_fbx_android",
                   "unity_import_android", "build_android"):
        assert after["statuses"][spared] == depgraph.CURRENT, spared
    for stale in ("unity_import_pc", "build_pc", "server_pc",
                  "local_human_test_pc"):
        assert after["statuses"][stale] == depgraph.STALE, stale

    # The attestation survives a texture swap -- that is exactly what
    # `may_carry_forward` is for -- and the human result does not.
    assert after["statuses"]["live_attestation_pc"] == depgraph.CURRENT
    assert after["statuses"]["live_human_test_pc"] == depgraph.STALE


def test_explain_of_a_current_node_says_so_without_a_path():
    graph = _linear_graph()
    facts = _current_facts(graph, {"master.sha256": "a" * 64,
                                   "middle.sha256": "m" * 64})
    told = depgraph.explain(depgraph.evaluate(graph, facts), "leaf")
    assert told["status"] == depgraph.CURRENT
    assert told["sentence"].startswith("leaf is CURRENT")


def test_explain_refuses_a_node_the_report_does_not_cover():
    graph = _linear_graph()
    report = depgraph.evaluate(graph, {"values": {}, "nodes": {}})
    with pytest.raises(depgraph.GraphError):
        depgraph.explain(report, "nowhere")


# --------------------------------------------------------------------
# the live tree
# --------------------------------------------------------------------
#
# `builds/` is gitignored, so it does not exist in an agent worktree and
# these SKIP there rather than failing or being faked.
#
# A PERMANENT SKIP IS A TEST NOBODY EVER RUNS, so the tree to measure is
# overridable. Point `AF_DEPGRAPH_LIVE_REPO` at a checkout that has its
# `builds/` and both tests run for real:
#
#     AF_DEPGRAPH_LIVE_REPO=C:\Projects\vrchat-avatar-factory \
#         python -m pytest tests/unit/avatar/test_depgraph.py -q
#
# That is how the committed evidence documents were verified, and
# `parity_agreement.json` records which tree it was.

LIVE_REPO = Path(os.environ.get("AF_DEPGRAPH_LIVE_REPO") or REPO)
_LIVE = (LIVE_REPO / "builds" / "_avatar" / "lord-zyvrax").is_dir()
live_only = pytest.mark.skipif(
    not _LIVE, reason="builds/ is gitignored and absent from this "
                      "worktree; set AF_DEPGRAPH_LIVE_REPO to a tree "
                      "that has the evidence")


@live_only
def test_the_graph_agrees_with_parity_link_for_link_on_the_live_tree():
    from factory.avatar import manifest as manifest_mod

    manifest = manifest_mod.load(
        LIVE_REPO / "manifests" / "lord-zyvrax.json", LIVE_REPO)
    document = depgraph.agreement(LIVE_REPO, manifest)
    assert document["disagreements"] == []
    assert document["agrees_everywhere"] is True
    assert document["parity_delegates_to_depgraph"] is False
    for block in document["platforms"].values():
        # Four of the six are genuinely recomputed; the report must not
        # let the other two read as checks.
        assert block["meaningful_rows"] == [
            "source", "fbx", "unity_import", "build"]
        assert block["tautological_rows"] == ["server", "physical_qa"]


@live_only
def test_the_live_invalidation_proof_leaves_the_fact_set_alone():
    from factory.avatar import manifest as manifest_mod

    manifest = manifest_mod.load(
        LIVE_REPO / "manifests" / "lord-zyvrax.json", LIVE_REPO)
    proof = depgraph.invalidation_proof(LIVE_REPO, manifest)
    for platform, case in proof["live"].items():
        assert case["fact_set_untouched"] is True, platform
        assert case["became_stale"] == [
            "source", "fbx", "unity_import", "build"], platform
