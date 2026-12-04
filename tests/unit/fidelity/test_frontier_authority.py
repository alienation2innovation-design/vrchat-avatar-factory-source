"""A string naming an authority is not an authority.

THE DEFECT THIS FILE EXISTS TO PIN DOWN. `require_frontier_authority`
accepted the literal string `"validated_receipt"`. So the check said
"a frontier only moves on a receipt, a ruling, or a lease" while
actually asking "did the caller type one of three words?" -- and typing
a word is precisely the mechanism the whole `record_not_live` category
exists to refuse. It was the same defect as a hand-edited `state`,
relocated into the function written to stop it.

What replaces it: a TYPED evidence object whose digest is recomputed
here. A receipt must be an `af-post-run-receipt/1` that verifies; a
ruling and a lease must be sealed records that verify. The word is now
a consequence of the evidence rather than a substitute for it.
"""
from __future__ import annotations

import pytest

from factory.fidelity import context as C
from factory.fidelity import dagprojection as P
from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused

UTC = "2026-09-09T00:00:00Z"


def _mission():
    dag = {"schema_version": "af-dag-0.1.0", "milestone": "AF-SYNTHETIC",
           "nodes": [{"task_id": "alpha", "resource": "host", "writes": True,
                      "depends_on": [], "state": "READY"}]}
    return C.mission_authority_context(
        avatar="synthetic-avatar", milestone="AF-SYNTHETIC", lineage="syn1",
        projection=P.project(dag), ruling_digests=[], authority_events=[],
        utc=UTC)


def _receipt():
    pre_run = C.pre_run_context(
        mission=_mission(), task_id="alpha", attempt_id="a1",
        dependency_claims=[], base_sha="0" * 40, input_artifact_hashes={},
        owned_paths=[], forbidden_paths=[], utc=UTC)
    return C.post_run_receipt(
        pre_run=pre_run, run_id="run-1", outcome="DELIVERED",
        certificate_digest=None, artifact_ids=[], artifact_byte_hashes={},
        artifact_disposition="ADOPTABLE", utc=UTC)


def _sealed(schema, **fields):
    body = dict(fields, schema=schema)
    body["digest"] = sealed.digest_of(body)
    return body


def _ruling():
    return _sealed(P.RULING_SCHEMA, ruled_by="a human",
                   ruling="the arms are rebuilt from the master", utc=UTC)


def _lease():
    return _sealed(P.LEASE_SCHEMA, resource="blender", holder="lead:abc123",
                   capacity=1, capacity_source="PROJECTION", utc=UTC)


# --- the three real bases, as objects ----------------------------------

def test_a_validated_receipt_is_accepted():
    """BOUNDARY. Without it the function could refuse everything."""
    accepted = P.require_frontier_authority(_receipt())
    assert accepted["kind"] == "validated_receipt"
    assert accepted["digest"] == _receipt()["digest"]


def test_a_ruling_is_accepted():
    assert P.require_frontier_authority(_ruling())["kind"] == "ruling"


def test_a_lease_is_accepted():
    assert P.require_frontier_authority(_lease())["kind"] == "lease"


# --- the strings are gone ----------------------------------------------

@pytest.mark.parametrize("basis", [
    "validated_receipt", "ruling", "lease", "state", "the_dag_says_so",
    "", None, 1, ["validated_receipt"],
])
def test_a_bare_string_is_no_longer_authority(basis):
    """THE FIXTURE THAT WOULD HAVE FOOLED IT: the three words that used
    to be accepted are in this list on purpose. Naming the authority was
    never the same as having it."""
    with pytest.raises(FidelityRefused, match="not an authority record"):
        P.require_frontier_authority(basis)


def test_the_refusal_says_what_an_authority_record_looks_like():
    with pytest.raises(FidelityRefused) as caught:
        P.require_frontier_authority("validated_receipt")
    text = str(caught.value)
    assert C.RECEIPT_SCHEMA in text
    assert P.RULING_SCHEMA in text and P.LEASE_SCHEMA in text


# --- and the objects are actually verified -----------------------------

def test_an_edited_receipt_is_refused():
    receipt = _receipt()
    receipt["outcome"] = "PARTIAL"          # digest field left alone
    with pytest.raises(FidelityRefused, match="does not match its content"):
        P.require_frontier_authority(receipt)


def test_a_receipt_with_no_digest_is_refused_rather_than_sealed_now():
    receipt = _receipt()
    del receipt["digest"]
    with pytest.raises(FidelityRefused, match="carries no digest"):
        P.require_frontier_authority(receipt)


def test_an_edited_ruling_is_refused():
    ruling = _ruling()
    ruling["ruling"] = "something Gary did not say"
    with pytest.raises(FidelityRefused, match="does not match its content"):
        P.require_frontier_authority(ruling)


def test_a_record_of_an_unknown_kind_is_refused():
    with pytest.raises(FidelityRefused, match="not an authority record"):
        P.require_frontier_authority(_sealed("af-something-else/1", a=1))


def test_a_dag_node_dressed_up_as_authority_is_refused():
    """The specific shape somebody would reach for: take the node, seal
    it, present it. A sealed node is a sealed record of live state."""
    node = _sealed("af-dag-node/1", task_id="alpha", state="DELIVERED")
    with pytest.raises(FidelityRefused, match="not an authority record"):
        P.require_frontier_authority(node)


def test_the_kind_names_and_the_schema_map_cannot_drift_apart():
    """`FRONTIER_AUTHORITIES` is derived, not restated.

    It used to be an independent tuple of the three strings the function
    ACCEPTED. Now that those strings are refused, an independent tuple of
    them would be a loaded gun sitting in the module namespace: the next
    reader picks it up, passes a member to the function, and gets a
    refusal they cannot explain.
    """
    assert set(P.FRONTIER_AUTHORITIES) == set(P.AUTHORITY_KINDS.values())
    for name in P.FRONTIER_AUTHORITIES:
        with pytest.raises(FidelityRefused, match="not an authority record"):
            P.require_frontier_authority(name)
