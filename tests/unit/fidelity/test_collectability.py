"""Quarantine is KEPT and never used. Those are two rules, not one.

THE MISTAKE THIS FILE EXISTS TO PIN DOWN WAS IN THE PLAN, and it was
mine: an earlier draft made `QUARANTINED_UNMEASURED` NON-COLLECTABLE.
That would have destroyed the only record of what happened. A lane's
evidence lives in its worktree until something copies it out, and
`broker.cleanup` removes worktrees -- so "do not collect it" and "delete
it" are the same instruction with different wording.

The correction is that preserving evidence and adopting a candidate are
different acts, and therefore need different functions:

    validate_evidence_binding   every terminal outcome, every route
    assert_adoptable            only where something becomes a deliverable

A SECOND MISTAKE, CAUGHT BY REVIEW, WAS WORSE, AND IT WAS IN THIS FILE.
The first version of every fixture here built its certificate with
`verdict="UNMEASURED"` -- and the positive boundary test then asserted
that the result was adoptable, current, integration-ready and
dependency-closing. The validator only recomputed the certificate's
self-digest, so an `UNMEASURED` verdict sailed through the branch named
"certificate verified". That is UNMEASURED reading as PASS while wearing
a hash: exactly the defect `tools/lb_retopo.py` names ("UNMEASURED is
NEVER PASS") and `tools/lb_deliver.py` failed to inherit.

So every non-supporting verdict now has its own denial test, there is
exactly ONE positive fixture, and the certificate is validated
semantically -- see `test_certificate.py` -- before any right is derived
from it.

THE ANCHOR IS NOT THE RECEIPT'S OWN DIGEST. It is sealed into broker
state by `finish`, once, and a later attempt to reseal it differently
refuses. Handing a receipt's digest back as its own alleged anchor would
have made the check circular.

Nothing in this file reads or writes a real path under `builds/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.fidelity import certificate as CERT
from factory.fidelity import collectability as K
from factory.fidelity import context as C
from factory.fidelity import dagprojection as P
from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused

REPO = Path(__file__).resolve().parents[3]
UTC = "2026-09-09T00:00:00Z"


def _manifest(namespace="builds/_agents/alpha/", task_id="alpha"):
    return {"schema_version": "af-task-0.1.0", "task_id": task_id,
            "output_namespace": namespace,
            "owned_paths": [namespace], "forbidden_paths": ["builds/"]}


def _mission():
    dag = {"schema_version": "af-dag-0.1.0", "milestone": "AF-SYNTHETIC",
           "nodes": [{"task_id": "alpha", "resource": "host", "writes": True,
                      "depends_on": [], "state": "READY"}]}
    return C.mission_authority_context(
        avatar="synthetic-avatar", milestone="AF-SYNTHETIC", lineage="syn1",
        projection=P.project(dag), ruling_digests=[], authority_events=[],
        utc=UTC)


def _prerun():
    return C.pre_run_context(
        mission=_mission(), task_id="alpha", attempt_id="attempt-1",
        dependency_claims=[], base_sha="0" * 40, input_artifact_hashes={},
        owned_paths=["builds/_agents/alpha/"], forbidden_paths=["builds/"],
        utc=UTC)


#: THE ONE POSITIVE FIXTURE. A genuinely supporting certificate: a closed
#: verdict, no refusals, a scope that says what it excludes, and a named
#: subject. Everything else in this file is a denial.
def _supported_certificate(**over):
    return _certificate(verdict=CERT.SUPPORTED, **over)


def _certificate(verdict=CERT.UNMEASURED, refusals=None, **over):
    body = {
        "schema": CERT.CERTIFICATE_SCHEMA,
        "verdict": verdict,
        "refusals": list(refusals or []),
        "scope": {"name": CERT.CERTIFICATE_SCHEMA,
                  "covers": ["vertex coordinates through the import chain"],
                  "excludes": ["anything the importer does in C"],
                  "warning": "not a visual verdict, and never a substitute"},
        "subject": {"source_sha256": "a" * 64,
                    "artifact_ids": ["factory/synthetic/thing.py"]},
        "utc": UTC,
    }
    body.update(over)
    body["digest"] = sealed.digest_of(body)
    return body


def _receipt(certificate=None, outcome="DELIVERED", disposition=None, **over):
    if disposition is None:
        disposition = {"DELIVERED": "ADOPTABLE",
                       K.QUARANTINED: "QUARANTINED"}.get(outcome,
                                                         "NON_ADOPTABLE")
    kwargs = dict(
        pre_run=_prerun(), run_id="run-1", outcome=outcome,
        certificate_digest=(certificate or {}).get("digest"),
        artifact_ids=["factory/synthetic/thing.py"],
        artifact_byte_hashes={"factory/synthetic/thing.py": "f" * 64},
        artifact_disposition=disposition, utc=UTC)
    kwargs.update(over)
    return C.post_run_receipt(**kwargs)


def _result(receipt, version=K.V2_SCHEMA_VERSION, **over):
    doc = {
        "schema_version": version,
        "task_id": receipt["task_id"],
        "outcome": receipt["outcome"],
        "headline": "a synthetic lane produced a synthetic artefact",
        "produced": [], "tests": [], "assumptions": [],
        "deliberately_not_done": [], "open_for_the_lead": [], "blockers": [],
        "approves": "nothing", "rights": "UNKNOWN",
    }
    if version == K.V2_SCHEMA_VERSION:
        doc["receipt_digest"] = receipt["digest"]
    doc.update(over)
    return doc


def _anchor(receipt):
    """Seal the anchor the way `broker.finish` does, then READ IT BACK.

    Deliberately not `receipt["digest"]` passed straight through: the
    anchor's whole purpose is that it was written independently and
    earlier, so the tests must obtain it the way a collector does.
    """
    state = K.seal_receipt_anchor({}, receipt["digest"])
    return K.read_receipt_anchor(state)


def _chain(outcome="DELIVERED", certificate=None):
    if certificate is None:
        certificate = _supported_certificate()
    receipt = _receipt(certificate=certificate, outcome=outcome)
    return certificate, receipt, _result(receipt), _anchor(receipt)


# --- the whole point: quarantine is collected -------------------------

def test_quarantine_is_collectable():
    cert, receipt, result, anchor = _chain(K.QUARANTINED,
                                           certificate=_certificate())
    disposition = K.validate_evidence_binding(cert, receipt, result, anchor,
                                              manifest=_manifest())
    assert disposition.collectable is True, (
        "making quarantine non-collectable destroys the only record of what "
        "happened; that is what this whole module exists to correct")
    assert disposition.quarantine_namespace == \
        "builds/_agents/alpha/quarantine/run-1/"


# --- the durable namespace comes from the manifest --------------------

@pytest.mark.parametrize("namespace,expected", [
    ("builds/_agents/alpha/", "builds/_agents/alpha/quarantine/run-1/"),
    ("builds/_review/alpha/", "builds/_review/alpha/quarantine/run-1/"),
    ("builds/_agents/alpha", "builds/_agents/alpha/quarantine/run-1/"),
])
def test_the_durable_namespace_is_derived_from_the_manifest(namespace,
                                                            expected):
    """THE FIXTURE THAT WOULD HAVE FOOLED IT: a `_review` lane. The path
    used to be hard-coded to `builds/_agents/<task>`, so a review-role
    lane's quarantine would have been written into a namespace it does
    not own -- outside every guard-write and cleanup rule that protects
    it, which is how evidence ends up somewhere nothing looks after."""
    assert K.quarantine_namespace(_manifest(namespace), "run-1") == expected


def test_a_manifest_with_no_output_namespace_refuses():
    with pytest.raises(FidelityRefused, match="output_namespace"):
        K.quarantine_namespace({"task_id": "alpha"}, "run-1")


def test_a_namespace_outside_builds_refuses():
    """A quarantine directory outside the agent namespaces is outside
    every ownership and cleanup rule the broker enforces."""
    with pytest.raises(FidelityRefused, match="namespace"):
        K.quarantine_namespace(_manifest("factory/"), "run-1")


def test_validation_refuses_when_the_manifest_names_another_task():
    cert, receipt, result, anchor = _chain(K.QUARANTINED,
                                           certificate=_certificate())
    with pytest.raises(FidelityRefused, match="TAMPERING"):
        K.validate_evidence_binding(cert, receipt, result, anchor,
                                    manifest=_manifest(task_id="beta"))


# --- and quarantine may never be used ---------------------------------

def _quarantine():
    cert, receipt, result, anchor = _chain(K.QUARANTINED,
                                           certificate=_certificate())
    return K.validate_evidence_binding(cert, receipt, result, anchor,
                                       manifest=_manifest())


def test_quarantine_cannot_be_adopted():
    with pytest.raises(FidelityRefused, match="cannot adopt"):
        K.assert_adoptable(_quarantine())


def test_quarantine_cannot_be_made_current():
    with pytest.raises(FidelityRefused, match="make current"):
        K.assert_can_be_current(_quarantine())


def test_quarantine_cannot_become_integration_ready():
    with pytest.raises(FidelityRefused, match="integration-ready"):
        K.assert_integration_ready(_quarantine())


def test_quarantine_cannot_close_a_dependency():
    with pytest.raises(FidelityRefused, match="dependency"):
        K.assert_can_close_dependency(_quarantine())


def test_quarantine_cannot_become_delivered():
    cert, receipt, result, anchor = _chain(K.QUARANTINED,
                                           certificate=_certificate())
    result["outcome"] = "DELIVERED"
    with pytest.raises(FidelityRefused, match="TAMPERING"):
        K.validate_evidence_binding(cert, receipt, result, anchor,
                                    manifest=_manifest())


# --- THE CERTIFICATE MUST EARN THE RIGHTS, NOT MERELY HASH ------------

@pytest.mark.parametrize("verdict", [
    CERT.UNMEASURED, CERT.UNKNOWN, CERT.REFUSED, CERT.PRESERVED_UNMEASURED,
])
def test_a_non_supporting_verdict_denies_every_right(verdict):
    """THE FALSE GREEN, one verdict at a time.

    The receipt says DELIVERED and ADOPTABLE. It is not believed, because
    the certificate behind it does not authorise adoption -- and a
    receipt that asserts a right its own evidence denies is a
    contradiction, not a close call.
    """
    cert = _certificate(verdict=verdict)
    receipt = _receipt(certificate=cert, outcome="DELIVERED")
    with pytest.raises(FidelityRefused, match="does not authorise"):
        K.validate_evidence_binding(cert, receipt, _result(receipt),
                                    _anchor(receipt), manifest=_manifest())


def test_a_certificate_with_refusals_cannot_support_a_delivery():
    cert = _certificate(verdict=CERT.UNMEASURED,
                        refusals=["component count changed across the import"])
    receipt = _receipt(certificate=cert, outcome="DELIVERED")
    with pytest.raises(FidelityRefused, match="does not authorise"):
        K.validate_evidence_binding(cert, receipt, _result(receipt),
                                    _anchor(receipt), manifest=_manifest())


def test_an_arbitrary_self_hashed_dictionary_is_not_a_certificate():
    """Under the previous implementation this passed. It hashed to its
    own digest field, and that was the entire check."""
    forged = {"looks": "official"}
    forged["digest"] = sealed.digest_of({"looks": "official"})
    receipt = _receipt(certificate=forged, outcome="DELIVERED")
    with pytest.raises(FidelityRefused):
        K.validate_evidence_binding(forged, receipt, _result(receipt),
                                    _anchor(receipt), manifest=_manifest())


def test_a_certificate_declaring_an_unknown_schema_is_refused():
    cert = _certificate(schema="af-invented-certificate/1")
    receipt = _receipt(certificate=cert, outcome="DELIVERED")
    with pytest.raises(FidelityRefused, match="unknown certificate schema"):
        K.validate_evidence_binding(cert, receipt, _result(receipt),
                                    _anchor(receipt), manifest=_manifest())


def test_a_certificate_with_no_schema_is_refused():
    body = {k: v for k, v in _supported_certificate().items()
            if k not in ("schema", "digest")}
    body["digest"] = sealed.digest_of(body)
    receipt = _receipt(certificate=body, outcome="DELIVERED")
    with pytest.raises(FidelityRefused, match="declares no schema"):
        K.validate_evidence_binding(body, receipt, _result(receipt),
                                    _anchor(receipt), manifest=_manifest())


def test_an_altered_verdict_is_caught_by_the_digest():
    cert = _certificate(verdict=CERT.UNMEASURED)
    receipt = _receipt(certificate=cert, outcome="DELIVERED")
    anchor = _anchor(receipt)
    cert["verdict"] = CERT.SUPPORTED          # digest field left alone
    with pytest.raises(FidelityRefused, match="does not match its content"):
        K.validate_evidence_binding(cert, receipt, _result(receipt), anchor,
                                    manifest=_manifest())


def test_a_certificate_digest_mismatch_with_the_receipt_is_refused():
    cert, receipt, result, anchor = _chain("DELIVERED")
    other = _supported_certificate(utc="2026-09-10T00:00:00Z")
    with pytest.raises(FidelityRefused, match="different certificate"):
        K.validate_evidence_binding(other, receipt, result, anchor,
                                    manifest=_manifest())


def test_a_named_certificate_that_nobody_supplied_refuses():
    cert, receipt, result, anchor = _chain("DELIVERED")
    with pytest.raises(FidelityRefused, match="no certificate was supplied"):
        K.validate_evidence_binding(None, receipt, result, anchor,
                                    manifest=_manifest())


def test_an_adoptable_claim_with_no_certificate_at_all_refuses():
    """UNMEASURED is never PASS. `tools/lb_retopo.py` states that rule and
    `tools/lb_deliver.py:88-96` did not inherit it: a missing
    qa_FINAL.json yielded a delivery record whose entire quality block was
    null, and delivery proceeded anyway.

    A receipt claiming ADOPTABLE with NO certificate is the same
    contradiction as one whose certificate denies the right -- there is
    simply nothing to deny it with -- so it refuses rather than
    downgrading. A downgrade would leave the false claim sitting on the
    record.
    """
    receipt = _receipt(certificate=None, outcome="DELIVERED",
                       certificate_digest=None)
    assert receipt["artifact_disposition"] == "ADOPTABLE"
    with pytest.raises(FidelityRefused, match="no certificate behind it"):
        K.validate_evidence_binding(None, receipt, _result(receipt),
                                    _anchor(receipt), manifest=_manifest())


def test_the_honest_filing_for_unmeasurable_work_is_quarantine():
    """BOUNDARY, and the reason the refusal above is not a dead end.

    A lane that produced artefacts it could not measure has somewhere to
    go: QUARANTINED_UNMEASURED needs no certificate, is durably
    collectable, and can never be adopted. The vocabulary exists so this
    case has an honest filing rather than a quiet one.
    """
    receipt = _receipt(certificate=None, outcome=K.QUARANTINED,
                       certificate_digest=None)
    disposition = K.validate_evidence_binding(
        None, receipt, _result(receipt), _anchor(receipt),
        manifest=_manifest())
    assert disposition.collectable and not disposition.adoptable
    assert disposition.evidence_chain.startswith("NO_CERTIFICATE")
    with pytest.raises(FidelityRefused):
        K.assert_adoptable(disposition)


# --- BOUNDARY: a genuinely supported delivery still works -------------

def test_a_delivered_result_with_a_supporting_certificate_adopts():
    """THE ONE POSITIVE BOUNDARY. Without it, a validator that refused
    everything would pass every negative test in this file and be
    indistinguishable from one that works.

    Note what it takes to reach here: verdict SUPPORTED, no refusals, a
    scope that states its exclusions, a named subject, a digest that
    verifies, a receipt whose disposition the certificate authorises, a
    v2 lane result naming that receipt, and an anchor sealed independently
    by finish. Any one of those missing and this is a refusal.
    """
    cert, receipt, result, anchor = _chain("DELIVERED")
    disposition = K.validate_evidence_binding(cert, receipt, result, anchor,
                                              manifest=_manifest())
    assert disposition.adoptable and disposition.current
    assert disposition.integration_ready and disposition.closes_dependency
    assert K.assert_adoptable(disposition) is disposition
    assert K.assert_can_close_dependency(disposition) is disposition


def test_blocked_and_refused_remain_representable_in_v2():
    """Nothing existing was displaced. BLOCKED means somebody else must
    move first; REFUSED means the lane declined on principle. Neither is
    'it failed', which is why FAILED was not added."""
    for outcome in ("PARTIAL", "BLOCKED", "REFUSED"):
        cert, receipt, result, anchor = _chain(outcome,
                                               certificate=_certificate())
        disposition = K.validate_evidence_binding(cert, receipt, result,
                                                  anchor,
                                                  manifest=_manifest())
        assert disposition.outcome == outcome
        assert disposition.collectable and not disposition.adoptable


def test_failed_is_not_an_outcome():
    assert "FAILED" not in K.OUTCOMES
    assert set(K.V1_OUTCOMES) < set(K.OUTCOMES)


def test_a_partial_cannot_close_a_dependency_edge():
    """It once did, in this repository. Adjudicating a partial is a Lead
    decision with its own record, not a property of the document."""
    cert, receipt, result, anchor = _chain("PARTIAL",
                                           certificate=_certificate())
    with pytest.raises(FidelityRefused, match="dependency"):
        K.assert_can_close_dependency(
            K.validate_evidence_binding(cert, receipt, result, anchor,
                                        manifest=_manifest()))


# --- the receipt anchor's real lifecycle ------------------------------

def test_an_absent_anchor_is_sealed_on_first_write():
    state = K.seal_receipt_anchor({}, "a" * 64)
    assert K.read_receipt_anchor(state) == "a" * 64


def test_an_identical_reseal_is_idempotent():
    """A retried finish is normal. It must not be an error."""
    state = K.seal_receipt_anchor({}, "a" * 64)
    again = K.seal_receipt_anchor(state, "a" * 64)
    assert K.read_receipt_anchor(again) == "a" * 64


def test_resealing_the_anchor_to_a_different_digest_refuses():
    """THE POINT OF A FIRST SEAL. Once finish has said which receipt this
    run produced, a later run cannot rewrite the answer -- which is what
    makes the anchor independent of the receipt it pins."""
    state = K.seal_receipt_anchor({}, "a" * 64)
    with pytest.raises(FidelityRefused, match="already sealed"):
        K.seal_receipt_anchor(state, "b" * 64)


def test_sealing_does_not_mutate_the_state_it_was_given():
    state = {}
    K.seal_receipt_anchor(state, "a" * 64)
    assert state == {}, ("sealing mutated the caller's state in place; a "
                         "broker that had not yet decided to write would "
                         "already have written")


def test_a_missing_anchor_refuses_as_tampering_not_as_a_mismatch():
    cert, receipt, result, _ = _chain("DELIVERED")
    with pytest.raises(FidelityRefused, match="TAMPERING") as caught:
        K.validate_evidence_binding(cert, receipt, result, None,
                                    manifest=_manifest())
    assert "is gone" in str(caught.value)


def test_reading_an_anchor_that_was_never_sealed_returns_nothing():
    assert K.read_receipt_anchor({}) is None
    assert K.read_receipt_anchor({"other": "keys"}) is None


def test_replacing_receipt_and_result_together_after_finish_refuses():
    """THE ANCHOR, and the reason there are three of them.

    Swapping the receipt AND the lane result together is the obvious
    move: they then agree with each other perfectly. The broker-state
    digest was sealed independently of both, so it still disagrees.
    """
    cert, receipt, result, anchor = _chain("DELIVERED")
    forged_receipt = _receipt(certificate=cert, outcome="DELIVERED",
                              run_id="run-2")
    forged_result = _result(forged_receipt)
    assert forged_result["receipt_digest"] == forged_receipt["digest"]
    assert C.verify_digest(forged_receipt) == forged_receipt["digest"]
    with pytest.raises(FidelityRefused, match="TAMPERING"):
        K.validate_evidence_binding(cert, forged_receipt, forged_result,
                                    anchor, manifest=_manifest())


# --- the rest of the chain --------------------------------------------

def test_a_lane_result_naming_another_receipt_refuses():
    cert, receipt, result, anchor = _chain("DELIVERED")
    result["receipt_digest"] = "9" * 64
    with pytest.raises(FidelityRefused, match="TAMPERING"):
        K.validate_evidence_binding(cert, receipt, result, anchor,
                                    manifest=_manifest())


def test_a_result_filed_under_another_task_refuses():
    cert, receipt, result, anchor = _chain("DELIVERED")
    result["task_id"] = "beta"
    with pytest.raises(FidelityRefused, match="TAMPERING"):
        K.validate_evidence_binding(cert, receipt, result, anchor,
                                    manifest=_manifest())


def test_a_quarantine_receipt_claiming_an_adoptable_disposition_refuses():
    """The outcome/disposition rule on its own.

    A SUPPORTED certificate is used deliberately, so the certificate
    authorisation check PASSES and the only remaining violation is that
    QUARANTINED_UNMEASURED requires the QUARANTINED disposition. Using a
    non-supporting certificate here would have tested the previous rule
    twice and this one not at all.
    """
    cert = _supported_certificate()
    receipt = _receipt(certificate=cert, outcome=K.QUARANTINED,
                       disposition="ADOPTABLE")
    with pytest.raises(FidelityRefused, match="requires disposition"):
        K.validate_evidence_binding(cert, receipt, _result(receipt),
                                    _anchor(receipt), manifest=_manifest())


# --- v1 stays readable and cannot carry an E0 quarantine ---------------

def test_v1_cannot_represent_or_collect_an_e0_quarantine_result():
    cert = _certificate()
    receipt = _receipt(certificate=cert, outcome=K.QUARANTINED)
    legacy = _result(receipt, version=K.V1_SCHEMA_VERSION)
    with pytest.raises(FidelityRefused, match="has no word for it"):
        K.validate_evidence_binding(cert, receipt, legacy, _anchor(receipt),
                                    manifest=_manifest())


def test_a_v1_result_still_validates_and_is_marked_unbound():
    """BOUNDARY. v1 records stay READABLE -- refusing them outright would
    make the repository's own history unreadable, which is the opposite
    of preserving evidence."""
    cert = _supported_certificate()
    receipt = _receipt(certificate=cert, outcome="DELIVERED")
    legacy = _result(receipt, version=K.V1_SCHEMA_VERSION)
    disposition = K.validate_evidence_binding(cert, receipt, legacy,
                                              _anchor(receipt),
                                              manifest=_manifest())
    assert disposition.bound is False
    assert "LEGACY_UNBOUND" in disposition.evidence_chain
    assert "CERTIFICATE_SUPPORTS" in disposition.evidence_chain, (
        "an earlier draft collapsed the certificate fact and the binding "
        "fact into one string, and a v1 result with a supporting certificate "
        "reported LEGACY_UNBOUND -- losing the certificate entirely. They "
        "are two independent facts and both must survive.")


def test_an_e0_route_refuses_legacy_evidence_outright():
    cert = _supported_certificate()
    receipt = _receipt(certificate=cert, outcome="DELIVERED")
    legacy = _result(receipt, version=K.V1_SCHEMA_VERSION)
    disposition = K.validate_evidence_binding(cert, receipt, legacy,
                                              _anchor(receipt),
                                              manifest=_manifest())
    with pytest.raises(FidelityRefused, match="Under E0"):
        K.assert_adoptable(disposition, require_bound=True)


def test_an_unknown_schema_version_refuses():
    cert, receipt, result, anchor = _chain("DELIVERED")
    result["schema_version"] = "af-lane-result/99"
    with pytest.raises(FidelityRefused, match="unknown lane-result"):
        K.validate_evidence_binding(cert, receipt, result, anchor,
                                    manifest=_manifest())


def test_a_result_with_no_schema_version_refuses():
    cert, receipt, result, anchor = _chain("DELIVERED")
    del result["schema_version"]
    with pytest.raises(FidelityRefused, match="unknown lane-result"):
        K.validate_evidence_binding(cert, receipt, result, anchor,
                                    manifest=_manifest())


# --- the same persisted disposition everywhere ------------------------

def test_the_same_persisted_disposition_is_consumed_everywhere():
    """One receipt, every call site, one answer. If each route derived
    its own rights the answers would drift, and the drift would show up
    as one route adopting what another refused."""
    first = _quarantine()
    stored = json.loads(json.dumps(first.to_dict()))
    again = _quarantine()
    assert again.to_dict() == stored
    for gate in (K.assert_adoptable, K.assert_can_be_current,
                 K.assert_integration_ready, K.assert_can_close_dependency):
        with pytest.raises(FidelityRefused):
            gate(again)


def test_a_raw_document_cannot_be_passed_to_the_adoption_gate():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT. Deciding adoptability from
    the result document is exactly the bypass; a dict that happens to say
    outcome DELIVERED must not satisfy the gate."""
    cert, receipt, result, anchor = _chain("DELIVERED")
    for raw in (result, receipt, {"outcome": "DELIVERED", "adoptable": True}):
        with pytest.raises(FidelityRefused, match="needs a Disposition"):
            K.assert_adoptable(raw)


# --- the schema and the module must not drift apart -------------------

def _schema(name):
    return json.loads((REPO / "schema" / ("%s.schema.json" % name))
                      .read_text(encoding="utf-8"))


def test_the_v2_schema_outcome_enum_equals_the_module_vocabulary():
    assert sorted(_schema("af-lane-result-2")["properties"]["outcome"][
        "enum"]) == sorted(K.OUTCOMES)


def test_v2_retains_every_v1_field_and_adds_only_the_receipt_digest():
    v1, v2 = _schema("af-lane-result-1"), _schema("af-lane-result-2")
    assert set(v1["properties"]) <= set(v2["properties"])
    assert set(v2["required"]) - set(v1["required"]) == {"receipt_digest"}
    assert set(v1["properties"]["outcome"]["enum"]) <= set(
        v2["properties"]["outcome"]["enum"])


def test_the_v1_schema_is_preserved_unchanged_on_disk():
    """`af-lane-result-1` stays readable; this is an addition, not a
    replacement, and no existing lane record becomes invalid."""
    v1 = _schema("af-lane-result-1")
    assert v1["properties"]["schema_version"]["const"] == K.V1_SCHEMA_VERSION
    assert v1["properties"]["outcome"]["enum"] == list(K.V1_OUTCOMES)


def test_a_v2_result_validates_against_the_v2_schema():
    import jsonschema
    _, _, result, _ = _chain("DELIVERED")
    schema = _schema("af-lane-result-2")
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(result)


def test_a_v2_result_without_a_receipt_digest_fails_the_schema():
    import jsonschema
    _, _, result, _ = _chain("DELIVERED")
    del result["receipt_digest"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(
            _schema("af-lane-result-2")).validate(result)


def test_a_quarantine_result_fails_the_v1_schema():
    """v1 has no word for the outcome, which is why E0 requires v2."""
    import jsonschema
    cert = _certificate()
    receipt = _receipt(certificate=cert, outcome=K.QUARANTINED)
    doc = _result(receipt, version=K.V1_SCHEMA_VERSION)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(
            _schema("af-lane-result-1")).validate(doc)
