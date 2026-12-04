"""A self-hashed dictionary is not a certificate.

THE DEFECT THIS FILE EXISTS TO PIN DOWN WAS MINE, AND IT WAS A FALSE
GREEN OF EXACTLY THE KIND THIS TRANCHE EXISTS TO PREVENT.

`validate_evidence_binding` verified a certificate by recomputing its
self-digest and nothing else. So ANY dictionary that hashed to its own
`digest` field satisfied the "certificate verified" branch -- including
one whose verdict said `UNMEASURED` in as many words. And the positive
boundary test in `test_collectability.py` built its fixture with
`verdict="UNMEASURED"` and then asserted that the result was adoptable,
current, integration-ready and dependency-closing.

That is `UNMEASURED` reading as PASS, wearing a hash. `tools/lb_retopo.py`
states the rule -- "UNMEASURED is NEVER PASS" -- and `tools/lb_deliver.py`
did not inherit it, which is how a delivery record whose entire quality
block was null went out as a delivery. This module is that rule made
structural: a verdict is dispatched by schema, validated semantically,
and only ONE verdict authorises adoption.

A DIGEST PROVES INTEGRITY, NEVER MERIT. It answers "was this edited?"
and says nothing whatever about what it says. Those are different
questions and only one of them was being asked.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.fidelity import certificate as CERT
from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused

REPO = Path(__file__).resolve().parents[3]
UTC = "2026-09-09T00:00:00Z"


def _scope():
    return {
        "name": "af-fidelity-import-certificate/1",
        "covers": ["vertex coordinates through the declared import chain"],
        "excludes": ["anything the importer does in C"],
        "warning": "not a visual verdict and never a substitute for one",
    }


def _cert(verdict=CERT.SUPPORTED, refusals=None, **over):
    body = {
        "schema": CERT.CERTIFICATE_SCHEMA,
        "verdict": verdict,
        "refusals": list(refusals or []),
        "scope": _scope(),
        "subject": {"source_sha256": "a" * 64,
                    "artifact_ids": ["factory/synthetic/thing.py"]},
        "utc": UTC,
    }
    body.update(over)
    body["digest"] = sealed.digest_of(body)
    return body


# --- the vocabulary is closed -----------------------------------------

def test_only_one_verdict_authorises_adoption():
    """Named as a single fact rather than derived, so a future verdict
    cannot join the adopting set by looking similar to one that does."""
    adopting = [v for v in CERT.VERDICTS
                if "ADOPTABLE" in CERT.AUTHORIZES[v]]
    assert adopting == [CERT.SUPPORTED]


@pytest.mark.parametrize("verdict", [
    "UNMEASURED", "UNKNOWN", "REFUSED", "PRESERVED_UNMEASURED",
])
def test_a_non_supporting_verdict_authorises_no_adoption(verdict):
    cert = _cert(verdict=verdict)
    assert CERT.validate_certificate(cert) is not None
    assert CERT.supports_adoption(cert) is False
    assert CERT.authorizes(cert, "ADOPTABLE") is False
    # ...but it is still allowed to authorise PRESERVATION, which is the
    # whole reason those verdicts exist rather than being refusals.
    assert CERT.authorizes(cert, "QUARANTINED") is True


def test_the_supported_verdict_authorises_adoption():
    """BOUNDARY. Without it a module that denied everything would pass
    every negative test above and be useless."""
    cert = _cert(verdict=CERT.SUPPORTED)
    assert CERT.supports_adoption(cert) is True
    assert CERT.authorizes(cert, "ADOPTABLE") is True


def test_an_invented_verdict_is_refused_rather_than_treated_as_unknown():
    with pytest.raises(FidelityRefused, match="not a certificate verdict"):
        CERT.validate_certificate(_cert(verdict="PASS"))


# --- schema dispatch ---------------------------------------------------

def test_a_certificate_with_no_schema_is_refused():
    body = _cert()
    del body["schema"]
    body["digest"] = sealed.digest_of(
        {k: v for k, v in body.items() if k != "digest"})
    with pytest.raises(FidelityRefused, match="declares no schema"):
        CERT.validate_certificate(body)


def test_a_certificate_declaring_an_unknown_schema_is_refused():
    with pytest.raises(FidelityRefused, match="unknown certificate schema"):
        CERT.validate_certificate(_cert(schema="af-something-else/1"))


def test_an_arbitrary_self_hashed_dictionary_is_not_a_certificate():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT, and did. Under the previous
    implementation this exact object satisfied "certificate verified"."""
    forged = {"anything": "at all"}
    forged["digest"] = sealed.digest_of({"anything": "at all"})
    assert sealed.verify_digest(forged) == forged["digest"]
    with pytest.raises(FidelityRefused):
        CERT.validate_certificate(forged)


# --- semantic validation ----------------------------------------------

def test_a_supported_verdict_with_refusals_is_a_contradiction():
    with pytest.raises(FidelityRefused, match="refusals"):
        CERT.validate_certificate(
            _cert(verdict=CERT.SUPPORTED,
                  refusals=["the UV layer set changed across the import"]))


def test_a_certificate_with_no_refusals_field_is_refused():
    """An absent list is not an empty list. `frozen_regions=None` versus
    `[]` is the same distinction the envelope draws: freezing is
    DECLARED, never assumed, and so is having found nothing wrong."""
    body = _cert()
    del body["refusals"]
    body["digest"] = sealed.digest_of(
        {k: v for k, v in body.items() if k != "digest"})
    with pytest.raises(FidelityRefused, match="does not say"):
        CERT.validate_certificate(body)


def test_a_certificate_with_no_scope_is_refused():
    """The house rule from `factory/fidelity/identity.py`, applied to a
    verdict rather than to a digest: a verdict with no statement of what
    it covers is a word every reader interprets differently."""
    with pytest.raises(FidelityRefused, match="scope"):
        CERT.validate_certificate(_cert(scope=None))


def test_a_scope_that_does_not_say_what_it_excludes_is_refused():
    with pytest.raises(FidelityRefused, match="EXCLUDES"):
        CERT.validate_certificate(_cert(scope={
            "name": "x", "covers": ["something"], "warning": "y"}))


def test_a_certificate_with_no_subject_is_refused():
    """A verdict about nothing in particular attaches to whatever the
    reader happens to be holding."""
    with pytest.raises(FidelityRefused, match="subject"):
        CERT.validate_certificate(_cert(subject=None))


# --- integrity is checked as well, not instead ------------------------

def test_an_altered_verdict_is_caught_by_the_digest():
    cert = _cert(verdict=CERT.UNMEASURED)
    cert["verdict"] = CERT.SUPPORTED       # digest field left alone
    with pytest.raises(FidelityRefused, match="does not match its content"):
        CERT.validate_certificate(cert)


def test_a_digest_mismatch_is_refused():
    cert = _cert()
    cert["digest"] = "0" * 64
    with pytest.raises(FidelityRefused, match="does not match its content"):
        CERT.validate_certificate(cert)


def test_a_certificate_with_no_digest_is_refused_rather_than_sealed_now():
    body = _cert()
    del body["digest"]
    with pytest.raises(FidelityRefused, match="carries no digest"):
        CERT.validate_certificate(body)


def test_integrity_and_merit_are_separate_questions():
    """Both halves in one test, because the point is that passing one
    says nothing about the other."""
    unmeasured = _cert(verdict=CERT.UNMEASURED)
    assert sealed.verify_digest(unmeasured) == unmeasured["digest"]
    assert CERT.validate_certificate(unmeasured) is not None
    assert CERT.supports_adoption(unmeasured) is False


# --- what a disposition may claim -------------------------------------

@pytest.mark.parametrize("verdict,disposition,allowed", [
    (CERT.SUPPORTED, "ADOPTABLE", True),
    (CERT.SUPPORTED, "QUARANTINED", True),
    (CERT.UNMEASURED, "ADOPTABLE", False),
    (CERT.UNMEASURED, "NON_ADOPTABLE", True),
    (CERT.UNKNOWN, "ADOPTABLE", False),
    (CERT.REFUSED, "ADOPTABLE", False),
    (CERT.PRESERVED_UNMEASURED, "ADOPTABLE", False),
    (CERT.PRESERVED_UNMEASURED, "QUARANTINED", True),
])
def test_the_authorisation_table_is_exhaustive_and_explicit(
        verdict, disposition, allowed):
    assert CERT.authorizes(_cert(verdict=verdict), disposition) is allowed


def test_an_unknown_disposition_is_authorised_by_nobody():
    assert CERT.authorizes(_cert(), "SOMETHING_NEW") is False


# --- the schema on disk agrees with the module ------------------------

def _schema():
    return json.loads(
        (REPO / "schema" / "af-fidelity-import-certificate-1.schema.json")
        .read_text(encoding="utf-8"))


def test_a_valid_certificate_validates_against_the_schema():
    import jsonschema
    schema = _schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(_cert())


def test_the_schema_verdict_enum_equals_the_module_vocabulary():
    assert sorted(_schema()["properties"]["verdict"]["enum"]) == \
        sorted(CERT.VERDICTS)


def test_the_schema_refuses_a_certificate_with_no_refusals_field():
    import jsonschema
    body = _cert()
    del body["refusals"]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(_schema()).validate(body)
