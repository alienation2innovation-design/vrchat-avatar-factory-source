"""An admission is a claim RE-MEASURED now, not a record found lying around.

THE PROBLEM THIS EXISTS FOR, counted rather than described: ten producer
nodes in this repository have zero task manifests and zero receipts.
Their artefacts are real and on disk; the runs that made them left no
evidence that can be validated. So there are exactly two honest options
and one dishonest one.

  fabricate a receipt for the historical run      DISHONEST, and easy,
                                                  and it would look
                                                  identical to a real one
  refuse the artefacts entirely                   honest and useless
  admit the ARTEFACT on a claim you re-measure    what this module does

An admission therefore says: "this file, at this hash, supports this
specific claim, and I checked that RIGHT NOW with this tool." It says
nothing whatever about the historical execution, and
`makes_no_claim_about` states that inside the record so a later reader
cannot quietly upgrade it.

WHAT REFUSES, AND WHY EACH ONE MATTERS.

  a missing artefact        an admission of a file nobody can open
  a wrong hash              the bytes are not the bytes that were checked
  absent remeasurement      the failure mode this module exists for: an
                            admission that merely repeats a historical
                            record IS that record with a new filename
  a remeasurement that
  did not hold              admitting on a failed check is worse than
                            not admitting
  stale authority           the claim was checked against a mission that
                            has since moved
  an ambiguous producer     two producers means the provenance question
                            has two answers
  an unenumerated claim     an admission covers what it says and nothing
                            adjacent to it

NO REAL LORD Z ADMISSION IS ISSUED HERE. Every producer in this file is
synthetic and lives in `tmp_path`. Nothing under `builds/` is read.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.fidelity import admission as A
from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused

REPO = Path(__file__).resolve().parents[3]
UTC = "2026-09-10T00:00:00Z"

AUTHORITY = "a" * 64
GRAPH = "b" * 64


@pytest.fixture
def producer(tmp_path):
    """A synthetic producer: one artefact on disk, and its real hash."""
    root = tmp_path / "synthetic-repo"
    (root / "parts").mkdir(parents=True)
    path = root / "parts" / "component.json"
    path.write_text(json.dumps({"synthetic": True}), encoding="utf-8")
    return {"root": root, "rel": "parts/component.json",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _remeasurement(result="HOLDS", **over):
    row = {"tool": "factory.fidelity.identity.geometry_digest",
           "predicate": "the component's geometry digest is unchanged",
           "utc": UTC, "result": result}
    row.update(over)
    return row


def _issue(producer, **over):
    kwargs = dict(
        admission_id="adm-synthetic-1",
        claim_id="claim-geometry-unchanged",
        producer_node="synthetic-producer",
        component_id="synthetic-component",
        lineage_id="syn1",
        artifacts=[{"path": producer["rel"], "sha256": producer["sha256"]}],
        claim="the component's geometry digest is unchanged",
        enumerated_claims=["the component's geometry digest is unchanged",
                           "the component has one shell"],
        remeasurement=_remeasurement(),
        authority_set_digest=AUTHORITY,
        current_authority_set_digest=AUTHORITY,
        graph_digest=GRAPH,
        repo_root=producer["root"],
        utc=UTC,
    )
    kwargs.update(over)
    return A.issue(**kwargs)


# --- the happy path ----------------------------------------------------

def test_an_admission_is_sealed_and_self_describing(producer):
    """BOUNDARY. Without it, a module that refused everything would pass
    every negative test in this file."""
    record = _issue(producer)
    assert record["schema"] == A.SCHEMA
    assert sealed.verify_digest(record) == record["digest"]
    assert record["producer_node"] == "synthetic-producer"
    assert record["artifacts"][0]["sha256"] == producer["sha256"]


def test_it_says_out_loud_what_it_does_not_claim(producer):
    """The sentence is IN the record, not in a docstring somewhere, so a
    reader holding only the JSON cannot upgrade it by assumption."""
    record = _issue(producer)
    assert "historical execution" in record["makes_no_claim_about"]


def test_the_admission_carries_the_remeasurement_that_justified_it(producer):
    record = _issue(producer)
    assert record["remeasurement"]["result"] == "HOLDS"
    assert record["remeasurement"]["tool"]
    assert record["remeasurement"]["predicate"]


# --- the artefacts have to be real ------------------------------------

def test_a_missing_artefact_refuses(producer):
    with pytest.raises(FidelityRefused, match="does not exist"):
        _issue(producer, artifacts=[{"path": "parts/absent.json",
                                     "sha256": producer["sha256"]}])


def test_a_wrong_hash_refuses(producer):
    with pytest.raises(FidelityRefused, match="sha256"):
        _issue(producer, artifacts=[{"path": producer["rel"],
                                     "sha256": "0" * 64}])


def test_an_admission_with_no_artefacts_refuses(producer):
    """An admission of nothing is a sentence."""
    with pytest.raises(FidelityRefused, match="no artefact"):
        _issue(producer, artifacts=[])


def test_the_hash_is_read_from_disk_not_taken_from_the_record(producer):
    """THE FIXTURE THAT WOULD HAVE FOOLED IT: the file changes after the
    admission is issued. Re-verification must notice."""
    record = _issue(producer)
    (producer["root"] / producer["rel"]).write_text("changed",
                                                    encoding="utf-8")
    with pytest.raises(FidelityRefused, match="sha256"):
        A.verify(record, producer["root"])


def test_verification_passes_while_the_bytes_are_unchanged(producer):
    """BOUNDARY for the check above."""
    record = _issue(producer)
    assert A.verify(record, producer["root"]) is record


# --- remeasurement is the whole point ---------------------------------

def test_an_absent_remeasurement_refuses(producer):
    """The failure this module exists for. An admission that repeats a
    historical record IS that record with a new filename."""
    with pytest.raises(FidelityRefused, match="remeasurement"):
        _issue(producer, remeasurement=None)


@pytest.mark.parametrize("field", ["tool", "predicate", "utc", "result"])
def test_an_incomplete_remeasurement_refuses(producer, field):
    row = _remeasurement()
    del row[field]
    with pytest.raises(FidelityRefused, match=field):
        _issue(producer, remeasurement=row)


def test_a_remeasurement_that_did_not_hold_refuses(producer):
    """Admitting on a FAILED check is worse than not admitting: the
    record then exists, and it reads like every other one."""
    with pytest.raises(FidelityRefused, match="did not hold"):
        _issue(producer, remeasurement=_remeasurement(result="DOES_NOT_HOLD"))


def test_an_unmeasured_remeasurement_refuses_AS_UNMEASURED(producer):
    """Not the same refusal, and the difference is the whole subject.

    DOES_NOT_HOLD means somebody measured and the claim was false.
    UNMEASURED means nobody established anything. Collapsing the two is
    the conflation this repository has already paid for -- `join_outcome`
    in `tools/lb_retopo.py` states "UNMEASURED is NEVER PASS" and
    `tools/lb_deliver.py:88-96` did not inherit it.

    An earlier version of this test accepted EITHER message, and a
    mutation removing the UNMEASURED branch entirely stayed green: the
    generic "did not hold" check below it caught the case and reported it
    as a failed measurement. The record would then have said a
    measurement failed when none was taken.
    """
    with pytest.raises(FidelityRefused, match="UNMEASURED") as caught:
        _issue(producer, remeasurement=_remeasurement(result="UNMEASURED"))
    text = str(caught.value)
    assert "nothing was established" in text
    assert "did not hold" not in text, (
        "an absent measurement was reported as a failed one; those are "
        "different facts and only one of them names a defect in the work")


def test_an_invented_remeasurement_result_refuses(producer):
    with pytest.raises(FidelityRefused, match="not a remeasurement result"):
        _issue(producer, remeasurement=_remeasurement(result="PASS"))


def test_a_remeasurement_whose_predicate_is_not_the_claim_refuses(producer):
    """THE FIXTURE THAT WOULD HAVE FOOLED IT, and it is a subtle one: a
    real measurement, genuinely performed, of something ELSE. The record
    would then be entirely truthful and still support the wrong claim."""
    with pytest.raises(FidelityRefused, match="does not measure the claim"):
        _issue(producer, remeasurement=_remeasurement(
            predicate="the component has one shell"))


# --- authority and provenance -----------------------------------------

def test_a_stale_authority_set_refuses(producer):
    with pytest.raises(FidelityRefused, match="stale"):
        _issue(producer, current_authority_set_digest="9" * 64)


def test_an_admission_with_no_authority_digest_refuses(producer):
    with pytest.raises(FidelityRefused, match="authority"):
        _issue(producer, authority_set_digest=None,
               current_authority_set_digest=None)


def test_an_admission_with_no_graph_digest_refuses(producer):
    with pytest.raises(FidelityRefused, match="graph"):
        _issue(producer, graph_digest=None)


@pytest.mark.parametrize("producer_node", [
    None, "", ["one", "two"], {"node": "one"},
])
def test_an_ambiguous_producer_refuses(producer, producer_node):
    """Two producers means the provenance question has two answers, and
    a reader will pick whichever one suits."""
    with pytest.raises(FidelityRefused, match="producer"):
        _issue(producer, producer_node=producer_node)


# --- the claim is bounded ---------------------------------------------

def test_a_claim_the_record_does_not_enumerate_refuses(producer):
    with pytest.raises(FidelityRefused, match="does not enumerate"):
        _issue(producer, claim="the component is visually approved",
               remeasurement=_remeasurement(
                   predicate="the component is visually approved"))


def test_an_empty_claim_refuses(producer):
    with pytest.raises(FidelityRefused, match="claim"):
        _issue(producer, claim="")


def test_an_admission_with_no_enumerated_claims_refuses(producer):
    """An unbounded claim list is an unbounded admission."""
    with pytest.raises(FidelityRefused, match="enumerate"):
        _issue(producer, enumerated_claims=[])


# --- immutability ------------------------------------------------------

def test_editing_the_claim_is_caught_by_the_digest(producer):
    record = _issue(producer)
    record["claim"] = "something much larger"
    with pytest.raises(FidelityRefused, match="does not match its content"):
        A.verify(record, producer["root"])


def test_editing_the_remeasurement_result_is_caught(producer):
    record = _issue(producer)
    record["remeasurement"]["result"] = "HOLDS"
    record["claim"] = record["claim"]
    record["remeasurement"]["utc"] = "2026-01-01T00:00:00Z"
    with pytest.raises(FidelityRefused, match="does not match its content"):
        A.verify(record, producer["root"])


# --- nothing real is issued -------------------------------------------

def test_no_admission_in_this_tranche_names_a_real_lord_z_producer():
    """Tranche 1 builds the machinery and issues nothing.

    Checked against the module rather than promised in a commit message:
    there is no registry, no default producer, and no path constant
    pointing at a real lineage.
    """
    body = (REPO / "factory" / "fidelity" / "admission.py").read_text(
        encoding="utf-8")
    for forbidden in ("lord-zyvrax", "lord-beeruz", "r15a", "r15z",
                      "0.1.0-meshy-master"):
        assert forbidden not in body, (
            "%r appears in admission.py; Tranche 1 issues no real "
            "admission and must not name a real lineage" % forbidden)


def test_the_module_reads_nothing_under_builds():
    body = (REPO / "factory" / "fidelity" / "admission.py").read_text(
        encoding="utf-8")
    assert "builds/" not in body


# --- the schema on disk agrees ----------------------------------------

def _schema():
    return json.loads(
        (REPO / "schema" / "af-imported-artifact-admission-1.schema.json")
        .read_text(encoding="utf-8"))


def test_an_issued_admission_validates_against_the_schema(producer):
    import jsonschema
    schema = _schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(_issue(producer))


def test_the_schema_remeasurement_results_equal_the_module_vocabulary():
    declared = _schema()["properties"]["remeasurement"]["properties"][
        "result"]["enum"]
    assert sorted(declared) == sorted(A.REMEASUREMENT_RESULTS)
