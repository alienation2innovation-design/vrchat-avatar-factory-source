"""Three contexts, written once, resolvable from a cold process.

THE CLASS OF LIE THIS FILE PREVENTS. A lane says it ran against the
mission. Nothing checks which mission, because there is nothing to check
against: `dag_sha`, `mission_revision`, `authority_event` and
`lineage_id` return zero matches repository-wide. So "bound to the
mission" means a string in a prompt, and a string is not a binding.

The three contexts here are deliberately SEPARATE objects rather than one
blob, and the separation is the design, not tidiness:

  MissionAuthorityContext  what the mission IS -- graph, rulings, lineage
  PreRunContext            what one attempt was ADMITTED against
  PostRunReceipt           what that attempt actually PRODUCED

A single mixed context would have to be rewritten whenever any of the
three moved, which is how a running lane's admission gets invalidated by
a sibling lane finishing, and how board-level state ends up inside a
worker-attempt digest. Amendment 3 of the design made exactly that
mistake and it is corrected here.

WRITE-ONCE IS THE OTHER HALF. A record that can be edited after the fact
is not evidence -- and `builds/` is immutable by project rule, so the
store must refuse a differing rewrite rather than perform it.

Nothing here reads or writes a real path under `builds/`; every store in
this file lives in `tmp_path`.
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from factory.fidelity import context as C
from factory.fidelity import dagprojection as P
from factory.fidelity import store as S
from factory.fidelity.identity import FidelityRefused

UTC = "2026-09-09T00:00:00Z"


def _dag():
    return {
        "schema_version": "af-dag-0.1.0",
        "milestone": "AF-SYNTHETIC",
        "resource_classes": {"blender": {"capacity": 1, "why": "one writer"}},
        "nodes": [
            {"task_id": "alpha", "resource": "host", "writes": True,
             "weight": "small", "depends_on": [], "unlocks": ["beta"],
             "state": "READY"},
            {"task_id": "beta", "resource": "host", "writes": True,
             "weight": "small", "depends_on": ["alpha"], "unlocks": [],
             "state": "READY"},
        ],
    }


def _mission(**over):
    kwargs = dict(
        avatar="synthetic-avatar",
        milestone="AF-SYNTHETIC",
        lineage="syn1",
        projection=P.project(_dag()),
        ruling_digests=["a" * 64],
        authority_events=[{"source": "chronicle", "seq": 1,
                           "digest": "b" * 64}],
        utc=UTC,
    )
    kwargs.update(over)
    return C.mission_authority_context(**kwargs)


def _prerun(mission=None, **over):
    kwargs = dict(
        mission=mission or _mission(),
        task_id="beta",
        attempt_id="attempt-1",
        dependency_claims=[{"task_id": "alpha", "receipt_digest": "c" * 64}],
        base_sha="0" * 40,
        input_artifact_hashes={"docs/brief.md": "d" * 64},
        owned_paths=["factory/synthetic/"],
        forbidden_paths=["builds/"],
        utc=UTC,
    )
    kwargs.update(over)
    return C.pre_run_context(**kwargs)


def _receipt(pre_run=None, **over):
    kwargs = dict(
        pre_run=pre_run or _prerun(),
        run_id="run-1",
        outcome="DELIVERED",
        certificate_digest="e" * 64,
        artifact_ids=["factory/synthetic/thing.py"],
        artifact_byte_hashes={"factory/synthetic/thing.py": "f" * 64},
        artifact_disposition="ADOPTABLE",
        utc=UTC,
    )
    kwargs.update(over)
    return C.post_run_receipt(**kwargs)


# --- the three contexts are separate, and each is self-describing ------

def test_each_context_carries_its_own_schema_and_digest():
    for record, schema in ((_mission(), C.MISSION_SCHEMA),
                           (_prerun(), C.PRERUN_SCHEMA),
                           (_receipt(), C.RECEIPT_SCHEMA)):
        assert record["schema"] == schema
        assert len(record["digest"]) == 64
        assert C.verify_digest(record) == record["digest"]


def test_a_mission_context_carries_no_worker_attempt_data():
    """Amendment 3's mistake, as a test. Board-level authority and one
    worker's attempt are different lifetimes; mixing them means every
    attempt rewrites the authority."""
    mission = _mission()
    for forbidden in ("task_id", "attempt_id", "run_id", "outcome",
                      "artifact_ids", "certificate_digest"):
        assert forbidden not in mission


def test_a_pre_run_context_carries_no_result_data():
    """An admission cannot know what the run produced. If it could, the
    admission would have to be rewritten at the end, and a rewritten
    admission proves nothing about what was admitted."""
    pre_run = _prerun()
    for forbidden in ("outcome", "artifact_ids", "artifact_byte_hashes",
                      "certificate_digest", "run_id"):
        assert forbidden not in pre_run


def test_a_receipt_names_the_admission_it_answers():
    receipt = _receipt()
    pre_run = _prerun()
    assert receipt["pre_run_digest"] == pre_run["digest"]


# --- tamper evidence ---------------------------------------------------

@pytest.mark.parametrize("field,value", [
    ("task_id", "something-else"),
    ("attempt_id", "attempt-2"),
    ("base_sha", "1" * 40),
    ("mission_authority_digest", "9" * 64),
])
def test_editing_a_pre_run_field_is_caught_by_its_own_digest(field, value):
    pre_run = _prerun()
    pre_run[field] = value
    with pytest.raises(FidelityRefused, match="digest"):
        C.verify_digest(pre_run)


def test_editing_a_receipt_artifact_hash_is_caught():
    receipt = _receipt()
    receipt["artifact_byte_hashes"]["factory/synthetic/thing.py"] = "0" * 64
    with pytest.raises(FidelityRefused, match="digest"):
        C.verify_digest(receipt)


def test_a_record_with_no_digest_is_refused_rather_than_recomputed():
    """Recomputing a missing digest would MINT authority for a record
    that never had any."""
    receipt = _receipt()
    del receipt["digest"]
    with pytest.raises(FidelityRefused, match="carries no digest"):
        C.verify_digest(receipt)


# --- the receipt binds the whole chain in one number -------------------

def test_the_receipt_digest_covers_every_link_the_design_names():
    """certificate, pre-run, task, attempt, run, artifact ids, artifact
    byte hashes, disposition. Each one moved separately, each must move
    the digest, or that link is decorative."""
    base = _receipt()
    variants = {
        "certificate_digest": dict(certificate_digest="1" * 64),
        "run_id": dict(run_id="run-2"),
        "artifact_ids": dict(artifact_ids=["factory/synthetic/other.py"],
                             artifact_byte_hashes={
                                 "factory/synthetic/other.py": "f" * 64}),
        "artifact_byte_hashes": dict(
            artifact_byte_hashes={"factory/synthetic/thing.py": "2" * 64}),
        "artifact_disposition": dict(artifact_disposition="QUARANTINED"),
        "outcome": dict(outcome="PARTIAL"),
    }
    for name, over in variants.items():
        assert _receipt(**over)["digest"] != base["digest"], (
            "%s does not reach the receipt digest, so it can be changed "
            "without breaking anything" % name)
    # and the pre-run link, moved through the pre-run itself
    other = _receipt(pre_run=_prerun(attempt_id="attempt-2"))
    assert other["digest"] != base["digest"]


def test_an_artifact_id_with_no_byte_hash_is_refused():
    with pytest.raises(FidelityRefused, match="byte hash"):
        _receipt(artifact_ids=["factory/synthetic/thing.py",
                               "factory/synthetic/unhashed.py"])


def test_a_byte_hash_for_an_artifact_nobody_declared_is_refused():
    with pytest.raises(FidelityRefused, match="does not declare"):
        _receipt(artifact_byte_hashes={"factory/synthetic/thing.py": "f" * 64,
                                       "factory/synthetic/ghost.py": "f" * 64})


# --- the isolation property, through real contexts ---------------------

def test_sibling_completion_via_a_new_receipt_leaves_a_running_prerun_valid():
    """THE CORE PROPERTY, restated where the contexts are real.

    Lane beta admitted itself against the mission. Lane alpha then
    finishes, and the DAG records that the only way it can -- by moving
    `state`. Beta's admission must still verify, or the honest options
    are to kill a healthy lane or to stop checking.
    """
    mission = _mission()
    running = _prerun(mission=mission)

    after = _dag()
    after["nodes"][0]["state"] = "DELIVERED"
    after["nodes"][0]["outcome_note"] = "alpha finished while beta ran"
    mission_after = _mission(projection=P.project(after))

    assert mission_after["digest"] == mission["digest"]
    assert running["mission_authority_digest"] == mission_after["digest"]
    assert C.verify_digest(running) == running["digest"]


def test_a_real_topology_change_does_invalidate_the_admission():
    """BOUNDARY. Without it, the isolation above could be achieved by
    binding to nothing at all."""
    mission = _mission()
    running = _prerun(mission=mission)
    rewired = _dag()
    rewired["nodes"][1]["depends_on"] = []
    assert _mission(projection=P.project(rewired))["digest"] != mission["digest"]
    assert running["mission_authority_digest"] != _mission(
        projection=P.project(rewired))["digest"]


# --- refusals on construction -----------------------------------------

def test_a_mission_context_without_a_projection_is_refused():
    with pytest.raises(FidelityRefused, match="projection"):
        _mission(projection=None)


def test_a_mission_context_built_on_a_raw_dag_is_refused():
    """Handing the DAG itself instead of its projection is the exact
    mistake the projection exists to prevent, so it is named."""
    with pytest.raises(FidelityRefused, match="projection"):
        _mission(projection=_dag())


def test_a_pre_run_context_with_an_unresolved_mission_is_refused():
    with pytest.raises(FidelityRefused, match="mission"):
        C.pre_run_context(mission=None, task_id="beta", attempt_id="a",
                          dependency_claims=[], base_sha="0" * 40,
                          input_artifact_hashes={}, owned_paths=[],
                          forbidden_paths=[], utc=UTC)


def test_a_dependency_claim_without_a_receipt_digest_is_refused():
    """A claim that a dependency is satisfied, with nothing behind it,
    is precisely how a PARTIAL lane once satisfied its successors."""
    with pytest.raises(FidelityRefused, match="receipt"):
        _prerun(dependency_claims=[{"task_id": "alpha"}])


def test_an_unknown_outcome_on_a_receipt_is_refused():
    with pytest.raises(FidelityRefused, match="outcome"):
        _receipt(outcome="FAILED")


# --- the store is write-once ------------------------------------------

def test_a_context_is_write_once(tmp_path):
    store = S.ContextStore(tmp_path / "contexts")
    record = _mission()
    first = store.put(record)
    second = store.put(record)
    assert first == second
    assert store.get(record["digest"])["digest"] == record["digest"]


def test_a_differing_rewrite_refuses(tmp_path):
    """THE FIXTURE THAT WOULD HAVE FOOLED IT: same address, different
    bytes. Content addressing makes this nearly impossible by accident,
    which is exactly why it must be caught when it happens."""
    store = S.ContextStore(tmp_path / "contexts")
    record = _mission()
    path = store.put(record)
    forged = dict(record, milestone="AF-SOMETHING-ELSE")
    path.write_text(json.dumps(forged), encoding="utf-8")
    with pytest.raises(FidelityRefused, match="does not match its address"):
        store.get(record["digest"])


def test_a_second_write_of_different_content_to_one_address_refuses(tmp_path):
    store = S.ContextStore(tmp_path / "contexts")
    record = _mission()
    store.put(record)
    forged = dict(record, milestone="AF-SOMETHING-ELSE")
    forged["digest"] = record["digest"]  # lie about the address
    with pytest.raises(FidelityRefused):
        store.put(forged)


def test_the_store_never_overwrites_an_existing_file(tmp_path):
    """`builds/` is immutable by project rule and receipts live there."""
    store = S.ContextStore(tmp_path / "receipts")
    record = _receipt()
    path = store.put(record)
    before = path.read_bytes()
    store.put(record)
    assert path.read_bytes() == before


# --- the index is derived, never authoritative -------------------------

def test_the_index_is_rebuildable_from_the_records_alone(tmp_path):
    store = S.ContextStore(tmp_path / "contexts")
    digests = sorted(store.put(r)and r["digest"]
                     for r in (_mission(), _prerun(), _receipt()))
    index_path = store.root / S.INDEX_BASENAME
    assert index_path.is_file()
    index_path.unlink()
    rebuilt = S.ContextStore(tmp_path / "contexts").rebuild_index()
    assert sorted(rebuilt["records"]) == digests


def test_a_stale_index_does_not_change_what_resolves(tmp_path):
    """The index is a convenience. If it disagreed with the records and
    anybody believed it, it would be a second source of truth."""
    store = S.ContextStore(tmp_path / "contexts")
    record = _mission()
    store.put(record)
    (store.root / S.INDEX_BASENAME).write_text(
        json.dumps({"schema": S.INDEX_SCHEMA, "records": {"9" * 64: "gone"}}),
        encoding="utf-8")
    assert store.get(record["digest"])["digest"] == record["digest"]
    with pytest.raises(FidelityRefused):
        store.get("9" * 64)


def test_a_record_resolves_from_a_cold_process(tmp_path):
    """No cache, no warm state, no module-level dictionary. A context
    that only resolves inside the process that wrote it is a variable."""
    store = S.ContextStore(tmp_path / "contexts")
    record = _mission()
    store.put(record)
    code = (
        "import json,sys;"
        "sys.path.insert(0, %r);"
        "from factory.fidelity.store import ContextStore;"
        "print(ContextStore(%r).get(%r)['milestone'])"
        % (str(__import__('pathlib').Path(__file__).resolve().parents[3]),
           str(tmp_path / 'contexts'), record["digest"]))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "AF-SYNTHETIC"


def test_an_absent_record_refuses_rather_than_returning_none(tmp_path):
    store = S.ContextStore(tmp_path / "contexts")
    with pytest.raises(FidelityRefused, match="no record"):
        store.get("a" * 64)


# --- the schemas and the modules must not drift apart ------------------

def _schema(name):
    from pathlib import Path
    path = (Path(__file__).resolve().parents[3] / "schema"
            / ("%s.schema.json" % name))
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name,builder", [
    ("af-mission-authority-context-1", _mission),
    ("af-pre-run-context-1", _prerun),
    ("af-post-run-receipt-1", _receipt),
])
def test_each_context_validates_against_its_schema(name, builder):
    import jsonschema
    schema = _schema(name)
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(builder())


def test_the_receipt_schema_outcome_enum_equals_the_module_vocabulary():
    """Two vocabularies that disagree are one vocabulary and one
    decoration, and the decoration is the one a reviewer reads."""
    declared = _schema("af-post-run-receipt-1")["properties"]["outcome"]["enum"]
    assert sorted(declared) == sorted(C.OUTCOMES)


def test_the_receipt_schema_retains_all_four_v1_outcomes():
    """Nothing existing was displaced. `af-lane-result/1` declares
    DELIVERED | PARTIAL | BLOCKED | REFUSED and all four survive."""
    declared = set(_schema("af-post-run-receipt-1")["properties"]["outcome"]["enum"])
    assert {"DELIVERED", "PARTIAL", "BLOCKED", "REFUSED"} <= declared


def test_failed_is_not_an_outcome_anywhere():
    """An earlier draft invented FAILED and silently dropped BLOCKED and
    REFUSED. BLOCKED means somebody else must move first; REFUSED means
    the lane declined on principle. Neither is 'it failed'."""
    assert "FAILED" not in C.OUTCOMES
    assert "FAILED" not in _schema("af-post-run-receipt-1")["properties"]["outcome"]["enum"]


def test_the_disposition_enum_matches_the_module():
    declared = _schema("af-post-run-receipt-1")["properties"][
        "artifact_disposition"]["enum"]
    assert sorted(declared) == sorted(C.DISPOSITIONS)


def test_a_receipt_carrying_a_forged_outcome_fails_the_schema():
    import jsonschema
    forged = _receipt()
    forged["outcome"] = "FAILED"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(
            _schema("af-post-run-receipt-1")).validate(forged)


def test_the_schemas_forbid_additional_properties():
    for name in ("af-mission-authority-context-1", "af-pre-run-context-1",
                 "af-post-run-receipt-1",
                 "af-imported-artifact-admission-1"):
        assert _schema(name)["additionalProperties"] is False, name
