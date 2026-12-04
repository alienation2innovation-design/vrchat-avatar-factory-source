"""Nothing may mint an E0 authority context, and no record may claim one.

TWO DOORS, AND CLOSING ONLY ONE LEAVES THE ROOM OPEN.

The first is CONSTRUCTION: `mission_authority_context` and
`pre_run_context` build the objects that authorise. While E0 has no
durable approval they refuse.

The second is ASSERTION: `e0.is_bound` used to answer by reading the
record's own `authority` field. A dict carrying `{"authority": "BOUND"}`
is a claim, and a claim that is believed is an authority path -- so any
frozen, forged or stale record was a way back in even with construction
closed. `is_bound` is now False unconditionally.

WHAT IS DELIBERATELY NOT GUARDED. `post_run_receipt` records what a run
DID. It is evidence, and refusing to record would destroy the record --
the precise failure this quarantine exists to prevent. It is also
unreachable for new work anyway, since it consumes a pre-run context
that can no longer be minted, so guarding it would buy nothing and cost
the ability to write down what happened.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "tools" / "af") not in sys.path:
    sys.path.insert(0, str(REPO / "tools" / "af"))

import manifest as af  # noqa: E402

from factory.fidelity import context as C  # noqa: E402
from factory.fidelity import dagprojection as P  # noqa: E402
from factory.fidelity import e0  # noqa: E402
from factory.fidelity.identity import FidelityRefused  # noqa: E402
from factory.supervisor import board as B  # noqa: E402
from tests.unit.fidelity import e0fixtures  # noqa: E402

UTC = "2026-09-10T00:00:00Z"
DAG = {"schema_version": "af-dag-0.1.0", "milestone": "AF-SYNTHETIC",
       "nodes": [{"task_id": "alpha", "resource": "host", "writes": True,
                  "depends_on": [], "state": "READY"}]}


def test_a_mission_context_cannot_be_minted() -> None:
    with pytest.raises(FidelityRefused, match="no durable approval"):
        C.mission_authority_context(
            avatar="synthetic-avatar", milestone="AF-SYNTHETIC",
            lineage="syn1", projection=P.project(DAG), ruling_digests=[],
            authority_events=[], utc=UTC)


def test_a_pre_run_admission_cannot_be_minted() -> None:
    with pytest.raises(FidelityRefused, match="no durable approval"):
        C.pre_run_context(
            mission=e0fixtures.mission_v2(), task_id="alpha",
            attempt_id="attempt-1", dependency_claims=[], base_sha="0" * 40,
            input_artifact_hashes={}, owned_paths=[], forbidden_paths=[],
            utc=UTC)


def test_a_receipt_may_still_be_written_because_it_is_evidence() -> None:
    """FACTUAL, therefore NOT guarded. See the module docstring."""
    prerun = e0fixtures.prerun_v2()
    certificate, _receipt, _result, _anchor = e0fixtures.v2_chain()
    fresh = C.post_run_receipt(
        pre_run=prerun, run_id="run-2", outcome="DELIVERED",
        certificate_digest=certificate["digest"],
        artifact_ids=[e0fixtures.NS_V2 + "thing.txt"],
        artifact_byte_hashes={e0fixtures.NS_V2 + "thing.txt": "f" * 64},
        artifact_disposition="ADOPTABLE", utc=UTC)
    assert fresh["run_id"] == "run-2"


def test_binding_is_unresolved_even_for_a_real_mission() -> None:
    row = e0.binding(e0fixtures.mission_v2())
    assert row["authority"] == "UNRESOLVED"
    assert row["mission_authority_digest"] is None


def test_is_bound_is_false_for_a_record_that_claims_bound() -> None:
    """The assertion door. A record's own field is a claim, not a binding."""
    forged = {"authority": "BOUND", "mission_authority_digest": "a" * 64}
    assert e0.is_bound(forged) is False
    with pytest.raises(FidelityRefused, match="no durable approval"):
        e0.require_bound(forged, "advance the frontier")


def test_same_mission_cannot_certify_two_forged_records() -> None:
    forged = {"authority": "BOUND", "mission_authority_digest": "a" * 64}
    with pytest.raises(FidelityRefused, match="no durable approval"):
        e0.same_mission(forged, dict(forged), "join these")


def test_migrate_manifest_refuses_with_its_declared_type() -> None:
    """The caller catches TaskManifestError, so the refusal must BE one.

    A FidelityRefused escaping here would not be caught by any existing
    handler and would surface as a crash rather than a refusal.
    """
    with pytest.raises(af.TaskManifestError, match="no durable approval"):
        af.migrate_manifest(e0fixtures.manifest_v1(),
                            mission_authority_digest="c" * 64)


def test_require_e0_schedulable_refuses_with_its_declared_type() -> None:
    with pytest.raises(af.TaskManifestError, match="no durable approval"):
        af.require_e0_schedulable(e0fixtures.manifest_v2())


def test_the_frontier_refuses_a_mission_argument() -> None:
    import frontier
    with pytest.raises(FidelityRefused, match="no durable approval"):
        frontier.evaluate("AF-R14", mission=e0fixtures.mission_v2())


def test_the_board_binding_is_unresolved_whatever_it_is_handed() -> None:
    carried = B.binding_of({"authority": "BOUND",
                            "mission_authority_digest": "a" * 64,
                            "projection_digest": "b" * 64})
    assert carried["authority"] == "UNRESOLVED"
    assert carried["mission_authority_digest"] is None
    # the projection digest is a FACT about the graph and is preserved
    assert carried["projection_digest"] == "b" * 64
