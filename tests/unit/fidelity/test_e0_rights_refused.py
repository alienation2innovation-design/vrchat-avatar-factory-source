"""Integrity valid, mission unresolved, rights none. Three separate facts.

COLLAPSING THEM IS THE DEFECT. A single "is this good?" boolean cannot
say that a chain verified perfectly AND that nothing may be done with
it, so a reader gets one answer and infers the other. The E0 chains in
this repository are intact -- every digest checks, every link binds --
and they authorise nothing, because the resolver that issued them was
never approved.

So `Disposition` reports `integrity_valid`, `mission_context` and the
individual rights independently, and the gates refuse on the CLASS
before they look at the rights. Setting rights to False alone would make
each gate emit its ordinary "outcome X is not adoptable" message, which
does not mention E0 at all and sends the reader to repair the wrong
thing.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from factory.fidelity import collectability as K
from factory.fidelity.identity import FidelityRefused


def test_a_quarantined_disposition_reports_separate_facts(
        repo_with_v2_result: Path, v2_chain: tuple, MANIFEST_V2: dict) -> None:
    certificate, receipt, result, anchor = v2_chain
    disposition = K.validate_evidence_binding(
        certificate, receipt, result, anchor, manifest=MANIFEST_V2,
        repo_root=repo_with_v2_result)

    # the chain is INTACT ...
    assert disposition.integrity_valid is True
    assert disposition.outcome == "DELIVERED"
    # ... and it is collectable, because preserving it is the point ...
    assert disposition.collectable is True
    # ... and it authorises nothing.
    assert disposition.evidence_class == "E0_QUARANTINED"
    assert disposition.mission_context == "UNRESOLVED"
    # `bound` is the RESULT-to-RECEIPT binding and keeps that meaning: the
    # chain really is bound, which is exactly why the separation matters.
    # A reader who sees bound=True and infers mission authority is making
    # the leap this Disposition exists to prevent.
    assert disposition.bound is True
    assert disposition.adoptable is False
    assert disposition.current is False
    assert disposition.integration_ready is False
    assert disposition.closes_dependency is False


@pytest.mark.parametrize("act,gate", [
    ("ADOPT", lambda d: K.assert_adoptable(d)),
    ("MAKE_CURRENT", K.assert_can_be_current),
    ("INTEGRATION_READY", K.assert_integration_ready),
    ("CLOSE_DEPENDENCY", K.assert_can_close_dependency),
])
def test_each_right_refuses_and_names_the_quarantine(
        repo_with_v2_result: Path, v2_chain: tuple, MANIFEST_V2: dict,
        act: str, gate) -> None:
    """The MESSAGE matters, not just the refusal.

    An ordinary rights refusal says "outcome DELIVERED is not adoptable",
    which is both confusing and misleading here: the outcome is fine and
    the approval is missing.
    """
    certificate, receipt, result, anchor = v2_chain
    disposition = K.validate_evidence_binding(
        certificate, receipt, result, anchor, manifest=MANIFEST_V2,
        repo_root=repo_with_v2_result)
    with pytest.raises(FidelityRefused, match="no durable approval") as caught:
        gate(disposition)
    assert act in str(caught.value)


def test_a_relabelled_lane_refuses_outright(
        repo_with_v2_result: Path, v2_chain: tuple,
        MANIFEST_V2: dict) -> None:
    """A 0.2.0 manifest whose lane filed a /1 result.

    Either the result was relabelled or the lane ran against the wrong
    manifest. Both are worse than a refusal, so neither is resolved in
    the lane's favour.
    """
    certificate, receipt, result, anchor = v2_chain

    # RELABEL THE RESULT, which is the whole scenario: result.json is
    # written by the worker, so its schema_version is the one field a
    # lane could change to walk out of the quarantine. Nothing is minted
    # here -- an existing frozen document is edited, which is precisely
    # what the attack looks like.
    relabelled = dict(result)
    relabelled["schema_version"] = "af-lane-result/1"
    relabelled.pop("receipt_digest", None)

    with pytest.raises(FidelityRefused, match="MIXED_DOWNGRADED"):
        K.validate_evidence_binding(certificate, receipt, relabelled, anchor,
                                    manifest=MANIFEST_V2,
                                    repo_root=repo_with_v2_result)


def test_a_legacy_lane_outside_the_cutoff_gets_no_rights(
        repo_with_unbound_v1_result: Path, v1_chain: tuple,
        MANIFEST_V1: dict) -> None:
    """THE DOWNGRADE PATH. Declaring the old version does not buy the old
    reading; only having existed at the cutoff does."""
    certificate, receipt, result, anchor = v1_chain
    disposition = K.validate_evidence_binding(
        certificate, receipt, result, anchor, manifest=MANIFEST_V1,
        repo_root=repo_with_unbound_v1_result)
    assert disposition.evidence_class == "LEGACY_UNBOUND_NEW"
    assert disposition.integrity_valid is True
    assert disposition.collectable is True
    assert disposition.adoptable is False
    with pytest.raises(FidelityRefused, match="no durable approval"):
        K.assert_adoptable(disposition)


def test_a_cutoff_legacy_lane_keeps_exactly_its_old_behaviour(
        repo_with_v1_result: Path, v1_chain: tuple,
        MANIFEST_V1: dict) -> None:
    """Membership buys NOTHING NEW. It preserves what was already there.

    239 manifests predate this repair and none of them are being
    rewritten; breaking them would turn a quarantine into a migration.
    """
    certificate, receipt, result, anchor = v1_chain
    disposition = K.validate_evidence_binding(
        certificate, receipt, result, anchor, manifest=MANIFEST_V1,
        repo_root=repo_with_v1_result)
    assert disposition.evidence_class == "LEGACY_CUTOFF"
    assert disposition.adoptable is True
    assert K.assert_adoptable(disposition) is disposition


def test_a_legacy_lane_is_still_not_mission_bound(
        repo_with_v1_result: Path, v1_chain: tuple,
        MANIFEST_V1: dict) -> None:
    """Keeping the old rights is not the same as having a mission."""
    certificate, receipt, result, anchor = v1_chain
    disposition = K.validate_evidence_binding(
        certificate, receipt, result, anchor, manifest=MANIFEST_V1,
        repo_root=repo_with_v1_result)
    assert disposition.mission_context == "UNRESOLVED"
    assert disposition.bound is False


def test_an_e0_route_can_still_refuse_legacy_evidence_outright(
        repo_with_v1_result: Path, v1_chain: tuple,
        MANIFEST_V1: dict) -> None:
    """require_bound=True was how an E0 route rejected legacy evidence.
    That lever must keep working; the quarantine did not replace it."""
    certificate, receipt, result, anchor = v1_chain
    disposition = K.validate_evidence_binding(
        certificate, receipt, result, anchor, manifest=MANIFEST_V1,
        repo_root=repo_with_v1_result)
    with pytest.raises(FidelityRefused):
        K.assert_adoptable(disposition, require_bound=True)


def test_validation_without_a_repo_root_grants_no_rights(
        v2_chain: tuple, MANIFEST_V2: dict) -> None:
    """No repo_root means the committed manifest cannot be located, so
    the obligation cannot be derived -- and a right that has not been
    classified is not granted.

    It reports rather than raising, deliberately. Integrity is still
    measurable without a repository and saying so is useful; what is
    refused is the leap from "the chain is intact" to "you may use it".
    A route that wants rights supplies the repository, and there are six
    such routes, all of them named in the census.
    """
    certificate, receipt, result, anchor = v2_chain
    disposition = K.validate_evidence_binding(
        certificate, receipt, result, anchor, manifest=MANIFEST_V2,
        repo_root=None)
    assert disposition.integrity_valid is True
    assert disposition.evidence_class == "UNCLASSIFIED"
    assert disposition.collectable is True
    assert disposition.adoptable is False
    assert disposition.current is False
    assert disposition.integration_ready is False
    assert disposition.closes_dependency is False
    with pytest.raises(FidelityRefused, match="could not be classified"):
        K.assert_adoptable(disposition)


def test_seal_and_read_receipt_anchor_are_not_guarded() -> None:
    """FACTUAL. Refusing to anchor would destroy the run's own record."""
    state = K.seal_receipt_anchor({}, "a" * 64)
    assert K.read_receipt_anchor(state) == "a" * 64
