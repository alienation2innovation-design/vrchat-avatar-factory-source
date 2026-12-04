"""The ledger's job is to be unfalsifiable after the fact. These tests
are the evidence that an iteration cannot be rewritten, that a broken
lineage is caught, and that nothing here can record an approval."""

from __future__ import annotations

import json
import os

import pytest

from factory.rc1 import contracts as C
from factory.rc1 import ledger as L

RIGHTS = {"mode": C.RightsMode.OWNED_ORIGINAL.value,
          "exact_reproduction": False,
          "originality_constraint": "similarity review required"}


@pytest.fixture
def campaign(rc1_tmp):
    L.open_campaign(rc1_tmp, "beeruz-head-rc1-proof",
                    target_digest="a" * 64, rights=RIGHTS)
    return rc1_tmp / "beeruz-head-rc1-proof"


def record(parent=None, **overrides) -> dict:
    base = {
        "parent_candidate_sha": "bd2f9de",
        "target_digest": "a" * 64,
        "camera_digest": "b" * 64,
        "geometry_hash": "c" * 64,
        "parameter_changes": {},
        "render_hashes": {},
        "metric_report": {},
        "regression_report": [],
        "worker_tasks": [],
        "qa_state": "pending",
        "decision": "measured; no promotion",
        "parent_iteration": parent,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------
# Opening
# ---------------------------------------------------------------------


def test_a_campaign_records_its_rights_and_target(campaign):
    data = L.read_campaign(campaign)
    assert data["rights"]["mode"] == C.RightsMode.OWNED_ORIGINAL.value
    assert data["target_digest"] == "a" * 64


def test_a_campaign_cannot_be_reopened(rc1_tmp):
    L.open_campaign(rc1_tmp, "camp-x", target_digest="a", rights=RIGHTS)
    with pytest.raises(C.ImmutabilityError):
        L.open_campaign(rc1_tmp, "camp-x", target_digest="a", rights=RIGHTS)


def test_a_campaign_without_a_target_digest_is_refused(rc1_tmp):
    with pytest.raises(L.LedgerError):
        L.open_campaign(rc1_tmp, "camp-x", target_digest="", rights=RIGHTS)


def test_a_campaign_without_rights_is_refused(rc1_tmp):
    with pytest.raises(L.LedgerError):
        L.open_campaign(rc1_tmp, "camp-x", target_digest="a", rights={})


def test_an_unknown_rights_mode_is_refused(rc1_tmp):
    with pytest.raises(ValueError):
        L.open_campaign(rc1_tmp, "camp-x", target_digest="a",
                        rights={"mode": "WHATEVER"})


def test_a_bad_campaign_name_is_refused(rc1_tmp):
    for name in ("Bad Name", "", "x", "UPPER"):
        with pytest.raises(L.LedgerError):
            L.open_campaign(rc1_tmp, name, target_digest="a",
                            rights=RIGHTS)


def test_appending_without_a_campaign_is_refused(rc1_tmp):
    with pytest.raises(L.LedgerError):
        L.append_iteration(rc1_tmp / "nope", record())


# ---------------------------------------------------------------------
# Immutability
# ---------------------------------------------------------------------


def test_an_iteration_cannot_be_overwritten(campaign):
    L.append_iteration(campaign, record())
    with pytest.raises(C.ImmutabilityError):
        L.append_iteration(campaign, record(), index=0)


def test_an_identical_payload_is_still_refused(campaign):
    """Silent idempotence hides a controller that has lost its place."""
    payload = record()
    L.append_iteration(campaign, payload)
    with pytest.raises(C.ImmutabilityError):
        L.append_iteration(campaign, dict(payload), index=0)


def test_the_directory_claim_is_atomic(campaign):
    """os.mkdir, not check-then-write: two racing writers cannot both
    believe they won."""
    L.append_iteration(campaign, record())
    os.mkdir(campaign / "iteration-001")        # a rival got there
    with pytest.raises(C.ImmutabilityError):
        L.append_iteration(campaign, record(parent=0), index=1)


def test_a_rejected_record_leaves_no_directory_behind(campaign):
    with pytest.raises(L.LedgerError):
        L.append_iteration(campaign, {"decision": "incomplete"})
    assert L.iteration_dirs(campaign) == []


# ---------------------------------------------------------------------
# Lineage
# ---------------------------------------------------------------------


def test_iterations_advance_by_one(campaign):
    L.append_iteration(campaign, record())
    L.append_iteration(campaign, record(parent=0))
    L.append_iteration(campaign, record(parent=1))
    assert [d.name for d in L.iteration_dirs(campaign)] == [
        "iteration-000", "iteration-001", "iteration-002"]


def test_an_index_gap_is_refused(campaign):
    L.append_iteration(campaign, record())
    with pytest.raises(L.LedgerError):
        L.append_iteration(campaign, record(parent=0), index=5)


def test_the_first_iteration_may_not_have_a_parent(campaign):
    with pytest.raises(L.LedgerError):
        L.append_iteration(campaign, record(parent=0))


def test_a_later_iteration_must_name_its_parent(campaign):
    L.append_iteration(campaign, record())
    with pytest.raises(L.LedgerError):
        L.append_iteration(campaign, record(parent=None))


def test_a_nonexistent_parent_is_refused(campaign):
    L.append_iteration(campaign, record())
    with pytest.raises(L.LedgerError):
        L.append_iteration(campaign, record(parent=7))


def test_an_iteration_cannot_descend_from_itself_or_the_future(
        campaign):
    L.append_iteration(campaign, record())
    L.append_iteration(campaign, record(parent=0))
    with pytest.raises(L.LedgerError):
        L.append_iteration(campaign, record(parent=2))


def test_a_branching_lineage_is_allowed(campaign):
    """Five regional challengers all descend from the same champion."""
    L.append_iteration(campaign, record())
    for _ in range(3):
        L.append_iteration(campaign, record(parent=0))
    lineage = [i["parent_iteration"]
               for i in L.read_campaign(campaign)["iterations"]]
    assert lineage == [None, 0, 0, 0]


# ---------------------------------------------------------------------
# Completeness
# ---------------------------------------------------------------------


@pytest.mark.parametrize("field", L.REQUIRED_FIELDS)
def test_every_required_field_is_enforced(campaign, field):
    payload = record()
    del payload[field]
    with pytest.raises(L.LedgerError, match=field):
        L.append_iteration(campaign, payload)


def test_round_trip_preserves_the_record(campaign):
    payload = record(metric_report={"regions": {"chin": 0.2}},
                     render_hashes={"front": "d" * 64})
    L.append_iteration(campaign, payload)
    read = L.read_iteration(campaign, 0)
    assert read["metric_report"] == payload["metric_report"]
    assert read["render_hashes"] == payload["render_hashes"]
    assert read["index"] == 0


# ---------------------------------------------------------------------
# Tamper evidence
# ---------------------------------------------------------------------


def test_a_clean_campaign_verifies(campaign):
    L.append_iteration(campaign, record())
    L.append_iteration(campaign, record(parent=0))
    assert L.verify_campaign(campaign) == []


def test_an_edited_iteration_is_caught(campaign):
    L.append_iteration(campaign, record())
    path = campaign / "iteration-000" / L.ITERATION_FILE
    data = json.loads(path.read_text(encoding="utf-8"))
    data["geometry_hash"] = "f" * 64          # rewriting history
    path.write_text(json.dumps(data), encoding="utf-8")
    problems = L.verify_campaign(campaign)
    assert problems and problems[0]["problem"] == "digest mismatch"


def test_campaign_digest_is_deterministic(campaign):
    L.append_iteration(campaign, record())
    assert L.campaign_digest(campaign) == L.campaign_digest(campaign)


def test_campaign_digest_changes_when_an_iteration_is_added(campaign):
    L.append_iteration(campaign, record())
    before = L.campaign_digest(campaign)
    L.append_iteration(campaign, record(parent=0))
    assert L.campaign_digest(campaign) != before


# ---------------------------------------------------------------------
# Stopping
# ---------------------------------------------------------------------


@pytest.mark.parametrize("reason", list(C.StopReason))
def test_every_stop_reason_is_recordable(rc1_tmp, reason):
    name = f"c-{reason.value.lower().replace('_', '-')}"
    L.open_campaign(rc1_tmp, name, target_digest="a", rights=RIGHTS)
    root = rc1_tmp / name
    stopped = L.stop(root, reason, note="recorded by test")
    assert stopped["reason"] == reason.value
    assert L.is_stopped(root)


def test_a_stopped_campaign_accepts_no_more_iterations(campaign):
    L.append_iteration(campaign, record())
    L.stop(campaign, C.StopReason.CONVERGED, note="done measuring")
    with pytest.raises(C.ImmutabilityError):
        L.append_iteration(campaign, record(parent=0))


def test_a_campaign_cannot_stop_twice(campaign):
    L.stop(campaign, C.StopReason.NO_PROGRESS, note="stuck")
    with pytest.raises(C.ImmutabilityError):
        L.stop(campaign, C.StopReason.CONVERGED, note="no really")


def test_a_stop_needs_a_note(campaign):
    with pytest.raises(L.LedgerError):
        L.stop(campaign, C.StopReason.CONVERGED, note="  ")


def test_an_unknown_stop_reason_is_refused(campaign):
    with pytest.raises(ValueError):
        L.stop(campaign, "BECAUSE_I_SAID_SO", note="x")


def test_the_stop_is_readable_from_the_campaign(campaign):
    L.stop(campaign, C.StopReason.HUMAN_REVIEW_REQUIRED,
           note="ready for Gary")
    assert L.read_campaign(campaign)["stop"]["reason"] == \
        C.StopReason.HUMAN_REVIEW_REQUIRED.value


# ---------------------------------------------------------------------
# The ledger has no approval authority
# ---------------------------------------------------------------------


@pytest.mark.parametrize("claim", [
    "Gary approved this head",
    "visually approved",
    "promoted to production",
    "canonical write performed",
    "gate passed",
])
def test_a_decision_claiming_approval_is_refused(campaign, claim):
    with pytest.raises(L.LedgerError, match="authority"):
        L.append_iteration(campaign, record(decision=claim))


def test_a_structured_decision_claiming_approval_is_also_refused(
        campaign):
    with pytest.raises(L.LedgerError):
        L.append_iteration(campaign, record(
            decision={"outcome": "champion",
                      "note": "human approved at the visual gate"}))


def test_a_stop_note_claiming_approval_is_refused(campaign):
    with pytest.raises(L.LedgerError):
        L.stop(campaign, C.StopReason.CONVERGED,
               note="converged and Gary approved it")


def test_an_honest_measurement_decision_is_accepted(campaign):
    L.append_iteration(campaign, record(
        decision={"outcome": "new engineering champion",
                  "basis": "chin region improved, nothing regressed",
                  "human_gate": "NOT REQUESTED"}))
    assert L.read_iteration(campaign, 0)["decision"]["outcome"] == \
        "new engineering champion"


def test_the_campaign_states_its_own_limits(campaign):
    assert "cannot promote" in \
        L.read_campaign(campaign)["authority"]


def test_the_stop_states_it_is_not_an_approval(campaign):
    stopped = L.stop(campaign, C.StopReason.HUMAN_REVIEW_REQUIRED,
                     note="ready for review")
    assert "not an approval" in stopped["authority"]


# ---------------------------------------------------------------------
# Roots are the caller's
# ---------------------------------------------------------------------


def test_the_campaign_root_is_caller_supplied(rc1_tmp):
    """Nothing here may hard-code a path inside the repo."""
    L.open_campaign(rc1_tmp / "nested" / "deep", "camp-x",
                    target_digest="a", rights=RIGHTS)
    assert (rc1_tmp / "nested" / "deep" / "camp-x"
            / L.CAMPAIGN_FILE).exists()
