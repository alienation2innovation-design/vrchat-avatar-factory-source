"""The reference subject: a durable ledger, attacked from outside.

The lane that writes the real ledger is a sibling and does not exist at
this lane's base commit, so these tests grade
``tools.af.chaos.ReferenceLedger``. That is stated in every report and
it is stated here: **a green run of this file is a claim about the
reference subject, not about ``factory/generation/ledger.py``.** At
integration the Lead binds the real ledger behind
``tools.af.chaos.LedgerLike`` and re-runs these unchanged.

What is NOT reference-specific is the pressure being applied: every
assertion below is derived from the frozen contract or the frozen record
schema, so a real ledger that passes these is passing the same exam.
"""

from __future__ import annotations

import json

import pytest

from factory.generation.remote_contract import (
    IllegalRemoteTransition,
    RemoteState,
    SpendAuthorization,
    SpendRefused,
    SubmissionPlan,
)
from tools.af import chaos


@pytest.fixture()
def ledger(tmp_path):
    config = chaos.CampaignConfig(campaign_id="unit-campaign", batch_limit=4)
    return chaos.ReferenceLedger(tmp_path / "ledger", config,
                                 commit="UNITTEST")


@pytest.fixture()
def slot():
    return chaos.make_slot("unit-campaign", "slot-0")


def _plan(slot):
    return SubmissionPlan(slot=slot, endpoint_key="tasks.create",
                          payload={"seed": slot.seed})


def _authorized(ledger, slot):
    ledger.prepare(slot)
    ledger.authorize(slot.slot_id,
                     chaos.make_authorization("unit-campaign"))


# ---------------------------------------------------------------------
# the record on disk
# ---------------------------------------------------------------------


def test_prepare_writes_a_schema_valid_record_before_anything_else(
        ledger, slot):
    record = ledger.prepare(slot)
    assert record["state"] == RemoteState.PREPARED.value
    assert record["submit_attempts"] == 0
    assert record["remote_task_id"] is None
    assert chaos.schema_violations(record) == []
    on_disk = json.loads(ledger.path_for(slot.slot_id).read_text("utf-8"))
    assert on_disk == record


def test_prepare_is_idempotent_and_does_not_reset_a_live_record(
        ledger, slot):
    _authorized(ledger, slot)
    again = ledger.prepare(slot)
    assert again["state"] == RemoteState.AUTHORIZED.value


def test_an_invalid_record_is_refused_rather_than_written(ledger, slot):
    ledger.prepare(slot)
    with pytest.raises(chaos.LedgerCorruption) as raised:
        ledger.update(slot.slot_id, request_fingerprint="not-a-sha256")
    assert "request_fingerprint" in str(raised.value)
    # and the good record is still the one on disk
    assert chaos.schema_violations(ledger.load(slot.slot_id)) == []


def test_no_temporary_files_survive_a_write(ledger, slot):
    _authorized(ledger, slot)
    leftovers = [p.name for p in ledger.root.iterdir()
                 if p.suffix == ".tmp" or p.name.startswith(".")]
    assert leftovers == []


def test_revision_is_monotonic(ledger, slot):
    ledger.prepare(slot)
    revisions = [ledger.load(slot.slot_id)["revision"]]
    for _ in range(4):
        revisions.append(ledger.update(slot.slot_id)["revision"])
    assert revisions == sorted(revisions)
    assert len(set(revisions)) == len(revisions)


def test_a_rolled_back_write_is_detected_on_load(ledger, slot):
    ledger.prepare(slot)
    ledger.update(slot.slot_id)
    good = ledger.load(slot.slot_id)
    rolled_back = dict(good, revision=0)
    ledger.path_for(slot.slot_id).write_text(json.dumps(rolled_back),
                                             encoding="utf-8")
    with pytest.raises(chaos.LedgerCorruption) as raised:
        ledger.load(slot.slot_id)
    assert "backwards" in str(raised.value)


# ---------------------------------------------------------------------
# THE INVARIANT
# ---------------------------------------------------------------------


def test_a_second_submit_is_refused_with_every_reason_at_once(ledger, slot):
    _authorized(ledger, slot)
    ledger.begin_submit(slot, _plan(slot))
    ledger.transition(slot.slot_id, RemoteState.SUBMITTED,
                      remote_task_id="task-1", reason="ok")
    with pytest.raises(SpendRefused) as raised:
        ledger.begin_submit(slot, _plan(slot))
    joined = " ".join(raised.value.reasons)
    assert "already been submitted" in joined
    assert "already carries remote task" in joined
    assert "legal only from AUTHORIZED" in joined


def test_begin_submit_flushes_submitting_to_disk_before_it_returns(
        ledger, slot):
    """The ordering is the whole safety argument: there is no sequence
    in which a POST happens without a durable record saying it might
    have."""
    _authorized(ledger, slot)
    returned = ledger.begin_submit(slot, _plan(slot))
    on_disk = json.loads(ledger.path_for(slot.slot_id).read_text("utf-8"))
    assert on_disk["state"] == RemoteState.SUBMITTING.value
    assert on_disk["submit_attempts"] == 1
    assert on_disk == returned


def test_the_schema_itself_refuses_two_submissions(ledger, slot):
    """A second, independent lock. Even a ledger with a bug cannot
    persist a record claiming two paid submissions for one slot."""
    _authorized(ledger, slot)
    record = ledger.begin_submit(slot, _plan(slot))
    violations = chaos.schema_violations(dict(record, submit_attempts=2))
    assert violations
    assert any("submit_attempts" in v for v in violations)


def test_there_is_no_route_from_submitting_back_to_authorized():
    """Read the transition table for what is ABSENT."""
    with pytest.raises(IllegalRemoteTransition):
        chaos.check_transition(RemoteState.SUBMITTING, RemoteState.AUTHORIZED)
    with pytest.raises(IllegalRemoteTransition):
        chaos.check_transition(RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                               RemoteState.AUTHORIZED, reconciled=True)


def test_leaving_the_fail_closed_state_requires_typing_the_word(
        ledger, slot):
    _authorized(ledger, slot)
    ledger.begin_submit(slot, _plan(slot))
    ledger.transition(slot.slot_id, RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                      reason="no complete response")
    with pytest.raises(IllegalRemoteTransition) as raised:
        ledger.transition(slot.slot_id, RemoteState.SUBMITTED,
                          remote_task_id="task-1", reason="guessing")
    assert "reconciled=True" in str(raised.value)
    record = ledger.transition(slot.slot_id, RemoteState.SUBMITTED,
                               remote_task_id="task-1", reconciled=True,
                               reason="consulted the remote")
    assert record["state_history"][-1]["reconciled"] is True


def test_a_missing_authorization_refuses_before_any_socket(ledger, slot):
    ledger.prepare(slot)
    with pytest.raises(SpendRefused) as raised:
        ledger.begin_submit(slot, _plan(slot))
    assert any("spend authorisation" in r for r in raised.value.reasons)


def test_an_authorization_for_another_campaign_cannot_pay(tmp_path, slot):
    config = chaos.CampaignConfig(campaign_id="unit-campaign")
    ledger = chaos.ReferenceLedger(tmp_path / "l", config, commit="T")
    ledger.prepare(slot)
    ledger.authorize(slot.slot_id,
                     chaos.make_authorization("some-other-campaign"))
    with pytest.raises(SpendRefused) as raised:
        ledger.begin_submit(slot, _plan(slot))
    assert any("scoped to campaign" in r for r in raised.value.reasons)


def test_a_missing_api_key_refuses_before_any_file_is_written(tmp_path,
                                                             slot):
    config = chaos.CampaignConfig(campaign_id="unit-campaign",
                                  api_key_present=False)
    ledger = chaos.ReferenceLedger(tmp_path / "l", config, commit="T")
    _authorized(ledger, slot)
    with pytest.raises(SpendRefused) as raised:
        ledger.begin_submit(slot, _plan(slot))
    assert any("no API key" in r for r in raised.value.reasons)
    assert ledger.load(slot.slot_id)["state"] == RemoteState.AUTHORIZED.value


def test_a_ceiling_that_cannot_be_evaluated_is_not_a_ceiling(tmp_path, slot):
    config = chaos.CampaignConfig(campaign_id="unit-campaign",
                                  campaign_credit_ceiling=40,
                                  projected_credits=None)
    ledger = chaos.ReferenceLedger(tmp_path / "l", config, commit="T")
    _authorized(ledger, slot)
    with pytest.raises(SpendRefused) as raised:
        ledger.begin_submit(slot, _plan(slot))
    assert any("UNKNOWN" in r for r in raised.value.reasons)


def test_the_batch_limit_counts_slots_already_submitted(tmp_path):
    config = chaos.CampaignConfig(campaign_id="unit-campaign",
                                  batch_limit=1)
    ledger = chaos.ReferenceLedger(tmp_path / "l", config, commit="T")
    first = chaos.make_slot("unit-campaign", "slot-0")
    second = chaos.make_slot("unit-campaign", "slot-1")
    authorization = chaos.make_authorization("unit-campaign")
    for slot in (first, second):
        ledger.prepare(slot)
        ledger.authorize(slot.slot_id, authorization)
    ledger.begin_submit(first, _plan(first))
    with pytest.raises(SpendRefused) as raised:
        ledger.begin_submit(second, _plan(second))
    assert any("batch limit" in r for r in raised.value.reasons)


def test_fingerprint_drift_between_authorisation_and_submission_refuses(
        ledger, slot):
    _authorized(ledger, slot)
    ledger.update(slot.slot_id,
                  request_fingerprint="0" * 64)      # schema-valid, wrong
    with pytest.raises(SpendRefused) as raised:
        ledger.begin_submit(slot, _plan(slot))
    assert any("fingerprint drift" in r for r in raised.value.reasons)


# ---------------------------------------------------------------------
# the collision this lane found
# ---------------------------------------------------------------------


def test_two_slots_may_not_share_one_vendor_task_id(tmp_path):
    """FOUND BY THIS LANE. Neither the frozen contract nor the record
    schema forbids it, and the submit-count invariant survives it — but
    the second slot would vault the first slot's mesh."""
    config = chaos.CampaignConfig(campaign_id="unit-campaign")
    ledger = chaos.ReferenceLedger(tmp_path / "l", config, commit="T")
    authorization = chaos.make_authorization("unit-campaign")
    first = chaos.make_slot("unit-campaign", "slot-0")
    second = chaos.make_slot("unit-campaign", "slot-1")
    for slot in (first, second):
        ledger.prepare(slot)
        ledger.authorize(slot.slot_id, authorization)
        ledger.begin_submit(slot, _plan(slot))
    ledger.transition(first.slot_id, RemoteState.SUBMITTED,
                      remote_task_id="task-0001", reason="ok")
    with pytest.raises(chaos.TaskIdCollision) as raised:
        ledger.transition(second.slot_id, RemoteState.SUBMITTED,
                          remote_task_id="task-0001", reason="collision")
    assert "already holds it" in str(raised.value)


def test_the_frozen_schema_does_not_itself_forbid_the_collision(tmp_path):
    """The finding, stated as an assertion so it cannot quietly become
    false: two schema-valid records may name the same task id. The check
    has to live in a component that sees every slot at once."""
    config = chaos.CampaignConfig(campaign_id="unit-campaign")
    ledger = chaos.ReferenceLedger(tmp_path / "l", config, commit="T")
    slot = chaos.make_slot("unit-campaign", "slot-0")
    ledger.prepare(slot)
    ledger.authorize(slot.slot_id, chaos.make_authorization("unit-campaign"))
    record = ledger.begin_submit(slot, _plan(slot))
    a = dict(record, state=RemoteState.SUBMITTED.value,
             remote_task_id="task-0001")
    b = dict(a, slot_id="slot-1")
    assert chaos.schema_violations(a) == []
    assert chaos.schema_violations(b) == []


# ---------------------------------------------------------------------
# reconciliation refuses to conclude anything from silence
# ---------------------------------------------------------------------


def test_reconciliation_will_not_conclude_from_an_empty_list(tmp_path):
    plan = chaos.FaultPlan(seed=1, rate=0.0,
                           script={"submit": [chaos.Fault.CREATE_THEN_DIE],
                                   "list": [chaos.Fault.LIST_EMPTY]})
    with chaos.ChaosServer(plan) as server:
        driver = chaos.ChaosDriver(
            base_url=server.base_url,
            api_key=chaos.Secret("sk-test", label="api-key"))
        config = chaos.CampaignConfig(campaign_id="unit-campaign")
        ledger = chaos.ReferenceLedger(tmp_path / "l", config, commit="T")
        slot = chaos.make_slot("unit-campaign", "slot-0")
        outcome = chaos.run_slot(slot, ledger, driver,
                                 vault_root=tmp_path / "vault",
                                 authorization=chaos.make_authorization(
                                     "unit-campaign"),
                                 reconcile=True)
        posts = server.snapshot()["submit_posts_by_fingerprint"]
    assert outcome.final_state == \
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
    assert outcome.halted is True
    assert posts[slot.fingerprint()] == 1
    assert "EMPTY" in (ledger.load(slot.slot_id)["last_error"] or "")


def test_reconciliation_will_not_conclude_when_listing_is_unavailable(
        tmp_path):
    plan = chaos.FaultPlan(
        seed=1, rate=0.0,
        script={"submit": [chaos.Fault.CREATE_THEN_DIE],
                "list": [chaos.Fault.LIST_UNAVAILABLE]})
    with chaos.ChaosServer(plan) as server:
        driver = chaos.ChaosDriver(
            base_url=server.base_url,
            api_key=chaos.Secret("sk-test", label="api-key"))
        config = chaos.CampaignConfig(campaign_id="unit-campaign")
        ledger = chaos.ReferenceLedger(tmp_path / "l", config, commit="T")
        slot = chaos.make_slot("unit-campaign", "slot-0")
        outcome = chaos.run_slot(slot, ledger, driver,
                                 vault_root=tmp_path / "vault",
                                 authorization=chaos.make_authorization(
                                     "unit-campaign"),
                                 reconcile=True)
        posts = server.snapshot()["submit_posts_by_fingerprint"]
    assert outcome.final_state == \
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
    assert posts[slot.fingerprint()] == 1


def test_reconciliation_resolves_when_the_vendor_lists_our_task(tmp_path):
    plan = chaos.FaultPlan(seed=1, rate=0.0,
                           script={"submit": [chaos.Fault.CREATE_THEN_DIE]})
    with chaos.ChaosServer(plan) as server:
        driver = chaos.ChaosDriver(
            base_url=server.base_url,
            api_key=chaos.Secret("sk-test", label="api-key"))
        config = chaos.CampaignConfig(campaign_id="unit-campaign")
        ledger = chaos.ReferenceLedger(tmp_path / "l", config, commit="T")
        slot = chaos.make_slot("unit-campaign", "slot-0")
        outcome = chaos.run_slot(slot, ledger, driver,
                                 vault_root=tmp_path / "vault",
                                 authorization=chaos.make_authorization(
                                     "unit-campaign"),
                                 reconcile=True)
        posts = server.snapshot()["submit_posts_by_fingerprint"]
    assert outcome.final_state == RemoteState.TECHNICAL_PASS.value
    assert posts[slot.fingerprint()] == 1             # still ONE
    history = ledger.load(slot.slot_id)["state_history"]
    assert any(h.get("reconciled") for h in history)


# ---------------------------------------------------------------------
# crash recovery
# ---------------------------------------------------------------------


def test_a_record_found_in_submitting_becomes_outcome_unknown(tmp_path):
    """The rule a resumed process must follow, asserted without needing
    a real crash: SUBMITTING on disk at start-up means a paid POST was
    sent by a process that is gone."""
    plan = chaos.FaultPlan(seed=1, rate=0.0)
    with chaos.ChaosServer(plan) as server:
        driver = chaos.ChaosDriver(
            base_url=server.base_url,
            api_key=chaos.Secret("sk-test", label="api-key"))
        config = chaos.CampaignConfig(campaign_id="unit-campaign")
        ledger = chaos.ReferenceLedger(tmp_path / "l", config, commit="T")
        slot = chaos.make_slot("unit-campaign", "slot-0")
        ledger.prepare(slot)
        ledger.authorize(slot.slot_id,
                         chaos.make_authorization("unit-campaign"))
        ledger.begin_submit(slot, _plan(slot))        # and then "die"
        outcome = chaos.run_slot(slot, ledger, driver,
                                 vault_root=tmp_path / "vault",
                                 authorization=chaos.make_authorization(
                                     "unit-campaign"),
                                 reconcile=False)
        posts = server.snapshot()["submit_posts_by_fingerprint"]
    assert outcome.final_state == \
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
    assert posts == {}                                # NO POST was made
