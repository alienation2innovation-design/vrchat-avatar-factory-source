"""Reconciliation: establishing what the vendor actually did.

The order is mandated and it is not an implementation detail.
``retrieve`` first because it is free and answers most questions;
``list_recent`` only for what is left; and anything still ambiguous
stays exactly where it is. Nothing here guesses — a wrong guess
attaches one slot to another slot's paid task and loses both.
"""

from __future__ import annotations

import pytest

from factory.generation.remote_contract import RemoteState, SpendRefused

from .helpers import (
    TOKEN,
    FakeDriver,
    RecordingFsync,
    grant,
    make_plan,
    make_slot,
    read_raw,
    receipt,
    run_to_authorized,
    snapshot,
)


def _submitted(make_ledger, clock, *, slot_id="slot-a", task="task-1"):
    """One slot, cleanly submitted, with a known submission instant."""
    slot = make_slot(slot_id)
    ledger = make_ledger()
    driver = FakeDriver(receipts=[receipt(task, submitted_utc="")])
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                      expected_confirm_token=TOKEN, api_key_present=True)
    return ledger, slot


def _unknown(make_ledger, *, slot_id="slot-a"):
    """One slot left in SUBMISSION_OUTCOME_UNKNOWN by a dead process."""
    slot = make_slot(slot_id)
    fsync = RecordingFsync()
    ledger = make_ledger(fsync=fsync)
    driver = FakeDriver(submit_error=ConnectionResetError("reset"))
    with ledger.lock():
        run_to_authorized(ledger, slot)
        fsync.fail_on = fsync.calls + 2
        with pytest.raises(OSError):
            ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                          expected_confirm_token=TOKEN, api_key_present=True)
    resumed = make_ledger()
    with resumed.lock():
        resumed.adopt_interrupted_submission(slot_id)
    return resumed, slot


# ---------------------------------------------------------------------
# Step 1 — retrieve is always first
# ---------------------------------------------------------------------


def test_reconciliation_by_retrieve_adopts_the_remote_truth(make_ledger,
                                                            clock):
    ledger, _ = _submitted(make_ledger, clock)
    driver = FakeDriver(snapshots={
        "task-1": snapshot("task-1", RemoteState.SUCCEEDED_REMOTE,
                           consumed_credits=30, progress=100,
                           raw_status="SUCCEEDED")})
    with ledger.lock():
        report = driver and ledger.reconcile(driver)

    assert driver.retrieve_calls == ["task-1"]
    assert driver.list_calls == []          # free call answered it
    assert report.clear
    assert [r.action for r in report.retrieved] == ["retrieved"]
    payload = read_raw(ledger, "slot-a")
    assert payload["state"] == RemoteState.SUCCEEDED_REMOTE.value
    assert payload["consumed_credits"] == 30


def test_retrieve_never_drags_a_local_state_backwards(make_ledger, clock):
    """``VAULTED`` means WE hold the mesh. No later poll un-holds it."""
    ledger, _ = _submitted(make_ledger, clock)
    with ledger.lock():
        ledger.adopt_snapshot("slot-a", snapshot("task-1",
                                                 RemoteState.SUCCEEDED_REMOTE))
        ledger.record_vaulted(
            "slot-a", vault_dir="builds/_vault/slot-a",
            downloads=[{"name": "model.glb", "kind": "mesh",
                        "state": "verified", "sha256": "c" * 64}])
        driver = FakeDriver(snapshots={
            "task-1": snapshot("task-1", RemoteState.SUCCEEDED_REMOTE)})
        ledger.reconcile(driver)
    payload = read_raw(ledger, "slot-a")
    assert payload["state"] == RemoteState.VAULTED.value
    assert "not local completion" in payload["notes"]


def test_a_failing_retrieve_is_a_blocker_not_a_state_change(make_ledger,
                                                            clock):
    ledger, _ = _submitted(make_ledger, clock)
    driver = FakeDriver(retrieve_error=OSError("network unreachable"))
    with ledger.lock():
        report = ledger.reconcile(driver)
    assert not report.clear
    assert report.blocked[0].action == "retrieve-failed"
    assert read_raw(ledger, "slot-a")["state"] == RemoteState.SUBMITTED.value


def test_an_unknown_slot_is_never_polled(make_ledger):
    """It has no task id. Polling a task that may not exist cannot
    answer whether we paid."""
    ledger, _ = _unknown(make_ledger)
    driver = FakeDriver(recent=())
    with ledger.lock():
        ledger.reconcile(driver)
    assert driver.retrieve_calls == []
    assert driver.list_calls == [50]


# ---------------------------------------------------------------------
# Step 2 — list_recent, and only on a confident match
# ---------------------------------------------------------------------


def test_reconciliation_by_list_recent_on_a_confident_match(make_ledger,
                                                            clock):
    ledger, slot = _unknown(make_ledger)
    submitted_ms = int(clock.now * 1000)
    driver = FakeDriver(recent=(
        snapshot("task-theirs", RemoteState.IN_PROGRESS,
                 created_ms=submitted_ms - 3_600_000),
        snapshot("task-ours", RemoteState.SUCCEEDED_REMOTE,
                 created_ms=submitted_ms + 1_500),
    ))
    with ledger.lock():
        report = ledger.reconcile(driver)

    assert report.list_recent_called
    assert [r.action for r in report.recognised] == ["recognised"]
    assert report.recognised[0].remote_task_id == "task-ours"
    payload = read_raw(ledger, "slot-a")
    assert payload["state"] == RemoteState.SUBMITTED.value
    assert payload["remote_task_id"] == "task-ours"
    reconciled = [e for e in payload["state_history"]
                  if e.get("reconciled")]
    assert len(reconciled) == 1
    assert "window" in reconciled[0]["reason"]


def test_no_match_stays_blocked_and_never_clears_the_state(make_ledger,
                                                           clock):
    ledger, _ = _unknown(make_ledger)
    driver = FakeDriver(recent=(
        snapshot("task-theirs", RemoteState.SUCCEEDED_REMOTE,
                 created_ms=int(clock.now * 1000) - 86_400_000),))
    with ledger.lock():
        report = ledger.reconcile(driver)

    assert not report.clear
    assert report.recognised == ()
    assert "No match means STAY" in report.blocked[0].blocker
    assert read_raw(ledger, "slot-a")["state"] == \
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value


def test_an_empty_list_is_not_permission_to_assume_the_post_failed(
        make_ledger):
    ledger, _ = _unknown(make_ledger)
    with ledger.lock():
        report = ledger.reconcile(FakeDriver(recent=()))
    assert not report.clear
    assert read_raw(ledger, "slot-a")["state"] == \
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value


def test_two_plausible_candidates_are_a_blocker_not_a_tie_to_break(
        make_ledger, clock):
    ledger, _ = _unknown(make_ledger)
    now_ms = int(clock.now * 1000)
    driver = FakeDriver(recent=(
        snapshot("task-x", RemoteState.SUCCEEDED_REMOTE,
                 created_ms=now_ms + 1_000),
        snapshot("task-y", RemoteState.SUCCEEDED_REMOTE,
                 created_ms=now_ms + 2_000),
    ))
    with ledger.lock():
        report = ledger.reconcile(driver)
    assert not report.clear
    assert "nothing distinguishes them" in report.blocked[0].blocker
    assert read_raw(ledger, "slot-a")["remote_task_id"] is None


def test_a_task_another_slot_already_holds_is_never_claimed(make_ledger,
                                                            clock):
    """Otherwise one paid task would answer for two slots, and the
    second payment would look accounted for."""
    ledger, _ = _submitted(make_ledger, clock, slot_id="slot-a",
                           task="task-1")
    slot_b = make_slot("slot-b", seed=11)
    fsync = RecordingFsync()
    ledger_b = make_ledger(fsync=fsync)
    with ledger_b.lock():
        ledger_b.prepare(slot_b, ordered_view_ids=["front", "side"])
        ledger_b.authorize("slot-b", expected_confirm_token=TOKEN,
                           batch_limit=4)
        fsync.fail_on = fsync.calls + 2
        with pytest.raises(OSError):
            ledger_b.submit(slot=slot_b, plan=make_plan(slot_b),
                            driver=FakeDriver(
                                submit_error=ConnectionResetError("reset")),
                            expected_confirm_token=TOKEN,
                            api_key_present=True)
    resumed = make_ledger()
    with resumed.lock():
        resumed.adopt_interrupted_submission("slot-b")
        driver = FakeDriver(
            snapshots={"task-1": snapshot("task-1", RemoteState.PENDING)},
            recent=(snapshot("task-1", RemoteState.PENDING,
                             created_ms=int(clock.now * 1000)),))
        report = resumed.reconcile(driver)

    assert not report.clear
    assert "none is unclaimed" in report.blocked[0].blocker
    assert read_raw(resumed, "slot-b")["remote_task_id"] is None


def test_list_recent_raising_leaves_the_state_unresolvable(make_ledger):
    """A provider that cannot list must RAISE. That is not a failure to
    route around; it is the fact that this state has no automatic
    exit for this provider."""
    ledger, _ = _unknown(make_ledger)
    driver = FakeDriver()                     # its list_recent raises
    with ledger.lock():
        report = ledger.reconcile(driver)
    assert not report.clear
    assert report.list_recent_error is not None
    assert "NotImplementedError" in report.list_recent_error
    assert "a human must establish" in report.blocked[0].blocker
    assert read_raw(ledger, "slot-a")["state"] == \
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value


def test_a_slot_with_no_submission_instant_is_never_matched(make_ledger,
                                                            clock):
    """No instant, no window. Nothing here may be guessed."""
    ledger, _ = _unknown(make_ledger)
    record = ledger.read("slot-a")
    with ledger.lock():
        ledger.write(record.evolve(at_utc=ledger._now(), submitted_utc=None))
        report = ledger.reconcile(FakeDriver(recent=(
            snapshot("task-ours", RemoteState.SUCCEEDED_REMOTE,
                     created_ms=int(clock.now * 1000)),)))
    assert not report.clear
    assert "no usable submission instant" in report.blocked[0].blocker


def test_an_echoed_idempotency_key_is_decisive(make_ledger, clock):
    """When the provider can hand our key back, the creation window is
    not needed — but the match must still be unique."""
    ledger, slot = _unknown(make_ledger)
    keys = {"task-ours": slot.fingerprint(), "task-theirs": "somebody-else"}
    driver = FakeDriver(recent=(
        snapshot("task-theirs", RemoteState.SUCCEEDED_REMOTE, created_ms=1),
        snapshot("task-ours", RemoteState.SUCCEEDED_REMOTE, created_ms=1),
    ))
    with ledger.lock():
        report = ledger.reconcile(
            driver, identify=lambda s: keys.get(s.remote_task_id))
    assert report.recognised[0].remote_task_id == "task-ours"
    assert "idempotency key" in report.recognised[0].evidence


def test_two_tasks_carrying_our_key_are_a_blocker(make_ledger):
    ledger, slot = _unknown(make_ledger)
    driver = FakeDriver(recent=(
        snapshot("task-x", RemoteState.SUCCEEDED_REMOTE, created_ms=1),
        snapshot("task-y", RemoteState.SUCCEEDED_REMOTE, created_ms=1),
    ))
    with ledger.lock():
        report = ledger.reconcile(driver,
                                  identify=lambda s: slot.fingerprint())
    assert not report.clear
    assert "a human must look" in report.blocked[0].blocker


def test_reconciliation_unblocks_the_campaign_only_when_it_resolves(
        make_ledger, clock):
    ledger, _ = _unknown(make_ledger)
    other = make_slot("slot-b", seed=11)
    with ledger.lock():
        ledger.prepare(other, ordered_view_ids=["front", "side"])
        with pytest.raises(SpendRefused):
            ledger.authorize("slot-b", expected_confirm_token=TOKEN,
                             batch_limit=4)
        ledger.reconcile(FakeDriver(recent=(
            snapshot("task-ours", RemoteState.SUCCEEDED_REMOTE,
                     created_ms=int(clock.now * 1000) + 500),)))
        record = ledger.authorize("slot-b", expected_confirm_token=TOKEN,
                                  batch_limit=4)
    assert record.state is RemoteState.AUTHORIZED


def test_the_report_approves_nothing(make_ledger):
    ledger, _ = _unknown(make_ledger)
    with ledger.lock():
        report = ledger.reconcile(FakeDriver(recent=()))
    payload = report.to_dict()
    assert payload["approves"].startswith("NOTHING")
    assert payload["order"][0].startswith("retrieve")
