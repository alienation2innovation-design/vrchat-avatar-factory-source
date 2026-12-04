"""The ordering rule, and what a restart is allowed to do.

    The record reaches disk BEFORE the socket opens.

Everything here measures that one sentence, and its consequence: after
any crash, at any instant, a resumed process must never send a second
paid POST for a slot.
"""

from __future__ import annotations

import inspect

import pytest

from factory.generation.ledger import (
    CampaignLedger,
    SubmissionOutcomeUnknown,
)
from factory.generation.remote_contract import (
    RemoteState,
    SpendRefused,
    check_transition,
    IllegalRemoteTransition,
)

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


# ---------------------------------------------------------------------
# The ordering rule
# ---------------------------------------------------------------------


def test_the_record_says_submitting_before_the_driver_is_called(ledger):
    """Read from INSIDE the paid call.

    Not "the ledger wrote at some point before" — the assertion happens
    at the exact instant the socket would open, from the file, not from
    the object.
    """
    seen: dict[str, object] = {}

    def peek(plan):
        seen["disk"] = read_raw(ledger, plan.slot.slot_id)

    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")], on_submit=peek)
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                      expected_confirm_token=TOKEN, api_key_present=True)

    assert seen["disk"]["state"] == RemoteState.SUBMITTING.value
    assert seen["disk"]["submit_attempts"] == 1
    assert seen["disk"]["request_fingerprint"] == slot.fingerprint()
    assert seen["disk"]["payload_digest"] == make_plan(slot).payload_digest()


def test_the_record_is_fsynced_not_merely_written_before_the_call(
        make_ledger):
    """A buffered write that has not reached the platter is a write the
    power cut takes with it."""
    order: list[str] = []
    fsync = RecordingFsync()

    class Logging(RecordingFsync):
        def __call__(self, fileno):
            order.append("fsync")
            return fsync(fileno)

    ledger = make_ledger(fsync=Logging())
    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")],
                        on_submit=lambda plan: order.append("driver.submit"))
    with ledger.lock():
        run_to_authorized(ledger, slot)
        order.clear()
        ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                      expected_confirm_token=TOKEN, api_key_present=True)

    assert order[0] == "fsync"
    assert order.index("fsync") < order.index("driver.submit")


def test_nothing_is_sent_when_the_submitting_write_itself_fails(make_ledger):
    """If the record cannot be made durable, the POST must not happen.

    This is the ordering rule's other half. A driver call that went out
    while the record was un-writable would be a payment nothing on disk
    remembers.
    """
    fsync = RecordingFsync()
    ledger = make_ledger(fsync=fsync)
    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")])
    with ledger.lock():
        run_to_authorized(ledger, slot)
        fsync.fail_on = fsync.calls + 1
        with pytest.raises(OSError, match="simulated power loss"):
            ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                          expected_confirm_token=TOKEN, api_key_present=True)

    assert driver.submit_calls == []
    assert read_raw(ledger, "slot-a")["state"] == RemoteState.AUTHORIZED.value


# ---------------------------------------------------------------------
# Restart
# ---------------------------------------------------------------------


def _crash_after_submitting(make_ledger, slot):
    """Drive one slot to the exact post-crash state.

    The submit is entered, the SUBMITTING record is fsynced, the driver
    raises — and the process dies before the outcome can be recorded,
    which is simulated by failing the fsync of *that* write. What is
    left on disk is what a power cut leaves.
    """
    fsync = RecordingFsync()
    ledger = make_ledger(fsync=fsync)
    driver = FakeDriver(submit_error=ConnectionResetError("connection reset"))
    with ledger.lock():
        run_to_authorized(ledger, slot)
        fsync.fail_on = fsync.calls + 2      # let SUBMITTING land, kill the next
        with pytest.raises(OSError):
            ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                          expected_confirm_token=TOKEN, api_key_present=True)
    return ledger, driver


def test_a_crash_mid_submit_leaves_submitting_on_disk(make_ledger):
    slot = make_slot()
    ledger, driver = _crash_after_submitting(make_ledger, slot)
    payload = read_raw(ledger, "slot-a")
    assert payload["state"] == RemoteState.SUBMITTING.value
    assert payload["submit_attempts"] == 1
    assert payload["remote_task_id"] is None
    assert len(driver.submit_calls) == 1


def test_a_restart_never_sends_a_second_post(make_ledger):
    """THE test of this lane.

    A fresh ledger object, with no memory of the first, over the same
    files. It must refuse, and the fake driver's submit counter must
    still read one.
    """
    slot = make_slot()
    _, first_driver = _crash_after_submitting(make_ledger, slot)

    resumed = make_ledger()                       # a new process
    second_driver = FakeDriver(receipts=[receipt("task-would-be-2")])
    with resumed.lock():
        with pytest.raises(SpendRefused) as refused:
            resumed.submit(slot=slot, plan=make_plan(slot),
                           driver=second_driver,
                           expected_confirm_token=TOKEN, api_key_present=True)

    reasons = " | ".join(refused.value.reasons)
    assert "SUBMITTING" in reasons or "already been submitted" in reasons
    assert second_driver.submit_calls == []
    assert len(first_driver.submit_calls) == 1


def test_resume_reproduces_the_state_a_new_object_never_saw(make_ledger):
    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")])
    first = make_ledger()
    with first.lock():
        run_to_authorized(first, slot)
        first.submit(slot=slot, plan=make_plan(slot), driver=driver,
                     expected_confirm_token=TOKEN, api_key_present=True)
    before = first.read("slot-a")

    resumed: CampaignLedger = make_ledger()
    after = resumed.read("slot-a")
    assert after == before
    assert after.state is RemoteState.SUBMITTED
    assert after.remote_task_id == "task-1"
    assert resumed.slots_already_submitted() == 1


def test_an_interrupted_submit_becomes_honestly_unknown(make_ledger):
    slot = make_slot()
    _crash_after_submitting(make_ledger, slot)
    resumed = make_ledger()
    with resumed.lock():
        record = resumed.adopt_interrupted_submission("slot-a")
    assert record.state is RemoteState.SUBMISSION_OUTCOME_UNKNOWN
    assert record.remote_task_id is None
    history = read_raw(resumed, "slot-a")["state_history"][-1]
    assert "did not survive" in history["reason"]


def test_the_submitted_count_is_re_read_from_disk_not_remembered(make_ledger):
    """Two ledger objects; only one of them ever did the submitting."""
    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")])
    writer = make_ledger()
    onlooker = make_ledger()
    assert onlooker.slots_already_submitted() == 0

    with writer.lock():
        run_to_authorized(writer, slot)
        writer.submit(slot=slot, plan=make_plan(slot), driver=driver,
                      expected_confirm_token=TOKEN, api_key_present=True)

    assert onlooker.slots_already_submitted() == 1


def test_batch_limit_holds_across_a_restart(make_ledger):
    """Two slots submitted, limit two, then a fresh process tries a third."""
    first = make_ledger()
    with first.lock():
        grant(first, batch_limit=2, max_tasks=2)
        for name in ("slot-a", "slot-b"):
            slot = make_slot(name, seed=hash(name) % 1000)
            first.prepare(slot, ordered_view_ids=["front", "side"])
            first.authorize(name, expected_confirm_token=TOKEN, batch_limit=2)
            first.submit(slot=slot, plan=make_plan(slot),
                         driver=FakeDriver(receipts=[receipt(f"task-{name}")]),
                         expected_confirm_token=TOKEN, api_key_present=True)

    resumed = make_ledger()
    third = make_slot("slot-c", seed=99)
    with resumed.lock():
        resumed.prepare(third, ordered_view_ids=["front", "side"])
        with pytest.raises(SpendRefused, match="batch limit of 2"):
            resumed.authorize("slot-c", expected_confirm_token=TOKEN,
                              batch_limit=2)


# ---------------------------------------------------------------------
# SUBMISSION_OUTCOME_UNKNOWN has no automatic exit
# ---------------------------------------------------------------------


def test_no_public_ledger_method_accepts_a_reconciled_flag():
    """Structural, not documented.

    ``check_transition`` only lets a slot out of
    ``SUBMISSION_OUTCOME_UNKNOWN`` when the caller types
    ``reconciled=True``. If any public method on the ledger forwarded
    that flag, a caller could assert it without having consulted
    anything. None does; it is typed in private code that has just
    talked to the remote or just been handed an operator's decision.
    """
    offenders = []
    for name, member in inspect.getmembers(CampaignLedger,
                                           inspect.isfunction):
        if name.startswith("_"):
            continue
        if "reconciled" in inspect.signature(member).parameters:
            offenders.append(name)
    assert offenders == []


def test_the_frozen_table_refuses_the_exit_without_reconciliation():
    with pytest.raises(IllegalRemoteTransition, match="requires reconciled"):
        check_transition(RemoteState.SUBMISSION_OUTCOME_UNKNOWN,
                         RemoteState.SUBMITTED)


def test_an_unknown_slot_blocks_authorising_anything_else(make_ledger):
    """The campaign-level half. While one slot may already have been
    paid for, nothing new is authorised."""
    slot = make_slot()
    _crash_after_submitting(make_ledger, slot)
    ledger = make_ledger()
    with ledger.lock():
        ledger.adopt_interrupted_submission("slot-a")
        other = make_slot("slot-b", seed=11)
        ledger.prepare(other, ordered_view_ids=["front", "side"])
        with pytest.raises(SpendRefused) as refused:
            ledger.authorize("slot-b", expected_confirm_token=TOKEN,
                             batch_limit=4)
    assert any("SUBMISSION_OUTCOME_UNKNOWN" in r
               for r in refused.value.reasons)


def test_the_operator_exit_needs_a_name_and_a_reason(make_ledger):
    slot = make_slot()
    _crash_after_submitting(make_ledger, slot)
    ledger = make_ledger()
    with ledger.lock():
        ledger.adopt_interrupted_submission("slot-a")
        with pytest.raises(Exception, match="named operator"):
            ledger.resolve_unknown_by_operator(
                "slot-a", decision=RemoteState.REFUSED, operator=" ",
                reason="because")
        with pytest.raises(Exception, match="written reason"):
            ledger.resolve_unknown_by_operator(
                "slot-a", decision=RemoteState.REFUSED, operator="gary",
                reason="")


def test_the_operator_exit_leads_only_to_terminal_states(make_ledger):
    slot = make_slot()
    _crash_after_submitting(make_ledger, slot)
    ledger = make_ledger()
    with ledger.lock():
        ledger.adopt_interrupted_submission("slot-a")
        with pytest.raises(Exception, match="not a decision"):
            ledger.resolve_unknown_by_operator(
                "slot-a", decision=RemoteState.SUBMITTED, operator="gary",
                reason="I would like to try again")
        record = ledger.resolve_unknown_by_operator(
            "slot-a", decision=RemoteState.REFUSED, operator="gary",
            reason="checked the dashboard by hand; no task exists")
    assert record.state is RemoteState.REFUSED
    assert record.state.terminal
    # Closing it unblocks the campaign but can never re-open the slot.
    assert ledger.campaign_blockers() == []
    assert record.submit_attempts == 1


def test_a_closed_slot_can_never_be_submitted_again(make_ledger):
    slot = make_slot()
    _crash_after_submitting(make_ledger, slot)
    ledger = make_ledger()
    driver = FakeDriver(receipts=[receipt("task-would-be-2")])
    with ledger.lock():
        ledger.adopt_interrupted_submission("slot-a")
        ledger.resolve_unknown_by_operator(
            "slot-a", decision=RemoteState.REFUSED, operator="gary",
            reason="closed by hand")
        with pytest.raises(SpendRefused):
            ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                          expected_confirm_token=TOKEN, api_key_present=True)
    assert driver.submit_calls == []


def test_a_receipt_we_cannot_read_is_not_a_success(ledger):
    """A 2xx-less or task-id-less receipt means we do not know what the
    POST created, which is exactly the fail-closed state."""
    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("", http_status=500)])
    with ledger.lock():
        run_to_authorized(ledger, slot)
        with pytest.raises(SubmissionOutcomeUnknown):
            ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                          expected_confirm_token=TOKEN, api_key_present=True)
    payload = read_raw(ledger, "slot-a")
    assert payload["state"] == RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
    assert payload["submit_attempts"] == 1
    assert payload["last_disposition"] == "SUBMISSION_OUTCOME_UNKNOWN"


def test_a_raised_submit_records_unknown_before_it_propagates(ledger):
    slot = make_slot()
    driver = FakeDriver(submit_error=TimeoutError("read timed out"))
    with ledger.lock():
        run_to_authorized(ledger, slot)
        with pytest.raises(SubmissionOutcomeUnknown, match="may have been"):
            ledger.submit(slot=slot, plan=make_plan(slot), driver=driver,
                          expected_confirm_token=TOKEN, api_key_present=True)
    payload = read_raw(ledger, "slot-a")
    assert payload["state"] == RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
    assert "TimeoutError" in payload["last_error"]


def test_a_definitive_rejection_is_terminal_and_not_a_retry(ledger):
    """A complete rate-limit rejection creates no task — and still
    cannot be re-POSTed on this slot.

    The frozen table has no ``SUBMITTING -> AUTHORIZED`` edge and the
    schema caps ``submit_attempts`` at 1, so another attempt is another
    slot. Clearing the attempt to make room would be the same act as
    authorising a second payment.
    """
    from factory.generation.remote_contract import Disposition

    slot = make_slot()
    driver = FakeDriver(receipts=[receipt("task-1")])
    with ledger.lock():
        run_to_authorized(ledger, slot)
        ledger._advance(ledger.require("slot-a"), RemoteState.SUBMITTING,
                        submit_attempts=1, reason="staged")
        record = ledger.record_definitive_rejection(
            "slot-a", disposition=Disposition.RETRYABLE_NO_TASK_CREATED,
            reason="429 with a complete body: the request was not accepted")
    assert record.state is RemoteState.FAILED_REMOTE
    assert record.state.terminal
    assert record.submit_attempts == 1
    assert driver.submit_calls == []
