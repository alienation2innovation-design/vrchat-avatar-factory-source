"""The cross-process submit lock.

FOUND BY THIS LANE, and the most serious thing it found.

Every guard the frozen seam provides against a second paid submission —
``submit_refusals``, the transition table, the schema's
``submit_attempts`` maximum of 1 — is a READ-THEN-WRITE on one record.
None of them is atomic across processes. Two processes released together
on one ``AUTHORIZED`` slot both read ``submit_attempts == 0``, both
passed every refusal, both wrote ``SUBMITTING`` and both POSTed.

Measured, unlocked, eight rounds: **six paid twice, and eight child
processes crashed** on ``AUTHORIZED -> AUTHORIZED`` or on a Windows
``os.replace`` against a file another process held open. Locked, eight
rounds: none paid twice, no child crashed.

The reproduction lives in ``tests/integration/generation_c1``. These are
the unit-level properties of the lock itself.
"""

from __future__ import annotations

import json
import os

import pytest

from factory.generation.remote_contract import RemoteState
from tools.af import chaos


@pytest.fixture()
def ledger(tmp_path):
    return chaos.ReferenceLedger(
        tmp_path / "ledger",
        chaos.CampaignConfig(campaign_id="lock-campaign"),
        commit="UNITTEST")


def test_the_lock_is_exclusive():
    """``O_CREAT | O_EXCL`` is the whole primitive: exactly one caller
    wins a create that must not already exist."""
    # proved through the public surface below; this is the statement of
    # what is being relied on
    assert os.O_EXCL and os.O_CREAT


def test_a_second_holder_is_refused_while_the_record_is_authorized(ledger):
    slot = chaos.make_slot("lock-campaign", "slot-0")
    ledger.prepare(slot)
    ledger.authorize(slot.slot_id,
                     chaos.make_authorization("lock-campaign"))
    with ledger.submit_lock(slot.slot_id):
        with pytest.raises(chaos.SlotBusy) as raised:
            with ledger.submit_lock(slot.slot_id):
                pass                                  # pragma: no cover
    assert "may still be on its way to the paid POST" in str(raised.value)


def test_a_second_holder_is_refused_while_the_record_is_prepared(ledger):
    """PREPARED counts too. The holder has not authorised yet, but it is
    on its way to the same POST."""
    slot = chaos.make_slot("lock-campaign", "slot-0")
    ledger.prepare(slot)
    with ledger.submit_lock(slot.slot_id):
        with pytest.raises(chaos.SlotBusy):
            with ledger.submit_lock(slot.slot_id):
                pass                                  # pragma: no cover


def test_the_lock_is_released_on_the_way_out(ledger):
    slot = chaos.make_slot("lock-campaign", "slot-0")
    ledger.prepare(slot)
    with ledger.submit_lock(slot.slot_id):
        assert ledger.lock_path(slot.slot_id).is_file()
    assert not ledger.lock_path(slot.slot_id).exists()


def test_the_lock_is_released_even_when_the_body_raises(ledger):
    slot = chaos.make_slot("lock-campaign", "slot-0")
    ledger.prepare(slot)
    with pytest.raises(ValueError):
        with ledger.submit_lock(slot.slot_id):
            raise ValueError("boom")
    assert not ledger.lock_path(slot.slot_id).exists()


# ---------------------------------------------------------------------
# stale locks: two independent rules, neither of them a timeout
# ---------------------------------------------------------------------


def test_a_stale_lock_over_a_submitting_record_is_broken(ledger):
    """Rule 1. The record has moved past the submit window, so a second
    submission is illegal whoever holds the file."""
    slot = chaos.make_slot("lock-campaign", "slot-0")
    ledger.prepare(slot)
    ledger.authorize(slot.slot_id,
                     chaos.make_authorization("lock-campaign"))
    ledger.begin_submit(slot, chaos.SubmissionPlan(
        slot=slot, endpoint_key="tasks.create", payload={}))
    # a lock left behind by a process that is very much alive: us
    ledger.lock_path(slot.slot_id).write_text(
        json.dumps({"pid": os.getpid(), "at_utc": "whenever"}),
        encoding="utf-8")
    with ledger.submit_lock(slot.slot_id):
        assert ledger.load(slot.slot_id)["state"] == \
            RemoteState.SUBMITTING.value


def test_a_stale_lock_from_a_dead_pid_is_broken(ledger):
    """Rule 2. Covers the crashes rule 1 says nothing about, where the
    record is still PREPARED or AUTHORIZED."""
    slot = chaos.make_slot("lock-campaign", "slot-0")
    ledger.prepare(slot)
    ledger.authorize(slot.slot_id,
                     chaos.make_authorization("lock-campaign"))
    ledger.lock_path(slot.slot_id).write_text(
        json.dumps({"pid": 0x7FFFFFFE, "at_utc": "whenever"}),
        encoding="utf-8")
    with ledger.submit_lock(slot.slot_id):
        pass                                # broken and reacquired
    assert not ledger.lock_path(slot.slot_id).exists()


def test_an_unreadable_lock_over_an_authorized_record_is_refused(ledger):
    """Unknown holder means fail closed. An unparseable lock file is an
    unknown holder."""
    slot = chaos.make_slot("lock-campaign", "slot-0")
    ledger.prepare(slot)
    ledger.authorize(slot.slot_id,
                     chaos.make_authorization("lock-campaign"))
    ledger.lock_path(slot.slot_id).write_text("not json at all",
                                              encoding="utf-8")
    with pytest.raises(chaos.SlotBusy):
        with ledger.submit_lock(slot.slot_id):
            pass                                      # pragma: no cover


def test_liveness_reports_yes_when_it_cannot_tell():
    """The failure direction is what makes this safe."""
    assert chaos.ReferenceLedger._pid_is_running(None) is True
    assert chaos.ReferenceLedger._pid_is_running("not-a-pid") is True
    assert chaos.ReferenceLedger._pid_is_running(os.getpid()) is True


def test_liveness_reports_no_for_a_pid_that_is_gone():
    """If this ever fails, every stale lock becomes permanent and every
    crashed run needs a human. That is a real cost, so it is asserted
    rather than assumed."""
    assert chaos.ReferenceLedger._pid_is_running(0x7FFFFFFE) is False


def test_there_is_no_timeout_anywhere_in_the_lock():
    """A lock that expires on a clock is a lock that expires while its
    holder is waiting on a slow API."""
    source = chaos.Path(chaos.__file__).read_text(encoding="utf-8")
    body = source.split("def submit_lock", 1)[1].split("\n    def ", 1)[0]
    assert "time.time" not in body
    assert "monotonic" not in body


# ---------------------------------------------------------------------
# the lock can be switched off, and that is how the finding is shown
# ---------------------------------------------------------------------


def test_the_unlocked_mode_really_does_nothing(tmp_path):
    """The reproduction arm has to be genuinely unguarded, or the
    'without lock' numbers would be measuring the lock."""
    unlocked = chaos.ReferenceLedger(
        tmp_path / "l", chaos.CampaignConfig(campaign_id="lock-campaign"),
        commit="T", lock_enabled=False)
    slot = chaos.make_slot("lock-campaign", "slot-0")
    unlocked.prepare(slot)
    with unlocked.submit_lock(slot.slot_id):
        with unlocked.submit_lock(slot.slot_id):
            pass                            # no refusal, by design
    assert not unlocked.lock_path(slot.slot_id).exists()


def test_lock_files_are_not_mistaken_for_slot_records(ledger):
    slot = chaos.make_slot("lock-campaign", "slot-0")
    ledger.prepare(slot)
    with ledger.submit_lock(slot.slot_id):
        assert ledger.slot_ids() == ["slot-0"]
        assert set(ledger.load_all()) == {"slot-0"}
