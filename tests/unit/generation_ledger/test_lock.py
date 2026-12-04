"""One writer per campaign.

Two terminals resuming one campaign is the ordinary way this system
gets used, and it is the ordinary way one slot gets submitted twice.

Reclaim follows ``lease.py``'s rule exactly, and reuses its liveness
probe rather than reimplementing it: **recorded pid plus heartbeat
only, never a process name.** This project has already paid for that
lesson once, when a launch marker recorded an already-dead pid and each
new launch swept its live siblings.
"""

from __future__ import annotations

import threading
import time

import pytest

from factory.generation.ledger import (
    CampaignLock,
    LedgerLockLost,
    LedgerLockRequired,
    LedgerLockTimeout,
)

from .helpers import (
    TOKEN,
    FakeDriver,
    grant,
    make_plan,
    make_slot,
    receipt,
    run_to_authorized,
)


def test_every_mutating_call_requires_the_lock(ledger):
    slot = make_slot()
    with pytest.raises(LedgerLockRequired, match="campaign lock"):
        ledger.prepare(slot, ordered_view_ids=["front", "side"])
    with ledger.lock():
        ledger.prepare(slot, ordered_view_ids=["front", "side"])
    with pytest.raises(LedgerLockRequired):
        ledger.authorize("slot-a", expected_confirm_token=TOKEN)
    with pytest.raises(LedgerLockRequired):
        ledger.submit(slot=slot, plan=make_plan(slot), driver=FakeDriver(),
                      expected_confirm_token=TOKEN, api_key_present=True)


def test_reading_never_requires_the_lock(ledger):
    with ledger.lock():
        ledger.prepare(make_slot(), ordered_view_ids=["front", "side"])
    assert ledger.read("slot-a") is not None
    assert ledger.slots_already_submitted() == 0
    assert ledger.summary()["slots"] == 1


def test_a_second_writer_cannot_take_a_live_lock(ledger, make_ledger):
    other = make_ledger()
    with ledger.lock():
        second = other.new_lock(owner="the other terminal")
        assert second.try_acquire() is False
        with pytest.raises(LedgerLockTimeout, match="submitted twice"):
            second.acquire(timeout=0.0)


def test_only_one_of_many_concurrent_writers_holds_at_a_time(ledger):
    """Real threads, one lock, and a counter that would exceed one if
    two of them were ever inside together."""
    inside = 0
    peak = 0
    wins = 0
    guard = threading.Lock()
    start = threading.Barrier(6)

    def worker():
        nonlocal inside, peak, wins
        start.wait(timeout=10)
        for _ in range(20):
            handle = ledger.new_lock(owner="thread")
            if not handle.try_acquire():
                time.sleep(0.001)
                continue
            try:
                with guard:
                    inside += 1
                    wins += 1
                    peak = max(peak, inside)
                time.sleep(0.001)
            finally:
                with guard:
                    inside -= 1
                handle.release()

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert not any(t.is_alive() for t in threads)

    assert peak == 1
    assert wins > 0


def test_a_second_writer_cannot_submit_while_the_first_holds(ledger,
                                                             make_ledger):
    slot = make_slot()
    driver_b = FakeDriver(receipts=[receipt("task-b")])
    with ledger.lock():
        run_to_authorized(ledger, slot)
        other = make_ledger()
        with pytest.raises(LedgerLockTimeout):
            with other.lock(timeout=0.0):
                other.submit(slot=slot, plan=make_plan(slot),
                             driver=driver_b,
                             expected_confirm_token=TOKEN,
                             api_key_present=True)
    assert driver_b.submit_calls == []


def test_the_lock_is_released_when_the_block_raises(ledger):
    """``job.py``'s 3am deadlock comment, with money attached."""
    with pytest.raises(ZeroDivisionError):
        with ledger.lock():
            assert ledger.lock_path.exists()
            1 / 0
    assert not ledger.lock_path.exists()
    with ledger.lock():                      # and it can be taken again
        ledger.prepare(make_slot(), ordered_view_ids=["front", "side"])


def test_the_lock_is_released_when_a_spend_refusal_raises(ledger):
    from factory.generation.remote_contract import SpendRefused

    slot = make_slot()
    with pytest.raises(SpendRefused):
        with ledger.lock():
            ledger.prepare(slot, ordered_view_ids=["front", "side"])
            ledger.authorize("slot-a", expected_confirm_token=TOKEN)
    assert not ledger.lock_path.exists()


def test_release_never_removes_somebody_elses_lock(ledger):
    mine = ledger.new_lock(owner="mine")
    assert mine.try_acquire()
    theirs = ledger.new_lock(owner="theirs")
    theirs._holder_id = "a-holder-id-that-was-never-written"
    assert theirs.release() is False
    assert ledger.lock_path.exists()
    assert mine.release() is True


def test_a_dead_holder_is_reclaimed_and_a_live_one_is_not(ledger):
    """Liveness is asked of the RECORDED pid and of nothing else."""
    holder = ledger.new_lock(owner="holder", pid=4242)
    assert holder.try_acquire()
    holder._holder_id = None                 # that process is now gone

    still_alive = ledger.new_lock(owner="contender",
                                  liveness=lambda pid: True)
    assert still_alive.reclaim_reason() is None
    assert still_alive.try_acquire() is False

    gone = ledger.new_lock(owner="contender", liveness=lambda pid: False)
    assert gone.reclaim_reason() == "recorded pid 4242 is not running"
    assert gone.try_acquire() is True


def test_a_stale_heartbeat_alone_reclaims_only_once_it_is_stale(ledger,
                                                                clock):
    holder = ledger.new_lock(owner="holder", pid=4242,
                             liveness=lambda pid: True)
    assert holder.try_acquire()
    contender = CampaignLock(ledger.campaign_id, ledger.lock_path,
                             stale_after_seconds=300.0, clock=clock,
                             liveness=lambda pid: True)
    assert contender.try_acquire() is False
    clock.tick(301)
    assert contender.try_acquire() is True


def test_a_corrupt_lock_is_not_a_free_one(ledger):
    """Fail closed. Nothing about an unparseable record can be shown to
    be stale, and treating it as empty hands the campaign to a second
    writer while the first is still on it."""
    ledger.lock_path.parent.mkdir(parents=True, exist_ok=True)
    ledger.lock_path.write_text("{ not json", encoding="utf-8")
    contender = ledger.new_lock(owner="contender")
    assert contender.state()[0] == "corrupt"
    assert contender.reclaim_reason() is None
    assert contender.try_acquire() is False


def test_heartbeat_raises_once_the_lock_has_been_taken_away(ledger):
    holder = ledger.new_lock(owner="holder", pid=4242,
                             liveness=lambda pid: False)
    assert holder.try_acquire()
    thief = ledger.new_lock(owner="thief", liveness=lambda pid: False)
    assert thief.try_acquire()
    with pytest.raises(LedgerLockLost):
        holder.heartbeat()


def test_a_transient_sharing_violation_does_not_leak_the_lock(ledger,
                                                              monkeypatch):
    """Found by the concurrent test above, on Windows, in this lane.

    A contender merely READING the lock file stops the holder deleting
    it: CPython's ``open`` does not pass ``FILE_SHARE_DELETE``, so
    ``os.unlink`` raises ``PermissionError``. From ``lock()``'s
    ``finally`` that would leak the lock and take the whole campaign
    with it, so a sharing violation is retried — and only a sharing
    violation.
    """
    from factory.generation import ledger as ledger_module

    handle = ledger.new_lock(owner="holder")
    assert handle.try_acquire()

    real_unlink = ledger_module.os.unlink
    attempts = {"n": 0}

    def flaky(path):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise PermissionError(32, "being used by another process")
        return real_unlink(path)

    monkeypatch.setattr(ledger_module.os, "unlink", flaky)
    assert handle.release() is True
    assert attempts["n"] == 3
    assert not ledger.lock_path.exists()


def test_an_exclusive_create_race_is_contention_not_a_crash(ledger,
                                                            monkeypatch):
    """Also found by the concurrent test, also Windows.

    An exclusive create racing a concurrent unlink of the same name
    comes back as ERROR_ACCESS_DENIED rather than "already exists". It
    must read as contention — we did not create the file, so we do not
    hold it — and never as a crashed worker.
    """
    from factory.generation import ledger as ledger_module

    holder = ledger.new_lock(owner="holder")
    assert holder.try_acquire()

    real_open = ledger_module.os.open

    def denied(path, *args, **kwargs):
        if str(path) == str(ledger.lock_path):
            raise PermissionError(13, "Permission denied")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(ledger_module.os, "open", denied)
    contender = ledger.new_lock(owner="contender",
                                liveness=lambda pid: True)
    assert contender.try_acquire() is False
    assert contender.holder_id is None


def test_a_real_os_error_on_release_is_not_retried_away(ledger,
                                                        monkeypatch):
    from factory.generation import ledger as ledger_module
    from factory.generation.ledger import LedgerError

    handle = ledger.new_lock(owner="holder")
    assert handle.try_acquire()
    calls = {"n": 0}

    def broken(path):
        calls["n"] += 1
        raise OSError(5, "the disk is gone")

    monkeypatch.setattr(ledger_module.os, "unlink", broken)
    with pytest.raises(LedgerError, match="cannot release"):
        handle.release()
    assert calls["n"] == 1


def test_the_lock_file_is_never_mistaken_for_a_slot_record(ledger):
    with ledger.lock():
        ledger.prepare(make_slot(), ordered_view_ids=["front", "side"])
        grant(ledger)
        assert ledger.slot_ids() == ["slot-a"]
    assert ledger.slot_ids() == ["slot-a"]
