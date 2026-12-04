"""``GpuLease`` carried the same double-holder defect as the ledger.

``CampaignLock`` was written from this class and inherited its takeover
branch: write the file, then read it back to see whose id landed. That
is a write followed by a read, not a compare-and-swap. On the campaign
lock it meant two writers on one campaign; here it means two
generation runs on one card.

Same shape of coverage as ``generation_ledger/test_lock_races.py``: a
deterministic replay of the reachable race, a structural guard against
the unreachable one, the restore branch of the new eviction, and the
stale-recovery behaviour that had to survive.
"""
from __future__ import annotations

import json
import threading
import time

from factory.generation.lease import GpuLease


DEAD = 10_000_000


def buries_only_the_ghost(pid):
    """Dead for the seeded ghost pid, alive for every real process."""
    return pid != DEAD


def make(tmp_path, task_id, *, liveness=buries_only_the_ghost, **kwargs):
    return GpuLease(task_id=task_id, root=tmp_path,
                    liveness=liveness, **kwargs)


def seam(lease, before=None, after=None):
    """Wrap the one read ``try_acquire`` makes on the contended path.

    It has to be ``state``, not ``reclaim_reason``: when the slot turns
    out to be free, ``try_acquire`` returns straight from the read and
    never asks about staleness at all, so a seam on ``reclaim_reason``
    would never fire on the path this is testing.

    ``held`` short-circuits on a null holder id without reading, so the
    first ``state`` call really is the contended read.
    """
    original = lease.state
    fired = []

    def wrapper():
        if fired:
            return original()
        fired.append(True)
        if before is not None:
            before()
        result = original()
        if after is not None:
            after()
        return result

    lease.state = wrapper
    return fired


def write_stale(lease, holder_id="ghost"):
    lease.path.parent.mkdir(parents=True, exist_ok=True)
    lease.path.write_text(json.dumps({
        "holder_id": holder_id, "pid": DEAD, "task_id": "ghost",
        "acquired_epoch": 0.0, "heartbeat_epoch": 0.0, "note": "",
    }), encoding="utf-8")


def test_a_release_between_the_create_and_the_takeover_grants_nobody_two(
        tmp_path):
    holder = make(tmp_path, "T1")
    contender = make(tmp_path, "T2")
    late = make(tmp_path, "T3")

    assert holder.try_acquire() is True
    assert contender.try_acquire() is False

    seam(contender,
         before=lambda: holder.release(),
         after=lambda: late.try_acquire())

    assert contender.try_acquire() is False, (
        "T2 took a card that T3 legitimately holds")
    assert late.held is True
    assert contender.held is False


def test_a_release_with_no_third_party_still_lets_the_contender_in(
        tmp_path):
    holder = make(tmp_path, "T1")
    contender = make(tmp_path, "T2")
    assert holder.try_acquire() is True
    assert contender.try_acquire() is False
    seam(contender, before=lambda: holder.release())
    assert contender.try_acquire() is True
    assert contender.held is True


def test_taking_over_never_writes_over_a_file_that_already_exists(
        tmp_path, monkeypatch):
    """The structural guard: no acquisition may overwrite the slot."""
    calls = []
    original = GpuLease._atomic_write

    def spy(self, record):
        calls.append(str(self.path))
        return original(self, record)

    monkeypatch.setattr(GpuLease, "_atomic_write", spy)

    holder = make(tmp_path, "A")
    write_stale(holder)
    assert holder.try_acquire() is True          # via the reclaim path
    contender = make(tmp_path, "B")
    assert contender.try_acquire() is False      # via the contended path
    assert calls == [], f"acquisition wrote over the lease: {calls}"

    holder.heartbeat()                           # allowed to
    assert calls == [str(holder.path)]


def test_a_record_that_changes_between_judgement_and_eviction_goes_back(
        tmp_path):
    evictor = make(tmp_path, "A")
    fresh = make(tmp_path, "B")
    write_stale(evictor, holder_id="the-ghost")

    seam(evictor, after=lambda: (evictor.path.unlink(),
                                 fresh.try_acquire()))

    assert evictor.try_acquire() is False
    assert fresh.held is True, "a live holder was evicted"
    assert evictor.held is False
    strays = [p.name for p in evictor.path.parent.iterdir()
              if p.name != evictor.path.name]
    assert strays == [], f"the restore left {strays}"


def test_a_dead_holder_is_still_reclaimed(tmp_path):
    taker = make(tmp_path, "A")
    write_stale(taker)
    assert taker.reclaim_reason() is not None
    assert taker.try_acquire() is True
    assert taker.held is True


def test_a_timed_out_heartbeat_is_still_reclaimed(tmp_path):
    taker = make(tmp_path, "A", liveness=lambda pid: True)
    write_stale(taker)
    assert "past the" in (taker.reclaim_reason() or "")
    assert taker.try_acquire() is True


def test_a_live_holder_is_never_reclaimed(tmp_path):
    holder = make(tmp_path, "A")
    contender = make(tmp_path, "B")
    assert holder.try_acquire() is True
    assert contender.try_acquire() is False
    assert holder.held is True


def test_a_corrupt_record_is_never_reclaimed(tmp_path):
    contender = make(tmp_path, "A")
    contender.path.parent.mkdir(parents=True, exist_ok=True)
    contender.path.write_text("{not json", encoding="utf-8")
    assert contender.reclaim_reason() is None
    assert contender.try_acquire() is False
    assert contender.path.read_text(encoding="utf-8") == "{not json"


def test_eviction_leaves_no_litter_behind(tmp_path):
    taker = make(tmp_path, "A")
    write_stale(taker)
    assert taker.try_acquire() is True
    strays = [p.name for p in taker.path.parent.iterdir()
              if p.name != taker.path.name]
    assert strays == []


def test_stress_no_two_threads_ever_hold_one_card(tmp_path):
    inside = 0
    peak = 0
    wins = 0
    guard = threading.Lock()
    start = threading.Barrier(8)
    errors = []

    def worker():
        nonlocal inside, peak, wins
        try:
            start.wait(timeout=20)
            for _ in range(40):
                handle = make(tmp_path, "thread")
                if not handle.try_acquire():
                    continue
                try:
                    with guard:
                        inside += 1
                        wins += 1
                        peak = max(peak, inside)
                    time.sleep(0)
                finally:
                    with guard:
                        inside -= 1
                    handle.release()
        except BaseException as exc:               # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not any(t.is_alive() for t in threads)
    assert not errors, errors
    assert peak == 1, f"{peak} threads held one card at once"
    assert wins > 0
