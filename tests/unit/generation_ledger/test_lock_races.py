"""The ways ``try_acquire`` used to hand one lock to two holders.

``try_acquire`` calls ``reclaim_reason`` exactly once, between "my
exclusive create failed" and "so I will take it over". Wrapping that
call places a competing thread on either side of the staleness
decision, which is enough to drive the first race deterministically --
no sleeps, no timing, no flake.

The second race is not schedulable that way. Two threads that both
cleared the staleness gate *before either wrote* would both write, and
each would read back its own id and believe it held the lock; but by
the time a competitor driven through the seam has finished, its record
is fresh, and the next contender correctly declines it. It was real
regardless, and what made it possible was acquiring by writing over
the file at all. It is covered here by asserting that shape --
``test_taking_over_never_writes_over_a_file_that_already_exists`` --
and by the stress tests.

Three of these fail against the code they were written for:
the race-1 replay, the no-overwrite guard, and the restore branch of
the new eviction. The rest are the recovery behaviour that had to
survive the fix.

The stress test at the bottom is the one that caught this in the first
place, kept and turned up: it failed about one run in eight.
"""
from __future__ import annotations

import json
import threading
import time

DEAD = 10_000_000          # a pid the liveness probe will call dead


def buries_only_the_ghost(pid):
    """Dead for the seeded ghost pid, alive for every real process.

    A probe that answers "dead" to everything is not a stale-lock
    scenario, it is a standing licence to evict whoever holds the lock
    right now -- including a contender that has just won it fairly. Two
    of the tests below asserted the wrong thing until this replaced
    ``lambda pid: False``.
    """
    return pid != DEAD


def seam(lock, before=None, after=None):
    """Wrap the one read *try_acquire* makes on the contended path.

    ``before`` runs on the way in and ``after`` on the way out, so a
    competing thread can be placed on either side of the staleness
    decision. Both sides are needed: one race turns on what happens
    before the lock is judged, the other on what happens between the
    judgement and the takeover.

    Only the first call is instrumented; ``try_acquire`` is called more
    than once in these tests.
    """
    original = lock._judge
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

    lock._judge = wrapper
    return fired


def write_stale(path, holder_id="ghost"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "lock_version": 1, "campaign_id": "c", "holder_id": holder_id,
        "pid": DEAD, "owner": "ghost", "acquired_epoch": 0.0,
        "heartbeat_epoch": 0.0, "acquired_utc": "-", "heartbeat_utc": "-",
    }), encoding="utf-8")


# =====================================================================
# race 1 -- FREE AFTER EXCL
# =====================================================================


def test_a_release_between_the_create_and_the_takeover_grants_nobody_two(
        ledger, make_ledger):
    """T2's exclusive create fails, T1 releases, T3 wins it fairly.

    T2 must not then decide the lock is "free" and write itself in.
    That is what it used to do, and T3 was already inside.
    """
    holder = ledger.new_lock(owner="T1")
    contender = make_ledger().new_lock(owner="T2")
    late = make_ledger().new_lock(owner="T3")

    assert holder.try_acquire() is True
    assert contender.try_acquire() is False      # loses, as it should

    # The holder lets go AFTER T2's exclusive create has already failed,
    # so T2 goes on to judge a lock file that is no longer there and is
    # told "the lock is free". T3 then wins it fairly, in the gap
    # between that answer and T2 acting on it.
    seam(contender,
         before=lambda: holder.release(),
         after=lambda: late.try_acquire())

    took_it = contender.try_acquire()
    assert took_it is False, (
        "T2 took a lock that T3 legitimately holds")
    assert late.held is True
    assert contender.held is False
    assert json.loads(contender.path.read_text(
        encoding="utf-8"))["holder_id"] == late.holder_id


def test_a_release_with_no_third_party_still_lets_the_contender_in(
        ledger, make_ledger):
    """The same seam, but nobody else takes it: T2 should get it.

    Closing race 1 must not cost the legitimate case.
    """
    holder = ledger.new_lock(owner="T1")
    contender = make_ledger().new_lock(owner="T2")

    assert holder.try_acquire() is True
    assert contender.try_acquire() is False
    seam(contender, before=lambda: holder.release())

    assert contender.try_acquire() is True
    assert contender.held is True


# =====================================================================
# race 2 -- LOST UPDATE between two reclaimers
# =====================================================================


def test_taking_over_never_writes_over_a_file_that_already_exists(
        make_ledger, monkeypatch):
    """The structural guard against LOST UPDATE coming back.

    That race cannot be scheduled through the reclaim seam -- by the
    time a competitor has finished, its record is fresh and the next
    contender correctly declines it. It was real all the same: two
    threads that both cleared the staleness gate before either wrote
    would both write, and each would read back its own id and believe
    it held the lock. What made it possible was acquiring by writing
    over the file at all.

    So this asserts the shape rather than the interleaving: no path
    through ``try_acquire`` may call ``_atomic_write_text``. Heartbeats
    still may -- a holder overwriting its own record is not a takeover.
    """
    import factory.generation.ledger as module

    calls = []
    original = module._atomic_write_text

    def spy(path, text, **kwargs):
        calls.append(str(path))
        return original(path, text, **kwargs)

    monkeypatch.setattr(module, "_atomic_write_text", spy)

    holder = make_ledger().new_lock(owner="A",
                                    liveness=buries_only_the_ghost)
    write_stale(holder.path)
    assert holder.try_acquire() is True         # via the reclaim path
    contender = make_ledger().new_lock(owner="B",
                                       liveness=buries_only_the_ghost)
    assert contender.try_acquire() is False     # via the contended path
    assert calls == [], f"acquisition wrote over the lock file: {calls}"

    holder.heartbeat()                          # this one is allowed to
    assert calls == [str(holder.path)]


def test_a_record_that_changes_between_judgement_and_eviction_goes_back(
        make_ledger):
    """The restore branch of the new eviction, driven on purpose.

    Eviction renames the lock file away before deleting it. If the
    record it moves is not the record it judged, it has just taken the
    file out from under a holder who won it fairly, and it has to put
    it back and lose the round.
    """
    evictor = make_ledger().new_lock(owner="A",
                                     liveness=buries_only_the_ghost)
    fresh = make_ledger().new_lock(owner="B")
    write_stale(evictor.path, holder_id="the-ghost")

    seam(evictor, after=lambda: (evictor.path.unlink(),
                                 fresh.try_acquire()))

    assert evictor.try_acquire() is False
    assert evictor.held is False
    assert fresh.held is True, "a live holder was evicted"
    assert json.loads(evictor.path.read_text(
        encoding="utf-8"))["holder_id"] == fresh.holder_id
    strays = [p.name for p in evictor.path.parent.iterdir()
              if p.name != evictor.path.name]
    assert strays == [], f"the restore left {strays}"


def test_two_reclaimers_of_one_stale_lock_cannot_both_win(make_ledger):
    """Both judge the same dead record. Only one may end up inside."""
    first = make_ledger().new_lock(owner="A", liveness=buries_only_the_ghost)
    second = make_ledger().new_lock(owner="B", liveness=buries_only_the_ghost)
    write_stale(first.path)

    seam(first, before=lambda: second.try_acquire())

    won = first.try_acquire()
    assert second.held is True
    assert won is False, "both reclaimers ended up holding one lock"
    assert first.held is False


def test_the_evicted_record_is_the_one_that_was_judged(make_ledger):
    """A stale record replaced mid-flight is not evicted blindly.

    Between judging and evicting, the stale holder can be replaced by a
    live one. Renaming that live record away and writing over it is how
    an eviction becomes a second holder.
    """
    evictor = make_ledger().new_lock(owner="A", liveness=buries_only_the_ghost)
    fresh = make_ledger().new_lock(owner="B")
    write_stale(evictor.path, holder_id="the-ghost")

    def someone_takes_it_over_first():
        assert evictor.path.exists()
        evictor.path.unlink()
        assert fresh.try_acquire() is True

    seam(evictor, before=someone_takes_it_over_first)

    assert evictor.try_acquire() is False
    assert fresh.held is True
    assert json.loads(evictor.path.read_text(
        encoding="utf-8"))["holder_id"] == fresh.holder_id


# =====================================================================
# the recovery this must not break
# =====================================================================


def test_a_dead_holder_is_still_reclaimed(make_ledger):
    taker = make_ledger().new_lock(owner="A", liveness=buries_only_the_ghost)
    write_stale(taker.path)
    assert taker.reclaim_reason() is not None
    assert taker.try_acquire() is True
    assert taker.held is True
    assert json.loads(taker.path.read_text(
        encoding="utf-8"))["holder_id"] == taker.holder_id


def test_a_timed_out_heartbeat_is_still_reclaimed(make_ledger, ledger_root):
    taker = make_ledger().new_lock(owner="A", liveness=lambda pid: True)
    write_stale(taker.path)                      # heartbeat_epoch 0.0
    assert "past the" in (taker.reclaim_reason() or "")
    assert taker.try_acquire() is True
    del ledger_root


def test_a_live_holder_is_never_reclaimed(make_ledger):
    holder = make_ledger().new_lock(owner="A")
    contender = make_ledger().new_lock(owner="B")
    assert holder.try_acquire() is True
    assert contender.try_acquire() is False
    assert contender.held is False
    assert holder.held is True


def test_a_corrupt_record_is_never_reclaimed(make_ledger):
    contender = make_ledger().new_lock(owner="A")
    contender.path.parent.mkdir(parents=True, exist_ok=True)
    contender.path.write_text("{not json", encoding="utf-8")
    assert contender.reclaim_reason() is None
    assert contender.try_acquire() is False
    assert contender.path.read_text(encoding="utf-8") == "{not json"


def test_eviction_leaves_no_litter_behind(make_ledger):
    taker = make_ledger().new_lock(owner="A", liveness=buries_only_the_ghost)
    write_stale(taker.path)
    assert taker.try_acquire() is True
    strays = [p.name for p in taker.path.parent.iterdir()
              if p.name != taker.path.name]
    assert strays == [], f"eviction left {strays}"


# =====================================================================
# stress -- the test that found it, with the volume turned up
# =====================================================================


def hammer(lock_factory, *, threads=8, rounds=40):
    """Return the peak number of threads simultaneously holding."""
    inside = 0
    peak = 0
    wins = 0
    guard = threading.Lock()
    start = threading.Barrier(threads)
    errors = []

    def worker():
        nonlocal inside, peak, wins
        try:
            start.wait(timeout=20)
            for _ in range(rounds):
                handle = lock_factory()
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

    workers = [threading.Thread(target=worker) for _ in range(threads)]
    for thread in workers:
        thread.start()
    for thread in workers:
        thread.join(timeout=60)
    assert not any(t.is_alive() for t in workers)
    assert not errors, errors
    return peak, wins


def test_stress_no_two_threads_are_ever_inside_together(ledger):
    peak, wins = hammer(lambda: ledger.new_lock(owner="thread"))
    assert peak == 1, f"{peak} threads held one lock at once"
    assert wins > 0


def test_stress_contenders_racing_a_stale_record(make_ledger):
    """Every round starts from a dead record, so every acquisition goes
    down the reclaim path rather than the uncontended create."""
    seeder = make_ledger().new_lock(owner="seed",
                                    liveness=buries_only_the_ghost)
    write_stale(seeder.path)

    def factory():
        return make_ledger().new_lock(owner="thread",
                                      liveness=buries_only_the_ghost)

    peak, wins = hammer(factory, threads=6, rounds=30)
    assert peak == 1, f"{peak} threads held one stale-reclaimed lock"
    assert wins > 0
