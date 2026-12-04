"""The single-slot GPU lease.

Every test uses a ``tmp_path`` root. Nothing here touches the machine's
real ``builds/_gpu/lease.json`` — a unit test that seized the actual
card would stall the lane that is genuinely using it.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

from factory.generation.lease import (
    GpuLease,
    LeaseLost,
    LeaseRecord,
    LeaseTimeout,
    NullLease,
    pid_alive,
)


def make_lease(tmp_path, task_id="task-a", **kwargs) -> GpuLease:
    return GpuLease(task_id, root=tmp_path / "_gpu", **kwargs)


# ---------------------------------------------------------------------
# Basic lifecycle
# ---------------------------------------------------------------------


def test_acquire_writes_a_record_and_release_removes_it(tmp_path):
    lease = make_lease(tmp_path)
    lease.acquire()
    assert lease.path.is_file()
    record = json.loads(lease.path.read_text(encoding="utf-8"))
    assert record["task_id"] == "task-a"
    assert record["pid"] > 0
    assert lease.release() is True
    assert not lease.path.exists()


def test_release_is_idempotent(tmp_path):
    lease = make_lease(tmp_path)
    lease.acquire()
    assert lease.release() is True
    assert lease.release() is False
    assert lease.release() is False


def test_release_never_removes_somebody_elses_lease(tmp_path):
    holder = make_lease(tmp_path, "task-holder")
    holder.acquire()
    intruder = make_lease(tmp_path, "task-intruder")
    # The intruder never acquired, so it has no holder id and no claim.
    assert intruder.release() is False
    assert holder.path.is_file()
    # Even a lease that *did* hold once must not delete a successor's.
    stolen_id = holder.holder_id
    assert stolen_id is not None
    holder.release()
    other = make_lease(tmp_path, "task-other")
    other.acquire()
    holder._holder_id = stolen_id      # pretend we still hold it
    assert holder.release() is False
    assert other.held is True


def test_context_manager_releases_on_exception(tmp_path):
    lease = make_lease(tmp_path)
    with pytest.raises(RuntimeError):
        with lease:
            assert lease.path.is_file()
            raise RuntimeError("boom")
    assert not lease.path.exists()


# ---------------------------------------------------------------------
# One slot: the second acquire waits
# ---------------------------------------------------------------------


def test_a_second_acquire_is_refused_while_the_first_holds(tmp_path):
    first = make_lease(tmp_path, "task-a")
    first.acquire()
    second = make_lease(tmp_path, "task-b")
    assert second.try_acquire() is False
    with pytest.raises(LeaseTimeout):
        second.acquire(timeout=0.2, initial_backoff=0.01, max_backoff=0.02)
    first.release()
    assert second.try_acquire() is True


def test_two_concurrent_acquires_serialize(tmp_path):
    """Fan-out is a queue behind one lease, not a race for one card."""
    order: list[str] = []
    barrier = threading.Barrier(2)

    def worker(name: str, hold: float) -> None:
        lease = make_lease(tmp_path, f"task-{name}")
        barrier.wait()
        lease.acquire(initial_backoff=0.005, max_backoff=0.02)
        order.append(f"{name}:in")
        time.sleep(hold)
        order.append(f"{name}:out")
        lease.release()

    threads = [threading.Thread(target=worker, args=("a", 0.12)),
               threading.Thread(target=worker, args=("b", 0.02))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert len(order) == 4, order
    # Whoever won, the two holds never overlap.
    assert order[0].endswith(":in") and order[1].endswith(":out")
    assert order[0].split(":")[0] == order[1].split(":")[0], order
    assert order[2].split(":")[0] == order[3].split(":")[0], order
    assert order[0].split(":")[0] != order[2].split(":")[0], order


def test_many_concurrent_acquires_never_overlap(tmp_path):
    live = 0
    peak = 0
    guard = threading.Lock()

    def worker(index: int) -> None:
        nonlocal live, peak
        lease = make_lease(tmp_path, f"task-{index}")
        lease.acquire(initial_backoff=0.002, max_backoff=0.02)
        with guard:
            live += 1
            peak = max(peak, live)
        time.sleep(0.01)
        with guard:
            live -= 1
        lease.release()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)
        assert not thread.is_alive()
    assert peak == 1, f"{peak} holders were live at once"


# ---------------------------------------------------------------------
# Reclaim: pid + heartbeat ONLY
# ---------------------------------------------------------------------


def _dead_pid() -> int:
    """A pid that is not running.

    Found by asking the OS about candidates rather than assuming one,
    so this cannot accidentally name a live process.
    """
    for candidate in range(999_000, 1_000_000):
        if not pid_alive(candidate):
            return candidate
    pytest.skip("could not find a pid that is provably not running")


def test_a_lease_held_by_a_dead_pid_is_reclaimed(tmp_path):
    stale = make_lease(tmp_path, "task-dead", pid=_dead_pid())
    stale.acquire()
    assert stale.path.is_file()

    fresh = make_lease(tmp_path, "task-live")
    assert fresh.is_reclaimable() is True
    assert "is not running" in (fresh.reclaim_reason() or "")
    assert fresh.try_acquire() is True
    record = LeaseRecord.from_dict(
        json.loads(fresh.path.read_text(encoding="utf-8")))
    assert record is not None and record.task_id == "task-live"


def test_a_live_lease_is_never_reclaimed(tmp_path):
    """The lesson this project already paid for: a live holder stays."""
    holder = make_lease(tmp_path, "task-live")
    holder.acquire()
    challenger = make_lease(tmp_path, "task-challenger")
    assert challenger.is_reclaimable() is False
    assert challenger.reclaim_reason() is None
    assert challenger.try_acquire() is False
    assert holder.held is True


def test_a_stale_heartbeat_is_reclaimable_even_with_a_live_pid(tmp_path):
    now = [1000.0]
    holder = make_lease(tmp_path, "task-slow", clock=lambda: now[0],
                        stale_after_seconds=60.0)
    holder.acquire()
    challenger = make_lease(tmp_path, "task-fast", clock=lambda: now[0],
                            stale_after_seconds=60.0)
    assert challenger.is_reclaimable() is False
    now[0] += 61.0
    assert challenger.is_reclaimable() is True
    assert "heartbeat" in (challenger.reclaim_reason() or "")
    assert challenger.try_acquire() is True


def test_a_heartbeat_keeps_a_slow_job_from_being_swept(tmp_path):
    now = [1000.0]
    holder = make_lease(tmp_path, "task-slow", clock=lambda: now[0],
                        stale_after_seconds=60.0)
    holder.acquire()
    for _ in range(5):
        now[0] += 30.0
        holder.heartbeat()
    challenger = make_lease(tmp_path, "task-fast", clock=lambda: now[0],
                            stale_after_seconds=60.0)
    assert challenger.is_reclaimable() is False


def test_heartbeat_raises_once_the_lease_has_been_taken_over(tmp_path):
    now = [1000.0]
    holder = make_lease(tmp_path, "task-slow", clock=lambda: now[0],
                        stale_after_seconds=10.0)
    holder.acquire()
    now[0] += 100.0
    challenger = make_lease(tmp_path, "task-fast", clock=lambda: now[0],
                            stale_after_seconds=10.0)
    assert challenger.try_acquire() is True
    with pytest.raises(LeaseLost):
        holder.heartbeat()


def test_an_unparseable_record_is_not_reclaimable(tmp_path):
    """A corrupted slot is for an operator to look at, not to seize."""
    lease = make_lease(tmp_path, "task-a")
    lease.root.mkdir(parents=True, exist_ok=True)
    lease.path.write_text("{ this is not json", encoding="utf-8")
    assert lease.is_reclaimable() is False
    assert lease.try_acquire() is False


def test_reclaim_looks_only_at_the_recorded_pid_not_at_process_names(tmp_path):
    """The identity of a holder is the number it recorded, full stop.

    A liveness probe that is never consulted with anything but the
    recorded pid cannot repeat the failure where a launch marker held a
    dead pid and each launch swept its live siblings.
    """
    seen: list[int] = []
    recorded_pid = _dead_pid()
    holder = make_lease(tmp_path, "task-dead", pid=recorded_pid)
    holder.acquire()

    def probe(pid: int) -> bool:
        seen.append(pid)
        return False

    challenger = make_lease(tmp_path, "task-live", liveness=probe)
    assert challenger.is_reclaimable() is True
    assert seen == [recorded_pid], seen


def test_pid_alive_is_fail_closed_for_nonsense_input():
    assert pid_alive(0) is True
    assert pid_alive(-1) is True
    assert pid_alive("nope") is True  # type: ignore[arg-type]


def test_pid_alive_says_this_process_is_alive():
    import os
    assert pid_alive(os.getpid()) is True


# ---------------------------------------------------------------------
# NullLease
# ---------------------------------------------------------------------


def test_null_lease_guards_nothing_but_keeps_the_shape(tmp_path):
    lease = NullLease("task-a")
    assert lease.acquire() is lease
    assert lease.held is True
    lease.heartbeat()
    lease.release()
    assert lease.held is False
    assert not (tmp_path / "_gpu").exists()
