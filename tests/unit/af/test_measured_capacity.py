"""Capacity is measured, and the board names what actually binds.

TWO THINGS WERE WRONG AND BOTH WERE INVISIBLE.

**The census counted PROCESSES.** On 2026-09-08 six lanes read as nine
workers -- three Claude at one process each, three Cursor at two -- and
the budget is expressed in workers. So a Cursor lane silently cost
double and the admission arithmetic halved the Cursor pool. Nobody
noticed, because nine of twelve still looks like room.

**Nothing consulted memory at all.** `host.capacity = 12` is a declared
number whose own `why` describes Claude workers being API-latency bound.
It says nothing about whether the machine can hold another process. The
system killed all three wave launchers and every worker with them at
83% load and 5.0 GiB free, and the board's answer at that moment would
still have been "twelve slots, launch them".

Measured on this machine at idle, NOTHING running: 23.78 of 31.2 GiB
already in use, 6.3 GiB free, 79% load. Memory binds a long way below
twelve.

Every test below runs on synthetic numbers rather than on the machine's
current load, so the guarantee holds on a quiet machine and a busy one.
"""
from __future__ import annotations

import pytest

from tools.af import frontier as F


# =====================================================================
# lanes, not processes
# =====================================================================

def test_a_cursor_lane_costs_one_slot_and_not_two(monkeypatch):
    """THE NEGATIVE FIXTURE. This is the exact census from 2026-09-08."""
    observed = [
        {"pid": 6760, "process": "claude.exe", "backend": "claude",
         "model": None, "task": "w1-approval-reader"},
        {"pid": 60424, "process": "claude.exe", "backend": "claude",
         "model": None, "task": "w1-instrument-guards"},
        {"pid": 41612, "process": "claude.exe", "backend": "claude",
         "model": None, "task": "w1-wrist-interface"},
        # three Cursor lanes, TWO node processes each
        {"pid": 62408, "process": "node.exe", "backend": "cursor",
         "model": "gpt-5.3-codex-high", "task": "w1-hand-landmark-contract"},
        {"pid": 57756, "process": "node.exe", "backend": "cursor",
         "model": None, "task": "w1-hand-landmark-contract"},
        {"pid": 27844, "process": "node.exe", "backend": "cursor",
         "model": "gpt-5.3-codex-high", "task": "w1-garment-item-contract"},
        {"pid": 16140, "process": "node.exe", "backend": "cursor",
         "model": None, "task": "w1-garment-item-contract"},
        {"pid": 49960, "process": "node.exe", "backend": "cursor",
         "model": "gpt-5.3-codex-high", "task": "w1-hand-pipeline-reconcile"},
        {"pid": 49628, "process": "node.exe", "backend": "cursor",
         "model": None, "task": "w1-hand-pipeline-reconcile"},
    ]
    monkeypatch.setattr(F, "live_workers_detail", lambda: observed)
    assert len(observed) == 9, "nine processes is what the census saw"
    assert F.live_lanes() == 6, "six lanes is what was actually running"


def test_a_process_with_no_lane_still_counts(monkeypatch):
    """An unattributed worker is still eating the machine.

    Dropping it would make the count optimistic in exactly the direction
    that hurts, so it counts as its own lane.
    """
    monkeypatch.setattr(F, "live_workers_detail", lambda: [
        {"pid": 1, "backend": "claude", "task": "a"},
        {"pid": 2, "backend": "cursor", "task": None},
    ])
    assert F.live_lanes() == 2


def test_an_unanswered_census_is_not_zero_lanes(monkeypatch):
    """None means the query did not answer. It never means "none"."""
    monkeypatch.setattr(F, "live_workers_detail", lambda: None)
    assert F.live_lanes() is None


# =====================================================================
# memory admits, or refuses and says why
# =====================================================================

def test_memory_below_the_floor_admits_nothing():
    count, why = F.memory_admits(free_gib=4.9)
    assert count == 0
    assert "floor" in why and "5.0 GiB" in why


def test_the_floor_sits_above_the_oom_that_actually_happened():
    """The OOM landed at 5.0 GiB free. A floor at or below that is not a
    floor, it is a description of the crash."""
    assert F.MEMORY_FLOOR_GIB > 5.0
    assert F.memory_admits(free_gib=5.0)[0] == 0


def test_headroom_above_the_floor_admits_in_proportion():
    assert F.memory_admits(free_gib=6.0)[0] == 0
    assert F.memory_admits(free_gib=7.5)[0] == 1
    assert F.memory_admits(free_gib=12.0)[0] == 6


def test_an_unanswered_memory_query_admits_nothing(monkeypatch):
    """NOT KNOWING IS NOT PLENTY.

    The failure direction has to be towards launching less. A board that
    treats an unanswered query as free capacity would recommend a
    fan-out into a machine it cannot see.
    """
    monkeypatch.setattr(F, "memory_headroom", lambda: None)
    count, why = F.memory_admits()
    assert count == 0
    assert "did not answer" in why


def test_memory_never_widens_the_declared_capacity():
    """It is a CEILING and this only ever lowers it.

    A machine with 200 GiB free does not earn more workers than the DAG
    declares; the resource class is still the authority on how many the
    factory wants running.
    """
    plenty, _ = F.memory_admits(free_gib=200.0)
    assert plenty > 12, "the raw arithmetic does allow more"
    # and the board takes the MINIMUM of the two, which is asserted where
    # it is applied rather than re-implemented here
    import inspect
    source = inspect.getsource(F.evaluate)
    assert "min(host_free, admits)" in source


# =====================================================================
# the board names what actually binds
# =====================================================================

def test_the_withheld_reason_names_memory_not_the_declared_capacity():
    """"0 host workers live, capacity 12" reads like a broken board.

    It sends the reader to the wrong lever: the fix is freeing memory,
    not raising a number in a contract.
    """
    import inspect
    source = inspect.getsource(F.evaluate)
    assert "MEMORY_BLOCKED" in source
    index_memory = source.index("MEMORY_BLOCKED")
    index_resource = source.index("host workers live, capacity")
    assert index_memory < index_resource, (
        "the memory branch must be tested first, or the misleading "
        "message wins whenever both are true")
