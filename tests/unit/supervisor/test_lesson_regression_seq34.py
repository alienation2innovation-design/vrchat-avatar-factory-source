"""Lesson seq 34 (event dbe7ba2d-368a-5439-9c51-4100b122426a), negative.

Failure mode: on host memory pressure the Lead stopped the wrist mission
and asked Gary to say "run it", where the rule is release, re-measure
against a declared floor, back off with a bound and retry automatically.

Before this lane neither cited file carried any of that: `capacity.py`
only measured, and `verdict.py` only named RESOURCE_BLOCKED. The policy
is now `capacity.back_off_until_admitted`, and a RESOURCE_BLOCKED verdict
says BACK_OFF_AND_REMEASURE. Nothing here reads the real machine.
"""
from __future__ import annotations

import pytest

from factory.supervisor import verdict as V
from tools.af import capacity as CAP
from tools.af import frontier as F

FLOOR = F.MEMORY_FLOOR_GIB     # the declared floor the frontier admits against


def _readings(*values):
    it = iter(values)
    return lambda: next(it)


def test_pressure_then_recovery_is_admitted_without_asking_anyone():
    """THE 2026-09-25 SHAPE. The first reading is under the floor, which is
    where the Lead stopped. The policy releases, re-measures and proceeds."""
    released, slept = [], []
    out = CAP.back_off_until_admitted(
        floor_gib=FLOOR, need_gib=1.0,
        measure=_readings(FLOOR - 1.8, FLOOR + 0.2, FLOOR + 2.5),
        release=lambda: released.append(True), sleep=slept.append,
        base_delay_s=10.0, max_delay_s=60.0)
    assert out["outcome"] == CAP.ADMITTED
    assert out["attempts"] == 3
    assert released == [True], "owned resources are released once, first"
    assert slept == [10.0, 20.0]
    assert out["interrupts_gary"] is False and out["stops_mission"] is False


def test_exhausting_the_bound_is_a_status_not_a_stop_and_not_a_question():
    slept = []
    out = CAP.back_off_until_admitted(
        floor_gib=FLOOR, measure=lambda: FLOOR - 1.0, max_attempts=5,
        base_delay_s=100.0, max_delay_s=300.0, sleep=slept.append)
    assert out["outcome"] == CAP.RESOURCE_BLOCKED
    assert slept == [100.0, 200.0, 300.0, 300.0], "the delay is bounded"
    assert out["interrupts_gary"] is False
    assert out["stops_mission"] is False


def test_an_unmeasured_reading_admits_nothing():
    """Not knowing how much is free is not the same as plenty."""
    out = CAP.back_off_until_admitted(
        floor_gib=FLOOR, measure=lambda: None, max_attempts=3,
        sleep=lambda s: None)
    assert out["outcome"] == CAP.RESOURCE_BLOCKED
    assert all(r["spare_over_floor_gib"] is None for r in out["readings"])


def test_exactly_at_the_floor_is_not_capacity():
    out = CAP.back_off_until_admitted(
        floor_gib=FLOOR, measure=lambda: FLOOR, max_attempts=1)
    assert out["outcome"] == CAP.RESOURCE_BLOCKED


@pytest.mark.parametrize("kwargs", [
    {"floor_gib": None}, {"floor_gib": float("nan")},
    {"floor_gib": 6.0, "max_delay_s": float("inf")},
    {"floor_gib": 6.0, "max_delay_s": CAP.MAX_BACKOFF_DELAY_S + 1},
    {"floor_gib": 6.0, "max_attempts": 0},
    {"floor_gib": 6.0, "max_attempts": CAP.MAX_BACKOFF_ATTEMPTS + 1},
])
def test_an_undeclared_floor_or_an_unbounded_back_off_is_refused(kwargs):
    with pytest.raises(ValueError):
        CAP.back_off_until_admitted(measure=lambda: 99.0, sleep=lambda s: None,
                                    **kwargs)


def test_the_resource_blocked_verdict_says_back_off_and_never_interrupts():
    """The board the Lead stood in front of: work READY, withheld on RAM."""
    board = {"milestone": "AF-TEST", "startable_now": [], "running": [],
             "refillable": [],
             "withheld": [{"task_id": "wrist-clay", "reason": "MEMORY_BLOCKED"}]}
    row = V.decide(board)
    assert row["verdict"] == V.RESOURCE_BLOCKED
    assert row["next_action"] == V.BACK_OFF_AND_REMEASURE
    assert row["stops_mission"] is False
    assert row["interrupts_gary"] is False
    assert V.may_interrupt_gary(row) is False


def test_positive_control_a_real_human_boundary_still_reaches_gary():
    """The back-off is for resources only; a human boundary is not one."""
    board = {"milestone": "AF-TEST", "startable_now": [], "running": [],
             "refillable": [],
             "withheld": [{"task_id": "wrist-clay", "reason": "MEMORY_BLOCKED"},
                          {"task_id": "visual", "reason": "HUMAN_BOUNDARY"}]}
    row = V.decide(board)
    assert row["verdict"] == V.NEEDS_GARY
    assert "next_action" not in row
