"""The provider circuit, proved against the incident that motivated it.

Every test injects a seeded `Random` and a fake clock, so nothing here sleeps
and nothing depends on wall time. That is the discipline `TransportConfig`
already set in this repo: all injectable, none guessed.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

TOOLS_AF = Path(__file__).resolve().parents[3] / "tools" / "af"
if str(TOOLS_AF) not in sys.path:
    sys.path.insert(0, str(TOOLS_AF))

from providerhealth import (  # noqa: E402
    BACKOFF_BASE_SECONDS, BACKOFF_CAP_SECONDS, FLOOR_SECONDS,
    RECOVERY_LADDER, CircuitState, Classification, ProviderHealth, classify,
)
from workertelemetry import WorkerTelemetry  # noqa: E402

ANTHROPIC = "anthropic"
CURSOR = "cursor"


class FakeClock:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def health(seed: int = 7) -> tuple[ProviderHealth, FakeClock]:
    clock = FakeClock()
    return ProviderHealth(rng=random.Random(seed), clock=clock), clock


# --- classification: a provider having a bad day is not a broken lane -----

@pytest.mark.parametrize("status,expected", [
    (529, Classification.PROVIDER_OVERLOADED),
    (429, Classification.RATE_LIMITED),
    (500, Classification.PROVIDER_INTERNAL_ERROR),
    (503, Classification.PROVIDER_INTERNAL_ERROR),
])
def test_provider_statuses_are_provider_faults(status, expected):
    t = WorkerTelemetry(provider_status=status, record_found=True)
    got = classify(t, exit_code=1)
    assert got is expected
    assert got.is_provider, "a provider status must never read as a lane fault"


def test_529_is_never_recorded_as_a_worker_defect():
    """The headline rule: 529 is `overloaded_error`, not a failed result."""
    t = WorkerTelemetry(provider_status=529, num_turns=1, record_found=True)
    assert classify(t, exit_code=1) is not Classification.WORKER_DEFECT


def test_cursor_unavailable_is_a_provider_fault_without_a_status():
    t = WorkerTelemetry(cursor_unavailable=True, internal_retries=3)
    got = classify(t, exit_code=1)
    assert got is Classification.CURSOR_UNAVAILABLE
    assert got.is_provider


def test_a_real_lane_fault_is_still_a_worker_defect():
    """The circuit must not absorb genuine defects, or a bad brief throttles
    a healthy backend."""
    t = WorkerTelemetry(provider_status=None, num_turns=12, record_found=True,
                        is_error=True)
    assert classify(t, exit_code=1) is Classification.WORKER_DEFECT


def test_no_verdict_written_is_local_not_provider():
    t = WorkerTelemetry(record_found=False)
    assert classify(t, exit_code=1) is Classification.LOCAL_TOOL_FAILURE


# --- scenario 1: a single 529 ---------------------------------------------

def test_single_529_degrades_and_blocks_new_launches():
    ph, _ = health()
    ok, _ = ph.may_launch(ANTHROPIC)
    assert ok
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    assert ph.backends[ANTHROPIC].state is CircuitState.DEGRADED
    ok, reason = ph.may_launch(ANTHROPIC)
    assert not ok
    assert "BACKEND_UNAVAILABLE" in reason


# --- scenario 2: repeated 529 opens the circuit ---------------------------

def test_repeated_529_in_window_opens_the_circuit():
    ph, clock = health()
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    clock.advance(20)
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    assert ph.backends[ANTHROPIC].state is CircuitState.OPEN
    ok, reason = ph.may_launch(ANTHROPIC)
    assert not ok and "BACKEND_UNAVAILABLE" in reason


def test_failures_far_apart_do_not_accumulate():
    """Two unrelated blips a day apart are not an outage."""
    ph, clock = health()
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    clock.advance(60 * 60 * 24)
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    assert ph.backends[ANTHROPIC].consecutive_failures == 1
    assert ph.backends[ANTHROPIC].state is CircuitState.DEGRADED


# --- scenario 3: a 500 -> 529 burst is ONE trajectory ---------------------

def test_500_then_529_burst_is_one_controller_decision():
    ph, clock = health()
    ph.record(ANTHROPIC, Classification.PROVIDER_INTERNAL_ERROR)
    clock.advance(5)
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    h = ph.backends[ANTHROPIC]
    assert h.state is CircuitState.OPEN
    assert h.last_classification == "PROVIDER_OVERLOADED"


# --- scenario 4: circuits are per backend --------------------------------

def test_cursor_outage_does_not_close_anthropic():
    ph, _ = health()
    ph.record(CURSOR, Classification.CURSOR_UNAVAILABLE)
    ph.record(CURSOR, Classification.CURSOR_UNAVAILABLE)
    assert ph.backends[CURSOR].state is CircuitState.OPEN
    ok, _ = ph.may_launch(ANTHROPIC)
    assert ok, "one backend's outage must not stop the other"


# --- scenario 8: NO RETRY STORM ------------------------------------------

def test_n_lanes_in_one_outage_produce_one_trajectory():
    """Four lanes died in one window today. That is ONE event."""
    ph, clock = health()
    for task in ("z-hand-anatomy", "z-hand-history", "z-reference", "z-deform"):
        ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED, task_id=task)
        clock.advance(2)
    h = ph.backends[ANTHROPIC]
    assert h.state is CircuitState.OPEN
    # Every one of them is refused by the SAME hold, not four separate retries.
    for _ in range(4):
        ok, reason = ph.may_launch(ANTHROPIC)
        assert not ok and "BACKEND_UNAVAILABLE" in reason


# --- scenario 9: NO ZERO-SECOND RETRY ------------------------------------

@pytest.mark.parametrize("seed", range(40))
def test_overload_never_schedules_a_zero_second_retry(seed):
    """Full jitter draws from uniform(0, ceiling) and CAN return ~0.

    For a 529 that would mean relaunching microseconds after being told the
    service is saturated. The floor removes exactly that tail while keeping the
    jitter that stops N clients waking together.
    """
    ph, clock = health(seed)
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    hold = ph.backends[ANTHROPIC].hold_until_utc
    assert hold is not None
    assert hold - clock() >= FLOOR_SECONDS["PROVIDER_OVERLOADED"]


def test_retry_after_from_the_provider_wins():
    """A stated wait is better evidence than any local guess."""
    ph, clock = health()
    ph.record(ANTHROPIC, Classification.RATE_LIMITED, retry_after=1234.0)
    assert ph.backends[ANTHROPIC].hold_until_utc == pytest.approx(
        clock() + 1234.0)


# --- scenario 7: staggered recovery, never a synchronised wake ------------

def test_backoff_is_jittered_so_lanes_do_not_wake_together():
    holds = set()
    for seed in range(12):
        ph, clock = health(seed)
        ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
        holds.add(round(ph.backends[ANTHROPIC].hold_until_utc - clock(), 6))
    assert len(holds) > 1, "identical delays re-collide on every wave"


def test_backoff_grows_and_is_capped():
    ph, clock = health()
    for _ in range(8):
        ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
        delay = ph.backends[ANTHROPIC].hold_until_utc - clock()
        assert delay <= BACKOFF_CAP_SECONDS
        clock.advance(1)
    assert ph.backends[ANTHROPIC].attempt >= 8
    assert BACKOFF_BASE_SECONDS > 0


# --- scenario 6: recovery is ONE canary, then a ramp ---------------------

def test_hold_must_elapse_before_a_canary_is_allowed():
    ph, clock = health()
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    assert ph.begin_canary(ANTHROPIC) is False, "no talking yourself into it"
    clock.advance(BACKOFF_CAP_SECONDS + 1)
    assert ph.begin_canary(ANTHROPIC) is True
    assert ph.backends[ANTHROPIC].state is CircuitState.RECOVERING


def test_recovery_allows_exactly_one_worker_then_ramps():
    ph, clock = health()
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    clock.advance(BACKOFF_CAP_SECONDS + 1)
    ph.begin_canary(ANTHROPIC)

    assert ph.concurrency_cap(ANTHROPIC) == RECOVERY_LADDER[0] == 1
    ok, _ = ph.may_launch(ANTHROPIC, in_flight=0)
    assert ok, "the canary itself must be allowed"
    ok, reason = ph.may_launch(ANTHROPIC, in_flight=1)
    assert not ok and "RECOVERING" in reason, "only ONE canary"

    ph.record(ANTHROPIC, Classification.SUCCESS)
    assert ph.concurrency_cap(ANTHROPIC) == RECOVERY_LADDER[1]

    ph.record(ANTHROPIC, Classification.SUCCESS)
    assert ph.backends[ANTHROPIC].state is CircuitState.HEALTHY
    assert ph.concurrency_cap(ANTHROPIC) is None


def test_a_new_529_during_recovery_steps_back_down():
    """Hysteresis: the ramp must not oscillate against a straining service."""
    ph, clock = health()
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    clock.advance(BACKOFF_CAP_SECONDS + 1)
    ph.begin_canary(ANTHROPIC)
    ph.record(ANTHROPIC, Classification.SUCCESS)
    assert ph.backends[ANTHROPIC].state is CircuitState.RECOVERING

    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    h = ph.backends[ANTHROPIC]
    assert h.state in (CircuitState.DEGRADED, CircuitState.OPEN)
    assert h.allowed_concurrency == 0
    ok, _ = ph.may_launch(ANTHROPIC)
    assert not ok


# --- a lane defect must not throttle a healthy backend -------------------

def test_worker_defect_does_not_move_the_circuit():
    ph, _ = health()
    ph.record(ANTHROPIC, Classification.WORKER_DEFECT, task_id="bad-brief")
    assert ph.backends[ANTHROPIC].state is CircuitState.HEALTHY
    ok, _ = ph.may_launch(ANTHROPIC)
    assert ok, "one bad brief must not look like an outage"


# --- persistence: the state outlives the Lead ---------------------------

def test_state_round_trips_through_disk(tmp_path):
    ph, clock = health()
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    p = ph.save(tmp_path / "provider-health.json")

    restored = ProviderHealth.load(p, rng=random.Random(1), clock=clock)
    assert restored.backends[ANTHROPIC].state is CircuitState.OPEN
    ok, reason = restored.may_launch(ANTHROPIC)
    assert not ok and "BACKEND_UNAVAILABLE" in reason


def test_missing_state_file_is_not_an_error(tmp_path):
    ph = ProviderHealth.load(tmp_path / "nope.json")
    ok, _ = ph.may_launch(ANTHROPIC)
    assert ok, "a first run has no history and is not degraded"


# --- the reason is always one of the fleet's four -----------------------

def test_every_refusal_names_a_known_idle_reason():
    ph, _ = health()
    ph.record(ANTHROPIC, Classification.PROVIDER_OVERLOADED)
    _, reason = ph.may_launch(ANTHROPIC)
    assert reason.startswith(("NO_SAFE_WORK", "RESOURCE_BLOCKED",
                              "BACKEND_UNAVAILABLE", "HUMAN_BOUNDARY"))
