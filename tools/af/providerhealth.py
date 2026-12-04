"""One controller owns retry timing. Workers never retry themselves.

WHY THIS EXISTS. During an Anthropic partial outage, five lanes died on
`500`/`529`/Cursor-`[unavailable]` and each was relaunched independently, by
hand, inside the same outage window. Nothing was lost — every worktree stayed
clean and every broker state stayed `prepared` — but a provider's bad day was
made to look like the Factory's bad day.

The defect was not the retries. It was that **retry timing had no owner**, so N
lanes produced N decisions about one event. This module is that owner.

WHAT IT REFUSES TO CONFUSE
--------------------------
`PROVIDER_OVERLOADED` is not a worker failure and is never recorded as a failed
engineering result. A lane that dies on `529` at turn 1 did no work and has no
defect; treating it as broken teaches the fleet the wrong lesson and hides the
real signal.

Equally: **an endpoint answering `401` or `200`, or a successful ping, is not
model-capacity health.** That inference was made during this incident and it was
wrong — the front door was up while inference was in partial outage. Provider
error telemetry is the primary evidence here; a status page is supplemental and
correctness never depends on reaching one.

CIRCUITS ARE PER BACKEND
------------------------
Anthropic being open must not stop Cursor work. Backend selection already lives
on a wave's `launcher`, so failover costs no task state — proven when `z-parity`
moved to Cursor on the same task id and worktree.

WHAT IT WILL NOT DO
-------------------
It never touches Gary's interactive Claude Desktop session. Local `claude.exe`
count is recorded as *telemetry* — so our fan-out can be told apart from his own
usage — and closing Desktop is never the remedy for a server-side 529.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from factory.backoff import delay_with_floor

__all__ = ["Classification", "CircuitState", "BackendHealth", "ProviderHealth",
           "classify", "local_claude_process_count"]

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_PATH = REPO_ROOT / "builds" / "_agents" / "_fleet" / "provider-health.json"

#: Anthropic's own definition: 529 is `overloaded_error`, the API temporarily
#: overloaded. A per-account limit would be 429. The distinction decides
#: whether backing off helps (it does) or whether we are the problem (429).
OVERLOADED = 529
RATE_LIMIT = 429

#: Backoff shape. The floor is the point of `delay_with_floor`: full jitter can
#: draw near zero, and relaunching a worker microseconds after being told the
#: service is saturated adds load to the thing that is failing.
BACKOFF_BASE_SECONDS = 15.0
BACKOFF_CAP_SECONDS = 300.0
FLOOR_SECONDS = {
    "PROVIDER_OVERLOADED": 15.0,
    "RATE_LIMITED": 30.0,
    "PROVIDER_INTERNAL_ERROR": 15.0,
    "CURSOR_UNAVAILABLE": 15.0,
    "NETWORK_FAILURE": 5.0,
}
#: A worker defect is not a provider event; there is nothing to wait for.
NO_BACKOFF = 0.0

#: Consecutive provider errors within this window open the circuit.
DEGRADED_TO_OPEN_THRESHOLD = 2
FAILURE_WINDOW_SECONDS = 600.0

#: Hysteresis. Recovery is a ramp, not a restoration, so one lucky probe does
#: not put the full fan-out straight back onto a service still under strain.
RECOVERY_LADDER = (1, 2, 4)


class Classification(str, Enum):
    RATE_LIMITED = "RATE_LIMITED"
    PROVIDER_INTERNAL_ERROR = "PROVIDER_INTERNAL_ERROR"
    PROVIDER_OVERLOADED = "PROVIDER_OVERLOADED"
    CURSOR_UNAVAILABLE = "CURSOR_UNAVAILABLE"
    NETWORK_FAILURE = "NETWORK_FAILURE"
    WORKER_DEFECT = "WORKER_DEFECT"
    LOCAL_TOOL_FAILURE = "LOCAL_TOOL_FAILURE"
    SUCCESS = "SUCCESS"

    @property
    def is_provider(self) -> bool:
        """True when the fault is the provider's, not the lane's."""
        return self in (Classification.RATE_LIMITED,
                        Classification.PROVIDER_INTERNAL_ERROR,
                        Classification.PROVIDER_OVERLOADED,
                        Classification.CURSOR_UNAVAILABLE,
                        Classification.NETWORK_FAILURE)


class CircuitState(str, Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"      # no NEW launches; running lanes left alone
    OPEN = "OPEN"              # BACKEND_UNAVAILABLE
    RECOVERING = "RECOVERING"  # exactly one canary in flight


def classify(telemetry: Any, *, exit_code: int | None = None
             ) -> Classification:
    """Decide what one dead worker means. The whole table, once.

    `telemetry` is a `workertelemetry.WorkerTelemetry`. Kept structurally typed
    so a caller can pass a stub in a test without importing the dataclass.
    """
    status = getattr(telemetry, "provider_status", None)
    if status == OVERLOADED:
        return Classification.PROVIDER_OVERLOADED
    if status == RATE_LIMIT:
        return Classification.RATE_LIMITED
    if isinstance(status, int) and 500 <= status < 600:
        return Classification.PROVIDER_INTERNAL_ERROR
    if getattr(telemetry, "cursor_unavailable", False):
        return Classification.CURSOR_UNAVAILABLE
    if exit_code == 0:
        return Classification.SUCCESS
    if not getattr(telemetry, "record_found", False):
        # The worker never wrote a verdict. That is not a provider signal and
        # must not be counted as one: it is a local/process outcome.
        return Classification.LOCAL_TOOL_FAILURE
    return Classification.WORKER_DEFECT


def local_claude_process_count() -> int | None:
    """How many `claude.exe` processes exist locally — TELEMETRY ONLY.

    Recorded so our fan-out can be distinguished from Gary's own interactive
    Claude Desktop usage. It is never a reason to kill anything, and Desktop is
    never the remedy for a server-side overload.
    """
    if os.name != "nt":
        return None
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq claude.exe",
                              "/NH", "/FO", "CSV"], capture_output=True,
                             text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return sum(1 for line in out.splitlines() if line.strip().startswith('"'))


@dataclass
class BackendHealth:
    """One backend's circuit. Serialisable, because it must outlive the Lead."""

    backend: str
    state: CircuitState = CircuitState.HEALTHY
    consecutive_failures: int = 0
    attempt: int = 0
    last_failure_utc: float | None = None
    last_classification: str | None = None
    #: Wall-clock time before which no launch may happen on this backend.
    hold_until_utc: float | None = None
    allowed_concurrency: int = 0     # 0 = normal (no ramp in force)
    recovery_rung: int = -1
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["state"] = self.state.value
        d["history"] = self.history[-40:]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BackendHealth":
        d = dict(d)
        d["state"] = CircuitState(d.get("state", "HEALTHY"))
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in d.items() if k in known})


class ProviderHealth:
    """The controller. Ask it before launching; tell it every outcome."""

    def __init__(self, backends: dict[str, BackendHealth] | None = None, *,
                 rng: random.Random | None = None,
                 clock=time.time) -> None:
        self.backends: dict[str, BackendHealth] = backends or {}
        # Injected, so tests are deterministic — the discipline TransportConfig
        # already sets: all injectable, none guessed.
        self.rng = rng or random.Random()
        self.clock = clock

    def _get(self, backend: str) -> BackendHealth:
        return self.backends.setdefault(backend, BackendHealth(backend))

    # -- the question the scheduler asks -----------------------------------

    def may_launch(self, backend: str, *, in_flight: int = 0
                   ) -> tuple[bool, str | None]:
        """May a NEW worker start on this backend right now?

        Returns `(allowed, reason)`. The reason is one of the fleet's four idle
        reasons so an idle slot is never unexplained.
        """
        h = self._get(backend)
        now = self.clock()

        if h.hold_until_utc and now < h.hold_until_utc:
            wait = int(h.hold_until_utc - now)
            return False, (f"BACKEND_UNAVAILABLE: {backend} "
                           f"{h.last_classification or 'provider error'}; "
                           f"holding {wait}s")
        if h.state is CircuitState.OPEN:
            return False, f"BACKEND_UNAVAILABLE: {backend} circuit OPEN"
        if h.state is CircuitState.DEGRADED:
            return False, (f"BACKEND_UNAVAILABLE: {backend} DEGRADED; "
                           "no new launches until a canary succeeds")
        if h.state is CircuitState.RECOVERING:
            # Exactly ONE canary, then a ramp. Never straight back to full.
            if in_flight >= max(1, h.allowed_concurrency):
                return False, (f"BACKEND_UNAVAILABLE: {backend} RECOVERING; "
                               f"{in_flight} in flight of "
                               f"{max(1, h.allowed_concurrency)} allowed")
        return True, None

    def concurrency_cap(self, backend: str) -> int | None:
        """The ramp's current ceiling, or None when unconstrained."""
        h = self._get(backend)
        if h.state is CircuitState.RECOVERING:
            return max(1, h.allowed_concurrency)
        return None

    # -- the thing the scheduler reports back ------------------------------

    def record(self, backend: str, classification: Classification, *,
               task_id: str | None = None,
               retry_after: float | None = None) -> dict[str, Any]:
        """Fold one outcome into the circuit and return what changed.

        Called once per finished worker. Because only this method advances the
        circuit, N lanes failing inside one outage produce ONE trajectory
        rather than N independent retry decisions.
        """
        h = self._get(backend)
        now = self.clock()
        before = h.state

        if classification is Classification.SUCCESS:
            self._record_success(h)
        elif classification.is_provider:
            self._record_provider_failure(h, classification, now, retry_after)
        else:
            # A worker defect or a local tool failure says nothing about the
            # provider. The circuit must not move, or one bad brief would
            # throttle a healthy backend.
            h.last_classification = classification.value

        event = {"utc": now, "backend": backend, "task_id": task_id,
                 "classification": classification.value,
                 "state_before": before.value, "state_after": h.state.value,
                 "hold_until_utc": h.hold_until_utc,
                 "local_claude_processes": local_claude_process_count()}
        h.history.append(event)
        return event

    def _record_success(self, h: BackendHealth) -> None:
        h.consecutive_failures = 0
        h.attempt = 0
        h.hold_until_utc = None
        if h.state in (CircuitState.RECOVERING, CircuitState.DEGRADED,
                       CircuitState.OPEN):
            # Climb the ladder one rung per success. Sustained success — the top
            # rung — is what restores normal scheduling.
            h.recovery_rung += 1
            if h.recovery_rung >= len(RECOVERY_LADDER) - 1:
                h.state = CircuitState.HEALTHY
                h.allowed_concurrency = 0
                h.recovery_rung = -1
            else:
                h.state = CircuitState.RECOVERING
                h.allowed_concurrency = RECOVERY_LADDER[h.recovery_rung]
        h.last_classification = Classification.SUCCESS.value

    def _record_provider_failure(self, h: BackendHealth,
                                 classification: Classification,
                                 now: float,
                                 retry_after: float | None) -> None:
        within_window = (h.last_failure_utc is not None
                         and now - h.last_failure_utc <= FAILURE_WINDOW_SECONDS)
        h.consecutive_failures = (h.consecutive_failures + 1
                                  if within_window else 1)
        h.last_failure_utc = now
        h.last_classification = classification.value
        # Any provider failure during recovery drops back down, which is what
        # stops the ramp oscillating against a service still under strain.
        h.recovery_rung = -1
        h.allowed_concurrency = 0

        h.state = (CircuitState.OPEN
                   if h.consecutive_failures >= DEGRADED_TO_OPEN_THRESHOLD
                   else CircuitState.DEGRADED)

        delay = delay_with_floor(
            h.attempt, base=BACKOFF_BASE_SECONDS, cap=BACKOFF_CAP_SECONDS,
            floor=FLOOR_SECONDS.get(classification.value, FLOOR_SECONDS[
                "PROVIDER_OVERLOADED"]),
            rng=self.rng, retry_after=retry_after)
        h.attempt += 1
        h.hold_until_utc = now + delay

    def begin_canary(self, backend: str) -> bool:
        """Move a held backend into RECOVERING for exactly one probe.

        Returns False while the hold is still in force — the caller must not
        talk itself into an early probe.
        """
        h = self._get(backend)
        now = self.clock()
        if h.hold_until_utc and now < h.hold_until_utc:
            return False
        if h.state in (CircuitState.DEGRADED, CircuitState.OPEN):
            h.state = CircuitState.RECOVERING
            # Rung 0 IS the canary. Leaving the rung at -1 made the first
            # success re-award rung 0, so the ramp stalled at one worker
            # forever instead of climbing.
            h.recovery_rung = 0
            h.allowed_concurrency = RECOVERY_LADDER[0]
            h.hold_until_utc = None
            return True
        return h.state is CircuitState.RECOVERING

    # -- persistence -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "af-provider-health/1",
                "written_utc": self.clock(),
                "backends": {k: v.to_dict()
                             for k, v in self.backends.items()}}

    def save(self, path: Path = STATE_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n",
                        encoding="utf-8", newline="\n")
        return path

    @classmethod
    def load(cls, path: Path = STATE_PATH, *,
             rng: random.Random | None = None,
             clock=time.time) -> "ProviderHealth":
        try:
            doc = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls(rng=rng, clock=clock)
        backends = {k: BackendHealth.from_dict(v)
                    for k, v in (doc.get("backends") or {}).items()}
        return cls(backends, rng=rng, clock=clock)
