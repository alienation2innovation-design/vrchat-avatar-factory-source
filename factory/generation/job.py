"""The generation job state machine.

```
CREATED -> QUEUED -> RUNNING -> SUCCEEDED | FAILED | REFUSED
```

Asynchronous, always. :meth:`JobRunner.submit` returns immediately with
a job whose id can be polled; **no caller ever blocks inside a
generation call**. Polling uses exponential backoff, progress is
reported as it arrives, and the wall-clock ceiling comes from the
request's ``Budget``.

Two invariants this module exists to hold:

**REFUSED is not FAILED.** A provider that will not run — the budget
cannot be honoured, the licence is not cleared, an excluded reference
was detected — ends ``REFUSED`` with every reason at once. That is a
decision, and a wave that treats it as a crash will "fix" it by
retrying. :class:`GenerationRefusal` is not a subclass of
:class:`GenerationError` precisely so this cannot be lost by an
over-broad ``except``.

**The lease is released on every exit path, including the exceptional
ones.** A ``finally`` that does not run is how a wave deadlocks at 3am
with a 12 GB card held by a process that died an hour ago. The release
here is unconditional, and the lease's own stale-reclaim is the second
line of defence, not the first.
"""

from __future__ import annotations

import itertools
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping

from factory.generation.contracts import (
    GenerationError,
    GenerationRefusal,
    GenerationRequest,
    GenerationResult,
    GenerationTimeout,
    RefusalCode,
    RefusalRecord,
    utc_now,
)
from factory.generation.lease import GpuLease, NullLease
from factory.generation.provider import GenerationProvider, ProviderContext

__all__ = [
    "JobState",
    "IllegalTransition",
    "GenerationJob",
    "JobRunner",
    "submit",
    "poll",
    "collect",
]


class JobState(str, Enum):
    CREATED = "CREATED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    REFUSED = "REFUSED"

    @property
    def terminal(self) -> bool:
        return self in _TERMINAL


_TERMINAL = frozenset({JobState.SUCCEEDED, JobState.FAILED, JobState.REFUSED})

#: The only legal moves. Everything else raises; there is no "well, it
#: is nearly the same state" edge, because a job that can skip RUNNING
#: can report a candidate nothing ever produced.
ALLOWED_TRANSITIONS: Mapping[JobState, frozenset[JobState]] = {
    JobState.CREATED: frozenset({JobState.QUEUED, JobState.REFUSED,
                                 JobState.FAILED}),
    JobState.QUEUED: frozenset({JobState.RUNNING, JobState.REFUSED,
                                JobState.FAILED}),
    JobState.RUNNING: frozenset({JobState.SUCCEEDED, JobState.FAILED,
                                 JobState.REFUSED}),
    JobState.SUCCEEDED: frozenset(),
    JobState.FAILED: frozenset(),
    JobState.REFUSED: frozenset(),
}


class IllegalTransition(GenerationError):
    """A state move that the machine does not allow."""


_JOB_COUNTER = itertools.count(1)


@dataclass
class ProgressEvent:
    at_utc: str
    fraction: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"at_utc": self.at_utc, "fraction": self.fraction,
                "message": self.message}


@dataclass
class GenerationJob:
    """One submitted generation, and everything observed about it.

    Mutated only through :meth:`transition` and the runner's worker
    thread; readers take a snapshot with :meth:`to_dict`.
    """

    job_id: str
    request: GenerationRequest
    provider_name: str
    state: JobState = JobState.CREATED
    fraction: float = 0.0
    message: str = ""
    created_utc: str = field(default_factory=utc_now)
    started_utc: str | None = None
    ended_utc: str | None = None
    wall_seconds: float | None = None
    result: GenerationResult | None = None
    refusal: RefusalRecord | None = None
    error: str | None = None
    error_type: str | None = None
    progress: list[ProgressEvent] = field(default_factory=list)
    lease_released: bool | None = None

    _lock: threading.RLock = field(default_factory=threading.RLock,
                                   repr=False, compare=False)

    # -- state machine -------------------------------------------------

    def transition(self, new_state: JobState) -> JobState:
        """Move to *new_state*, or raise :class:`IllegalTransition`."""
        if not isinstance(new_state, JobState):
            raise IllegalTransition(
                f"{new_state!r} is not a JobState")
        with self._lock:
            allowed = ALLOWED_TRANSITIONS[self.state]
            if new_state not in allowed:
                listed = (", ".join(sorted(s.value for s in allowed))
                          or "nothing - it is terminal")
                raise IllegalTransition(
                    f"job {self.job_id}: {self.state.value} -> "
                    f"{new_state.value} is not allowed; from "
                    f"{self.state.value} the only legal moves are {listed}")
            self.state = new_state
            return new_state

    def can_transition(self, new_state: JobState) -> bool:
        with self._lock:
            return new_state in ALLOWED_TRANSITIONS[self.state]

    @property
    def terminal(self) -> bool:
        return self.state.terminal

    # -- observation ---------------------------------------------------

    def note_progress(self, fraction: float, message: str) -> None:
        with self._lock:
            self.fraction = fraction
            self.message = message
            self.progress.append(ProgressEvent(utc_now(), fraction, message))

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "job_id": self.job_id,
                "provider": self.provider_name,
                "request_id": self.request.request_id,
                "state": self.state.value,
                "fraction": self.fraction,
                "message": self.message,
                "created_utc": self.created_utc,
                "started_utc": self.started_utc,
                "ended_utc": self.ended_utc,
                "wall_seconds": self.wall_seconds,
                "error": self.error,
                "error_type": self.error_type,
                "refusal": (self.refusal.to_dict() if self.refusal else None),
                "lease_released": self.lease_released,
                "candidates": [c.candidate_id
                               for c in (self.result.candidates
                                         if self.result else ())],
                "progress": [p.to_dict() for p in self.progress],
            }


class JobRunner:
    """Runs one provider's jobs, one worker thread each.

    The runner owns the lease, the deadline and the state machine so a
    provider does not have to — and so every provider gets the same
    released-on-every-path guarantee rather than its own version of it.
    """

    def __init__(self, provider: GenerationProvider, *,
                 out_root: Path | str,
                 lease: Any | None = None,
                 lease_root: Path | str | None = None,
                 task_id: str | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 lease_timeout: float | None = None) -> None:
        self.provider = provider
        self.out_root = Path(out_root)
        self.task_id = task_id or f"afgen-{provider.name}"
        self._clock = clock
        self.lease_timeout = lease_timeout
        if lease is not None:
            self.lease = lease
        elif provider.capabilities().requires_gpu:
            self.lease = GpuLease(self.task_id, root=lease_root,
                                  note=f"provider={provider.name}")
        else:
            self.lease = NullLease(self.task_id)
        self._jobs: dict[str, GenerationJob] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._done: dict[str, threading.Event] = {}
        self._lock = threading.RLock()

    # -- the async surface --------------------------------------------

    def submit(self, request: GenerationRequest) -> GenerationJob:
        """Queue a generation and return AT ONCE. Never blocks.

        Provider-level validation happens here, before a thread starts,
        so an unservable request refuses immediately with every reason
        rather than after occupying the card.
        """
        job = GenerationJob(
            job_id=f"job-{next(_JOB_COUNTER):04d}-{uuid.uuid4().hex[:8]}",
            request=request,
            provider_name=self.provider.name,
        )
        with self._lock:
            self._jobs[job.job_id] = job
            self._cancels[job.job_id] = threading.Event()
            self._done[job.job_id] = threading.Event()

        errors = self.provider.validate(request)
        if errors:
            job.transition(JobState.REFUSED)
            job.refusal = RefusalRecord(
                code=RefusalCode.CAPABILITY_UNSUPPORTED.value,
                reasons=tuple(errors), stage="validate")
            job.ended_utc = utc_now()
            job.result = GenerationResult(
                request_id=request.request_id, provider=self.provider.name,
                refusals=(job.refusal,))
            self._done[job.job_id].set()
            return job

        job.transition(JobState.QUEUED)
        thread = threading.Thread(
            target=self._run, args=(job,),
            name=f"afgen-{job.job_id}", daemon=True)
        with self._lock:
            self._threads[job.job_id] = thread
        thread.start()
        return job

    def poll(self, job: GenerationJob | str) -> GenerationJob:
        """A non-blocking snapshot of a job."""
        job_id = job if isinstance(job, str) else job.job_id
        with self._lock:
            found = self._jobs.get(job_id)
        if found is None:
            raise GenerationError(f"unknown job {job_id!r}")
        return found

    def wait(self, job: GenerationJob | str, *,
             timeout: float | None = None,
             initial_backoff: float = 0.005,
             max_backoff: float = 0.5,
             on_poll: Callable[[GenerationJob], None] | None = None
             ) -> GenerationJob:
        """Poll to a terminal state with exponential backoff.

        This is a convenience for callers that genuinely have nothing
        else to do. The job itself is already running; nothing about
        the provider blocks on this.
        """
        watched = self.poll(job)
        deadline = None if timeout is None else time.monotonic() + timeout
        backoff = initial_backoff
        done = self._done[watched.job_id]
        while not watched.terminal:
            remaining = (None if deadline is None
                         else deadline - time.monotonic())
            if remaining is not None and remaining <= 0:
                raise GenerationTimeout(
                    f"waited {timeout}s for job {watched.job_id}; it is "
                    f"{watched.state.value}")
            slice_ = backoff if remaining is None else min(backoff, remaining)
            done.wait(slice_)
            if on_poll is not None:
                on_poll(watched)
            backoff = min(backoff * 2.0, max_backoff)
        return watched

    def collect(self, job: GenerationJob | str) -> GenerationResult:
        """The result of a terminal job.

        SUCCEEDED and REFUSED both return a result — a refusal is
        evidence and is recorded, not thrown away. FAILED raises,
        because there is nothing honest to return.
        """
        watched = self.poll(job)
        if not watched.terminal:
            raise GenerationError(
                f"job {watched.job_id} is {watched.state.value}; collect() "
                f"is only meaningful once it is terminal")
        if watched.state is JobState.FAILED:
            raise GenerationError(
                f"job {watched.job_id} FAILED: {watched.error}")
        if watched.result is None:
            raise GenerationError(
                f"job {watched.job_id} is {watched.state.value} with no "
                f"result recorded")
        return watched.result

    def cancel(self, job: GenerationJob | str) -> None:
        """Ask a job to stop. Cooperative: the provider observes it at
        its next ``ctx.report()``/``ctx.check()``."""
        watched = self.poll(job)
        with self._lock:
            event = self._cancels.get(watched.job_id)
        if event is not None:
            event.set()

    # -- the worker ----------------------------------------------------

    def _run(self, job: GenerationJob) -> None:
        cancel = self._cancels[job.job_id]
        done = self._done[job.job_id]
        started = self._clock()
        deadline = started + float(job.request.budget.max_seconds)
        out_dir = self.out_root / job.request.request_id / job.job_id
        lease_taken = False
        # The wall-clock ceiling is delivered two ways: ctx.check() reads
        # the deadline directly, and this watchdog fires independently of
        # the clock the deadline was computed from. It sets its OWN flag
        # rather than the cancel flag, so whichever notices first, the
        # recorded cause is still a timeout — folding it into ordinary
        # cancellation made the error type flip between runs.
        #
        # Neither can kill a thread that never looks. An out-of-process
        # provider is responsible for killing its own child; that is a
        # real limit, stated in ProviderContext, not a solved problem.
        deadline_hit = threading.Event()
        watchdog = threading.Timer(
            max(0.0, float(job.request.budget.max_seconds)), deadline_hit.set)
        watchdog.daemon = True
        watchdog.start()
        try:
            try:
                self.lease.acquire(timeout=self.lease_timeout)
                lease_taken = True
            except Exception as exc:
                job.transition(JobState.REFUSED)
                job.refusal = RefusalRecord(
                    code=RefusalCode.RESOURCE_UNAVAILABLE.value,
                    reasons=(f"could not take the GPU lease: {exc}",),
                    stage="lease")
                job.result = GenerationResult(
                    request_id=job.request.request_id,
                    provider=self.provider.name, refusals=(job.refusal,))
                return

            job.transition(JobState.RUNNING)
            job.started_utc = utc_now()
            out_dir.mkdir(parents=True, exist_ok=True)
            ctx = ProviderContext(
                job_id=job.job_id, out_dir=out_dir, deadline=deadline,
                clock=self._clock,
                is_cancelled=cancel.is_set,
                is_expired=deadline_hit.is_set,
                on_progress=job.note_progress,
                lease=self.lease)
            result = self.provider.generate(job.request, ctx)
            if not isinstance(result, GenerationResult):
                raise GenerationError(
                    f"provider {self.provider.name!r} returned a "
                    f"{type(result).__name__}, not a GenerationResult")
            job.result = result
            job.transition(JobState.SUCCEEDED)

        except GenerationRefusal as refusal:
            # A refusal is a DECISION, not a crash. It gets its own
            # terminal state so nothing downstream retries it as if the
            # machine had hiccuped.
            job.refusal = refusal.as_record(stage="generate")
            job.result = GenerationResult(
                request_id=job.request.request_id,
                provider=self.provider.name, refusals=(job.refusal,))
            if job.can_transition(JobState.REFUSED):
                job.transition(JobState.REFUSED)
        except BaseException as exc:      # noqa: BLE001 - see below
            # Deliberately broad: a provider is arbitrary third-party
            # code and the ONE thing that must survive it is releasing
            # the lease and recording a terminal state. A job stuck in
            # RUNNING forever is worse than any traceback.
            job.error = f"{exc}"
            job.error_type = type(exc).__name__
            if job.can_transition(JobState.FAILED):
                job.transition(JobState.FAILED)
        finally:
            watchdog.cancel()
            job.wall_seconds = self._clock() - started
            job.ended_utc = utc_now()
            if lease_taken:
                # Unconditional. This is the line the whole module is
                # built around.
                try:
                    job.lease_released = bool(self.lease.release())
                except Exception:
                    job.lease_released = False
            else:
                job.lease_released = False
            if not job.terminal:
                # A path that reached here without a terminal state is a
                # bug in this module, not in the provider; record it as
                # FAILED rather than leaving a job that polls forever.
                job.error = job.error or "job ended without a terminal state"
                job.error_type = job.error_type or "IllegalTransition"
                job.state = JobState.FAILED
            done.set()


# ---------------------------------------------------------------------
# The plan's call shape, provided once for every provider
# ---------------------------------------------------------------------


def submit(provider: GenerationProvider, request: GenerationRequest, *,
           out_root: Path | str, **runner_kwargs: Any
           ) -> tuple[JobRunner, GenerationJob]:
    """Start a job and hand back the runner that owns it."""
    runner = JobRunner(provider, out_root=out_root, **runner_kwargs)
    return runner, runner.submit(request)


def poll(runner: JobRunner, job: GenerationJob | str) -> GenerationJob:
    return runner.poll(job)


def collect(runner: JobRunner, job: GenerationJob | str) -> GenerationResult:
    return runner.collect(job)
