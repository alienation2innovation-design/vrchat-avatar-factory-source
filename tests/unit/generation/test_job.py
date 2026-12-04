"""The job state machine, the deadline, and the released-on-every-path
lease guarantee."""

from __future__ import annotations

import threading
import time

import pytest

from factory.generation.contracts import (
    GenerationError,
    GenerationMode,
    GenerationRefusal,
    GenerationResult,
    RefusalCode,
    Subject,
)
from factory.generation.job import (
    ALLOWED_TRANSITIONS,
    GenerationJob,
    IllegalTransition,
    JobRunner,
    JobState,
)
from factory.generation.lease import GpuLease
from factory.generation.provider import Capabilities, GenerationProvider

from .helpers import make_request


class CountingLease:
    """A lease-shaped spy. Records every acquire and release."""

    def __init__(self, *, fail_acquire: str | None = None) -> None:
        self.acquires = 0
        self.releases = 0
        self.heartbeats = 0
        self.fail_acquire = fail_acquire

    def acquire(self, **_):
        if self.fail_acquire:
            raise RuntimeError(self.fail_acquire)
        self.acquires += 1
        return self

    def heartbeat(self):
        self.heartbeats += 1

    def release(self):
        self.releases += 1
        return True

    @property
    def held(self):
        return self.acquires > self.releases


class ScriptedProvider(GenerationProvider):
    """A provider whose behaviour a test dictates outright."""

    name = "scripted"
    version = "scripted-0.1.0"
    model_ids = ("scripted-1",)

    def __init__(self, *, behaviour="succeed", requires_gpu=True,
                 extra_validation=()):
        self.behaviour = behaviour
        self._requires_gpu = requires_gpu
        self._extra_validation = list(extra_validation)
        self.entered = threading.Event()

    weights_digests = {}
    licence_key = "scripted"
    commercial_use_cleared = False
    usable_as_training_data = False

    def capabilities(self):
        return Capabilities(
            modes=(GenerationMode.MULTI_VIEW, GenerationMode.SINGLE_IMAGE),
            subjects=(Subject.HEAD, Subject.FULL_FIGURE),
            requires_gpu=self._requires_gpu,
            max_candidates=4,
            required_vram_gb=0.0,
            typical_seconds=0.0)

    def validate(self, request):
        return super().validate(request) + self._extra_validation

    def generate(self, request, ctx):
        self.entered.set()
        ctx.report(0.1, "started")
        if self.behaviour == "refuse":
            raise GenerationRefusal(["reason one", "reason two"],
                                    RefusalCode.RIGHTS_NOT_CLEARED)
        if self.behaviour == "raise":
            raise ValueError("provider exploded")
        if self.behaviour == "wrong_type":
            return {"candidates": []}
        if self.behaviour == "hang":
            while True:
                ctx.report(0.5, "still working")
                time.sleep(0.005)
        return GenerationResult(request_id=request.request_id,
                                provider=self.name, candidates=())


def run(provider, *, tmp_path, lease, request=None, timeout=10.0):
    runner = JobRunner(provider, out_root=tmp_path / "out", lease=lease)
    job = runner.submit(request or make_request())
    runner.wait(job, timeout=timeout)
    return runner, job


# ---------------------------------------------------------------------
# The state machine
# ---------------------------------------------------------------------


def test_the_legal_transition_table_is_exactly_the_documented_one():
    assert ALLOWED_TRANSITIONS[JobState.CREATED] == frozenset(
        {JobState.QUEUED, JobState.REFUSED, JobState.FAILED})
    assert ALLOWED_TRANSITIONS[JobState.QUEUED] == frozenset(
        {JobState.RUNNING, JobState.REFUSED, JobState.FAILED})
    assert ALLOWED_TRANSITIONS[JobState.RUNNING] == frozenset(
        {JobState.SUCCEEDED, JobState.FAILED, JobState.REFUSED})
    for terminal in (JobState.SUCCEEDED, JobState.FAILED, JobState.REFUSED):
        assert ALLOWED_TRANSITIONS[terminal] == frozenset()
        assert terminal.terminal is True


@pytest.mark.parametrize("start,target", [
    (start, target)
    for start in JobState
    for target in JobState
    if target not in ALLOWED_TRANSITIONS[start]
])
def test_every_illegal_transition_is_rejected(start, target):
    job = GenerationJob(job_id="j", request=make_request(),
                        provider_name="scripted", state=start)
    with pytest.raises(IllegalTransition):
        job.transition(target)
    assert job.state is start


def test_a_non_state_is_not_a_transition():
    job = GenerationJob(job_id="j", request=make_request(),
                        provider_name="scripted")
    with pytest.raises(IllegalTransition):
        job.transition("RUNNING")  # type: ignore[arg-type]


def test_a_terminal_job_cannot_be_restarted():
    job = GenerationJob(job_id="j", request=make_request(),
                        provider_name="scripted")
    job.transition(JobState.QUEUED)
    job.transition(JobState.RUNNING)
    job.transition(JobState.SUCCEEDED)
    with pytest.raises(IllegalTransition):
        job.transition(JobState.RUNNING)


# ---------------------------------------------------------------------
# submit is async and never blocks
# ---------------------------------------------------------------------


def test_submit_returns_before_the_provider_finishes(tmp_path):
    provider = ScriptedProvider(behaviour="hang")
    lease = CountingLease()
    runner = JobRunner(provider, out_root=tmp_path / "out", lease=lease)
    started = time.monotonic()
    job = runner.submit(make_request())
    elapsed = time.monotonic() - started
    assert elapsed < 1.0
    assert job.state in (JobState.QUEUED, JobState.RUNNING)
    runner.cancel(job)
    runner.wait(job, timeout=10)
    assert job.terminal


def test_a_successful_job_walks_the_whole_machine(tmp_path):
    runner, job = run(ScriptedProvider(), tmp_path=tmp_path,
                      lease=CountingLease())
    assert job.state is JobState.SUCCEEDED
    assert [p.message for p in job.progress][:1] == ["started"]
    assert isinstance(runner.collect(job), GenerationResult)


def test_collect_refuses_before_the_job_is_terminal(tmp_path):
    provider = ScriptedProvider(behaviour="hang")
    runner = JobRunner(provider, out_root=tmp_path / "out",
                       lease=CountingLease())
    job = runner.submit(make_request())
    provider.entered.wait(5)
    with pytest.raises(GenerationError):
        runner.collect(job)
    runner.cancel(job)
    runner.wait(job, timeout=10)


# ---------------------------------------------------------------------
# REFUSED is not FAILED
# ---------------------------------------------------------------------


def test_a_provider_refusal_ends_refused_with_every_reason(tmp_path):
    lease = CountingLease()
    runner, job = run(ScriptedProvider(behaviour="refuse"),
                      tmp_path=tmp_path, lease=lease)
    assert job.state is JobState.REFUSED
    assert job.state is not JobState.FAILED
    assert job.error is None
    assert job.refusal is not None
    assert job.refusal.reasons == ("reason one", "reason two")
    assert job.refusal.code == RefusalCode.RIGHTS_NOT_CLEARED.value
    # A refusal is evidence and is collectable; a failure is not.
    assert runner.collect(job).refused is True
    assert lease.releases == 1


def test_validation_failure_refuses_without_ever_taking_the_lease(tmp_path):
    lease = CountingLease()
    provider = ScriptedProvider(extra_validation=["licence is not cleared",
                                                  "vram is not available"])
    runner = JobRunner(provider, out_root=tmp_path / "out", lease=lease)
    job = runner.submit(make_request())
    assert job.state is JobState.REFUSED
    assert job.refusal is not None
    assert len(job.refusal.reasons) == 2
    assert lease.acquires == 0, "an unservable request must not take the card"
    assert provider.entered.is_set() is False


def test_an_unavailable_lease_refuses_rather_than_failing(tmp_path):
    lease = CountingLease(fail_acquire="the slot is held")
    runner, job = run(ScriptedProvider(), tmp_path=tmp_path, lease=lease)
    assert job.state is JobState.REFUSED
    assert job.refusal is not None
    assert job.refusal.code == RefusalCode.RESOURCE_UNAVAILABLE.value
    assert lease.releases == 0


# ---------------------------------------------------------------------
# The lease is released on EVERY exit path
# ---------------------------------------------------------------------


def test_an_exception_inside_a_job_releases_the_lease(tmp_path):
    lease = CountingLease()
    runner, job = run(ScriptedProvider(behaviour="raise"),
                      tmp_path=tmp_path, lease=lease)
    assert job.state is JobState.FAILED
    assert job.error_type == "ValueError"
    assert "provider exploded" in (job.error or "")
    assert lease.acquires == 1 and lease.releases == 1
    assert lease.held is False
    assert job.lease_released is True
    with pytest.raises(GenerationError):
        runner.collect(job)


def test_a_provider_returning_the_wrong_type_fails_and_releases(tmp_path):
    lease = CountingLease()
    _, job = run(ScriptedProvider(behaviour="wrong_type"),
                 tmp_path=tmp_path, lease=lease)
    assert job.state is JobState.FAILED
    assert "GenerationResult" in (job.error or "")
    assert lease.releases == 1


def test_a_timeout_moves_to_failed_and_releases_the_lease(tmp_path):
    from factory.generation.contracts import Budget
    lease = CountingLease()
    request = make_request(budget=Budget(max_seconds=0.2, max_vram_gb=12.0,
                                         max_candidates=1))
    _, job = run(ScriptedProvider(behaviour="hang"), tmp_path=tmp_path,
                 lease=lease, request=request)
    assert job.state is JobState.FAILED
    assert job.error_type == "GenerationTimeout"
    assert lease.acquires == 1 and lease.releases == 1
    assert job.lease_released is True


def test_cancellation_moves_to_failed_and_releases_the_lease(tmp_path):
    provider = ScriptedProvider(behaviour="hang")
    lease = CountingLease()
    runner = JobRunner(provider, out_root=tmp_path / "out", lease=lease)
    job = runner.submit(make_request())
    provider.entered.wait(5)
    runner.cancel(job)
    runner.wait(job, timeout=10)
    assert job.state is JobState.FAILED
    assert job.error_type == "GenerationCancelled"
    assert lease.releases == 1


def test_a_real_lease_is_free_again_after_a_failed_job(tmp_path):
    """The end-to-end version: a crashed job leaves the card available."""
    lease = GpuLease("task-a", root=tmp_path / "_gpu")
    runner = JobRunner(ScriptedProvider(behaviour="raise"),
                       out_root=tmp_path / "out", lease=lease)
    job = runner.submit(make_request())
    runner.wait(job, timeout=10)
    assert job.state is JobState.FAILED
    assert not lease.path.exists()
    assert GpuLease("task-b", root=tmp_path / "_gpu").try_acquire() is True


def test_the_heartbeat_is_throttled_not_one_per_progress_report():
    """A heartbeat rewrites the lease file. A provider reporting inside a
    tight loop must not rewrite it hundreds of times a second."""
    from factory.generation.provider import (
        HEARTBEAT_INTERVAL_SECONDS, ProviderContext)
    from factory.generation.lease import DEFAULT_STALE_AFTER_SECONDS

    assert HEARTBEAT_INTERVAL_SECONDS < DEFAULT_STALE_AFTER_SECONDS / 2, (
        "a live holder could be swept between two heartbeats")

    now = [0.0]
    lease = CountingLease()
    ctx = ProviderContext(job_id="j", out_dir=".", deadline=None,
                          clock=lambda: now[0], is_cancelled=lambda: False,
                          on_progress=lambda f, m: None, lease=lease,
                          heartbeat_interval=10.0)
    for _ in range(500):
        ctx.report(0.5, "tight loop")
    assert lease.heartbeats == 0, "no time passed; nothing to refresh"

    now[0] = 10.0
    ctx.report(0.5, "later")
    ctx.report(0.5, "immediately after")
    assert lease.heartbeats == 1

    now[0] = 25.0
    ctx.report(0.5, "later still")
    assert lease.heartbeats == 2


def test_a_cpu_only_provider_gets_a_null_lease(tmp_path):
    from factory.generation.lease import NullLease
    runner = JobRunner(ScriptedProvider(requires_gpu=False),
                       out_root=tmp_path / "out",
                       lease_root=tmp_path / "_gpu")
    assert isinstance(runner.lease, NullLease)
    assert not (tmp_path / "_gpu").exists()


# ---------------------------------------------------------------------
# Concurrency through the runner
# ---------------------------------------------------------------------


def test_two_runners_sharing_one_real_lease_do_not_overlap(tmp_path):
    live = 0
    peak = 0
    guard = threading.Lock()

    class OverlapProbe(ScriptedProvider):
        def generate(self, request, ctx):
            nonlocal live, peak
            with guard:
                live += 1
                peak = max(peak, live)
            ctx.report(0.5, "working")
            time.sleep(0.05)
            with guard:
                live -= 1
            return GenerationResult(request_id=request.request_id,
                                    provider=self.name)

    jobs = []
    runners = []
    for index in range(3):
        runner = JobRunner(OverlapProbe(), out_root=tmp_path / f"out{index}",
                           lease=GpuLease(f"task-{index}",
                                          root=tmp_path / "_gpu"))
        runners.append(runner)
        jobs.append(runner.submit(make_request(
            request_id=f"beeruz-n1-req-{index}")))
    for runner, job in zip(runners, jobs):
        runner.wait(job, timeout=30)
        assert job.state is JobState.SUCCEEDED, job.error
    assert peak == 1, f"{peak} jobs were on the card at once"
    assert not (tmp_path / "_gpu" / "lease.json").exists()
