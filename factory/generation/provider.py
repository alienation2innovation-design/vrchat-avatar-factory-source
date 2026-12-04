"""The abstract generation provider — the whole point of this lane.

A provider is the ONLY place in the factory allowed to know a specific
model's name, fields or settings. Everything above it sees a name, a
version, some digests, and candidates.

WHAT A PROVIDER MUST IMPLEMENT
------------------------------
``capabilities()``  what it can do, so a request can be refused early
``validate(req)``   every reason it cannot serve this request, at once
``generate(req, ctx)``  the blocking unit of work

``submit`` / ``poll`` / ``collect`` are deliberately NOT on the
provider. They are the job state machine's, in ``job.py``, and are
provided once for every provider rather than reimplemented (subtly
differently) in each one. A provider that owned its own state machine
would own its own lease handling and its own timeout handling too,
which is exactly where a released-on-every-path guarantee goes to die.
See ``docs`` in ``job.py``; the module-level ``submit``/``poll``/
``collect`` helpers there give callers the shape the architecture plan
describes.

DECLARED RIGHTS ARE NOT INFERRED RIGHTS
---------------------------------------
``licence_key``, ``commercial_use_cleared`` and
``usable_as_training_data`` are abstract, so no provider can forget
them. They are two independent gates plus a training-data clause:
authorisation to run a generator over our own source art says nothing
about whether the produced character may be sold, and a licence that
forbids using outputs to improve a competing model permanently
disqualifies those outputs as training data. That last fact is
recorded at generation time because it cannot be reconstructed later.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from factory.generation.contracts import (
    Budget,
    GenerationMode,
    GenerationRefusal,
    GenerationRequest,
    GenerationResult,
    RefusalCode,
    RunEnvironment,
    Subject,
)
from factory.generation.lease import DEFAULT_STALE_AFTER_SECONDS

#: How often a running provider refreshes its lease. Well under the
#: stale-lease timeout, so a live holder is never swept between two
#: heartbeats, and far above "every progress report", so a chatty
#: provider does not rewrite the lease file in a tight loop.
HEARTBEAT_INTERVAL_SECONDS = DEFAULT_STALE_AFTER_SECONDS / 10.0

__all__ = [
    "Capabilities",
    "ProviderContext",
    "GenerationProvider",
    "HEARTBEAT_INTERVAL_SECONDS",
]


@dataclass(frozen=True)
class Capabilities:
    """What a provider can do, declared before it is asked to do it.

    ``deterministic`` is False by default and a provider that sets it
    True must be able to point at evidence on the candidate.
    ``max_vram_gb`` is the provider's own requirement, checked against
    the request's ``Budget``; ``None`` means UNKNOWN and is never read
    as "fits".
    """

    modes: tuple[GenerationMode, ...]
    subjects: tuple[Subject, ...]
    requires_gpu: bool
    max_candidates: int = 1
    required_vram_gb: float | None = None
    typical_seconds: float | None = None
    produces_uv: bool = False
    produces_texture: bool = False
    deterministic: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "modes": [m.value for m in self.modes],
            "subjects": [s.value for s in self.subjects],
            "requires_gpu": bool(self.requires_gpu),
            "max_candidates": int(self.max_candidates),
            "required_vram_gb": (None if self.required_vram_gb is None
                                 else float(self.required_vram_gb)),
            "typical_seconds": (None if self.typical_seconds is None
                                else float(self.typical_seconds)),
            "produces_uv": bool(self.produces_uv),
            "produces_texture": bool(self.produces_texture),
            "deterministic": bool(self.deterministic),
        }

    def budget_violations(self, budget: Budget) -> list[str]:
        """Every way this provider cannot fit inside *budget*, at once.

        An UNKNOWN requirement is not checked and is not evidence of
        fitting; the caller learns nothing rather than a comfortable
        lie.
        """
        return budget.violations(
            estimated_seconds=self.typical_seconds,
            required_vram_gb=self.required_vram_gb,
            candidates=None,
        )


class ProviderContext:
    """The handle a provider gets while it runs.

    It carries the output directory, the lease it is running under, a
    progress callback, the deadline, and cooperative cancellation.
    Providers call :meth:`report` regularly: that is both how progress
    reaches the lifecycle log and how a cancellation or an expired
    deadline is delivered, since a Python thread cannot be killed from
    outside.
    """

    def __init__(self, *, job_id: str, out_dir: Path,
                 deadline: float | None,
                 clock: Callable[[], float],
                 is_cancelled: Callable[[], bool],
                 on_progress: Callable[[float, str], None],
                 lease: Any = None,
                 is_expired: Callable[[], bool] | None = None,
                 heartbeat_interval: float = HEARTBEAT_INTERVAL_SECONDS
                 ) -> None:
        self.job_id = job_id
        self.out_dir = Path(out_dir)
        self.deadline = deadline
        self.lease = lease
        self._is_expired = is_expired
        self.heartbeat_interval = float(heartbeat_interval)
        self._clock = clock
        self._is_cancelled = is_cancelled
        self._on_progress = on_progress
        self._last_heartbeat = clock()
        self.heartbeats = 0

    @property
    def remaining_seconds(self) -> float | None:
        if self.deadline is None:
            return None
        return self.deadline - self._clock()

    @property
    def expired(self) -> bool:
        """Has the wall-clock ceiling been reached?

        Two signals, either of which counts: the deadline read from the
        clock, and the runner's watchdog. They are ORed rather than
        raced — a job that stops because its time ran out must report a
        timeout no matter which of the two noticed first, and if the
        watchdog were folded into ordinary cancellation instead, the
        recorded cause would flip between runs.
        """
        remaining = self.remaining_seconds
        if remaining is not None and remaining <= 0:
            return True
        return self._is_expired is not None and self._is_expired()

    @property
    def cancelled(self) -> bool:
        return bool(self._is_cancelled())

    def check(self) -> None:
        """Raise if the job must stop. Call this inside every loop."""
        from factory.generation.contracts import (
            GenerationCancelled, GenerationTimeout)
        if self.expired:
            raise GenerationTimeout(
                f"job {self.job_id} passed its wall-clock deadline")
        if self.cancelled:
            raise GenerationCancelled(f"job {self.job_id} was cancelled")

    def report(self, fraction: float, message: str = "") -> None:
        """Report progress AND observe cancellation in one call."""
        self.check()
        self._on_progress(max(0.0, min(1.0, float(fraction))), str(message))
        self._maybe_heartbeat()

    def _maybe_heartbeat(self) -> None:
        # Throttled on purpose. A heartbeat rewrites the lease file, and a
        # provider reporting inside a tight loop would otherwise rewrite it
        # hundreds of times a second. The interval is an order of magnitude
        # under the stale-lease timeout, so a live holder still cannot be
        # swept between two heartbeats.
        if self.lease is None:
            return
        now = self._clock()
        if now - self._last_heartbeat < self.heartbeat_interval:
            return
        self._last_heartbeat = now
        try:
            self.lease.heartbeat()
            self.heartbeats += 1
        except Exception:
            # A lost lease is caught by the runner's own checks; a
            # heartbeat failure must never mask the provider's work.
            pass


class GenerationProvider(abc.ABC):
    """The contract every generator implements.

    Subclasses live ONLY under ``factory/generation/providers/<name>/``
    and are the only files in the factory permitted to mention a
    specific model.
    """

    #: The registry name. Must equal the provider package's directory
    #: name, which is how the registry finds it without any module in
    #: the rest of the factory naming it.
    name: str = ""
    version: str = ""
    model_ids: tuple[str, ...] = ()

    @property
    @abc.abstractmethod
    def weights_digests(self) -> Mapping[str, str]:
        """sha256 per weight file. Weights themselves never enter git."""

    @property
    @abc.abstractmethod
    def licence_key(self) -> str:
        """The key this provider's licence is recorded under."""

    @property
    @abc.abstractmethod
    def commercial_use_cleared(self) -> bool:
        """Whether output may be sold. NEVER inferred from being able
        to run the model — these are two separate gates."""

    @property
    @abc.abstractmethod
    def usable_as_training_data(self) -> bool:
        """Whether output may train a future model. Recorded at
        generation time because it cannot be reconstructed later."""

    @abc.abstractmethod
    def capabilities(self) -> Capabilities:
        ...

    @abc.abstractmethod
    def generate(self, request: GenerationRequest,
                 ctx: ProviderContext) -> GenerationResult:
        """Do the work. Blocking; the runner owns the thread.

        Raise :class:`GenerationRefusal` to end ``REFUSED``; raise any
        other exception to end ``FAILED``.
        """

    # -- shared, overridable ------------------------------------------

    def validate(self, request: GenerationRequest) -> list[str]:
        """Every reason this provider cannot serve *request*, at once.

        The base implementation checks the capability envelope and the
        budget. A provider extends it; it must not replace it with a
        first-error-wins check.
        """
        errors: list[str] = []
        caps = self.capabilities()
        if request.mode not in caps.modes:
            allowed = ", ".join(m.value for m in caps.modes)
            errors.append(f"mode={request.mode.value} is not supported by "
                          f"{self.name!r}; supported: {allowed}")
        if request.subject not in caps.subjects:
            allowed = ", ".join(s.value for s in caps.subjects)
            errors.append(f"subject={request.subject.value} is not supported "
                          f"by {self.name!r}; supported: {allowed}")
        errors.extend(caps.budget_violations(request.budget))
        if request.budget.max_candidates > caps.max_candidates:
            errors.append(
                f"{self.name!r} produces at most {caps.max_candidates} "
                f"candidate(s) per run; the budget asks for "
                f"{request.budget.max_candidates}")
        if request.reference_pack.exact_reproduction:
            errors.append("exact reproduction is not authorised for this "
                          "stage")
        return errors

    def require_servable(self, request: GenerationRequest) -> None:
        """Refuse with every reason at once, or return quietly."""
        errors = self.validate(request)
        if errors:
            raise GenerationRefusal(errors, RefusalCode.CAPABILITY_UNSUPPORTED)

    def run_environment(self) -> RunEnvironment:
        """What produced the candidates. Unknown stays None.

        The base implementation reports only what it can prove without
        importing anything optional; a provider with a live accelerator
        stack overrides it and fills the rest.
        """
        import platform
        import sys
        return RunEnvironment(
            python_version=sys.version.split()[0],
            platform=platform.platform(),
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "model_ids": list(self.model_ids),
            "weights_digests": dict(sorted(self.weights_digests.items())),
            "licence_key": self.licence_key,
            "commercial_use_cleared": bool(self.commercial_use_cleared),
            "usable_as_training_data": bool(self.usable_as_training_data),
            "capabilities": self.capabilities().to_dict(),
        }
