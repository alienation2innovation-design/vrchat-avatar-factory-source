"""A generator that generates nothing — and that is the point.

``FixtureProvider`` returns a committed stand-in mesh
(``tests/fixtures/afgen/fixture_head.glb``) wrapped in a real
:class:`CandidateArtifact`: hashed, provenance-complete, budget-checked
and produced under the same GPU lease and the same job state machine
as a model that costs 12 GB of VRAM.

It is not a toy. It is:

  - the **acceptance evidence that the abstraction closes** — if the
    seam is right, a provider with no weights, no tensor runtime and no
    card is indistinguishable from above;
  - what lets the reference and render lanes reach done with no GPU,
    so three lanes do not queue behind the one that has to fight a
    driver toolchain.

It takes the lease by default because standing in for a GPU provider
includes standing in for its contention. It can be made to fail and to
refuse on demand, so the failure paths are tested by something other
than hope.

What it does NOT do, deliberately: it does not normalize
(``bbox_m`` stays ``None`` — UNKNOWN until the render lane's
normalization runs), it does not claim ``deterministic=True`` even
though it is byte-identical every time, and it clears nothing. A
stand-in that quietly claimed clearances would be worse than no
stand-in at all.
"""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from factory.generation.contracts import (
    CandidateArtifact,
    GenerationMode,
    GenerationRefusal,
    GenerationRequest,
    GenerationResult,
    RefusalCode,
    Subject,
    file_digest,
    utc_now,
)
from factory.generation.provider import (
    Capabilities,
    GenerationProvider,
    ProviderContext,
)

from .glb import GlbError, read_facts

_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_FIXTURE_MESH = (_REPO_ROOT / "tests" / "fixtures" / "afgen"
                        / "fixture_head.glb")
DEFAULT_FIXTURE_SIDECAR = DEFAULT_FIXTURE_MESH.with_suffix(".json")

FIXTURE_PROVIDER_VERSION = "afgen-fixture-provider-0.1.0"


@dataclass(frozen=True)
class FixtureConfig:
    """Knobs, so the failure paths are exercised rather than assumed."""

    mesh_path: Path = DEFAULT_FIXTURE_MESH
    sidecar_path: Path | None = None
    #: Standing in for a GPU provider includes standing in for its
    #: contention. Lanes that only need a mesh can turn this off.
    requires_gpu: bool = True
    steps: int = 4
    #: Total simulated work, spread across ``steps`` progress reports.
    work_seconds: float = 0.0
    typical_seconds: float | None = 1.0
    required_vram_gb: float | None = 0.0
    max_candidates: int = 1
    #: Force the failure path: raised as a plain error -> FAILED.
    fail_with: str | None = None
    #: Force the refusal path: raised as a refusal -> REFUSED.
    refuse_with: tuple[str, ...] = ()
    refuse_code: str = RefusalCode.OPERATOR_REQUESTED.value
    #: Block until cancelled/deadline instead of finishing, so the
    #: timeout path can be tested without sleeping for a budget.
    block_until_cancelled: bool = False
    candidate_suffix: str = "a"


class FixtureProvider(GenerationProvider):
    name = "fixture"
    version = FIXTURE_PROVIDER_VERSION
    model_ids = ("afgen-fixture-head-1.0.0",)

    def __init__(self, config: FixtureConfig | None = None) -> None:
        self.config = config or FixtureConfig()
        self.mesh_path = Path(self.config.mesh_path)
        sidecar = self.config.sidecar_path
        self.sidecar_path = (Path(sidecar) if sidecar is not None
                             else self.mesh_path.with_suffix(".json"))

    # -- declared facts ------------------------------------------------

    @property
    def weights_digests(self) -> Mapping[str, str]:
        """The stand-in mesh IS this provider's entire "weights"."""
        try:
            return {self.mesh_path.name: file_digest(self.mesh_path)}
        except OSError:
            return {}

    @property
    def licence_key(self) -> str:
        return "afgen-fixture-internal"

    @property
    def commercial_use_cleared(self) -> bool:
        """False. A stand-in clears nothing, and this value is read
        from a provider's declaration rather than inferred from its
        ability to run."""
        return False

    @property
    def usable_as_training_data(self) -> bool:
        """False. A synthetic stand-in must never seed a future model
        as if it were observed data."""
        return False

    def capabilities(self) -> Capabilities:
        return Capabilities(
            modes=(GenerationMode.SINGLE_IMAGE, GenerationMode.MULTI_VIEW),
            subjects=(Subject.HEAD, Subject.FULL_FIGURE),
            requires_gpu=self.config.requires_gpu,
            max_candidates=self.config.max_candidates,
            required_vram_gb=self.config.required_vram_gb,
            typical_seconds=self.config.typical_seconds,
            produces_uv=False,
            produces_texture=False,
            deterministic=False,
        )

    # -- validation ----------------------------------------------------

    def validate(self, request: GenerationRequest) -> list[str]:
        errors = super().validate(request)
        if not self.mesh_path.is_file():
            errors.append(f"fixture mesh is missing at {self.mesh_path}")
        return errors

    # -- the work ------------------------------------------------------

    def generate(self, request: GenerationRequest,
                 ctx: ProviderContext) -> GenerationResult:
        started = time.monotonic()
        self.require_servable(request)

        if self.config.refuse_with:
            raise GenerationRefusal(self.config.refuse_with,
                                    self.config.refuse_code)

        steps = max(1, int(self.config.steps))
        per_step = float(self.config.work_seconds) / steps
        for index in range(steps):
            ctx.report(index / (steps + 1.0),
                       f"fixture step {index + 1}/{steps}")
            if per_step > 0:
                time.sleep(per_step)

        if self.config.block_until_cancelled:
            # Cooperative: report() raises GenerationTimeout at the
            # deadline and GenerationCancelled on cancel. A provider that
            # never reports cannot be stopped in-process, which is why
            # every loop in a real provider must call it.
            while True:
                ctx.report(0.99, "blocking until cancelled")
                time.sleep(0.005)

        if self.config.fail_with:
            raise RuntimeError(self.config.fail_with)

        ctx.report(steps / (steps + 1.0), "writing candidate")
        candidate = self._emit(request, ctx, started)
        ctx.report(1.0, "candidate written")
        return GenerationResult(
            request_id=request.request_id,
            provider=self.name,
            candidates=(candidate,),
            refusals=(),
            timings={"generate_seconds": time.monotonic() - started},
        )

    # -- internals -----------------------------------------------------

    def _sidecar(self) -> dict[str, Any]:
        try:
            return json.loads(self.sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _emit(self, request: GenerationRequest, ctx: ProviderContext,
              started: float) -> CandidateArtifact:
        ctx.out_dir.mkdir(parents=True, exist_ok=True)
        candidate_id = f"{request.request_id}-{self.config.candidate_suffix}"
        out_path = ctx.out_dir / f"{candidate_id}.glb"
        if out_path.exists():
            # Candidate meshes are immutable once written. A collision is
            # a caller bug, and overwriting it would silently detach a
            # recorded hash from the bytes it names.
            raise GenerationRefusal(
                [f"candidate mesh already exists at {out_path}; candidate "
                 f"artifacts are immutable"],
                RefusalCode.RESOURCE_UNAVAILABLE)
        shutil.copyfile(self.mesh_path, out_path)

        mesh_sha = file_digest(out_path)
        try:
            facts = read_facts(out_path)
            vert_count, face_count = facts.vert_count, facts.face_count
            has_uv, has_pbr = facts.has_uv, facts.has_pbr
        except (GlbError, OSError, ValueError, KeyError):
            # UNKNOWN is spelled None; a zero here would read as a real
            # measurement of an empty mesh.
            vert_count = face_count = 0
            has_uv = has_pbr = None

        sidecar = self._sidecar()
        # Watertightness and component count need a real mesh analyser.
        # This provider does not have one, so it reports only what the
        # fixture's Lead-owned sidecar states, and None otherwise.
        is_watertight = sidecar.get("is_watertight")
        component_count = sidecar.get("component_count")

        pack = request.reference_pack
        return CandidateArtifact(
            candidate_id=candidate_id,
            mesh_path=out_path,
            mesh_sha256=mesh_sha,
            vert_count=vert_count,
            face_count=face_count,
            is_watertight=(is_watertight
                           if isinstance(is_watertight, bool) else None),
            component_count=(component_count
                             if isinstance(component_count, int)
                             and not isinstance(component_count, bool)
                             else None),
            has_uv=has_uv,
            has_pbr=has_pbr,
            # Not normalized here. Normalization is the render lane's,
            # and a bbox recorded before it would be measured in the
            # wrong frame.
            bbox_m=None,
            provider=self.name,
            provider_version=self.version,
            model_ids=self.model_ids,
            weights_digests=self.weights_digests,
            seed=request.seed,
            generator_params_digest=request.params_digest(),
            reference_pack_digest=pack.pack_digest,
            reference_views_used=pack.view_ids,
            excluded_views_proven_absent=pack.excluded_view_digests,
            licence_key=self.licence_key,
            commercial_use_cleared=self.commercial_use_cleared,
            usable_as_training_data=self.usable_as_training_data,
            generated_utc=utc_now(),
            wall_seconds=time.monotonic() - started,
            # This provider copies a committed file and IS byte-stable,
            # but it still declares False: the contract's meaning of
            # `deterministic` is a claim about a generator, and a
            # stand-in must not train callers to expect one.
            deterministic=False,
            peak_vram_gb=None,
        )


__all__ = ["FixtureProvider", "FixtureConfig", "FIXTURE_PROVIDER_VERSION",
           "DEFAULT_FIXTURE_MESH"]
