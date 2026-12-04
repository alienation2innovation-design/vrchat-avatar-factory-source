"""Generator for this lane's evidence artifacts.

``contracts_report.json`` records what the frozen contract actually IS
— every version string, every dataclass field with its type and
whether it has a default, and the source digest of each module — so a
later wave can tell whether a field it is relying on was in the
contract this lane froze or was added afterwards.

It also records, per field, whether N1 **exercises** the field or
whether it is **speculative**: present because a future provider will
want it. A contract that pretends to have been validated by a use it
has not seen is worse than a small one, so the distinction is data,
not prose.

Run it directly:

    python tests/unit/generation/report.py builds/_agents/<task>/
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]

# This worktree must WIN the `factory` import, not merely be present.
# An editable install and an inherited PYTHONPATH both put the MAIN repo
# on sys.path AHEAD of the worktree, so "insert only if absent" silently
# imports the wrong tree — which looks like a missing module rather than
# like the wrong checkout. Move it to the front unconditionally.
while str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT))

from factory.generation import GENERATION_VERSION            # noqa: E402
from factory.generation.contracts import (                   # noqa: E402
    CONTRACT_VERSION,
    MANIFEST_VERSION,
    Budget,
    CandidateArtifact,
    GenerationManifest,
    GenerationRequest,
    GenerationResult,
    ReferencePackRef,
    RefusalCode,
    RefusalRecord,
    RunEnvironment,
    file_digest,
)
from factory.generation.job import ALLOWED_TRANSITIONS, JobState  # noqa: E402
from factory.generation.lease import LEASE_VERSION           # noqa: E402
from factory.generation.provider import Capabilities         # noqa: E402
from factory.generation.providers.fixture import (           # noqa: E402
    FixtureProvider)

OWNED_SOURCES = (
    "factory/generation/__init__.py",
    "factory/generation/contracts.py",
    "factory/generation/job.py",
    "factory/generation/lease.py",
    "factory/generation/provider.py",
    "factory/generation/registry.py",
    "factory/generation/providers/__init__.py",
    "factory/generation/providers/fixture/__init__.py",
    "factory/generation/providers/fixture/glb.py",
    "factory/generation/providers/fixture/provider.py",
)

# ---------------------------------------------------------------------
# EXERCISED vs SPECULATIVE
#
# EXERCISED  = N1 actually produces and consumes this field, end to end,
#              through the fixture provider and the unit suite.
# SPECULATIVE= it exists because a real generator will fill it, and
#              nothing in N1 has yet proven the shape is right.
# ---------------------------------------------------------------------

FIELD_STATUS: dict[str, dict[str, str]] = {
    "GenerationRequest": {
        "request_id": "EXERCISED",
        "reference_pack": "EXERCISED",
        "mode": "EXERCISED",
        "subject": "PARTIALLY_EXERCISED: full_figure is declared and "
                   "validated, but N1 only ever generates a head",
        "seed": "EXERCISED: carried onto the candidate; no N1 provider "
                "consumes it to steer sampling yet",
        "params": "EXERCISED as a namespaced container; no real "
                  "generator's settings have travelled through it yet",
        "budget": "EXERCISED",
    },
    "Budget": {
        "max_seconds": "EXERCISED: enforced as a wall-clock deadline and "
                       "as a pre-flight refusal",
        "max_vram_gb": "SPECULATIVE: compared against a provider's "
                       "declared requirement, but nothing in N1 measures "
                       "real VRAM",
        "max_candidates": "PARTIALLY_EXERCISED: refuses an over-ask; the "
                          "multi-candidate fan-out it exists for is N2",
    },
    "ReferencePackRef": {
        "pack_id": "EXERCISED",
        "pack_digest": "EXERCISED",
        "view_ids": "EXERCISED",
        "view_digests": "EXERCISED",
        "excluded_view_digests": "EXERCISED as an invariant (an excluded "
                                 "digest may not also be an input view); "
                                 "the real excluded image's hash is the "
                                 "reference lane's to supply",
        "rights_mode": "SPECULATIVE: recorded, not yet enforced against a "
                       "rights ledger",
        "exact_reproduction": "EXERCISED: refused when true",
        "reconstruction_authorized": "SPECULATIVE: recorded, not yet "
                                     "enforced as a gate",
    },
    "CandidateArtifact": {
        "candidate_id": "EXERCISED",
        "mesh_path": "EXERCISED",
        "mesh_sha256": "EXERCISED",
        "vert_count": "EXERCISED: read from the GLB",
        "face_count": "EXERCISED: read from the GLB",
        "provider": "EXERCISED",
        "provider_version": "EXERCISED",
        "model_ids": "EXERCISED",
        "weights_digests": "PARTIALLY_EXERCISED: the fixture's mesh stands "
                           "in for weight files; no real weight has been "
                           "hashed through this field",
        "seed": "EXERCISED",
        "generator_params_digest": "EXERCISED",
        "reference_pack_digest": "EXERCISED",
        "reference_views_used": "EXERCISED",
        "excluded_views_proven_absent": "EXERCISED as a carried proof; the "
                                        "proof itself is built upstream",
        "licence_key": "PARTIALLY_EXERCISED: declared by the provider; no "
                       "licence ledger reads it yet (ledger.py is not this "
                       "lane's)",
        "commercial_use_cleared": "PARTIALLY_EXERCISED: declared and "
                                  "recorded; not yet cross-checked against "
                                  "a ledger",
        "usable_as_training_data": "EXERCISED: declared and recorded at "
                                   "generation time, which is the only time "
                                   "it can be known",
        "generated_utc": "EXERCISED",
        "wall_seconds": "EXERCISED",
        "is_watertight": "PARTIALLY_EXERCISED: read from the fixture's "
                         "Lead-owned sidecar, not measured here; a real "
                         "mesh analyser is the QA layer's",
        "component_count": "PARTIALLY_EXERCISED: same as is_watertight",
        "has_uv": "EXERCISED: read from the GLB",
        "has_pbr": "EXERCISED: read from the GLB",
        "bbox_m": "SPECULATIVE: stays None in N1. It is only meaningful "
                  "AFTER the render lane's normalization, which N1 does "
                  "not run inside this stage",
        "peak_vram_gb": "SPECULATIVE: nothing in N1 measures it; stays "
                        "None (UNKNOWN)",
        "unusable_reasons": "SPECULATIVE: the retry/bad-output policy that "
                            "fills it is N2",
        "deterministic": "EXERCISED: defaults False and cannot be set True "
                         "without evidence",
        "determinism_evidence": "SPECULATIVE: added by this lane so that "
                                "`deterministic=True` is mechanically "
                                "impossible to assert unbacked. NOT in the "
                                "architecture plan's field list",
    },
    "Capabilities": {
        "modes": "EXERCISED",
        "subjects": "EXERCISED",
        "requires_gpu": "EXERCISED: selects a real lease or a null one",
        "max_candidates": "EXERCISED: refuses an over-ask",
        "required_vram_gb": "SPECULATIVE: declared, never measured",
        "typical_seconds": "EXERCISED: refuses a budget it cannot fit",
        "produces_uv": "SPECULATIVE",
        "produces_texture": "SPECULATIVE: N1 is shape-only by design",
        "deterministic": "EXERCISED: asserted False",
    },
    "RunEnvironment": {
        "python_version": "EXERCISED",
        "platform": "EXERCISED",
        "tensor_runtime": "SPECULATIVE: no lane-A code fills it",
        "tensor_runtime_version": "SPECULATIVE",
        "accelerator_api_version": "SPECULATIVE",
        "driver_version": "SPECULATIVE",
        "device_name": "SPECULATIVE",
        "device_memory_gb": "SPECULATIVE",
    },
}


def _fields(cls: type) -> list[dict[str, Any]]:
    status = FIELD_STATUS.get(cls.__name__, {})
    out = []
    for f in dataclasses.fields(cls):
        has_default = (f.default is not dataclasses.MISSING
                       or f.default_factory is not dataclasses.MISSING)
        default = (None if f.default is dataclasses.MISSING
                   else _plain(f.default))
        out.append({
            "name": f.name,
            "type": str(f.type),
            "has_default": has_default,
            "default": default,
            "n1_status": status.get(f.name, "UNDECLARED"),
        })
    return out


def _plain(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return repr(value)


def build_contracts_report() -> dict[str, Any]:
    provider = FixtureProvider()
    return {
        "what": "the frozen provider-neutral generation contract, as "
                "actually defined in code",
        "task_id": "afgen-provider-core",
        "approves": "NOTHING. A candidate is a candidate; Gary is the "
                    "visual gate.",
        "versions": {
            "generation_package": GENERATION_VERSION,
            "contract": CONTRACT_VERSION,
            "generation_manifest": MANIFEST_VERSION,
            "gpu_lease": LEASE_VERSION,
            "fixture_provider": provider.version,
        },
        "canonicalisation": {
            "source": "factory.rc1.contracts.canonical_json / digest",
            "why": "one canonicalisation for the whole project, so a "
                   "digest computed in the generation stage is the same "
                   "digest computed in the measurement stage",
        },
        "dataclasses": {
            name: _fields(cls) for name, cls in (
                ("Budget", Budget),
                ("ReferencePackRef", ReferencePackRef),
                ("GenerationRequest", GenerationRequest),
                ("CandidateArtifact", CandidateArtifact),
                ("RefusalRecord", RefusalRecord),
                ("GenerationResult", GenerationResult),
                ("RunEnvironment", RunEnvironment),
                ("GenerationManifest", GenerationManifest),
                ("Capabilities", Capabilities),
            )
        },
        "enums": {
            "JobState": [s.value for s in JobState],
            "RefusalCode": [c.value for c in RefusalCode],
        },
        "job_state_machine": {
            state.value: sorted(t.value for t in targets)
            for state, targets in ALLOWED_TRANSITIONS.items()
        },
        "invariants": [
            "GenerationRefusal is NOT a subclass of GenerationError, so "
            "REFUSED can never be demoted to FAILED by an over-broad except",
            "deterministic defaults to False and cannot be True without "
            "determinism_evidence",
            "an excluded reference digest may not also be an input view "
            "digest, on any code path",
            "generator settings must be nested under params['<provider>']; "
            "a top-level scalar in params is refused",
            "the request serialises as params_digest, never as params",
            "GenerationResult carries no aggregate score and no PASS",
            "the GPU lease is reclaimed by recorded pid + heartbeat only, "
            "never by process or image name",
            "the lease is released on every job exit path",
            "UNKNOWN is spelled None; it is never a placeholder zero",
        ],
        "provider_seam": {
            "abstract_methods": sorted(
                getattr(FixtureProvider.__mro__[1], "__abstractmethods__",
                        frozenset())),
            "registered_by": "directory name under "
                             "factory/generation/providers/, imported "
                             "lazily on first lookup",
            "fixture_provider": provider.describe(),
        },
        "source_digests": {
            path: file_digest(REPO_ROOT / path)
            for path in OWNED_SOURCES
            if (REPO_ROOT / path).is_file()
        },
    }


def write_contracts_report(out_path: Path | str) -> dict[str, Any]:
    payload = build_contracts_report()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    return payload


if __name__ == "__main__":  # pragma: no cover
    from neutrality import write_report as write_neutrality_report

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        REPO_ROOT / "builds" / "_agents" / "afgen-provider-core")
    contracts = write_contracts_report(target / "contracts_report.json")
    grep = write_neutrality_report(target / "neutrality_grep.json")
    print(json.dumps({
        "contracts_report": {
            "versions": contracts["versions"],
            "dataclasses": {k: len(v)
                            for k, v in contracts["dataclasses"].items()},
        },
        "neutrality_grep": {"clean": grep["clean"],
                            "scanned_files": grep["scanned_files"]},
    }, indent=2))
