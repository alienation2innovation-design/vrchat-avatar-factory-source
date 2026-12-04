"""AFGEN — the neural generation stage, and the seam that keeps the
Avatar Factory un-married to any one model.

This package adds **one organ**. It does not replace the deterministic
factory: measurement, provenance, QA, rigging and VRChat production all
stay exactly where they are. What it adds is a way to let a generator
propose a form, and a contract strict enough that the proposal arrives
with its provenance attached.

Two things it deliberately is NOT:

  - It is NOT an approval authority. A candidate is a candidate. This
    package may generate, hash, record and refuse. It may not promote
    an asset, clear a character, retire the procedural pipeline, or
    record a visual approval. Gary is the visual gate.
  - It is NOT deterministic. Neural output is pinned by *artifact hash
    + seed + weight digests*, the way a non-reproducible ``.blend`` is
    pinned by a structural fingerprint. Downstream of the frozen mesh,
    determinism applies normally again.

WHY EVERY NAME BELOW IS LAZY
----------------------------
This ``__init__`` imports **nothing** at module import time — not the
reference layer, not any provider package. Those are owned by other
lanes and are built concurrently with this one; a package ``__init__``
that imports a sibling's unfinished file turns independent lanes into a
chain, which is the single thing this milestone's parallelism depends
on avoiding. It is also how ``import factory.generation`` stays free of
a GPU stack: nothing here can drag in a tensor runtime by accident.

So attribute access resolves the submodule on first use (PEP 562), and
providers are reached through :mod:`factory.generation.registry`, by
name, never by import.
"""

from __future__ import annotations

import importlib
from typing import Any

GENERATION_VERSION = "afgen-0.1.0"

#: public name -> the submodule that defines it. Resolved on first use.
_LAZY: dict[str, str] = {
    # contracts
    "CONTRACT_VERSION": "contracts",
    "MANIFEST_VERSION": "contracts",
    "Budget": "contracts",
    "CandidateArtifact": "contracts",
    "GenerationError": "contracts",
    "GenerationManifest": "contracts",
    "GenerationMode": "contracts",
    "GenerationRefusal": "contracts",
    "GenerationRequest": "contracts",
    "GenerationResult": "contracts",
    "GenerationTimeout": "contracts",
    "GenerationCancelled": "contracts",
    "ReferencePackRef": "contracts",
    "RefusalCode": "contracts",
    "RefusalRecord": "contracts",
    "RunEnvironment": "contracts",
    "Subject": "contracts",
    # provider
    "Capabilities": "provider",
    "GenerationProvider": "provider",
    "ProviderContext": "provider",
    # registry
    "ProviderNotRegistered": "registry",
    "available_names": "registry",
    "create": "registry",
    "register": "registry",
    "resolve": "registry",
    # job
    "GenerationJob": "job",
    "JobRunner": "job",
    "JobState": "job",
    # lease
    "GpuLease": "lease",
    "LeaseTimeout": "lease",
    "NullLease": "lease",
}

_SUBMODULES = ("contracts", "job", "lease", "provider", "registry")

__all__ = sorted(set(_LAZY) | set(_SUBMODULES) | {"GENERATION_VERSION"})


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f"{__name__}.{module_name}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return __all__
