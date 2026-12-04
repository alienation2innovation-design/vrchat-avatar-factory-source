"""Hunyuan3D-2mv shape provider -- the R&D/proof generator.

Everything model-specific in the Avatar Factory stops at this package
boundary. The rest of the factory reaches these settings only through
`params["hunyuan"]` and `generator_params_digest`, and reaches these
weights only through `MODELS.lock.json`.

Nothing here imports torch. The runtime lives in its own interpreter
outside the repository and is reached by subprocess; see `runtime_env`.

Imports are lazy so that importing this package costs nothing and, in
particular, does not drag in a sibling lane's unfinished module.
"""

from __future__ import annotations

PROVIDER_NAME = "hunyuan"
PROVIDER_VERSION = "afgen-hunyuan-provider-0.1.0"
MODEL_KEY = "hunyuan3d-2mv"

__all__ = [
    "PROVIDER_NAME", "PROVIDER_VERSION", "MODEL_KEY",
    "HunyuanProvider", "licence", "reference_input", "runtime_env",
    "weights",
]


def __getattr__(name):
    if name == "HunyuanProvider":
        from .provider import HunyuanProvider

        return HunyuanProvider
    if name in ("licence", "reference_input", "runtime_env", "weights",
                "provider"):
        import importlib

        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(name)


def register(registry) -> None:
    """Register this provider with the shared registry.

    Called by whoever owns the registry; this package never registers
    itself on import, because an import with a side effect is how a
    provider ends up loaded on a machine that has no GPU.
    """
    from .provider import HunyuanProvider

    registry.register(PROVIDER_NAME, HunyuanProvider)
