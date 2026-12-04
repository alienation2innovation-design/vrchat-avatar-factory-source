"""The fixture provider — a generator that needs no GPU.

Registers itself on import; the registry finds it by directory name and
imports it only when somebody asks for ``"fixture"``.
"""

from __future__ import annotations

from factory.generation import registry

from .provider import FixtureConfig, FixtureProvider

registry.register(FixtureProvider.name, FixtureProvider, replace=True)

__all__ = ["FixtureProvider", "FixtureConfig"]
