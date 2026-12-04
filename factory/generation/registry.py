"""Provider lookup by name — and nothing in here knows any name.

This module is what makes the factory un-married to one generator.
Adding a second one is: drop a package at
``factory/generation/providers/<name>/`` whose ``__init__`` calls
:func:`register`, then ask for ``"<name>"``. Reordering the stack —
making yesterday's research model the fallback and today's commercial
target the default — costs exactly one changed string in a caller.

That is only true if this module contains **no built-in table of
provider names**, so it does not have one. Resolution is:

1. an explicit :func:`register` — how a package announces itself, and
   how a test injects a fake;
2. otherwise, the *directory name* under ``providers/``. The package
   is imported lazily, at lookup time, and is expected to register
   itself on import.

Directory-name discovery is why the neutrality grep can pass: the
factory addresses a generator by a string the caller supplies, and no
module outside ``providers/`` ever spells one out.

Nothing here is imported by ``factory.generation.__init__`` at module
import time, and this module never imports a provider package until
somebody asks for one by name. Three lanes that do not import each
other stay three lanes.
"""

from __future__ import annotations

import importlib
import threading
from pathlib import Path
from typing import Any, Iterable

from factory.generation.contracts import GenerationRefusal, RefusalCode
from factory.generation.provider import GenerationProvider

__all__ = [
    "ProviderNotRegistered",
    "register",
    "unregister",
    "resolve",
    "create",
    "registered_names",
    "discoverable_names",
    "available_names",
]

PROVIDERS_PACKAGE = "factory.generation.providers"
_PROVIDERS_DIR = Path(__file__).resolve().parent / "providers"

_LOCK = threading.RLock()
_REGISTRY: dict[str, Any] = {}


class ProviderNotRegistered(GenerationRefusal):
    """An unknown provider name. A refusal, not a crash: asking for a
    generator this build does not carry is a decision the caller made,
    and the answer is the list of names it could have asked for."""

    def __init__(self, name: str, known: Iterable[str]) -> None:
        known = sorted(set(known))
        listed = ", ".join(repr(k) for k in known) if known else "(none)"
        super().__init__(
            [f"no generation provider is registered as {name!r}; "
             f"available: {listed}"],
            RefusalCode.PROVIDER_UNAVAILABLE)
        self.name = name
        self.known = tuple(known)


def register(name: str, factory_or_class: Any, *,
             replace: bool = False) -> None:
    """Announce a provider under *name*.

    *factory_or_class* is a :class:`GenerationProvider` subclass, a
    zero-argument callable returning an instance, or an already-built
    instance. Re-registering the same name is an error unless
    ``replace=True`` — a silent shadowing is how two providers end up
    disagreeing about which one produced a candidate.
    """
    if not isinstance(name, str) or not name:
        raise ValueError("a provider name must be a non-empty string")
    with _LOCK:
        if name in _REGISTRY and not replace:
            raise ValueError(
                f"provider {name!r} is already registered; pass "
                f"replace=True if that is genuinely what you mean")
        _REGISTRY[name] = factory_or_class


def unregister(name: str) -> bool:
    """Remove a registration. True if one was there. Test plumbing."""
    with _LOCK:
        return _REGISTRY.pop(name, None) is not None


def registered_names() -> tuple[str, ...]:
    """Names registered in this process, right now."""
    with _LOCK:
        return tuple(sorted(_REGISTRY))


def discoverable_names() -> tuple[str, ...]:
    """Provider package directories on disk, not yet imported."""
    if not _PROVIDERS_DIR.is_dir():
        return ()
    found = []
    for entry in sorted(_PROVIDERS_DIR.iterdir()):
        if not entry.is_dir() or entry.name.startswith(("_", ".")):
            continue
        if (entry / "__init__.py").is_file():
            found.append(entry.name)
    return tuple(found)


def available_names() -> tuple[str, ...]:
    return tuple(sorted(set(registered_names()) | set(discoverable_names())))


def _import_provider_package(name: str) -> bool:
    """Import ``providers/<name>`` lazily. True if the import happened."""
    if name not in discoverable_names():
        return False
    try:
        importlib.import_module(f"{PROVIDERS_PACKAGE}.{name}")
    except ImportError as exc:
        raise GenerationRefusal(
            [f"provider package {name!r} is present but cannot be imported: "
             f"{exc}"],
            RefusalCode.PROVIDER_UNAVAILABLE) from exc
    return True


def resolve(name: str) -> Any:
    """The registered entry for *name*, importing its package if needed.

    Refuses an unregistered name — it never falls back to "some other
    provider that happens to be loaded".
    """
    with _LOCK:
        entry = _REGISTRY.get(name)
    if entry is None:
        if _import_provider_package(name):
            with _LOCK:
                entry = _REGISTRY.get(name)
        if entry is None:
            raise ProviderNotRegistered(name, available_names())
    return entry


def create(name: str, *args: Any, **kwargs: Any) -> GenerationProvider:
    """Build the provider registered as *name*."""
    entry = resolve(name)
    provider = entry(*args, **kwargs) if callable(entry) else entry
    if not isinstance(provider, GenerationProvider):
        raise GenerationRefusal(
            [f"the entry registered as {name!r} produced a "
             f"{type(provider).__name__}, which is not a GenerationProvider"],
            RefusalCode.PROVIDER_UNAVAILABLE)
    if provider.name != name:
        raise GenerationRefusal(
            [f"provider registered as {name!r} reports its own name as "
             f"{provider.name!r}; a candidate's provenance would then name a "
             f"generator nobody asked for"],
            RefusalCode.PROVIDER_UNAVAILABLE)
    return provider
