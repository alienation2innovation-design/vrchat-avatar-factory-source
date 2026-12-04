"""Generation providers — the ONLY place a model may be named.

Every subpackage here is one generator. A provider package is the only
part of the factory permitted to mention a specific model, vendor,
weight file, field name or setting. Above this line the factory
addresses a generator by a caller-supplied string and sees its settings
only as ``generator_params_digest``. A unit test greps for that and it
is not decoration: the stack order is expected to change, and the whole
value of this seam is that the change costs one string.

**This ``__init__`` imports no subpackage.** ``factory.generation.
registry`` discovers a provider by *directory name* and imports it
lazily, on demand. That is what keeps ``import factory.generation``
free of a tensor runtime, and what lets a lane whose provider does not
exist yet be developed at the same time as the lane that builds it.

A provider package announces itself on import:

    from factory.generation import registry
    from .provider import MyProvider
    registry.register(MyProvider.name, MyProvider)

and its directory name must equal ``MyProvider.name``.
"""

from __future__ import annotations

__all__: list[str] = []
