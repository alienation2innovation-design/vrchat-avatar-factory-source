"""Provider lookup by name — the thing that makes the stack swappable."""

from __future__ import annotations

import sys

import pytest

from factory.generation import registry
from factory.generation.contracts import GenerationMode, GenerationRefusal, Subject
from factory.generation.provider import Capabilities, GenerationProvider
from factory.generation.registry import ProviderNotRegistered


class Stub(GenerationProvider):
    name = "stub-provider"
    version = "0.0.1"
    model_ids = ("stub-1",)
    weights_digests = {}
    licence_key = "stub"
    commercial_use_cleared = False
    usable_as_training_data = False

    def capabilities(self):
        return Capabilities(modes=(GenerationMode.MULTI_VIEW,),
                            subjects=(Subject.HEAD,), requires_gpu=False)

    def generate(self, request, ctx):  # pragma: no cover - never run
        raise NotImplementedError


@pytest.fixture
def clean_registry():
    yield
    for name in ("stub-provider", "misnamed", "not-a-provider"):
        registry.unregister(name)


def test_an_unregistered_name_is_refused_with_the_alternatives():
    with pytest.raises(ProviderNotRegistered) as excinfo:
        registry.resolve("a-model-this-build-does-not-carry")
    assert isinstance(excinfo.value, GenerationRefusal)
    assert "available:" in excinfo.value.reasons[0]
    assert "fixture" in excinfo.value.reasons[0]


def test_an_unregistered_name_never_falls_back_to_a_loaded_provider():
    registry.create("fixture")           # make sure one IS loaded
    with pytest.raises(ProviderNotRegistered):
        registry.create("some-other-model")


def test_register_and_create(clean_registry):
    registry.register(Stub.name, Stub)
    provider = registry.create(Stub.name)
    assert isinstance(provider, Stub)
    assert Stub.name in registry.registered_names()


def test_re_registering_a_name_is_an_error_unless_asked_for(clean_registry):
    registry.register(Stub.name, Stub)
    with pytest.raises(ValueError):
        registry.register(Stub.name, Stub)
    registry.register(Stub.name, Stub, replace=True)


def test_a_provider_whose_name_disagrees_with_its_key_is_refused(
        clean_registry):
    registry.register("misnamed", Stub)
    with pytest.raises(GenerationRefusal) as excinfo:
        registry.create("misnamed")
    assert "reports its own name as" in excinfo.value.reasons[0]


def test_a_non_provider_entry_is_refused(clean_registry):
    registry.register("not-a-provider", lambda: object())
    with pytest.raises(GenerationRefusal):
        registry.create("not-a-provider")


# ---------------------------------------------------------------------
# Discovery by directory name — why no provider name lives in factory/
# ---------------------------------------------------------------------


def test_providers_are_discovered_by_directory_name():
    assert "fixture" in registry.discoverable_names()
    assert "fixture" in registry.available_names()


def test_a_provider_package_is_imported_only_when_asked_for():
    """Resolution is lazy, which is what keeps sibling lanes independent
    and keeps ``import factory.generation`` free of a tensor runtime."""
    for module in [m for m in sys.modules
                   if m.startswith("factory.generation.providers.")]:
        del sys.modules[module]
    registry.unregister("fixture")
    assert not any(m.startswith("factory.generation.providers.")
                   for m in sys.modules)

    registry.resolve("fixture")
    assert "factory.generation.providers.fixture" in sys.modules


def test_registry_source_names_no_provider():
    """The registry is the one module that could plausibly hold a table
    of model names. It must not, or swapping the stack would cost more
    than registering a different name."""
    from pathlib import Path
    source = Path(registry.__file__).read_text(encoding="utf-8").lower()
    for model_name in ("hunyuan", "trellis", "sf3d", "tencent", "stability"):
        assert model_name not in source, model_name
