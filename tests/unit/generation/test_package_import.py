"""``import factory.generation`` must stay cheap and stay independent.

A package ``__init__`` that imports a sibling lane's unfinished file
turns three independent lanes into a chain, which is the single thing
this milestone's parallelism depends on avoiding. It is also how a GPU
stack gets dragged into a process that only wanted a dataclass.

These tests run the import in a **subprocess**, because by the time the
suite is running the modules are already in ``sys.modules`` and an
in-process check would prove nothing.
"""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from .helpers import REPO_ROOT

PROBE = r"""
import json, sys
before = set(sys.modules)
import factory.generation as generation
after = set(sys.modules)
print(json.dumps({
    "new": sorted(m for m in after - before),
    "version": generation.GENERATION_VERSION,
    "has_lazy_request": hasattr(generation, "GenerationRequest"),
}))
"""


def run_probe(source: str) -> dict:
    result = subprocess.run(
        [sys.executable, "-c", source], cwd=REPO_ROOT,
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def probe() -> dict:
    return run_probe(PROBE)


def test_the_package_imports_no_submodule_of_its_own_at_import_time(probe):
    dragged = [m for m in probe["new"]
               if m.startswith("factory.generation.")]
    assert dragged == [], dragged


def test_the_package_does_not_import_the_reference_lanes_module(probe):
    assert "factory.generation.reference" not in probe["new"]


def test_the_package_does_not_import_any_provider(probe):
    dragged = [m for m in probe["new"]
               if m.startswith("factory.generation.providers")]
    assert dragged == [], dragged


def test_the_package_does_not_drag_in_a_tensor_runtime(probe):
    for heavy in ("torch", "numpy", "trimesh", "bpy"):
        assert heavy not in probe["new"], heavy


def test_public_names_still_resolve_lazily(probe):
    assert probe["has_lazy_request"] is True
    assert probe["version"]


def test_an_unknown_attribute_raises_attribute_error():
    import factory.generation as generation
    with pytest.raises(AttributeError):
        generation.NoSuchThing
    assert "GenerationRequest" in dir(generation)


def test_the_core_does_not_reach_for_a_siblings_module_at_import_time():
    """The durable half of Lane A's ownership rule.

    While Wave N1 was running this asserted that ``reference.py`` and
    ``providers/hunyuan/`` did not EXIST, because Lane A stubbing a
    sibling's file would have converted three independent lanes into
    one. After integration those files exist by design, so the
    existence check was a wave-time scaffold that could only ever start
    failing.

    What it was really protecting survives and is checked here: the
    core must not IMPORT a sibling's module at import time. That is the
    property that keeps a provider swap cheap, and unlike the old
    assertion it stays true as providers are added.
    """
    probe = run_probe(r"""
import json, sys
before = set(sys.modules)
import factory.generation                      # noqa: F401
after = set(sys.modules)
print(json.dumps({"new": sorted(after - before)}))
""")
    leaked = [m for m in probe["new"]
              if m.startswith("factory.generation.providers.")
              or m == "factory.generation.reference"]
    assert leaked == [], leaked


def test_importing_a_provider_pulls_in_only_that_provider():
    body = run_probe(r"""
import json, sys
before = set(sys.modules)
from factory.generation import registry
registry.create("fixture")
after = set(sys.modules)
print(json.dumps({"new": sorted(m for m in after - before)}))
""")
    providers = [m for m in body["new"]
                 if m.startswith("factory.generation.providers.")]
    assert all(m.startswith("factory.generation.providers.fixture")
               for m in providers), providers
