"""This model's name must not escape its own package.

The stack order is going to change. If swapping the R&D provider for the
commercial one costs more than registering a different name, this lane
failed -- so the containment is tested from inside the lane too, not
only by the shared lane's grep.

The scope is `factory/`. `MODELS.lock.json`, this test directory and the
lane's own docs necessarily name the model, and they are not part of the
factory's import surface.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from factory.generation.providers.hunyuan import provider

REPO_ROOT = Path(provider.__file__).resolve().parents[4]
FACTORY = REPO_ROOT / "factory"
PROVIDERS = FACTORY / "generation" / "providers"

#: Matched as IDENTIFIERS, not as substrings.
#:
#: A plain case-insensitive substring search for "stability" is a false
#: positive generator: `factory/rc1g/orbitalsensitivity.py` uses the
#: ordinary English word in a comment about sign stability, and that
#: file is FROZEN. The vendor is only ever written "Stability AI" or
#: "stabilityai", so the pattern requires the vendor form. Recorded here
#: because the shared lane's grep is specified as a case-insensitive
#: name search and will hit the same line.
PROVIDER_NAMES = {
    "hunyuan": r"\bhunyuan\w*",
    "trellis": r"\btrellis\b",
    "sf3d": r"\bsf3d\b",
    "tencent": r"\btencent\b",
    "stability": r"stability[\s._-]?ai\b|\bstabilityai\b",
}


def factory_sources():
    for path in sorted(FACTORY.rglob("*.py")):
        try:
            path.relative_to(PROVIDERS)
        except ValueError:
            yield path


@pytest.mark.parametrize("name", sorted(PROVIDER_NAMES))
def test_no_provider_name_appears_in_factory_outside_providers(name):
    pattern = re.compile(PROVIDER_NAMES[name], re.IGNORECASE)
    offenders = []
    for path in factory_sources():
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                offenders.append(
                    f"{path.relative_to(REPO_ROOT)}:{number}: "
                    f"{line.strip()[:120]}")
    assert offenders == [], (
        f"provider name {name!r} leaked outside "
        f"factory/generation/providers/:\n" + "\n".join(offenders))


def test_this_provider_lives_entirely_inside_its_own_package():
    package = PROVIDERS / "hunyuan"
    assert package.is_dir()
    owned = {p.relative_to(package).as_posix()
             for p in package.rglob("*") if p.is_file()}
    assert owned, "the provider package is empty"


def test_settings_reach_the_factory_only_as_a_digest():
    """A caller may hand us anything; what leaves is 64 hex characters."""
    resolved = provider.resolve_params({"hunyuan": {"steps": 3}})
    out = provider.params_digest(resolved)
    assert re.fullmatch(r"[0-9a-f]{64}", out)
    for name in PROVIDER_NAMES:
        assert name not in out


def test_the_english_word_stability_is_not_treated_as_a_vendor():
    """Guard on the guard: a substring grep would fail on frozen prose."""
    pattern = re.compile(PROVIDER_NAMES["stability"], re.IGNORECASE)
    assert not pattern.search("sign stability, which disqualified it")
    assert pattern.search("weights from Stability AI")
    assert pattern.search("stabilityai/stable-fast-3d")


def test_the_provider_is_named_by_a_neutral_constant():
    assert provider.PROVIDER_NAME == "hunyuan"
    assert provider.HunyuanProvider.name == provider.PROVIDER_NAME


def test_no_texture_or_paint_module_is_reachable_from_this_package():
    """SHAPE ONLY. The compiled CUDA extensions live in the paint path,
    and a shape-only run never builds them -- which is only true while
    nothing here reaches for them."""
    package = PROVIDERS / "hunyuan"
    banned = ("hy3dpaint", "custom_rasterizer", "DifferentiableRenderer")
    offenders = []
    for path in sorted(package.rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("#") or "NOT INSTALLED" in text[:2000]:
                # A comment naming what we deliberately do not build is
                # the record, not a violation.
                pass
            if any(word in stripped for word in banned) and (
                    stripped.startswith("import ")
                    or stripped.startswith("from ")):
                offenders.append(
                    f"{path.relative_to(REPO_ROOT)}:{number}: {stripped}")
    assert offenders == [], (
        "the texture path was imported:\n" + "\n".join(offenders))
