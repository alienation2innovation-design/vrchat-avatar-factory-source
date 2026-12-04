"""The distribution's package list must match what is actually on disk.

WHY THIS TEST EXISTS, measured rather than hypothetical: wave N1 added
`factory/generation/` — seven modules and two provider subpackages —
and nobody added it to `[tool.setuptools] packages`. Nothing failed.
Every test kept passing, every import kept working, because pytest and
every developer run resolve `factory` from the repository root, where
the directory is simply *there*.

The omission is only visible in an INSTALLED build, editable or not:
setuptools copies the listed packages and silently drops the rest, so
`import factory.generation` fails on a machine that pip-installed this
project. That is a class of defect that cannot be caught by importing
things — the repo-root path always wins — so it is caught by comparing
two lists instead.

The rule: every directory under `factory/` that carries an
`__init__.py` IS a package and MUST be declared. A directory without
one is deliberately not a package (the hunyuan `runtime/` scripts,
which belong to an isolated interpreter and must never be importable
here; `rc1g/data/`, which is data) and must NOT be declared.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"
FACTORY = REPO_ROOT / "factory"


def _declared_packages() -> list[str]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    return data["tool"]["setuptools"]["packages"]


def _real_packages() -> set[str]:
    """Every importable package under factory/, by dotted name."""
    found = set()
    for init in FACTORY.rglob("__init__.py"):
        rel = init.parent.relative_to(REPO_ROOT)
        found.add(".".join(rel.parts))
    return found


def test_every_real_package_is_declared():
    missing = sorted(_real_packages() - set(_declared_packages()))
    assert not missing, (
        "these packages exist on disk but are absent from "
        "[tool.setuptools] packages, so an installed build would not "
        "ship them: " + ", ".join(missing))


def test_no_declared_package_is_missing_from_disk():
    ghosts = sorted(set(_declared_packages()) - _real_packages())
    assert not ghosts, (
        "these packages are declared but have no __init__.py on disk: "
        + ", ".join(ghosts))


def test_generation_is_declared():
    """The specific regression, named so a failure reads plainly."""
    declared = set(_declared_packages())
    for name in ("factory.generation",
                 "factory.generation.providers",
                 "factory.generation.providers.fixture",
                 "factory.generation.providers.hunyuan"):
        assert name in declared, f"{name} is not in the package list"


def test_hunyuan_runtime_is_not_a_package():
    """It must stay unimportable from the factory interpreter.

    Those scripts run under the isolated venv that owns torch. If they
    ever became a package, `import ...runtime.generate` would succeed
    here and pull torch into the factory's interpreter — the one thing
    the provider's whole subprocess design exists to prevent.
    """
    runtime = FACTORY / "generation" / "providers" / "hunyuan" / "runtime"
    assert runtime.is_dir(), "the runtime script directory has moved"
    assert not (runtime / "__init__.py").exists(), (
        "hunyuan/runtime/ must NOT be a package")
    assert ("factory.generation.providers.hunyuan.runtime"
            not in set(_declared_packages()))


# --- package-data ----------------------------------------------------
#
# Declaring a package ships its .py files and NOTHING else. The tests
# above prove every package is declared; they say nothing about the 32
# non-Python files that live INSIDE those packages, and an installed
# build drops every one of them by default.
#
# That is the same defect as a missing package, one level down, and it
# is worse where it lands: `factory/rc1g/data/pixel_targets.json` and
# `data/reference_masks/*` ARE the reference-authority mechanism. An
# installed build without them imports `factory.rc1g` perfectly well
# and then cannot find the artwork the module exists to enforce — a
# gate that reports UNMEASURED because its evidence was never copied.


def _package_data() -> dict[str, list[str]]:
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    return data["tool"]["setuptools"].get("package-data", {})


def _data_files_on_disk() -> set[Path]:
    """Every non-Python file inside factory/, which is what ships or not."""
    return {p for p in FACTORY.rglob("*")
            if p.is_file() and p.suffix not in (".py", ".pyc")}


def _files_covered_by_package_data() -> set[Path]:
    covered: set[Path] = set()
    for pkg, patterns in _package_data().items():
        base = REPO_ROOT / Path(*pkg.split("."))
        for pattern in patterns:
            covered |= {p for p in base.glob(pattern) if p.is_file()}
    return covered


def test_every_data_file_inside_a_package_is_declared():
    uncovered = sorted(
        str(p.relative_to(REPO_ROOT)).replace("\\", "/")
        for p in _data_files_on_disk() - _files_covered_by_package_data())
    assert not uncovered, (
        "these files live inside a declared package but match no "
        "[tool.setuptools.package-data] pattern, so an installed build "
        "would not ship them: " + ", ".join(uncovered))


def test_package_data_declares_no_package_that_is_not_declared():
    """A pattern under an undeclared package ships nothing at all."""
    declared = set(_declared_packages())
    stray = sorted(set(_package_data()) - declared)
    assert not stray, (
        "package-data names packages absent from the packages list, so "
        "the patterns are inert: " + ", ".join(stray))


def test_the_reference_masks_are_covered():
    """The specific regression, named so a failure reads plainly.

    Reference authority is the thing this whole campaign is about. If
    these stop shipping, `_gate_eligible()` loses its evidence and the
    failure surfaces as a quiet UNMEASURED rather than an ImportError.
    """
    covered = _files_covered_by_package_data()
    for name in ("data/pixel_targets.json",
                 "data/reference_masks/sheet_front_subject.png",
                 "data/reference_masks/sheet_front_below_neck.png"):
        path = FACTORY / "rc1g" / name
        assert path.exists(), f"{name} has moved; update this test"
        assert path in covered, f"{name} is not covered by package-data"
