"""The audits: no Blender, no vendor name, and no call to the broken board.

Everything here is PARSED, never grepped. This package's docstrings
discuss `bpy`, `save_mainfile` and
`rc1g_challenger_render.build_boards` at length — that discussion is the
point of the discipline — and a textual count would report the warning
as the offence. The AST sees only imports and calls.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[3] / "factory" / "visualqa"
FACTORY = PACKAGE.parent
REPO = FACTORY.parent


def _sources() -> list[Path]:
    return sorted(p for p in PACKAGE.rglob("*.py")
                  if "__pycache__" not in p.parts)


def _trees():
    for path in _sources():
        yield path, ast.parse(path.read_text(encoding="utf-8"),
                              filename=str(path))


def _imported_modules(tree) -> set[str]:
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and \
                node.level == 0:
            found.add(node.module.split(".")[0])
    return found


def _called_names(tree) -> set[str]:
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            found.add(func.id)
        elif isinstance(func, ast.Attribute):
            found.add(func.attr)
    return found


def test_the_package_has_sources_to_audit():
    """An audit over an empty set passes vacuously."""
    assert len(_sources()) >= 8


def test_nothing_imports_bpy():
    """Z3 holds the capacity-1 Blender lease and is the only canonical
    geometry author for this wave. This package is host-side."""
    offenders = [str(p.relative_to(REPO)) for p, tree in _trees()
                 if "bpy" in _imported_modules(tree)
                 or "bmesh" in _imported_modules(tree)
                 or "mathutils" in _imported_modules(tree)]
    assert offenders == [], offenders


def test_no_blender_operator_is_ever_called():
    """Parsed, not grepped: `legs.json` and several docstrings name
    `save_mainfile` in prose, and a text search reports those."""
    forbidden = {"save_mainfile", "save_as_mainfile", "save_homefile",
                 "open_mainfile", "read_homefile"}
    offenders = []
    for path, tree in _trees():
        hit = forbidden & _called_names(tree)
        if hit:
            offenders.append((str(path.relative_to(REPO)), sorted(hit)))
    assert offenders == [], offenders


def test_the_broken_challenger_board_is_never_imported_or_called():
    """`rc1g_challenger_render.build_boards` carries a live unconditional
    off-by-one path join — `out.parent.parent` against `out.parent` — so
    the board is written and then the manifest indexing it raises. This
    module's docstring names it deliberately; the AST proves nothing
    calls it."""
    offenders = []
    for path, tree in _trees():
        modules = _imported_modules(tree)
        if "rc1g_challenger_render" in modules or \
                "blender_scripts" in modules:
            offenders.append(f"{path.name}: import")
        if "build_boards" in _called_names(tree):
            offenders.append(f"{path.name}: call to build_boards")
    assert offenders == [], offenders
    # and the warning is present in prose, which the AST cannot see
    text = (PACKAGE / "boards.py").read_text(encoding="utf-8")
    assert "rc1g_challenger_render" in text


def test_no_module_names_the_generation_vendor():
    """`tests/unit/generation_meshy/test_discipline.py` enforces provider
    neutrality over every `factory/**/*.py`, and the approved master's
    directory name carries the vendor. That is why the paths live in
    `data/legs.json` and are resolved through the source lock."""
    offenders = [str(p.relative_to(REPO)) for p in _sources()
                 if "meshy" in p.read_text(encoding="utf-8").lower()]
    assert offenders == [], offenders


def test_the_vendor_name_is_carried_in_data_where_it_belongs():
    """The neutrality rule is about Python, not about facts. Prove the
    fact survives somewhere, or the test above would pass on a package
    that had simply lost the path."""
    from factory.visualqa import legs
    resolved = legs.resolve_path(legs.by_id("approved_master"))
    assert resolved.suffix == ".blend"
    assert legs.by_id("approved_master")["source_lock_id"] == \
        "master_blend_0_1_0"


def test_no_third_party_dependency_beyond_numpy():
    """The installed set is numpy and trimesh; there is no Pillow, no
    OpenCV, no SciPy. A board composed with a library that is not there
    is a board nobody can reproduce."""
    allowed = {"__future__", "argparse", "ast", "collections", "copy",
               "dataclasses", "datetime", "enum", "functools", "hashlib",
               "itertools", "json", "math", "os", "pathlib", "re",
               "struct", "sys", "typing", "zlib", "numpy", "factory"}
    offenders = []
    for path, tree in _trees():
        extra = _imported_modules(tree) - allowed
        if extra:
            offenders.append((path.name, sorted(extra)))
    assert offenders == [], offenders


def test_nothing_writes_outside_an_explicitly_given_directory():
    """Every write in this package goes through a Path the caller
    supplied, or through the committed data file the extractor owns.
    Nothing may write into `builds/`, a sibling namespace, or a
    generation directory."""
    for path, tree in _trees():
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and \
                    isinstance(node.value, str):
                value = node.value
                assert not value.startswith("builds/_work/"), \
                    (path.name, value)
                assert "7.1.0-pc-shoulder-candidates" not in value, \
                    (path.name, value)
                assert "CURRENT-PC-MASTER" not in value, (path.name, value)


def test_no_module_claims_a_visual_approval():
    """The one thing this package must never grow."""
    banned = ("visual approval is recorded", "gary approves",
              "approved by this package", "ready for a headset")
    for path in _sources():
        text = path.read_text(encoding="utf-8").lower()
        for phrase in banned:
            assert phrase not in text, (path.name, phrase)


def test_every_module_declares_what_it_exports():
    for path, tree in _trees():
        if path.name in ("__main__.py",):
            continue
        names = {t.id for node in ast.walk(tree)
                 if isinstance(node, ast.Assign)
                 for t in node.targets if isinstance(t, ast.Name)}
        assert "__all__" in names, path.name


@pytest.mark.parametrize("module", ["contracts", "cameraplan", "regions",
                                    "gaps", "legs", "plan", "boards",
                                    "packet"])
def test_every_module_carries_a_docstring_that_says_why(module):
    tree = ast.parse((PACKAGE / f"{module}.py").read_text(encoding="utf-8"))
    doc = ast.get_docstring(tree)
    assert doc and len(doc) > 200, module


def test_the_packaging_gap_is_either_closed_or_written_down():
    """`factory.visualqa` must be listed in `[tool.setuptools] packages`.

    pyproject.toml explicitly warns that subpackages are enumerated by
    hand and that "one that is missing is INVISIBLE to an installed (or
    editable) build while still importing fine from the repo root —
    which is exactly how `factory.generation` shipped in wave N1 without
    anyone noticing".

    This lane does not own `pyproject.toml`, so it cannot close the gap.
    The test is an either/or rather than a hard red for that reason: it
    passes once the Lead adds the line, and until then it holds the
    requirement in the lane's own committed report where the Lead will
    actually read it. What it will NOT allow is the requirement
    disappearing from both places.
    """
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    if '"factory.visualqa"' in pyproject:
        return
    report = (REPO / "docs" / "r14" / "ZYVRAX-VISUAL-QA.md").read_text(
        encoding="utf-8")
    assert "factory.visualqa" in report and "pyproject" in report, (
        "factory.visualqa is not in pyproject's package list and the "
        "lane report does not say so. An unlisted subpackage imports "
        "fine from the repo root and is invisible to an installed "
        "build.")


def test_the_committed_data_files_are_utf8_json_with_lf_endings():
    """A whole-file diff means line endings were rewritten."""
    import json
    for name in ("z2r-camera-plan.json", "legs.json"):
        raw = (PACKAGE / "data" / name).read_bytes()
        assert b"\r\n" not in raw, name
        json.loads(raw.decode("utf-8"))
