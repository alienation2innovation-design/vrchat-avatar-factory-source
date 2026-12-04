"""What this module reuses, what it must not call, and what it must not
name.

Three separate hazards, each of which has already cost this project
time:

1. reimplementing the frozen import/normalize/measure path instead of
   importing it;
2. calling `rc1g_challenger_render.build_boards`, which carries a live
   unconditional `out.parent` / `out.parent.parent` join defect and is
   hard-wired to the procedural head through `AF_RC1_FELINE_REGION_DIR`;
3. naming a generation provider outside its own package.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from afgen_review_board_support import (RB, parsed_module,
                                        source_lines)


def _imported(module) -> set:
    names = set()
    for node in ast.walk(parsed_module(module)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}"
                         for alias in node.names)
    return names


# ---------------------------------------------------------------------
# Reuse, not reimplementation
# ---------------------------------------------------------------------


def test_the_frozen_module_is_imported_and_not_copied(module, frozen):
    assert "afgen_candidate_render" in _imported(module)
    for name in module.REUSED_PUBLIC_NAMES:
        attribute = name.split(".", 1)[1]
        assert hasattr(frozen, attribute), name


def test_the_measurement_path_is_the_frozen_one(module, frozen,
                                                accepted,
                                                fixture_column):
    """`framing_under` must be the frozen `framing_report` with the
    camera's provenance attached, not a second opinion about what
    'in frame' means."""
    record = accepted["sheet_front"]
    mine = module.framing_under(record, fixture_column["verts"])
    theirs = frozen.framing_report(record, fixture_column["verts"])
    for key, value in theirs.items():
        assert mine[key] == value


def test_the_defective_wave_g_renderer_is_never_called(module):
    """It joins `out.parent` / `out.parent.parent` unconditionally and
    resolves its region set at import time.

    Read as CODE. A substring search would fail here for the right
    reason and the wrong result: the module's own
    `DELIBERATELY_NOT_DONE` says in plain English that it does not call
    `build_boards`, and a text scan cannot tell that sentence from the
    call it forbids.
    """
    imported = _imported(module)
    assert not any("rc1g_challenger_render" in name
                   for name in imported)
    assert not any("rc1g_render_review" in name for name in imported)

    tree = parsed_module(module)
    called = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        called.add(func.attr if isinstance(func, ast.Attribute)
                   else func.id if isinstance(func, ast.Name) else "")
    assert "build_boards" not in called

    referenced = {node.id for node in ast.walk(tree)
                  if isinstance(node, ast.Name)}
    referenced |= {node.attr for node in ast.walk(tree)
                   if isinstance(node, ast.Attribute)}
    assert "AF_RC1_FELINE_REGION_DIR" not in referenced
    assert "environ" not in referenced and "getenv" not in referenced


def test_no_attribute_chain_repeats_the_parent_parent_defect(module):
    chains = set()
    for node in ast.walk(parsed_module(module)):
        if not isinstance(node, ast.Attribute):
            continue
        parts, current = [], node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
            chains.add(".".join(reversed(parts)))
    assert not any(chain.endswith("parent.parent") for chain in chains)


def test_the_geometry_modules_are_never_imported(module):
    """This lane changes no geometry. It cannot import the thing it is
    forbidden to change."""
    imported = _imported(module)
    for forbidden in ("factory.rc1g.regions", "factory.rc1g.head",
                      "blender_scripts.builder"):
        assert not any(name.startswith(forbidden) for name in imported)


# ---------------------------------------------------------------------
# Provider neutrality
# ---------------------------------------------------------------------


def _provider_patterns():
    """The frozen list, imported rather than restated, so shortening it
    is not something this test can be used to hide."""
    import neutrality

    return neutrality.PROVIDER_PATTERNS


def test_no_provider_is_named_anywhere_in_this_module(module):
    """N2's version carried exactly one provider name, inside the
    hard-wired candidate table, because that was the on-disk directory
    of a prior lane's build artifact. N3 moved the candidate paths into
    a runtime manifest, which removed the last mention -- so the
    exemption is gone and the rule is now absolute."""
    offenders = []
    for number, line in enumerate(source_lines(module), start=1):
        for name, pattern in _provider_patterns().items():
            if re.search(pattern, line, re.IGNORECASE):
                offenders.append((number, name, line.strip()))
    assert offenders == []


def test_the_neutrality_scan_is_not_vacuous(module):
    """Positive control. A pattern set that matched nothing would make
    the test above pass for the wrong reason, so it is proved against a
    planted line that a real leak would look like."""
    planted = ("_ROOT = Path('builds/_agents/afgen-runtime-"
               "hunyuan/candidates')")
    assert any(re.search(pattern, planted, re.IGNORECASE)
               for pattern in _provider_patterns().values())
    assert len(_provider_patterns()) >= 5


def test_the_candidate_table_is_no_longer_a_constant(module):
    """The N2 defect, stated as a property of the source: there is no
    module-level candidate tuple to point at anything, because the
    candidates arrive as an argument."""
    names = set()
    for node in parsed_module(module).body:
        for target in getattr(node, "targets", []):
            if isinstance(target, ast.Name):
                names.add(target.id)
    assert "OPTIONAL_N1_CANDIDATES" not in names
    assert "_N1_ROOT" not in names
    assert "CANDIDATE_MANIFEST_SCHEMA" in names

    signature = module.run.__code__.co_varnames[
        :module.run.__code__.co_argcount
        + module.run.__code__.co_kwonlyargcount]
    assert "candidates" in signature


def test_generator_facts_come_from_the_record_not_from_this_module(
        module):
    """A board reads the provider, the model key and the licence key
    out of the candidate's own record. None of them is a constant
    here."""
    source = Path(module.__file__).read_text(encoding="utf-8")
    for field in ('record.get("provider")', 'record.get("model_key")',
                  'record.get("licence_key")'):
        assert field in source


# ---------------------------------------------------------------------
# The rights record travels intact
# ---------------------------------------------------------------------


def test_the_two_rights_gates_are_never_compressed_into_one(module):
    rights = module.RIGHTS
    assert rights["neural_reconstruction_authorization"] == \
        "allowed from owned project reference"
    assert rights["commercial_use_cleared"] is False
    assert "LB-17" in rights["commercial_clearance"]
    assert "never overrides an originality constraint" in \
        rights["originality_note"]


def test_neural_output_is_never_called_deterministic(module):
    source = Path(module.__file__).read_text(encoding="utf-8")
    for phrase in ("deterministic neural", "neural output is "
                                           "deterministic"):
        assert phrase not in source.lower()


@pytest.mark.parametrize("band", list(RB.BAND_ORDER))
def test_every_camera_band_explains_itself(module, band):
    note = module.CAMERA_PROVENANCE[band]
    if band == module.BAND_ACCEPTED:
        assert "pose_cameras.json" in note
        assert "No camera was fitted" in note
    else:
        assert "DERIVED HERE" in note
        assert "NOT AN ACCEPTED CAMERA" in note
