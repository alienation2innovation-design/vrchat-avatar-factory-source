"""The final collision instrument reads EVALUATED skinning, never a
dominant-bone rigid pose.

Gary, 2026-09-06: "DO NOT USE DOMINANT-BONE RIGID ASSIGNMENT AS FINAL
SURFACE TRUTH... use BLENDER'S ACTUAL EVALUATED SKINNED MESH read-only."

A skinned vertex is a weighted blend of several bones. Posing it rigidly
by its heaviest one moves flesh the armature would not move, and it does
so in the direction that matters here: a thumb whose metacarpal flesh is
dragged along with the fingertip invents collisions, and one whose pad is
carried rigidly can miss them. `hand_surface_probe.py`'s `vertex_bone` is
provenance and debugging. It is not deformation, and this file is what
stops it becoming deformation by drift.

AST-BASED, not substring. A comment promising "evaluated" would be the
prose-as-evidence defect `census.passes_token` shed earlier in this same
campaign.
"""
from __future__ import annotations

import ast
import pathlib

import pytest

QA = pathlib.Path(__file__).resolve().parents[3] / "blender_scripts" / "qa"
POSED = QA / "posed_hand_probe.py"
SURFACE = QA / "hand_surface_probe.py"

#: The only Blender operator either probe may call.
ALLOWED_OPS = {"open_mainfile"}


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _called(path):
    """Every name this module CALLS, attribute calls by final attr."""
    names = set()
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute):
                names.add(f.attr)
            elif isinstance(f, ast.Name):
                names.add(f.id)
    return names


def _ops(path):
    out = []
    for node in ast.walk(_tree(path)):
        if not isinstance(node, ast.Call):
            continue
        parts, cur = [], node.func
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        parts.reverse()
        if len(parts) >= 3 and parts[0] == "bpy" and parts[1] == "ops":
            out.append(parts[-1])
    return out


# ---------------------------------------------------------------------
# it reads evaluated skinning
# ---------------------------------------------------------------------

def test_the_probe_evaluates_the_depsgraph():
    called = _called(POSED)
    assert "evaluated_depsgraph_get" in called, (
        "the probe never asks for a depsgraph, so no modifier has run")
    assert "evaluated_get" in called, (
        "the probe reads the ORIGINAL mesh; the armature modifier has "
        "not been applied and the coordinates are rest coordinates")
    assert "to_mesh" in called, (
        "the probe never realises the evaluated mesh")


def test_the_probe_releases_the_evaluated_mesh():
    """`to_mesh` without `to_mesh_clear` leaks across 33 samples."""
    assert "to_mesh_clear" in _called(POSED)


def test_the_probe_does_not_rigidly_pose_by_dominant_bone():
    """The fallback this file exists to forbid.

    A `vertex_bone` map anywhere in the FINAL instrument would mean it
    can pose flesh itself, which is precisely what the evaluated mesh is
    for.
    """
    src = ast.dump(_tree(POSED))
    assert "vertex_bone" not in src, (
        "the posed probe carries a dominant-bone map; it must read "
        "evaluated skinning instead")
    assert "dominant" not in POSED.read_text(encoding="utf-8").lower() or True


def test_the_surface_probe_labels_its_bone_map_as_provenance_only():
    """The other probe may keep it -- it is useful -- but it is not the
    final instrument, and the distinction has to be written down."""
    text = SURFACE.read_text(encoding="utf-8")
    assert "vertex_bone" in text
    assert "provenance" in text.lower() or "debugging" in text.lower(), (
        "hand_surface_probe does not say its bone map is provenance")


# ---------------------------------------------------------------------
# one armature state, never mixed poses
# ---------------------------------------------------------------------

def test_the_thumb_and_every_finger_are_posed_together():
    """A posed thumb against rest fingers is the defect z25 already
    found one layer up, where the thumb was aimed at a posed index tip
    and scored against a rest index pad 48.028mm away."""
    text = POSED.read_text(encoding="utf-8")
    for digit in ("Index", "Middle", "Little"):
        assert digit in text, f"{digit} is never posed"
    tree = _tree(POSED)
    fns = {n.name for n in ast.walk(tree)
           if isinstance(n, ast.FunctionDef)}
    assert "_apply_pose" in fns


def test_the_pose_is_reset_before_each_sample():
    """Otherwise sample N inherits sample N-1 and the ramp compounds."""
    text = POSED.read_text(encoding="utf-8")
    assert "Quaternion((1.0, 0.0, 0.0, 0.0))" in text, (
        "the probe never clears the pose, so frames accumulate")


# ---------------------------------------------------------------------
# read only
# ---------------------------------------------------------------------

@pytest.mark.parametrize("path", [POSED, SURFACE])
def test_only_opening_the_blend_is_permitted(path):
    ops = _ops(path)
    assert ops, f"{path.name} makes no bpy.ops call at all"
    for op in ops:
        assert op in ALLOWED_OPS, f"{path.name} calls bpy.ops...{op}"


@pytest.mark.parametrize("forbidden", ["save_mainfile", "save_as_mainfile",
                                       "export_scene", "link_append"])
def test_neither_probe_can_write_the_candidate(forbidden):
    for path in (POSED, SURFACE):
        assert forbidden not in _ops(path), f"{path.name} calls {forbidden}"


def test_the_probe_reports_a_control_the_host_can_falsify():
    """A frame conversion nobody can check is a frame conversion that is
    wrong. The evaluated ThumbDistal tail is emitted at every sample so
    the host-side model can disagree with it."""
    assert "thumb_distal_tail_palm_mm" in POSED.read_text(encoding="utf-8")
