"""The surface probe is a READ, and stays one.

z25 could not finish because two of the six conditions for a valid pinch
-- no palm penetration, no inter-digit collision -- are unmeasurable
host-side: `topology.analyse_self_intersections` needs faces and
positions, and the tree holds 51 thumb and 24 index pad vertices with no
faces at all.

`blender_scripts/qa/hand_surface_probe.py` closes that by exporting the
surfaces. It must never become an authoring lane: the capacity-1 writer
is not spent on this campaign until the evidence says B/D/E authoring is
required, and a probe that quietly gained a mutation would spend it
without anyone deciding to.

These tests are AST-based, not substring scans. A docstring saying "this
writes nothing" is exactly the prose-as-evidence defect `census.py` shed
earlier in this campaign.
"""
from __future__ import annotations

import ast
import pathlib

import pytest

PROBE = (pathlib.Path(__file__).resolve().parents[3]
         / "blender_scripts" / "qa" / "hand_surface_probe.py")

#: The only `bpy.ops` call a read probe may make.
ALLOWED_OPS = {"open_mainfile"}


def _tree():
    return ast.parse(PROBE.read_text(encoding="utf-8"))


def _ops_calls(tree):
    """Every `bpy.ops.<group>.<op>(...)` the module CALLS."""
    out = []
    for node in ast.walk(tree):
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
            out.append(".".join(parts))
    return out


def test_the_probe_exists_and_parses():
    assert PROBE.is_file()
    assert _tree() is not None


def test_the_only_blender_operator_is_opening_the_file():
    calls = _ops_calls(_tree())
    assert calls, "no bpy.ops call at all; the probe cannot open a blend"
    for call in calls:
        assert call.split(".")[-1] in ALLOWED_OPS, (
            f"{call} is not a read; this probe may not mutate")


@pytest.mark.parametrize("forbidden", [
    "save_mainfile", "save_as_mainfile", "export_scene", "write",
])
def test_no_save_or_export_operator_appears(forbidden):
    assert forbidden not in {c.split(".")[-1] for c in _ops_calls(_tree())}


def test_it_reuses_the_canonical_frame_rather_than_inventing_one():
    """The surfaces must land in the frame pad-coordinates.json uses.

    A second frame would put the pads and the surfaces in different
    spaces, which is the pose-mismatch defect z25 just spent a day
    finding, one layer down.
    """
    src = PROBE.read_text(encoding="utf-8")
    tree = _tree()
    called = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute):
                called.add(f.attr)
            elif isinstance(f, ast.Name):
                called.add(f.id)
    assert "palm_frame" in called, (
        "the probe does not call factory.motion.hand.palm_frame")
    assert "vertex_weights" in called, (
        "the probe does not reuse thumbprobe.vertex_weights")
    del src


def test_every_region_the_collision_check_needs_is_exported():
    """Palm included, because the palm is a VOLUME.

    z25 tried `min dot(vertex, PALM_N) > 0` as palm clearance and
    withdrew it: the Middle finger itself sits at N -6.356 to -11.420, so
    that test fails the hand's own fingers.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("_probe_src", PROBE)
    # the module imports bpy at top level, so read REGIONS from the AST
    tree = _tree()
    regions = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "REGIONS":
                    regions = {k.value for k in node.value.keys}
    assert regions is not None, "REGIONS is not a module-level literal"
    assert {"thumb", "index", "middle", "little", "palm"} <= regions
    del spec
