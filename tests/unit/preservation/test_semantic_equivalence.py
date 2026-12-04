"""`compare()` is a pure function on two snapshots, so it runs in CI.

The live controls are stronger evidence and they need Blender: identical
files gave EQUIVALENT with 0.0mm, and the 431mm vs 495mm Set B arms gave
DIFFERENT with 151 findings and a 62.5mm worst delta on both vertices
and bones. These tests pin the logic that produced those verdicts.
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
MODULE = REPO_ROOT / "blender_scripts" / "qa" / "semantic_equivalence.py"


@pytest.fixture(scope="module")
def se():
    """Import the module WITHOUT bpy by stubbing it -- `compare` and
    `_worst_point_delta` never touch Blender."""
    import sys
    import types
    stub = types.ModuleType("bpy")
    sys.modules.setdefault("bpy", stub)
    spec = importlib.util.spec_from_file_location("semantic_equivalence",
                                                  MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def snap(verts=((0.0, 0.0, 0.0),), weights=None, keys=None, bones=None):
    return {
        "meshes": {"Body": {
            "vertices": len(verts), "edges": 0, "polygons": 0,
            "loops": 0, "vertex_groups": ["Arm"], "materials": ["M"],
            "_verts": list(verts),
            "_weights": weights if weights is not None
                        else [[("Arm", 1.0)]] * len(verts),
            "_shape_keys": keys or {},
        }},
        "armatures": {"Rig": {"bones": bones or {}, "count": 0}},
        "objects": {"Body": {"type": "MESH", "matrix_world": []}},
    }


def test_identical_snapshots_are_equivalent(se):
    result = se.compare(snap(), snap())
    assert result["equivalent"] is True
    assert result["finding_count"] == 0
    assert result["worst_vertex_delta_mm"] == 0.0


def test_a_moved_vertex_is_reported_in_millimetres(se):
    result = se.compare(snap(verts=[(0.0, 0.0, 0.0)]),
                        snap(verts=[(0.0625, 0.0, 0.0)]))
    assert result["equivalent"] is False
    assert result["worst_vertex_delta_mm"] == pytest.approx(62.5)
    assert result["findings"][0]["kind"] == "vertex_position"


def test_a_topology_change_is_caught(se):
    a, b = snap(), snap()
    b["meshes"]["Body"]["polygons"] = 7
    kinds = {f["kind"] for f in se.compare(a, b)["findings"]}
    assert "topology" in kinds


def test_a_weight_change_is_caught(se):
    """The arms got ARMATURE_AUTO and nobody compared."""
    a = snap(weights=[[("Arm", 1.0)]])
    b = snap(weights=[[("Arm", 0.5), ("Chest", 0.5)]])
    kinds = {f["kind"] for f in se.compare(a, b)["findings"]}
    assert "weights" in kinds


def test_a_shape_key_that_did_not_travel_is_caught(se):
    """62 blocks store ABSOLUTE positions; a base moved without them
    snaps back the moment an expression fires."""
    a = snap(keys={"jawOpen": [(0.0, 0.0, 0.0)]})
    b = snap(keys={"jawOpen": [(0.01, 0.0, 0.0)]})
    findings = se.compare(a, b)["findings"]
    assert any(f["kind"] == "shape_key_position" for f in findings)


def test_a_dropped_shape_key_is_caught(se):
    a = snap(keys={"jawOpen": [(0.0, 0.0, 0.0)]})
    b = snap(keys={})
    kinds = {f["kind"] for f in se.compare(a, b)["findings"]}
    assert "shape_key_set" in kinds


def test_a_rest_frame_twist_is_caught_even_when_head_and_tail_agree(se):
    """THE roll class. `region_freeze` is blind to it: bone DIRECTIONS
    rotate while positions stay, and vertex checks never see it."""
    bone = {"head": (0.0, 0.0, 0.0), "tail": (0.0, 0.0, 1.0),
            "parent": None, "matrix": [(1, 0, 0, 0)]}
    twisted = dict(bone, matrix=[(0, 1, 0, 0)])
    result = se.compare(snap(bones={"UpperArm": bone}),
                        snap(bones={"UpperArm": twisted}))
    kinds = {f["kind"] for f in result["findings"]}
    assert "bone_matrix" in kinds
    assert result["worst_bone_delta_mm"] == 0.0, \
        "positions agree; only the rest frame moved -- which is the point"


def test_a_material_change_is_caught(se):
    a, b = snap(), snap()
    b["meshes"]["Body"]["materials"] = ["Other"]
    kinds = {f["kind"] for f in se.compare(a, b)["findings"]}
    assert "materials" in kinds


def test_the_epsilon_is_tiny_enough_to_be_meaningless(se):
    """It exists to absorb float printing, not real movement. A
    control-plane refactor should produce EXACTLY zero."""
    assert se.EPSILON_MM <= 1e-5
