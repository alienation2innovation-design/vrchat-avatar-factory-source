"""AT-M1A-BODY — welded topology, fixed topology hash, exact height,
symmetry, and weight invariants across the whole schema-bound parameter
space (pure math, no Blender)."""

from __future__ import annotations

import pytest

from builder.v2 import body_mesh, mesh_checks
from builder.v2.skeleton2 import BONE_NAMES_V2, UNWEIGHTED_BONES_M1A
from builder.v2.weights import MAX_INFLUENCES

NEUTRAL = {
    "height_m": 1.70,
    "head_scale": 1.0,
    "shoulder_width": 1.0,
    "chest": 1.0,
    "waist": 1.0,
    "hip_width": 1.0,
    "arm_length": 1.0,
    "leg_length": 1.0,
    "build": "average",
    "figure": "androgynous",
}

# Schema 0.2.0 numeric bounds (kept in sync with the schema by
# test_schema_0_2_0.test_bounds_match_body_sweep).
BOUNDS = {
    "height_m": (0.5, 2.5),
    "head_scale": (0.5, 2.0),
    "shoulder_width": (0.5, 1.6),
    "chest": (0.5, 1.6),
    "waist": (0.5, 1.6),
    "hip_width": (0.5, 1.6),
    "arm_length": (0.7, 1.3),
    "leg_length": (0.7, 1.3),
}


def sweep_bodies():
    """Corner-heavy deterministic sweep of the parameter space."""
    bodies = []
    for figure in ("feminine", "masculine", "androgynous"):
        for build in ("slim", "average", "broad"):
            bodies.append({**NEUTRAL, "figure": figure, "build": build})
    for key, (low, high) in BOUNDS.items():
        bodies.append({**NEUTRAL, key: low})
        bodies.append({**NEUTRAL, key: high})
    bodies.append({**NEUTRAL, **{k: v[0] for k, v in BOUNDS.items()}})
    bodies.append({**NEUTRAL, **{k: v[1] for k, v in BOUNDS.items()}})
    bodies.append(
        {**NEUTRAL, "figure": "feminine", "build": "slim",
         **{k: v[0] for k, v in BOUNDS.items()}}
    )
    bodies.append(
        {**NEUTRAL, "figure": "masculine", "build": "broad",
         **{k: v[1] for k, v in BOUNDS.items()}}
    )
    return bodies


@pytest.fixture(scope="module")
def neutral_result():
    return body_mesh.build_body_mesh(NEUTRAL)


def test_welded_topology_checks_pass_across_parameter_space(neutral_result):
    reference_hash = neutral_result["topology_hash"]
    for body in sweep_bodies():
        result = body_mesh.build_body_mesh(body)
        # Fixed topology: parameters move vertices, never change structure.
        assert result["topology_hash"] == reference_hash, body
        assert result["counts"] == neutral_result["counts"], body
        checks = mesh_checks.validate_body_mesh(result["verts"], result["faces"])
        failed = [c for c in checks if not c["ok"]]
        assert failed == [], (body, failed)


def test_exact_height_and_grounded_soles():
    for body in sweep_bodies():
        result = body_mesh.build_body_mesh(body)
        top = max(v[2] for v in result["verts"])
        bottom = min(v[2] for v in result["verts"])
        assert top == pytest.approx(body["height_m"], abs=1e-9)
        assert bottom == pytest.approx(0.0, abs=1e-9)


def test_x_mirror_symmetry(neutral_result):
    verts = neutral_result["verts"]
    mirrored = sorted((round(-v[0], 9), round(v[1], 9), round(v[2], 9)) for v in verts)
    original = sorted((round(v[0], 9), round(v[1], 9), round(v[2], 9)) for v in verts)
    assert mirrored == original


def test_weights_invariants_across_parameter_space():
    bone_set = set(BONE_NAMES_V2)
    for body in sweep_bodies():
        result = body_mesh.build_body_mesh(body)
        for weights in result["weights"]:
            assert weights, "vertex with no weights"
            assert sum(weights.values()) == pytest.approx(1.0, abs=1e-9)
            assert len(weights) <= MAX_INFLUENCES
            assert all(v > 0.0 for v in weights.values())
            assert set(weights) <= bone_set
            assert not (set(weights) & UNWEIGHTED_BONES_M1A)


def test_toes_are_weighted(neutral_result):
    used = {bone for weights in neutral_result["weights"] for bone in weights}
    assert "Toe.L" in used and "Toe.R" in used


def test_weights_are_x_mirror_symmetric(neutral_result):
    def mirror_name(bone):
        if bone.endswith(".L"):
            return bone[:-2] + ".R"
        if bone.endswith(".R"):
            return bone[:-2] + ".L"
        return bone

    keyed = {}
    for vert, weights in zip(neutral_result["verts"], neutral_result["weights"]):
        keyed[(round(vert[0], 6), round(vert[1], 6), round(vert[2], 6))] = weights
    for (x, y, z), weights in keyed.items():
        mirror = keyed[(round(-x, 6), y, z)]
        expected = {mirror_name(b): w for b, w in weights.items()}
        assert set(expected) == set(mirror)
        for bone, value in expected.items():
            assert mirror[bone] == pytest.approx(value, abs=1e-9)


def test_build_is_deterministic(neutral_result):
    again = body_mesh.build_body_mesh(dict(NEUTRAL))
    assert again["verts"] == neutral_result["verts"]
    assert again["faces"] == neutral_result["faces"]
    assert again["weights"] == neutral_result["weights"]
    assert again["topology_hash"] == neutral_result["topology_hash"]


def test_triangle_budget_headroom(neutral_result):
    triangles = sum(len(f) - 2 for f in neutral_result["faces"])
    assert 0 < triangles < 70000


def test_neck_interface_is_declared(neutral_result):
    assert neutral_result["neck_interface"]["neck_interface_plane"] == 11


def test_cage_itself_is_welded_before_subdivision(neutral_result):
    assert neutral_result["counts"]["cage_faces"] * 16 == neutral_result["counts"]["faces"]
