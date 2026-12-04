"""LB-2R1 — the head-correction candidates.

Gary rejected the LB-2 head at the visual gate for its PROPORTIONS.
These tests hold the correction to that finding: each candidate must
demonstrably fix what was wrong, must not touch a contract the
engineering gate already validated, and must stay a pure vector over
one shared engine (no per-candidate geometry code).
"""

from __future__ import annotations

import pytest

from builder.v2 import (
    beeruz_assembly,
    feline_head,
    head_presets,
    mesh_checks,
)

REJECTED = feline_head.PARAMS_1_0_0["_measured"]


@pytest.fixture(scope="module")
def built():
    return {name: beeruz_assembly.build_beeruz_avatar(
        head_params=head_presets.resolve(name), with_weights=False)
        for name in head_presets.CANDIDATE_ORDER}


def _measure(avatar):
    head = avatar["head"]
    verts = head["verts"]
    centroid = avatar["interface"]["centroid"]
    skull = [verts[i] for row in head["grid_rows"] for i in row
             if i is not None]
    ys = [v[1] for v in skull]
    xs = [v[0] for v in skull]
    ear = head["metadata"]["ears"]["L"]
    shell = [verts[i] for ring in ear["shell_rings"] for i in ring]
    ear_w = max(v[0] for v in shell) - min(v[0] for v in shell)
    ear_h = max(v[2] for v in shell) - min(v[2] for v in shell)
    rear = (max(ys) - centroid[1]) * 1000.0
    front = (centroid[1] - min(ys)) * 1000.0
    return {"rear_mm": rear, "front_mm": front, "ratio": rear / front,
            "face_width_mm": (max(xs) - min(xs)) * 1000.0,
            "ear_w_mm": ear_w * 1000.0, "ear_h_mm": ear_h * 1000.0,
            "ear_h_over_w": ear_h / ear_w,
            "ear_thickness_mm": (max(v[1] for v in shell)
                                 - min(v[1] for v in shell)) * 1000.0}


def test_versions_and_freeze_status():
    assert (head_presets.HEAD_PRESETS_VERSION
            == "lb2r1-head-candidates-1.0.0")
    assert head_presets.MILESTONE == "LB-2R1"
    assert "FROZEN" in head_presets.FREEZE_STATUS
    assert "NO candidate preselected" in head_presets.FREEZE_STATUS
    assert len(head_presets.CANDIDATE_ORDER) == 3


def test_design_rules_all_pass():
    failing = [c for c in head_presets.validate_candidates()
               if not c["ok"]]
    assert failing == []


def test_rejected_baseline_is_recorded():
    """The head Gary rejected stays on the record, with its measured
    numbers, so the correction is auditable rather than folklore."""
    rejected = feline_head.PARAMS_1_0_0
    assert "REJECTED by Gary" in rejected["_verdict"]
    assert rejected["_measured"]["rear_front_ratio"] == 1.41
    assert rejected["_measured"]["ear_h_over_w"] == 1.85


def test_candidates_are_pure_vectors_over_one_engine():
    """No candidate may introduce a parameter the engine does not
    already define — that would be per-candidate geometry code."""
    for name in head_presets.CANDIDATE_ORDER:
        resolved = head_presets.resolve(name)
        assert set(resolved) == set(feline_head.PARAMS)
        assert head_presets.overrides(name)


def test_unknown_candidate_is_refused():
    with pytest.raises(head_presets.HeadPresetError):
        head_presets.resolve("lb2r1_d_secret_winner")


# ---------------------------------------------------------------------------
# The corrections Gary's findings demand, measured on real geometry
# ---------------------------------------------------------------------------

def test_rear_capsule_is_gone(built):
    for name, avatar in built.items():
        m = _measure(avatar)
        assert m["rear_mm"] <= REJECTED["rear_depth_mm"] * 0.85, name
        assert m["ratio"] <= 1.15, (name, m["ratio"])


def test_face_is_wider_and_muzzle_projects_more(built):
    for name, avatar in built.items():
        m = _measure(avatar)
        assert m["face_width_mm"] >= 177.6 * 1.08, name
        assert m["front_mm"] >= REJECTED["front_depth_mm"] * 1.08, name


def test_ears_are_shorter_wider_and_not_blades(built):
    for name, avatar in built.items():
        m = _measure(avatar)
        assert m["ear_h_mm"] <= REJECTED["ear_h_mm"] * 0.86, name
        assert m["ear_w_mm"] >= REJECTED["ear_w_mm"] * 1.15, name
        assert m["ear_h_over_w"] <= 1.45, (name, m["ear_h_over_w"])
        # a flattened blade with no volume shades badly and is fragile
        assert m["ear_thickness_mm"] >= 12.0, name


def test_every_candidate_keeps_the_validated_contracts(built):
    """The correction may reshape anything above the weld, but the
    contracts the engineering gate already passed are not negotiable."""
    for name, avatar in built.items():
        weld = beeruz_assembly.weld_report(avatar)
        assert weld["worst_ring_delta_m"] == 0.0, name
        assert weld["shared_vertices"] == 54, name
        assert weld["duplicated_vertices"] == 0, name
        assert beeruz_assembly.symmetry_violations(avatar) == [], name
        checks = {c["name"]: c["ok"] for c in
                  mesh_checks.validate_body_mesh(avatar["verts"],
                                                 avatar["faces"])}
        for check in ("single_connected_component",
                      "declared_boundary_edges", "manifold_edges",
                      "consistent_winding", "no_duplicate_vertices",
                      "no_zero_area_faces", "positive_signed_volume"):
            assert checks[check], (name, check)


def test_locked_contracts_are_untouched():
    for name in head_presets.CANDIDATE_ORDER:
        resolved = head_presets.resolve(name)
        for field in head_presets.LOCKED_FIELDS:
            assert resolved[field] == feline_head.PARAMS[field], (
                name, field)


def test_s4_and_oral_readiness_survive_the_correction(built):
    for name, avatar in built.items():
        readiness = beeruz_assembly.readiness_report(avatar)
        for side in ("L", "R"):
            eye = readiness["s4_eyes"][side]
            assert eye["aperture_vertex_count"] >= 8, name
            assert eye["socket_depth_m"] > 0.0
            assert eye["reserved_eye_radius_m"] > 0.0
        mouth = readiness["visemes"]
        assert mouth["lip_vertex_count"] >= 8, name
        assert mouth["cavity_depth_m"] > 0.0, name
        assert (mouth["corner_left"][0] == -mouth["corner_right"][0])
        for side in ("L", "R"):
            ear = readiness["ears"][side]
            assert len(ear["pierce_anchor_vertices"]) == 3, name
        assert readiness["skeleton"]["auxiliary_bones"].startswith(
            "NONE")


def test_candidates_are_deterministic():
    for name in head_presets.CANDIDATE_ORDER:
        params = head_presets.resolve(name)
        first = beeruz_assembly.build_beeruz_avatar(
            head_params=params, with_weights=False)
        second = beeruz_assembly.build_beeruz_avatar(
            head_params=params, with_weights=False)
        assert first["verts"] == second["verts"], name
        assert first["faces"] == second["faces"], name


def test_candidates_are_visually_distinct(built):
    """Three candidates that measure the same are not a choice."""
    metrics = {name: _measure(a) for name, a in built.items()}
    names = list(metrics)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            differing = [k for k in metrics[a]
                         if abs(metrics[a][k] - metrics[b][k]) > 1.0]
            assert len(differing) >= 3, (a, b, differing)


def test_no_candidate_is_preselected():
    assert not hasattr(head_presets, "APPROVED_HEAD")
    assert not hasattr(head_presets, "WINNER")
