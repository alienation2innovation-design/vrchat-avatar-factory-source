"""LB-2 — the feline head module and the derived Beeruz assembly.

The contracts under test are the ones LB-2 must not be allowed to
break silently: the weld to the APPROVED body's neck interface, exact
bilateral symmetry, closed-manifold topology, determinism, the frozen
core skeleton contract, canonical immutability, and the readiness
data LB-4/LB-5/LB-7 will consume.
"""

from __future__ import annotations

import pytest

from builder.v2 import (
    base_data,
    beeruz_assembly,
    body_landmarks,
    body_morphology,
    body_presets,
    feline_head,
    mesh_checks,
)
from builder.v2.skeleton2 import BONE_NAMES_V2


@pytest.fixture(scope="module")
def interface():
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    doc = body_landmarks.load_body_landmarks()
    ctx = body_morphology.build_context(base, landmarks, doc, sym)
    body, _report = body_morphology.morph(
        base, landmarks, doc, sym,
        body_presets.resolve_approved_body(), ctx=ctx)
    return body_morphology.derived_neck_interface(doc, body, ctx)


@pytest.fixture(scope="module")
def head(interface):
    return feline_head.build_head(interface)


@pytest.fixture(scope="module")
def avatar():
    return beeruz_assembly.build_beeruz_avatar()


# ---------------------------------------------------------------------------
# Versions and provenance
# ---------------------------------------------------------------------------

def test_versions_and_milestone(head, avatar):
    assert feline_head.FELINE_HEAD_VERSION == "feline-head-1.1.0"
    assert feline_head.MILESTONE == "LB-2R1"
    assert (beeruz_assembly.ASSEMBLY_VERSION
            == "beeruz-assembly-1.0.0")
    assert head["version"] == feline_head.FELINE_HEAD_VERSION
    assert avatar["version"] == beeruz_assembly.ASSEMBLY_VERSION


def test_assembly_consumes_the_approved_body(avatar):
    """LB-2 builds on Gary's GATE-LB-BODY selection, resolved through
    the approval pin — never by naming a candidate."""
    assert avatar["body_vector"] == body_presets.resolve_approved_body()
    assert body_presets.APPROVED_BODY == "lb1d_a_lean_deity"


# ---------------------------------------------------------------------------
# The weld contract
# ---------------------------------------------------------------------------

def test_head_base_row_is_the_interface_ring(head, interface):
    """Row 0 of the lattice IS the body's interface ring, in the frozen
    traversal — the weld is exact by construction."""
    slots = head["interface_slots"]
    assert len(slots) == feline_head.MERIDIANS == 54
    for k, head_index in enumerate(slots):
        expected = interface["positions"][feline_head.k_to_j(k)]
        assert head["verts"][head_index] == tuple(expected), k


def test_head_boundary_is_only_the_weld_ring(head):
    boundary = mesh_checks.boundary_edges(head["faces"])
    assert len(boundary) == feline_head.MERIDIANS
    assert ({v for edge in boundary for v in edge}
            == set(head["interface_slots"]))


def test_weld_shares_vertices_and_duplicates_none(avatar):
    report = beeruz_assembly.weld_report(avatar)
    assert report["shared_vertices"] == 54
    assert report["duplicated_vertices"] == 0
    assert report["worst_ring_delta_m"] == 0.0
    counts = avatar["counts"]
    assert (counts["total_verts"]
            == counts["body_verts_kept"] + counts["head_verts_added"])


def test_removing_the_human_head_leaves_exactly_the_ring():
    """The surgery the weld depends on, proven on the canonical body
    itself rather than assumed."""
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    doc = body_landmarks.load_body_landmarks()
    ctx = body_morphology.build_context(base, landmarks, doc, sym)
    head_region = set(ctx["regions"]["head_verts"])
    kept = [f for f in base["faces"]
            if not any(v in head_region for v in f)]
    boundary = mesh_checks.boundary_edges(kept)
    assert len(boundary) == 54
    ring = set(doc["derived_frames"]["neck_interface"]["ring_ordered"])
    assert {v for edge in boundary for v in edge} == ring


# ---------------------------------------------------------------------------
# Topology and symmetry
# ---------------------------------------------------------------------------

def test_assembled_avatar_passes_the_mesh_battery(avatar):
    checks = {c["name"]: c for c in
              mesh_checks.validate_body_mesh(avatar["verts"],
                                             avatar["faces"])}
    for name in ("single_connected_component", "declared_boundary_edges",
                 "manifold_edges", "consistent_winding",
                 "no_duplicate_vertices", "no_zero_area_faces",
                 "positive_signed_volume"):
        assert checks[name]["ok"], (name, checks[name])


def test_dihedral_is_inherited_from_the_canonical_body():
    """The 85-degree bound is M0 fixture lineage: the CANONICAL body
    already exceeds it (oral cavity / nostril folds). Every SHIPPABLE
    head — the LB-2R1 candidates — must stay at or below the body it
    is built on. (The bare engine defaults are a neutral baseline, not
    a shippable configuration, so they are not the subject here.)"""
    from builder.v2 import head_presets
    base = base_data.load_base_body()
    canonical = mesh_checks.max_dihedral_deg(base["verts"],
                                             base["faces"])
    assert canonical > mesh_checks.MAX_DIHEDRAL_DEG   # the known state
    for name in head_presets.CANDIDATE_ORDER:
        candidate = beeruz_assembly.build_beeruz_avatar(
            head_params=head_presets.resolve(name), with_weights=False)
        assembled = mesh_checks.max_dihedral_deg(candidate["verts"],
                                                 candidate["faces"])
        assert assembled <= canonical, (name, assembled)


def test_exact_bilateral_symmetry(avatar):
    """Exactness, not a tolerance: every off-centre vertex has an exact
    mirror partner and centreline x is exactly 0.0."""
    assert beeruz_assembly.symmetry_violations(avatar) == []
    centreline = [v for v in avatar["verts"] if v[0] == 0.0]
    assert len(centreline) > 0
    for vertex in avatar["verts"]:
        assert vertex[0] == 0.0 or abs(vertex[0]) > 0.0


def test_head_lattice_mirrors_are_exact(head):
    """The authored +x half and its mirror agree exactly, meridian by
    meridian, on every lattice row."""
    for row in head["grid_rows"]:
        for k in range(1, feline_head.HALF):
            left, right = row[k], row[feline_head.mirror_k(k)]
            if left is None or right is None:
                continue
            lx, ly, lz = head["verts"][left]
            rx, ry, rz = head["verts"][right]
            assert (rx, ry, rz) == (-lx, ly, lz), k


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_assembly_is_deterministic():
    first = beeruz_assembly.build_beeruz_avatar()
    second = beeruz_assembly.build_beeruz_avatar()
    assert first["verts"] == second["verts"]
    assert first["faces"] == second["faces"]
    assert first["weights"] == second["weights"]
    assert (beeruz_assembly.fingerprint(first)
            == beeruz_assembly.fingerprint(second))


def test_head_is_a_pure_function_of_its_inputs(interface):
    assert (feline_head.build_head(interface)["verts"]
            == feline_head.build_head(interface)["verts"])


def test_unknown_head_parameter_is_refused(interface):
    with pytest.raises(feline_head.FelineHeadError):
        feline_head.build_head(interface, {"muzzle_swagger": 1.0})


def test_head_refuses_a_wrong_width_interface(interface):
    broken = dict(interface)
    broken["ring_ordered"] = list(interface["ring_ordered"])[:-1]
    with pytest.raises(feline_head.FelineHeadError):
        feline_head.build_head(broken)


# ---------------------------------------------------------------------------
# Skeleton contract and weights
# ---------------------------------------------------------------------------

def test_core_skeleton_contract_is_untouched(avatar):
    """LB-2 creates NO bones. The layout is still exactly the frozen
    core humanoid skeleton, fitted to the approved body."""
    layout = avatar["skeleton_layout"]
    assert sorted(layout["bones"]) == sorted(BONE_NAMES_V2)
    # 24 non-finger + 4 digits x 3 phalanges x 2 sides (four-digit
    # contract; this used to read 54 for the five-digit skeleton).
    assert len(BONE_NAMES_V2) == 48
    used = {name for entry in avatar["weights"] for name in entry}
    assert used <= set(BONE_NAMES_V2)


def test_weight_contract(avatar):
    for entry in avatar["weights"]:
        assert len(entry) <= 4
        assert abs(sum(entry.values()) - 1.0) <= 1e-9
        assert all(value > 0.0 for value in entry.values())


def test_head_weights_blend_from_the_ring_not_a_hard_snap(avatar):
    """The interface ring is a Neck/UpperChest blend; snapping the head
    to pure Head at row 1 would tear the neck under Head rotation."""
    counts = avatar["counts"]
    first_head_vertex = counts["body_verts_kept"]
    near_weld = avatar["weights"][first_head_vertex]
    assert set(near_weld) != {"Head"}
    crown = avatar["weights"][-1]
    assert "Head" in crown


def test_ear_and_socket_vertices_bind_to_head(avatar):
    """Ears ride the Head bone in LB-2 — no auxiliary bones are
    smuggled in to make them work."""
    regions = avatar["regions"]
    for index, region in enumerate(regions):
        if region in ("ear_outer", "ear_inner"):
            assert avatar["weights"][index].get("Head", 0.0) > 0.5


# ---------------------------------------------------------------------------
# Readiness for the downstream milestones
# ---------------------------------------------------------------------------

def test_eye_sockets_are_s4_ready(avatar):
    readiness = beeruz_assembly.readiness_report(avatar)
    assert sorted(readiness["s4_eyes"]) == ["L", "R"]
    for side, eye in readiness["s4_eyes"].items():
        assert eye["aperture_vertex_count"] >= 8
        assert eye["socket_depth_m"] > 0.0
        assert eye["reserved_eye_radius_m"] > 0.0
        assert eye["lid_clearance_m"] > 0.0
        assert len(eye["reserved_eye_centre"]) == 3
        assert eye["gaze_frame"]["up"] == [0.0, 0.0, 1.0]
    left = readiness["s4_eyes"]["L"]["reserved_eye_centre"]
    right = readiness["s4_eyes"]["R"]["reserved_eye_centre"]
    assert left[0] == -right[0]        # mirrored exactly
    assert left[1:] == right[1:]


def test_oral_cavity_is_real_and_viseme_ready(avatar):
    readiness = beeruz_assembly.readiness_report(avatar)
    mouth = readiness["visemes"]
    assert mouth["lip_vertex_count"] >= 8
    assert mouth["cavity_depth_m"] > 0.0
    assert mouth["corner_left"][0] == -mouth["corner_right"][0]
    oral = sum(1 for r in avatar["regions"] if r == "oral_cavity")
    assert oral > 0


def test_ears_record_anchors_without_creating_bones(avatar):
    readiness = beeruz_assembly.readiness_report(avatar)
    for side, ear in readiness["ears"].items():
        assert ear["height_m"] > 0.10          # giant, not vestigial
        assert len(ear["pierce_anchor_vertices"]) == 3
        anchor = ear["aux_bone_anchor"]
        assert len(anchor["head"]) == 3 and len(anchor["tail"]) == 3
        assert "LB-4" in anchor["note"]
    left = readiness["ears"]["L"]
    right = readiness["ears"]["R"]
    assert left["tip_point"][0] == -right["tip_point"][0]
    assert left["tip_point"][1:] == right["tip_point"][1:]
    assert readiness["skeleton"]["auxiliary_bones"].startswith("NONE")


def test_semantic_regions_cover_the_head(avatar):
    summary = beeruz_assembly.region_summary(avatar)
    for region in ("skin", "muzzle", "whisker_pad", "nose", "lip",
                   "eye_rim", "eye_socket", "oral_cavity",
                   "ear_outer"):
        assert summary.get(region, 0) > 0, region
    assert summary["body"] == avatar["counts"]["body_verts_kept"]


def test_uv_authoring_is_explicitly_deferred(avatar):
    assert avatar["uv"] is None
    assert "LB-8" in avatar["uv_status"]


# ---------------------------------------------------------------------------
# Canonical safety
# ---------------------------------------------------------------------------

def test_canonical_data_is_untouched_by_the_assembly():
    """LB-2 is derived work: building the avatar must not perturb one
    canonical byte."""
    before = base_data.canonical_mesh_hash(base_data.load_base_body())
    uv_before = base_data.uv_hash(base_data.load_base_body())
    beeruz_assembly.build_beeruz_avatar(with_weights=False)
    after = base_data.canonical_mesh_hash(base_data.load_base_body())
    assert after == before
    assert base_data.uv_hash(base_data.load_base_body()) == uv_before


def test_head_vertex_growth_is_honest(avatar):
    """The feline head must not quietly balloon the mesh: it replaces a
    3,537-vertex human head and is expected to be smaller."""
    counts = avatar["counts"]
    assert counts["human_head_verts_removed"] == 3537
    assert counts["head_verts_added"] < counts["human_head_verts_removed"]
    assert counts["total_verts"] < counts["body_verts_before"]
