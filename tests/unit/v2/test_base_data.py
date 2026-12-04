"""S1 canonical production-base data: committed-data contract tests.

The canonical body JSON under data/production_base/ is frozen adopted
data — these tests re-verify the whole S1 acceptance battery on every
run so the contract can never silently drift.
"""

from __future__ import annotations

from builder.v2 import base_data, mesh_checks


def _failures(checks):
    return [c for c in checks if not c["ok"]]


def test_canonical_counts_are_the_frozen_master_topology():
    base = base_data.load_base_body()
    assert base_data.CANONICAL_REVISION == "lb1-r9-body"
    assert len(base["verts"]) == 11211
    assert len(base["faces"]) == 11212
    assert sum(len(f) for f in base["faces"]) == 44842
    quads = sum(1 for f in base["faces"] if len(f) == 4)
    tris = sum(1 for f in base["faces"] if len(f) == 3)
    # the 6 remaining triangle faces are the ear roots (ratified
    # decision: outside the facial deform-zone rule)
    assert (quads, tris) == (11206, 6)
    assert quads * 2 + tris == 22418  # PC/master triangle count


def test_topology_hash_matches_the_canonical_revision():
    base = base_data.load_base_body()
    assert (
        mesh_checks.topology_hash([tuple(f) for f in base["faces"]])
        == base_data.R9_TOPOLOGY_HASH
    )


def test_r6_stage_archive_is_the_frozen_knee_chain_output():
    """The committed m1a-r6 stage (what the knee chain reproduces from
    r4 — byte-verified inside every promotion run) keeps its frozen
    topology, counts, and revision battery."""
    stage = base_data.load_base_body(base_data.R6_STAGE_DIR)
    stage_sym = base_data.load_symmetry_map(base_data.R6_STAGE_DIR)
    assert len(stage["verts"]) == 10726
    assert (
        mesh_checks.topology_hash([tuple(f) for f in stage["faces"]])
        == base_data.R6_TOPOLOGY_HASH
    )
    assert base_data.canonical_mesh_hash(stage) \
        == "2396bcde7b62cfe4e126fafae55b405f87f5a9c2f617dec671c636bc482f2814"
    failures = _failures(base_data.validate_base_body(
        stage, stage_sym, revision="m1a-r6-knee-topology"))
    assert failures == []


def test_r7_stage_archive_is_the_frozen_axilla_chain_output():
    """The committed m1a-r7 stage (what the knee+axilla chain
    reproduces from r4 — byte-verified inside every promotion run)
    keeps its frozen topology, counts, and revision battery."""
    stage = base_data.load_base_body(base_data.R7_STAGE_DIR)
    stage_sym = base_data.load_symmetry_map(base_data.R7_STAGE_DIR)
    assert len(stage["verts"]) == 10846
    assert (
        mesh_checks.topology_hash([tuple(f) for f in stage["faces"]])
        == base_data.R7_TOPOLOGY_HASH
    )
    assert base_data.canonical_mesh_hash(stage) \
        == "064c4dc0e55f89fe684d03cb8b8c49468089f6a2c1c68153ca5f9117357c727c"
    failures = _failures(base_data.validate_base_body(
        stage, stage_sym, revision="m1a-r7-axilla"))
    assert failures == []


def test_r4_stage_archive_is_the_frozen_ingestion_output():
    """The committed m1a-r4 stage (what Blender ingestion reproduces)
    keeps its frozen source-L0 topology, counts, and mesh hash."""
    from builder.v2 import knee_anatomy
    stage = base_data.load_base_body(base_data.R4_STAGE_DIR)
    stage_sym = base_data.load_symmetry_map(base_data.R4_STAGE_DIR)
    assert len(stage["verts"]) == 10582
    assert (
        mesh_checks.topology_hash([tuple(f) for f in stage["faces"]])
        == base_data.SOURCE_L0_TOPOLOGY_HASH
    )
    assert base_data.canonical_mesh_hash(stage) \
        == knee_anatomy.R4_CANONICAL_MESH_HASH
    failures = _failures(
        base_data.validate_base_body(stage, stage_sym, revision="m1a-r4")
    )
    assert failures == []


def test_canonical_body_battery_all_pass():
    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    assert _failures(base_data.validate_base_body(base, sym)) == []


def test_uv_layer_preserved():
    base = base_data.load_base_body()
    assert base["uv"]["layer"] == "UVMap"
    assert len(base["uv"]["uvs"]) == 44842
    prov = base_data.load_provenance()
    assert base_data.uv_hash(base) == prov["canonical"]["uv_hash"]


def test_feet_on_ground_and_centerline_zero():
    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    verts = base["verts"]
    assert min(v[2] for v in verts) == 0.0
    for i, p in enumerate(sym["partner"]):
        if p == i:
            assert verts[i][0] == 0.0


def test_provenance_hashes_match_recomputed():
    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    landmarks = base_data.load_landmarks()
    prov = base_data.load_provenance()
    canonical = prov["canonical"]
    assert canonical["canonical_mesh_hash"] == base_data.canonical_mesh_hash(base)
    assert canonical["uv_hash"] == base_data.uv_hash(base)
    assert canonical["symmetry_map_hash"] == base_data.symmetry_map_hash(sym)
    assert canonical["landmark_hash"] == base_data.landmark_hash(landmarks)
    assert canonical["topology_hash"] == base_data.R9_TOPOLOGY_HASH
    assert canonical["vert_count"] == 11211
    assert canonical["triangle_count"] == 22418
    # ALL promotion records are present and chain to their archives
    assert prov["geometry_revision"] == base_data.CANONICAL_REVISION
    knee = prov["knee_promotion"]
    assert knee["revision"] == "m1a-r6-knee-topology"
    assert knee["approval"]["gate"] == "GATE-T2"
    assert knee["approval"]["candidate"] == "pronounced"
    r4_prov = base_data.load_provenance(base_data.R4_STAGE_DIR)
    assert knee["previous"]["canonical_mesh_hash"] \
        == r4_prov["canonical"]["canonical_mesh_hash"]
    assert knee["previous"]["skeleton_fit_hash_v2"] \
        == r4_prov["skeleton_fit"]["fit_hash"]
    axilla = prov["axilla_promotion"]
    assert axilla["revision"] == "m1a-r7-axilla"
    assert axilla["approval"]["gate"] == "GATE-AXILLA"
    assert axilla["approval"]["candidate"] == "deep"
    r6_prov = base_data.load_provenance(base_data.R6_STAGE_DIR)
    assert axilla["previous"]["canonical_mesh_hash"] \
        == r6_prov["canonical"]["canonical_mesh_hash"]
    assert axilla["previous"]["stage_archive"] == "history/m1a-r6/"
    face = prov["face_promotion"]
    assert face["revision"] == "m1b-r8-face"
    assert face["approval"]["gate"] == "GATE-M1B-TOPO"
    assert face["approval"]["candidate"] == "floor10"
    assert face["added"] == {"verts": 21, "faces": 14, "triangles": 42}
    r7_prov = base_data.load_provenance(base_data.R7_STAGE_DIR)
    assert face["previous"]["canonical_mesh_hash"] \
        == r7_prov["canonical"]["canonical_mesh_hash"]
    assert face["previous"]["stage_archive"] == "history/m1a-r7/"
    body = prov["body_promotion"]
    assert body["revision"] == base_data.CANONICAL_REVISION
    assert body["approval"]["gate"] == "GATE-LB-TOPO"
    assert body["approval"]["reviewed_commit"] == "01b4111"
    assert body["insertion_regions"] == ["thigh", "shin",
                                         "waist_abdomen", "hip_glute"]
    assert body["added"] == {"verts": 344, "faces": 344,
                             "triangles": 688}
    r8_prov = base_data.load_provenance(base_data.R8_STAGE_DIR)
    assert body["previous"]["canonical_mesh_hash"] \
        == r8_prov["canonical"]["canonical_mesh_hash"]
    assert body["previous"]["stage_archive"] == "history/m1b-r8/"
    # the fit is BIT-identical through the axilla, face AND body chains
    assert prov["skeleton_fit"]["fit_hash"] \
        == r6_prov["skeleton_fit"]["fit_hash"] \
        == r7_prov["skeleton_fit"]["fit_hash"] \
        == r8_prov["skeleton_fit"]["fit_hash"]


def test_provenance_records_source_and_scope():
    prov = base_data.load_provenance()
    source = prov["source"]
    assert source["archive_sha256"] == (
        "811f43accbb31a88266d932f8f5563b2d13586fca0ba2693aad1f5fe582b3515"
    )
    assert len(source["blend_sha256"]) == 64
    assert source["object"] == "GEO-body_female_realistic"
    assert source["selected_multires_level"] == 0
    assert source["multires_levels_in_source"] == 3
    # Eyes are reference-only; production eyes are M1B.
    eyes = prov["eyes_reference_only"]
    assert len(eyes) == 2
    assert all(e["ingested"] is False for e in eyes)
    assert all(len(e["topology_hash"]) == 64 for e in eyes)
    # Head provisional + Quest scoping recorded.
    assert "PROVISIONAL" in prov["head_status"]
    assert "NOT Quest-ready" in prov["quest_status"]
    assert prov["normalization"]["pose"].startswith("A-pose")


def test_landmark_contract_all_pass():
    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    landmarks = base_data.load_landmarks()
    assert _failures(base_data.validate_landmarks(base, landmarks, sym)) == []


def test_landmark_sets_cover_the_required_anatomy():
    landmarks = base_data.load_landmarks()
    sets = landmarks["sets"]
    assert len(sets) == 67
    for name in ("pelvis", "waist", "chest", "upperchest", "neck_base", "head_base", "head_top"):
        assert name in sets
    for stem in ("eye_socket", "clavicle", "shoulder", "elbow", "wrist",
                 "hip", "knee", "ankle", "ball", "toe_tip"):
        assert stem + ".L" in sets and stem + ".R" in sets
    for digit in ("thumb", "index", "middle", "ring", "little"):
        for joint in ("mcp", "pip", "dip", "tip"):
            assert f"{digit}_{joint}.L" in sets and f"{digit}_{joint}.R" in sets


def test_landmark_chains_are_ordered_sanely():
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()

    def z(name):
        return base_data.landmark_centroid(base, landmarks, name)[2]

    assert z("pelvis") < z("waist") < z("chest") < z("upperchest") < z("neck_base")
    assert z("neck_base") < z("head_base") < z("head_top")
    assert z("hip.L") > z("knee.L") > z("ankle.L") > z("ball.L")
