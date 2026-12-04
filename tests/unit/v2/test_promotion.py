"""m1a-r6 canonical promotion — the standing chain-identity proof.

The committed canonical artifacts must be EXACTLY what the
deterministic promotion chain produces from the committed m1a-r4
ingestion stage: archived r4 -> knee loop insertion -> GATE-T2
approved 'pronounced' anatomy -> extended symmetry -> r6 provenance ->
r6-plate weights. Any byte of drift in either direction fails here.
(The Blender integration suite separately proves ingestion reproduces
the archived stage itself.)
"""

from __future__ import annotations

import math

import pytest

from builder.v2 import base_data, knee_anatomy, promotion, skeleton_fit


@pytest.fixture(scope="module")
def promoted():
    return promotion.promote()


FILES = {
    "base_body.json": "base_body",
    "symmetry_map.json": "symmetry_map",
    "provenance.json": "provenance",
    "weights.json": "weights",
    "weight_provenance.json": "weight_provenance",
}


def test_committed_canonical_is_byte_identical_to_the_chain(promoted):
    for name, key in FILES.items():
        committed = (base_data.PRODUCTION_BASE_DIR / name).read_bytes()
        regenerated = base_data.canonical_json_bytes(promoted[key]) + b"\n"
        assert regenerated == committed, (
            f"{name} drifted from the deterministic promotion chain"
        )


def test_promotion_is_deterministic(promoted):
    again = promotion.promote()
    for key in FILES.values():
        assert base_data.canonical_json_bytes(again[key]) \
            == base_data.canonical_json_bytes(promoted[key]), key


def test_approval_record(promoted):
    knee = promoted["provenance"]["knee_promotion"]
    assert knee["approval"] == promotion.KNEE_APPROVAL
    assert knee["approval"]["gate"] == "GATE-T2"
    assert knee["approval"]["approved_by"] == "Gary Barrios"
    assert knee["approval"]["candidate"] == "pronounced"
    assert knee["revision"] == promotion.KNEE_STAGE_REVISION
    assert knee["knee_weight_profile"] == "r6-plate"
    assert knee["loop_stations_z"] == [0.415, 0.44, 0.462, 0.492]
    assert knee["added"] == {"verts": 144, "faces": 144, "triangles": 288}
    axilla = promoted["provenance"]["axilla_promotion"]
    assert axilla["approval"] == promotion.AXILLA_APPROVAL
    assert axilla["approval"]["gate"] == "GATE-AXILLA"
    assert axilla["approval"]["candidate"] == "deep"
    assert axilla["revision"] == promotion.AXILLA_STAGE_REVISION \
        == "m1a-r7-axilla"
    assert axilla["axilla_weight_profile"] == "r7-recess"
    assert axilla["added"] == {"verts": 120, "faces": 120, "triangles": 240}
    assert axilla["previous"]["revision"] == promotion.KNEE_STAGE_REVISION
    face = promoted["provenance"]["face_promotion"]
    assert face["approval"] == promotion.FACE_APPROVAL
    assert face["approval"]["gate"] == "GATE-M1B-TOPO"
    assert face["approval"]["candidate"] == "floor10"
    assert face["revision"] == promotion.FACE_STAGE_REVISION \
        == "m1b-r8-face"
    assert face["added"] == {"verts": 21, "faces": 14, "triangles": 42}
    assert face["previous"]["revision"] == promotion.AXILLA_STAGE_REVISION
    assert face["previous"]["stage_archive"] == "history/m1a-r7/"
    body = promoted["provenance"]["body_promotion"]
    assert body["approval"] == promotion.body_topology.BODY_APPROVAL
    assert body["approval"]["gate"] == "GATE-LB-TOPO"
    assert body["approval"]["reviewed_commit"] == "01b4111"
    assert body["revision"] == base_data.CANONICAL_REVISION \
        == promotion.PROMOTED_REVISION == "lb1-r9-body"
    assert body["insertion_regions"] == ["thigh", "shin",
                                         "waist_abdomen", "hip_glute"]
    assert body["added"] == {"verts": 344, "faces": 344,
                             "triangles": 688}
    assert body["previous"]["revision"] == promotion.FACE_STAGE_REVISION
    assert body["previous"]["stage_archive"] == "history/m1b-r8/"


def test_pivot_record_within_approved_tolerance(promoted):
    rec = promoted["provenance"]["knee_promotion"]["approved_pivot"]
    assert rec["shift_mm"] <= rec["tolerance_mm"] == 2.0
    lo, hi = knee_anatomy.PIVOT_FRACTION_WINDOW
    assert lo <= rec["depth_fraction"] <= hi
    # the recorded r6 pivot is the live fit on the committed canonical
    body = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    layout = skeleton_fit.fit_skeleton(body, landmarks)
    pivot = layout["bones"]["LowerLeg.L"]["head"]
    assert list(pivot) == rec["r6_fit"]
    assert math.dist(pivot, knee_anatomy.APPROVED_PIVOT_L) * 1000 \
        == pytest.approx(rec["shift_mm"], abs=5e-4)


def test_landmarks_are_shared_frozen_input(promoted):
    """landmarks.json is not rewritten by promotion: the canonical file
    serves both stages and its hash is recorded identically in both
    provenance documents."""
    landmarks = base_data.load_landmarks()
    lm_hash = base_data.landmark_hash(landmarks)
    assert promoted["provenance"]["canonical"]["landmark_hash"] == lm_hash
    r4_prov = base_data.load_provenance(base_data.R4_STAGE_DIR)
    assert r4_prov["canonical"]["landmark_hash"] == lm_hash


def test_tampered_stage_is_refused(tmp_path):
    stage = base_data.R4_STAGE_DIR
    for name in ("base_body.json", "symmetry_map.json", "provenance.json"):
        (tmp_path / name).write_bytes((stage / name).read_bytes())
    body = base_data.load_base_body(tmp_path)
    body["verts"][0][0] += 0.001
    base_data.write_data_file(tmp_path / "base_body.json", body)
    with pytest.raises(promotion.PromotionError, match="r4 stage mesh hash"):
        promotion.promote(tmp_path)
