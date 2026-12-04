"""T2 — anatomy-v2 on the m1a-r6 dense knee topology (no bpy).

The v2 lobes use the four inserted loops as dedicated anatomical
controls; candidates are one architecture at three intensities.
Everything here is PROPOSED/evaluation state: canonical r4 data and
the committed r4 weights stay byte-identical (the r6-plate knee
profile is opt-in and its constants only enter provenance when used).
"""

from __future__ import annotations

import json
import math

import pytest

from builder.v2 import (
    base_data,
    deform_checks,
    knee_anatomy,
    knee_topology,
    skeleton_fit,
    weights3,
)

CANDIDATE_NAMES = ("subtle", "balanced", "pronounced")


@pytest.fixture(scope="module")
def canon():
    # anatomy-v2 candidates are generated from the r4 ingestion stage
    # (the committed canonical already IS the promoted pronounced body).
    return (
        base_data.load_base_body(base_data.R4_STAGE_DIR),
        base_data.load_symmetry_map(base_data.R4_STAGE_DIR),
        base_data.load_landmarks(),
    )


@pytest.fixture(scope="module")
def r6(canon):
    base, sym, _ = canon
    refined, partner = knee_topology.insert_knee_loops(base, sym)
    return refined, partner, knee_topology.extended_symmetry(sym, partner)


@pytest.fixture(scope="module")
def candidates(r6):
    mesh, partner, _ = r6
    return {
        name: knee_anatomy.candidate_v2(mesh, partner, name)
        for name in CANDIDATE_NAMES
    }


def test_unknown_candidate_and_profile_rejected(r6):
    mesh, partner, _ = r6
    with pytest.raises(ValueError):
        knee_anatomy.candidate_v2(mesh, partner, "extreme")
    with pytest.raises(ValueError):
        weights3.apply_knee_hinge([], [], {"bones": {"LowerLeg.L": {"head": (0, 0, 0)}}},
                                  [], profile="r7-nope")


def test_candidates_deterministic_symmetric_and_roi_bounded(r6, candidates):
    mesh, partner, _ = r6
    for name, cand in candidates.items():
        # structure untouched: positions only
        assert cand["faces"] == mesh["faces"]
        assert cand["uv"] == mesh["uv"]
        assert len(cand["verts"]) == len(mesh["verts"])
        # double generation is byte-identical
        again = knee_anatomy.candidate_v2(mesh, partner, name)
        assert base_data.canonical_json_bytes(again) \
            == base_data.canonical_json_bytes(cand)
        verts = [tuple(v) for v in cand["verts"]]
        # exact bilateral mirror over the extended partner map
        for i, p in enumerate(partner):
            assert verts[i][0] == -verts[p][0]
            assert verts[i][1] == verts[p][1]
            assert verts[i][2] == verts[p][2]
        # displacement confined to the knee ROI
        for i, v in enumerate(mesh["verts"]):
            if cand["verts"][i] != v:
                assert abs(v[0]) >= knee_anatomy.ROI_SIDE_MIN_ABS_X
                assert knee_anatomy.ROI_Z_MIN < v[2] < knee_anatomy.ROI_Z_MAX


def test_intensity_ordering(r6, candidates):
    mesh, _, _ = r6
    def max_delta(cand):
        return max(
            math.dist(a, b)
            for a, b in zip(mesh["verts"], cand["verts"])
        )
    d = {name: max_delta(candidates[name]) for name in CANDIDATE_NAMES}
    assert 0.0 < d["subtle"] < d["balanced"] < d["pronounced"] < 0.012


def test_pivot_preserved(canon, candidates):
    _, _, landmarks = canon
    for cand in candidates.values():
        fit = skeleton_fit.fit_skeleton(cand, landmarks)
        pivot = fit["bones"]["LowerLeg.L"]["head"]
        shift = math.dist(pivot, knee_anatomy.APPROVED_PIVOT_L)
        assert shift <= knee_anatomy.PIVOT_TOLERANCE_M
        meas = knee_anatomy.knee_measurements(cand, landmarks)
        lo, hi = knee_anatomy.PIVOT_FRACTION_WINDOW
        assert lo <= meas["approved_pivot_depth_fraction"] <= hi


def test_balanced_weights_battery_and_frozen_thresholds(canon, r6, candidates):
    """The r6-plate weights on the balanced candidate pass the full S2
    weights battery and the FROZEN deformation thresholds across the
    knee bend range (the basin metric is regression data, not a gate)."""
    _, _, landmarks = canon
    _, _, sym_ext = r6
    cand = candidates["balanced"]
    overrides = weights3.load_overrides()
    res = weights3.generate(cand, landmarks, sym_ext, overrides,
                            knee_profile="r6-plate")
    checks = weights3.validate_weights(cand, sym_ext, res["weights_doc"])
    assert [c["name"] for c in checks if not c["ok"]] == []
    # profile recorded in provenance (non-default only)
    constants = res["provenance_doc"]["generator"]["constants"]
    assert constants["knee_profile"] == "r6-plate"
    assert constants["knee_r6_handover_m"] == weights3.KNEE_R6_HANDOVER_M
    weights = res["weights_doc"]["weights"]
    layout = res["layout"]
    verts = [tuple(v) for v in cand["verts"]]
    faces = [tuple(f) for f in cand["faces"]]
    edges = deform_checks.edge_list(faces)
    th = deform_checks.THRESHOLDS
    for angle, hip in ((45, 25.0), (90, 40.0), (130, 55.0)):
        pose = {"UpperLeg.L": {"axis": (-1.0, 0.0, 0.0), "angle_deg": hip},
                "LowerLeg.L": {"axis": (1.0, 0.0, 0.0), "angle_deg": float(angle)}}
        mats = deform_checks.pose_bone_matrices(layout, pose)
        d = deform_checks.skin_vertices(verts, weights, mats)
        m = deform_checks.deformation_metrics(verts, d, faces, edges)
        assert m["max_edge_stretch"] < th["max_edge_stretch"]["fail"], angle
        assert m["min_edge_compression"] > th["min_edge_compression"]["fail"], angle
        assert m["min_face_area_ratio"] > th["min_face_area_ratio"]["fail"], angle
        basin = deform_checks.knee_silhouette_basin(verts, d, faces, layout)
        assert basin["samples"] > 0  # metric well-formed; value is regression data


def test_canonical_weight_provenance_records_the_r6_plate_profile():
    """Since the promotion, the canonical weights are generated with
    the r6-plate profile and record it (with its constants)."""
    prov = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weight_provenance.json").read_text()
    )
    constants = prov["generator"]["constants"]
    assert constants["knee_profile"] == weights3.CANONICAL_KNEE_PROFILE == "r6-plate"
    assert constants["knee_r6_plate_share"] == weights3.KNEE_R6_PLATE_SHARE
    assert constants["knee_r6_handover_m"] == weights3.KNEE_R6_HANDOVER_M
    # r7 promotion: the axilla profile is canonical too
    assert constants["axilla_profile"] \
        == weights3.CANONICAL_AXILLA_PROFILE == "r7-recess"
    assert constants["axilla_recess_min"] == weights3.AXILLA_RECESS_MIN
    assert prov["version"] == weights3.WEIGHTS_VERSION == "weights3-2.4.0"
