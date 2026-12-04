"""S2 slice 3 — deterministic A-pose -> T-pose calibration (no bpy).

The committed calibration.json is canonical generated data: these
tests re-prove the full validation battery, byte-identical
regeneration, exact L/R mirror symmetry, the frozen tolerance
contract, untouched canonical inputs (geometry/topology/UV/order/
symmetry/weights/fit), pure-rotation safety, and the deterministic
A->T staging helper. The Blender-side gates (f32 round trip, repeat,
reset, renders) live in tests/integration/test_s2_tpose.py.
"""

from __future__ import annotations

import json

import pytest

from builder.v2 import (
    base_data,
    deform_checks,
    mesh_checks,
    skeleton_fit,
    tpose_calibration,
)
from builder.v2.skeleton2 import BONE_NAMES_V2


@pytest.fixture(scope="module")
def canon():
    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    landmarks = base_data.load_landmarks()
    weights_doc = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text(encoding="utf-8")
    )
    return base, sym, landmarks, weights_doc


@pytest.fixture(scope="module")
def committed():
    return tpose_calibration.load_calibration()


def test_committed_calibration_regenerates_byte_identically(canon):
    base, sym, landmarks, weights_doc = canon
    doc = tpose_calibration.build_calibration_doc(base, sym, landmarks, weights_doc)
    regenerated = base_data.canonical_json_bytes(doc) + b"\n"
    committed = (base_data.PRODUCTION_BASE_DIR / "calibration.json").read_bytes()
    assert regenerated == committed, "calibration.json drifted from regeneration"


def test_validation_battery_all_pass(canon, committed):
    base, sym, landmarks, weights_doc = canon
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    checks = tpose_calibration.validate_calibration(
        base, sym, layout, weights_doc["weights"], committed)
    assert [c["name"] for c in checks if not c["ok"]] == []
    # every recorded validation entry is a pass too
    assert all(v["ok"] for v in committed["validation"].values())


def test_inputs_pin_the_approved_canonical_state(canon, committed):
    base, sym, landmarks, weights_doc = canon
    inputs = committed["inputs"]
    assert inputs["geometry_revision"] == base_data.CANONICAL_REVISION
    assert inputs["canonical_mesh_hash"] == base_data.canonical_mesh_hash(base)
    assert inputs["symmetry_map_hash"] == base_data.symmetry_map_hash(sym)
    assert inputs["landmark_hash"] == base_data.landmark_hash(landmarks)
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    assert inputs["skeleton_fit_version"] == skeleton_fit.SKELETON_FIT_VERSION
    assert inputs["skeleton_fit_hash"] == skeleton_fit.fit_hash(layout)
    assert inputs["weights_version"] == weights_doc["version"]
    assert inputs["weights_hash"] == base_data.sha256_of_canonical(
        {"weights": weights_doc["weights"]})
    # the canonical body itself is untouched by the calibration (the
    # topology hash still matches the frozen canonical revision,
    # UV/order included in the mesh hash above)
    faces = [tuple(f) for f in base["faces"]]
    assert mesh_checks.topology_hash(faces) == base_data.R9_TOPOLOGY_HASH


def test_tolerances_are_the_frozen_contract(committed):
    assert committed["version"] == "tpose-calibration-1.1.0"
    assert committed["tolerances"] == {
        "arm_align_deg": 0.1,
        "elbow_bend_deg": 0.1,
        "palm_align_deg": 0.1,
        "clavicle_lift_deg": 12.0,
        "finger_natural_cap_deg": 30.0,
        "finger_max_dev_deg": 30.1,
        "pelvis_thigh_min_deg": 172.0,
        "hand_max_stretch": 1.30,
        "thenar_min_area_ratio": 0.80,
        # re-baselined at the m1a-r7 axilla promotion: the approved
        # fold concentrates compression at the crease ring (0.587
        # measured; the 0.62 floor guarded the webbed geometry)
        "armpit_min_area_ratio": 0.55,
    }


def test_calibration_is_mirror_exact_and_arm_only(committed):
    rotations = committed["rotations"]
    known = set(BONE_NAMES_V2)
    for name, spec in rotations.items():
        assert name in known
        # 1.1.0: the clavicle participates in the lift; legs, spine,
        # eyes and every non-arm system stay identity. The natural
        # hand: NO thumb rotations, NO phalanx-2/3 rotations.
        assert not name.startswith(("Eye", "UpperLeg", "LowerLeg", "Foot",
                                    "Toe", "Hips", "Spine", "Chest", "Neck",
                                    "Head", "Thumb"))
        assert not name[:-2].endswith(("2", "3"))
        twin = name[:-2] + (".R" if name.endswith(".L") else ".L")
        mirrored = rotations[twin]
        assert mirrored["angle_deg"] == spec["angle_deg"]
        assert mirrored["axis"] == [spec["axis"][0], -spec["axis"][1],
                                    -spec["axis"][2]]
    assert rotations["Shoulder.L"]["angle_deg"] == 12.0  # clavicle share


def test_staging_helper_is_monotone_and_bounded(committed):
    prev: dict[str, float] = {}
    for t in (0.25, 0.5, 0.75, 1.0):
        staged = tpose_calibration.calibration_rotations_at(committed, t)
        for bone, spec in staged.items():
            assert spec["angle_deg"] >= prev.get(bone, 0.0)
            assert spec["angle_deg"] <= committed["rotations"][bone]["angle_deg"]
        prev = {b: s["angle_deg"] for b, s in staged.items()}
    full = tpose_calibration.calibration_rotations_at(committed, 1.0)
    assert full == tpose_calibration.pose_rotations(committed)


def test_host_reference_round_trip_and_determinism(canon, committed):
    """Host-side P/Q analogue: skinning the calibration twice is
    bit-identical, and the zero pose reproduces the canonical rest
    exactly (the f32 Blender-side proof lives in the integration
    suite)."""
    base, _, landmarks, weights_doc = canon
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    verts = [tuple(v) for v in base["verts"]]
    weights = weights_doc["weights"]
    rotations = tpose_calibration.pose_rotations(committed)
    mats = deform_checks.pose_bone_matrices(layout, rotations)
    once = deform_checks.skin_vertices(verts, weights, mats)
    again = deform_checks.skin_vertices(
        verts, weights, deform_checks.pose_bone_matrices(layout, rotations))
    assert once == again
    rest = deform_checks.skin_vertices(
        verts, weights, deform_checks.pose_bone_matrices(layout, {}))
    assert deform_checks.max_coordinate_deviation(rest, verts) <= 1e-12
