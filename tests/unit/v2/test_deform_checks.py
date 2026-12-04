"""S2 slice 2 — pose matrix + deformation metrics (pure math, no bpy).

Two layers of proof:

1. The reference skinning math and the metrics behave correctly on
   hand-built micro-rigs (rotation about the head, hierarchy
   composition, LBS blending, stretch/compression/area/mirror/finite
   detection, threshold classification).

2. The FULL frozen 77-pose matrix runs host-side against the committed
   production weights: every pose classifies PASS or WARN (never FAIL)
   under the frozen thresholds, mirror twins deform into exact mirror
   images, symmetric poses self-mirror exactly, and repetition is
   deterministic — the standing deformation regression gate. A FAIL
   here means the weights or poses regressed from the approved
   baseline, not that the gate is flaky.
"""

from __future__ import annotations

import json
import math

import pytest

from builder.v2 import base_data, deform_checks, poses, skeleton_fit
from builder.v2.skeleton2 import BONE_NAMES_V2


# ---- micro-rig fixtures ---------------------------------------------

def _two_bone_layout():
    """Root along +Z from origin, child continuing to (0,0,2)."""
    return {
        "bones": {
            "Hips": {"head": (0.0, 0.0, 0.0), "tail": (0.0, 0.0, 1.0)},
            "Spine": {"head": (0.0, 0.0, 1.0), "tail": (0.0, 0.0, 2.0)},
        },
        "height": 2.0,
    }


def test_rotation_is_about_the_bone_head():
    layout = _two_bone_layout()
    mats = deform_checks.pose_bone_matrices(
        layout, {"Spine": {"axis": (0.0, 1.0, 0.0), "angle_deg": 90.0}}
    )
    # the child's head is its pivot: stays in place
    head = deform_checks._mat_apply(mats["Spine"], (0.0, 0.0, 1.0))
    assert head == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)
    # a point at the child's tail sweeps to +X
    tail = deform_checks._mat_apply(mats["Spine"], (0.0, 0.0, 2.0))
    assert tail == pytest.approx((1.0, 0.0, 1.0), abs=1e-12)
    # the parent is untouched
    assert deform_checks._mat_apply(mats["Hips"], (0.0, 0.0, 0.5)) == \
        pytest.approx((0.0, 0.0, 0.5), abs=1e-12)


def test_child_rotation_rides_the_posed_parent():
    layout = _two_bone_layout()
    mats = deform_checks.pose_bone_matrices(layout, {
        "Hips": {"axis": (0.0, 1.0, 0.0), "angle_deg": 90.0},
        "Spine": {"axis": (0.0, 1.0, 0.0), "angle_deg": 90.0},
    })
    # parent 90 about y at origin sends (0,0,2) -> (2,0,0); the child's
    # own +90 about its rest head then folds the tail to (1,0,-1)
    tail = deform_checks._mat_apply(mats["Spine"], (0.0, 0.0, 2.0))
    assert tail == pytest.approx((1.0, 0.0, -1.0), abs=1e-12)


def test_unposed_bones_inherit_parent_transform():
    layout = _two_bone_layout()
    mats = deform_checks.pose_bone_matrices(
        layout, {"Hips": {"axis": (0.0, 1.0, 0.0), "angle_deg": 90.0}}
    )
    assert mats["Spine"] == mats["Hips"]


def test_skinning_blends_linearly():
    layout = _two_bone_layout()
    mats = deform_checks.pose_bone_matrices(
        layout, {"Spine": {"axis": (0.0, 1.0, 0.0), "angle_deg": 90.0}}
    )
    verts = [(0.0, 0.0, 2.0)]
    rigid = deform_checks.skin_vertices(verts, [{"Spine": 1.0}], mats)[0]
    blended = deform_checks.skin_vertices(
        verts, [{"Spine": 0.5, "Hips": 0.5}], mats
    )[0]
    assert rigid == pytest.approx((1.0, 0.0, 1.0), abs=1e-12)
    assert blended == pytest.approx((0.5, 0.0, 1.5), abs=1e-12)


def test_unknown_pose_bone_is_rejected():
    with pytest.raises(ValueError, match="unknown bones"):
        deform_checks.pose_bone_matrices(
            _two_bone_layout(), {"NotABone": {"axis": (1, 0, 0), "angle_deg": 10}}
        )
    with pytest.raises(ValueError, match="non-zero"):
        deform_checks.axis_angle_matrix((0.0, 0.0, 0.0), 10.0)


# ---- metric behavior on synthetic deformations ----------------------

_SQUARE = {
    "rest": [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)],
    "faces": [(0, 1, 2, 3)],
}


def test_metrics_identity_is_clean():
    m = deform_checks.deformation_metrics(
        _SQUARE["rest"], _SQUARE["rest"], _SQUARE["faces"]
    )
    assert m["max_edge_stretch"] == pytest.approx(1.0)
    assert m["min_edge_compression"] == pytest.approx(1.0)
    assert m["min_face_area_ratio"] == pytest.approx(1.0)
    assert m["non_finite_count"] == 0


def test_metrics_detect_stretch_compress_collapse():
    stretched = [(x * 3.0, y, z) for x, y, z in _SQUARE["rest"]]
    m = deform_checks.deformation_metrics(_SQUARE["rest"], stretched, _SQUARE["faces"])
    assert m["max_edge_stretch"] == pytest.approx(3.0)
    assert m["min_face_area_ratio"] == pytest.approx(3.0)

    collapsed = [(x * 0.01, y, z) for x, y, z in _SQUARE["rest"]]
    m = deform_checks.deformation_metrics(_SQUARE["rest"], collapsed, _SQUARE["faces"])
    assert m["min_edge_compression"] == pytest.approx(0.01)
    assert m["min_face_area_ratio"] == pytest.approx(0.01)
    assert m["worst_collapsed_faces"][0]["face"] == 0


def test_metrics_flag_non_finite():
    bad = list(_SQUARE["rest"])
    bad[2] = (float("nan"), 1.0, 0.0)
    m = deform_checks.deformation_metrics(_SQUARE["rest"], bad, _SQUARE["faces"])
    assert m["non_finite_count"] == 1
    assert m["non_finite_vertices"] == [2]
    verdict = deform_checks.classify_metrics(m)
    assert verdict["overall"] == "FAIL"
    assert verdict["verdicts"]["non_finite"] == "FAIL"


def test_mirror_deviation_math():
    verts = [(1.0, 2.0, 3.0), (-1.0, 2.0, 3.0)]
    partner = [1, 0]
    exact = deform_checks.mirror_deviation(verts, verts, partner)
    assert exact["max_mirror_deviation_m"] == 0.0
    skew = [(1.0, 2.0, 3.0), (-1.0, 2.0, 3.5)]
    off = deform_checks.mirror_deviation(skew, skew, partner)
    assert off["max_mirror_deviation_m"] == pytest.approx(0.5)
    assert off["worst_vertices"][0]["vertex"] in (0, 1)


def test_classification_thresholds():
    assert deform_checks.classify_value("max_edge_stretch", 1.5) == "PASS"
    assert deform_checks.classify_value("max_edge_stretch", 2.5) == "WARN"
    assert deform_checks.classify_value("max_edge_stretch", 3.0) == "FAIL"
    assert deform_checks.classify_value("min_edge_compression", 0.5) == "PASS"
    assert deform_checks.classify_value("min_edge_compression", 0.1) == "WARN"
    assert deform_checks.classify_value("min_edge_compression", 0.01) == "FAIL"
    assert deform_checks.classify_value("max_mirror_deviation_m", 0.0) == "PASS"
    assert deform_checks.classify_value("max_mirror_deviation_m", 1e-7) == "WARN"
    assert deform_checks.classify_value("max_mirror_deviation_m", 1e-3) == "FAIL"
    combined = deform_checks.classify_metrics(
        {"non_finite_count": 0, "max_edge_stretch": 2.5,
         "min_edge_compression": 0.5, "min_face_area_ratio": 0.5},
        {"max_reset_deviation_m": 0.0},
    )
    assert combined["overall"] == "WARN"


# ---- the frozen pose matrix on the production weights ----------------

@pytest.fixture(scope="module")
def production():
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    # TRANSITIONAL (R1): the committed weights are only valid against
    # the skeleton revision they were generated with (skelfit-1.0.0,
    # via the weights3 pin). These matrix tests keep guarding THAT
    # evidence; R2 regenerates weights against skelfit-2.0.0 and
    # upgrades this fixture with them.
    from builder.v2.weights3 import WEIGHTS_FIT_VERSION
    layout = skeleton_fit.fit_skeleton(base, landmarks, WEIGHTS_FIT_VERSION)
    weights = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text(encoding="utf-8")
    )["weights"]
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    return verts, faces, sym["partner"], layout, weights


@pytest.fixture(scope="module")
def matrix_run(production):
    verts, faces, partner, layout, weights = production
    edges = deform_checks.edge_list(faces)
    results = {}
    for pose in poses.expand_poses():
        mats = deform_checks.pose_bone_matrices(layout, pose["rotations"])
        deformed = deform_checks.skin_vertices(verts, weights, mats)
        metrics = deform_checks.deformation_metrics(verts, deformed, faces, edges)
        results[pose["name"]] = (pose, deformed, metrics)
    return results


def test_pose_table_battery_all_pass():
    checks = poses.validate_poses(poses.expand_poses())
    assert [c["name"] for c in checks if not c["ok"]] == []


def test_pose_matrix_covers_the_mission_groups():
    matrix = poses.expand_poses()
    names = {p["name"] for p in matrix}
    required = {
        "shoulder_lateral_raise.L", "shoulder_forward_raise.L",
        "shoulder_overhead_raise.L", "shoulder_extension.L",
        "elbow_bend_moderate.L", "elbow_bend_strong.L", "elbow_bend_max.L",
        "wrist_flex.L", "wrist_extend.L", "wrist_deviation.L",
        "hand_open.L", "hand_fist.L", "thumb_opposition.L",
        # No "ring_curl": the four-digit contract has no Ring column.
        "thumb_curl.L", "index_curl.L", "middle_curl.L",
        "little_curl.L",
        "spine_forward_bend", "spine_backward_bend",
        "spine_lateral_bend.L", "torso_twist.L",
        "hip_flex.L", "hip_extension.L", "hip_abduction.L", "hip_rotation.L",
        "knee_bend_moderate.L", "knee_bend_strong.L", "knee_bend_max.L",
        "ankle_plantarflex.L", "ankle_dorsiflex.L", "foot_roll.L", "toe_bend.L",
        "deep_crouch", "arms_overhead_both", "running_stride.L",
        "reach_and_grasp.L", "idle_relaxed",
    }
    assert required <= names
    # every sided pose has its exact-mirror twin present
    for name in names:
        if name.endswith(".L"):
            assert name[:-2] + ".R" in names


def test_no_pose_fails_the_frozen_thresholds(matrix_run):
    failures = {}
    for name, (pose, _, metrics) in matrix_run.items():
        extra = {}
        verdict = deform_checks.classify_metrics(metrics, extra)
        if verdict["overall"] == "FAIL":
            failures[name] = verdict["verdicts"]
    if poses.FIST_POSE_FIT_VERSION != skeleton_fit.SKELETON_FIT_VERSION:
        # TRANSITIONAL (R2): the fist pose is still measured against the
        # superseded v1 hinges — its FAIL against the corrected rig is
        # the EXPECTED, pinned state until R3 re-fits it. Everything
        # else must stay FAIL-free; the thresholds are untouched.
        assert set(failures) == {"hand_fist.L", "hand_fist.R"}, failures
    else:
        assert failures == {}, f"deformation regression vs baseline: {failures}"


def test_no_pose_produces_non_finite_geometry(matrix_run):
    for name, (_, _, metrics) in matrix_run.items():
        assert metrics["non_finite_count"] == 0, name


def test_symmetric_poses_deform_self_mirrored(matrix_run, production):
    _, _, partner, _, _ = production
    seen = 0
    for name, (pose, deformed, _) in matrix_run.items():
        if not pose["symmetric"]:
            continue
        seen += 1
        deviation = deform_checks.mirror_deviation(deformed, deformed, partner)
        assert deviation["max_mirror_deviation_m"] <= 1e-9, name
    assert seen >= 5  # crouch, overhead, idle, spine fwd/back at minimum


def test_mirror_twin_poses_deform_into_exact_mirror_images(matrix_run, production):
    _, _, partner, _, _ = production
    seen = 0
    for name, (pose, deformed, _) in matrix_run.items():
        if pose["mirror_of"] is None:
            continue
        seen += 1
        left = matrix_run[pose["mirror_of"]][1]
        deviation = deform_checks.mirror_deviation(left, deformed, partner)
        assert deviation["max_mirror_deviation_m"] <= 1e-9, name
    assert seen >= 30


def test_reference_skinning_is_deterministic(production):
    verts, faces, _, layout, weights = production
    pose = next(p for p in poses.expand_poses() if p["name"] == "deep_crouch")
    mats = deform_checks.pose_bone_matrices(layout, pose["rotations"])
    once = deform_checks.skin_vertices(verts, weights, mats)
    again = deform_checks.skin_vertices(
        verts, weights, deform_checks.pose_bone_matrices(layout, pose["rotations"])
    )
    assert once == again


def test_identity_pose_is_exact_rest(production):
    verts, _, _, layout, weights = production
    mats = deform_checks.pose_bone_matrices(layout, {})
    deformed = deform_checks.skin_vertices(verts, weights, mats)
    # sum(w_b * v) with decimal weights summing to 1: only float
    # accumulation noise may remain
    assert deform_checks.max_coordinate_deviation(deformed, verts) <= 1e-12


def test_first_class_regions_stay_within_the_approved_envelope(matrix_run):
    """Shoulder/armpit + pelvis/hip/crotch poses: pinned to the frozen
    calibration baseline (regression detector, not a beauty proof)."""
    envelope = {
        "shoulder_lateral_raise.L": 2.0,
        "shoulder_forward_raise.L": 2.2,
        "shoulder_overhead_raise.L": 2.7,
        "shoulder_extension.L": 1.5,
        "hip_flex.L": 2.2,
        "hip_extension.L": 1.5,
        "hip_abduction.L": 2.0,
        "hip_rotation.L": 1.4,
        "deep_crouch": 2.4,
    }
    for name, bound in envelope.items():
        stretch = matrix_run[name][2]["max_edge_stretch"]
        assert stretch <= bound, (
            f"{name}: max stretch {stretch} exceeds the approved "
            f"first-class-region envelope {bound}"
        )


def test_unposable_bones_never_appear_in_the_matrix():
    for pose in poses.expand_poses():
        assert not set(pose["rotations"]) & poses.UNPOSABLE_BONES
        assert set(pose["rotations"]) <= set(BONE_NAMES_V2)


def test_mirror_rotation_roundtrip():
    rotations = {"UpperArm.L": {"axis": (0.2, -0.6, 0.3), "angle_deg": 47.0}}
    twice = poses.mirror_rotations(poses.mirror_rotations(rotations))
    assert twice == {
        "UpperArm.L": {"axis": (0.2, -0.6, 0.3), "angle_deg": 47.0}
    }


def test_unsided_pose_must_be_self_mirrored():
    table = poses._authored_poses()
    for name, spec in table.items():
        if spec["sided"]:
            continue
        mirrored = poses.mirror_rotations(spec["rotations"])
        assert poses._normalized(mirrored) == poses._normalized(spec["rotations"]), name


def test_fist_frame_matches_the_frozen_skeleton_fit():
    """The frozen hand frame / hinge axes / composed MCP rotations in
    poses.py must equal their documented derivation from the fitted
    skeleton (any drift in either is a hard failure).

    R3: the fist constants derive from skelfit-2.0.0 (the corrected
    CMC->MCP->IP thumb chain and anatomical finger joints) on the
    promoted canonical body — poses.FIST_POSE_FIT_VERSION is the
    CURRENT production fit again."""
    assert poses.FIST_POSE_FIT_VERSION == skeleton_fit.SKELETON_FIT_VERSION
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    layout = skeleton_fit.fit_skeleton(
        base, landmarks, poses.FIST_POSE_FIT_VERSION
    )
    bones = layout["bones"]

    def norm(v):
        n = math.sqrt(sum(c * c for c in v))
        return (v[0] / n, v[1] / n, v[2] / n)

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0])

    def direction(bone):
        head, tail = bones[bone]["head"], bones[bone]["tail"]
        return norm(tuple(tail[i] - head[i] for i in range(3)))

    hand_dir = direction("Hand.L")
    row = norm(tuple(
        bones["Little1.L"]["head"][i] - bones["Index1.L"]["head"][i]
        for i in range(3)
    ))
    back = norm(cross(hand_dir, row))
    if back[0] < 0:
        back = tuple(-c for c in back)

    assert hand_dir == pytest.approx(poses._HAND_DIR, abs=1e-6)
    assert back == pytest.approx(poses._HAND_BACK, abs=1e-6)
    for finger in poses.FINGERS:
        hinge = norm(cross(back, direction(f"{finger}1.L")))
        assert hinge == pytest.approx(poses._FIST_HINGE[finger], abs=1e-6), finger

    # thumb opposition axis: cross(thumb column, CMC -> middle MCP)
    thumb_dir = direction("Thumb1.L")
    to_middle = norm(tuple(
        bones["Middle1.L"]["head"][i] - bones["Thumb1.L"]["head"][i]
        for i in range(3)
    ))
    opp = norm(cross(thumb_dir, to_middle))
    assert opp == pytest.approx(poses._THUMB_OPP, abs=1e-6)

    # composed MCP rotations: R(back, adduct) o R(hinge, mcp)
    def rot3(axis, deg):
        x, y, z = norm(axis)
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        C = 1 - c
        return ((c + x*x*C, x*y*C - z*s, x*z*C + y*s),
                (y*x*C + z*s, c + y*y*C, y*z*C - x*s),
                (z*x*C - y*s, z*y*C + x*s, c + z*z*C))

    for finger, (frozen_axis, frozen_angle) in poses._FIST_MCP.items():
        hinge = poses._FIST_HINGE[finger]
        adduct = poses._FIST_ADDUCT_DEG[finger]
        A, B = rot3(back, adduct), rot3(hinge, frozen_angle if adduct == 0.0
                                        else _mcp_base_angle(finger))
        M = tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3))
                        for j in range(3)) for i in range(3))
        tr = M[0][0] + M[1][1] + M[2][2]
        angle = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0))))
        ax = norm((M[2][1] - M[1][2], M[0][2] - M[2][0], M[1][0] - M[0][1]))
        assert ax == pytest.approx(frozen_axis, abs=1e-5), finger
        assert angle == pytest.approx(frozen_angle, abs=2e-3), finger


def _mcp_base_angle(finger):
    """The pre-composition MCP flexion angle (the composition only
    changes the total angle slightly when adduction is non-zero)."""
    return {"Index": 110.0, "Middle": 110.0, "Little": 115.0}[finger]


def test_fist_fingertips_reach_light_palm_contact(production):
    """The fitted fist angles bring every fingertip near the palm plane
    (light contact) without deep penetration and without floating.

    TRANSITIONAL (R2): while the fist pose remains pinned to the
    superseded v1 hinges, this test pins THAT state instead — R3
    re-fits the pose against skelfit-2.0.0 and restores the contact
    bounds below."""
    if poses.FIST_POSE_FIT_VERSION != skeleton_fit.SKELETON_FIT_VERSION:
        assert poses.FIST_POSE_FIT_VERSION \
            == skeleton_fit.SKELETON_FIT_V1_VERSION
        return
    verts, _, _, layout, weights = production
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    bones = layout["bones"]
    fist = next(p for p in poses.expand_poses() if p["name"] == "hand_fist.L")
    mats = deform_checks.pose_bone_matrices(layout, fist["rotations"])
    deformed = deform_checks.skin_vertices(verts, weights, mats)

    back = poses._HAND_BACK
    palm_point = tuple(
        bones["Hand.L"]["tail"][i] - 0.012 * back[i] for i in range(3)
    )
    for digit in ("index", "middle", "ring", "little"):
        idx = landmarks["sets"][f"{digit}_tip.L"]
        tip = tuple(sum(deformed[i][a] for i in idx) / len(idx) for a in range(3))
        signed = sum((tip[i] - palm_point[i]) * back[i] for i in range(3))
        # + = above the palm plane (light hover), - = past it (contact/
        # press). The little finger sits at the thin edge of the hand
        # where the mid-palm plane overestimates depth.
        assert -0.02 <= signed <= 0.02, (digit, signed)
