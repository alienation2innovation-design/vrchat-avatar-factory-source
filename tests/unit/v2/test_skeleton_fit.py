"""S1 skeleton fit: the frozen bone contract on the canonical base.

The fit derives every bone from landmark centroids; these tests prove
the frozen vrchat-humanoid-v2 contract survives untouched (names,
hierarchy, eye-axis convention) and that the fit is deterministic,
mirrored, and anatomically sane on the canonical A-pose body.
"""

from __future__ import annotations

import pytest

from builder.v2 import base_data, skeleton_fit
from builder.v2.skeleton2 import BONE_NAMES_V2, BONE_PARENTS_V2, FINGERS


@pytest.fixture(scope="module")
def fitted():
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    return base, skeleton_fit.fit_skeleton(base, landmarks)


def test_fit_battery_all_pass(fitted):
    base, layout = fitted
    checks = skeleton_fit.validate_fit(base, layout)
    assert [c["name"] for c in checks if not c["ok"]] == []


def test_bone_set_and_hierarchy_are_the_frozen_contract(fitted):
    _, layout = fitted
    bones = layout["bones"]
    assert sorted(bones) == sorted(BONE_NAMES_V2)
    assert len(bones) == len(BONE_NAMES_V2)
    for name, info in bones.items():
        assert info["parent"] == BONE_PARENTS_V2[name]


def test_eye_bones_keep_the_frozen_axis_convention(fitted):
    _, layout = fitted
    height = layout["height"]
    for name in ("Eye.L", "Eye.R"):
        head = layout["bones"][name]["head"]
        tail = layout["bones"][name]["tail"]
        assert tail[0] == head[0] and tail[1] == head[1]
        assert tail[2] == pytest.approx(head[2] + 0.022 * height)


def test_fit_is_exactly_mirrored(fitted):
    _, layout = fitted
    bones = layout["bones"]
    for name, info in bones.items():
        if name.endswith(".L"):
            twin = bones[name[:-2] + ".R"]
            for key in ("head", "tail"):
                assert twin[key][0] == -info[key][0]
                assert twin[key][1] == info[key][1]
                assert twin[key][2] == info[key][2]
        elif not name.endswith(".R"):
            assert bones[name]["head"][0] == 0.0
            assert bones[name]["tail"][0] == 0.0


def test_fit_is_deterministic_and_matches_provenance(fitted):
    base, layout = fitted
    landmarks = base_data.load_landmarks()
    again = skeleton_fit.fit_skeleton(base, landmarks)
    assert again == layout
    prov = base_data.load_provenance()
    assert prov["skeleton_fit"]["version"] == skeleton_fit.SKELETON_FIT_VERSION
    assert prov["skeleton_fit"]["fit_hash"] == skeleton_fit.fit_hash(layout)


def test_arm_chain_follows_the_measured_a_pose(fitted):
    _, layout = fitted
    upper = layout["bones"]["UpperArm.L"]
    lower = layout["bones"]["LowerArm.L"]
    # descends outward: +x, -z for the character's left
    assert upper["tail"][0] > upper["head"][0]
    assert upper["tail"][2] < upper["head"][2]
    assert lower["tail"][0] > lower["head"][0]
    assert lower["tail"][2] < lower["head"][2]


def test_finger_chains_live_inside_the_real_hand(fitted):
    base, layout = fitted
    verts = base["verts"]
    hand_x_min = 0.30  # the hand region of the canonical A-pose body
    for finger in FINGERS:
        for i in (1, 2, 3):
            bone = layout["bones"][f"{finger}{i}.L"]
            assert bone["head"][0] > hand_x_min
            assert bone["tail"][0] > hand_x_min
    # chain connectivity
    for finger in FINGERS:
        assert layout["bones"][f"{finger}1.L"]["tail"] == layout["bones"][f"{finger}2.L"]["head"]
        assert layout["bones"][f"{finger}2.L"]["tail"] == layout["bones"][f"{finger}3.L"]["head"]


def test_toe_chain_uses_the_real_foot(fitted):
    _, layout = fitted
    foot = layout["bones"]["Foot.L"]
    toe = layout["bones"]["Toe.L"]
    assert toe["head"] == foot["tail"]
    # toe points forward (-y) near the ground
    assert toe["tail"][1] < toe["head"][1]
    assert toe["tail"][2] < 0.05


# ---- R1 skelfit-2.0.0 batteries -------------------------------------
# The numeric windows below are OUR production standards calibrated on
# this canonical body (documented in skeleton_fit.py) — anatomical
# plausibility bounds, NOT official VRChat/Unity requirements. They are
# deliberately wide enough for legitimate future body proportions.

import math  # noqa: E402


def _length(bone):
    return math.sqrt(
        sum((bone["tail"][i] - bone["head"][i]) ** 2 for i in range(3))
    )


def _dist(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def test_v1_fit_stays_reproducible_for_pre_r2_evidence():
    """The superseded S1 fit must keep producing its recorded hash on
    the geometry it was recorded against — the archived m1a-r4 stage
    (the fist-pose literals remain versioned against it until R3).
    On the promoted r6 canonical only the knee bones of a v1 fit move;
    the hand frame the fist literals derive from is byte-identical
    (guarded by test_fist_frame_matches_the_frozen_skeleton_fit)."""
    stage = base_data.load_base_body(base_data.R4_STAGE_DIR)
    landmarks = base_data.load_landmarks()
    v1 = skeleton_fit.fit_skeleton(
        stage, landmarks, skeleton_fit.SKELETON_FIT_V1_VERSION
    )
    assert v1["version"] == skeleton_fit.SKELETON_FIT_V1_VERSION
    assert skeleton_fit.fit_hash(v1) == skeleton_fit.SKELETON_FIT_V1_HASH
    prov = base_data.load_provenance()
    assert prov["skeleton_fit"]["previous"]["fit_hash"] \
        == skeleton_fit.SKELETON_FIT_V1_HASH


def test_unknown_fit_version_is_rejected(fitted):
    base, _ = fitted
    landmarks = base_data.load_landmarks()
    with pytest.raises(ValueError, match="unknown skeleton-fit version"):
        skeleton_fit.fit_skeleton(base, landmarks, "skelfit-9.9.9")


def test_finger_segment_ratios_are_anatomically_plausible(fitted):
    """Distal must never exceed the intermediate segment (the v1 defect
    measured up to 1:0.95:1.19); both must sit in plausible fractions
    of the proximal phalanx."""
    _, layout = fitted
    for finger in FINGERS:
        if finger == "Thumb":
            continue
        p1 = _length(layout["bones"][f"{finger}1.L"])
        p2 = _length(layout["bones"][f"{finger}2.L"])
        p3 = _length(layout["bones"][f"{finger}3.L"])
        assert p3 < p2 < p1, finger
        assert 0.50 <= p2 / p1 <= 0.75, (finger, p2 / p1)
        assert 0.30 <= p3 / p1 <= 0.55, (finger, p3 / p1)


def test_thumb_chain_is_cmc_mcp_ip_tip(fitted):
    """Thumb1 is the metacarpal: it starts at the CMC near the wrist
    (25-45%% of palm length), segments shorten distally, and the joints
    order monotonically away from the wrist."""
    _, layout = fitted
    bones = layout["bones"]
    wrist = bones["Hand.L"]["head"]
    palm = _dist(wrist, bones["Middle1.L"]["head"])
    cmc_distance = _dist(wrist, bones["Thumb1.L"]["head"])
    assert 0.25 * palm <= cmc_distance <= 0.45 * palm
    # an articulable metacarpal of meaningful length is the structural
    # prerequisite of opposition (v1's Thumb1 was 20% of palm length
    # and started at the MCP — opposition was impossible)
    assert _length(bones["Thumb1.L"]) >= 0.30 * palm
    # distal phalanx shorter than proximal phalanx
    assert _length(bones["Thumb3.L"]) < _length(bones["Thumb2.L"])
    distances = [
        _dist(wrist, bones["Thumb1.L"]["head"]),
        _dist(wrist, bones["Thumb2.L"]["head"]),
        _dist(wrist, bones["Thumb3.L"]["head"]),
        _dist(wrist, bones["Thumb3.L"]["tail"]),
    ]
    assert distances == sorted(distances)


def test_knee_pivot_sits_posterior_of_center(fitted):
    """The knee flexion axis runs through the femoral condyles — the
    pivot must sit in the posterior 60-70%% band of the knee's
    anteroposterior depth on BOTH sides (v1 sat centered at 53%)."""
    base, layout = fitted
    verts = base["verts"]
    landmarks = base_data.load_landmarks()
    for side, sign in ((".L", 1.0), (".R", -1.0)):
        ys = [verts[i][1] for i in landmarks["sets"]["knee" + side]]
        depth = max(ys) - min(ys)
        pivot = layout["bones"]["LowerLeg" + side]["head"]
        fraction = (pivot[1] - min(ys)) / depth
        assert 0.60 <= fraction <= 0.70, (side, fraction)
        # x stays on the leg axis (mirrored), z at the ring level
        assert pivot[0] * sign > 0.0
    left = layout["bones"]["LowerLeg.L"]["head"]
    right = layout["bones"]["LowerLeg.R"]["head"]
    assert right == (-left[0], left[1], left[2])


def test_r1_frozen_contracts_unchanged(fitted):
    """R1 moved BONES only: canonical mesh/topology/UV/symmetry/
    landmark hashes still match provenance, and the bone
    vocabulary is untouched."""
    base, _ = fitted
    from builder.v2 import mesh_checks
    sym = base_data.load_symmetry_map()
    landmarks = base_data.load_landmarks()
    prov = base_data.load_provenance()
    canonical = prov["canonical"]
    assert base_data.canonical_mesh_hash(base) == canonical["canonical_mesh_hash"]
    assert base_data.uv_hash(base) == canonical["uv_hash"]
    assert base_data.symmetry_map_hash(sym) == canonical["symmetry_map_hash"]
    assert base_data.landmark_hash(landmarks) == canonical["landmark_hash"]
    faces = [tuple(f) for f in base["faces"]]
    assert mesh_checks.topology_hash(faces) == canonical["topology_hash"]
    assert len(BONE_NAMES_V2) == 48
    assert prov["skeleton_fit"]["version"] == "skelfit-2.0.0"
    assert prov["skeleton_fit"]["constants"] == {
        "finger_pip_fraction": skeleton_fit.FINGER_PIP_FRACTION,
        "finger_dip_fraction": skeleton_fit.FINGER_DIP_FRACTION,
        "thumb_cmc_fraction": skeleton_fit.THUMB_CMC_FRACTION,
        "thumb_ip_fraction": skeleton_fit.THUMB_IP_FRACTION,
        "knee_pivot_depth_fraction": skeleton_fit.KNEE_PIVOT_DEPTH_FRACTION,
    }
