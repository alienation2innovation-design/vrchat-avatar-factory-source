"""R3 — the refit production fist against skelfit-2.0.0 (no bpy).

Deterministic measurements of the closed fist on the promoted m1a-r6
canonical body with the canonical weights: light fingertip-to-palm
contact, packed finger separations (adduction closes the rest splay),
progressive arc, thumb opposition/wrap across the fist (never a peg
beside it), no palm punch-through, and the staged open->fist closing
sequence (monotone joint angles, every stage green under the frozen
thresholds — stages 25/50/75/100 are real matrix poses)."""

from __future__ import annotations

import json
import math

import pytest

from builder.v2 import base_data, deform_checks, poses, skeleton_fit, weights3


@pytest.fixture(scope="module")
def rig():
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    weights = json.loads(
        (base_data.PRODUCTION_BASE_DIR / "weights.json").read_text(encoding="utf-8")
    )["weights"]
    verts = [tuple(v) for v in base["verts"]]
    return base, landmarks, layout, weights, verts


@pytest.fixture(scope="module")
def fist(rig):
    _, landmarks, layout, weights, verts = rig
    rotations = poses.fist_rotations(1.0)
    mats = deform_checks.pose_bone_matrices(layout, rotations)
    deformed = deform_checks.skin_vertices(verts, weights, mats)
    return rotations, mats, deformed


def _tip(deformed, landmarks, digit):
    idx = landmarks["sets"][f"{digit}_tip.L"]
    return tuple(sum(deformed[i][a] for i in idx) / len(idx) for a in range(3))


def _palm_signed(layout, point):
    back = poses._HAND_BACK
    palm = tuple(
        layout["bones"]["Hand.L"]["tail"][i] - 0.012 * back[i] for i in range(3)
    )
    return sum((point[i] - palm[i]) * back[i] for i in range(3))


def test_fingertips_light_palm_contact(rig, fist):
    """Every fingertip curls to light palm contact: just above the palm
    plane (no floating gap), never punched through it."""
    _, landmarks, layout, _, _ = rig
    _, _, deformed = fist
    for digit in ("index", "middle", "ring", "little"):
        signed = _palm_signed(layout, _tip(deformed, landmarks, digit))
        assert 0.0 <= signed <= 0.010, (digit, signed)


def test_fingers_pack_without_crossing(rig, fist):
    """Tips stay ordered along the knuckle row (no finger crossing)
    and the separations show a PACKED fist: the rest-pose splay is
    closed by the composed adduction, without interpenetrating tips."""
    _, landmarks, layout, _, _ = rig
    _, _, deformed = fist
    bones = layout["bones"]
    row = tuple(
        bones["Little1.L"]["head"][i] - bones["Index1.L"]["head"][i]
        for i in range(3)
    )
    n = math.sqrt(sum(c * c for c in row))
    row = tuple(c / n for c in row)
    tips = {d: _tip(deformed, landmarks, d)
            for d in ("index", "middle", "ring", "little")}
    proj = {d: sum((tips[d][i] - tips["index"][i]) * row[i] for i in range(3))
            for d in tips}
    assert proj["index"] < proj["middle"] < proj["ring"] < proj["little"]
    sep = {
        pair: math.dist(tips[pair[0]], tips[pair[1]])
        for pair in (("index", "middle"), ("middle", "ring"), ("ring", "little"))
    }
    assert 0.003 <= sep[("index", "middle")] <= 0.020
    assert 0.012 <= sep[("middle", "ring")] <= 0.026
    assert 0.006 <= sep[("ring", "little")] <= 0.018


def test_thumb_wraps_across_the_fist(rig, fist):
    """The thumb pad rests over the curled index/middle middle
    phalanges: light surface contact (no punch-through, no hover gap),
    in front of the palm plane, and the tip sits INSIDE the fist
    silhouette along the knuckle row — never a peg beside it."""
    _, landmarks, layout, _, _ = rig
    _, mats, deformed = fist
    bones = layout["bones"]
    tt = _tip(deformed, landmarks, "thumb")

    def seg_dist(point, bone):
        head = deform_checks._mat_apply(mats[bone], bones[bone]["head"])
        tail = deform_checks._mat_apply(mats[bone], bones[bone]["tail"])
        return weights3.point_segment_distance(point, head, tail)

    hover = min(seg_dist(tt, "Index2.L"), seg_dist(tt, "Middle2.L"))
    assert 0.012 <= hover <= 0.024, hover  # surface contact band
    signed = _palm_signed(layout, tt)
    assert 0.0 <= signed <= 0.020, signed
    row = tuple(
        bones["Little1.L"]["head"][i] - bones["Index1.L"]["head"][i]
        for i in range(3)
    )
    n = math.sqrt(sum(c * c for c in row))
    row = tuple(c / n for c in row)
    index_tip = _tip(deformed, landmarks, "index")
    row_pos = sum((tt[i] - index_tip[i]) * row[i] for i in range(3))
    assert row_pos <= 0.0, row_pos  # short of the index tip = across the fist


def test_progression_is_monotone_and_staged(rig):
    """The open->fist sequence closes anatomically: every joint angle
    is non-decreasing in t, MCP leads PIP leads DIP, the thumb opposes
    (sweeps) before it wraps."""
    prev: dict[str, float] = {}
    for t in (0.25, 0.5, 0.75, 1.0):
        rot = poses.fist_rotations(t)
        for bone, spec in rot.items():
            assert spec["angle_deg"] >= prev.get(bone, 0.0) - 1e-9, (t, bone)
        prev.update({b: s["angle_deg"] for b, s in rot.items()})
    quarter = poses.fist_rotations(0.25)
    # MCP leads: at t=0.25 the MCP ramp is ahead of PIP, DIP barely starts
    assert quarter["Index1.L"]["angle_deg"] > quarter["Index2.L"]["angle_deg"]
    assert "Index3.L" not in quarter or quarter["Index3.L"]["angle_deg"] < 5.0
    # the thumb opposes early and has not begun wrapping
    assert quarter["Thumb1.L"]["angle_deg"] > 0.0
    assert "Thumb2.L" not in quarter and "Thumb3.L" not in quarter
    # stages 25/50/75 are real matrix poses (threshold-gated with all)
    names = {p["name"] for p in poses.expand_poses()}
    assert {"fist_close_25.L", "hand_half_curl.L", "fist_close_75.L",
            "hand_fist.L"} <= names


def test_fist_stage_metrics_stay_inside_frozen_thresholds(rig):
    """Direct stage gate (independent of the matrix run): no closing
    stage breaks the frozen deformation thresholds."""
    base, _, layout, weights, verts = rig
    faces = [tuple(f) for f in base["faces"]]
    edges = deform_checks.edge_list(faces)
    th = deform_checks.THRESHOLDS
    for t in (0.25, 0.5, 0.75, 1.0):
        mats = deform_checks.pose_bone_matrices(layout, poses.fist_rotations(t))
        d = deform_checks.skin_vertices(verts, weights, mats)
        m = deform_checks.deformation_metrics(verts, d, faces, edges)
        assert m["max_edge_stretch"] < th["max_edge_stretch"]["fail"], t
        assert m["min_edge_compression"] > th["min_edge_compression"]["fail"], t
        assert m["min_face_area_ratio"] > th["min_face_area_ratio"]["fail"], t
