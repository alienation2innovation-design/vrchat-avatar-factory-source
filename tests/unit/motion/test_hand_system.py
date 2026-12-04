"""Four-digit opposable hand: measurement, contract, permanent regression.

Zyvrax stays FOUR digits. Digit 1 today is a parallel pseudo-thumb
(49.34 mm, same as Little). These tests refuse that hand a
professional certificate, refuse a rotated-finger fake, and accept a
real opposed thumb. Pure host-side: no Blender.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from factory.motion import hand as hand_mod

REPO = Path(__file__).resolve().parents[3]
CONTRACT = REPO / "contracts" / "hands" / "lord-zyvrax.json"

DIGITS = ("Thumb", "Index", "Middle", "Little")


# ---------------------------------------------------------------------
# Synthetic geometries. Numbers are millimetres in a palm-local frame
# where +F is distal along the fingers, +N is volar, +S is toward Index.
# ---------------------------------------------------------------------

def _bone(head, direction, length_mm, bend_axis=(0.0, 0.0, 1.0)):
    d = hand_mod._unit(direction)
    length_m = length_mm / 1000.0
    tail = [head[i] + d[i] * length_m for i in range(3)]
    return {
        "head": list(head),
        "tail": tail,
        "direction": list(d),
        "length_mm": float(length_mm),
        "bend_axis": list(hand_mod._unit(bend_axis)),
    }


def _knuckles_row(palm_length_mm=104.263):
    """Three finger MCP heads along S, near the distal end of the palm.

    Wrist sits ~45.62 mm to the volar side of the knuckle row (the
    measured sign that decides +N), not coplanar with it — a coplanar
    wrist leaves the palm-normal sign undefined.
    """
    p = palm_length_mm / 1000.0
    volar_m = 0.04562
    # Knuckle centroid at +F * palm_length; wrist proximal and volar.
    f = (0.0, 1.0, 0.0)
    wrist = (0.0, 0.0, volar_m)
    # S is +X; spacing ~20mm. Knuckles in the finger plane z=0.
    index = (0.020, p, 0.0)
    middle = (0.000, p, 0.0)
    little = (-0.020, p, 0.0)
    return {
        "palm_length_mm": palm_length_mm,
        "wrist": wrist,
        "Index": index,
        "Middle": middle,
        "Little": little,
        "forward": f,
    }


def paw_hand():
    """Today's Zyvrax paw: thumb parallel, base distal of the knuckles.

    Mirrors the measured survey: opposition ~0°, base F fraction
    +0.113, flexion-plane angle ~0.3°.
    """
    row = _knuckles_row()
    p = row["palm_length_mm"] / 1000.0
    finger_dir = (0.0, 1.0, 0.0)  # along +F
    bend = (0.0, 0.0, 1.0)        # shared flexion plane
    # Thumb base is the most distal: +0.113 P past the knuckle row.
    thumb_head = (0.010, p + 0.113 * (row["palm_length_mm"] / 1000.0), 0.0)
    bones = {
        "Hand": {"head": list(row["wrist"]), "tail": list(row["Middle"])},
        "ThumbProximal": _bone(thumb_head, finger_dir, 49.34, bend),
        "ThumbIntermediate": _bone(
            [thumb_head[0], thumb_head[1] + 0.030, 0.0],
            finger_dir, 19.0, bend),
        "ThumbDistal": _bone(
            [thumb_head[0], thumb_head[1] + 0.049, 0.0],
            finger_dir, 14.0, bend),
        "IndexProximal": _bone(row["Index"], finger_dir, 42.7, bend),
        "IndexIntermediate": _bone(
            [row["Index"][0], row["Index"][1] + 0.025, 0.0],
            finger_dir, 20.0, bend),
        "IndexDistal": _bone(
            [row["Index"][0], row["Index"][1] + 0.045, 0.0],
            finger_dir, 15.0, bend),
        "MiddleProximal": _bone(row["Middle"], finger_dir, 57.9, bend),
        "MiddleIntermediate": _bone(
            [row["Middle"][0], row["Middle"][1] + 0.030, 0.0],
            finger_dir, 25.0, bend),
        "MiddleDistal": _bone(
            [row["Middle"][0], row["Middle"][1] + 0.055, 0.0],
            finger_dir, 18.0, bend),
        "LittleProximal": _bone(row["Little"], finger_dir, 49.34, bend),
        "LittleIntermediate": _bone(
            [row["Little"][0], row["Little"][1] + 0.028, 0.0],
            finger_dir, 22.0, bend),
        "LittleDistal": _bone(
            [row["Little"][0], row["Little"][1] + 0.050, 0.0],
            finger_dir, 16.0, bend),
    }
    # Slight finger splay in-plane so finger out-of-plane is near zero
    # but pairwise spread is non-zero (control for the historical angle).
    bones["IndexProximal"]["direction"] = hand_mod._unit((0.08, 1.0, 0.0))
    bones["LittleProximal"]["direction"] = hand_mod._unit((-0.07, 1.0, 0.0))
    return {"side": "Left", "bones": bones, "row": row}


def rotated_finger_fake():
    """A finger rotated 40° out of plane — O1/O2 go green, O3/O4 stay red.

    Base stays distal (+0.113 P). Bend axis stays finger-like.
    """
    hand = paw_hand()
    bones = hand["bones"]
    # 40° toward +N (volar = +Z in this frame).
    theta = math.radians(40.0)
    bones["ThumbProximal"]["direction"] = hand_mod._unit(
        (0.0, math.cos(theta), math.sin(theta)))
    # Keep finger bend axis; thumb bend stays coplanar with fingers.
    return hand


def real_thumb_hand():
    """Opposed four-digit thumb: metacarpal out of plane, base proximal."""
    row = _knuckles_row()
    p_mm = row["palm_length_mm"]
    p = p_mm / 1000.0
    finger_dir = (0.0, 1.0, 0.0)
    finger_bend = (0.0, 0.0, 1.0)
    # Base at -0.336 P along F from knuckle centroid.
    base_f = -0.336 * p
    thumb_head = (-0.015, p + base_f, 0.005)
    # 50° out of the palm plane toward +N.
    theta = math.radians(50.0)
    thumb_dir = hand_mod._unit((0.25, math.cos(theta), math.sin(theta)))
    # Flexion plane nearly orthogonal to the fingers'.
    thumb_bend = hand_mod._unit((0.0, -math.sin(theta), math.cos(theta)))
    bones = {
        "Hand": {"head": list(row["wrist"]), "tail": list(row["Middle"])},
        "ThumbProximal": _bone(thumb_head, thumb_dir, 36.0, thumb_bend),
        "ThumbIntermediate": _bone(
            [thumb_head[i] + thumb_dir[i] * 0.036 for i in range(3)],
            thumb_dir, 19.3, thumb_bend),
        "ThumbDistal": _bone(
            [thumb_head[i] + thumb_dir[i] * 0.0553 for i in range(3)],
            thumb_dir, 14.7, thumb_bend),
        "IndexProximal": _bone(row["Index"], finger_dir, 42.7, finger_bend),
        "IndexIntermediate": _bone(
            [row["Index"][0], row["Index"][1] + 0.025, 0.0],
            finger_dir, 20.0, finger_bend),
        "IndexDistal": _bone(
            [row["Index"][0], row["Index"][1] + 0.045, 0.0],
            finger_dir, 15.0, finger_bend),
        "MiddleProximal": _bone(row["Middle"], finger_dir, 57.9, finger_bend),
        "MiddleIntermediate": _bone(
            [row["Middle"][0], row["Middle"][1] + 0.030, 0.0],
            finger_dir, 25.0, finger_bend),
        "MiddleDistal": _bone(
            [row["Middle"][0], row["Middle"][1] + 0.055, 0.0],
            finger_dir, 18.0, finger_bend),
        "LittleProximal": _bone(row["Little"], finger_dir, 49.34, finger_bend),
        "LittleIntermediate": _bone(
            [row["Little"][0], row["Little"][1] + 0.028, 0.0],
            finger_dir, 22.0, finger_bend),
        "LittleDistal": _bone(
            [row["Little"][0], row["Little"][1] + 0.050, 0.0],
            finger_dir, 16.0, finger_bend),
    }
    bones["IndexProximal"]["direction"] = hand_mod._unit((0.08, 1.0, 0.0))
    bones["LittleProximal"]["direction"] = hand_mod._unit((-0.07, 1.0, 0.0))
    return {"side": "Left", "bones": bones, "row": row}


# ---------------------------------------------------------------------
# Contract exists and keeps four digits
# ---------------------------------------------------------------------

def test_hand_contract_exists_and_is_four_digit():
    data = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert data["avatar_id"] == "lord-zyvrax"
    assert data["digit_count"] == 4
    names = [d["name"] for d in data["digits"]]
    assert names == ["Thumb", "Index", "Middle", "Little"]
    assert "Ring" not in names
    assert data["thumb"]["opposable"] is True
    assert data.get("limited_non_humanoid") is not True


def test_hand_contract_declares_anatomy_targets_from_this_hand():
    data = json.loads(CONTRACT.read_text(encoding="utf-8"))
    targets = data["anatomy_targets"]
    assert targets["ThumbProximal_mm"] == 36.0
    assert targets["ThumbIntermediate_mm"] == 19.3
    assert targets["ThumbDistal_mm"] == 14.7
    assert targets["free_length_mm"] == 34.0
    assert targets["opposition_authoring_deg"] == 50.0
    assert targets["base_f_fraction"] == pytest.approx(-0.336)
    assert targets["ThumbProximal_role"] == "metacarpal"


def test_ring_slots_stay_intentionally_empty():
    data = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert data["unity_humanoid"]["ring_slots_filled"] == 0
    assert data["unity_humanoid"]["expected_unmapped_ring_slots"] == 6


# ---------------------------------------------------------------------
# Palm frame + opposition measurement
# ---------------------------------------------------------------------

def test_palm_frame_puts_wrist_on_positive_volar_normal():
    hand = paw_hand()
    frame = hand_mod.palm_frame(hand["bones"])
    wrist = hand["bones"]["Hand"]["head"]
    knuckle_c = frame["knuckle_centroid"]
    delta = [wrist[i] - knuckle_c[i] for i in range(3)]
    assert hand_mod._dot(delta, frame["N"]) > 0


def test_paw_measures_near_zero_opposition():
    facts = hand_mod.measure_opposition(paw_hand()["bones"])
    assert facts["thumb_opposition_deg"] < 1.0
    assert facts["thumb_base_proximal_fraction"] > 0.0
    assert facts["thumb_flexion_plane_deg"] < 5.0
    assert facts["thumb_opposition_margin_ratio"] < 1.0


def test_real_thumb_clears_opposition_thresholds():
    facts = hand_mod.measure_opposition(real_thumb_hand()["bones"])
    assert facts["thumb_opposition_deg"] >= 30.0
    assert facts["thumb_opposition_margin_ratio"] >= 4.0
    assert facts["thumb_base_proximal_fraction"] <= -0.25
    assert facts["thumb_flexion_plane_deg"] >= 45.0


def test_rotated_finger_passes_angle_but_fails_base_and_flexion():
    """O3 is the component that makes 'rotate a finger' impossible."""
    facts = hand_mod.measure_opposition(rotated_finger_fake()["bones"])
    thresholds = hand_mod.DEFAULT_OPPOSITION_THRESHOLDS
    rows = hand_mod.evaluate_opposition(facts, thresholds)
    assert rows["thumb_opposition"]["status"] == hand_mod.PASS
    assert rows["thumb_opposition_margin"]["status"] == hand_mod.PASS
    assert rows["thumb_base_proximal"]["status"] == hand_mod.FAIL
    assert rows["thumb_flexion_plane"]["status"] == hand_mod.FAIL


# ---------------------------------------------------------------------
# Permanent regression: professional certificate
# ---------------------------------------------------------------------

def test_paw_cannot_receive_professional_hand_certificate():
    contract = hand_mod.load_contract(CONTRACT)
    facts = hand_mod.measure_opposition(paw_hand()["bones"])
    # Pinch omitted on the paw fixture → UNMEASURED, which also refuses.
    cert = hand_mod.professional_hand_certificate(facts, contract)
    assert cert["status"] == hand_mod.REFUSED
    failed = set(cert["required_failed"])
    assert "thumb_opposition" in failed
    assert "thumb_base_proximal" in failed
    assert "thumb_flexion_plane" in failed
    assert all(
        cert["gates"][name]["status"] != hand_mod.NOT_APPLICABLE
        for name in ("thumb_opposition", "thumb_base_proximal",
                     "thumb_flexion_plane")
    )


def test_real_thumb_receives_professional_hand_certificate_when_pinch_ok():
    contract = hand_mod.load_contract(CONTRACT)
    facts = hand_mod.measure_opposition(real_thumb_hand()["bones"])
    facts["thumb_pinch_gap_mm"] = 3.0
    facts["distal_cross_digit_self_intersections"] = 0
    # THE TOTAL IS OBSERVATIONAL SINCE THE CONTRACT'S 1.1.0, and a
    # correct hand makes some: the repaired master measures 21
    # crossings with itself at a full fist. A green fixture carrying
    # zero here would be asserting a hand no linear-blend-skinned rig
    # has ever been.
    facts["self_intersections"] = 21
    facts["max_cross_digit_weight"] = 0.01
    facts["thumb_web_worst_edge_stretch"] = 1.2
    facts["palm_area_fraction"] = 0.92
    cert = hand_mod.professional_hand_certificate(facts, contract)
    assert cert["status"] == hand_mod.CERTIFIED
    assert cert["required_failed"] == []


def test_humanoid_contract_may_not_waive_thumb_opposition_quietly():
    """Editing a JSON file must not quietly re-certify the paw."""
    bad = {
        "contract_id": "sneaky-paw",
        "applies_to": ["humanoid_derived"],
        "required_gates": ["rest_is_t_pose"],
        "not_applicable": [{
            "gate": "thumb_opposition",
            "why": "we decided not to look",
        }],
    }
    problems = hand_mod.lint_humanoid_thumb_waiver(bad)
    assert problems
    assert any("thumb_opposition" in p for p in problems)

    ok = {
        "contract_id": "declared-paw",
        "applies_to": ["humanoid_derived"],
        "limited_non_humanoid": True,
        "limited_non_humanoid_approved_by": "Gary Barrios",
        "limited_non_humanoid_approved_utc": "2026-09-01T00:00:00Z",
        "not_applicable": [{
            "gate": "thumb_opposition",
            "why": "measured paw; explicitly limited non-humanoid",
        }],
    }
    assert hand_mod.lint_humanoid_thumb_waiver(ok) == []


# ---------------------------------------------------------------------
# Gesture matrix
# ---------------------------------------------------------------------

def test_gesture_matrix_names_vrchat_and_opposition_probes():
    contract = hand_mod.load_contract(CONTRACT)
    matrix = contract["gesture_matrix"]
    for name in ("open", "fist", "point", "thumbs_up", "peace",
                 "rocknroll", "fingerpoint", "thumbsdown"):
        assert name in matrix["vrchat_gestures"]
    for name in ("grip", "pinch", "object_hold"):
        assert name in matrix["opposition_probes"]
        assert matrix["opposition_probes"][name]["sweep"] == "hand.opposition"


def test_fist_requires_thumb_wrap_not_float():
    contract = hand_mod.load_contract(CONTRACT)
    # Floating thumb pad — fails wrap criterion.
    bad = {
        "thumb_pad_to_index_proximal_mm": 20.0,
        "thumb_pad_to_middle_proximal_mm": 22.0,
        "distal_cross_digit_self_intersections": 0,
    }
    row = hand_mod.evaluate_gesture("fist", bad, contract)
    assert row["status"] == hand_mod.FAIL
    assert "wrap" in row["why"].lower() or "8" in row["why"]

    good = {
        "thumb_pad_to_index_proximal_mm": 5.0,
        "thumb_pad_to_middle_proximal_mm": 6.0,
        "distal_cross_digit_self_intersections": 0,
    }
    assert hand_mod.evaluate_gesture("fist", good, contract)["status"] == (
        hand_mod.PASS)


def test_point_keeps_index_tip_stable():
    contract = hand_mod.load_contract(CONTRACT)
    bad = {"index_tip_travel_from_open_mm": 3.5, "distal_cross_digit_self_intersections": 0}
    assert hand_mod.evaluate_gesture("point", bad, contract)["status"] == (
        hand_mod.FAIL)
    good = {"index_tip_travel_from_open_mm": 0.4, "distal_cross_digit_self_intersections": 0}
    assert hand_mod.evaluate_gesture("point", good, contract)["status"] == (
        hand_mod.PASS)


def test_object_hold_requires_signed_enclosure():
    """A non-opposable hand can never put the thumb on the opposite side."""
    contract = hand_mod.load_contract(CONTRACT)
    paw_pose = {
        "thumb_side_of_held_axis": 1.0,
        "finger_side_of_held_axis": 1.0,
        "distal_cross_digit_self_intersections": 0,
    }
    assert hand_mod.evaluate_gesture(
        "object_hold", paw_pose, contract)["status"] == hand_mod.FAIL
    opposed = {
        "thumb_side_of_held_axis": -1.0,
        "finger_side_of_held_axis": 1.0,
        "distal_cross_digit_self_intersections": 0,
    }
    assert hand_mod.evaluate_gesture(
        "object_hold", opposed, contract)["status"] == hand_mod.PASS


def test_pinch_gap_is_five_millimetres_same_as_distal_digit_gap():
    contract = hand_mod.load_contract(CONTRACT)
    assert contract["opposition_thresholds"]["thumb_pinch_gap_mm"]["limit"] == (
        5.0)
    assert contract["opposition_thresholds"]["thumb_pinch_gap_mm"]["kind"] == (
        "le")
    bad = {"thumb_pinch_gap_mm": 12.0, "distal_cross_digit_self_intersections": 0}
    assert hand_mod.evaluate_gesture("pinch", bad, contract)["status"] == (
        hand_mod.FAIL)
    good = {"thumb_pinch_gap_mm": 4.0, "distal_cross_digit_self_intersections": 0}
    assert hand_mod.evaluate_gesture("pinch", good, contract)["status"] == (
        hand_mod.PASS)


# ---------------------------------------------------------------------
# Deformation / contamination / web / palm
# ---------------------------------------------------------------------

def test_cross_digit_contamination_refuses_above_floor():
    contract = hand_mod.load_contract(CONTRACT)
    row = hand_mod.evaluate_deformation(
        {"max_cross_digit_weight": 0.20}, contract)
    assert row["no_cross_digit_weights"]["status"] == hand_mod.FAIL
    row = hand_mod.evaluate_deformation(
        {"max_cross_digit_weight": 0.01}, contract)
    assert row["no_cross_digit_weights"]["status"] == hand_mod.PASS


def test_self_intersection_and_palm_collapse_and_web():
    contract = hand_mod.load_contract(CONTRACT)
    dirty = {
        "distal_cross_digit_self_intersections": 3,
        "self_intersections": 3,
        "palm_area_fraction": 0.50,
        "thumb_web_worst_edge_stretch": 2.4,
    }
    row = hand_mod.evaluate_deformation(dirty, contract)
    assert row["no_digit_interpenetration"]["status"] == hand_mod.FAIL
    # The TOTAL is measured and reported, and it is labelled
    # observational: the contract's 1.1.0 records that a correct hand
    # creases into itself at a full curl, so a red here must not be a
    # refusal.
    assert row["self_intersections"]["status"] == hand_mod.FAIL
    assert row["self_intersections"]["provisional"] is True
    assert row["palm_area_fraction"]["status"] == hand_mod.FAIL
    assert row["thumb_web_integrity"]["status"] == hand_mod.FAIL
    # Web stretch is provisional — must be labelled so.
    assert row["thumb_web_integrity"]["provisional"] is True


def test_digit_count_never_proposes_a_fifth():
    contract = hand_mod.load_contract(CONTRACT)
    assert hand_mod.digit_names(contract) == list(DIGITS)
    with pytest.raises(hand_mod.HandContractError):
        hand_mod.validate_contract({
            **contract,
            "digit_count": 5,
            "digits": list(contract["digits"]) + [{
                "name": "Ring",
                "joints": ["Proximal", "Intermediate", "Distal"],
                "physical": True,
            }],
        })
