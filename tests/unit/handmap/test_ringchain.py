"""Digit bones from the record, and the roll that is carried, not copied."""
from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import pytest

from factory.handmap import ringchain as rc
from factory.handmap import HandMapError


def _rotation(axis, deg):
    return rc.axis_angle(axis, math.radians(deg))


# A Hand frame that is NOT the identity: palm-down T-pose-ish, rotated
# so world +Z is far from the Hand's local +Z. Every roll test uses it,
# because a gate that only passes when Hand.Z == world.Z is no gate.
HAND_MATRIX = _rotation([1.0, 0.0, 0.0], -70.0) @ _rotation([0.0, 0.0, 1.0], 25.0)


# ---------------------------------------------------------------- bones
def test_invalid_record_makes_no_bone(bilateral_record, contract):
    record = deepcopy(bilateral_record)
    row = next(r for r in record["sides"]["Right"]["landmarks"]
               if r["id"] == "Right.digit.Ring.PIP")
    row["substituted"] = True
    with pytest.raises(HandMapError):
        rc.digit_bones_from_record(record, "Right", contract=contract)


def test_zero_length_bone_is_refused_not_extended(bilateral_record, contract):
    record = deepcopy(bilateral_record)
    rows = {r["id"]: r for r in record["sides"]["Left"]["landmarks"]}
    rows["Left.digit.Ring.DIP"]["position_m"] = list(rows["Left.digit.Ring.PIP"]["position_m"])
    with pytest.raises(rc.RingChainRaise) as info:
        rc.digit_bones_from_record(record, "Left", contract=contract)
    assert info.value.measurement["head_landmark"] == "Left.digit.Ring.PIP"


def test_thirty_bones_with_mecanim_names_parents_and_connect_flags(bilateral_record, contract):
    bones = {side: rc.digit_bones_from_record(bilateral_record, side, contract=contract)
             for side in ("Left", "Right")}
    assert len(bones["Left"]) == 15 and len(bones["Right"]) == 15
    names = [b.name for b in bones["Left"] + bones["Right"]]
    assert len(set(names)) == 30
    for side, rows in bones.items():
        for digit in rc.DIGITS:
            chain = [b for b in rows if b.digit == digit]
            assert [b.name for b in chain] == [f"{side}{digit}{seg}" for seg in
                                               ("Proximal", "Intermediate", "Distal")]
            assert chain[0].parent == f"{side}Hand" and chain[0].connect is False
            assert chain[1].parent == chain[0].name and chain[1].connect is True
            assert chain[2].parent == chain[1].name and chain[2].connect is True
            # connected: the child's head is the parent's tail, exactly
            assert chain[1].head == chain[0].tail
            assert chain[2].head == chain[1].tail
    assert "LeftRingProximal" in names and "RightRingDistal" in names


def test_head_and_tail_are_the_landmarks_exactly(bilateral_record, contract):
    for side in ("Left", "Right"):
        rows = {r["id"]: r for r in bilateral_record["sides"][side]["landmarks"]}
        for bone in rc.digit_bones_from_record(bilateral_record, side, contract=contract):
            assert list(bone.head) == rows[bone.head_landmark]["position_m"]
            assert list(bone.tail) == rows[bone.tail_landmark]["position_m"]
            joints = ("CMC", "MCP", "IP", "TIP") if bone.digit == "Thumb" else \
                ("MCP", "PIP", "DIP", "TIP")
            k = ("Proximal", "Intermediate", "Distal").index(bone.segment)
            assert bone.head_landmark.endswith("." + joints[k])
            assert bone.tail_landmark.endswith("." + joints[k + 1])


def test_names_come_from_the_naming_not_a_literal(bilateral_record, contract):
    naming = rc.RigNaming(hand="{side}_hand", digit="{side}_{digit}_{segment}",
                          segments=("a", "b", "c"))
    bones = rc.digit_bones_from_record(bilateral_record, "Right", naming, contract=contract)
    assert bones[0].name == "Right_Thumb_a" and bones[0].parent == "Right_hand"
    assert bones[-1].name == "Right_Little_c"


# ---------------------------------------------------------------- frame model
@pytest.mark.parametrize("vec", [[0.3, 0.9, 0.1], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0],
                                 [0.0, 1.0, 0.0], [0.2, -0.95, 0.1], [-0.4, 0.1, -0.9]])
def test_vec_roll_to_mat3_is_a_frame_with_y_along_the_bone(vec):
    for roll in (0.0, 0.7, -2.1):
        m = rc.vec_roll_to_mat3(vec, roll)
        assert np.allclose(m.T @ m, np.eye(3), atol=1e-12)
        assert np.linalg.det(m) == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(m[:, 1], rc.unit(vec), atol=1e-12)


def test_roll_to_z_ref_round_trips():
    vec = np.array([0.3, 0.8, -0.2])
    z_ref = np.array([0.1, 0.2, 1.0])
    roll = rc.roll_to_z_ref(vec, z_ref)
    m = rc.vec_roll_to_mat3(vec, roll)
    proj = z_ref - rc.unit(vec) * float(z_ref @ rc.unit(vec))
    assert np.allclose(m[:, 2], proj / np.linalg.norm(proj), atol=1e-12)


def test_roll_to_z_ref_refuses_a_parallel_reference():
    with pytest.raises(rc.RingChainRaise):
        rc.roll_to_z_ref([0.0, 0.0, 1.0], [0.0, 0.0, 2.0])


# ---------------------------------------------------------------- roll
def test_carried_frame_error_is_zero_and_scalar_control_is_not(bilateral_record, contract):
    bones = rc.digit_bones_from_record(bilateral_record, "Right", contract=contract)
    frames = rc.align_roll_z_ref(bones, HAND_MATRIX)
    rolls = {name: row["roll"] for name, row in frames.items()}
    rotation = _rotation([0.3, 0.2, 0.9], 40.0)
    pivot = np.asarray(bones[0].head)
    carried = rc.rigid_rotation_control(bones, rolls, rotation, pivot, carry=True)
    scalar = rc.rigid_rotation_control(bones, rolls, rotation, pivot, carry=False)
    assert carried["worst_deg"] <= rc.RIGID_CARRY_TOLERANCE_DEG, carried
    assert scalar["worst_deg"] > 1.0, scalar
    assert len(carried["per_bone_deg"]) == 15


def test_neighbour_gate_passes_for_aligned_chains(bilateral_record, contract):
    for side in ("Left", "Right"):
        bones = rc.digit_bones_from_record(bilateral_record, side, contract=contract)
        frames = {n: row["matrix"] for n, row in rc.align_roll_z_ref(bones, HAND_MATRIX).items()}
        report = rc.ring_frame_vs_neighbours_deg(frames, side, HAND_MATRIX)
        assert report["pass"] is True
        assert report["worst_deg"] < 1.0e-9, report


def test_neighbour_gate_fails_when_ring_is_rolled_to_world_z(bilateral_record, contract):
    """The inherited rule (skeleton.roll_reference: world +Z, skeleton.py:115-130)
    applied to the Ring alone, beside neighbours on the carried frame."""
    bones = rc.digit_bones_from_record(bilateral_record, "Right", contract=contract)
    frames = {n: row["matrix"] for n, row in rc.align_roll_z_ref(bones, HAND_MATRIX).items()}
    for bone in bones:
        if bone.digit == "Ring":
            roll = rc.roll_to_z_ref(np.asarray(bone.tail) - np.asarray(bone.head),
                                    [0.0, 0.0, 1.0])
            frames[bone.name] = rc.bone_matrix(bone.head, bone.tail, roll)
    report = rc.ring_frame_vs_neighbours_deg(frames, "Right", HAND_MATRIX)
    assert report["pass"] is False
    assert report["worst_deg"] > rc.RING_NEIGHBOUR_GATE_DEG, report
