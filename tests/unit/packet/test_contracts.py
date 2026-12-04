"""The vocabulary, and the two seams that would otherwise delete a third
of Gary's packet."""

from __future__ import annotations

import pytest

from factory.motion import deformharness as dh
from factory.packet import contracts as C
from factory.visualqa.contracts import PoseId


def test_the_arithmetic_agrees_with_the_harness():
    """30 cells per leg, 90 panels. Compared against the harness's own
    count rather than against a comment."""
    counts = dh.cell_count()
    assert C.CELLS_PER_LEG == counts["cells_per_leg"] == 30
    assert C.PANELS_TOTAL == counts["panels_total"] == 90


def test_gary_named_sixteen_tokens_spanning_two_axes():
    decomposed = dh.decompose_review_tokens()
    assert len(decomposed["tokens"]) == 16
    assert decomposed["counts"] == {
        "body_view": 4, "body_pose": 5, "hand_view": 2, "hand_pose": 5}


def test_every_pose_crosses_the_spelling_seam():
    """`PoseId` spells the T-pose `t_pose` and `poseproof` spells it
    `tpose`. Both are correct and neither may be renamed here, so the
    crossing is one explicit table — walked against both enums."""
    assert set(C.POSE_ID_TO_VISUALQA) == (
        set(dh.BODY_POSES) | set(dh.HAND_POSES))
    for pose in dh.BODY_POSES:
        assert C.pose_has_visualqa_vocabulary(pose)
        assert isinstance(C.as_visualqa_pose(pose), PoseId)
    for pose in dh.HAND_POSES:
        assert C.pose_has_visualqa_vocabulary(pose)
        assert isinstance(C.as_visualqa_pose(pose), PoseId)


def test_the_seam_is_not_a_mechanical_rule():
    """A `.replace("_", "")` would pass today. This asserts the one entry
    where the two spellings actually differ, so a mechanical rule cannot
    be substituted for the table without the difference being noticed."""
    assert C.POSE_ID_TO_VISUALQA["tpose"] is PoseId.T_POSE
    assert PoseId.T_POSE.value == "t_pose" != "tpose"
    assert C.POSE_ID_FROM_VISUALQA["t_pose"] == "tpose"


def test_crossing_the_seam_with_an_unknown_pose_refuses():
    with pytest.raises(C.PacketDriverError):
        C.as_visualqa_pose("thumbs_up")


def test_poseid_carries_every_hand_member():
    assert set(dh.HAND_POSES) <= set(m.value for m in PoseId)


def test_every_region_of_the_brief_belongs_to_exactly_one_subject():
    """A region in both sets would be routed twice; a region in neither
    would be a region of Gary's brief no cell ever shows."""
    from factory.visualqa.contracts import BRIEF_REGION_ORDER

    body = set(C.SUBJECT_REGIONS[C.Subject.BODY])
    hand = set(C.SUBJECT_REGIONS[C.Subject.HAND])
    assert body & hand == set()
    assert body | hand == set(BRIEF_REGION_ORDER)


def test_the_subject_axes_are_the_harness_axes():
    assert C.SUBJECT_VIEWS[C.Subject.BODY] == tuple(dh.BODY_VIEWS)
    assert C.SUBJECT_VIEWS[C.Subject.HAND] == tuple(dh.HAND_VIEWS)
    assert C.SUBJECT_POSES[C.Subject.BODY] == tuple(dh.BODY_POSES)
    assert C.SUBJECT_POSES[C.Subject.HAND] == tuple(dh.HAND_POSES)


def test_every_one_of_garys_views_has_a_sheet_view_and_a_z2r_answer():
    views = set(dh.BODY_VIEWS) | set(dh.HAND_VIEWS)
    assert set(C.SHEET_VIEW_FOR) == views
    assert set(C.Z2R_VIEW_FOR) == views


def test_only_the_two_hand_views_inherit_a_z2r_camera():
    """Z2-R built thirteen LIMB cameras and no whole-body one. This is
    the fact four of Gary's six views are refused on."""
    grounded = {v for v, z in C.Z2R_VIEW_FOR.items() if z is not None}
    assert grounded == set(dh.HAND_VIEWS)
    assert C.Z2R_VIEW_FOR["palm"] == "hand_palmar_l"
    assert C.Z2R_VIEW_FOR["back_of_hand"] == "hand_dorsal_l"


def test_the_first_four_refusals_are_the_harness_vocabulary_by_value():
    """One vocabulary in the board index, not two spellings of one."""
    assert C.Refusal.STRIKEABLE.value == dh.STRIKEABLE
    assert C.Refusal.REST_EQUIVALENT.value == dh.REST_EQUIVALENT
    assert C.Refusal.BLOCKED_CONTRACT.value == dh.BLOCKED_CONTRACT
    assert C.Refusal.IMPOSSIBLE_NO_ARMATURE.value == \
        dh.IMPOSSIBLE_NO_ARMATURE


def test_every_refusal_this_package_invents_carries_a_reason():
    invented = {r for r in C.Refusal
                if r.value not in (dh.STRIKEABLE, dh.REST_EQUIVALENT,
                                   dh.BLOCKED_CONTRACT,
                                   dh.IMPOSSIBLE_NO_ARMATURE)}
    # FRAMING_INVALID is the frozen `Comparability` member and is
    # explained there, not here.
    needing = invented - {C.Refusal.FRAMING_INVALID}
    assert needing, "there is nothing to check"
    for refusal in needing:
        assert refusal in C.REFUSAL_WHY, refusal
        assert len(C.REFUSAL_WHY[refusal]) > 80, refusal


def test_the_three_quarter_caveat_names_the_restriction():
    """One of Gary's four body views has no citable drawn authority at
    all, and the caveat has to say so rather than implying a grade."""
    caveat = C.SHEET_VIEW_CAVEAT["three_quarter"]
    assert "RESTRICTED_DIAGNOSTIC" in caveat
    assert "EVERY region" in caveat


def test_a_subject_that_is_not_a_subject_is_refused():
    with pytest.raises(ValueError):
        C.Subject("leg")
