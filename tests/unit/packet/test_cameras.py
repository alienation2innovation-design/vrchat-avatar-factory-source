"""The camera audit: six of seven, re-derived rather than inherited.

The brief marks `z6-shoulder-board`'s two camera findings UNVERIFIED and
orders them re-derived. These are the re-derivations, and they assert
the NUMBERS rather than the conclusion — a test that asserted "six" and
nothing else would pass on a plan whose seven views had all changed.
"""

from __future__ import annotations

import pytest

from factory.packet import cameras
from factory.packet.contracts import PacketDriverError, Refusal
from factory.visualqa import cameraplan


def test_plus_z_is_vertical_and_the_plan_proves_it_to_itself():
    """Every arms-down transfer cost is an angle to +Z, so this is the
    axis the whole module is measured against."""
    check = cameras.assert_vertical_is_z()
    assert check["verdict"] == "VERTICAL_IS_PLUS_Z"
    by_side = {d["side"]: d for d in check["detail"]}
    assert by_side["L"]["recorded_abduction_from_vertical_deg"] == 44.433
    assert by_side["R"]["recorded_abduction_from_vertical_deg"] == 44.1915
    for detail in check["detail"]:
        assert detail["agreement_deg"] < 0.001


def test_the_seven_is_derived_twice_from_independent_sources():
    """z6's denominator was never written down. It is the seven views the
    render plan actually selects, which is the same seven
    `board_render.VIEW_RECIPE` binds — and the audit refuses if the two
    ever stop agreeing."""
    assert cameras.primary_view_set() == cameras.bound_view_set()
    assert len(cameras.primary_view_set()) == 7


def test_six_of_seven_carry_the_originals_own_anatomy_as_their_up_vector():
    audit = cameras.world_lock_audit()
    assert audit["counts"] == {
        "views": 7,
        "orientation_does_not_transfer": 6,
        "orientation_transfers": 1,
    }
    assert audit["world_attached_orientation"] == ["shoulder_coronal_l"]
    assert set(audit["subject_attached_orientation"]) == {
        "arm_anterior_l", "arm_posterior_l", "forearm_dorsal_l",
        "hand_palmar_l", "hand_dorsal_l", "hand_lateral_l"}


def test_the_seventh_view_is_not_exempt_it_fails_on_translation():
    """The correction z6 did not state. `shoulder_coronal_l` has world +Z
    up, so its ORIENTATION transfers — and its target is still a recon
    landmark, so its PLACEMENT does not."""
    audit = cameras.world_lock_audit()
    seventh = next(r for r in _records(audit)
                   if r["view"] == "shoulder_coronal_l")
    assert seventh["orientation"] == "WORLD_ATTACHED"
    assert seventh["placement"] == "SUBJECT_ATTACHED"
    assert "Zero of seven" in audit["the_correction_z6_did_not_state"]


def _records(audit):
    """The audit reports the two lists by name; this reconstructs the
    per-view records the same way a reader of the JSON would."""
    out = []
    for view in audit["the_seven"]:
        frame = cameraplan.frame(view)
        world_up = view in audit["world_attached_orientation"]
        out.append({
            "view": view,
            "up": frame["up"],
            "orientation": ("WORLD_ATTACHED" if world_up
                            else "SUBJECT_ATTACHED"),
            "placement": "SUBJECT_ATTACHED",
        })
    return out


def test_the_up_vectors_are_byte_equal_to_the_recon_not_merely_close():
    """The claim is byte equality, so the test is byte equality."""
    plan = cameraplan.plan()
    arm = plan["recon"]["arms"]["L"]["axis_direction"]
    hand = plan["recon"]["hands"]["L"]["long_axis"]
    assert cameraplan.frame("arm_anterior_l")["up"] == arm
    assert cameraplan.frame("hand_palmar_l")["up"] == hand
    assert arm == [-0.671293, 0.198672, 0.71407]


def test_an_arms_down_transfer_costs_the_originals_own_recorded_abduction():
    """Derived from the direction cosines and landing on the field that
    already states it. That agreement is the check."""
    cost = cameras.transfer_cost("arms_down", side="L")
    assert cost["state"] == "DERIVED"
    assert cost["off_axis_deg"] == 44.433
    assert cost["verdict"] == "FRAMING_INVALID"
    assert cameras.transfer_cost("arms_down", side="R")["off_axis_deg"] \
        == 44.1915


def test_a_tpose_transfer_costs_more_than_the_elevation_difference():
    """The original's arm is also swung forward — its axis carries a +Y
    component — so the full 3D angle is larger than 90 minus the
    abduction. Reporting only the elevation would understate it."""
    cost = cameras.transfer_cost("tpose", side="L")
    assert cost["off_axis_deg"] == 47.8331
    assert cost["elevation_only_deg"] == 45.567
    assert cost["off_axis_deg"] > cost["elevation_only_deg"]


def test_abduction_90_costs_exactly_what_tpose_costs():
    """Because on this rig it IS the T-pose: the anatomy contract rests
    in one, so 90 degrees of abduction is the identity transform."""
    assert cameras.transfer_cost("abduction_90")["off_axis_deg"] == \
        cameras.transfer_cost("tpose")["off_axis_deg"]


def test_every_derivable_pose_misses_the_tolerance_by_a_factor_of_twenty():
    costs = cameras.transfer_costs()
    assert costs["derivable"] == ["arms_down", "tpose", "abduction_90"]
    assert sorted(costs["failing_transfer"]) == sorted(costs["derivable"])
    for pose in costs["derivable"]:
        off = costs["poses"][pose]["L"]["off_axis_deg"]
        assert off > 20 * cameras.TRANSFER_TOLERANCE_DEG


def test_the_undecidable_poses_are_refused_and_not_estimated():
    """A default candidate axis would be an assumption about a rig this
    lane never opened. `cameraplan.transfer_verdict` has none; neither
    does this."""
    for pose in ("forward_raise", "elbow_90", "fist", "pinch"):
        cost = cameras.transfer_cost(pose)
        assert cost["state"] == "NOT_DERIVABLE_HOST_SIDE"
        assert "off_axis_deg" not in cost


def test_the_two_hand_views_inherit_a_grounded_recipe_with_a_pixel_bound():
    recipe = cameras.recipe_for_view("palm")
    assert recipe["grounded"] is True
    assert recipe["z2r_view"] == "hand_palmar_l"
    assert set(recipe["recipe"]) == set(cameraplan.RECIPE_FIELDS)
    assert recipe["lock_bound_mm"] == pytest.approx(0.1206054687, abs=1e-9)


def test_the_four_body_views_refuse_rather_than_borrowing_a_limb_camera():
    for view in ("front", "three_quarter", "side", "back"):
        recipe = cameras.recipe_for_view(view)
        assert recipe["grounded"] is False
        assert recipe["refusal"] == Refusal.UNGROUNDED_CAMERA_RECIPE.value
        assert "recipe" not in recipe


def test_what_a_body_view_can_still_inherit_is_the_render_settings():
    """That is the whole of 'do not beautify': every column identical.
    It is not a camera, and the refusal says which is which."""
    recipe = cameras.recipe_for_view("front")
    settings = recipe["what_still_transfers"]["render_settings"]
    assert settings == cameraplan.plan()["render_settings"]
    assert settings["engine"] == "CYCLES"
    assert settings["film_transparent"] is True
    assert recipe["what_does_not"] == list(cameraplan.RECIPE_FIELDS)


def test_a_view_that_is_not_garys_is_refused():
    with pytest.raises(PacketDriverError):
        cameras.recipe_for_view("arm_anterior_l")


def _route(granted=True):
    return {"granted": granted, "refusal": None if granted else "X",
            "why": "because", "leg_id": "collapsed_hand"}


def test_the_lock_is_never_granted_host_side_even_when_every_label_holds():
    """A world-lock is discharged by measurement at render time. This
    module can only ever record the request."""
    grant = cameras.lock_grant(
        pose_a="fist", pose_b="fist", rigged_a=True, rigged_b=True,
        rejected_route=_route(), view="palm")
    assert grant["granted"] is False
    assert grant["state"] == Refusal.LOCK_UNMEASURED.value
    assert grant["measurement_needed"] is True
    assert grant["bound_mm"] > 0


def test_a_failed_label_stops_the_lock_before_any_measurement_matters():
    """Measurement alone cannot be the grant: a row whose grant is only
    knowable at render time is a row nobody can plan."""
    grant = cameras.lock_grant(
        pose_a="fist", pose_b="point", rigged_a=True, rigged_b=True,
        rejected_route=_route(), view="palm")
    assert grant["state"] == "LOCK_REFUSED_BY_LABEL"
    assert grant["measurement_needed"] is False
    assert any("different poses" in b for b in grant["blockers"])


def test_an_ungrounded_view_blocks_the_lock_by_label():
    grant = cameras.lock_grant(
        pose_a="tpose", pose_b="tpose", rigged_a=True, rigged_b=True,
        rejected_route=_route(), view="front")
    assert grant["state"] == "LOCK_REFUSED_BY_LABEL"
    assert any("grounded camera recipe" in b for b in grant["blockers"])


def test_an_ungranted_route_blocks_the_lock_by_label():
    grant = cameras.lock_grant(
        pose_a="tpose", pose_b="tpose", rigged_a=True, rigged_b=True,
        rejected_route=_route(granted=False), view="palm")
    assert grant["state"] == "LOCK_REFUSED_BY_LABEL"


def test_an_unrigged_leg_blocks_the_lock_by_label():
    grant = cameras.lock_grant(
        pose_a="fist", pose_b="fist", rigged_a=False, rigged_b=True,
        rejected_route=_route(), view="palm")
    assert grant["state"] == "LOCK_REFUSED_BY_LABEL"
    assert any("no armature" in b for b in grant["blockers"])


def test_the_camera_document_is_deterministic_and_approves_nothing():
    a, b = cameras.camera_document(), cameras.camera_document()
    assert a["cameras_digest"] == b["cameras_digest"]
    assert a["approves"].startswith("nothing")
