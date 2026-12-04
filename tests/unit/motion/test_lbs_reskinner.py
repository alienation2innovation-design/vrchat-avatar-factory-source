"""The host re-skinner, and the four ways it is allowed to refuse.

The clearance certificate certified 0 of 84 intervals on the 8.4.0
candidate, and the reason was never the geometry. With no per-vertex
weights recorded, every vertex had to be charged against every digit's
chain: the travel bound came out at 6.70-16.87 mm against a largest
measured movement of 4.3473 mm, so nothing could clear it. Gary's ruling
of 2026-09-06 authorised one read-only probe run to record the weights.

This file guards the module that uses them. Two things have to hold, and
they are different things:

* the deformation must actually BE linear blend skinning, because the
  whole bound rests on a vertex being a convex combination of rigid
  images. Dual-quaternion blending, bone envelopes, a deforming modifier
  stacked after the armature and a live shape key each break that;
* and the re-skinner must REPRODUCE the mesh. The first pivot
  reconstruction in this campaign was wrong by 39.6 mm and looked
  entirely plausible, so "the maths is the right maths" is not evidence.

One judgement is recorded here rather than hidden. The 8.4.0 mesh carries
62 shape keys, because the hand shares a mesh with the LB-FACE1 head. The
probe records that they EXIST but not their values, and existence is not
liveness. Refusing the whole method on that would be refusing it on a
fact nobody measured, so `applicability` defers it and the frame-by-frame
falsifier decides -- which it did: every recorded frame reproduces, so no
key moved these vertices on this trajectory.
"""
from __future__ import annotations

import math

import pytest

from factory.motion import lbs
from factory.motion import pinchcontinuity as cont

LBS_OK = {
    "armature_modifier_index": 0,
    "modifier_stack": [{"name": "Armature", "type": "ARMATURE"}],
    "modifiers_after_armature": [],
    "shape_keys_present": False,
    "shape_key_count": 0,
    "use_bone_envelopes": False,
    "use_deform_preserve_volume": False,
    "use_vertex_groups": True,
}

#: One 90 degree hinge at the origin, and a second at (10,0,0).
CHAIN = [((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 90.0),
         ((10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 90.0)]
JOINTS = {"Thumb": CHAIN}


# ------------------------------------------------------------------
# WHEN A HOST MAY NOT STAND IN FOR THE ARMATURE
# ------------------------------------------------------------------


def test_plain_linear_blend_skinning_is_applicable():
    assert lbs.applicability(LBS_OK)["status"] == lbs.PASS


@pytest.mark.parametrize("field,value,fragment", [
    ("use_deform_preserve_volume", True, "dual"),
    ("use_bone_envelopes", True, "envelopes"),
    ("use_vertex_groups", False, "do not drive"),
])
def test_each_way_of_breaking_the_premise_refuses(field, value, fragment):
    verdict = lbs.applicability(dict(LBS_OK, **{field: value}))

    assert verdict["status"] == lbs.NOT_APPLICABLE
    assert any(fragment in reason for reason in verdict["reasons"])


def test_a_deforming_modifier_after_the_armature_refuses():
    verdict = lbs.applicability(
        dict(LBS_OK, modifiers_after_armature=["LATTICE"]))

    assert verdict["status"] == lbs.NOT_APPLICABLE
    assert any("AFTER the armature" in r for r in verdict["reasons"])


def test_a_non_deforming_modifier_after_the_armature_does_not():
    """A mask hides faces; it does not move them."""
    assert lbs.applicability(
        dict(LBS_OK, modifiers_after_armature=["MASK"]))["status"] == lbs.PASS


def test_every_reason_is_reported_not_just_the_first():
    verdict = lbs.applicability(dict(
        LBS_OK, use_deform_preserve_volume=True, use_bone_envelopes=True))

    assert len(verdict["reasons"]) == 2


def test_existing_shape_keys_are_deferred_to_the_falsifier_not_refused():
    """Existence is not liveness. Refusing here would refuse the method
    on a fact nobody measured."""
    verdict = lbs.applicability(
        dict(LBS_OK, shape_keys_present=True, shape_key_count=62))

    assert verdict["status"] == lbs.PASS
    assert verdict["decided_by_the_falsifier"]
    assert "62 shape key" in verdict["decided_by_the_falsifier"][0]


def test_a_missing_armature_modifier_refuses():
    verdict = lbs.applicability(dict(LBS_OK, armature_modifier_index=None))

    assert verdict["status"] == lbs.NOT_APPLICABLE


# ------------------------------------------------------------------
# WHAT CARRIES A VERTEX
# ------------------------------------------------------------------


def test_a_bone_is_carried_by_its_own_joint_and_its_ancestors_only():
    transforms = lbs.bone_transforms(JOINTS, 1.0, "Left")

    # The proximal bone turns 90 degrees about the origin.
    assert cont.place(transforms["LeftThumbProximal"],
                      (10.0, 0.0, 0.0)) == pytest.approx(
        (0.0, 10.0, 0.0), abs=1e-9)
    # The intermediate bone turns by its own joint AND its parent's.
    assert cont.place(transforms["LeftThumbIntermediate"],
                      (20.0, 0.0, 0.0)) == pytest.approx(
        (-10.0, 10.0, 0.0), abs=1e-9)


def test_an_undriven_bone_leaves_its_vertices_exactly_where_they_are():
    """`LeftHand` and `LeftLowerArm` carry 1,681 of this hand's 1,776
    vertices. Charging them for the thumb's sixty degrees is what made
    the old bound useless."""
    rest = {1: (50.0, 50.0, 0.0)}
    weights = {1: {"LeftHand": 1.0}}

    placed, unknown = lbs.skin(rest, weights, JOINTS, 1.0, "Left")

    assert placed[1] == pytest.approx((50.0, 50.0, 0.0))
    assert unknown == []


def test_a_blended_vertex_lands_between_its_bones_not_on_one_of_them():
    rest = {1: (10.0, 0.0, 0.0)}
    half = {1: {"LeftThumbProximal": 0.5, "LeftHand": 0.5}}

    placed, _ = lbs.skin(rest, half, JOINTS, 1.0, "Left")

    # Half way between (0,10,0) and the unmoved (10,0,0).
    assert placed[1] == pytest.approx((5.0, 5.0, 0.0), abs=1e-9)


def test_a_vertex_with_no_recorded_influence_stays_at_rest():
    placed, _ = lbs.skin({1: (3.0, 4.0, 5.0)}, {}, JOINTS, 1.0, "Left")

    assert placed[1] == pytest.approx((3.0, 4.0, 5.0))


# ------------------------------------------------------------------
# THE FALSIFIER
# ------------------------------------------------------------------


def _subject(positions_by_frac):
    return {"frames": [{"frac": frac, "positions_mm": positions}
                       for frac, positions in positions_by_frac]}


def test_a_reskinner_that_reproduces_every_frame_passes():
    rest = {1: (10.0, 0.0, 0.0)}
    weights = {1: {"LeftThumbProximal": 1.0}}
    posed = lbs.skin(rest, weights, JOINTS, 1.0, "Left")[0]

    result = lbs.falsify(
        _subject([(0.0, rest), (1.0, posed)]), weights, JOINTS, "Left",
        tolerance_mm=1e-9, deformation_facts=LBS_OK)

    assert result["status"] == lbs.PASS
    assert result["frames_replayed"] == 2
    assert result["disagreeing_vertex_count"] == 0


def test_a_reskinner_that_misses_the_mesh_fails_and_names_the_vertices():
    rest = {1: (10.0, 0.0, 0.0), 2: (20.0, 0.0, 0.0)}
    weights = {1: {"LeftThumbProximal": 1.0}, 2: {"LeftHand": 1.0}}
    wrong = dict(lbs.skin(rest, weights, JOINTS, 1.0, "Left")[0])
    wrong[2] = (wrong[2][0] + 5.0, wrong[2][1], wrong[2][2])

    result = lbs.falsify(
        _subject([(0.0, rest), (1.0, wrong)]), weights, JOINTS, "Left",
        tolerance_mm=1e-6, deformation_facts=LBS_OK)

    assert result["status"] == lbs.FAIL
    assert result["disagreeing_vertex_count"] == 1
    assert result["disagreeing_vertices"][0]["vertex"] == 2
    assert result["disagreeing_vertices"][0]["error_mm"] == pytest.approx(5.0)


def test_the_falsifier_refuses_before_replaying_when_the_premise_is_broken():
    """A NOT_APPLICABLE deformation must not be replayed and reported as
    a numeric near-miss."""
    result = lbs.falsify(
        _subject([(0.0, {1: (0.0, 0.0, 0.0)})]), {}, JOINTS, "Left",
        tolerance_mm=1.0,
        deformation_facts=dict(LBS_OK, use_deform_preserve_volume=True))

    assert result["status"] == lbs.NOT_APPLICABLE
    assert result["frames_replayed"] == 0
    assert result["applicability"]["status"] == lbs.NOT_APPLICABLE


def test_a_trajectory_without_an_exact_rest_frame_stops():
    result = lbs.falsify(
        _subject([(0.5, {1: (0.0, 0.0, 0.0)})]), {}, JOINTS, "Left",
        tolerance_mm=1.0, deformation_facts=LBS_OK)

    assert result["status"] == lbs.STOP


# ------------------------------------------------------------------
# THE BOUND THE WEIGHTS BUY
# ------------------------------------------------------------------


def test_a_palm_weighted_vertex_is_charged_no_travel_at_all():
    rest = {1: (50.0, 50.0, 0.0)}

    bounds = lbs.weighted_displacement_bounds(
        rest, {1: {"LeftHand": 1.0}}, JOINTS, 0.0, 1.0, "Left")

    assert bounds[1] == 0.0


def test_a_thumb_weighted_vertex_is_charged_its_own_chain():
    rest = {1: (50.0, 50.0, 0.0)}

    bounds = lbs.weighted_displacement_bounds(
        rest, {1: {"LeftThumbProximal": 1.0}}, JOINTS, 0.0, 1.0, "Left")

    assert bounds[1] > 0.0


def test_the_weighted_bound_never_exceeds_the_unweighted_one():
    """Tighter, and derived from the SAME premise -- a convex combination
    is bounded by the largest of its rigid images."""
    rest = {1: (50.0, 50.0, 0.0), 2: (5.0, 1.0, 0.0)}
    end = {1: (50.0, 50.0, 0.0), 2: (5.0, 1.0, 0.0)}
    weights = {1: {"LeftHand": 1.0},
               2: {"LeftThumbProximal": 0.5, "LeftHand": 0.5}}

    weighted = lbs.weighted_displacement_bounds(
        rest, weights, JOINTS, 0.0, 1.0, "Left")
    unweighted = cont.vertex_displacement_bounds(
        JOINTS, rest, end, 0.0, 1.0)

    for vertex in rest:
        assert weighted[vertex] <= unweighted[vertex] + 1e-12


def test_the_bound_still_covers_the_movement_it_has_to_cover():
    """Tightening a bound that no longer bounds anything would be the
    whole point missed."""
    rest = {1: (10.0, 0.0, 0.0)}
    weights = {1: {"LeftThumbProximal": 1.0}}
    posed = lbs.skin(rest, weights, JOINTS, 1.0, "Left")[0]

    bounds = lbs.weighted_displacement_bounds(
        rest, weights, JOINTS, 0.0, 1.0, "Left")

    assert math.dist(rest[1], posed[1]) <= bounds[1]
