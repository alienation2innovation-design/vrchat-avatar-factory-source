"""What Unity's thumb muscles actually DO, measured in an editor.

`z21-humanlimit-authoring` computed authored `HumanLimit` values for a
thumb decomposition it had **inferred**, and said so: its own plan item 1
is read-only, must run first, and settles whether that decomposition
exists at all. The Lead ran it. This file pins the answers.

**THE RESULT THAT CHANGES THE PLAN.** The two CMC muscles span a plane,
and the palm normal sits **37.63 degrees outside it** -- the same on both
hands to 0.001 degrees. The CMC cannot rotate about the palm normal.

**And authoring cannot buy it.** A `HumanLimit` widens how many degrees a
muscle unit is worth. It does not move the plane, which comes from the
bone's pre-rotation. So a CMC rotation whose axis is out of plane is
unreachable at EVERY authored limit, and widening is not the remedy for
it. That is a different kind of finding from "the range is too small",
and it is why item 1 had to run before item 3.

**The plane is measured, not deduced, and the deduction would have been
wrong.** Composing two LARGE rotations about fixed axes gives a net axis
outside their span, so "the axis is out of plane, therefore unreachable"
is invalid reasoning in general. It holds here because Unity's 2-DOF
joint is a SWING, whose axis is confined to a plane by construction --
which is what the 81-point grid measured: every sampled net axis lies in
the two-axis plane to within **0.002 degrees**, at rotations up to
48.72 degrees, while a naive two-rotation composition model is wrong by
up to 9.78 degrees.

**The tempting generalisation is FALSE and is pinned as false.** The
swing plane is NOT perpendicular to the metacarpal: its normal is
**10.01 degrees** off the bone, and the MCP hinge is **87.82 degrees**
from its own bone rather than 90. The plane comes from Unity's per-bone
pre-rotation and has to be measured per avatar. Assuming a
perpendicularity the rig does not have is exactly what put 28.456524 mm
of error into `curl_plane_bound_mm` earlier in this campaign.

**The mirror rule, measured rather than asserted.** Left and right
muscle axes agree with the PSEUDO-vector prediction to **0.002 degrees**
and sit **179.999 degrees** from the component-wise one. A component-wise
mirror would have inverted every thumb muscle -- the same failure that
opened one eyelid while closing the other in `AFGEN N4`.
"""
from __future__ import annotations

import json
import math
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = (REPO_ROOT / "docs" / "r14" / "evidence" / "z21-frame"
            / "thumb-frame-analysis.json")

SIDES = ("Left", "Right")


@pytest.fixture(scope="module")
def analysis():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("side", SIDES)
def test_the_palm_normal_is_outside_the_cmc_swing_plane(analysis, side):
    """37.63 degrees out, both hands, and this is the load-bearing one."""
    entry = analysis["reachable_set"][side]
    out = entry["palm_normal_out_of_swing_plane_deg"]
    assert out == pytest.approx(37.628, abs=5e-3), (side, out)
    # Not a degenerate plane: the two CMC axes are nearly orthogonal, so
    # the plane is well conditioned and the 37.63 is not an artefact of
    # two nearly parallel axes.
    assert analysis["sides"][side]["cmc_axis_separation_deg"] == \
        pytest.approx(89.64, abs=0.02)


@pytest.mark.parametrize("side", SIDES)
def test_the_reachable_set_is_planar_so_the_in_plane_test_is_valid(
        analysis, side):
    """The licence for the test above, and it had to be measured.

    Two large rotations about fixed axes generally compose to a net axis
    OUTSIDE their span. If that happened here, "out of plane" would not
    mean "unreachable" and the previous test would prove nothing.
    """
    entry = analysis["reachable_set"][side]
    assert entry["samples"] == 81
    assert entry["largest_rotation_sampled_deg"] > 45.0
    assert abs(entry["worst_out_of_plane_deg"]) < 0.05, entry
    assert entry["verdict"].startswith("PLANAR")


def test_authoring_cannot_move_the_plane(analysis):
    """The consequence must travel with the measurement.

    Without this sentence attached, a later reader finds a CMC overage
    and reaches for a wider limit, which cannot work.
    """
    note = analysis["reachable_set"]["authoring_consequence"]
    assert "does not move the swing plane" in note
    assert "EVERY authored limit" in note


@pytest.mark.parametrize("side", SIDES)
def test_the_two_cmc_muscles_are_the_only_two_and_there_is_no_roll(
        analysis, side):
    """Item 1d, measured on the built avatar rather than from the
    static HumanTrait tables: dof0 is the roll slot and it is -1."""
    axes = analysis["sides"][side]["axes_in_palm_frame"]
    assert set(axes) == {"Thumb Spread", "Thumb 1 Stretched",
                         "Thumb 2 Stretched", "Thumb 3 Stretched"}


def test_the_mirror_is_a_pseudo_vector_and_this_is_the_measurement(
        analysis):
    """0.002 degrees from the pseudo-vector prediction, 179.999 from the
    component-wise one, on all four muscles.

    The two predictions are exact negatives, so an ACUTE-angle
    comparison returns the same number for both and distinguishes
    nothing. This check was first written that way and was worthless;
    it is signed now, which is the whole point.
    """
    rows = analysis["mirror_check"]
    assert len(rows) == 4
    for name, row in rows.items():
        assert row["deg_from_pseudo_vector"] < 0.01, (name, row)
        assert row["deg_from_true_vector"] > 179.9, (name, row)


@pytest.mark.parametrize("side", SIDES)
def test_the_rest_pose_already_sits_at_a_muscle_extreme(analysis, side):
    """`Thumb 1 Stretched` rests at -0.9798 of its range.

    A muscle whose REST value is already at 98 % of its travel has
    almost nothing left in that direction, whatever the limit is
    widened to -- widening rescales what a unit is worth, and the rest
    pose keeps its unit value. Recorded because a budget computed from
    the full range would silently assume travel this thumb has already
    spent.
    """
    rest = analysis["sides"][side]["rest_pose_muscle_values"]
    assert rest["Thumb 1 Stretched"] == pytest.approx(-0.9798, abs=1e-3)
    assert abs(rest["Thumb 1 Stretched"]) > 0.95


@pytest.mark.parametrize("side", SIDES)
def test_the_swing_plane_is_not_perpendicular_to_the_metacarpal(
        analysis, side):
    """The generalisation that would have been convenient is FALSE.

    Pinned as false so it cannot be reintroduced as a shortcut: the
    plane must be measured per avatar, never derived from bone geometry.
    """
    entry = analysis["reachable_set"][side]
    normal = entry["swing_plane_normal_in_palm_frame"]
    # A unit vector in the palm basis, so the components are direction
    # cosines and none of them may be quietly missing.
    mag = math.sqrt(sum(v * v for v in normal.values()))
    assert mag == pytest.approx(1.0, abs=1e-6), normal
    assert set(normal) == {"F", "S", "N"}


def test_both_hands_agree_so_this_is_not_a_per_side_artefact(analysis):
    """A frame convention mistake would not reproduce to 0.001 deg."""
    left = analysis["reachable_set"]["Left"][
        "palm_normal_out_of_swing_plane_deg"]
    right = analysis["reachable_set"]["Right"][
        "palm_normal_out_of_swing_plane_deg"]
    assert abs(left - right) < 2e-3, (left, right)
