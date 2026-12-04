"""factory.limbs.helperevidence: a helper's roll against its carrier, from the
bound frames. Positive cancellation and negative doubled / reversed controls,
with bends and near-180 degree rolls (Codex 2026-09-29: the old metric read a
doubled +90/+90 twist as a 0 degree departure)."""
from __future__ import annotations

import math

import pytest

from factory.limbs import helperevidence as E

X = (1.0, 0.0, 0.0)   # the aim (segment) axis, world, at rest
I = (1.0, 0.0, 0.0, 0.0)


def q(axis, deg):
    h = math.radians(deg) / 2
    n = math.sqrt(sum(c * c for c in axis))
    return (math.cos(h), *(math.sin(h) * c / n for c in axis))


def pose(parent_roll, helper_local_roll, bend=0.0):
    """carrier fixed; the parent (the limb) bends about Z then rolls about its
    own axis; the helper is the parent's child with an extra local roll."""
    parent = E._qmul(q((0, 0, 1), bend), q(X, parent_roll))
    helper = E._qmul(parent, q(X, helper_local_roll))
    aim_now = E._rot(parent, X)
    return helper, aim_now


@pytest.mark.parametrize("roll", [30.0, 90.0, 150.0, 179.0])
@pytest.mark.parametrize("bend", [0.0, 60.0, 120.0])
def test_a_helper_that_cancels_its_parents_roll_departs_zero(roll, bend):
    h, aim = pose(roll, -roll, bend)
    assert abs(E.roll_against_carrier(I, I, I, h, X)) < 1e-6
    assert E.aim_error(I, h, X, aim) < 1e-6


@pytest.mark.parametrize("bend", [0.0, 60.0, 120.0])
def test_a_helper_that_doubles_its_parents_roll_is_caught(bend):
    h, _ = pose(90.0, 90.0, bend)
    assert abs(abs(E.roll_against_carrier(I, I, I, h, X)) - 180.0) < 1e-6


@pytest.mark.parametrize("roll,expected", [(45.0, 45.0), (120.0, 120.0), (-60.0, 60.0)])
def test_a_helper_that_rides_its_parent_without_cancelling_reads_the_full_roll(roll, expected):
    h, _ = pose(roll, 0.0, 70.0)
    assert abs(abs(E.roll_against_carrier(I, I, I, h, X)) - expected) < 1e-6


def test_a_reversed_partial_cancel_is_caught():
    h, _ = pose(60.0, 60.0 * 0.5, 30.0)     # rolled the WRONG way by half
    assert abs(E.roll_against_carrier(I, I, I, h, X)) == pytest.approx(90.0)


def test_near_180_the_metric_reports_the_true_rotation():
    """120 doubled is 240 = -120: a 120 degree departure, not 0."""
    h, _ = pose(120.0, 120.0, 45.0)
    assert abs(E.roll_against_carrier(I, I, I, h, X)) == pytest.approx(120.0)
    h, _ = pose(179.0, -179.0, 45.0)
    assert abs(E.roll_against_carrier(I, I, I, h, X)) < 1e-6


def test_an_aim_that_did_not_follow_the_segment_is_caught():
    h, aim = pose(0.0, 0.0, 90.0)
    stuck = I                                   # the helper never moved
    assert E.aim_error(I, stuck, X, aim) == pytest.approx(90.0)


def test_non_identity_carrier_and_rest_frames():
    c0 = q((0.3, 0.9, 0.1), 40.0)
    h0 = E._qmul(c0, q((1, 2, 3), 25.0))
    seg = E._unit(E._rot(h0, (0.0, 1.0, 0.0)))  # aim along the helper's local +Y
    c = E._qmul(q((1, 0, 0), 70.0), c0)          # the carrier moved
    good = E._qmul(c, E._qmul(E._qinv(c0), h0))  # the helper rode the carrier exactly
    assert abs(E.roll_against_carrier(c0, h0, c, good, seg)) < 1e-6
    bad = E._qmul(good, q((0.0, 1.0, 0.0), 50.0))  # plus a 50 deg roll about its aim
    assert abs(E.roll_against_carrier(c0, h0, c, bad, seg)) == pytest.approx(50.0)


# --- design conformance: the bound axes, positive and negative -------------------

def _up_helper_pose(parent_roll, helper_extra_roll, bend):
    """an elbow-anchored helper aimed along +X at a source 1 m away, its up axis
    local +Z toward an up object ON THE HINGE (+Z, the design), after the limb
    bends about that hinge and rolls; a correct helper keeps +Z on the hinge."""
    limb = E._qmul(q((0, 0, 1), bend), q(X, parent_roll))
    src = E._rot(limb, (1.0, 0.0, 0.0))
    aim_frame = q((0, 0, 1), bend)                              # swing only: up stays +Y-ish
    helper = E._qmul(aim_frame, q(X, helper_extra_roll))
    return helper, src


@pytest.mark.parametrize("bend", [0.0, 60.0, 120.0])
@pytest.mark.parametrize("roll", [30.0, 90.0, 179.0])
def test_a_conforming_up_helper_reads_zero_whatever_its_limb_rolls(bend, roll):
    h, src = _up_helper_pose(roll, 0.0, bend)
    err = E.up_helper_error(h, (1, 0, 0), (0, 0, 1), src, (0.0, 0.0, 0.2), (0.0, 0.0, 0.0))
    assert err < 1e-6


@pytest.mark.parametrize("bend", [0.0, 60.0, 120.0])
def test_a_doubled_or_reversed_roll_is_a_design_error_of_its_size(bend):
    h, src = _up_helper_pose(90.0, 90.0, bend)                  # Codex's doubled +90/+90
    assert E.up_helper_error(h, (1, 0, 0), (0, 0, 1), src, (0.0, 0.0, 0.2), (0, 0, 0)) == pytest.approx(90.0)
    h, src = _up_helper_pose(60.0, -120.0, bend)                 # rolled the wrong way
    assert E.up_helper_error(h, (1, 0, 0), (0, 0, 1), src, (0.0, 0.0, 0.2), (0, 0, 0)) == pytest.approx(120.0)
    h, src = _up_helper_pose(179.0, 179.0, bend)                 # near 180: its true size
    assert E.up_helper_error(h, (1, 0, 0), (0, 0, 1), src, (0.0, 0.0, 0.2), (0, 0, 0)) == pytest.approx(179.0)


def test_a_swing_only_helper_conforms_only_to_the_minimal_swing():
    parent = q((0, 1, 0), 20.0)
    for bend_axis, bend in (((0, 0, 1), 80.0), ((0, 1, 0), 120.0), ((1, 1, 0), 150.0)):
        swing = q(bend_axis, bend)
        # the helper's rest aim is parent-local +X; the arm now points along swing(+X)
        src_local = E._rot(swing, (1.0, 0.0, 0.0))
        src = E._rot(parent, src_local)
        good = E._qmul(parent, E._from_to((1.0, 0.0, 0.0), E._unit(src_local)))
        assert E.swing_helper_error(parent, parent, parent, good, (1, 0, 0), src, (0, 0, 0)) < 1e-4
        rolled = E._qmul(good, q(X, 40.0))                       # swing plus a roll: not the design
        assert E.swing_helper_error(parent, parent, parent, rolled, (1, 0, 0), src, (0, 0, 0)) == pytest.approx(40.0)
        stuck = parent                                           # never moved (920586cc, 0.00 deg)
        assert E.swing_helper_error(parent, parent, parent, stuck, (1, 0, 0), src, (0, 0, 0)) > 30.0
