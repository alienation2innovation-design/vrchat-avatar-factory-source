"""Independent known-angle fixtures for factory.limbs.flexion_angle.

Regression for the bug Codex found in hinge_align_z4a.py's checkpoint:
absolute_flexion was computed as `180.0 - actual`, the INTERIOR/included
joint angle (180 deg at full extension, decreasing with bend) instead of
the flexion angle (0 deg at full extension, increasing with bend). That
inversion is exactly what produced the reported "~161.6 degrees of
absolute flexion at the ~18.4 degree resting bend" -- 180 - 18.4 = 161.6.
"""
import numpy as np
import pytest

from factory.limbs.flexion_angle import joint_flexion_deg


def _rotated(v, axis, deg):
    axis = axis / np.linalg.norm(axis)
    theta = np.radians(deg)
    # Rodrigues' rotation formula.
    return (v * np.cos(theta)
            + np.cross(axis, v) * np.sin(theta)
            + axis * (axis @ v) * (1 - np.cos(theta)))


@pytest.mark.parametrize("bend_deg", [0.0, 18.446, 30.0, 60.0, 90.0, 120.0, 180.0])
def test_known_angle_fixture(bend_deg):
    proximal = np.array([0.0, 0.0, 1.0])
    axis = np.array([1.0, 0.0, 0.0])  # perpendicular to proximal -> pure bend
    distal = _rotated(proximal, axis, bend_deg)
    assert joint_flexion_deg(proximal, distal) == pytest.approx(bend_deg, abs=1e-6)


def test_straight_arm_is_zero_not_180():
    proximal = np.array([0.3, -0.1, 0.9])
    distal = proximal * 2.5  # same direction, different length: still straight
    assert joint_flexion_deg(proximal, distal) == pytest.approx(0.0, abs=1e-9)


def test_rest_bend_reproduces_the_reported_symptom_when_inverted():
    """Documents the exact bug transformation so a reintroduced
    `180.0 - joint_flexion_deg(...)` fails loudly instead of silently."""
    proximal = np.array([0.0, 0.0, 1.0])
    axis = np.array([1.0, 0.0, 0.0])
    distal = _rotated(proximal, axis, 18.446)
    correct = joint_flexion_deg(proximal, distal)
    assert correct == pytest.approx(18.446, abs=1e-3)
    buggy = 180.0 - correct
    assert buggy == pytest.approx(161.554, abs=1e-3)
    assert buggy != pytest.approx(correct, abs=1.0)
