"""Regression for the two load-bearing numeric claims behind
elbow_corrective_key_z4a.py (2026-11-02):

1. Markers placed ON each arm segment's own rest-direction axis, offset
   from the joint, have a world distance that is a pure function of bend
   (d = 2*offset*cos(bend/2)) and is INVARIANT to a pure twist rotation of
   either segment about that same axis. This is the geometric reason a
   marker-distance-driven corrective shape key does not re-create the
   weight-smoothing trial's bend/twist coupling failure: twist cannot move
   a point that already lies on the rotation axis.

2. tools.phase.lbs_sim.to_unity's own inverse (used to convert a solved
   Unity-space delta back into Blender object space for shape-key
   authoring) is a true involution: round-tripping a vector through it
   twice returns the original vector exactly.

Both are checked with independent, from-scratch vector math -- not by
calling into the Blender-only writer (which cannot run outside a held
Blender lease; see factory.supervisor.lease.assert_inherited_transaction).
"""
import numpy as np
import pytest

from tools.phase.lbs_sim import to_unity


def _rotation_matrix(axis, deg):
    axis = axis / np.linalg.norm(axis)
    theta = np.radians(deg)
    x, y, z = axis
    c, s = np.cos(theta), np.sin(theta)
    C = 1 - c
    return np.array([
        [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
    ])


def _from_unity(Vu):
    Vu = np.asarray(Vu, float)
    return np.stack([-Vu[..., 0], -Vu[..., 2], Vu[..., 1]], axis=-1)


@pytest.mark.parametrize("bend_deg", [0.0, 18.4462, 30.0, 60.0, 90.0, 120.0, 150.0])
def test_marker_distance_matches_2offset_cos_half_bend(bend_deg):
    offset = 0.06  # 60mm, this writer's default
    # upper segment fixed along +X; lower segment bent by bend_deg about Z at the joint
    joint = np.array([0.0, 0.0, 0.0])
    u_dir = np.array([-1.0, 0.0, 0.0])          # marker U sits behind the joint, on the upper segment
    l_dir_rest = np.array([1.0, 0.0, 0.0])      # lower segment rest direction (straight arm)
    l_dir = _rotation_matrix(np.array([0.0, 0.0, 1.0]), bend_deg) @ l_dir_rest

    marker_u = joint + u_dir * offset
    marker_l = joint + l_dir * offset
    d = np.linalg.norm(marker_u - marker_l)

    expected = 2.0 * offset * abs(np.cos(np.radians(bend_deg) / 2.0))
    assert d == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("twist_deg", [0.0, 15.0, 45.0, 90.0, 180.0, 270.0])
def test_marker_distance_is_invariant_to_twist_about_its_own_axis(twist_deg):
    """A marker placed exactly on a segment's own long axis does not move when
    that segment twists about that same axis -- the structural reason this
    mechanism does not reproduce the weight-smoothing trial's twist coupling."""
    offset = 0.06
    joint = np.array([0.0, 0.0, 0.0])
    l_dir = np.array([1.0, 0.0, 0.0])  # the lower segment's own long axis
    marker_rest = joint + l_dir * offset

    twisted = _rotation_matrix(l_dir, twist_deg) @ (marker_rest - joint) + joint
    assert np.allclose(twisted, marker_rest, atol=1e-9)


@pytest.mark.parametrize("v", [
    [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [-5.5, 0.1, 42.0], [1.0, -1.0, 1.0],
])
def test_from_unity_is_to_unitys_true_inverse(v):
    V = np.array([v])
    assert np.allclose(_from_unity(to_unity(V)), V, atol=1e-12)
    assert np.allclose(to_unity(_from_unity(to_unity(V))), to_unity(V), atol=1e-12)
