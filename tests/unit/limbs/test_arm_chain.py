import numpy as np
import pytest

from factory.limbs.arm_chain import distribute_chain, flexion_hinge, rotation_to_flexion


def test_partition_moves_elbow_transition_without_changing_mass_or_outside():
    # Would catch a global overwrite, failure to transfer shoulder remnants,
    # or a split still centred on the old far-distal elbow.
    p = np.array([[0, 0, 0], [0, 0, -1], [0, 0, -2], [0, 0, -3]])
    old = np.array([[.2, .6, 0], [.1, .7, 0], [0, .5, .3], [0, .1, .9]])
    got = distribute_chain(p, old, [0, 0, 0], [0, 0, -1], [0, 0, -2],
                           shoulder_width=.2, elbow_width=.2, only=[True, True, True, False])
    np.testing.assert_allclose(got, [[.4, .4, 0], [0, .4, .4], [0, 0, .8], [0, .1, .9]])
    np.testing.assert_allclose(got.sum(axis=1), old.sum(axis=1))


def test_degenerate_segments_refuse_instead_of_fabricating_axis():
    with pytest.raises(ValueError):
        flexion_hinge([0, 0, 0], [0, 1, 0])
    with pytest.raises(ValueError):
        flexion_hinge([1, 0, 0], [1, 0, 0])


def test_fixed_flexion_direction_does_not_follow_a_misleading_rest_triangle():
    # Bending a nearly straight A-pose triangle must not pick a backward
    # direction from tiny landmark depth changes.
    axis = flexion_hinge([0, 0, -1], [0, -1, 0])
    np.testing.assert_allclose(axis, [-1, 0, 0])
    # 8.63 degree carrying angle is retained, not removed by a second axis.
    fore = np.array([.15, 0, -np.sqrt(1-.15**2)])
    delta = rotation_to_flexion([0, 0, -1], fore, axis, 90)
    assert delta == pytest.approx(90)
    # At 90 degrees around -X, Y=-.9887 and Z=0: the wrist is in front.
    with pytest.raises(ValueError):
        rotation_to_flexion([0, 0, -1], fore, axis, 0)


def test_initial_flexion_is_subtracted_from_requested_angle():
    assert rotation_to_flexion([0, 0, -1], [0, -.5, -np.sqrt(.75)], [-1, 0, 0], 90) == pytest.approx(60)


def test_arm_weights_on_torso_do_not_follow_the_raised_humerus():
    # A vest vertex can project beyond the elbow on an infinite arm line.
    # Anatomical support must gate the partition, preserving its mass.
    p = [[0, 0, -1.3], [0, .8, -1.3]]
    old = [[0, 1, 0], [0, 1, 0]]
    got = distribute_chain(p, old, [0, 0, 0], [0, 0, -1], [0, 0, -2],
                           shoulder_width=.2, elbow_width=.2, only=[True, True], arm_support=[1, 0])
    np.testing.assert_allclose(got, [[0, 0, 1], [1, 0, 0]])
