import numpy as np
import pytest

from factory.qa.pose_retarget import relocated_heads


ORDER = ['upper', 'lower', 'hand']
PARENTS = dict(zip(ORDER, [None, 'upper', 'lower']))
REST = dict(zip(ORDER, [np.array([0., 0., 0.]), np.array([1., 0., 0.]), np.array([2., 0., 0.])]))
R90 = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def test_identity_preserves_recorded_heads_exactly():
    recorded = {n: p + [7, 8, 9] for n, p in REST.items()}
    result = relocated_heads(ORDER, PARENTS, REST, REST, recorded, {n: R90 for n in ORDER})
    for n in ORDER:
        np.testing.assert_array_equal(result[n], recorded[n])


def test_proximal_elbow_preserves_wrist_at_rest():
    candidate = {**REST, 'lower': np.array([.9, 0., 0.])}
    result = relocated_heads(ORDER, PARENTS, REST, candidate, REST, {n: np.eye(3) for n in ORDER})
    for n in ORDER:
        np.testing.assert_allclose(result[n], candidate[n], atol=1e-15)


def test_bent_arm_uses_new_segment_lengths_not_old_joint_positions():
    candidate = {**REST, 'lower': np.array([.9, 0., 0.])}
    posed = {**REST, 'hand': np.array([1., 1., 0.])}
    result = relocated_heads(ORDER, PARENTS, REST, candidate, posed,
                             {'upper': np.eye(3), 'lower': R90, 'hand': R90})
    np.testing.assert_allclose(result['lower'], [.9, 0, 0])
    np.testing.assert_allclose(result['hand'], [.9, 1.1, 0])
    assert np.linalg.norm(result['hand'] - result['lower']) == pytest.approx(1.1)


def test_rotation_of_whole_fixture_rotates_answer():
    candidate = {**REST, 'lower': np.array([.9, 0., 0.])}
    posed = {**REST, 'hand': np.array([1., 1., 0.])}
    deltas = {'upper': np.eye(3), 'lower': R90, 'hand': R90}
    Q = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
    result = relocated_heads(ORDER, PARENTS, {n: Q@v for n,v in REST.items()},
                             {n: Q@v for n,v in candidate.items()}, {n: Q@v for n,v in posed.items()},
                             {n: Q@v@Q.T for n,v in deltas.items()})
    np.testing.assert_allclose(result['hand'], Q @ [.9, 1.1, 0])


def test_child_before_parent_refuses():
    with pytest.raises(ValueError, match='must precede'):
        relocated_heads(ORDER[::-1], PARENTS, REST, REST, REST, {n: np.eye(3) for n in ORDER})
