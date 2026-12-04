"""Negative controls for chart coverage, not a visual quality verdict."""
import numpy as np
import pytest

from factory.dcc.model import DccContractError


def sample():
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5]], dtype=np.float32)
    before = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    after = np.array([[0, 1, 2], [3, 0, 2]])
    return before, after, uv


def check(before, after, uv):
    from factory.dcc.uv_planar import validate_planar_charts
    return validate_planar_charts(before, after, uv)


def test_valid_disk_collapse_proves_chart_domain():
    before, after, uv = sample()
    result = check(before, after, uv)
    assert result['changed_charts_verified'] == 1
    assert result['source_unchanged_charts'] == 0
    assert result['acceptance_gate'] is False


def test_negative_orientation_is_valid():
    before, after, uv = sample()
    result = check(before[:, ::-1], after[:, ::-1], uv)
    assert result['changed_charts_verified'] == 1


def test_stacked_disconnected_charts_keep_separate_identity():
    before, after, uv = sample()
    result = check(np.vstack((before, before + 5)), np.vstack((after, after + 5)), np.vstack((uv, uv)))
    assert result['changed_charts_verified'] == 2


def test_output_cannot_join_two_original_charts():
    before, after, uv = sample()
    with pytest.raises(DccContractError, match='chart'):
        check(np.vstack((before, before + 5)), np.array([[0, 1, 7]]), np.vstack((uv, uv)))


def test_missing_chart_refused():
    before, after, uv = sample()
    with pytest.raises(DccContractError, match='missing'):
        check(np.vstack((before, before + 5)), after, np.vstack((uv, uv)))


@pytest.mark.parametrize('after', [np.array([[0, 1, 2]]), np.array([[0, 1, 2], [3, 2, 0]]),
                                  np.array([[0, 1, 2], [3, 0, 2], [0, 1, 2]])])
def test_hole_reversal_duplicate_refused(after):
    before, _, uv = sample()
    with pytest.raises(DccContractError):
        check(before, after, uv)


def test_self_touching_source_boundary_refused_for_changed_chart():
    before, after, uv = sample()
    uv[2] = uv[0]
    with pytest.raises(DccContractError):
        check(before, after, uv)


def test_source_exactly_unchanged_is_not_claimed_revalidated():
    before, _, uv = sample()
    uv[2] = uv[0]
    result = check(before, before[::-1], uv)
    assert result['source_unchanged_charts'] == 1
    assert result['changed_charts_verified'] == 0


def test_two_disks_sharing_one_render_vertex_are_explicitly_unsupported():
    # Conservative supported-domain restriction, not a claim these two disks
    # each have a defective planar embedding when considered independently.
    before, after, uv = sample()
    other_uv = uv + [2, 2]
    other_uv[0] = uv[2]
    remap = np.array([2, 5, 6, 7, 8])
    with pytest.raises(DccContractError, match='boundary'):
        check(np.vstack((before, remap[before])), np.vstack((after, remap[after])),
              np.vstack((uv, other_uv[1:])))


def test_boundary_segment_crossing_touch_and_adjacent_backtrack():
    from factory.dcc.uv_planar import _simple_boundary
    for points in ([[0, 0], [1, 1], [0, 1], [1, 0]],
                   [[0, 0], [1, 0], [.5, 0], [1, 1], [0, 1]],
                   [[0, 0], [1, 0], [1, 1], [.5, 0], [0, 1]]):
        with pytest.raises(DccContractError):
            _simple_boundary(np.array(points, dtype=float))


def test_collinear_forward_boundary_edges_are_allowed():
    from factory.dcc.uv_planar import _simple_boundary
    _simple_boundary(np.array([[0, 0], [.5, 0], [1, 0], [1, 1], [0, 1]], dtype=float))


def test_non_float32_uv_and_non_integer_indices_refused():
    before, after, uv = sample()
    with pytest.raises(DccContractError):
        check(before.astype(float), after, uv)
    uv = uv.astype(float)
    uv[4, 0] = 1 / 3
    with pytest.raises(DccContractError):
        check(before, after, uv)
