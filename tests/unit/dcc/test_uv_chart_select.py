"""Whole-source-chart fallback, using real surface and topology controls."""
import copy
import numpy as np
import pytest

from factory.dcc.model import DccContractError


def api():
    from factory.dcc.uv_chart_select import select, verify_selection
    return select, verify_selection


def square():
    u = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5]], dtype=np.float32)
    p = np.column_stack((u, np.zeros(5)))
    s = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    q = np.array([[0, 1, 2], [0, 2, 3]])
    return s, q, p, u


def stacked():
    s, q, p, u = square()
    return np.vstack((s, s+5)), np.vstack((q, q+5)), np.vstack((p, p+[0, 0, 3])), np.vstack((u, u))


def test_valid_reduction_is_verified_and_arrays_immutable():
    select, verify = api(); args = square(); before = [a.copy() for a in args]
    out, report = select(*args)
    np.testing.assert_array_equal(out, args[1])
    assert report['charts'][0]['status'] == 'PROPOSAL_VERIFIED'
    assert report['output_faces'] == 2 and report['acceptance_gate'] is False
    assert report['final_surface']['status'] == 'LOCAL_SURFACE_CHECKS_PASSED'
    assert verify(*args, out, report)['status'] == 'SELECTION_VERIFIED'
    with pytest.raises(ValueError): out[0, 0] = 4
    with pytest.raises(ValueError): out.setflags(write=True)
    for a, b in zip(args, before): np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('defect', ['distance', 'orientation', 'uv_degenerate', 'uv_mixed', 'boundary'])
def test_failed_chart_keeps_whole_original_and_other_chart_reduces(defect):
    select, verify = api(); s, q, p, u = stacked()
    if defect == 'distance': p[4, 2] = .02
    if defect == 'orientation': p[4] = [1.5, .5, 0]
    if defect == 'uv_degenerate': u[4] = u[0]
    if defect == 'uv_mixed': u[4] = [1.5, .5]
    if defect == 'boundary': q[0] = [0, 1, 4]
    out, report = select(s, q, p, u)
    np.testing.assert_array_equal(out, np.vstack((s[:4], q[2:])))
    assert [x['status'] for x in report['charts']] == ['SOURCE_RETAINED', 'PROPOSAL_VERIFIED']
    assert report['charts'][0]['reason']['code'] == 'CHART_VALIDATION_REFUSED'
    assert verify(s, q, p, u, out, report)['status'] == 'SELECTION_VERIFIED'


def test_unchanged_oriented_source_chart_not_recertified_or_reordered():
    select, _ = api(); s, _, p, u = square(); u[:] = 0
    q = s[::-1, [1, 2, 0]]
    out, report = select(s, q, p, u)
    np.testing.assert_array_equal(out, q)
    assert report['charts'][0]['status'] == 'SOURCE_RETAINED'
    assert report['charts'][0]['reason']['code'] == 'SOURCE_UNCHANGED_NOT_REVALIDATED'


@pytest.mark.parametrize('defect', ['cross', 'omitted', 'unused', 'negative', 'float'])
def test_malformed_proposal_refuses_instead_of_silently_repairing(defect):
    select, _ = api(); s, q, p, u = stacked()
    if defect == 'cross': q[0] = [0, 1, 7]
    if defect == 'omitted': q = q[:2]
    if defect == 'unused':
        p = np.vstack((p, [0, 0, 10])); u = np.vstack((u, [0, 0])); q[0, 0] = 10
    if defect == 'negative': q[0, 0] = -1
    if defect == 'float': q = q.astype(float)
    with pytest.raises(DccContractError): select(s, q, p, u)


@pytest.mark.parametrize('defect', ['duplicate', 'overused', 'degenerate'])
def test_invalid_source_geometry_is_refused_even_if_unchanged(defect):
    select, _ = api(); s, _, p, u = square()
    if defect == 'duplicate': s = np.vstack((s, s[0]))
    if defect == 'overused':
        p = np.vstack((p, [0, 0, 1])); u = np.vstack((u, [0, 0]))
        s = np.vstack((s, [0, 4, 5]))
    if defect == 'degenerate': p[4] = p[0]
    with pytest.raises(DccContractError, match='SOURCE_GEOMETRY'): select(s, s, p, u)


def test_compact_chart_distance_bound_uses_global_used_source_span():
    select, _ = api(); s, q, p, u = stacked(); p[5:] += [100, 0, 0]; p[4, 2] = .002
    # This exceeds .001 times the small chart span, but is within the declared global bound.
    out, report = select(s, q, p, u)
    assert len(out) == 4
    assert report['distance_limit'] == pytest.approx(.101)
    assert report['charts'][0]['surface']['distance_limit'] == pytest.approx(.101)
    p = np.vstack((p, [1e6, 0, 0])); u = np.vstack((u, [0, 0]))
    _, again = select(s, q, p, u)
    assert again['distance_limit'] == report['distance_limit']


def cascade():
    s, q, p, u = square()
    pa = p.copy(); pb = p.copy(); pa[4, 2] = .0001; pb[4, 2] = -.0001
    # C's proposed diagonal equals A's ORIGINAL interior edge (0,4).
    # It is absent while A is reduced and reappears when A is restored.
    pc = np.array([pa[0], [.2, -.3, .02], pa[4], [.3, .8, -.0199], [.25, .25, .00015]])
    return (np.vstack((s, (s+5)[:, [0, 2, 1]], s+10)),
            np.vstack((q, (q+5)[:, [0, 2, 1]], q+10)),
            np.vstack((pa, pb, pc)), np.vstack((u, u, u)))


def test_cross_chart_duplicate_restoration_then_new_overused_edge_cascade():
    select, verify = api(); args = cascade()
    out, report = select(*args)
    np.testing.assert_array_equal(out, args[0])
    assert len(report['restoration_rounds']) == 2
    assert report['restoration_rounds'][0]['restored_charts'] == [0, 5]
    assert report['restoration_rounds'][1]['restored_charts'] == [10]
    assert report['final_geometry']['overused_edges'] == 0
    assert report['final_geometry']['duplicate_face_pairs'] == 0
    assert verify(*args, out, report)['status'] == 'SELECTION_VERIFIED'


@pytest.mark.parametrize('tamper', ['selected', 'status', 'reason', 'hash', 'count', 'proposal', 'positions'])
def test_verification_reconstructs_choices_and_distrusts_report(tamper):
    select, verify = api(); s, q, p, u = square(); out, report = select(s, q, p, u)
    out = out.copy(); report = copy.deepcopy(report)
    if tamper == 'selected': out = s
    if tamper == 'status': report['charts'][0]['status'] = 'SOURCE_RETAINED'
    if tamper == 'reason': report['charts'][0]['reason'] = {'code': 'FORGED'}
    if tamper == 'hash': report['array_sha256']['source_indices'] = '0'*64
    if tamper == 'count': report['output_faces'] += 1
    if tamper == 'proposal': q = q[:, [0, 2, 1]]
    if tamper == 'positions': p[4, 2] = .01
    with pytest.raises(DccContractError): verify(s, q, p, u, out, report)


@pytest.mark.parametrize('ratio', [True, -.1, np.nan, np.inf, '0.1'])
def test_invalid_ratio_refused(ratio):
    select, _ = api()
    with pytest.raises(DccContractError): select(*square(), max_distance_ratio=ratio)
