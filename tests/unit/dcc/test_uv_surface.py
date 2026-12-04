"""Synthetic controls for the independent source-chart surface check."""
import numpy as np
import pytest

from factory.dcc.model import DccContractError


def validate(*args, **kwargs):
    from factory.dcc.uv_surface import validate_surface
    return validate_surface(*args, **kwargs)


def square():
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [.5, .5]], float)
    xyz = np.column_stack((uv, np.zeros(5)))
    source = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])
    output = np.array([[0, 1, 2], [0, 2, 3]])
    return source, output, xyz, uv


def test_valid_planar_reduction_checks_every_new_face_without_mutation():
    args = square(); before = [a.copy() for a in args]
    result = validate(*args)
    assert result['status'] == 'LOCAL_SURFACE_CHECKS_PASSED'
    assert result['new_faces_checked'] == 2
    assert result['exact_source_faces'] == 0
    assert result['max_distance'] == pytest.approx(0)
    assert result['max_coverage_relative_error'] < 1e-10
    assert result['output_mutual_overlap'] == 'UNVERIFIED'
    assert result['acceptance_gate'] is False
    for a, original in zip(args, before): np.testing.assert_array_equal(a, original)


def test_uncovered_concave_chart_region_is_refused():
    uv = np.array([[0,0],[2,0],[2,2],[1,1],[0,2]], float)
    xyz = np.column_stack((uv, np.zeros(5)))
    source = np.array([[0,1,3],[1,2,3],[0,3,4]])
    with pytest.raises(DccContractError, match='UV_COVERAGE'):
        validate(source, np.array([[0,1,2],[0,2,4]]), xyz, uv)


def test_overlap_and_gap_area_cancellation_is_refused():
    source, output, xyz, uv = square()
    source[1] = source[0]  # area duplicated equals missing area in first output triangle
    with pytest.raises(DccContractError, match='SOURCE_UV_OVERLAP'):
        validate(source, output, xyz, uv)


def test_stacked_uv_charts_are_kept_separate():
    source, output, xyz, uv = square()
    other = xyz + [0, 0, 3]
    result = validate(np.vstack([source, source+5]), np.vstack([output,output+5]),
                      np.vstack([xyz,other]), np.vstack([uv,uv]))
    assert result['source_charts'] == 2
    assert result['new_faces_checked'] == 4


def test_triangle_mixing_original_charts_is_refused():
    source, _, xyz, uv = square()
    with pytest.raises(DccContractError, match='OUTPUT_CHART'):
        validate(np.vstack([source,source+5]), np.array([[0,1,7]]),
                 np.vstack([xyz,xyz+[0,0,3]]), np.vstack([uv,uv]))


def test_valid_uv_but_opposing_geometric_patch_is_refused():
    source, output, xyz, uv = square()
    xyz[4] = [1.5,.5,0]  # one source geometric face folds; all source UV signs remain positive
    with pytest.raises(DccContractError, match='GEOMETRIC_ORIENTATION'):
        validate(source, output, xyz, uv, max_distance_ratio=2)


def test_exact_oriented_original_faces_are_exempt_from_new_face_rules():
    source, _, xyz, uv = square(); xyz[4] = [1.5,.5,0]
    result = validate(source, source[:,[1,2,0]], xyz, uv)
    assert result['exact_source_faces'] == 4
    assert result['new_faces_checked'] == 0
    assert result['source_self_overlap_outside_new_output_domains'] == 'UNVERIFIED'


def test_reversed_original_triangle_is_not_exempt():
    source, _, xyz, uv = square()
    with pytest.raises(DccContractError, match='OUTPUT_UV_ORIENTATION'):
        validate(source, source[:,[0,2,1]], xyz, uv)


def test_distance_maximum_includes_clipped_source_interior_vertex():
    source, output, xyz, uv = square(); xyz[4,2] = .01
    with pytest.raises(DccContractError, match='SURFACE_DISTANCE'):
        validate(source, output, xyz, uv)
    result = validate(source, output, xyz, uv, max_distance_ratio=.02)
    assert result['max_distance'] == pytest.approx(.01)
    assert result['distance_limit'] == pytest.approx(.02)


def test_distance_uses_source_used_vertices_not_unused_outlier():
    source, output, xyz, uv = square(); xyz[4,2] = .01
    with pytest.raises(DccContractError, match='SURFACE_DISTANCE'):
        validate(source, output, np.vstack([xyz,[1e6,0,0]]), np.vstack([uv,[2,2]]))


def test_new_output_triangle_cannot_use_unreferenced_source_vertex():
    source, _, xyz, uv = square()
    with pytest.raises(DccContractError, match='OUTPUT_CHART'):
        validate(source, np.array([[0,1,5]]), np.vstack([xyz,[.5,.2,0]]), np.vstack([uv,[.5,.2]]))


def test_source_mixed_uv_orientation_refused_when_chart_changes():
    source, output, xyz, uv = square(); source[1] = source[1, [0,2,1]]
    with pytest.raises(DccContractError, match='SOURCE_UV_ORIENTATION'):
        validate(source, output, xyz, uv)


def test_source_degenerate_uv_refused_when_chart_changes():
    source, output, xyz, uv = square(); uv[4] = [.5,0]
    with pytest.raises(DccContractError, match='SOURCE_UV_DEGENERATE'):
        validate(source, output, xyz, uv)


@pytest.mark.parametrize('ratio', [-1, np.nan, np.inf, True, '0.1'])
def test_invalid_distance_contract_refused(ratio):
    with pytest.raises(DccContractError, match='INPUT'):
        validate(*square(), max_distance_ratio=ratio)


@pytest.mark.parametrize('which', [2,3])
def test_nonfinite_attributes_refused(which):
    args = list(square()); args[which][0,0] = np.nan
    with pytest.raises(DccContractError, match='INPUT'):
        validate(*args)


@pytest.mark.parametrize('bad', [np.array([[0.,1.,2.]]), np.array([[0,1,999]]),
                                  np.array([[0,1,-1]]), np.array([[True,False,True]]),
                                  np.empty((0,3),int)])
def test_invalid_output_indices_refused(bad):
    source, _, xyz, uv = square()
    with pytest.raises(DccContractError, match='INPUT'):
        validate(source, bad, xyz, uv)


@pytest.mark.parametrize('scale,offset', [(1e-5,0), (2,10000), (1,0)])
def test_uv_scale_and_translation_do_not_change_planar_result(scale, offset):
    source, output, xyz, uv = square()
    result = validate(source.ravel(), output.ravel(), xyz, uv*scale+offset)
    assert result['new_faces_checked'] == 2
    assert result['max_distance'] == pytest.approx(0, abs=1e-12)


def test_negative_source_uv_sign_is_supported():
    source, output, xyz, uv = square(); uv[:,0] *= -1
    assert validate(source, output, xyz, uv)['new_faces_checked'] == 2


def test_many_nonuniform_planar_cells_do_not_create_contact_overlap():
    # Different diagonals per cell create new faces and shared edge contacts.
    # Non-dyadic coordinates exercise clipping arithmetic rather than exact halves.
    x = np.linspace(0, 1, 15)**1.17
    y = np.linspace(0, 1, 15)**1.31
    uv = np.array([(a, b) for b in y for a in x])
    xyz = np.column_stack([uv, np.zeros(len(uv))])
    source = []; output = []
    for j in range(14):
        for i in range(14):
            a = j*15+i; b = a+1; c = a+16; d = a+15
            source += [[a,b,c],[a,c,d]]
            output += [[a,b,d],[b,c,d]]
    report = validate(np.array(source), np.array(output), xyz, uv)
    assert report['new_faces_checked'] == 392
    assert report['max_distance'] < 1e-12


@pytest.mark.parametrize('field', [2, 3])
def test_complex_attribute_does_not_silently_drop_imaginary_part(field):
    args = list(square()); args[field] = args[field].astype(complex); args[field][0,0] += 1j
    with pytest.raises(DccContractError, match='INPUT'):
        validate(*args)


def test_ragged_indices_raise_contract_error():
    source, _, xyz, uv = square()
    with pytest.raises(DccContractError, match='INPUT'):
        validate(source, [[0,1],[1,2,3]], xyz, uv)


def test_bounded_geometric_orientation_diagnostic_identifies_both_faces():
    source, output, xyz, uv = square(); xyz[4] = [1.5,.5,0]
    with pytest.raises(DccContractError) as error:
        validate(source, output, xyz, uv, max_distance_ratio=2)
    assert 'output_face' in str(error.value)
    assert 'source_face' in str(error.value)


def test_irregular_float32_grid_uses_exact_contact_classification():
    rng = np.random.default_rng(41)
    side = 12
    uv = np.array([(x,y) for y in np.linspace(0,1,side) for x in np.linspace(0,1,side)])
    uv += rng.uniform(-.015,.015,uv.shape)
    theta = .317
    uv = (uv @ np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]]))
    uv = uv.astype(np.float32)
    xyz = np.column_stack([uv, np.zeros(len(uv))])
    source = []; output = []
    for j in range(side-1):
        for i in range(side-1):
            a=j*side+i; b=a+1; c=a+side+1; d=a+side
            source += [[a,b,c],[a,c,d]]; output += [[a,b,d],[b,c,d]]
    result = validate(np.array(source),np.array(output),xyz,uv)
    assert result['new_faces_checked'] == 242
    assert result['max_distance'] < 1e-12


def test_true_positive_overlap_sliver_is_never_discarded_as_contact():
    uv = np.array([[0,0],[1,0],[0,1],[1/3,1/3],[1e-15,1],[-1,1e-15]])
    xyz = np.column_stack([uv,np.zeros(len(uv))])
    source = np.array([[0,1,3],[1,2,3],[2,0,3],[0,4,5]])
    with pytest.raises(DccContractError, match='NUMERIC_AMBIGUITY|SOURCE_UV_OVERLAP'):
        validate(source,np.array([[0,1,2]]),xyz,uv)


def test_planar_proof_is_run_internally_and_reported():
    result = validate(*square(), verify_planar=True)
    assert result['planar_verification']['status'] == 'VERIFIED_CHANGED_CHART_DOMAINS'
    assert result['planar_verification']['changed_charts_verified'] == 1
    assert result['source_overlap_pair_checks'] == 0
    assert result['output_mutual_overlap'] == 'VERIFIED_CHANGED_CHART_INTERIORS'


def test_planar_option_cannot_accept_a_forged_report():
    with pytest.raises(DccContractError, match='INPUT'):
        validate(*square(), verify_planar={'status':'VERIFIED_CHANGED_CHART_DOMAINS'})


def test_planar_guard_rejects_duplicate_output_even_if_each_face_is_source():
    source, _, xyz, uv = square()
    with pytest.raises(DccContractError, match='planar coverage refused'):
        validate(source, np.vstack([source,source[0]]), xyz, uv, verify_planar=True)


def test_wholly_retained_unsupported_uv_chart_is_not_newly_certified():
    source, _, xyz, uv = square(); uv[4] = [.5,0]
    result = validate(source,source,xyz,uv, verify_planar=True)
    assert result['new_faces_checked'] == 0
    assert result['source_unchanged_charts_not_revalidated'] == 1
    assert result['planar_verification']['source_unchanged_charts'] == 1


def test_pinned_wasm_float32_grid_positive_slivers_are_checked_not_refused():
    # Explicit first chart of the pinned meshoptimizer WASM regression output.
    # Original face27 and output face10 intersect in a real ~4.44e-16 UV sliver.
    uv = np.array([(x,y) for y in np.linspace(0,1,6) for x in np.linspace(0,1,6)], np.float32)
    xyz = np.column_stack([uv,np.zeros(len(uv))])
    source = []
    for y in range(5):
        for x in range(5):
            a=y*6+x; source += [[a,a+1,a+6],[a+1,a+7,a+6]]
    output = np.array([[0,1,6],[1,2,6],[5,11,4],[6,2,12],[2,3,12],
        [3,4,12],[4,17,12],[4,11,17],[12,32,18],[12,17,32],[17,23,32],
        [18,31,24],[18,32,31],[23,33,32],[23,29,33],[24,31,30],[33,29,34],[29,35,34]])
    result = validate(np.array(source),output,xyz,uv,verify_planar=True)
    assert result['new_faces_checked'] > 0
    assert result['exact_positive_overlap_patches'] > 0
    assert result['max_distance'] < 1e-12
