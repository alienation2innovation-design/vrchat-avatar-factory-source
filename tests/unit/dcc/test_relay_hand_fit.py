"""Finite hand-fit math; no accepted anatomy, model output or Blender proof."""
import importlib

import numpy as np
import pytest


def m():
    spec=importlib.util.find_spec('factory.dcc.relay_hand_fit')
    assert spec is not None,'Relay hand-fit preparation is missing'
    return importlib.import_module(spec.name)


def points():return np.array([[0,0,0],[1,0,0],[0,2,0],[0,0,3]],float)


@pytest.mark.parametrize('reflected',[False,True])
def test_similarity_retains_declared_chirality_and_actual_units(reflected):
    a=points();q=np.diag([-1 if reflected else 1,1,1]);b=.19*a@q.T+[.4,.1,-.03]
    r=m().similarity(a,b,reflect_x=reflected)
    np.testing.assert_allclose(m().transform_points(a,r['matrix']),b,atol=1e-14)
    assert r['scale']==pytest.approx(.19)
    assert r['determinant_sign']==(-1 if reflected else 1)
    assert r['max_residual']<1e-14


def test_proper_fit_does_not_silently_reflect_other_hand():
    a=points();b=a*np.array([-1,1,1])
    r=m().similarity(a,b,reflect_x=False)
    assert r['determinant_sign']==1 and r['rms_residual']>.1


@pytest.mark.parametrize('kind',['nan','line','same','short','shape'])
def test_unmeasured_or_degenerate_fit_refuses(kind):
    a=points();b=a.copy()
    if kind=='nan':a[0,0]=np.nan
    if kind=='line':a[:,1:]=0
    if kind=='same':a[:]=0
    if kind=='short':a=a[:2];b=b[:2]
    if kind=='shape':b=b[:2]
    with pytest.raises(m().FitError):m().similarity(a,b)


def mesh():
    v=np.array([[-1,0,0],[1,0,0],[1,1,0],[-1,1,0],[-1,0,2],[1,0,2],[1,1,2],[-1,1,2]],np.float32)
    f=np.array([[0,1,2],[0,2,3],[4,5,6],[4,6,7]],np.int64)
    return {'POSITION':v,'NORMAL':np.tile([0.,0.,1.],(8,1)).astype(np.float32),
            'TEXCOORD_0':v[:,:2].copy(),'TANGENT':np.tile([1.,0.,0.,1.],(8,1)).astype(np.float32)},f


def test_reflection_preserves_uv_and_fixes_winding_and_tangent_parity():
    a,f=mesh();t=np.eye(4);t[0,0]=-2;t[1,1]=t[2,2]=2
    b,g=m().transform_attributes(a,f,t,declared_reflection=True)
    np.testing.assert_array_equal(b['TEXCOORD_0'],a['TEXCOORD_0'])
    np.testing.assert_array_equal(g,f[:,[0,2,1]])
    np.testing.assert_array_equal(b['TANGENT'][:,3],-a['TANGENT'][:,3])
    tri=b['POSITION'][g];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    assert (cross*b['NORMAL'][g[:,0]]).sum(1).min()>0
    with pytest.raises(m().FitError):m().transform_attributes(a,f,t,declared_reflection=False)


@pytest.mark.parametrize('kind',['shear','nonuniform','singular','perspective','nan'])
def test_invalid_fit_transform_refuses(kind):
    a,f=mesh();t=np.eye(4)
    if kind=='shear':t[0,1]=.2
    if kind=='nonuniform':t[0,0]=2
    if kind=='singular':t[0,0]=0
    if kind=='perspective':t[3,0]=.1
    if kind=='nan':t[0,0]=np.nan
    with pytest.raises(m().FitError):m().transform_attributes(a,f,t,declared_reflection=False)


def test_distal_component_does_not_remove_other_object_across_same_plane():
    a,f=mesh();ids=m().distal_component(a['POSITION'],f,[0,0,0],[1,0,0],0)
    assert ids.tolist()==[0,1]


def test_clip_retains_all_original_attributes_and_untouched_face_rows():
    a,f=mesh();r=m().clip_patch(a,f,[0,1],[0,0,0],[1,0,0],keep_positive=False)
    for k in a:np.testing.assert_array_equal(r['attributes'][k][:8],a[k])
    np.testing.assert_array_equal(r['faces'][:2],f[2:])
    assert r['retained_original_face_ids']==[2,3]
    assert r['replaced_original_face_ids']==[0,1]
    assert len(r['faces'])==5
    assert set(r['new_face_source_ids'])=={0,1}
    assert (r['attributes']['POSITION'][r['faces'][2:]][:,:,0]<=0).all()
    for row in r['new_vertex_sources']:
        expected=(1-row['t'])*a['TEXCOORD_0'][row['edge'][0]]+row['t']*a['TEXCOORD_0'][row['edge'][1]]
        np.testing.assert_allclose(r['attributes']['TEXCOORD_0'][row['vertex']],expected)


def test_uv_split_rows_remain_separate_but_cut_xyz_is_identical():
    a,f=mesh();a={k:np.r_[v[:3],v[[0,2,3]]] for k,v in a.items()};a['TEXCOORD_0'][3:]+=10
    f=np.array([[0,1,2],[3,4,5]])
    r=m().clip_patch(a,f,[0,1],[0,0,0],[1,0,0],keep_positive=False)
    at=[x for x in r['new_vertex_sources'] if x['edge'] in ([0,2],[3,4])]
    assert len(at)==2
    i,j=[x['vertex'] for x in at]
    np.testing.assert_array_equal(r['attributes']['POSITION'][i],r['attributes']['POSITION'][j])
    assert not np.array_equal(r['attributes']['TEXCOORD_0'][i],r['attributes']['TEXCOORD_0'][j])


@pytest.mark.parametrize('kind',['duplicate_ids','outofrange','zero_axis','through_vertex'])
def test_ambiguous_cut_refuses(kind):
    a,f=mesh();ids=[0,1];origin=[0,0,0];axis=[1,0,0]
    if kind=='duplicate_ids':ids=[0,0]
    if kind=='outofrange':ids=[4]
    if kind=='zero_axis':axis=[0,0,0]
    if kind=='through_vertex':origin=[1,0,0]
    with pytest.raises(m().FitError):m().clip_patch(a,f,ids,origin,axis,keep_positive=False)
