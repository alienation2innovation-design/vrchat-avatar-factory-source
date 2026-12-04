"""Source-chart wrist retopology: preservation and adversarial controls."""
import copy
import numpy as np
import pytest
from blender_scripts.authoring import relay_wrist_patch as W


def surfaces():
    points=np.array([[0,0,0],[1,0,0],[1,2,0],[0,2,0],[.5,.05,0]],float)
    fan=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    p=points[fan].reshape(-1,3)
    uv=np.concatenate([points[t,:2]*.05+[.2*i,.1] for i,t in enumerate(fan)])
    raw=dict(positions=p,normals=np.tile([0.,0.,1.],(12,1)),uv=uv,faces=np.arange(12).reshape(-1,3),
        materials=np.array([2,3,4,5]),source_face=np.array([30,31,32,33]),shapes={'Blink':p*.01})
    mapped=copy.deepcopy(raw)
    mapped['positions'][[2,5,8,11]]=[2,.05,0]
    return raw,mapped


def run(raw,mapped,apex=(2,),**kw):
    return W.retopologize_source_band(raw,mapped,list(apex),origin=[0,0,0],normal=[0,1,0],held_station=2,**kw)


def test_source_uv_islands_are_overlaid_without_blending_or_new_atlas():
    raw,mapped=surfaces();a,b=copy.deepcopy(raw),copy.deepcopy(mapped)
    out,r=run(raw,mapped)
    assert r['acceptance_gate'] is False
    assert r['outside_patch_faces_exact'] and r['original_attribute_prefix_exact']
    assert r['patches'][0]['independent_projection_orientation']
    assert r['patches'][0]['source_chart_coverage_exact']
    assert r['patches'][0]['coarse_triangle_count']==2
    assert r['geometry_delta']['maximum']>1
    assert r['intersection_check']['new_patch_crossing_pairs']==[]
    for k in ('positions','normals','uv'):
        np.testing.assert_array_equal(out[k][:12],mapped[k])
        np.testing.assert_array_equal(raw[k],a[k]);np.testing.assert_array_equal(mapped[k],b[k])
    for row in r['new_vertices']:
        idx=row['output_vertex'];src=raw['faces'][row['source_input_face']];weights=row['source_barycentric']
        np.testing.assert_allclose(out['uv'][idx],weights@raw['uv'][src],rtol=0,atol=1e-16)
        assert row['source_face_id']==raw['source_face'][row['source_input_face']]
    used=np.unique(out['faces']);assert np.all(out['positions'][used,0]<=1)
    assert set(out['materials'])=={2,3,4,5}
    assert r['topology_before']==r['topology_after']


def test_shapes_use_coarse_boundary_frame_and_all_old_rows_stay_exact():
    raw,mapped=surfaces();out,r=run(raw,mapped)
    np.testing.assert_array_equal(out['shapes']['Blink'][:12],mapped['shapes']['Blink'])
    for row in r['new_vertices']:
        q=row['mapped_boundary_rows'];w=row['mapped_barycentric']
        np.testing.assert_allclose(out['shapes']['Blink'][row['output_vertex']],w@mapped['shapes']['Blink'][q],rtol=0,atol=1e-16)


def test_outside_faces_and_boundary_coordinates_are_exact():
    raw,mapped=surfaces()
    for s in (raw,mapped):
        s['positions']=np.r_[s['positions'],[[3,0,0],[4,0,0],[3,1,0]]]
        s['normals']=np.r_[s['normals'],np.tile([0,0,1],(3,1))]
        s['uv']=np.r_[s['uv'],[[0,0],[1,0],[0,1]]]
        s['faces']=np.r_[s['faces'],[[12,13,14]]];s['materials']=np.r_[s['materials'],9];s['source_face']=np.r_[s['source_face'],99]
        s['shapes']['Blink']=np.r_[s['shapes']['Blink'],np.zeros((3,3))]
    out,r=run(raw,mapped)
    np.testing.assert_array_equal(out['faces'][0],[12,13,14]);assert out['materials'][0]==9
    assert r['kept_input_face_ids']==[4]
    for patch in r['patches']:
        assert patch['boundary_coordinates_exact']


@pytest.mark.parametrize('kind',['source_fold','destination_cross','destination_reverse','held_move','uv_mutation','material_mutation','nonfinite'])
def test_refuses_invalid_source_or_destination(kind):
    raw,mapped=surfaces()
    if kind=='source_fold':raw['positions'][[2,5,8,11]]=[2,.05,0]
    if kind=='destination_cross':mapped['positions'][[1,3]]=[0,2,0];mapped['positions'][[7,9]]=[1,0,0]
    if kind=='destination_reverse':mapped['positions'][:,0]*=-1
    if kind=='held_move':mapped['positions'][[4,6],2]=.1
    if kind=='uv_mutation':mapped['uv'][0,0]+=.01
    if kind=='material_mutation':mapped['materials'][0]=1
    if kind=='nonfinite':mapped['positions'][0,0]=np.nan
    with pytest.raises(W.Refused):run(raw,mapped)


@pytest.mark.parametrize('apex',[[],[2,2],[-1],[999],[2.0],[True]])
def test_apex_identity_refusal(apex):
    with pytest.raises(W.Refused):run(*surfaces(),apex=apex)


def test_nonadjacent_existing_surface_crossing_refuses_new_patch():
    raw,mapped=surfaces()
    for s in (raw,mapped):
        s['positions']=np.r_[s['positions'],[[.2,.5,-1],[.2,.5,1],[.8,.5,0]]]
        s['normals']=np.r_[s['normals'],np.tile([0,1,0],(3,1))];s['uv']=np.r_[s['uv'],np.zeros((3,2))]
        s['faces']=np.r_[s['faces'],[[12,13,14]]];s['materials']=np.r_[s['materials'],9];s['source_face']=np.r_[s['source_face'],99]
        s['shapes']['Blink']=np.r_[s['shapes']['Blink'],np.zeros((3,3))]
    with pytest.raises(W.Refused,match='intersect'):run(raw,mapped)


def test_boundary_vertex_cannot_be_dissolved():
    with pytest.raises(W.Refused,match='interior'):run(*surfaces(),apex=[0])


def test_storage_induced_surface_contact_is_checked_independently():
    p=np.array([[0,0,0],[1,0,0],[1,2,0],
                [1+3e-8,.2,-1],[1+3e-8,.2,1],[1+3e-8,1.8,0]],float)
    surface={'positions':p,'faces':np.array([[0,1,2],[3,4,5]])}
    assert W._crossings(surface,[0])[0]==[]
    assert W._crossings(surface,[0],stored=True)[0]==[(0,1)]


def test_boundary_hash_binds_stored_coordinates_with_explicit_encoding():
    import hashlib
    raw,mapped=surfaces()
    # A non-binary-exact coordinate distinguishes f4 storage from f8 arithmetic.
    raw['positions'][:,0]+=.1;mapped['positions'][:,0]+=.1
    out,report=run(raw,mapped)
    for patch in report['patches']:
        expected=np.asarray(mapped['positions'][patch['boundary_rows']],dtype='<f4')
        assert patch['boundary_positions_sha256']==hashlib.sha256(expected.tobytes()).hexdigest()
        assert patch['boundary_coordinate_encoding']=='STORED_FLOAT32_LITTLE_ENDIAN'
    assert report['original_attribute_prefix_exact']


def test_reported_aspect_uses_stored_coarse_geometry_without_moving_it():
    import math
    raw,mapped=surfaces()
    raw['positions'][:,0]+=.1;mapped['positions'][:,0]+=.1
    out,r=run(raw,mapped)
    for patch in r['patches']:
        corners=np.asarray(mapped['positions'][patch['boundary_rows']],dtype='<f4').astype(float)
        ratios=[]
        for t in patch['coarse_triangles']:
            a,b,c=corners[t].tolist()
            ab=[b[i]-a[i] for i in range(3)];ac=[c[i]-a[i] for i in range(3)]
            cross=[ab[1]*ac[2]-ab[2]*ac[1],ab[2]*ac[0]-ab[0]*ac[2],ab[0]*ac[1]-ab[1]*ac[0]]
            edges=math.fsum((q[i]-p[i])**2 for p,q in ((a,b),(b,c),(c,a)) for i in range(3))
            ratios.append(edges/math.sqrt(math.fsum(x*x for x in cross)))
        assert patch['worst_coarse_aspect']==max(ratios)
        assert patch['coarse_aspect_coordinate_encoding']=='STORED_FLOAT32_LITTLE_ENDIAN'
    np.testing.assert_array_equal(out['positions'][:len(mapped['positions'])],mapped['positions'])
