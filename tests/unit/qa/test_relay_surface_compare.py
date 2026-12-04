"""Source comparison controls, not an avatar quality certificate."""
import importlib
import numpy as np
import pytest


def api():
    return importlib.import_module('factory.qa.relay_surface_compare')


def plane():
    return dict(positions=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,0,0],[1,1,0],[0,1,0]]),
                normals=np.tile([0.,0,1.],(6,1)),uv=np.array([[0.,0],[1,0],[0,1],[0,0],[1,1],[1,0]]),
                faces=np.array([[0,1,2],[3,4,5]]),materials=np.array([0,0]),shapes={'Blink':np.zeros((6,3))})


def test_normal_census_detects_render_seam_crack_absent_from_source():
    p=plane();m=api();smooth=m.normal_census(p['positions'],p['faces'],p['normals'])
    p['normals'][3]=[1,0,0]
    cracked=m.normal_census(p['positions'],p['faces'],p['normals'])
    assert smooth['reference_disagreement_rows_over_1_degree']==0
    assert cracked['reference_disagreement_rows_over_1_degree']==1
    assert cracked['maximum_reference_angle_degrees']==pytest.approx(90)


def test_normal_census_ignores_unused_rows_but_refuses_nonfinite_used_normals():
    p=plane();p['positions']=np.r_[p['positions'],[[1,0,0]]];p['normals']=np.r_[p['normals'],[[0,0,-1]]]
    assert api().normal_census(p['positions'],p['faces'],p['normals'])['reference_disagreement_rows_over_1_degree']==0
    p['normals'][0,0]=np.nan
    with pytest.raises(ValueError):api().normal_census(p['positions'],p['faces'],p['normals'])


@pytest.mark.parametrize('damage',['duplicate','removed','geometry','uv','shape','winding','material'])
def test_preserved_surface_refuses_undeclared_source_changes(damage):
    import copy
    source=plane();candidate=copy.deepcopy(source);ids=[0,1]
    if damage=='duplicate':candidate['faces']=np.r_[candidate['faces'],candidate['faces'][[0]]];candidate['materials']=np.r_[candidate['materials'],[0]];ids=[0,1,0]
    if damage=='removed':candidate['faces']=candidate['faces'][:1];candidate['materials']=candidate['materials'][:1];ids=[0]
    if damage=='geometry':candidate['positions'][0,2]=.001
    if damage=='uv':candidate['uv'][0,0]=.1
    if damage=='shape':candidate['shapes']['Blink'][0,2]=.001
    if damage=='winding':candidate['faces'][0]=candidate['faces'][0,::-1]
    if damage=='material':candidate['materials'][0]=1
    with pytest.raises(ValueError):api().verify_preserved_faces(source,candidate,[0,1],list(range(len(ids))),ids)


def test_preserved_surface_accepts_cyclic_corner_rotation_and_declared_normal_change():
    p=plane();import copy
    q=copy.deepcopy(p);q['faces']=np.roll(q['faces'],1,axis=1);q['normals'][:]=[1,0,0]
    r=api().verify_preserved_faces(p,q,[0,1],[0,1],[0,1])
    assert r['positions_uv_shapes_materials_exact'] is True
    assert r['normals_compared'] is False and r['acceptance_gate'] is False


def test_removed_old_hand_face_reappearing_refuses():
    with pytest.raises(ValueError,match='removed'):api().verify_removed_source_faces([10,11,12],[12,13])
    assert api().verify_removed_source_faces([10,11],[12,13])['removed_faces_absent']


def slab(offset=0.):
    p=np.array([[0,0,offset],[1,0,offset],[0,1,offset],[0,0,offset+.2],[1,0,offset+.2],[0,1,offset+.2]],float)
    return p,np.array([[2,1,0],[3,4,5]])


def test_ray_profile_refuses_noncoincident_extra_shell_with_no_duplicate_triangles():
    v,f=slab();w,g=slab(.05);rays=[{'origin':[.2,.2,-1.],'direction':[0,0,1.]}]
    r=api().compare_ray_profiles(v,f,np.r_[v,w],np.r_[f,g+len(v)],rays,max_distance=.001)
    assert r['status']=='SAMPLED_DIFFERENCE' and r['rows'][0]['candidate']['intersections']==4
    assert r['acceptance_gate'] is False


def test_ray_profile_self_control_and_distance_fail():
    v,f=slab();rays=[{'origin':[.2,.2,-1.],'direction':[0,0,1.]}]
    assert api().compare_ray_profiles(v,f,v,f,rays,max_distance=0)['status']=='SAMPLED_MATCH_ONLY'
    assert api().compare_ray_profiles(v,f,v+[0,0,.01],f,rays,max_distance=.001)['status']=='SAMPLED_DIFFERENCE'


def test_ray_profile_empty_or_invalid_rays_refuse():
    v,f=slab()
    for rays in ([],[{'origin':[0,0,0],'direction':[0,0,0]}]):
        with pytest.raises(ValueError):api().compare_ray_profiles(v,f,v,f,rays,max_distance=.001)
