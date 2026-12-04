"""Source identity and distinct mapping checks for local wrist corrections."""
import copy
import numpy as np
import pytest
from blender_scripts.authoring import relay_hand_integrate as H


def surface():
    return dict(positions=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]),
                normals=np.tile([0.,0.,1.],(3,1)),uv=np.array([[0.,0.],[1.,0.],[0.,1.]]),
                faces=np.array([[0,1,2]]),materials=np.array([5]),source_face=np.array([9]),shapes={})


def option(s):
    return dict(mode='SOURCE_CHART_DISK_OVERLAY',apex_rows=[1],
                apex_source_positions=s['positions'][[1]].tolist(),
                source_surface_array_sha256=H.wrist_surface_identity(s))


@pytest.mark.parametrize('field',['positions','normals','uv','faces','materials','source_face'])
def test_wrist_option_refuses_source_attribute_or_topology_drift(field):
    s=surface();p=option(s);s[field].flat[0]+=1
    with pytest.raises(H.Refused,match='identity'):H.validate_wrist_patch(p,s)


@pytest.mark.parametrize('damage',['mode','row','duplicate','float','position','extra','nan'])
def test_wrist_option_is_explicit_and_finite(damage):
    s=surface();p=option(s)
    if damage=='mode':p['mode']='AUTO'
    if damage=='row':p['apex_rows']=[4]
    if damage=='duplicate':p['apex_rows']=[1,1]
    if damage=='float':p['apex_rows']=[1.0]
    if damage=='position':p['apex_source_positions'][0][0]+=.01
    if damage=='extra':p['skip_validation']=True
    if damage=='nan':p['apex_source_positions'][0][0]=float('nan')
    with pytest.raises(H.Refused):H.validate_wrist_patch(p,s)


def test_wrist_pin_survives_array_layout_but_not_source_changes():
    s=surface();p=option(s)
    H.validate_wrist_patch(p,s)
    t={k:(np.asfortranarray(v) if isinstance(v,np.ndarray) else copy.deepcopy(v)) for k,v in s.items()}
    assert H.wrist_surface_identity(t)==p['source_surface_array_sha256']


def test_opposed_gate_still_covers_every_unreplaced_triangle():
    orientation=dict(opposed_part_face_ids=[1,3],opposed_source_face_ids=[7,9],checked_faces=5)
    mapped=surface();mapped['source_face']=np.array([1,7,2,9,3])
    local=dict(kept_input_face_ids=[0,2,3,4],new_output_face_ids=[4,5])
    remaining=H.unreplaced_wrist_orientation(orientation,mapped,local)
    assert remaining['opposed_part_face_ids']==[3]
    assert remaining['opposed_source_face_ids']==[9]
    with pytest.raises(H.Refused):H.require_no_new_opposed({'opposed_source_face_ids':[]},remaining)
    assert remaining['scope']=='ORIGINAL_RADIAL_MAP_OUTSIDE_REPLACED_DISKS'


@pytest.mark.parametrize('suffix',[
    ('patches',0,'worst_coarse_aspect'),('patches',0,'maximum_geometry_delta'),
    ('new_vertices',0,'source_barycentric',1),('new_vertices',0,'mapped_barycentric',2),
    ('geometry_delta','maximum'),('geometry_delta','rms')])
def test_rederived_wrist_diagnostics_have_narrow_finite_precision(suffix):
    from factory.qa.functional_hand import report_equal
    path=('sides','Left','station_subdivision','local_retopology')+suffix
    assert report_equal(.5+5e-13,.5,path)
    assert not report_equal(.5+2e-12,.5,path)
    assert not report_equal(float('nan'),.5,path)
    assert not report_equal('0.5',.5,path)
    assert not report_equal(.5+5e-13,.5,('foreign',)+path)


@pytest.mark.parametrize('suffix',[
    ('source_identity','apex_source_positions',0,0),('new_vertices',0,'source_face'),
    ('patches',0,'boundary_positions_sha256'),('kept_input_face_ids',0)])
def test_source_identity_and_row_ids_never_gain_diagnostic_tolerance(suffix):
    from factory.qa.functional_hand import report_equal
    path=('sides','Left','station_subdivision','local_retopology')+suffix
    assert not report_equal(.5+5e-13,.5,path)
