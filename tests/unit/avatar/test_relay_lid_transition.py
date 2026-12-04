"""Source-relative host controls. These do not simulate a live Blender pass."""
from importlib import import_module
import copy
import numpy as np
import pytest

def module():return import_module('blender_scripts.authoring.relay_lid_transition')

def plane():
    v=np.array([[0.,0.,0.],[1,0,0],[0,1,0]])
    return dict(positions=v,indices=np.array([[0,1,2]]),normals=np.tile([0,0,1.],(3,1)),uv=v[:,:2].copy(),source_sha256='a'*64)

def clearance_fixture():
    t=plane();v=t['positions'];core={'positions':v,'frame_positions':{k:v.copy() for k in (25,50,75,100)},'faces':t['indices']}
    c=dict(positions=v+[0,0,.0001],frames={0:v+[0,0,.0001],**{k:v-[0,0,.001] for k in (25,50,75,100)}},faces=t['indices'],stationary_outer_vertex_ids=np.array([],int))
    e={'center':[0,0,0],'axis':[1,0,0],'up':[0,1,0],'forward':[0,0,1]}
    return c,core,e

def test_source_fields_preserve_scalars_vectors_and_all_shape_names():
    m=module();t=plane();addresses=[{'target_face':0,'barycentric':[.2,.3,.5]}]
    fields={'jaw':np.array([0.,1.,2.]),'Blink':t['positions']*.3,'AF_Blink_025':t['positions']*.12,'vrc.v_aa':np.ones((3,3))}
    before=copy.deepcopy(fields);out=m.interpolate_fields(t,addresses,fields)
    assert set(out)==set(fields)
    assert out['jaw']==pytest.approx([1.3])
    assert np.allclose(out['Blink'],[[.09,.15,0.]])
    for k in fields:assert np.array_equal(fields[k],before[k])

@pytest.mark.parametrize('address',[{'target_face':1,'barycentric':[1,0,0]},{'target_face':0,'barycentric':[1,1,1]},{'target_face':0,'barycentric':[float('nan'),0,1]}])
def test_bad_source_addresses_refuse(address):
    m=module();t=plane()
    with pytest.raises(m.Refused):m.interpolate_fields(t,[address],{'positions':t['positions']})

def test_field_length_and_nonfinite_refuse():
    m=module();t=plane();a=[{'target_face':0,'barycentric':[1,0,0]}]
    for v in (np.zeros((2,3)),np.full((3,3),float('nan'))):
        with pytest.raises(m.Refused):m.interpolate_fields(t,a,{'field':v})

def test_clearance_preserves_neutral_core_and_stationary_input():
    m=module();c,core,e=clearance_fixture();old=copy.deepcopy(c);oc=copy.deepcopy(core)
    out=m.clear_core(c,core,e)
    assert out['report']['status']=='BOUNDED_SAMPLES_PASS_REQUIRES_RENDER'
    assert np.array_equal(out['frames'][0],old['frames'][0])
    assert out['report']['minimum_final_collar_minus_core_gap']>=.00005-2e-7
    for k in c['frames']:assert np.array_equal(c['frames'][k],old['frames'][k])
    for k in core['frame_positions']:assert np.array_equal(core['frame_positions'][k],oc['frame_positions'][k])

def test_clearance_refuses_excess_lift_not_a_silent_clamp():
    m=module();c,o,e=clearance_fixture();c['frames'].update({k:c['frames'][k]-[0,0,.01] for k in (25,50,75,100)})
    with pytest.raises(m.Refused,match='clearance'):m.clear_core(c,o,e)

def test_fixed_outer_edge_cannot_be_lifted_to_make_pass():
    m=module();c,o,e=clearance_fixture();c['stationary_outer_vertex_ids']=np.arange(3)
    c['frames']={k:c['frames'][25].copy() for k in (0,25,50,75,100)}
    with pytest.raises(m.Refused,match='clearance'):m.clear_core(c,o,e)

def test_missing_frame_refuses_before_geometry():
    m=module();c,o,e=clearance_fixture();del c['frames'][50]
    with pytest.raises(m.Refused):m.clear_core(c,o,e)

def test_stored_orientation_failure_refuses():
    m=module();c,o,e=clearance_fixture();c['frames'][100]=c['frames'][100][[0,2,1]]
    with pytest.raises(m.Refused):m.clear_core(c,o,e)

def test_polygon_partition_preserves_domain_without_atlas_interpolation():
    m=module();subject=np.array([[0.,0.],[1,0],[0,1]]);cut=np.array([[.1,.1],[.4,.1],[.1,.4]])
    residual,inside=m.subtract_convex(subject,cut)
    assert sum(m.area(a) for a in residual)+m.area(inside)==pytest.approx(.5)

def test_static_residuals_preserve_source_uv_normals_and_owner():
    m=module();t=plane();records=[{'target_face':0,'barycentric':[[1,0,0],[0,1,0],[0,0,1]],'owner':'BODY'}]
    out=m.compile_residuals(t,t['normals'],records)
    b=out['BODY'];assert len(out['EYE']['faces'])==0
    assert np.allclose(b['uv'],b['positions'][:,:2])
    assert np.allclose(b['normals'],[0,0,1])
    tri=b['positions'][b['faces']];assert np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).sum()/2==pytest.approx(.5)
    assert all(q['target_face']==0 for q in b['vertex_source'])

def test_unknown_settings_or_looser_limit_refuses():
    m=module();t=plane()
    for settings in ({},dict(m.SETTINGS,maximum_lift=.1),dict(m.SETTINGS,unknown=True)):
        with pytest.raises(m.Refused,match='settings'):m.compile_transition(t,{}, {},t['normals'],settings)


def test_source_partition_compiles_and_keeps_core():
    from tests.unit.avatar.test_relay_face_prepare import frame_fixture,stage
    m=module();target,p=frame_fixture();e=p['eyes']['right'];core=stage().compile_lid_panels(target,e);old=copy.deepcopy(core)
    out=m._compile_annulus(target,e,core,target['normals'],inner_grid_row=1)
    assert out['report']['acceptance_gate'] is False
    assert out['report']['status']=='CORE_CLEARANCE_NOT_YET_PASSED'
    assert len(out['faces'])>0 and out['source_face_replacements']
    assert out['report']['orientation']['nonpositive_triangle_samples']==0
    for k in old['frame_positions']:assert np.array_equal(old['frame_positions'][k],core['frame_positions'][k])
    expected=m.interpolate_fields(target,out['vertex_source'],{'positions':target['positions'],'uv':target['uv']})
    assert np.allclose(out['positions'],expected['positions'],atol=2e-15,rtol=0)
    assert np.allclose(out['uv'],expected['uv'],atol=2e-15,rtol=0)
    assert np.array_equal(out['positions'].astype(np.float32),expected['positions'].astype(np.float32))
    assert np.array_equal(out['frames'][0],out['positions'])
    assert max(abs(row['error']) for row in out['report']['source_partition'])<1e-14
    residual=m.compile_residuals(target,target['normals'],out['residual_polygons'])
    assert set(residual)=={'BODY','EYE'}


def test_complete_synthetic_rectangular_core_cannot_cross_stationary_collar():
    from tests.unit.avatar.test_relay_face_prepare import frame_fixture,stage
    m=module();t,p=frame_fixture();e=p['eyes']['right'];core=stage().compile_lid_panels(t,e)
    # This deliberately rectangular core exceeds the tapered annulus at its
    # fixed corners. A topology/partition pass must not waive this real clash.
    with pytest.raises(m.Refused,match='clearance') as error:
        m.compile_transition(t,e,core,t['normals'],dict(m.SETTINGS))
    assert error.value.diagnostic['zero_free_count']>0

@pytest.mark.parametrize('damage',['frame_nan','wrong_fixed','core_nan','bad_basis'])
def test_motion_validation_refuses_foreign_or_nonfinite_data(damage):
    m=module();c,o,e=clearance_fixture()
    if damage=='frame_nan':c['frames'][25][0,0]=float('nan')
    if damage=='wrong_fixed':c['stationary_outer_vertex_ids']=np.array([100])
    if damage=='core_nan':o['positions'][0,1]=float('nan')
    if damage=='bad_basis':e['up']=[1,0,0]
    with pytest.raises(m.Refused):m.clear_core(c,o,e)

def test_static_residual_collapsed_float32_triangle_refuses():
    m=module();t=plane();t['positions']+=1.
    records=[dict(target_face=0,barycentric=[[1,0,0],[1-1e-10,1e-10,0],[1-1e-10,0,1e-10]],owner='BODY')]
    with pytest.raises(m.Refused,match='collapses'):m.compile_residuals(t,t['normals'],records)


def test_stationary_pin_only_removes_unstored_roundoff():
    m=module();v=np.array([[.1,.2,.3],[.11,.2,.3],[.1,.21,.3]])
    frames={k:v.copy() for k in (0,25,50,75,100)};frames[25][0,0]+=1e-17
    out=m.pin_stored_stationary(frames,np.array([0]))
    assert np.array_equal(out[25][0],v[0])
    for k in frames:assert np.array_equal(out[k].astype(np.float32),frames[k].astype(np.float32))
    frames[25][0,0]+=.000001
    with pytest.raises(m.Refused,match='stored stationary'):m.pin_stored_stationary(frames,np.array([0]))


def test_residual_union_removes_only_internal_edges_in_same_source_owner():
    m=module();t=plane()
    r=[dict(target_face=0,owner='BODY',barycentric=[[1,0,0],[.5,.5,0],[.5,0,.5]]),dict(target_face=0,owner='BODY',barycentric=[[.5,.5,0],[0,1,0],[0,0,1],[.5,0,.5]])]
    united,report=m.coalesce_residuals(t,r)
    assert len(united)==1 and report['original_polygons']==2
    mesh=m.compile_residuals(t,t['normals'],united)['BODY']
    tri=mesh['positions'][mesh['faces']];assert np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2].sum()/2==pytest.approx(.5)
    assert report['stored_boundary_preserved'] is True

def test_residual_union_never_crosses_owner_or_source_triangle():
    m=module();t=plane();t['indices']=np.vstack([t['indices'],t['indices']])
    r=[dict(target_face=0,owner='BODY',barycentric=[[1,0,0],[.5,.5,0],[.5,0,.5]]),dict(target_face=0,owner='EYE',barycentric=[[.5,.5,0],[0,1,0],[0,0,1],[.5,0,.5]]),dict(target_face=1,owner='BODY',barycentric=[[1,0,0],[.5,.5,0],[.5,0,.5]])]
    out,_=m.coalesce_residuals(t,r)
    assert {(x['target_face'],x['owner']) for x in out}=={(0,'BODY'),(0,'EYE'),(1,'BODY')}

def test_residual_union_refuses_duplicate_positive_domain():
    m=module();t=plane();r=dict(target_face=0,owner='BODY',barycentric=[[1,0,0],[0,1,0],[0,0,1]])
    with pytest.raises(m.Refused):m.coalesce_residuals(t,[r,r])

def test_concave_residual_ear_triangulation_retains_area():
    m=module();t=plane();xy=np.array([[0.,0.],[.8,0.],[.3,.2],[.2,.6],[0.,.8]])
    r=[dict(target_face=0,owner='BODY',barycentric=np.c_[1-xy.sum(1),xy].tolist())]
    out=m.compile_residuals(t,t['normals'],r)['BODY'];tri=out['positions'][out['faces']]
    assert np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2].sum()/2==pytest.approx(m.area(xy))


def test_untriangulable_union_retains_entire_source_partition(monkeypatch):
    m=module();t=plane()
    records=[dict(target_face=0,owner='BODY',barycentric=[[1,0,0],[.5,.5,0],[.5,0,.5]]),dict(target_face=0,owner='BODY',barycentric=[[.5,.5,0],[0,1,0],[0,0,1],[.5,0,.5]])]
    before=copy.deepcopy(records)
    def refuse_union(*_):raise m.Refused('synthetic bounded triangulator refusal')
    monkeypatch.setattr(m,'_residual_faces',refuse_union)
    selected,report=m.coalesce_residuals(t,records)
    assert report['groups'][0]['status']=='SOURCE_PARTITION_RETAINED'
    assert report['groups'][0]['retained_reason']=='synthetic bounded triangulator refusal'
    assert [r['barycentric'] for r in selected]==[r['barycentric'] for r in records]
    assert records==before
    mesh=m.compile_residuals(t,t['normals'],selected)['BODY']
    assert len(mesh['faces'])==7
    tri=mesh['positions'][mesh['faces']]
    assert np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2].sum()/2==pytest.approx(.5)


def test_retained_source_partition_still_refuses_stored_collapse():
    m=module();t=plane();t['positions']+=1.
    record=dict(target_face=0,owner='BODY',barycentric=[[1,0,0],[1-1e-10,1e-10,0],[1-1e-10,0,1e-10]],triangulation='SOURCE_PARTITION_FAN')
    with pytest.raises(m.Refused,match='collapses'):
        m.compile_residuals(t,t['normals'],[record])


def test_small_products_use_explicit_order_and_barycentric_scalar_inverse(monkeypatch):
    m=module();a=np.array([[.1,.2,.7],[.25,.5,.25]]);b=np.array([[.14,.9],[.11,-.2],[.3,.1]])
    expected=(a[:,0,None]*b[0]+a[:,1,None]*b[1])+a[:,2,None]*b[2]
    assert np.array_equal(m.fixed_dot(a,b),expected)
    assert m.fixed_dot(np.array([.1,.2,.7]),np.array([.2,.4,.6]))==(.1*.2+.2*.4)+.7*.6
    def no_inverse(*_):raise AssertionError('platform LAPACK inverse must not decide clipping')
    monkeypatch.setattr(np.linalg,'inv',no_inverse)
    tri=np.array([[.14,.9],[.11,-.2],[.3,.1]])
    assert np.allclose(m.bary(expected,tri),a,atol=3e-16,rtol=0)
