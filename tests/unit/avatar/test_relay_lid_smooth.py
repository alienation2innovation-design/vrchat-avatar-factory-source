"""Functional surface controls; no claim of rendered appearance."""
import importlib
import numpy as np
import pytest

def module():
    return importlib.import_module('blender_scripts.authoring.relay_lid_smooth')

def test_boundary_weight_is_stationary_with_zero_endpoint_derivative():
    m=module();t=np.array([0.,1e-5,.5,1-1e-5,1.]);q=m.boundary_weight(t)
    assert q[0]==0 and q[-1]==1 and q[2]==pytest.approx(.5)
    assert q[1]/1e-5<1e-6 and (1-q[-2])/1e-5<1e-6
    assert np.all(np.diff(q)>0)

def test_margin_field_reproduces_smooth_curvature_without_eye_recesses():
    m=module();a=np.linspace(0,2*np.pi,32,endpoint=False);xy=np.c_[.02*np.cos(a),.01*np.sin(a)]
    # Two nearby source-margin rings make the quadratic fit identifiable.
    xy=np.r_[xy,xy*.8];z=.001+.2*xy[:,0]-.1*xy[:,1]+2*xy[:,0]*xy[:,1]
    fit=m.fit_margin_field(np.c_[xy,z]);q=np.array([[0.,0.],[.005,-.003]])
    assert m.field_depth(fit,q)==pytest.approx(.001+.2*q[:,0]-.1*q[:,1]+2*q[:,0]*q[:,1],abs=1e-10)

def test_margin_fit_refuses_unbounded_or_nonfinite_input():
    m=module()
    for p in [np.zeros((4,3)),np.full((20,3),np.nan)]:
        with pytest.raises(m.Refused):m.fit_margin_field(p)

def test_global_clearance_lift_has_no_per_vertex_spikes():
    m=module();base=np.zeros(8);weight=np.linspace(0,1,8)**3;needed=np.zeros(8);needed[-2]=.0004
    delta=m.global_lift(base,weight,needed,max_lift=.003)
    assert np.allclose(delta/np.where(weight>0,weight,1),(needed[-2]/weight[-2])*(weight>0))
    assert np.max(delta)<=.003

def test_stationary_or_excess_clearance_constraint_refuses():
    m=module()
    with pytest.raises(m.Refused):m.global_lift(np.zeros(2),np.array([0.,1.]),np.array([.001,0.]),max_lift=.003)
    with pytest.raises(m.Refused):m.global_lift(np.zeros(2),np.array([.01,1.]),np.array([.001,0.]),max_lift=.003)

def test_source_boundary_plane_removes_real_mesh_tangent_jump():
    m=module();v=np.array([[0.,0.,0.],[.002,0,0],[.001,.001,0]]);faces=np.array([[0,1,2]]);c=dict(positions=v,faces=faces,stationary_outer_vertex_ids=np.array([0,1]));frames={k:v.copy() for k in (0,25,50,75,100)};frames[100][2,2]=.001
    before=np.cross(frames[100][1]-frames[100][0],frames[100][2]-frames[100][0]);assert np.degrees(np.arccos(before[2]/np.linalg.norm(before)))>40
    out,protected,report=m.boundary_planes(c,frames,np.array([0.,0,1.]))
    assert np.array_equal(out[0],v) and np.array_equal(out[100][:2],v[:2])
    assert out[100][2,2]==pytest.approx(0,abs=1e-12) and protected[2]
    assert report['maximum_tangent_projection']==pytest.approx(.001)


def test_boundary_plane_refuses_unbounded_projection():
    m=module();v=np.array([[0.,0.,0.],[.002,0,0],[.001,.001,0]]);c=dict(positions=v,faces=np.array([[0,1,2]]),stationary_outer_vertex_ids=np.array([0,1]));frames={k:v.copy() for k in (0,25,50,75,100)};frames[100][2,2]=.01
    with pytest.raises(m.Refused,match='bound'):m.boundary_planes(c,frames,np.array([0.,0,1.]))


def test_storage_repair_never_waives_a_real_fold_or_moves_neutral():
    m=module();v=np.array([[0.,0.,0.],[.002,0,0],[.001,.001,0]]);faces=np.array([[0,1,2]]);frames={k:v.copy() for k in (0,25,50,75,100)}
    out,edits=m.oriented_storage(frames,faces,np.array([0.,0,1.]),[])
    assert not edits and all(np.array_equal(out[k],v) for k in out)
    frames[100]=frames[100][[0,2,1]]
    with pytest.raises(m.Refused,match='folded'):m.oriented_storage(frames,faces,np.array([0.,0,1.]),[])


def test_smooth_clearance_bounds_and_keeps_neutral():
    from tests.unit.avatar.test_relay_lid_transition import clearance_fixture
    m=module();c,core,e=clearance_fixture();old=c['frames'][0].copy()
    out,report=m.clear_collar(c,core,e,np.ones(3))
    assert np.array_equal(out[0],old) and report['minimum_sampled_collar_minus_core_gap']>=.00005-2e-7
    with pytest.raises(m.Refused):m.clear_collar(c,core,e,np.zeros(3))


def test_new_core_repair_requires_explicit_optin_and_preserves_other_fields(monkeypatch):
    import copy
    from tests.unit.avatar.test_relay_lid_transition_integration import fixture_transition
    from tests.unit.avatar.test_relay_face_prepare import frame_fixture,stage
    from blender_scripts.authoring import relay_lid_transition as T
    m=stage();target,p=frame_fixture();old=m.compile_face(target,p);cores={s:m.compile_lid_panels(target,e) for s,e in p['eyes'].items()}
    for s,c in cores.items():c.update(vertex_start=old['report']['lid_margin_checks'][s]['body_vertex_start'],face_start=old['report']['lid_margin_checks'][s]['body_face_start'])
    p['lid_transition']=dict(T.SMOOTH_SETTINGS);before=copy.deepcopy(old)
    def compile_repaired(target,eye,core,normals,settings):
        out=fixture_transition(target,eye,core,normals,T.SETTINGS);new=copy.deepcopy(core)
        for k,a in new['frame_positions'].items():a[:,2]+=.0001
        new['normals']=np.tile([.1,0,np.sqrt(.99)],(len(new['positions']),1));out['_repaired_core']=new
        out['report']['core_surface_correction']={'fixture':True};return out
    monkeypatch.setattr(T,'compile_transition',compile_repaired);m._apply_lid_transition(target,p,old,cores);n=len(before['body']['positions']);changed=np.zeros(n,bool)
    for s,c in cores.items():changed[c['vertex_start']:c['vertex_start']+len(c['positions'])]=True
    for k in ('positions','uv'):assert np.array_equal(old['body'][k][:n],before['body'][k])
    assert np.array_equal(old['body']['normals'][:n][~changed],before['body']['normals'][~changed])
    for name,a in before['body']['shapes'].items():
        assert np.array_equal(old['body']['shapes'][name][:n][~changed],a[~changed])
        if name not in ('Blink','AF_Blink_025','AF_Blink_050','AF_Blink_075','exp_happy'):assert np.array_equal(old['body']['shapes'][name][:n],a)
    assert old['report']['lid_transition']['core_correction']['neutral_source_and_other_channels_exact'] is True

def test_final_tangent_check_rejects_fold_after_an_earlier_plane_check():
    m=module();v=np.array([[0.,0.,0.],[.002,0,0],[.001,.001,0]]);c=dict(positions=v,faces=np.array([[0,1,2]]),stationary_outer_vertex_ids=np.array([0,1]));frames={k:v.copy() for k in (0,25,50,75,100)}
    assert m.measure_tangent(c,frames)['maximum_angle_change_degrees']<1e-4
    frames[100][2,2]=.001
    with pytest.raises(m.Refused,match='tangent'):m.measure_tangent(c,frames)
