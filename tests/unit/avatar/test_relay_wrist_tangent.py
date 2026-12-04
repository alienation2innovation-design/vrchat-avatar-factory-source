"""Source-derived wrist tangent correction; synthetic numeric controls only."""
import copy
import numpy as np
import pytest
from blender_scripts.authoring import relay_hand_integrate as H


def surface(stations, radii, count=32):
    angle=np.arange(count)*2*np.pi/count
    p=np.concatenate([np.c_[r*np.cos(angle),r*np.sin(angle),np.full(count,z)] for z,r in zip(stations,radii)])
    faces=[]
    for k in range(len(stations)-1):
        for i in range(count):
            a=k*count+i;b=k*count+(i+1)%count;c=b+count;d=a+count
            faces.extend([[a,b,c],[a,c,d]])
    n=p.copy();n[:,2]=0;n/=np.linalg.norm(n,axis=1)[:,None]
    return dict(positions=p,normals=n,uv=p[:,:2].copy(),faces=np.array(faces),materials=np.zeros(len(faces),int),source_face=np.arange(len(faces)),shapes={'Blink':np.zeros_like(p)})


def fixture():
    # Source cuff is cylindrical; raw donor widens at slope 0.8. Existing
    # smoothstep joins positions but leaves precisely that slope at the seam.
    L=.02;body=surface([-.01,0],[.03,.03]);raw=surface([0,.002,.005,.01,.015,.02,.03],[.02,.0216,.024,.028,.032,.036,.044])
    mapped=copy.deepcopy(raw);s=raw['positions'][:,2];w=1-np.clip(s/L,0,1);w=w*w*(3-2*w);d=raw['positions'].copy();d[:,2]=0;d/=np.linalg.norm(d,axis=1)[:,None]
    mapped['positions']+=.01*w[:,None]*d
    band={'moved_vertex_ids':np.flatnonzero(s<L).tolist()}
    return body,raw,list(range(32,64)),list(range(32)),mapped,band,L


def run(case=None,option=None):
    b,r,br,dr,m,band,L=fixture() if case is None else case
    return H.match_source_wrist_tangent(b,r,br,dr,m,band,[0,0,0],[0,0,1],[1,0,0],L,
        option or {'mode':'SOURCE_CONTOUR_TANGENT_HERMITE','max_displacement':.01})


def test_source_tangent_changes_geometry_and_reduces_actual_seam_normal_gap():
    b,r,br,dr,m,band,L=fixture();out,proof=run((b,r,br,dr,m,band,L))
    assert not np.array_equal(out['positions'],m['positions'])
    assert proof['seam_geometry']['after_max_degrees']<proof['seam_geometry']['before_max_degrees']
    assert proof['geometry_delta']['maximum']>0
    held=(m['positions'][:,2]==0)|(m['positions'][:,2]>=L)
    assert np.array_equal(out['positions'][held],m['positions'][held])
    for k in ('faces','uv','materials','source_face'):assert np.array_equal(out[k],m[k])
    assert np.array_equal(out['shapes']['Blink'],m['shapes']['Blink'])
    assert proof['acceptance_gate'] is False


def test_tangent_option_refuses_unknown_or_unbounded_parameters():
    for option in ({'mode':'AUTO','max_displacement':.01},{'mode':'SOURCE_CONTOUR_TANGENT_HERMITE','max_displacement':1.},
        {'mode':'SOURCE_CONTOUR_TANGENT_HERMITE','max_displacement':.01,'ignore_folds':True}):
        with pytest.raises(H.Refused):run(option=option)


def test_tangent_displacement_budget_refuses_instead_of_clamping():
    with pytest.raises(H.Refused,match='displacement'):run(option={'mode':'SOURCE_CONTOUR_TANGENT_HERMITE','max_displacement':.00001})


def test_tangent_unmoved_source_row_cannot_be_modified():
    case=list(fixture());case[5]=dict(moved_vertex_ids=[])
    with pytest.raises(H.Refused,match='band|scope'):run(case)


def test_tangent_payload_requires_existing_source_subdivision():
    # Unknown side authoring fields must not be silently accepted by legacy
    # compiler callers, even without a complete production receipt.
    _,_,_,_,m,_,_=fixture()
    with pytest.raises(H.Refused,match='subdivision|tangent'):
        H.compile_source_band(m,m['faces'],{},dict(Left=dict(wrist_tangent_join={'mode':'SOURCE_CONTOUR_TANGENT_HERMITE','max_displacement':.01}),Right={}))


def test_final_tangent_normals_copy_body_at_seam_and_hold_distal():
    b,r,br,dr,m,band,L=fixture();corrected,proof=run((b,r,br,dr,m,band,L))
    final,start=H._append_surface(b,corrected)
    record={'Left':dict(donor_vertex_offset=start,donor_mapping=dict(vertex_count=len(m['positions']),final_face_ids=list(range(len(b['faces']),len(final['faces'])))),
        station_subdivision={'tangent_join':proof})}
    side={'Left':dict(origin=[0,0,0],normal=[0,0,1],width_axis=[1,0,0],donor_station_offset=L,
        wrist_tangent_join={'mode':'SOURCE_CONTOUR_TANGENT_HERMITE','max_displacement':.01})}
    out,report=H.finalize_donor_normal_continuity(final,record,sides=side)
    assert np.array_equal(out['normals'][:start],final['normals'][:start])
    assert np.array_equal(out['normals'][start:start+32],b['normals'][32:64])
    distal=np.flatnonzero(m['positions'][:,2]>=L)+start
    assert np.array_equal(out['normals'][distal],final['normals'][distal])
    assert report['body_donor_interface']['maximum_angle_degrees']==0
    assert report['sides']['Left']['changed_render_rows']==int(np.any(out['normals'][start:]!=final['normals'][start:],axis=1).sum())


def test_tangent_refuses_new_opposed_triangle_instead_of_reorienting_it():
    case=list(fixture());mapped=case[4];rows=np.flatnonzero(mapped['positions'][:,2]==.005)
    radial=mapped['positions'][rows,:2];mapped['positions'][rows,:2]=radial/np.linalg.norm(radial,axis=1)[:,None]*.0001
    with pytest.raises(H.Refused,match='opposed|topology|intersection'):run(case)


def test_tangent_refuses_new_collision_with_protected_body():
    case=list(fixture());candidate,proof=run(case)
    b,r,br,dr,m,band,L=case
    changed=proof['changed_face_ids'];d=np.linalg.norm(candidate['positions']-m['positions'],axis=1)
    fi=max(changed,key=lambda i:float(d[m['faces'][i]].mean()))
    tri=candidate['positions'][m['faces'][fi]];centre=tri.mean(0)
    edge=H.fit.unit(tri[1]-tri[0]);normal=H.fit.unit(np.cross(tri[1]-tri[0],tri[2]-tri[0]));size=float(d[m['faces'][fi]].mean())/10
    obstacle=np.array([centre-size*edge-size*normal,centre+size*edge-size*normal,centre+size*normal])
    start=len(b['positions']);b=copy.deepcopy(b)
    b['positions']=np.r_[b['positions'],obstacle];b['normals']=np.r_[b['normals'],np.tile(normal,(3,1))];b['uv']=np.r_[b['uv'],np.zeros((3,2))]
    b['faces']=np.r_[b['faces'],[[start,start+1,start+2]]];b['materials']=np.r_[b['materials'],[0]];b['source_face']=np.r_[b['source_face'],[-1]]
    b['shapes']['Blink']=np.r_[b['shapes']['Blink'],np.zeros((3,3))];case[0]=b
    with pytest.raises(H.Refused,match='intersection'):run(case)


def test_schema6_is_explicit_and_legacy_rejects_the_new_side_field(tmp_path,monkeypatch):
    import importlib.util,json
    from pathlib import Path
    from types import SimpleNamespace
    from factory.qa import functional_hand as Q
    from factory.avatar.project import ProjectError
    path=Path(__file__).with_name('test_functional_hand_postflight.py')
    spec=importlib.util.spec_from_file_location('tangent_fixture',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    packet=m.packet.__wrapped__(tmp_path,monkeypatch,SimpleNamespace(param='relocated'));binding=packet['job']['construction_source']
    p=json.loads((tmp_path/binding['hand_parameters']['path']).read_text());p['schema']='af-relay-hand-parameters/6';p['donor_normal_policy']='EXACT_POSITION_AREA_WEIGHTED_SOURCE_CHECKED'
    for s in p['sides'].values():
        s['local_retopology']=dict(mode='SOURCE_CHART_DISK_OVERLAY',apex_rows=[0],apex_source_positions=[[0.,0.,0.]],source_surface_array_sha256='a'*64)
        s['wrist_tangent_join']=dict(mode='SOURCE_CONTOUR_TANGENT_HERMITE',max_displacement=.01)
    Q.validate_parameters(p,binding,tmp_path)
    for damage in ('legacy','missing','unknown','bound'):
        bad=copy.deepcopy(p)
        if damage=='legacy':bad['schema']='af-relay-hand-parameters/5'
        elif damage=='missing':bad['sides']['Left'].pop('wrist_tangent_join')
        elif damage=='unknown':bad['sides']['Left']['wrist_tangent_join']['mode']='AUTO'
        else:bad['sides']['Left']['wrist_tangent_join']['max_displacement']=.1
        with pytest.raises(ProjectError):Q.validate_parameters(bad,binding,tmp_path)
