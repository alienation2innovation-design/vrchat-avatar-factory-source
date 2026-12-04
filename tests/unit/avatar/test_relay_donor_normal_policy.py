"""Opt-in donor shading correction must not alter mechanical/source arrays."""
import copy
import numpy as np
import pytest
from blender_scripts.authoring import relay_hand_integrate as H


POLICY='EXACT_POSITION_AREA_WEIGHTED_SOURCE_CHECKED'


def arrays():
    v=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,0,0],[1,1,0],[0,1,0]])
    n=np.tile([0.,0,1.],(6,1));f=np.array([[0,1,2],[3,4,5]])
    raw=dict(positions=v,normals=n,indices=f,source_sha256='1'*64)
    target={**raw,'normals':n.copy(),'source_sha256':'2'*64};target['normals'][3]=[1,0,0]
    donor=dict(attributes={'POSITION':v.copy(),'NORMAL':target['normals'].copy(),'TEXCOORD_0':v[:,:2].copy()},faces=f.copy(),materials=np.array([5,5]),source_face=np.array([0,1]))
    return raw,target,donor


def test_source_checked_normal_correction_preserves_every_non_normal_array():
    raw,target,donor=arrays();before=copy.deepcopy(donor)
    out,report=H.apply_donor_normal_policy(donor,raw,target,POLICY)
    assert np.array_equal(out['attributes']['NORMAL'],raw['normals'])
    for k in ('POSITION','TEXCOORD_0'):assert np.array_equal(out['attributes'][k],before['attributes'][k])
    for k in ('faces','materials','source_face'):assert np.array_equal(out[k],before[k])
    assert np.array_equal(donor['attributes']['NORMAL'],before['attributes']['NORMAL'])
    assert report['non_normal_arrays_exact'] and report['acceptance_gate'] is False
    assert report['raw_source']['reference_disagreement_rows_over_1_degree']==0
    assert report['target_before']['reference_disagreement_rows_over_1_degree']==1
    assert report['repaired_after']['reference_disagreement_rows_over_1_degree']==0


def test_legacy_normal_preserve_is_exact_no_new_report():
    raw,target,donor=arrays();out,report=H.apply_donor_normal_policy(donor,raw,target,'PRESERVE')
    assert out is donor and report is None


@pytest.mark.parametrize('damage',['source_crease','source_opposed','unsupported','cancelled'])
def test_normal_policy_refuses_unjustified_or_undefined_smoothing(damage):
    raw,target,donor=arrays();policy=POLICY
    if damage=='source_crease':raw['normals'][3]=[1,0,0]
    if damage=='source_opposed':raw['normals'][:]=[0,0,-1]
    if damage=='unsupported':policy='AUTO'
    if damage=='cancelled':donor['faces']=np.r_[donor['faces'],donor['faces'][:,::-1]];donor['materials']=np.tile(donor['materials'],2);donor['source_face']=np.tile(donor['source_face'],2)
    with pytest.raises((H.Refused,ValueError)):H.apply_donor_normal_policy(donor,raw,target,policy)


def test_old_parameter_schema_refuses_new_policy_field_before_reading_any_pin():
    from factory.qa import functional_hand as Q
    from factory.avatar.project import ProjectError
    p=dict(schema='af-relay-hand-parameters/4',product_id='relay',lineage_id='relay-v1',coordinate_frame='BODY_TARGET_NATIVE_GLTF_Y_UP',fit_proposal={},sides={},hidden_cap=Q.CAP,compact_unused=True,topology_coordinates='STORED_FLOAT32',donor_normal_policy=POLICY)
    with pytest.raises(ProjectError,match='schema'):Q.validate_parameters(p,{},'.')


def test_source_comparison_rejects_missing_or_duplicated_final_donor_faces():
    raw,target,donor=arrays()
    source=dict(positions=raw['positions'].copy(),normals=raw['normals'].copy(),uv=donor['attributes']['TEXCOORD_0'],faces=donor['faces'],materials=donor['materials'],source_face=np.array([10,11]),shapes={})
    # Body is deliberately remote and no old-hand triangles are requested for removal.
    body=copy.deepcopy(source);body['positions']-=10;body['source_face']=np.array([0,1])
    final={k:np.r_[body[k],source[k]] for k in ('positions','normals','uv')}
    final.update(faces=np.r_[body['faces'],source['faces']+6],materials=np.r_[body['materials'],source['materials']],source_face=np.array([0,1,0,1]),shapes={})
    sides={'Left':dict(matrix=np.eye(4).tolist(),reflection=False,origin=[0,0,-1],normal=[0,0,1],donor_station_offset=.1,body_original_face_ids=[0])}
    record={'Left':{'donor_vertex_offset':6,'donor_mapping':{'vertex_count':6,'final_face_ids':[2,3],'source_target_face_ids':[0,1]}}}
    r=H.compare_held_source_regions(body,body['faces'],donor,sides,final,record)
    assert r['sides']['Left']['held_faces']['faces']==2
    # Existing hand construction adds an explicit hidden inner-shell cap. It
    # must be separately declared, never mistaken for a second donor layer.
    capped=copy.deepcopy(final);captri=np.array([[6,10,8]])
    capped['faces']=np.r_[capped['faces'],captri];capped['materials']=np.r_[capped['materials'],[7]];capped['source_face']=np.r_[capped['source_face'],[-1]]
    cap=dict(side='Left',role='AUTHORED_HIDDEN_INTERIOR_CAP_UNTEXTURED',faces=[4],precompaction_triangles=captri.tolist())
    with pytest.raises((H.Refused,ValueError)):H.compare_held_source_regions(body,body['faces'],donor,sides,capped,record)
    H.compare_held_source_regions(body,body['faces'],donor,sides,capped,record,authored_caps=[cap])
    wrong=copy.deepcopy(cap);wrong['precompaction_triangles']=[[6,8,10]]
    with pytest.raises((H.Refused,ValueError)):H.compare_held_source_regions(body,body['faces'],donor,sides,capped,record,authored_caps=[wrong])
    # A second shell in NEW rows is outside the mapped donor interval; it must
    # not be silently treated as body, even if its material/source ID is forged.
    for material,source_ids in ((5,[-1,-1]),(0,[0,1])):
        extra=copy.deepcopy(final)
        for key in ('positions','normals','uv'):extra[key]=np.r_[extra[key],source[key]]
        extra['positions'][12:,2]+=.001
        extra['faces']=np.r_[extra['faces'],source['faces']+12]
        extra['materials']=np.r_[extra['materials'],[material,material]]
        extra['source_face']=np.r_[extra['source_face'],source_ids]
        with pytest.raises((H.Refused,ValueError),match='body|inventory'):
            H.compare_held_source_regions(body,body['faces'],donor,sides,extra,record)
    record['Left']['donor_mapping']['final_face_ids']=[2]
    record['Left']['donor_mapping']['source_target_face_ids']=[0]
    with pytest.raises((H.Refused,ValueError)):H.compare_held_source_regions(body,body['faces'],donor,sides,final,record)


def test_schema5_keeps_sealed_placement_and_requires_explicit_policy(tmp_path,monkeypatch):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace
    from factory.qa import functional_hand as Q
    from factory.avatar.project import ProjectError
    path=Path(__file__).with_name('test_functional_hand_postflight.py')
    spec=importlib.util.spec_from_file_location('normal_policy_fixture',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    packet=m.packet.__wrapped__(tmp_path,monkeypatch,SimpleNamespace(param='relocated'))
    b=packet['job']['construction_source']
    import json
    p=json.loads((tmp_path/b['hand_parameters']['path']).read_text())
    p['schema']='af-relay-hand-parameters/5';p['donor_normal_policy']=POLICY
    for s in p['sides'].values():
        s['local_retopology']=dict(mode='SOURCE_CHART_DISK_OVERLAY',apex_rows=[0],apex_source_positions=[[0.,0.,0.]],source_surface_array_sha256='a'*64)
    Q.validate_parameters(p,b,tmp_path)
    for change in ('missing','unsupported','placement'):
        q=copy.deepcopy(p)
        if change=='missing':q.pop('donor_normal_policy')
        if change=='unsupported':q['donor_normal_policy']='AUTO'
        if change=='placement':q['sides']['Left']['origin'][0]+=.001
        with pytest.raises(ProjectError):Q.validate_parameters(q,b,tmp_path)


def test_final_donor_continuity_protects_body_and_reports_interface_disagreement():
    raw,target,donor=arrays();p=raw['positions'];f=raw['indices']
    final=dict(positions=np.r_[p,p],normals=np.r_[np.tile([1.,0,0],(6,1)),target['normals']],uv=np.r_[p[:,:2],p[:,:2]],
               faces=np.r_[f,f+6],materials=np.array([0,0,5,5]),source_face=np.array([10,11,0,1]),shapes={'Blink':np.zeros((12,3))})
    records={'Left':{'donor_vertex_offset':6,'donor_mapping':{'vertex_count':6,'final_face_ids':[2,3]}}}
    old=copy.deepcopy(final)
    out,report=H.finalize_donor_normal_continuity(final,records)
    assert np.array_equal(out['normals'][:6],old['normals'][:6])
    assert np.array_equal(out['normals'][6:],raw['normals'])
    for key in ('positions','uv','faces','materials','source_face'):assert np.array_equal(out[key],old[key])
    assert np.array_equal(out['shapes']['Blink'],old['shapes']['Blink'])
    assert np.array_equal(final['normals'],old['normals'])
    assert report['body_donor_interface']['rows_over_1_degree']>0
    assert report['protected_body_normals_exact'] is True


def test_final_normal_policy_refuses_donor_faces_claiming_protected_body_rows():
    raw,target,donor=arrays();final=dict(positions=raw['positions'],normals=target['normals'],faces=raw['indices'])
    records={'Left':{'donor_vertex_offset':3,'donor_mapping':{'vertex_count':3,'final_face_ids':[0,1]}}}
    with pytest.raises(H.Refused):H.finalize_donor_normal_continuity(final,records)


def test_exhaustive_inventory_rederives_actual_body_contour_splits():
    import importlib.util
    from pathlib import Path
    spec=importlib.util.spec_from_file_location('normal_body_split_fixture',Path(__file__).with_name('test_relay_hand_integrate.py'))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    _,faces,body,donor,sides=m.sample()
    result=H.compile_source_band(body,faces,donor,sides)
    assert all(result['sides'][s]['source_band']['body_boundary_splits'] for s in sides)
    check=H.compare_held_source_regions(body,faces,donor,sides,result['body'],result['sides'],authored_caps=result['patches'])
    census=check['exhaustive_face_ownership']
    assert census['body_faces']+census['donor_faces']+census['authored_cap_faces']==census['total_faces']
    corrupted=copy.deepcopy(result['body'])
    row=result['sides']['Left']['source_band']['body_boundary_splits'][0]['vertex']
    corrupted['positions'][row,0]+=.001
    with pytest.raises((H.Refused,ValueError),match='body|inventory'):
        H.compare_held_source_regions(body,faces,donor,sides,corrupted,result['sides'],authored_caps=result['patches'])
