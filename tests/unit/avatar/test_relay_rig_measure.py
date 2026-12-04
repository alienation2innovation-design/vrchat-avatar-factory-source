"""Read-only rig measurement controls; no Blender launch or model saves."""
import copy
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[3]


def stage():
    spec=importlib.util.find_spec('blender_scripts.authoring.relay_rig_measure')
    assert spec is not None, 'source-bound Relay rig measurement is missing'
    return importlib.import_module(spec.name)


def triangle_snapshot():
    return {'positions':np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32),
      'loop_vertices':np.array([0,1,2],np.int32),'polygon_loop_start':np.array([0],np.int32),
      'polygon_loop_total':np.array([3],np.int32),'corner_normals':np.tile([0,0,1.],(3,1)),
      'matrix_world':np.eye(4)}


def test_reattribution_uses_actual_triangle_not_invalid_viewer_surface_string():
    m=stage();s=triangle_snapshot()
    got=m.nearest_support(s['positions'],np.array([[0,1,2]]),s['corner_normals'],[.2,.3,.01],max_distance=.02)
    assert got['triangle']==0
    assert np.allclose(got['barycentrics'],[.5,.2,.3])
    assert got['distance']==pytest.approx(.01)
    assert np.allclose(got['point'],[.2,.3,0])
    assert m.nearest_support(s['positions'],np.array([[0,1,2]]),s['corner_normals'],np.array([.2,.3,0]),max_distance=.02)['distance']==pytest.approx(0,abs=1e-16)
    with pytest.raises(m.Refused):m.nearest_support(s['positions'],np.array([[0,1,2]]),s['corner_normals'],[.2,.3,.1],max_distance=.02)


def test_center_station_uses_both_hits_and_keeps_opposite_shoe_outside_domain():
    m=stage()
    # Four parallel triangles: only the two positive-X sides are this shoe.
    v=np.array([[x,y,z] for x in [-4,-2,1,3] for y,z in [(0,0),(1,0),(0,1)]],float)
    f=np.arange(12).reshape(-1,3)
    got=m.center_station(v,f,[3,.2,.2],axis=0,axis_bounds=[.5,3.5])
    assert np.allclose(got['point'],[2,.2,.2]);assert got['unique_hits']==2
    assert got['status']=='AUTHORED_OUTER_HIT_MIDPOINT_NOT_ANATOMICAL_PROOF'
    with pytest.raises(m.Refused):m.center_station(v,f,[3,2,2],axis=0,axis_bounds=[.5,3.5])


def test_independent_hand_transform_reflection_and_frames():
    m=stage();p=json.loads((ROOT/'docs/afgen/relay-joint-profile-20261003/profile.json').read_text())
    left=np.eye(4);left[:3,3]=[1,2,3]
    right=np.diag([-2.,2.,2.,1.]);right[:3,3]=[-1,4,5]
    got=m.transform_joint_proposal(p,np.eye(4),{'Left':left,'Right':right})
    rows={r['name']:r for r in p['proposed_body_and_donor_pivots']}
    raw=np.array(rows['ThumbProximal']['raw_xyz'])
    assert np.allclose(got['LeftThumbProximal'],raw+[1,2,3])
    assert np.allclose(got['RightThumbProximal'],[-2*raw[0]-1,2*raw[1]+4,2*raw[2]+5])
    assert got['LeftLowerArm']==rows['LeftLowerArm']['raw_xyz']
    with pytest.raises(m.Refused):m.transform_joint_proposal(p,np.eye(4),{'Left':left})


def hand_map():
    return {'final_face_ids':[0],'precompaction_triangles':[[3,4,5]],
      'source_target_face_ids':[7],'precompaction_vertex_ids':[3,4,5],
      'transition_modified_precompaction_vertices':[]}


def test_final_palm_uses_compaction_face_map_and_actual_corner_normal():
    m=stage();s=triangle_snapshot();hm=hand_map()
    got=m.map_palm_support(s,hm,[-1,-1,-1,0,1,2],7,[.2,.3,0],max_distance=1e-6)
    assert got['support']=={'object':'Relay_Body','triangle':0,'barycentrics':pytest.approx([.5,.2,.3])}
    assert np.allclose(got['normal'],[0,0,1])
    for damage in ['removed','wrong_face','modified','wrong_winding','negative']:
        bad=copy.deepcopy(hm);lookup=[-1,-1,-1,0,1,2]
        if damage=='removed':lookup[3]=-1
        if damage=='wrong_face':bad['source_target_face_ids']=[8]
        if damage=='modified':bad['transition_modified_precompaction_vertices']=[3]
        if damage=='wrong_winding':bad['precompaction_triangles']=[[3,5,4]]
        if damage=='negative':bad['precompaction_triangles']=[[-1,4,5]]
        with pytest.raises(m.Refused):m.map_palm_support(s,bad,lookup,7,[.2,.3,0],max_distance=1e-6)


def test_masks_respect_explicit_domains_and_exclude_fins_from_head():
    m=stage();bones={
      'Head':{'head':[0,0,0],'tail':[0,1,0],'parent':None,'deform':True},
      'LeftHand':{'head':[3,0,0],'tail':[3,1,0],'parent':'Head','deform':True},
      'LeftReceiverFin':{'head':[0,0,0],'tail':[0,1,0],'parent':'Head','deform':True}}
    v=np.array([[0,0,0],[3,0,0],[0,.5,0]],float)
    masks=m.baseline_masks(v,bones,{'body':{'vertices':[0],'bones':['Head']},
      'Left':{'vertices':[1],'bones':['LeftHand']}},{'LeftReceiverFin':{'vertices':[2],'excluded_head_hair_vertices':[0]}})
    assert masks=={'Head':[0],'LeftHand':[1],'LeftReceiverFin':[2]}
    with pytest.raises(m.Refused):m.baseline_masks(v,bones,{'body':{'vertices':[0,1,2],'bones':['Head']}},{'LeftReceiverFin':{'vertices':[2],'excluded_head_hair_vertices':[2]}})


def test_missing_anatomical_inputs_yield_unresolved_not_fallback_profile():
    m=stage();p=json.loads((ROOT/'docs/afgen/relay-joint-profile-20261003/profile.json').read_text())
    heads=m.transform_joint_proposal(p,np.eye(4),{'Left':np.eye(4),'Right':np.diag([-1.,1.,1.,1.])})
    bones,missing=m.build_bones(heads,{}, {},{},[0,0,1],json.loads((ROOT/'contracts/identity/relay.json').read_text()))
    assert 'LeftToes.head' in missing and 'RightToes.head' in missing
    assert 'LeftThumbDistal.tail' in missing and 'RightRingDistal.tail' in missing
    assert 'LeftEye.head' in missing
    assert 'LeftToes' not in bones


def test_actual_final_shape_bytes_are_bound_and_non_neutral_shapes_refuse():
    m=stage();s=triangle_snapshot();v=s['positions']
    def block(name):return {'name':name,'coordinates':v.copy(),'relative_key':'Basis','value':0.,
      'slider_min':0.,'slider_max':1.,'mute':False,'interpolation':'KEY_LINEAR','vertex_group':''}
    keys={'use_relative':True,'eval_time':0.,'reference_key':'Basis','show_only_shape_key':False,
      'active_shape_key_index':0,'animation':{'present':False,'has_action':False,'drivers':0,'nla_tracks':0},'blocks':[block('Basis'),block('Blink')]}
    spec=m.bind_mesh(s,keys,{'Head':[0,1,2]})
    assert spec['surface_sha256']==m.rig.array_fingerprint(s)
    assert spec['shape_keys_sha256']==m.rig.array_fingerprint(keys)
    keys['blocks'][1]['value']=1
    with pytest.raises(m.rig.Refused):m.bind_mesh(s,keys,{'Head':[0,1,2]})


def test_pin_rejects_tamper_and_report_does_not_overwrite(tmp_path):
    m=stage();p=tmp_path/'source.json';p.write_text('{}')
    pin={'path':str(p),'sha256':m.sha(p)}
    assert m.read_pin(tmp_path,pin)==p
    p.write_text('{"changed":true}')
    with pytest.raises(m.Refused):m.read_pin(tmp_path,pin)
    out=tmp_path/'report.json';m.write_new(out,{'acceptance_gate':False})
    with pytest.raises(FileExistsError):m.write_new(out,{})


def test_fin_component_selection_does_not_take_disconnected_adjacent_hair():
    m=stage()
    v=np.array([[0,0,0],[0,1,0],[.1,1,0],[.03,.5,.01],[.04,.8,.01],[.05,.5,.01]])
    f=np.array([[0,1,2],[3,4,5]])
    got=m.fin_component(v,f,[0,0,0],[0,1,0],1,radial_limit=.2,base_margin=.001)
    assert got['vertices']==[0,1,2]
    assert got['status']=='CONNECTED_CLIPPED_PROPOSAL_REQUIRES_INSPECTION'
    assert got['acceptance_gate'] is False


def complete_fixture():
    # Every joint has an independent authored point; no anatomy claim in fixture.
    c=json.loads((ROOT/'contracts/identity/relay.json').read_text());heads={}
    for i,n in enumerate(c['core_bones']['required']+['LeftReceiverFin','RightReceiverFin']):heads[n]=[float(i),0,0]
    for side,x in [('Left',10),('Right',40)]:
        heads[side+'LowerArm']=[x,-1,0];heads[side+'Hand']=[x,0,0]
    tails={n:np.array(h)+[0,1,0] for n,h in heads.items() if n in ['Head','Jaw','LeftEye','RightEye','LeftHand','RightHand','LeftToes','RightToes','LeftReceiverFin','RightReceiverFin'] or n.endswith('Distal')}
    palms={s:{'normal':[0,0,1]} for s in ['Left','Right']}
    return c,heads,{k:v.tolist() for k,v in tails.items()},palms


def test_complete_bones_fit_existing_exact_rig_contract_and_side_hinges():
    m=stage();c,heads,tails,palms=complete_fixture()
    bones,missing=m.build_bones(heads,tails,{},palms,[0,0,1],c)
    assert missing==[] and len(bones)==57
    assert bones['Jaw']['deform'] is False
    for s in SIDES:
        b=bones[s+'LowerArm'];frame=m.rig.bone_frame(b['head'],b['tail'],b['roll_reference'])
        assert np.dot(np.cross(frame[:,0],frame[:,1]),palms[s]['normal'])>0


SIDES=('Left','Right')


def test_run_requires_inherited_lease_before_reading_or_creating_output(monkeypatch,tmp_path):
    m=stage()
    def refuse(*args,**kwargs):raise RuntimeError('lease absent')
    monkeypatch.setattr(m,'assert_inherited_transaction',refuse)
    with pytest.raises(RuntimeError,match='lease absent'):m.run({},tmp_path/'job.json',repo_root=tmp_path)
    assert list(tmp_path.iterdir())==[]


def test_loader_refuses_wrong_derivation_and_foreign_scene_before_blender(tmp_path):
    m=stage()
    with pytest.raises(m.Refused):m.load_inputs({'derivation':'EXACT_SOURCE_EXTRACTION'},tmp_path/'j.json',tmp_path)


def assembly_fixture():
    m=stage();c,heads,tails,palms=complete_fixture();vertices=[];records={};fins={};fin_points={}
    for side,x in [('Left',10),('Right',40)]:
        offset=len(vertices);vertices.extend([[x,0,0],[x+1,0,0],[x,1,0]])
        records[side]={'donor_mapping':{'final_face_ids':[offset//3],
          'precompaction_triangles':[[offset,offset+1,offset+2]],'source_target_face_ids':[7],
          'precompaction_vertex_ids':[offset,offset+1,offset+2],'transition_modified_precompaction_vertices':[],
          'matrix_donor_target_to_body_target':np.eye(4).tolist()}}
    for side,x in [('Left',55),('Right',56)]:
        offset=len(vertices);vertices.extend([[x,0,0],[x,1,0],[x+.1,1,0]])
        fin_points[side]={'base':[x,0,0],'tip':[x,1,0],'mid':[x,.9,0]}
        fins[side+'ReceiverFin']={'vertices':[offset,offset+1,offset+2],
          'excluded_head_hair_vertices':[12,13,14],'review_status':'INSPECTED_TECHNICAL_SELECTION','evidence':'synthetic selection'}
    vertices.extend([[0,0,0],[1,0,0],[0,1,0]])
    body={'positions':np.array(vertices,np.float32),'loop_vertices':np.arange(15,dtype=np.int32),
      'polygon_loop_start':np.arange(0,15,3,dtype=np.int32),'polygon_loop_total':np.full(5,3,np.int32),
      'corner_normals':np.tile([0.,0.,1.],(15,1)),'matrix_world':np.eye(4)}
    snapshots={'Relay_Body':body,'Relay_LeftEye':triangle_snapshot(),'Relay_RightEye':triangle_snapshot()}
    metadata={'Relay_Body':{}}
    for side in SIDES:metadata['Relay_'+side+'Eye']={'pivot_blender':heads[side+'Eye'],'forward_blender':[0.,1.,0.]}
    matrices={}
    for side,x in [('Left',10),('Right',40)]:
        matrices[side]=np.eye(4);matrices[side][0,3]=x
    measurement={'heads':heads,'tails':tails,'source_support':{},'fin_points':fin_points,
      'hand_target_matrices':matrices,'body_matrix':np.eye(4),'hand_matrices':matrices,
      'target_palm':{'triangle':7,'point':[.2,.3,0]},'anterior':[0,0,1.]}
    parameters={'input_scene':{'path':'final.blend','sha256':'a'*64},'identity_contract':{'path':'contract.json','sha256':'b'*64},
      'display_tail_lengths':{'Head':.03,'Jaw':.02,'eyes':.01},'fin_limits':{s:{'radial_limit':.2,'base_margin':.001} for s in SIDES},'fin_ownership':fins}
    inputs={'parameters':parameters,'values':{'identity_contract':c,'hand_proof':{'compaction':{'old_to_new':list(range(15))}},
      'hand_report':{'sides':records},'hand_fit':{'sides':{s:{'chosen_proposal':{'matrix_donor_target_to_body_target':np.eye(4).tolist()}} for s in SIDES}}}}
    return inputs,measurement,snapshots,{n:None for n in snapshots},metadata


def test_complete_measurement_emits_existing_rig_profile_without_mutating_inputs():
    m=stage();args=assembly_fixture();before=m.rig.array_fingerprint(args)
    p,report=m.assemble_profile(*args)
    assert before==m.rig.array_fingerprint(args)
    assert report['status']=='PROFILE_READY_FOR_RIG_BASELINE_ONLY' and report['acceptance_gate'] is False
    m.rig.validate_profile(p,args[0]['values']['identity_contract']);m.rig.verify_palm_axes(p,args[2])
    assert p['mesh_weights']['Relay_Body']['allowed_vertices']['LeftReceiverFin']==[6,7,8]
    assert not set([6,7,8])&set(p['mesh_weights']['Relay_Body']['allowed_vertices'].get('Head',[]))


def test_unreviewed_fin_proposal_cannot_emit_runnable_profile():
    m=stage();args=assembly_fixture();args[0]['parameters']['fin_ownership']=None
    p,report=m.assemble_profile(*args)
    assert p is None and report['status']=='INCOMPLETE_MEASUREMENT'
    assert len(report['fin_proposals'])==2


@pytest.mark.parametrize('damage',[None,'unbound','changed'])
def test_measurement_carries_bound_final_hand_blink_frames_into_profile_two(tmp_path,damage):
    from factory.dcc import relay_blink_frames as B
    m=stage();args=assembly_fixture();inputs,_,snaps,shapes,_=args
    v=snaps['Relay_Body']['positions']
    blocks=[{'name':name,'coordinates':v.copy()+np.float32(weight/1000),'relative_key':'Basis',
             'value':0.,'slider_min':0.,'slider_max':1.,'mute':False,'interpolation':'KEY_LINEAR','vertex_group':''}
            for weight,name in ((0,'Basis'),*B.FRAMES)]
    shapes['Relay_Body']={'use_relative':True,'eval_time':0.,'reference_key':'Basis','show_only_shape_key':False,
      'active_shape_key_index':0,'animation':{'present':False,'has_action':False,'drivers':0,'nla_tracks':0},'blocks':blocks}
    contract=B.bind({b['name']:b['coordinates'] for b in blocks})
    if damage!='unbound':inputs['values']['hand_report']['blink_frame_contract']=contract
    report=tmp_path/'hand-report.json';report.write_text(json.dumps(inputs['values']['hand_report']))
    receipt=tmp_path/'hand-receipt.json'
    inputs['values']['hand_receipt']={'report':{'path':report.name,'sha256':m.sha(report)}}
    receipt.write_text(json.dumps(inputs['values']['hand_receipt']))
    inputs['paths']={'hand_receipt':receipt};inputs['parameters']['hand_receipt']={'path':str(receipt),'sha256':m.sha(receipt)}
    if damage=='changed':blocks[1]['coordinates'][0,0]+=.01
    if damage:
        with pytest.raises(RuntimeError):m.assemble_profile(*args)
        return
    profile,measurement=m.assemble_profile(*args)
    assert profile['schema']=='af-relay-rig-profile/2'
    assert profile['blink_frame_contract']==contract==measurement['blink_frame_contract']
    assert profile['blink_frame_source']=={'report':{'path':str(report),'sha256':m.sha(report)},
      'receipt':inputs['parameters']['hand_receipt'],'json_pointer':'/blink_frame_contract'}
    assert m.rig.blink_frame_fields(profile,shapes)['blink_frame_contract']==contract


def test_incomplete_measurement_still_refuses_non_neutral_shape_state():
    m=stage();args=assembly_fixture();args[0]['parameters']['fin_ownership']=None
    positions=args[2]['Relay_Body']['positions']
    args[3]['Relay_Body']={'use_relative':True,'eval_time':0.,'reference_key':'Basis','show_only_shape_key':False,
      'active_shape_key_index':0,'animation':{'present':False,'has_action':False,'drivers':0,'nla_tracks':0},
      'blocks':[{'name':'Basis','coordinates':positions.copy(),'relative_key':'Basis','value':1.,'slider_min':0.,'slider_max':1.,
        'mute':False,'interpolation':'KEY_LINEAR','vertex_group':''}]}
    with pytest.raises(m.rig.Refused,match='neutral'):m.assemble_profile(*args)


@pytest.mark.parametrize('damage',['moved_palm','overlap','bad_matrix','extra_object','unreviewed_fin','escaped_fin'])
def test_final_scene_provenance_or_region_conflicts_refuse(damage):
    m=stage();args=assembly_fixture();inputs,measure,snaps,shapes,meta=args
    if damage=='moved_palm':inputs['values']['hand_report']['sides']['Left']['donor_mapping']['transition_modified_precompaction_vertices']=[0]
    if damage=='overlap':inputs['values']['hand_report']['sides']['Right']=copy.deepcopy(inputs['values']['hand_report']['sides']['Left'])
    if damage=='bad_matrix':snaps['Relay_Body']['matrix_world'][0,3]=1
    if damage=='extra_object':snaps['foreign']=triangle_snapshot()
    if damage=='unreviewed_fin':inputs['parameters']['fin_ownership']['LeftReceiverFin']['review_status']='UNKNOWN'
    if damage=='escaped_fin':inputs['parameters']['fin_ownership']['LeftReceiverFin']['vertices']=[12]
    with pytest.raises(m.Refused):m.assemble_profile(*args)


def loader_fixture(root):
    m=stage();(root/'contracts/identity').mkdir(parents=True)
    def pin(name,value):
        path=root/name;path.write_text(json.dumps(value));return {'path':str(path),'sha256':m.sha(path)}
    scene=pin('final.blend',{})
    identity=pin('contracts/identity/relay.json',json.loads((ROOT/'contracts/identity/relay.json').read_text()))
    assets={n:pin(n+'.glb',{'name':n}) for n in ['body_source','body_target','hand_source','hand_target']}
    fit=pin('fit.json',{'assets':assets})
    joint=pin('joint.json',{'product_id':'relay','lineage_id':'relay-v1','sources':{'body':assets['body_source'],'donor':assets['hand_source']}})
    construction={b:assets[a] for a,b in [('body_source','source_body'),('body_target','target_body'),('hand_source','source_hand'),('hand_target','target_hand')]}
    report=pin('hand-report.json',{'schema':'af-functional-hand-report/1','candidate':scene,'construction_source':construction})
    proof=pin('hand-proof.json',{'schema':'af-functional-hand-proof/1','candidate':scene,'construction_source':construction})
    receipt=pin('hand-receipt.json',{'schema':'af-functional-hand-receipt/1','candidate':scene,'report':report,'proof':proof,'construction_source':construction})
    pick=pin('pick.json',{})
    params={'schema':'af-relay-rig-measure-inputs/1','input_scene':scene,'identity_contract':identity,
      'joint_proposal':joint,'hand_fit':fit,'hand_receipt':receipt,
      'tip_picks':{d:pick for d in ['Thumb','Ring']},'toe_picks':{s:{r:pick for r in ['station','end']} for s in SIDES},
      'fin_picks':{s:{r:pick for r in ['base','tip','mid']} for s in SIDES},
      'fin_limits':{s:{'radial_limit':.02,'base_margin':.001} for s in SIDES},'fin_ownership':None,
      'display_tail_lengths':{'Head':.03,'Jaw':.02,'eyes':.01},'attribution_limits':{'source':.001,'donor_target':.01}}
    binding=pin('parameters.json',params)
    job={'avatar_id':'relay','product':'relay','lineage_id':'relay-v1','action':'test','operation_id':'test',
      'derivation':'READ_ONLY','acceptance':None,'rig_measure':binding,'staging':'builds/_work/measure-test','receipt':'builds/_work/measure-test/receipt.json'}
    jobpath=root/'job.json';jobpath.write_text(json.dumps(job));return job,jobpath,params


def test_loader_binds_complete_final_scene_receipt_and_all_source_inputs(tmp_path):
    m=stage();job,jp,_=loader_fixture(tmp_path);loaded=m.load_inputs(job,jp,tmp_path)
    assert loaded['paths']['input_scene']==tmp_path/'final.blend'
    assert len(loaded['bindings'])>=20
    m._rehash(loaded)
    (tmp_path/'hand-proof.json').write_text('{}')
    with pytest.raises(m.Refused):m._rehash(loaded)


@pytest.mark.parametrize('damage',['receipt_candidate','proof_hash','parameter_extra','identity','lineage','stale_job','old_output'])
def test_loader_rejects_forged_or_stale_sources(tmp_path,damage):
    m=stage();job,jp,p=loader_fixture(tmp_path)
    def rewrite(path,value):
        path=Path(path);path.write_text(json.dumps(value));return m.sha(path)
    if damage=='receipt_candidate':
        rpath=Path(p['hand_receipt']['path']);r=json.loads(rpath.read_text());r['candidate']['sha256']='0'*64
        p['hand_receipt']['sha256']=rewrite(rpath,r)
    if damage=='proof_hash':(tmp_path/'hand-proof.json').write_text('{}')
    if damage=='parameter_extra':p['invented_fallback']=True
    if damage=='identity':p['identity_contract']['path']=str(tmp_path/'fit.json');p['identity_contract']['sha256']=m.sha(tmp_path/'fit.json')
    if damage=='lineage':job['lineage_id']='lord-z-v1'
    if damage=='old_output':(tmp_path/'builds/_work/measure-test').mkdir(parents=True)
    job['rig_measure']['sha256']=rewrite(tmp_path/'parameters.json',p)
    if damage!='stale_job':rewrite(jp,job)
    else:job['action']='other'
    with pytest.raises((m.Refused,m.rig.Refused)):m.load_inputs(job,jp,tmp_path)


def test_loader_rejects_source_conflict_even_when_receipt_pins_are_updated(tmp_path):
    m=stage();job,jp,p=loader_fixture(tmp_path)
    proofpath=tmp_path/'hand-proof.json';proof=json.loads(proofpath.read_text());proof['construction_source']['source_hand']['sha256']='c'*64;proofpath.write_text(json.dumps(proof))
    rp=tmp_path/'hand-receipt.json';receipt=json.loads(rp.read_text());receipt['proof']['sha256']=m.sha(proofpath);rp.write_text(json.dumps(receipt))
    p['hand_receipt']['sha256']=m.sha(rp);pp=tmp_path/'parameters.json';pp.write_text(json.dumps(p))
    job['rig_measure']['sha256']=m.sha(pp);jp.write_text(json.dumps(job))
    with pytest.raises(m.Refused):m.load_inputs(job,jp,tmp_path)


def measurement_project(root):
    from factory.avatar import project as P
    (root/'schema').mkdir()
    schema='af-identity-contract-3.schema.json'
    (root/'schema'/schema).write_bytes((ROOT/'schema'/schema).read_bytes())
    path=P.package_path(root,'relay');path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'schema':P.SCHEMA,'product_id':'relay','aliases':[],
      'sources':[],'writers':{'test':{'status':'READ_ONLY','derivation':'READ_ONLY','region':'rig-measure'}}}))
    return P.load_project(root,'relay')


def test_read_only_project_stamp_expectations_and_loader_bind_full_job(tmp_path):
    from factory.avatar import project as P
    from factory.chronicle import iteration as IT
    m=stage();job,jp,_=loader_fixture(tmp_path);project=measurement_project(tmp_path)
    assert P.work_request(project,'test',repo_root=tmp_path)['acceptance'] is None
    unstamped={k:v for k,v in job.items() if k not in IT.WORK_FIELDS}
    stamped=IT.stamp_work(tmp_path,unstamped)
    assert stamped['acceptance'] is None and stamped['rig_measure']==job['rig_measure']
    expected=IT.job_expectations(tmp_path,stamped)
    assert expected['product']=='relay' and expected['work']['derivation']=='READ_ONLY'
    jp.write_text(json.dumps(stamped))
    loaded=m.load_inputs(stamped,jp,tmp_path)
    assert {'path':str(jp.resolve()),'sha256':m.sha(jp)} in loaded['bindings']
    m._rehash(loaded)
    # Even a change outside the parameter file invalidates the complete bound job.
    stamped['operation_id']='another-operation';jp.write_text(json.dumps(stamped))
    with pytest.raises(m.Refused):m._rehash(loaded)


def test_project_stamp_refuses_old_acceptance_measurement_payload(tmp_path):
    from factory.chronicle import iteration as IT
    _,jobpath,_=loader_fixture(tmp_path);measurement_project(tmp_path)
    job=json.loads(jobpath.read_text());job['acceptance']={'rig_measure':job.pop('rig_measure')}
    with pytest.raises(IT.IterationError,match='acceptance'):IT.stamp_work(tmp_path,job)


@pytest.mark.parametrize('damage',['missing_acceptance','non_null_acceptance','missing_pin','bad_pin'])
def test_loader_requires_read_only_acceptance_and_exact_top_level_pin(tmp_path,damage):
    m=stage();job,jp,_=loader_fixture(tmp_path)
    if damage=='missing_acceptance':job.pop('acceptance')
    if damage=='non_null_acceptance':job['acceptance']={'rig_measure':job['rig_measure']}
    if damage=='missing_pin':job.pop('rig_measure')
    if damage=='bad_pin':job['rig_measure']['sha256']='0'*64
    jp.write_text(json.dumps(job))
    with pytest.raises(m.Refused):m.load_inputs(job,jp,tmp_path)


def test_measured_box_keeps_cap_and_base_but_excludes_connected_medial_hair():
    m=stage()
    v=np.array([[0,-.01,0],[0,1.02,0],[0,1.02,.01],[.03,.5,0],[.03,.5,.01]],np.float32)
    f=np.array([[0,1,2],[0,3,4]])
    got=m.fin_component(v,f,[0,0,0],[0,1,0],1,base_margin=.025,end_margin=.03,
        side_plane_min=-.04,side_plane_max=.029,depth_min=-.02,depth_max=.02)
    assert got['vertices']==[0,1,2]
    assert got['envelope']['kind']=='MEASURED_AXIS_BOX'
    with pytest.raises(m.Refused):m.fin_component(v,f,[0,0,0],[0,1,0],1,base_margin=.025,
        radial_limit=.04,side_plane_min=-.04,side_plane_max=.029,depth_min=-.02,depth_max=.02)


def fin_binding_fixture():
    v=np.array([[0,0,0],[0,1,0],[.1,1,0],[.1,0,0],[.2,-.1,0],[-.1,-.1,0]],np.float32)
    f=np.array([[0,1,2],[0,2,3],[0,4,5]])
    return v,f,[0,1,2,3]


def test_fin_binding_reorders_final_ids_and_preserves_boundary_surface():
    m=stage();v,f,ids=fin_binding_fixture();binding=m.fin_coordinate_binding(v,f,ids)
    order=np.array([5,1,3,4,0,2]);inverse=np.argsort(order)
    got=m.map_fin_coordinate_binding(binding,v[order],inverse[f])
    assert got==sorted(inverse[ids].tolist()) and got!=ids
    assert binding['incident_triangles']==3 and binding['complete_triangles']==2


@pytest.mark.parametrize('damage',['coordinate','boundary_coordinate','orientation','partial_hair','orphan','ambiguous','missing_face'])
def test_fin_rebind_refuses_changed_or_ambiguous_surface(damage):
    m=stage();v,f,ids=fin_binding_fixture();binding=m.fin_coordinate_binding(v,f,ids)
    if damage=='coordinate':v[1,0]+=.001
    if damage=='boundary_coordinate':v[4,0]+=.001
    if damage=='orientation':f[0]=f[0][::-1]
    if damage=='partial_hair':f=np.vstack([f,[1,4,5]])
    if damage=='orphan':f=f[[1,2]]
    if damage=='ambiguous':v=np.vstack([v,v[0]])
    if damage=='missing_face':f=f[[0,2]]
    with pytest.raises(m.Refused):m.map_fin_coordinate_binding(binding,v,f)


def test_fin_binding_refuses_unreferenced_selected_source_row():
    m=stage();v,f,ids=fin_binding_fixture();v=np.vstack([v,[.05,.5,0]])
    with pytest.raises(m.Refused):m.fin_coordinate_binding(v,f,ids+[6])


def fin_rebind_record(v,f,fin_points,limits):
    m=stage();rows={};derived={}
    for side,fin in fin_points.items():
        seed=int(np.argmin(np.linalg.norm(v-fin['mid'],axis=1)))
        actual=m.fin_component(v,f,fin['base'],fin['tip'],seed,**limits[side]);ids=actual['vertices']
        b=m.fin_coordinate_binding(v,f,ids);derived[side+'ReceiverFin']=actual
        rows[side]={**fin,'source_target_vertex_ids':ids,'source_target_complete_face_ids':actual['complete_faces'],
          'vertex_rows':len(ids),'unique_position_count':len(b['coordinate_counts']),'complete_triangle_count':b['complete_triangles'],
          'unique_coordinates':np.unique(v[ids],axis=0).tolist(),'selected_oriented_triangle_sha256':b['complete_sha256']}
    return {'proposal':{'proposals':rows,'limits':limits['Left']},
      'inspection':{'reviewer':'synthetic fixture reviewer','candidate':{'path':'review.blend','sha256':'a'*64}}},derived


def test_profile_assembly_uses_rebound_fin_ids_and_records_exact_scene(monkeypatch):
    m=stage();args=assembly_fixture();inputs,measurement,snaps,_,_=args;body=snaps['Relay_Body']
    body['positions'][12:,2]=1
    limits={s:dict(base_margin=.001,end_margin=.001,side_plane_min=-.2,side_plane_max=.2,depth_min=-.2,depth_max=.2) for s in SIDES}
    inputs['parameters']['fin_limits']=limits
    record,_=fin_rebind_record(body['positions'],body['loop_vertices'].reshape(-1,3),measurement['fin_points'],limits)
    inputs['values']['fin_rebind']=record
    inputs['parameters']['fin_ownership']={'schema':'af-relay-fin-rebind/1','proposal':{'path':'p','sha256':'a'*64},'inspection':{'path':'i','sha256':'b'*64}}
    inputs['sources']={'body_target':('source.glb','c'*64)}
    raw=body['positions'][:,[0,2,1]].copy();raw[:,2]*=-1
    monkeypatch.setattr(m,'_load_source',lambda pin:(raw,body['loop_vertices'].reshape(-1,3),None))
    profile,report=m.assemble_profile(*args)
    assert profile['mesh_weights']['Relay_Body']['allowed_vertices']['LeftReceiverFin']==[6,7,8]
    rebind=report['fin_ownership_rebinding']
    assert rebind['input_scene']==inputs['parameters']['input_scene'] and rebind['acceptance_gate'] is False
    assert rebind['technical_inspection']==record['inspection']
    assert rebind['ownership']['LeftReceiverFin']['excluded_head_hair_vertices']==[12,13,14]
    assert 'NOT_ANATOMICAL' in rebind['ownership']['LeftReceiverFin']['exclusion_semantics']
    record['proposal']['proposals']['Left']['source_target_vertex_ids']=[12,13,14]
    with pytest.raises(m.Refused):m.assemble_profile(*args)


@pytest.mark.parametrize('damage',['limits','picks','selected_hair'])
def test_rebinding_refuses_expanded_scope_or_changed_source_picks(damage):
    m=stage();inputs,measurement,snaps,_,_=assembly_fixture();body=snaps['Relay_Body'];v=body['positions'];f=body['loop_vertices'].reshape(-1,3)
    v[12:,2]=1
    limits=inputs['parameters']['fin_limits'];record,derived=fin_rebind_record(v,f,measurement['fin_points'],limits)
    record=copy.deepcopy(record)
    assert len(m.rebind_inspected_fins(record,v,f,body,measurement,limits,derived))==2
    if damage=='limits':limits=copy.deepcopy(limits);limits['Left']['base_margin']+=.001
    if damage=='picks':measurement['fin_points']['Left']['mid'][0]+=.001
    if damage=='selected_hair':derived['LeftReceiverFin']['vertices'].append(12)
    message={'limits':'envelope differs','picks':'picks differ','selected_hair':'exact source ownership'}[damage]
    with pytest.raises(m.Refused,match=message):m.rebind_inspected_fins(record,v,f,body,measurement,limits,derived)


def inspected_fin_files(root,target_pin=None):
    m=stage()
    def pin(name,value):
        path=root/name;path.write_text(json.dumps(value));return {'path':str(path),'sha256':m.sha(path)}
    target=target_pin or pin('target.glb',{});candidate=pin('diagnostic.blend',{})
    proposal={'schema':'relay-fin-complete-proposal/1','product':'relay','lineage_id':'relay-v1','acceptance_gate':False,
      'source_target':target,'source_measurements':pin('measured.json',{}),'fit_proposal':pin('fit-fin.json',{}),
      'diagnostic_candidate':candidate,'proposals':{s:{'vertex_rows':3,'complete_triangle_count':1} for s in SIDES}}
    proposal_pin=pin('fin-proposal.json',proposal)
    selection={'schema':'relay-fin-selection-diagnostic/1','candidate':candidate,'proposal':proposal_pin,
      'acceptance_gate':False,'model_saved':False,'proposals':{s:{'vertices':[0,1,2],'complete_faces':[0],
        'source_coordinate_and_oriented_face_match':True,'source_target_vertex_ids_are_not_final_ids':True} for s in SIDES}}
    selection_pin=pin('selection.json',selection)
    inspection={'schema':'af-relay-fin-live-inspection/1',
      'status':'INSPECTED_TECHNICAL_SELECTION','reviewer':'fixture, not actual inspection',
      'candidate':candidate,'proposal':proposal_pin,'live_selection':selection_pin,
      'captures':[pin(v+'.png',{'synthetic':v}) for v in ('oblique','left','right','back')],
      'observations':['Synthetic fin-only selection; no live claim.'],'limitations':['Synthetic fixture.'],
      'aesthetic_approval':False,'runtime_verified':False,'model_saved':False}
    declaration={'schema':'af-relay-fin-rebind/1','proposal':proposal_pin,'inspection':pin('inspection.json',inspection)}
    return declaration,proposal,inspection,(Path(target['path']),target['sha256'])


def test_fin_inspection_loader_preserves_all_evidence_pins(tmp_path):
    m=stage();declaration,proposal,inspection,target=inspected_fin_files(tmp_path);bindings=[]
    got=m.load_fin_rebind(declaration,tmp_path,target,bindings)
    assert got['proposal']==proposal and got['inspection']==inspection
    assert {Path(p['path']).name for p in bindings}=={'fin-proposal.json','inspection.json','target.glb','measured.json',
        'fit-fin.json','diagnostic.blend','oblique.png','left.png','right.png','back.png','selection.json'}
    for binding in bindings:m.read_pin(tmp_path,binding)
    (tmp_path/'back.png').write_text('stale')
    with pytest.raises(m.Refused):m.load_fin_rebind(declaration,tmp_path,target,[])


def test_complete_job_loader_activates_rebinding_and_rehashes_live_evidence(tmp_path):
    m=stage();job,jp,p=loader_fixture(tmp_path)
    target=json.loads((tmp_path/'fit.json').read_text())['assets']['body_target']
    declaration,proposal,inspection,_=inspected_fin_files(tmp_path,target)
    p['fin_ownership']=declaration
    pp=tmp_path/'parameters.json';pp.write_text(json.dumps(p));job['rig_measure']['sha256']=m.sha(pp)
    jp.write_text(json.dumps(job));loaded=m.load_inputs(job,jp,tmp_path)
    assert loaded['values']['fin_rebind']['proposal']==proposal
    assert loaded['values']['fin_rebind']['inspection']==inspection
    m._rehash(loaded)
    (tmp_path/'back.png').write_text('changed after loading')
    with pytest.raises(m.Refused):m._rehash(loaded)


@pytest.mark.parametrize('damage',['review','observations','candidate','proposal','view','duplicate_view','runtime','source','selection'])
def test_fin_inspection_loader_rejects_resealed_contradictions(tmp_path,damage):
    m=stage();declaration,proposal,inspection,target=inspected_fin_files(tmp_path)
    if damage=='review':inspection['status']='PENDING'
    if damage=='observations':inspection['observations']=[]
    if damage=='candidate':inspection['candidate']={'path':'other.blend','sha256':'0'*64}
    if damage=='proposal':inspection['proposal']={'path':'other.json','sha256':'0'*64}
    if damage=='view':inspection['captures'].pop()
    if damage=='duplicate_view':inspection['captures'][3]=inspection['captures'][0]
    if damage=='runtime':inspection['runtime_verified']=True
    if damage=='source':target=(target[0],'d'*64)
    if damage=='selection':
        path=tmp_path/'selection.json';s=json.loads(path.read_text());s['proposals']['Right']['source_coordinate_and_oriented_face_match']=False
        path.write_text(json.dumps(s));inspection['live_selection']['sha256']=m.sha(path)
    path=tmp_path/'inspection.json';path.write_text(json.dumps(inspection));declaration['inspection']['sha256']=m.sha(path)
    with pytest.raises(m.Refused):m.load_fin_rebind(declaration,tmp_path,target,[])
