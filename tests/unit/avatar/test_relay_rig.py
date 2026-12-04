"""Relay rig contracts/math; these host tests never claim a Blender rig pass."""
import copy
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[3]

def stage():
    spec=importlib.util.find_spec('blender_scripts.authoring.relay_rig')
    assert spec is not None, 'Relay profile-bound rig stage is not implemented'
    return importlib.import_module(spec.name)

def contract():
    return json.loads((ROOT/'contracts/identity/relay.json').read_text('utf-8'))

def profile():
    c=contract(); parents=c['core_bones']['ancestry']['descendant_of']
    bones={}
    for i,name in enumerate(c['core_bones']['required']+['LeftReceiverFin','RightReceiverFin']):
        bones[name]={'head':[i*.01,0.,0.], 'tail':[i*.01,1.,0.],
                     'roll_reference':[0.,0.,1.], 'parent':parents.get(name,'Head' if 'ReceiverFin' in name else None),
                     'connect':False,'deform':True,'status':'PROPOSED_AUTHORED'}
    return {'schema':'af-relay-rig-profile/1','product':'relay','lineage_id':'relay-v1',
            'coordinate_space':'BLENDER_WORLD','input_scene':{'path':'working.blend','sha256':'a'*64},
            'identity_contract':{'path':'contracts/identity/relay.json','sha256':'b'*64},
            'bones':bones,'mesh_weights':{'Relay_Body':{'mode':'AUTO_MASKED','vertex_count':3,
              'surface_sha256':'c'*64,'allowed_vertices':{'Hips':[0,1,2]}}},
            'elbows':{side:{'bone':side+'LowerArm','axis_world':[1.,0.,0.],
              'palm_support':{'object':'Relay_Body','triangle':0,'barycentrics':[.2,.3,.5]}}
              for side in ('Left','Right')}}

def test_full_five_digit_profile_keeps_independent_sides():
    m=stage(); p=profile(); p['bones']['RightLowerArm']['head'][0]=-.51
    p['bones']['RightLowerArm']['tail'][0]=-.51
    parsed=m.validate_profile(p,contract())
    assert parsed['RightLowerArm']['head']==[-.51,0.,0.]
    assert all(side+digit+joint in parsed for side in ('Left','Right')
               for digit in ('Thumb','Index','Middle','Ring','Little')
               for joint in ('Proximal','Intermediate','Distal'))


def shape_snapshot():
    v=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32)
    def key(name,coords):return {'name':name,'coordinates':coords.astype(np.float32),'relative_key':'Basis','value':0.,
        'slider_min':0.,'slider_max':1.,'mute':False,'interpolation':'KEY_LINEAR','vertex_group':''}
    return {'use_relative':True,'eval_time':0.,'reference_key':'Basis','show_only_shape_key':False,
        'active_shape_key_index':2,'animation':{'present':False,'has_action':False,'drivers':0,'nla_tracks':0},
        'blocks':[key('Basis',v.copy()),key('vrc.v_aa',v+[0,0,.1]),key('Blink',v+[0,.2,0])]},v


def test_bound_relative_neutral_shape_keys_are_preserved_in_order():
    m=stage();s,v=shape_snapshot();p=profile();w=p['mesh_weights']['Relay_Body']
    w['shape_keys_sha256']=m.array_fingerprint(s)
    m.validate_profile(p,contract())
    assert m.bind_shape_keys(s,v,w)==w['shape_keys_sha256']
    assert m.verify_shape_keys({'Relay_Body':s},{'Relay_Body':copy.deepcopy(s)})['Relay_Body']['names']==['Basis','vrc.v_aa','Blink']


def test_legacy_mesh_without_shape_keys_stays_supported():
    m=stage();w=profile()['mesh_weights']['Relay_Body']
    assert m.bind_shape_keys(None,np.zeros((3,3)),w) is None
    with pytest.raises(m.Refused):m.bind_shape_keys(shape_snapshot()[0],shape_snapshot()[1],w)
    w['shape_keys_sha256']='e'*64
    with pytest.raises(m.Refused):m.bind_shape_keys(None,np.zeros((3,3)),w)


@pytest.mark.parametrize('damage',['coordinates','order','name','relative','minimum','maximum','default','mute','interpolation','group','animation','removed','added'])
def test_rig_must_not_change_any_prepared_facial_shape(damage):
    m=stage();s,_=shape_snapshot();other=copy.deepcopy(s);key=other['blocks'][1]
    if damage=='coordinates':key['coordinates'][1,0]+=.001
    if damage=='order':other['blocks'][1:]=other['blocks'][:0:-1]
    if damage=='name':key['name']='Changed'
    if damage=='relative':key['relative_key']='Blink'
    if damage=='minimum':key['slider_min']=-1.
    if damage=='maximum':key['slider_max']=2.
    if damage=='default':key['value']=.1
    if damage=='mute':key['mute']=True
    if damage=='interpolation':key['interpolation']='KEY_CARDINAL'
    if damage=='group':key['vertex_group']='Head'
    if damage=='animation':other['animation']['present']=True
    if damage=='removed':other['blocks'].pop()
    if damage=='added':other['blocks'].append(copy.deepcopy(key))
    with pytest.raises(m.Refused):m.verify_shape_keys({'Relay_Body':s},{'Relay_Body':other})


@pytest.mark.parametrize('damage',['absolute','driver','action','nla','default','nonfinite','basis','relative','shape','duplicate','preview','unbound','bad_range','latent_bone_group'])
def test_invalid_unbound_or_animated_input_shapes_refuse(damage):
    m=stage();s,v=shape_snapshot()
    if damage=='absolute':s['use_relative']=False
    if damage=='driver':s['animation'].update(present=True,drivers=1)
    if damage=='action':s['animation'].update(present=True,has_action=True)
    if damage=='nla':s['animation'].update(present=True,nla_tracks=1)
    if damage=='default':s['blocks'][1]['value']=1.
    if damage=='nonfinite':s['blocks'][1]['coordinates'][0,0]=np.nan
    if damage=='basis':s['blocks'][0]['coordinates'][0,0]=.1
    if damage=='relative':s['blocks'][1]['relative_key']='Missing'
    if damage=='shape':s['blocks'][1]['coordinates']=np.zeros((2,3),np.float32)
    if damage=='duplicate':s['blocks'][2]['name']='vrc.v_aa'
    if damage=='preview':s['show_only_shape_key']=True
    if damage=='bad_range':s['blocks'][1]['slider_min']=2.
    if damage=='latent_bone_group':s['blocks'][1]['vertex_group']='Head'
    w=profile()['mesh_weights']['Relay_Body'];w['shape_keys_sha256']='0'*64 if damage in ('unbound','nonfinite') else m.array_fingerprint(s)
    with pytest.raises(m.Refused):m.bind_shape_keys(s,v,w)

@pytest.mark.parametrize('damage',['foreign','lineage','space','ring','zero_length','null','nan','bool',
    'cycle','foreign_parent','bad_chain','parallel_roll','extra_bone','missing_fin','connected_gap',
    'missing_palm','wrong_hinge','unknown'])
def test_incomplete_or_ambiguous_profile_refuses(damage):
    m=stage(); p=profile(); bone=p['bones']['LeftLowerArm']
    if damage=='foreign':p['product']='lord-z'
    if damage=='lineage':p['lineage_id']='lord-z-v1'
    if damage=='space':p['coordinate_space']='RAW_DONOR'
    if damage=='ring':p['bones'].pop('RightRingDistal')
    if damage=='zero_length':bone['tail']=bone['head'][:]
    if damage=='null':bone['head']=None
    if damage=='nan':bone['head'][0]=float('nan')
    if damage=='bool':bone['head'][0]=True
    if damage=='cycle':p['bones']['Hips']['parent']='Head'
    if damage=='foreign_parent':bone['parent']='ForeignBone'
    if damage=='bad_chain':p['bones']['RightRingIntermediate']['parent']='RightIndexProximal'
    if damage=='parallel_roll':bone['roll_reference']=[0,1,0]
    if damage=='extra_bone':p['bones']['LordZTail']=copy.deepcopy(bone)
    if damage=='missing_fin':p['bones'].pop('RightReceiverFin')
    if damage=='connected_gap':bone['connect']=True
    if damage=='missing_palm':p['elbows']['Right'].pop('palm_support')
    if damage=='wrong_hinge':p['elbows']['Right']['axis_world']=[-1,0,0]
    if damage=='unknown':p['guess_missing_joints']=True
    with pytest.raises(m.Refused):m.validate_profile(p,contract())

def test_bone_frame_is_proper_and_hinge_bends_toward_surface_palm():
    m=stage(); f=m.bone_frame([0,0,0],[0,2,0],[0,0,1])
    np.testing.assert_allclose(f,np.eye(3),atol=1e-15)
    p=profile()
    snap={'loop_vertices':np.array([0,1,2]),'polygon_loop_start':np.array([0]),
          'polygon_loop_total':np.array([3]),'corner_normals':np.tile([0,0,1.],(3,1)),
          'matrix_world':np.eye(4),'positions':np.array([[0,0,0],[1,0,0],[0,1,0]])}
    result=m.verify_palm_axes(p,{'Relay_Body':snap})
    assert result['Left']['positive_flex_dot_palm']==pytest.approx(1)
    snap['corner_normals']*=-1
    with pytest.raises(m.Refused,match='palm'):m.verify_palm_axes(p,{'Relay_Body':snap})

@pytest.mark.parametrize('damage',['triangle','weights','empty_normal','missing_object'])
def test_palm_attribution_must_resolve_actual_scene(damage):
    m=stage(); p=profile()
    snap={'loop_vertices':np.array([0,1,2]),'polygon_loop_start':np.array([0]),
          'polygon_loop_total':np.array([3]),'corner_normals':np.tile([0,0,1.],(3,1)),
          'matrix_world':np.eye(4),'positions':np.array([[0,0,0],[1,0,0],[0,1,0]])}
    if damage=='triangle':p['elbows']['Left']['palm_support']['triangle']=1
    if damage=='weights':p['elbows']['Left']['palm_support']['barycentrics']=[1,1,1]
    if damage=='empty_normal':snap['corner_normals']*=0
    if damage=='missing_object':p['elbows']['Left']['palm_support']['object']='Absent'
    with pytest.raises(m.Refused):m.verify_palm_axes(p,{'Relay_Body':snap})

def test_masked_baseline_has_four_finite_normalized_influences_without_rescue():
    m=stage(); w=np.array([[1,2,3,4,5],[4,0,0,0,0]],float)
    allowed=np.ones_like(w,dtype=bool); allowed[0,4]=False
    got=m.gate_weights(w,allowed)
    np.testing.assert_allclose(got[0],[.1,.2,.3,.4,0],atol=1e-15)
    np.testing.assert_allclose(got[1],[1,0,0,0,0],atol=1e-15)
    assert (got>0).sum(1).max()==4

@pytest.mark.parametrize('damage',['nan','negative','empty_row','all_blocked','shape','not_bool'])
def test_invalid_heat_or_uncovered_mask_refuses_instead_of_nearest_bone(damage):
    m=stage(); w=np.array([[1.,2.],[1.,1.]]);a=np.ones_like(w,dtype=bool)
    if damage=='nan':w[0,0]=np.nan
    if damage=='negative':w[0,0]=-1
    if damage=='empty_row':w[0]=0
    if damage=='all_blocked':a[0]=False
    if damage=='shape':a=a[:1]
    if damage=='not_bool':a=a.astype(float)
    with pytest.raises(m.Refused):m.gate_weights(w,a)

@pytest.mark.parametrize('damage',['gap','out_of_bounds','duplicate','unknown_bone','unused_bone','unknown_mode'])
def test_weight_ownership_requires_exact_explicit_coverage(damage):
    m=stage();p=profile();w=p['mesh_weights']['Relay_Body']
    if damage=='gap':w['allowed_vertices']['Hips']=[0,1]
    if damage=='out_of_bounds':w['allowed_vertices']['Hips']=[0,1,3]
    if damage=='duplicate':w['allowed_vertices']['Hips']=[0,1,1,2]
    if damage=='unknown_bone':w['allowed_vertices']={'Other':[0,1,2]}
    if damage=='unused_bone':p['bones']['Hips']['deform']=False
    if damage=='unknown_mode':w['mode']='NEAREST_FALLBACK'
    with pytest.raises(m.Refused):m.validate_profile(p,contract())

def test_surface_fingerprint_changes_on_coordinate_uv_normal_or_material_changes():
    m=stage();snap={'positions':np.array([[0.,0,0]]),'loop_vertices':np.array([0]),
       'uv_layers':{'UVMap':np.array([[0.,0.]])},'corner_normals':np.array([[0.,0,1.]]),
       'polygon_material_index':np.array([0]),'matrix_world':np.eye(4)}
    first=m.array_fingerprint(snap)
    for key in ('positions','corner_normals','polygon_material_index','matrix_world'):
        changed=copy.deepcopy(snap);changed[key].flat[0]+=1
        assert m.array_fingerprint(changed)!=first
    changed=copy.deepcopy(snap);changed['uv_layers']['UVMap'][0,0]=.1
    assert m.array_fingerprint(changed)!=first

def test_missing_inherited_lease_creates_no_outputs(tmp_path,monkeypatch):
    m=stage();monkeypatch.delenv('AF_BLENDER_TRANSACTION',raising=False)
    from factory.supervisor.lease import LeaseError
    with pytest.raises(LeaseError):m.run({'staging':str(tmp_path/'never')},tmp_path/'job.json')
    assert not (tmp_path/'never').exists()

def bound_job(tmp_path):
    import hashlib
    def pin(path):return {'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    source=tmp_path/'working.blend';source.write_bytes(b'host fixture, not a Blender scene')
    identity=tmp_path/'contracts'/'identity'/'relay.json';identity.parent.mkdir(parents=True);identity.write_text(json.dumps(contract()))
    p=profile();p['input_scene']=pin(source);p['identity_contract']=pin(identity)
    pp=tmp_path/'profile.json';pp.write_text(json.dumps(p))
    j={'product':'relay','avatar_id':'relay','lineage_id':'relay-v1','action':'relay-rig',
       'operation_id':'host-rig-fixture','derivation':'EXACT_SOURCE_EXTRACTION',
       'construction_source':{'id':'working','path':str(source),'sha256':pin(source)['sha256'],
                              'objects':['Relay_Body'],'appearance_sources':[]},
       'acceptance':{'rig_profile':pin(pp),'correspondence':{'meaning':'exact rest surface',
          'min_face_interior_samples':1,'candidate_to_source':{'p99_mm':.001,'max_mm':.001},
          'source_to_candidate':{'p99_mm':.001,'max_mm':.001}}},
       'staging':str(tmp_path/'new'),'receipt':str(tmp_path/'new'/'receipt.json')}
    jp=tmp_path/'job.json';jp.write_text(json.dumps(j))
    return j,jp,p,pp

def test_bound_profile_loads_exact_scene_and_identity(tmp_path):
    m=stage();j,jp,p,pp=bound_job(tmp_path)
    loaded=m.load_inputs(j,jp,tmp_path)
    assert loaded['profile']==p and loaded['paths']['candidate'].name=='rigged.blend'

@pytest.mark.parametrize('damage',['profile_tamper','scene_tamper','identity_tamper','swapped_scene',
    'foreign_job','old_derivation','extra_mesh','job_tamper','receipt_escape','existing_output','missing_profile'])
def test_source_profile_authority_and_output_collisions_refuse(tmp_path,damage):
    m=stage();j,jp,p,pp=bound_job(tmp_path)
    if damage=='profile_tamper':pp.write_text('{}')
    if damage=='scene_tamper':Path(p['input_scene']['path']).write_bytes(b'changed')
    if damage=='identity_tamper':Path(p['identity_contract']['path']).write_text('{}')
    if damage=='swapped_scene':j['construction_source']['sha256']='f'*64
    if damage=='foreign_job':j['product']=j['avatar_id']='lord-z'
    if damage=='old_derivation':j['derivation']='READ_ONLY'
    if damage=='extra_mesh':j['construction_source']['objects'].append('Other')
    if damage=='job_tamper':jp.write_text('{}')
    if damage=='receipt_escape':j['receipt']=str(tmp_path/'escape.json')
    if damage=='existing_output':Path(j['staging']).mkdir()
    if damage=='missing_profile':j['acceptance'].pop('rig_profile')
    if damage!='job_tamper':jp.write_text(json.dumps(j))
    with pytest.raises(m.Refused):m.load_inputs(j,jp,tmp_path)

def source_snapshot():
    return {'positions':np.array([[0,0,0],[1,0,0],[0,1,0]],dtype=np.float32),
            'loop_vertices':np.array([0,1,2],dtype=np.int32),'polygon_loop_start':np.array([0],dtype=np.int32),
            'polygon_loop_total':np.array([3],dtype=np.int32),'polygon_material_index':np.array([0],dtype=np.int32),
            'polygon_use_smooth':np.array([True]),'corner_normals':np.tile(np.array([0,0,1],np.float32),(3,1)),
            'matrix_world':np.eye(4),'uv_layers':{'UVMap':np.array([[0,0],[1,0],[0,1]],dtype=np.float32)},
            'uv_active':'UVMap','uv_render':['UVMap'],'custom_normal':{'name':'custom_normal','type':'FLOAT_VECTOR','domain':'CORNER','length':3},
            'has_custom_normals':True}

def test_rest_correspondence_measures_arrays_and_interiors():
    m=stage();before=source_snapshot();after=copy.deepcopy(before)
    row=m.rest_proof('Relay_Body',before,after,2)
    assert row['samples']['candidate_to_source_mm']==[0.,0.,0.,0.,0.]
    assert row['sampling']['candidate_face_interior']==2
    assert row['source_face_ids']==[0]
    after['positions'][0,2]=.0001
    with pytest.raises(m.Refused):m.rest_proof('Relay_Body',before,after,2)

@pytest.mark.parametrize('damage',['uv','normal','storage','material','transform','triangle'])
def test_rig_rest_change_is_not_hidden_by_an_unchanged_vertex_count(damage):
    m=stage();before=source_snapshot();after=copy.deepcopy(before)
    if damage=='uv':after['uv_layers']['UVMap'][0,0]=.1
    if damage=='normal':after['corner_normals'][0]=[0,1,0]
    if damage=='storage':after['custom_normal']['type']='SHORT2'
    if damage=='material':after['polygon_material_index'][0]=1
    if damage=='transform':after['matrix_world'][0,3]=.1
    if damage=='triangle':after['loop_vertices']=np.array([0,2,1],dtype=np.int32)
    with pytest.raises(m.Refused):m.rest_proof('Relay_Body',before,after,1)

def test_rest_proof_receipt_is_accepted_by_existing_sourcegate(tmp_path):
    m=stage();j,jp,p,pp=bound_job(tmp_path);inputs=m.load_inputs(j,jp,tmp_path)
    paths=inputs['paths'];paths['root'].mkdir();paths['candidate'].write_bytes(b'host fixture result')
    row=m.rest_proof('Relay_Body',source_snapshot(),source_snapshot(),1)
    receipt=m.write_evidence(j,inputs,{'Relay_Body':row},{'host_test_only':True})
    from factory.qa.sourcegate import postflight
    assert postflight(j,receipt,paths['root'])==[]

def test_actual_bone_frame_must_match_each_side_not_just_bone_names():
    m=stage();p=profile();actual={}
    for name,bone in p['bones'].items():
        actual[name]={'head':bone['head'],'tail':bone['tail'],'parent':bone['parent'],
                      'connect':bone['connect'],'deform':bone['deform'],'frame':np.eye(3).tolist()}
    assert m.verify_bones(p,actual)['bone_count']==len(p['bones'])
    actual['RightLowerArm']['frame']=[[-1,0,0],[0,1,0],[0,0,-1]]
    with pytest.raises(m.Refused,match='frame'):m.verify_bones(p,actual)

def test_final_weights_refuse_unused_declared_fin_or_digit_and_nonfinite_rows():
    m=stage()
    matrices={'Relay_Body':(np.array([[.5,.5],[1.,0.]]),['Hips','LeftReceiverFin'])}
    result=m.weight_report(matrices,{'Hips','LeftReceiverFin'})
    assert result['per_bone_mass']['LeftReceiverFin']==pytest.approx(.5)
    with pytest.raises(m.Refused,match='unused'):m.weight_report(matrices,{'Hips','LeftReceiverFin','RightRingDistal'})
    matrices['Relay_Body'][0][0,0]=np.nan
    with pytest.raises(m.Refused):m.weight_report(matrices,{'Hips','LeftReceiverFin'})

@pytest.mark.parametrize('name',['RightRingDistal','LeftReceiverFin','RightReceiverFin'])
def test_declared_digit_and_fin_cannot_be_a_non_deforming_placeholder(name):
    m=stage();p=profile();p['bones'][name]['deform']=False
    with pytest.raises(m.Refused):m.validate_profile(p,contract())

def test_launcher_must_attest_the_whole_job_not_just_working_blend(tmp_path,monkeypatch):
    m=stage();j,jp,p,pp=bound_job(tmp_path)
    from factory.supervisor.attest import SOURCE_ENV
    monkeypatch.setattr(m,'assert_inherited_transaction',lambda name:'host-boundary-only')
    monkeypatch.setenv(SOURCE_ENV,p['input_scene']['path'])
    with pytest.raises(m.Refused,match='stamped rig job'):m.run(j,jp,repo_root=tmp_path)
    assert not Path(j['staging']).exists()

def test_unregistered_product_cannot_reach_bpy_even_with_job_attestation(tmp_path,monkeypatch):
    m=stage();j,jp,p,pp=bound_job(tmp_path)
    schema=tmp_path/'schema'/'af-identity-contract-3.schema.json';schema.parent.mkdir()
    schema.write_bytes((ROOT/'schema'/'af-identity-contract-3.schema.json').read_bytes())
    from factory.supervisor.attest import SOURCE_ENV
    monkeypatch.setattr(m,'assert_inherited_transaction',lambda name:'host-boundary-only')
    monkeypatch.setenv(SOURCE_ENV,str(jp))
    with pytest.raises(m.Refused,match='registered Relay writer'):m.run(j,jp,repo_root=tmp_path)
    assert not Path(j['staging']).exists()


def blink_snapshot():
    from factory.dcc import relay_blink_frames as B
    s,v=shape_snapshot()
    for weight,name in B.FRAMES[:-1]:
        row=copy.deepcopy(s['blocks'][-1]);row.update(name=name,coordinates=v+np.array([0,weight/1000,0],np.float32));s['blocks'].append(row)
    return s


def blink_job(tmp_path):
    from factory.dcc import relay_blink_frames as B
    m=stage();j,jp,p,pp=bound_job(tmp_path);s=blink_snapshot();c=B.bind({b['name']:b['coordinates'] for b in s['blocks']})
    pin=lambda path:dict(path=str(path),sha256=m.sha(path))
    rp=tmp_path/'hand-report.json';rp.write_text(json.dumps(dict(schema='af-functional-hand-report/1',candidate=p['input_scene'],blink_frame_contract=c)))
    rc=tmp_path/'hand-receipt.json';rc.write_text(json.dumps(dict(schema='af-functional-hand-receipt/1',candidate=p['input_scene'],report=pin(rp))))
    p.update(schema='af-relay-rig-profile/2',blink_frame_contract=c,blink_frame_source=dict(report=pin(rp),receipt=pin(rc),json_pointer='/blink_frame_contract'))
    pp.write_text(json.dumps(p));j['acceptance']['rig_profile']['sha256']=m.sha(pp);jp.write_text(json.dumps(j))
    return j,jp,p,pp,s


def test_rig_blink_binds_parent_report_and_rechecks_actual_frame_arrays(tmp_path):
    m=stage();j,jp,p,pp,s=blink_job(tmp_path)
    loaded=m.load_inputs(j,jp,tmp_path);fields=m.blink_frame_fields(p,{'Relay_Body':s})
    assert fields['blink_frame_contract']==p['blink_frame_contract']
    assert fields['blink_frame_source']['report']==p['blink_frame_source']['report']
    s['blocks'][-1]['coordinates'][0,0]+=.01
    with pytest.raises(RuntimeError):m.blink_frame_fields(p,{'Relay_Body':s})
    Path(p['blink_frame_source']['report']['path']).write_text('{}')
    with pytest.raises(m.Refused):m._rehash(loaded)


@pytest.mark.parametrize('damage',['legacy','wrong_parent','wrong_contract','missing_frame'])
def test_rig_blink_contract_never_implicitly_inferred(tmp_path,damage):
    m=stage();j,jp,p,pp,s=blink_job(tmp_path)
    if damage=='legacy':p['schema']='af-relay-rig-profile/1'
    elif damage=='wrong_parent':p['blink_frame_source']['receipt']['sha256']='0'*64
    elif damage=='wrong_contract':p['blink_frame_contract']['frames'][0]['coordinate_sha256']='0'*64
    else:p['blink_frame_contract']['frames'].pop()
    pp.write_text(json.dumps(p));j['acceptance']['rig_profile']['sha256']=m.sha(pp);jp.write_text(json.dumps(j))
    with pytest.raises(RuntimeError):m.load_inputs(j,jp,tmp_path)


def test_rig_blink_legacy_profile_with_undeclared_helpers_refuses():
    with pytest.raises(RuntimeError):stage().blink_frame_fields(profile(),{'Relay_Body':blink_snapshot()})
