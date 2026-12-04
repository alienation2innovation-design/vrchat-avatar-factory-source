"""Finite hand receipt controls; synthetic arrays are not Blender evidence."""
import copy
import importlib
import importlib.util
from pathlib import Path
import json
import numpy as np
import pytest


def module():
    assert importlib.util.find_spec('factory.qa.functional_hand'), 'functional hand contract missing'
    return importlib.import_module('factory.qa.functional_hand')


def binding():
    b=dict(schema='af-functional-hand-sources/1',operation='FUNCTIONAL_HAND_INTEGRATE')
    for i,k in enumerate(('source_body','target_body','source_hand','target_hand')):
        b[k]=dict(id=k,path=k+'.glb',sha256=str(i+1)*64,objects=['node-0.mesh-0.primitive-0'])
    b['face_scene']=dict(path='face.blend',sha256='5'*64,objects=['Relay_Body','Relay_LeftEye','Relay_RightEye'])
    for k in ('face_receipt','face_report','face_parameters','donor_repair_plan','hand_parameters'):
        b[k]=dict(path=k+'.json',sha256='6'*64)
    return b


def test_finite_binding_and_fixed_diagnostic_settings():
    m=module();m.shape(binding());m.acceptance(m.SETTINGS)


@pytest.mark.parametrize('bad',['missing','extra','duplicate_source','wrong_objects','invalid_pin'])
def test_incomplete_or_ambiguous_binding_refuses(bad):
    from factory.avatar.project import ProjectError
    b=binding()
    if bad=='missing':b.pop('face_receipt')
    if bad=='extra':b['skip_parent']=True
    if bad=='duplicate_source':b['source_hand']=copy.deepcopy(b['source_body'])
    if bad=='wrong_objects':b['face_scene']['objects']=['Relay_Body']
    if bad=='invalid_pin':b['hand_parameters']['sha256']='invalid'
    with pytest.raises(ProjectError):module().shape(b)


def test_contract_cannot_claim_runtime_or_waive_normal_precision():
    from factory.avatar.project import ProjectError
    a=copy.deepcopy(module().SETTINGS);a['functional_hand']['normal_error_max']=.5
    with pytest.raises(ProjectError):module().acceptance(a)


def _load(name):
    path=Path(__file__).with_name(name+'.py');spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def _dump(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def _settings(names):
    return dict(use_relative=True,eval_time=0.,reference_key='Basis',show_only_shape_key=False,active_shape_key_index=0,
         animation=dict(present=False,has_action=False,drivers=0,nla_tracks=0),blocks=[dict(name=k,relative_key='Basis',value=0.,slider_min=0.,slider_max=1.,mute=False,interpolation='KEY_LINEAR',vertex_group='') for k in names])


@pytest.fixture
def packet(tmp_path,monkeypatch,request):
    """Real face+hand compilers; only GLB decode/repair boundary uses synthetic arrays.

    .blend is explicitly an opaque unit placeholder, never Blender evidence.
    Repair algorithm itself has its own source-bound module tests.
    """
    fm=_load('test_functional_face_postflight');hm=_load('test_relay_hand_integrate')
    target,p=fm._face_fixture();attrs,hfaces,body,donor,sides=hm.sample()
    shift=np.array([10.,0,0]);nv=len(target['positions']);nf=len(target['indices'])
    target['positions']=np.r_[target['positions'],attrs['POSITION']+shift]
    target['normals']=np.r_[target['normals'],attrs['NORMAL']]
    target['uv']=np.r_[target['uv'],attrs['TEXCOORD_0']]
    target['indices']=np.r_[target['indices'],hfaces+nv]
    for side,s in sides.items():
        s['origin']=(np.array(s['origin'])+shift).tolist();s['matrix'][0][3]+=10
        s['body_original_face_ids']=[i+nf for i in s['body_original_face_ids']];s['donor_station_offset']=.01
        if getattr(request,'param',None)=='relocated':
            s['origin'][2]-=.02;s['donor_station_offset']=.03
    monkeypatch.setattr(fm,'_face_fixture',lambda:(target,p))
    parent=fm.packet.__wrapped__(tmp_path,monkeypatch);F=parent['stage'];m=module()
    from blender_scripts.authoring import relay_hand_integrate as H
    root=tmp_path;_dump(parent['out']/'receipt.json',parent['receipt'])
    b=dict(schema=m.SCHEMA,operation='FUNCTIONAL_HAND_INTEGRATE')
    b['source_body']=copy.deepcopy(parent['job']['construction_source']['source']);b['target_body']=copy.deepcopy(parent['job']['construction_source']['target'])
    for role in ('source_hand','target_hand'):
        path=root/(role+'.glb');path.write_bytes(('HOST DECODED ARRAY FIXTURE '+role).encode())
        b[role]=dict(id=role,path=path.name,sha256=m._hash(path),objects=[F.importer.SOURCE_OBJECT])
    b['face_scene']=dict(path=str(parent['out']/'face.blend'),sha256=m._hash(parent['out']/'face.blend'),objects=m.OBJECTS)
    for role,path in [('face_receipt',parent['out']/'receipt.json'),('face_report',parent['out']/'report.json'),('face_parameters',root/'parameters.json')]:b[role]=dict(path=str(path),sha256=m._hash(path))
    proposal=dict(product_id='relay',lineage_id='relay-v1',assets={},sides={})
    for a,k in [('body_source','source_body'),('body_target','target_body'),('hand_source','source_hand'),('hand_target','target_hand')]:proposal['assets'][a]={f:b[k][f] for f in ('path','sha256')}
    for side,s in sides.items():
        cp=root/(side+'-cut.json');_dump(cp,{'body_patch_face_ids':s['body_original_face_ids']})
        proposal['sides'][side]=dict(chosen_proposal=dict(matrix_donor_target_to_body_target=s['matrix'],declared_reflection=s['reflection']),cut_plane=dict(origin=s['origin'],normal_toward_fingers=s['normal'],width_axis=s['width_axis']),cut_map=dict(path=cp.name,sha256=m._hash(cp)))
    if getattr(request,'param',None)=='relocated':
        old=copy.deepcopy(proposal)
        for side,s in old['sides'].items():
            origin=(np.asarray(s['cut_plane']['origin'])+.02*np.asarray(sides[side]['normal'])).tolist()
            s['cut_plane']['origin']=origin
            proposal['sides'][side]['cut_plane'].update(parent_origin=origin,parent_axial_offset=-.02,held_original_end_station=.01)
        _dump(root/'parent-fit.json',old)
        proposal['parent_proposal']=dict(path='parent-fit.json',sha256=m._hash(root/'parent-fit.json'))
    _dump(root/'fit.json',proposal)
    hp=dict(schema='af-relay-hand-parameters/1',product_id='relay',lineage_id='relay-v1',coordinate_frame='BODY_TARGET_NATIVE_GLTF_Y_UP',fit_proposal=dict(path='fit.json',sha256=m._hash(root/'fit.json')),sides=sides,hidden_cap=m.CAP,compact_unused=True)
    if getattr(request,'param',None) in ('end_plane','stored_topology'):
        hp['schema']='af-relay-hand-parameters/2'
        for s in sides.values():s['transition_subdivision']=dict(mode='SOURCE_END_PLANE',baseline_length=.006,end_station=.01)
    if getattr(request,'param',None)=='stored_topology':hp['topology_coordinates']='STORED_FLOAT32'
    if getattr(request,'param',None)=='relocated':
        hp['schema']='af-relay-hand-parameters/3';hp['topology_coordinates']='STORED_FLOAT32'
        for s in sides.values():s['transition_subdivision']=dict(mode='SOURCE_END_PLANE_RELOCATED',baseline_length=.006,end_station=.03)
    repair=dict(schema='af-remesh-local-repair/1',use_scope='DIAGNOSTIC_ONLY',source_sha256=b['source_hand']['sha256'],remesh_sha256=b['target_hand']['sha256'],patches=['host-only decoded-array fixture'])
    for role,value in [('hand_parameters',hp),('donor_repair_plan',repair)]:
        path=root/(role+'.json');_dump(path,value);b[role]=dict(path=path.name,sha256=m._hash(path))
    donor['materials']=np.full(len(donor['faces']),5,np.int64);donor['materials'][0]=6
    monkeypatch.setattr(H,'prepare_donor',lambda *args:(copy.deepcopy(donor),dict(status='SYNTHETIC_REPAIR_BOUNDARY',acceptance_gate=False,source_sha256=b['source_hand']['sha256'],remesh_sha256=b['target_hand']['sha256'])))
    target_hand=dict(image_hashes=['c'*64,'d'*64],material_roles={'base_color':'c'*64,'metallic_roughness':'d'*64})
    raw_hand=dict(image_hashes=['e'*64,'f'*64,'a1'*32],material_roles={'base_color':'e'*64,'metallic_roughness':'f'*64,'normal':'a1'*32})
    monkeypatch.setattr(F.normal_stage,'load_target',lambda path,*args:target_hand if Path(path).name=='target_hand.glb' else target)
    monkeypatch.setattr(F.importer,'load_source',lambda *args:raw_hand)
    result=m.reconstruct(b,root);out=root/'builds/_work/hand';out.mkdir()
    (out/'hand.blend').write_bytes(b'HOST UNIT PLACEHOLDER NOT A BLENDER ARTIFACT')
    job=dict(product='relay',operation_id='host-hand',action='hand-prepare',lineage_id='relay-v1',derivation=m.DERIVATION,construction_source=b,acceptance=m.SETTINGS,staging=str(out))
    _dump(root/'hand-job.json',job);launch=dict(path=str(root/'hand-job.json'),sha256=m._hash(root/'hand-job.json'))
    before=copy.deepcopy(result['parent_report']['scene']['after']);arr=m.evidence(result)['compiled_arrays']
    for name in m.OBJECTS:before[name].update(copy.deepcopy(arr[name]))
    def material(roles):
        mat=fm._material()
        for node in mat['nodes']:
            if node['name']=='Base':node['image']['sha256']=roles['base_color']
            elif node['name']=='MR':node['image']['sha256']=roles['metallic_roughness']
        mat['images']=[copy.deepcopy(n['image']) for n in mat['nodes'] if 'image'in n]
        if 'normal'in roles:
            im=dict(sha256=roles['normal'],colorspace='Non-Color',size=[2,2]);mat['images'].append(im)
            mat['nodes'] += [dict(name='Ntex',type='TEX_IMAGE',inputs={},image=im,interpolation='Linear',extension='REPEAT'),dict(name='Normal',type='NORMAL_MAP',inputs={'Strength':1},space='TANGENT',uv_map='UVMap')]
            mat['links'] += [['Ntex','Color','Normal','Color'],['Normal','Normal','Shader','Normal']]
        return mat
    tm=material(target_hand['material_roles']);rm=material(raw_hand['material_roles'])
    cap=dict(images=[],nodes=[dict(name='Shader',type='BSDF_PRINCIPLED',inputs={'Base Color':m.CAP['base_color'],'Metallic':0,'Roughness':1,'Alpha':1}),dict(name='Output',type='OUTPUT_MATERIAL')],links=[['Shader','BSDF','Output','Surface']])
    before['Relay_Body']['materials'] += [tm,rm,cap]
    settings=_settings(list(arr['Relay_Body']['shape_keys']))
    scene=dict(input=copy.deepcopy(result['parent_report']['scene']['after']),before=before,after=copy.deepcopy(before),saved_reloaded_exact=True,imported_target_hand_material=[tm],imported_source_hand_material=[rm],float_vector_point_normal_max_component_error={k:0. for k in m.OBJECTS},key_settings={k:copy.deepcopy(settings) for k in ('input','before','after')})
    candidate=dict(path='hand.blend',sha256=m._hash(out/'hand.blend'))
    proof=dict(schema='af-functional-hand-proof/1',candidate=candidate,construction_source=b,acceptance_gate=False,runtime_ready=False,**m.evidence(result))
    report=dict(schema='af-functional-hand-report/1',status=m.STATUS,acceptance_gate=False,runtime_ready=False,construction_source=b,candidate=candidate,launcher_binding=launch,construction=result['construction'],repair=result['repair'],sides=result['sides'],patches=result['patches'],scene=scene,features=m.FEATURES)
    _dump(out/'report.json',report);_dump(out/'proof.json',proof)
    receipt=dict(schema='af-functional-hand-receipt/1',derivation=m.DERIVATION,operation_id=job['operation_id'],action=job['action'],lineage_id=job['lineage_id'],construction_source=b,acceptance=m.SETTINGS,output_objects=m.OBJECTS,status=m.STATUS,acceptance_gate=False,runtime_ready=False,job=launch,candidate=candidate,report=dict(path='report.json',sha256=m._hash(out/'report.json')),proof=dict(path='proof.json',sha256=m._hash(out/'proof.json')))
    return dict(m=m,root=root,out=out,job={**job,'repo_root':str(root)},receipt=receipt,report=report,proof=proof,result=result)


def _check(p):return p['m'].postflight(p['job'],p['receipt'],p['out'],None)


@pytest.mark.parametrize('packet',['relocated'],indirect=True)
@pytest.mark.parametrize('damage',[None,'legacy_schema','missing_side','extra_field','nonfinite'])
def test_local_wrist_retopology_requires_explicit_schema_and_bilateral_binding(packet,damage):
    from factory.avatar.project import ProjectError
    p=packet;params=json.loads((p['root']/'hand_parameters.json').read_text())
    params['schema']='af-relay-hand-parameters/4'
    for side in params['sides'].values():
        side['local_retopology']=dict(mode='SOURCE_CHART_DISK_OVERLAY',apex_rows=[2],
            apex_source_positions=[[.1,.2,.3]],source_surface_array_sha256='a'*64)
    if damage=='legacy_schema':params['schema']='af-relay-hand-parameters/3'
    if damage=='missing_side':params['sides']['Right'].pop('local_retopology')
    if damage=='extra_field':params['sides']['Left']['local_retopology']['skip_check']=True
    if damage=='nonfinite':params['sides']['Left']['local_retopology']['apex_source_positions'][0][0]=float('nan')
    if damage:
        with pytest.raises(ProjectError):p['m'].validate_parameters(params,p['job']['construction_source'],p['root'])
    else:p['m'].validate_parameters(params,p['job']['construction_source'],p['root'])


def _reseal(p):
    for k in ('report','proof'):_dump(p['out']/(k+'.json'),p[k]);p['receipt'][k]['sha256']=p['m']._hash(p['out']/(k+'.json'))


def test_actual_synthetic_compiler_arrays_pass_finite_hand_postflight(packet):assert _check(packet)==[]


@pytest.mark.parametrize('route',['public','same_process'])
@pytest.mark.parametrize('bad',['source','parameters','fit','cut_map','face_receipt','parent_job','candidate','proof_hash','extra_file','escaped_candidate','empty_scene','after','positions','uv','faces','point_normal','shape','shape_value','shape_order','shape_driver','shape_mask','eye','face_material','donor_material','normal_route','normal_space','cap','construction','compaction','runtime'])
def test_resealed_tampering_cannot_pass_hand_postflight(packet,bad,route):
    p=packet;m=p['m'];r=p['report'];s=r['scene'];body=s['before']['Relay_Body'];root=p['root']
    check=m.postflight if route=='public' else m._prepare_in_process_postflight(p['job'],root/'hand-job.json',p['result'],root,p['receipt']['job'])
    if bad in ('source','parameters','fit','cut_map','face_receipt','parent_job'):
        name={'source':'source_hand.glb','parameters':'hand_parameters.json','fit':'fit.json','cut_map':'Left-cut.json','face_receipt':'builds/_work/face/receipt.json','parent_job':'job.json'}[bad];(root/name).write_bytes(b'changed')
    elif bad=='candidate':(p['out']/'hand.blend').write_bytes(b'changed')
    elif bad=='proof_hash':p['receipt']['proof']['sha256']='0'*64
    elif bad=='extra_file':(p['out']/'other.blend').write_bytes(b'unexpected')
    elif bad=='escaped_candidate':p['receipt']['candidate']['path']='../../../../target.glb'
    elif bad=='empty_scene':s['before']={}
    elif bad=='after':s['after']['Relay_Body']['positions']='0'*64
    elif bad in ('positions','uv','faces'):body[bad]='0'*64
    elif bad=='point_normal':body['point_normal_storage']['sha256']='0'*64
    elif bad=='shape':body['shape_keys']['Blink']['sha256']='0'*64
    elif bad=='shape_value':body['shape_keys']['Blink']['value']=1
    elif bad in ('shape_order','shape_driver','shape_mask'):
        settings=s['key_settings']['input']
        if bad=='shape_order':settings['blocks'][1:3]=settings['blocks'][1:3][::-1]
        elif bad=='shape_driver':settings['animation']['drivers']=1
        else:settings['blocks'][1]['vertex_group']='latent-mask'
        s['key_settings']['before']=copy.deepcopy(settings);s['key_settings']['after']=copy.deepcopy(settings)
    elif bad=='eye':s['before']['Relay_LeftEye']['positions']='0'*64
    elif bad=='face_material':body['materials'][0]['links']=[]
    elif bad=='donor_material':body['materials'][5]['links']=[]
    elif bad in ('normal_route','normal_space'):
        raw=s['imported_source_hand_material'][0]
        if bad=='normal_route':raw['links'][-2][1]='Alpha'
        else:raw['nodes'][-1]['space']='OBJECT'
        body['materials'][6]=copy.deepcopy(raw)
    elif bad=='cap':body['materials'][7]['nodes'][0]['inputs']['Base Color']=[1,0,1,1]
    elif bad=='construction':r['construction']['triangles']+=1
    elif bad=='compaction':p['proof']['compaction']['new_to_old'][0]+=1
    elif bad=='runtime':r['features']={**r['features'],'vrchat_runtime':'VERIFIED'}
    if bad not in ('after','empty_scene'):s['after']=copy.deepcopy(s['before'])
    if bad!='proof_hash':_reseal(p)
    assert check(p['job'],p['receipt'],p['out'],None),bad


def test_private_seal_reuses_expectations_but_public_always_reconstructs(packet,monkeypatch):
    p=packet;m=p['m'];check=m._prepare_in_process_postflight(p['job'],p['root']/'hand-job.json',p['result'],p['root'],p['receipt']['job'])
    calls=[];original=m.reconstruct
    def rebuild(*args):calls.append(True);return original(*args)
    monkeypatch.setattr(m,'reconstruct',rebuild)
    assert check(p['job'],p['receipt'],p['out'],None)==[]
    assert calls==[]
    assert _check(p)==[] and calls==[True]


def test_private_seal_preserves_verified_launcher_metadata(packet):
    p=packet;m=p['m'];launch=p['receipt']['job']
    launch['source_kind']='TWO_SOURCE_DIAGNOSTIC_JOB'
    p['report']['launcher_binding']=copy.deepcopy(launch);_reseal(p)
    check=m._prepare_in_process_postflight(p['job'],p['root']/'hand-job.json',p['result'],p['root'],launch)
    assert check(p['job'],p['receipt'],p['out'],None)==[]
    launch['source_kind']='forged after sealing'
    p['report']['launcher_binding']=copy.deepcopy(launch);_reseal(p)
    assert check(p['job'],p['receipt'],p['out'],None)


def test_public_postflight_ignores_job_declared_cached_expectations(packet,monkeypatch):
    p=packet;m=p['m'];job=p['job'];job['cached_expectations']={'status':'PASS'}
    path=p['root']/'hand-job.json';_dump(path,{k:v for k,v in job.items() if k!='repo_root'})
    p['receipt']['job']['sha256']=m._hash(path)
    p['report']['launcher_binding']=copy.deepcopy(p['receipt']['job']);_reseal(p)
    calls=[];original=m.reconstruct
    def rebuild(*args):calls.append(True);return original(*args)
    monkeypatch.setattr(m,'reconstruct',rebuild)
    assert _check(p)==[] and calls==[True]


@pytest.mark.parametrize('mutate_result',[False,True])
def test_stage_seals_before_blender_and_reconstructs_only_once(packet,monkeypatch,mutate_result):
    """Host orchestration only; fake bpy boundary never proves a saved model."""
    from blender_scripts.authoring import relay_hand_integrate as H
    from factory.supervisor import lease,attest
    from tools import lb_qa
    p=packet;m=p['m'];root=p['root'];out=root/'builds/_work/stage-control'
    job={k:copy.deepcopy(v) for k,v in p['job'].items() if k!='repo_root'}
    job.update(staging=str(out),receipt=str(out/'receipt.json'))
    job_path=root/'stage-job.json';_dump(job_path,job)
    monkeypatch.setenv(attest.SOURCE_ENV,str(job_path))
    monkeypatch.setattr(lease,'assert_inherited_transaction',lambda stage:None)
    monkeypatch.setattr(lb_qa,'require_product_authority',lambda *args,**kwargs:object())
    calls=[];original=m.reconstruct
    def rebuild(*args):calls.append('reconstruct');return original(*args)
    monkeypatch.setattr(m,'reconstruct',rebuild)
    def bpy_boundary(actual_job,paths,result):
        calls.append('run_blender');assert calls==['reconstruct','run_blender']
        paths['candidate'].write_bytes(b'HOST UNIT PLACEHOLDER NOT BLENDER EVIDENCE')
        scene=copy.deepcopy(p['report']['scene'])
        if mutate_result:
            result['body']['positions'][0,0]+=.1
            for name,want in m.evidence(result)['compiled_arrays'].items():scene['before'][name].update(want)
            scene['after']=copy.deepcopy(scene['before'])
        return scene
    monkeypatch.setattr(H,'run_blender',bpy_boundary)
    if mutate_result:
        with pytest.raises(H.Refused,match='postflight refused'):H.run(job,job_path,repo_root=root)
        assert not (out/'receipt.json').exists()
    else:
        receipt=H.run(job,job_path,repo_root=root)
        assert receipt['job']['source_kind']=='TWO_SOURCE_DIAGNOSTIC_JOB'
        assert calls==['reconstruct','run_blender']
        assert m.postflight({**job,'repo_root':str(root)},receipt,out,None)==[]
        assert calls==['reconstruct','run_blender','reconstruct']


def test_result_mutation_cannot_reseal_the_pre_blender_expectation(packet):
    p=packet;m=p['m'];check=m._prepare_in_process_postflight(p['job'],p['root']/'hand-job.json',p['result'],p['root'],p['receipt']['job'])
    p['result']['body']['positions'][0,0]+=.1
    forged=m.evidence(p['result']);p['proof'].update(forged)
    for name,want in forged['compiled_arrays'].items():
        p['report']['scene']['before'][name].update(copy.deepcopy(want))
    p['report']['scene']['after']=copy.deepcopy(p['report']['scene']['before']);_reseal(p)
    assert check(p['job'],p['receipt'],p['out'],None)


@pytest.mark.parametrize('packet',['relocated'],indirect=True)
@pytest.mark.parametrize('name',['parent-fit.json','registration.json','guides.json','mouth.json','hand-job.json'])
def test_private_seal_rehashes_nested_source_and_job_inputs(packet,name):
    p=packet;m=p['m'];check=m._prepare_in_process_postflight(p['job'],p['root']/'hand-job.json',p['result'],p['root'],p['receipt']['job'])
    (p['root']/name).write_bytes(b'changed after source reconstruction')
    assert check(p['job'],p['receipt'],p['out'],None)


@pytest.mark.parametrize('field',['operation_id','lineage_id','construction_source'])
def test_private_seal_is_bound_to_the_original_operation(packet,field):
    p=packet;m=p['m'];check=m._prepare_in_process_postflight(p['job'],p['root']/'hand-job.json',p['result'],p['root'],p['receipt']['job'])
    changed=copy.deepcopy(p['job']);changed[field]='foreign'
    assert check(changed,p['receipt'],p['out'],None)

@pytest.mark.parametrize('field',['matrix','reflection','cut_ids','plane','band','asset','parent_face','repair'])
def test_resealed_authoring_inputs_still_require_source_proposal(packet,field):
    p=packet;m=p['m'];root=p['root'];b=p['job']['construction_source'];hp=json.loads((root/'hand_parameters.json').read_text())
    if field=='matrix':hp['sides']['Left']['matrix'][0][3]+=.1
    elif field=='reflection':hp['sides']['Right']['reflection']=False
    elif field=='cut_ids':hp['sides']['Left']['body_original_face_ids'].pop()
    elif field=='plane':hp['sides']['Left']['origin'][0]+=.1
    elif field=='band':hp['sides']['Left']['donor_station_offset']=1.
    elif field=='asset':
        proposal=json.loads((root/'fit.json').read_text());proposal['assets']['hand_target']['sha256']='0'*64
        _dump(root/'fit.json',proposal);hp['fit_proposal']['sha256']=m._hash(root/'fit.json')
    elif field=='parent_face':b['face_scene']['sha256']='0'*64
    elif field=='repair':
        plan=json.loads((root/'donor_repair_plan.json').read_text());plan['source_sha256']='0'*64
        _dump(root/'donor_repair_plan.json',plan);b['donor_repair_plan']['sha256']=m._hash(root/'donor_repair_plan.json')
    _dump(root/'hand_parameters.json',hp);b['hand_parameters']['sha256']=m._hash(root/'hand_parameters.json')
    from factory.avatar.project import ProjectError
    with pytest.raises((ProjectError,RuntimeError)):m.reconstruct(b,root)


def test_report_numbers_preserve_bound_semantic_matrix_exactly():
    matrix=[[.004675461939553163,.0688136309567325,-.1829818885698431,.4742836238879567]]
    result=module().measurements({'Left':{'donor_mapping':{'matrix_donor_target_to_body_target':matrix}}})
    assert result['Left']['donor_mapping']['matrix_donor_target_to_body_target']==matrix


def test_report_split_fraction_rounding_boundary_is_not_geometry_failure(packet):
    # Actual Blender/host split fractions previously straddled 12-place rounding.
    p=packet
    row=p['report']['sides']['Left']['source_band']['donor_boundary_splits'][0]
    row['t']+=5e-13
    _reseal(p)
    assert _check(p)==[]


@pytest.mark.parametrize('kind',['matrix','split_id','fraction_too_far','fraction_nonfinite','unknown_field'])
def test_report_precision_is_limited_to_derived_measurements(packet,kind):
    p=packet;s=p['report']['sides']['Left']
    if kind=='matrix':s['donor_mapping']['matrix_donor_target_to_body_target'][0][0]+=5e-13
    elif kind=='split_id':s['source_band']['donor_boundary_splits'][0]['vertex']+=1
    elif kind=='fraction_too_far':s['source_band']['donor_boundary_splits'][0]['t']+=2e-12
    elif kind=='fraction_nonfinite':s['source_band']['donor_boundary_splits'][0]['t']=float('nan')
    else:s['unknown_measurement']=0.0
    if kind=='fraction_nonfinite':
        (p['out']/'report.json').write_text(json.dumps(p['report']),encoding='utf-8')
        p['receipt']['report']['sha256']=p['m']._hash(p['out']/'report.json')
    else:_reseal(p)
    assert _check(p)

@pytest.mark.parametrize('schema,option,valid',[
    ('af-relay-hand-parameters/1',False,True),
    ('af-relay-hand-parameters/1',True,False),
    ('af-relay-hand-parameters/2',True,True),
    ('af-relay-hand-parameters/2',False,False),
])
def test_end_plane_parameter_schema_is_explicit_and_not_silently_ignored(packet,schema,option,valid):
    from factory.avatar.project import ProjectError
    p=packet;m=p['m'];params=copy.deepcopy(p['result']['parameters']);params['schema']=schema
    if option:
        for s in params['sides'].values():s['transition_subdivision']=dict(mode='SOURCE_END_PLANE',baseline_length=.006,end_station=.01)
    if valid:m.validate_parameters(params,p['job']['construction_source'],p['root'])
    else:
        with pytest.raises(ProjectError):m.validate_parameters(params,p['job']['construction_source'],p['root'])


@pytest.mark.parametrize('packet',['end_plane'],indirect=True)
@pytest.mark.parametrize('damage',[None,'fraction_roundoff','new_id','source_id','residual','fraction_large','unknown'])
def test_end_plane_reconstruction_rejects_resealed_provenance_forgery(packet,damage):
    p=packet;row=p['report']['sides']['Left']['station_subdivision']
    if damage=='fraction_roundoff':row['new_vertices'][0]['t']+=5e-13
    elif damage=='new_id':row['new_vertices'][0]['vertex']+=1
    elif damage=='source_id':row['split_source_face_ids'][0]+=1
    elif damage=='residual':row['orientation']['opposed_source_face_ids']=[999999]
    elif damage=='fraction_large':row['new_vertices'][0]['t']+=2e-12
    elif damage=='unknown':row['allow_defects']=True
    _reseal(p)
    errors=_check(p)
    assert bool(errors)==(damage not in (None,'fraction_roundoff')),errors


def test_hand_blink_contract_rebinds_actual_compacted_added_rows():
    from factory.dcc import relay_blink_frames as B
    from blender_scripts.authoring import relay_face_prepare as F
    m=module();p=np.array([[0.,0,0],[1,0,0],[0,1,0]])
    src={'positions':p,'shapes':{n:np.tile([0,0,w/1000],(3,1)) for w,n in B.FRAMES}}
    dst={'positions':np.r_[p[[2,0,1]],[[2,2,2]]],
         'shapes':{n:np.r_[d[[2,0,1]],[[0,0,0]]] for n,d in src['shapes'].items()}}
    c=B.bind({n:F.importer.convert_positions(p+d) for n,d in src['shapes'].items()})
    parent={'construction':{'blink_frame_contract':c}};pin={'path':'face-report.json','sha256':'a'*64}
    fields=m.blink_frame_fields(parent,pin,src,dst)
    expected=B.bind({n:F.importer.convert_positions(dst['positions']+d) for n,d in dst['shapes'].items()})
    assert fields['blink_frame_contract']==expected and expected!=c
    assert fields['blink_frame_source']['report']==pin
    with pytest.raises(RuntimeError):m.blink_frame_fields({'construction':{}},pin,src,dst)
    parent['construction']['blink_frame_contract']['frames'][0]['coordinate_sha256']='0'*64
    with pytest.raises(RuntimeError):m.blink_frame_fields(parent,pin,src,dst)


def test_hand_report_cannot_add_an_unbound_blink_contract(packet):
    p=packet;p['report']['blink_frame_contract']={'claim':'invented'};_reseal(p)
    assert _check(p)


@pytest.mark.parametrize('packet',['stored_topology'],indirect=True)
@pytest.mark.parametrize('damage',[None,'encoding','count'])
def test_stored_topology_reconstruction_requires_bound_encoding_and_exact_counts(packet,damage):
    p=packet
    assert p['report']['construction']['topology_coordinate_encoding']=='STORED_FLOAT32'
    if damage=='encoding':p['report']['construction']['topology_coordinate_encoding']='AUTHORING_FLOAT64'
    elif damage=='count':p['report']['construction']['topology_after']['boundary_edges']+=1
    _reseal(p)
    assert bool(_check(p))==(damage is not None)


@pytest.mark.parametrize('encoding',['AUTHORING_FLOAT64','EPSILON_WELD',None,True])
def test_explicit_topology_option_refuses_other_semantics(packet,encoding):
    from factory.avatar.project import ProjectError
    p=packet;params=copy.deepcopy(p['result']['parameters']);params['topology_coordinates']=encoding
    with pytest.raises(ProjectError,match='topology coordinates'):
        p['m'].validate_parameters(params,p['job']['construction_source'],p['root'])


@pytest.mark.parametrize('packet',['relocated'],indirect=True)
@pytest.mark.parametrize('damage',[None,'schema','encoding','mode','origin','length','report'])
def test_relocated_join_requires_new_bound_proposal_and_explicit_schema(packet,damage):
    from factory.avatar.project import ProjectError
    p=packet;m=p['m'];params=copy.deepcopy(p['result']['parameters']);binding=p['job']['construction_source']
    if damage=='schema':params['schema']='af-relay-hand-parameters/2'
    elif damage=='encoding':params.pop('topology_coordinates')
    elif damage=='mode':params['sides']['Left']['transition_subdivision']['mode']='SOURCE_END_PLANE'
    elif damage=='origin':params['sides']['Left']['origin'][2]+=.005
    elif damage=='length':
        params['sides']['Left']['donor_station_offset']=.06
        params['sides']['Left']['transition_subdivision']['end_station']=.06
    if damage not in (None,'report'):
        with pytest.raises(ProjectError):m.validate_parameters(params,binding,p['root'])
    else:
        if damage=='report':p['report']['sides']['Left']['station_subdivision']['parameter_mode']='SOURCE_END_PLANE'
        _reseal(p)
        assert bool(_check(p))==(damage is not None)


@pytest.mark.parametrize('packet',['relocated'],indirect=True)
@pytest.mark.parametrize('damage',['shorter','longer','parent_origin','parent_offset','parent_hash','parent_matrix','parent_normal','held_station','nonfinite_offset'])
def test_relocated_join_binds_original_distal_plane(packet,damage):
    from factory.avatar.project import ProjectError
    p=packet;m=p['m'];params=copy.deepcopy(p['result']['parameters']);root=p['root']
    proposal=json.loads((root/'fit.json').read_text());side=params['sides']['Left']
    if damage in ('shorter','longer'):
        value=.011 if damage=='shorter' else .05
        side['donor_station_offset']=value;side['transition_subdivision']['end_station']=value
    elif damage=='parent_origin':proposal['sides']['Left']['cut_plane']['parent_origin'][0]+=.01
    elif damage=='parent_offset':proposal['sides']['Left']['cut_plane']['parent_axial_offset']=-.01
    elif damage=='held_station':proposal['sides']['Left']['cut_plane']['held_original_end_station']=.03
    elif damage=='nonfinite_offset':proposal['sides']['Left']['cut_plane']['parent_axial_offset']=None
    else:
        parent=json.loads((root/'parent-fit.json').read_text())
        if damage=='parent_matrix':parent['sides']['Left']['chosen_proposal']['matrix_donor_target_to_body_target'][0][3]+=.01
        elif damage=='parent_normal':parent['sides']['Left']['cut_plane']['normal_toward_fingers']=[1,0,0]
        else:parent['changed']='invalidates pin'
        _dump(root/'parent-fit.json',parent)
        if damage!='parent_hash':proposal['parent_proposal']['sha256']=m._hash(root/'parent-fit.json')
    _dump(root/'fit.json',proposal);params['fit_proposal']['sha256']=m._hash(root/'fit.json')
    with pytest.raises(ProjectError):m.validate_parameters(params,p['job']['construction_source'],root)
