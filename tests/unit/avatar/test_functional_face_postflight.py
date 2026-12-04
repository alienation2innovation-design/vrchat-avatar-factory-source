"""Host receipt controls over real compiled arrays; no simulated Blender run.

The GLB decoder alone is injected with synthetic arrays. Guides, parameters,
input/artifact hashes, construction, and postflight are real. ``face.blend`` is
an explicitly labelled opaque placeholder: this test is not Blender evidence.
"""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def _dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def _face_fixture():
    path=Path(__file__).with_name('test_relay_face_prepare.py')
    spec=importlib.util.spec_from_file_location('face_test_fixture',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.face_fixture()


def _material():
    base=dict(sha256='a'*64,colorspace='sRGB',size=[2,2])
    mr=dict(sha256='b'*64,colorspace='Non-Color',size=[2,2])
    nodes=[dict(name='Base',type='TEX_IMAGE',inputs={},image=base,interpolation='Linear',extension='REPEAT'),
           dict(name='MR',type='TEX_IMAGE',inputs={},image=mr,interpolation='Linear',extension='REPEAT'),
           dict(name='Separate',type='SEPARATE_COLOR',mode='RGB',inputs={}),
           dict(name='Shader',type='BSDF_PRINCIPLED',inputs={'Base Color':[1,1,1,1],'Metallic':1.,'Roughness':1.,'Alpha':1.,'Emission Color':[0,0,0,1],'Emission Strength':0.}),
           dict(name='Output',type='OUTPUT_MATERIAL',inputs={})]
    links=[['Base','Color','Shader','Base Color'],['MR','Color','Separate','Color'],
           ['Separate','Blue','Shader','Metallic'],['Separate','Green','Shader','Roughness'],['Shader','BSDF','Output','Surface']]
    return dict(nodes=nodes,images=[base,mr],links=links,backface_culling=False)


@pytest.fixture
def packet(tmp_path,monkeypatch):
    from blender_scripts.authoring import relay_face_prepare as stage
    from factory.qa import functional_face as gate
    target,p=_face_fixture();root=tmp_path
    (root/'raw.glb').write_bytes(b'host fixture raw source placeholder')
    (root/'target.glb').write_bytes(b'host fixture decoded target arrays are injected')
    bindings={k:dict(id=k,path=name,sha256=stage.sha(root/name),objects=['node-0.mesh-0.primitive-0']) for k,name in [('source','raw.glb'),('target','target.glb')]}
    p.update(source={k:bindings['source'][k] for k in ('path','sha256')},target={k:bindings['target'][k] for k in ('path','sha256')})
    target.update(source_sha256=p['target']['sha256'],image_hashes=['a'*64,'b'*64],material_roles={'base_color':'a'*64,'metallic_roughness':'b'*64})
    registration=dict(target_to_source_scale=1.,row_rotation=np.eye(3).tolist(),translation=[0.,0.,0.])
    _dump(root/'registration.json',{'components':[dict(source_sha256=p['source']['sha256'],target_sha256=p['target']['sha256'],registration=registration)]})
    p['registration']=dict(path='registration.json',sha256=stage.sha(root/'registration.json'),**registration)
    def support(fi,bc):
        tri=target['indices'][fi];pt=np.asarray(bc)@target['positions'][tri]
        return dict(target_face=fi,barycentric=bc,target_xyz=pt.tolist(),target_uv=(np.asarray(bc)@target['uv'][tri]).tolist(),query_target_xyz=pt.tolist(),distance=0.)
    guide=dict(source={'sha256':p['source']['sha256']},eyes={})
    for side,e in p['eyes'].items():
        row=support(e['target_face_ids'][0],[1/3]*3);e['source_guide_to_target']=[row]
        guide['eyes'][side]={'anchor_contour':[{'raw_xyz':row['target_xyz']}]}
    segments=p['mouth']['cut_segments']
    rows=[support(segments[0]['face'],segments[0]['bary'][0]),support(segments[-1]['face'],segments[-1]['bary'][-1])]
    p['mouth']['guide_to_target']=rows
    mouth=dict(source_sha256=p['source']['sha256'],paths=[{'segments':[{'endpoint_raw_xyz':[r['target_xyz'] for r in rows]}]}])
    _dump(root/'guides.json',guide);_dump(root/'mouth.json',mouth)
    p['guides']=[dict(path=name,sha256=stage.sha(root/name)) for name in ('guides.json','mouth.json')]
    _dump(root/'parameters.json',p)
    bindings.update(schema='af-relay-face-sources/1',operation='FUNCTIONAL_FACE_PREPARE',parameters=dict(path='parameters.json',sha256=stage.sha(root/'parameters.json')))
    support_report=stage.validate_support(p,target,root);compiled=stage.compile_face(target,p)
    monkeypatch.setattr(stage.normal_stage,'load_target',lambda *args:target)
    out=root/'builds/_work/face';out.mkdir(parents=True)
    job=dict(product='relay',operation_id='host-face',action='face-prepare',lineage_id='relay-host',derivation=gate.DERIVATION,construction_source=bindings,acceptance=copy.deepcopy(gate.SETTINGS),staging=str(out))
    _dump(root/'job.json',job);launch=dict(path=str(root/'job.json'),sha256=stage.sha(root/'job.json'))
    (out/'face.blend').write_bytes(b'HOST UNIT TEST PLACEHOLDER; NOT A BLENDER ARTIFACT')
    material=_material();before={}
    for name,data in [('Relay_Body',compiled['body']),*[(f'Relay_{side.capitalize()}Eye',d) for side,d in compiled['eyes'].items()]]:
        coords=stage.importer.convert_positions(data['positions']);keys={}
        if data.get('shapes'):
            keys['Basis']=dict(sha256=stage.importer.array_hash(coords),value=0,relative='Basis',interpolation='KEY_LINEAR')
        for key,delta in data.get('shapes',{}).items():
            keys[key]=dict(sha256=stage.importer.array_hash(stage.importer.convert_positions(data['positions']+delta)),value=0,relative='Basis',interpolation='KEY_LINEAR')
        before[name]=dict(vertices=len(coords),triangles=len(data['faces']),positions=stage.importer.array_hash(coords),faces=stage.importer.array_hash(np.asarray(data['faces'],dtype='<i8')),uv=stage.importer.array_hash(stage.importer.convert_uv(data['uv'])[data['faces']].reshape(-1,2)),corner_normals=stage.importer.array_hash(stage.point_normal_values(data['normals'])[data['faces']].reshape(-1,3)),point_normal_storage=dict(domain='POINT',type='FLOAT_VECTOR',sha256=stage.importer.array_hash(stage.point_normal_values(data['normals']))),material_indices=data['materials'].tolist(),matrix=np.eye(4).tolist(),materials=[copy.deepcopy(material)]+[dict(nodes=[],images=[],links=[]) for _ in range(4)],shape_keys=keys)
    candidate=dict(path='face.blend',sha256=stage.sha(out/'face.blend'))
    report=dict(schema='af-relay-face-preparation-report/1',status='FUNCTIONAL_FACE_PREPARED_REVIEW_REQUIRED',acceptance_gate=False,construction_source=bindings,parameters_sha256=bindings['parameters']['sha256'],candidate=candidate,support=support_report,construction=compiled['report'],launcher_binding=launch,scene=dict(imported_target_material=[material],saved_reloaded_exact=True,before=before,after=copy.deepcopy(before),float_vector_point_normal_max_component_error={k:0. for k in before}),features=dict(automatic_eye_look='NOT_BOUND',automatic_blink='NOT_BOUND'))
    _dump(out/'report.json',report)
    receipt=dict(schema='af-relay-face-preparation-receipt/1',operation_id=job['operation_id'],action=job['action'],lineage_id=job['lineage_id'],derivation=gate.DERIVATION,construction_source=bindings,acceptance=job['acceptance'],output_objects=gate.OBJECTS,status=report['status'],acceptance_gate=False,runtime_ready=False,job=launch,candidate=candidate,report=dict(path='report.json',sha256=stage.sha(out/'report.json')))
    return dict(root=root,out=out,job={**job,'repo_root':str(root)},receipt=receipt,report=report,stage=stage,gate=gate)


def _check(p):return p['gate'].postflight(p['job'],p['receipt'],p['out'],None)

def _reseal(p):
    _dump(p['out']/'report.json',p['report']);p['receipt']['report']['sha256']=p['stage'].sha(p['out']/'report.json')


def test_recomputed_synthetic_face_receipt_passes_host_postflight(packet):
    assert _check(packet)==[]


@pytest.mark.parametrize('damage',['source_bytes','parameter_bytes','job_bytes','candidate_bytes','outside_artifact','extra_output','empty_before','different_after','construction','positions','faces','uv','point_normal','material_indices','matrix','shape_delta','shape_default','missing_shape','material_graph','material_colorspace','driver_claim','receipt_ready','normal_error'])
def test_resealed_tampered_face_receipt_refuses(packet,damage):
    p=packet;r=p['report'];row=r['scene']['before']['Relay_Body'];root=p['root']
    if damage in ('source_bytes','parameter_bytes','job_bytes'):
        filename={'source_bytes':'raw.glb','parameter_bytes':'parameters.json','job_bytes':'job.json'}[damage];(root/filename).write_bytes(b'changed')
    elif damage=='candidate_bytes':(p['out']/'face.blend').write_bytes(b'changed')
    elif damage=='outside_artifact':p['receipt']['candidate']['path']='../../../../raw.glb'
    elif damage=='extra_output':(p['out']/'foreign.blend').write_bytes(b'unexpected')
    elif damage=='empty_before':r['scene']['before']={}
    elif damage=='different_after':r['scene']['after']['Relay_Body']['positions']='e'*64
    elif damage=='construction':r['construction']['body_triangles']+=1
    elif damage in ('positions','faces','uv'):row[damage]='e'*64
    elif damage=='point_normal':row['point_normal_storage']['sha256']='e'*64
    elif damage=='material_indices':row['material_indices'][0]=4
    elif damage=='matrix':row['matrix'][0][3]=.1
    elif damage=='shape_delta':row['shape_keys']['vrc.v_aa']['sha256']='e'*64
    elif damage=='shape_default':row['shape_keys']['vrc.v_aa']['value']=1.
    elif damage=='missing_shape':row['shape_keys'].pop('Blink')
    elif damage=='material_graph':row['materials'][0]['links']=[]
    elif damage=='material_colorspace':row['materials'][0]['images'][0]['colorspace']='Non-Color'
    elif damage=='driver_claim':r['features']['automatic_blink']='VERIFIED'
    elif damage=='receipt_ready':p['receipt']['runtime_ready']=True
    elif damage=='normal_error':r['scene']['float_vector_point_normal_max_component_error']['Relay_Body']=.01
    if damage not in ('different_after','empty_before'):r['scene']['after']=copy.deepcopy(r['scene']['before'])
    _reseal(p)
    assert _check(p),damage


@pytest.mark.parametrize('damage',['no_baseline','color_route','mr_channel','colorspace','sampling','uv_transform','alpha','normal_link','emission','launcher_binding'])
def test_both_before_after_matching_forged_baseline_still_refuses(packet,damage):
    p=packet;r=p['report'];scene=r['scene'];m=scene['imported_target_material'][0]
    if damage=='no_baseline':scene.pop('imported_target_material')
    elif damage=='color_route':m['links'][0][1]='Alpha'
    elif damage=='mr_channel':m['links'][2][1]='Red'
    elif damage=='colorspace':m['nodes'][0]['image']['colorspace']='Non-Color'
    elif damage=='sampling':m['nodes'][0]['interpolation']='Closest'
    elif damage=='uv_transform':m['links'].append(['Separate','Red','Base','Vector'])
    elif damage=='alpha':m['nodes'][3]['inputs']['Alpha']=.5
    elif damage=='normal_link':m['links'].append(['Base','Color','Shader','Normal'])
    elif damage=='emission':
        m['nodes'][3]['inputs']['Emission Color']=[1.,1.,1.,1.];m['nodes'][3]['inputs']['Emission Strength']=1.
    elif damage=='launcher_binding':r['launcher_binding']={'path':'wrong','sha256':'e'*64}
    for row in scene['before'].values():row['materials'][0]=copy.deepcopy(m)
    scene['after']=copy.deepcopy(scene['before']);_reseal(p)
    assert _check(p),damage
