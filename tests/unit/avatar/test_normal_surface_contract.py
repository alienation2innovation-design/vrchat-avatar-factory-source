import copy
import hashlib
import json
import pytest
from factory.avatar import project as P
from factory.qa import sourcegate as G

D = 'NORMAL_SURFACE_DIAGNOSTIC'
OBJ = 'node-0.mesh-0.primitive-0'

def fixture(tmp_path):
    sources=[]
    for name in ('master','remesh'):
        path=tmp_path/(name+'.glb'); path.write_bytes(name.encode())
        sources.append(dict(id=name,kind='3d',path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),authority='fixture source',objects={OBJ:{}}))
    selection=dict(node=0,mesh=0,primitive=0,material=0,texcoord=0,blender_uv='UVMap')
    parameters=dict(source_selection={**selection,'normal_image_sha256':'a'*64},target_selection=selection,target_to_source_gltf=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],resolution=64,cage_extrusion=.001,max_ray_distance=.003,margin=0)
    writer=dict(status='SCHEDULABLE',region='normal-map',derivation=D,source_ids=['master','remesh'],normal_surface={'source_id':'master','target_id':'remesh','objects':[OBJ]},acceptance={'diagnostic_only':True,'normal_surface':parameters})
    return dict(schema=P.SCHEMA,product_id='relay',aliases=[],lineage_id='relay-v1',sources=sources,writers={'normal-bake':writer})

def test_bound_diagnostic_keeps_both_inputs_and_parameters(tmp_path):
    doc=fixture(tmp_path); P.validate(doc)
    work=P.work_request(doc,'normal-bake',repo_root=tmp_path)
    assert work['construction_source']['target']['id']=='remesh'
    altered=copy.deepcopy(work); altered['construction_source']['target']['sha256']='f'*64
    assert P.work_digest(work)!=P.work_digest(altered)
    assert P.first_difference(P.canonical_work(work),P.canonical_work(altered))=='construction_source'

@pytest.mark.parametrize('role',[0,1])
def test_replaced_inputs_refuse(tmp_path,role):
    doc=fixture(tmp_path); __import__('pathlib').Path(doc['sources'][role]['path']).write_bytes(b'changed')
    with pytest.raises(P.ProjectError): P.work_request(doc,'normal-bake',repo_root=tmp_path)

@pytest.mark.parametrize('change',['same','hidden','2d','reflection','nan','padding','unknown','read_only'])
def test_unsupported_work_refuses(tmp_path,change):
    doc=fixture(tmp_path); w=doc['writers']['normal-bake']; p=w['acceptance']['normal_surface']
    if change=='same': w['normal_surface']['target_id']='master'
    elif change=='hidden': w['appearance_source_ids']=['master']
    elif change=='2d': doc['sources'][0]['kind']='2d'
    elif change=='reflection': p['target_to_source_gltf'][0][0]=-1
    elif change=='nan': p['max_ray_distance']=float('nan')
    elif change=='padding': p['margin']=8
    elif change=='unknown': p['fill_misses']=True
    elif change=='read_only': w['status']='READ_ONLY'
    with pytest.raises(P.ProjectError): P.work_request(doc,'normal-bake',repo_root=tmp_path)

def test_old_derivation_cannot_hide_pair():
    with pytest.raises(P.ProjectError):
        P.canonical_work({'derivation':'READ_ONLY','construction_source':{'source':{},'target':{}}})

def results(tmp_path):
    import base64,zlib
    import numpy as np
    from PIL import Image
    from pathlib import Path
    doc=fixture(tmp_path); work=P.work_request(doc,'normal-bake',repo_root=tmp_path)
    staging=tmp_path/'out'; staging.mkdir()
    job={**work,'avatar_id':'relay','lineage_id':'relay-v1','operation_id':'normal-test','repo_root':str(tmp_path)}
    job_path=tmp_path/'job.json'; job_path.write_text(json.dumps(job))
    def pin(path):return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    def save(name,obj):
        p=staging/name;p.write_text(json.dumps(obj));return dict(path=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    def mask(value):return dict(shape=[64,64],encoding='zlib-base64-packbits-big-row-major',data=base64.b64encode(zlib.compress(np.packbits(np.full(4096,value,dtype=bool)).tobytes())).decode())
    status='DIAGNOSTIC_COVERAGE_OBSERVED'
    c=dict(schema='af-normal-surface-coverage/1',acceptance_gate=False,correct_surface_correspondence='UNVERIFIED',padding='NONE',status=status,shape=[64,64],atlas_texels=4096,covered_interior_texels=4096,confirmed_hit_texels=4096,miss_texels=0,ambiguous_hit_texels=0,invalid_normal_on_hit_texels=0,partial_footprint_texels=0,confirmed_hit_fraction_of_interior=1.0,masks={k:mask(k in ('interior','hit')) for k in ('interior','hit','miss','ambiguous','invalid_normal_on_hit','partial_footprint')})
    Image.new('RGB',(64,64),(128,128,255)).save(staging/'normal.png'); normal=pin(staging/'normal.png');normal['path']='normal.png'
    cp=save('coverage.json',c)
    from blender_scripts.qa.relay_normal_roundtrip import ARRAYS
    snap=dict(counts=dict(vertices=3,loops=3,polygons=1,uv_layers=1),arrays_sha256={k:'a'*64 for k in ARRAYS},uv_sha256={'UVMap':'b'*64},uv_active='UVMap',uv_render=['UVMap'],custom_normal=dict(name='custom_normal',type='FLOAT_VECTOR',domain='POINT',length=3),has_custom_normals=True)
    preserved=dict(before=snap,after=copy.deepcopy(snap),array_equality={k:True for k in ARRAYS},uv_preserved=True,geometry_preserved=True,normal_vectors_preserved=True,normal_storage_preserved=True,normal_delta=dict(comparable=True,max_vector_error=0.0,p99_vector_error=0.0,changed_corners=0,corners_over_2e4=0),exactly_preserved=True)
    report=dict(schema='af-normal-surface-report/1',acceptance_gate=False,construction_source=work['construction_source'],settings=work['acceptance']['normal_surface'],scene_saved=False,candidate=None,original_materials_unchanged=True,geometry_uv_corner_normal_preservation={k:copy.deepcopy(preserved) for k in ('NS_source','NS_target')},launcher_binding=pin(job_path),normal={**normal,'png_header':dict(width=64,height=64,bit_depth=8,color_type=2)},coverage=cp,status=status,source_postflight_sha256=doc['sources'][0]['sha256'],target_postflight_sha256=doc['sources'][1]['sha256'])
    rp=save('report.json',report)
    receipt=dict(schema='af-normal-surface-receipt/1',operation_id=job['operation_id'],action=job['action'],lineage_id=job['lineage_id'],derivation=D,construction_source=work['construction_source'],acceptance=work['acceptance'],acceptance_gate=False,candidate=None,scene_saved=False,outputs=dict(normal=normal,coverage=cp,report=rp),job=pin(job_path),status=status)
    save('receipt.json',receipt)
    return job,receipt,staging,report,c,save

def test_complete_diagnostic_postflight(tmp_path):
    j,r,s,*_=results(tmp_path)
    assert G.postflight(j,r,s)==[]

@pytest.mark.parametrize('change',['input','normal','job','scene','escape','claim','coverage_count','coverage_mask','missing_preservation','report_binding','stale_operation','extra_output'])
def test_diagnostic_tamper_refuses(tmp_path,change):
    from pathlib import Path
    j,r,s,report,c,save=results(tmp_path)
    if change=='input':Path(j['construction_source']['target']['path']).write_bytes(b'changed')
    elif change=='normal':(s/'normal.png').write_bytes(b'replaced')
    elif change=='job':Path(r['job']['path']).write_text('{}')
    elif change=='scene':(s/'oops.blend').write_bytes(b'scene')
    elif change=='extra_output':(s/'oops.glb').write_bytes(b'model')
    elif change=='escape':r['outputs']['normal']['path']=r['job']['path']
    elif change=='claim':r['acceptance_gate']=True
    elif change=='stale_operation':r['operation_id']='old'
    elif change=='missing_preservation':report['geometry_uv_corner_normal_preservation']={}
    elif change=='report_binding':report['normal']['sha256']='a'*64
    elif change=='coverage_count':c['confirmed_hit_texels']=1
    elif change=='coverage_mask':c['masks']['hit']['data']=c['masks']['miss']['data']
    if change in ('coverage_count','coverage_mask'):
        report['coverage']=r['outputs']['coverage']=save('coverage.json',c)
    if change in ('coverage_count','coverage_mask','missing_preservation','report_binding'):
        r['outputs']['report']=save('report.json',report)
    assert G.postflight(j,r,s)


@pytest.mark.record_not_live
def test_changed_second_input_or_settings_invalidates_live_plan(tmp_path):
    from factory.chronicle import iteration as IT
    from tests.unit.chronicle.conftest import make_authority_repo
    root=make_authority_repo(tmp_path/'repo'); doc=fixture(root)
    path=root/'avatar-projects/relay/PROJECT.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(doc))
    plan=IT.open_iteration(root,'relay',kind='plan',subject='normal test',scope='normal map diagnostic',source_sha256='NONE',actions=['normal-bake'])
    IT.open_iteration(root,'relay',kind='writer',subject='normal diagnostic',parent=plan['iteration_id'])
    job=IT.stamp_work(root,dict(avatar_id='relay',action='normal-bake',lineage_id='relay-v1'))
    IT.require_open(root,'relay',kind='writer',expect=IT.job_expectations(root,job))
    doc['writers']['normal-bake']['acceptance']['normal_surface']['max_ray_distance']=.004
    path.write_text(json.dumps(doc))
    changed=IT.stamp_work(root,dict(avatar_id='relay',action='normal-bake',lineage_id='relay-v1'))
    with pytest.raises(IT.IterationError,match='acceptance'):
        IT.require_open(root,'relay',kind='writer',expect=IT.job_expectations(root,changed))

@pytest.mark.parametrize('change',['empty_preservation','changed_normal_hash','black_png'])
def test_report_booleans_cannot_replace_measured_arrays_or_pixels(tmp_path,change):
    from PIL import Image
    j,r,s,report,c,save=results(tmp_path)
    if change=='empty_preservation': report['geometry_uv_corner_normal_preservation']={k:{'exactly_preserved':True} for k in ('NS_source','NS_target')}
    elif change=='changed_normal_hash':
        report['geometry_uv_corner_normal_preservation']['NS_target']['after']['arrays_sha256']['corner_normals']='0'*64
    elif change=='black_png':
        Image.new('RGB',(64,64),(0,0,0)).save(s/'normal.png')
        report['normal']=r['outputs']['normal']={'path':'normal.png','sha256':hashlib.sha256((s/'normal.png').read_bytes()).hexdigest()}
    r['outputs']['report']=save('report.json',report)
    assert G.postflight(j,r,s)
