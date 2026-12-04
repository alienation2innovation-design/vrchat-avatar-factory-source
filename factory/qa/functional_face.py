"""Bound functional face preparation. No appearance or runtime acceptance."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import re

DERIVATION='FUNCTIONAL_FACE_PREPARATION'
SCHEMA='af-relay-face-sources/1'
OBJECT='node-0.mesh-0.primitive-0'
OBJECTS=['Relay_Body','Relay_LeftEye','Relay_RightEye']
SETTINGS={'functional_face':dict(diagnostic_only=True,preserve_neutral_exterior=True,normal_error_max=.0002)}

def need(ok,message):
    from factory.avatar.project import ProjectError
    if not ok:raise ProjectError('functional face: '+message)

def pin(p,fields):
    need(isinstance(p,dict) and set(p)==set(fields) and isinstance(p.get('path'),str) and p['path'] and re.fullmatch('[0-9a-f]{64}',str(p.get('sha256',''))),'exact input pin required')

def shape(b):
    need(isinstance(b,dict) and set(b)=={'schema','operation','source','target','parameters'} and b['schema']==SCHEMA and b['operation']=='FUNCTIONAL_FACE_PREPARE','exact face source container required')
    for role in ('source','target'):
        p=b[role];pin(p,('id','path','sha256','objects'))
        need(isinstance(p['id'],str) and p['id'] and p['objects']==[OBJECT],'one explicit source primitive required')
    pin(b['parameters'],('path','sha256'))
    need(all(b['source'][k]!=b['target'][k] for k in ('id','path','sha256')),'distinct original and prepared source required')

def acceptance(a):
    need(a==SETTINGS and isinstance(a,dict) and a['functional_face'].get('diagnostic_only') is True and a['functional_face'].get('preserve_neutral_exterior') is True,'fixed diagnostic and neutral-preservation settings required')

def _resolve(root,path):
    p=Path(path);return (p if p.is_absolute() else Path(root)/p).resolve()

def _hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def work(project,action,w,root,objects):
    from factory.avatar import project as P
    need(project['product_id']=='relay' and w.get('status')=='SCHEDULABLE','Relay schedulable writer required')
    need(objects is None and not any(k in w for k in ('objects','appearance_source_ids','appearance_authority_id','normal_surface','assembly','construction_sources','assembly_inputs')),'mixed input conventions')
    spec=w.get('functional_face');need(isinstance(spec,dict) and set(spec)=={'source_id','target_id','parameters'},'explicit face input roles required')
    need(w.get('source_ids')==[spec['source_id'],spec['target_id']],'source role inventory differs')
    b=dict(schema=SCHEMA,operation='FUNCTIONAL_FACE_PREPARE',parameters=copy.deepcopy(spec['parameters']))
    for role in ('source','target'):
        src=P.source(project,spec[role+'_id']);need(src.get('kind')=='3d' and OBJECT in (src.get('objects') or {}),'known 3D primitive required')
        b[role]={**P.verify_source(root,src),'objects':[OBJECT]}
    shape(b);acceptance(w.get('acceptance'))
    need(_hash(_resolve(root,b['parameters']['path']))==b['parameters']['sha256'],'parameters changed')
    return dict(product='relay',action=action,region=w['region'],derivation=DERIVATION,construction_source=b,acceptance=copy.deepcopy(w['acceptance']),appearance_authority=None)

def validate_original_material(original,target):
    need(isinstance(original,list) and len(original)==1,'single imported material baseline required')
    m=original[0];nodes={n['name']:n for n in m['nodes']};links=m['links']
    need(len(nodes)==len(m['nodes']),'duplicate material nodes')
    def only(kind):
        rows=[n for n in nodes.values() if n['type']==kind]
        need(len(rows)==1,'one '+kind+' required');return rows[0]
    def source(node,socket):
        rows=[x for x in links if x[2:]==[node['name'],socket]]
        need(len(rows)==1 and rows[0][0] in nodes,'missing or ambiguous material route')
        return nodes[rows[0][0]],rows[0][1]
    shader=only('BSDF_PRINCIPLED');output=only('OUTPUT_MATERIAL')
    need(source(output,'Surface')==(shader,'BSDF'),'original surface shader changed')
    base,channel=source(shader,'Base Color');need(channel=='Color','base color channel changed')
    split,metal=source(shader,'Metallic');rough,green=source(shader,'Roughness')
    need(split==rough and split['type']=='SEPARATE_COLOR' and split.get('mode')=='RGB' and metal=='Blue' and green=='Green','metallic roughness routing changed')
    mr,mrchannel=source(split,'Color');need(mrchannel=='Color','MR channel changed')
    for node,role,color in [(base,'base_color','sRGB'),(mr,'metallic_roughness','Non-Color')]:
        need(node['type']=='TEX_IMAGE' and node['image']['sha256']==target['material_roles'][role] and node['image']['colorspace']==color,'source texture role or colorspace changed')
        need(node.get('interpolation')=='Linear' and node.get('extension')=='REPEAT' and not any(x[2:]==[node['name'],'Vector'] for x in links),'texture sampling changed')
    need(shader['inputs'].get('Alpha')==1 and not any(x[2]==shader['name'] and x[3] in ('Alpha','Normal') for x in links),'neutral alpha or absent normal binding changed')
    import math
    emission=shader['inputs'].get('Emission Color',[0,0,0,1]);strength=shader['inputs'].get('Emission Strength',0)
    need(isinstance(emission,(list,tuple)) and len(emission)>=3 and type(strength) in (int,float) and math.isfinite(strength) and all(type(x) in (int,float) and math.isfinite(x) and x*strength==0 for x in emission[:3]) and not any(x[2]==shader['name'] and x[3].startswith('Emission') for x in links),'source nonemissive appearance changed')


def postflight(job,receipt,staging,started):
    from factory.qa import sourcegate as G
    from factory.avatar import project as P
    errors=[]
    try:
        shape(job.get('construction_source'));acceptance(job.get('acceptance'))
        need(isinstance(receipt,dict),'receipt missing')
        for k,v in dict(schema='af-relay-face-preparation-receipt/1',derivation=DERIVATION,operation_id=job.get('operation_id'),action=job.get('action'),lineage_id=job.get('lineage_id'),construction_source=job['construction_source'],acceptance=job['acceptance'],output_objects=OBJECTS,status='FUNCTIONAL_FACE_PREPARED_REVIEW_REQUIRED',acceptance_gate=False,runtime_ready=False).items():
            need(k in receipt and receipt[k]==v,'receipt differs: '+k)
        need(receipt['acceptance_gate'] is False and receipt['runtime_ready'] is False,'receipt cannot confer acceptance')
        need(all(job.get(k) for k in ('action','operation_id','lineage_id')),'operation identity missing')
        paths={}
        for role in ('candidate','report'):
            p,bad=G._artifact(receipt.get(role),staging,'face '+role,started);errors+=bad
            if p:paths[role]=p
        if len(paths)!=2:return errors or ['face artifacts missing']
        need(paths['candidate'].name=='face.blend' and paths['report'].name=='report.json','fixed output names required')
        files={p.relative_to(staging).as_posix() for p in Path(staging).rglob('*') if p.is_file()}
        need(not(files-{'face.blend','report.json','receipt.json'}),'unexpected face outputs')
        launch=receipt.get('job') or {};jp=Path(str(launch.get('path','')))
        need(jp.is_file() and _hash(jp)==launch.get('sha256'),'attested job changed')
        on_disk=json.loads(jp.read_text('utf-8'))
        # repo_root may be added by the in-process postflight only.
        compare={k:v for k,v in job.items() if k!='repo_root'}
        need({k:v for k,v in on_disk.items() if k!='repo_root'}==compare,'foreign face job')
        root=job.get('repo_root') or Path(__file__).resolve().parents[2]
        b=job['construction_source'];inputs={k:_resolve(root,b[k]['path']) for k in ('source','target','parameters')}
        need(all(_hash(inputs[k])==b[k]['sha256'] for k in inputs),'face input changed')
        report=json.loads(paths['report'].read_text('utf-8'))
        need(report.get('schema')=='af-relay-face-preparation-report/1' and report.get('acceptance_gate') is False and report.get('status')==receipt['status'],'invalid face report')
        need(report.get('construction_source')==b and report.get('parameters_sha256')==b['parameters']['sha256'] and report.get('candidate')==receipt['candidate'],'report source or candidate differs')
        from blender_scripts.authoring import relay_face_prepare as stage
        params=json.loads(inputs['parameters'].read_text('utf-8'))
        target=stage.normal_stage.load_target(inputs['target'],b['target']['sha256'])
        for k in ('source','target'):
            need(params[k]['sha256']==b[k]['sha256'] and _resolve(root,params[k]['path'])==inputs[k],'parameter source mismatch')
        support=stage.validate_support(params,target,root);result=stage.compile_face(target,params)
        need(report.get('support')==support and report.get('construction')==result['report'],'reported construction cannot be recomputed')
        need(report.get('launcher_binding')==launch,'report launcher binding differs')
        scene=report.get('scene') or {};before=scene.get('before');after=scene.get('after')
        need(scene.get('saved_reloaded_exact') is True and isinstance(before,dict) and set(before)==set(OBJECTS) and before==after,'complete saved/reloaded scene comparison required')
        original=scene.get('imported_target_material')
        validate_original_material(original,target)
        stage.verify_material_preservation(original,before)
        import numpy as np
        for name,data in [('Relay_Body',result['body']),*[(f'Relay_{side.capitalize()}Eye',d) for side,d in result['eyes'].items()]]:
            row=before[name];coords=stage.importer.convert_positions(data['positions'])
            need(row.get('positions')==stage.importer.array_hash(coords) and row.get('vertices')==len(coords) and row.get('triangles')==len(data['faces']),'actual neutral shape differs from construction')
            need(row.get('faces')==stage.importer.array_hash(np.asarray(data['faces'],dtype='<i8')),'actual topology differs from construction')
            uv=stage.importer.convert_uv(data['uv'])[data['faces']].reshape(-1,2)
            need(row.get('uv')==stage.importer.array_hash(uv),'actual UV differs from construction')
            need(row.get('material_indices')==np.asarray(data['materials']).tolist() and row.get('matrix')==np.eye(4).tolist(),'material assignments or object placement differ')
            materials=row.get('materials') or []
            need(len(materials)==5 and {i['sha256'] for i in materials[0]['images']}==set(target['image_hashes']),'original texture inventory changed')
            keys=row.get('shape_keys') or {};expected=data.get('shapes') or {}
            need(set(keys)==({'Basis'}|set(expected) if expected else set()),'actual shape inventory differs')
            if expected:
                need(keys['Basis']['sha256']==stage.importer.array_hash(coords) and keys['Basis']['value']==0,'shape basis differs from neutral mesh')
            for key,delta in expected.items():
                need(keys[key]['sha256']==stage.importer.array_hash(stage.importer.convert_positions(data['positions']+delta)) and keys[key]['value']==0 and keys[key]['relative']=='Basis','shape data or default differs')
            storage=row.get('point_normal_storage') or {}
            need(storage.get('domain')=='POINT' and storage.get('type')=='FLOAT_VECTOR' and storage.get('sha256')==stage.importer.array_hash(stage.point_normal_values(data['normals'])),'source normal storage differs')
            err=scene.get('float_vector_point_normal_max_component_error',{}).get(name)
            need(type(err) in (int,float) and np.isfinite(err) and 0<=err<=.0002,'normal precision not measured')
        need(report.get('features',{}).get('automatic_eye_look')=='NOT_BOUND' and report.get('features',{}).get('automatic_blink')=='NOT_BOUND','unimplemented runtime driver claim')
    except (P.ProjectError,RuntimeError,ValueError,KeyError,TypeError,OSError,AttributeError,IndexError) as exc:errors.append(str(exc))
    return errors
