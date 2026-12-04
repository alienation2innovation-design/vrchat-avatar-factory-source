"""Profile-bound Relay rig/weights. Rest-surface preservation is not motion approval."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

REPO=Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))
from factory.supervisor.lease import assert_inherited_transaction

STAGE='relay_rig'
SCHEMA='af-relay-rig-profile/1'
FIN_NAMES=('LeftReceiverFin','RightReceiverFin')

class Refused(RuntimeError):pass

def need(value,message):
    if not value:raise Refused(message)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def _vector(value):
    need(isinstance(value,list) and len(value)==3 and all(type(v) in (float,int) for v in value),'finite 3-vector required')
    a=np.asarray(value,dtype=float)
    need(np.isfinite(a).all(),'finite 3-vector required')
    return a

def _unit(value,label):
    a=np.asarray(value,dtype=float);length=float(np.linalg.norm(a))
    need(np.isfinite(a).all() and np.isfinite(length) and length>1e-10,label+' has no direction')
    return a/length

def bone_frame(head,tail,roll_reference):
    """Columns are local X,Y,Z in world coordinates; no mirror or fallback."""
    y=_unit(_vector(tail)-_vector(head),'bone')
    ref=_vector(roll_reference);z=_unit(ref-y*np.dot(ref,y),'roll reference')
    x=_unit(np.cross(y,z),'bone X')
    return np.column_stack((x,y,z))

def _pin(value):
    need(isinstance(value,dict) and set(value)=={'path','sha256'}
         and isinstance(value['path'],str) and bool(value['path'])
         and isinstance(value['sha256'],str) and re.fullmatch('[0-9a-f]{64}',value['sha256']), 'path/SHA binding required')

def _weight_spec(spec,bones):
    need(isinstance(spec,dict),'weight specification missing')
    common={'mode','vertex_count','surface_sha256'}
    if 'shape_keys_sha256' in spec:
        need(isinstance(spec['shape_keys_sha256'],str) and re.fullmatch('[0-9a-f]{64}',spec['shape_keys_sha256']),
             'prepared shape-key fingerprint required')
        common.add('shape_keys_sha256')
    mode=spec.get('mode');need(mode in ('AUTO_MASKED','RIGID'),'unsupported weight method')
    need(set(spec)==common|({'allowed_vertices'} if mode=='AUTO_MASKED' else {'bone'}),'unexpected weight fields')
    count=spec['vertex_count'];need(type(count) is int and count>0,'positive vertex count required')
    need(isinstance(spec['surface_sha256'],str) and re.fullmatch('[0-9a-f]{64}',spec['surface_sha256']),'surface fingerprint required')
    if mode=='RIGID':
        need(spec['bone'] in bones and bones[spec['bone']]['deform'],'rigid bone not deforming/available')
        return
    masks=spec['allowed_vertices'];need(isinstance(masks,dict) and masks,'explicit influence masks required')
    covered=np.zeros(count,dtype=bool)
    for name,ids in masks.items():
        need(name in bones and bones[name]['deform'],'mask names unavailable or nondeforming bone')
        need(isinstance(ids,list) and ids and all(type(i) is int and 0<=i<count for i in ids)
             and len(ids)==len(set(ids)),'invalid/duplicate vertex ownership')
        covered[ids]=True
    need(covered.all(),'influence masks leave uncovered vertices')

def validate_profile(profile,contract):
    blink=isinstance(profile,dict) and profile.get('schema')=='af-relay-rig-profile/2'
    need(isinstance(profile,dict) and set(profile)=={'schema','product','lineage_id','coordinate_space',
         'input_scene','identity_contract','bones','mesh_weights','elbows'}|({'blink_frame_contract','blink_frame_source'} if blink else set()),'exact rig profile fields required')
    need(profile['schema'] in (SCHEMA,'af-relay-rig-profile/2') and profile['product']=='relay' and profile['lineage_id']=='relay-v1', 'foreign profile identity')
    if blink:
        from factory.dcc import relay_blink_frames as B
        B.validate(profile['blink_frame_contract']);origin=profile['blink_frame_source']
        need(isinstance(origin,dict) and set(origin)=={'report','receipt','json_pointer'}
             and origin['json_pointer']=='/blink_frame_contract','exact hand Blink ancestry required')
        _pin(origin['report']);_pin(origin['receipt'])
    need(contract.get('avatar_id')=='relay' and contract.get('lineage_id')=='relay-v1'
         and contract.get('digits',{}).get('names')==['Thumb','Index','Middle','Ring','Little'],'foreign or incomplete Relay identity contract')
    need(profile['coordinate_space']=='BLENDER_WORLD','profile must use final Blender world coordinates')
    _pin(profile['input_scene']);_pin(profile['identity_contract'])
    bones=profile['bones'];required=set(contract['core_bones']['required'])|set(FIN_NAMES)
    need(isinstance(bones,dict) and set(bones)==required,'exact Relay core and two fin bones required')
    parents=dict(contract['core_bones']['ancestry']['descendant_of'])
    parents.update({name:'Head' for name in FIN_NAMES});parents['Hips']=None
    for name,bone in bones.items():
        need(isinstance(bone,dict) and set(bone)=={'head','tail','roll_reference','parent','connect','deform','status'},'unexpected bone fields')
        need(bone['status']=='PROPOSED_AUTHORED','explicit authored bone status required')
        bone_frame(bone['head'],bone['tail'],bone['roll_reference'])
        need(type(bone['connect']) is bool and type(bone['deform']) is bool,'boolean bone flags required')
        need(bone['deform'] or name in ('Jaw','LeftEye','RightEye'),'body, digit and fin bones must deform')
        need(bone['parent']==parents.get(name),'wrong Relay bone parent: '+name)
        if bone['connect']:
            need(bone['parent'] in bones and np.array_equal(bone['head'],bones[bone['parent']]['tail']), 'connected bone gap')
    # Topological ordering, independent of caller dict order. Exact required
    # parent mapping above does not transfer any historical bone coordinates.
    ordered={};pending=dict(bones)
    while pending:
        ready=[n for n,b in pending.items() if b['parent'] is None or b['parent'] in ordered]
        need(ready,'cyclic skeleton')
        for name in ready:ordered[name]=pending.pop(name)
    meshes=profile['mesh_weights'];need(isinstance(meshes,dict) and meshes,'bound mesh weight inventory required')
    for name,spec in meshes.items():
        need(isinstance(name,str) and name.startswith('Relay_'),'foreign mesh name')
        _weight_spec(spec,bones)
    elbows=profile['elbows'];need(isinstance(elbows,dict) and set(elbows)=={'Left','Right'},'bilateral elbow frames required')
    for side,row in elbows.items():
        need(isinstance(row,dict) and set(row)=={'bone','axis_world','palm_support'}
             and row['bone']==side+'LowerArm','wrong elbow declaration')
        axis=_unit(_vector(row['axis_world']),'elbow axis')
        b=bones[row['bone']];frame=bone_frame(b['head'],b['tail'],b['roll_reference'])
        need(np.allclose(axis,frame[:,0],rtol=0,atol=1e-8),'declared hinge differs from local +X')
        support=row['palm_support']
        need(isinstance(support,dict) and set(support)=={'object','triangle','barycentrics'}
             and support['object'] in meshes and type(support['triangle']) is int and support['triangle']>=0,'palm source binding required')
        bary=_vector(support['barycentrics']);need(bary.min()>=0 and abs(bary.sum()-1)<1e-10,'invalid palm barycentrics')
    return ordered

def verify_palm_axes(profile,snapshots):
    report={}
    for side,row in profile['elbows'].items():
        s=row['palm_support'];need(s['object'] in snapshots,'palm object unavailable')
        snap=snapshots[s['object']];fid=s['triangle']
        need(type(fid) is int and 0<=fid<len(snap['polygon_loop_start']) and snap['polygon_loop_total'][fid]==3,'palm triangle unavailable')
        bary=_vector(s['barycentrics']);need(bary.min()>=0 and abs(bary.sum()-1)<1e-10,'invalid palm barycentrics')
        start=int(snap['polygon_loop_start'][fid]);corners=np.arange(start,start+3)
        local=bary@np.asarray(snap['corner_normals'])[corners]
        matrix=np.asarray(snap['matrix_world'],float)
        try:normal=_unit(np.linalg.inv(matrix[:3,:3]).T@local,'palm normal')
        except np.linalg.LinAlgError as exc:raise Refused('singular palm object transform') from exc
        b=profile['bones'][row['bone']];y=_unit(np.array(b['tail'])-b['head'],'forearm')
        axis=_unit(_vector(row['axis_world']),'elbow axis');flex=np.cross(axis,y)
        dot=float(np.dot(flex,normal));need(dot>1e-4,'positive elbow flexion does not leave the observed palm')
        xyz=bary@np.asarray(snap['positions'])[snap['loop_vertices'][corners]]
        report[side]={'palm_support':s,'palm_world_xyz':(matrix[:3,:3]@xyz+matrix[:3,3]).tolist(),
                      'palm_world_normal':normal.tolist(),'axis_world':axis.tolist(),
                      'positive_flex_dot_palm':dot,'status':'DECLARED_FRAME_CHECK_NOT_ANATOMY_APPROVAL'}
    return report

def gate_weights(weights,allowed):
    w=np.asarray(weights,dtype=float);a=np.asarray(allowed)
    need(w.ndim==2 and w.shape[0]>0 and w.shape[1]>0 and a.shape==w.shape and a.dtype==bool,'matching boolean influence mask required')
    need(np.isfinite(w).all() and np.all(w>=0),'nonfinite/negative bone-heat weights')
    w=np.where(a,w,0.)
    if w.shape[1]>4:
        order=np.argsort(-w,axis=1,kind='stable');drop=order[:,4:]
        w[np.arange(len(w))[:,None],drop]=0
    sums=w.sum(1);need(np.isfinite(sums).all() and np.all(sums>1e-12),'zero-weight vertex after masks; no nearest-bone fallback')
    result=w/sums[:,None]
    need(np.isfinite(result).all() and np.allclose(result.sum(1),1,rtol=0,atol=1e-12)
         and np.max(np.sum(result>0,axis=1))<=4,'invalid final weights')
    return result

def array_fingerprint(snapshot):
    def convert(value):
        if isinstance(value,np.ndarray):
            a=np.ascontiguousarray(value)
            return {'dtype':str(a.dtype),'shape':list(a.shape),'sha256':hashlib.sha256(a.tobytes()).hexdigest()}
        if isinstance(value,dict):return {k:convert(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [convert(v) for v in value]
        return value
    return hashlib.sha256(json.dumps(convert(snapshot),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def bind_shape_keys(snapshot,positions,spec):
    """Require separately bound relative keys at a genuinely neutral default."""
    if snapshot is None:
        need('shape_keys_sha256' not in spec,'profile expects missing shape keys')
        return None
    need(isinstance(snapshot,dict) and set(snapshot)=={'use_relative','eval_time','reference_key',
         'show_only_shape_key','active_shape_key_index','animation','blocks'},'exact shape snapshot required')
    need(snapshot['use_relative'] is True and snapshot['show_only_shape_key'] is False,'relative neutral shape keys required')
    animation=snapshot['animation']
    need(isinstance(animation,dict) and set(animation)=={'present','has_action','drivers','nla_tracks'}
         and type(animation['present']) is bool and animation['has_action'] is False
         and type(animation['drivers']) is int and animation['drivers']==0
         and type(animation['nla_tracks']) is int and animation['nla_tracks']==0,'prepared shapes must have no action, drivers or NLA')
    blocks=snapshot['blocks'];need(isinstance(blocks,list) and blocks,'missing shape blocks')
    names=[k['name'] for k in blocks]
    need(all(isinstance(n,str) and n for n in names) and len(names)==len(set(names)), 'duplicate/invalid shape names')
    need(snapshot['reference_key']==names[0] and type(snapshot['active_shape_key_index']) is int
         and 0<=snapshot['active_shape_key_index']<len(blocks) and np.isfinite(snapshot['eval_time']), 'invalid shape reference/state')
    v=np.asarray(positions)
    for block in blocks:
        need(set(block)=={'name','coordinates','relative_key','value','slider_min','slider_max','mute','interpolation','vertex_group'}, 'exact shape block fields required')
        a=np.asarray(block['coordinates'])
        need(a.dtype==np.float32 and a.shape==v.shape and a.ndim==2 and a.shape[1]==3
             and np.isfinite(a).all(),'invalid shape coordinates')
        need(block['relative_key'] in names and type(block['mute']) is bool
             and isinstance(block['interpolation'],str) and isinstance(block['vertex_group'],str),'invalid shape metadata')
        # Input meshes have no groups. A latent name matching a newly created
        # bone group would change shape evaluation without changing key arrays.
        need(block['vertex_group']=='','shape mask could bind a new rig group')
        lo,hi,value=(block[k] for k in ('slider_min','slider_max','value'))
        need(np.isfinite([lo,hi,value]).all() and lo<=0<=hi and lo<=hi and value==0,'shape defaults must be neutral with bounded slider ranges')
    need(np.array_equal(blocks[0]['coordinates'],v),'shape reference differs from mesh rest positions')
    fingerprint=array_fingerprint(snapshot)
    need(spec.get('shape_keys_sha256')==fingerprint,'unbound or changed prepared shape keys')
    return fingerprint


def verify_shape_keys(before,after):
    need(set(before)==set(after),'shape object inventory changed')
    report={}
    for name,value in before.items():
        need(array_fingerprint(value)==array_fingerprint(after[name]),'rig changed prepared shape keys: '+name)
        report[name]={'exactly_preserved':True,'sha256':array_fingerprint(value),'names':[] if value is None else [b['name'] for b in value['blocks']],
                      'animation':None if value is None else value['animation'],
                      'blocks':[] if value is None else [{**{k:v for k,v in b.items() if k!='coordinates'},
                          'coordinates_sha256':array_fingerprint(b['coordinates'])} for b in value['blocks']]}
    return report


def _shape_snapshot(obj):
    """Read actual Blender key arrays and state; no operators or normalization."""
    keys=obj.data.shape_keys
    if keys is None:return None
    animation=keys.animation_data;blocks=[]
    for key in keys.key_blocks:
        coordinates=np.empty(len(key.data)*3,np.float32);key.data.foreach_get('co',coordinates)
        blocks.append({'name':key.name,'coordinates':coordinates.reshape(-1,3),'relative_key':key.relative_key.name,
                       'value':float(key.value),'slider_min':float(key.slider_min),'slider_max':float(key.slider_max),
                       'mute':bool(key.mute),'interpolation':key.interpolation,'vertex_group':key.vertex_group})
    return {'use_relative':bool(keys.use_relative),'eval_time':float(keys.eval_time),'reference_key':keys.reference_key.name,
            'show_only_shape_key':bool(obj.show_only_shape_key),'active_shape_key_index':int(obj.active_shape_key_index),
            'animation':{'present':animation is not None,'has_action':animation is not None and animation.action is not None,
                         'drivers':len(animation.drivers) if animation else 0,'nla_tracks':len(animation.nla_tracks) if animation else 0},
            'blocks':blocks}

def _resolve(root,path):
    value=Path(path)
    return (value if value.is_absolute() else Path(root)/value).resolve()

def _read_pin(root,pin):
    _pin(pin);path=_resolve(root,pin['path'])
    need(path.is_file() and sha(path)==pin['sha256'],'missing or changed bound file')
    return path

def load_inputs(job,job_path,repo_root):
    need(isinstance(job,dict) and job.get('avatar_id',job.get('product'))=='relay'
         and job.get('product','relay')=='relay' and job.get('lineage_id')=='relay-v1','foreign rig job')
    need(job.get('derivation')=='EXACT_SOURCE_EXTRACTION','rig requires exact rest-source preservation')
    need(all(isinstance(job.get(k),str) and job[k] for k in ('action','operation_id','staging','receipt')),'missing rig operation identity/outputs')
    job_path=Path(job_path).resolve()
    need(job_path.is_file() and json.loads(job_path.read_text('utf-8'))==job,'job file changed or differs')
    accept=job.get('acceptance') or {}
    from factory.avatar.project import acceptance_problems
    need(not acceptance_problems(accept),'invalid source correspondence acceptance')
    need(set(accept)=={'correspondence','rig_profile'},'exact correspondence and rig-profile binding required')
    pp=_read_pin(repo_root,accept['rig_profile']);profile=json.loads(pp.read_text('utf-8'))
    source=_read_pin(repo_root,profile.get('input_scene'))
    need(source.suffix.lower()=='.blend','working input must be a .blend')
    identity_path=_read_pin(repo_root,profile.get('identity_contract'))
    need(identity_path==_resolve(repo_root,'contracts/identity/relay.json'),'profile binds a foreign identity contract path')
    contract=json.loads(identity_path.read_text('utf-8'));validate_profile(profile,contract)
    blink_pins={}
    if profile['schema']=='af-relay-rig-profile/2':
        origin=profile['blink_frame_source']
        rp=_read_pin(repo_root,origin['report']);cp=_read_pin(repo_root,origin['receipt'])
        report=json.loads(rp.read_text('utf-8'));receipt=json.loads(cp.read_text('utf-8'))
        need(receipt.get('schema')=='af-functional-hand-receipt/1' and report.get('schema')=='af-functional-hand-report/1'
             and _read_pin(cp.parent,receipt.get('candidate'))==source
             and _read_pin(cp.parent,receipt.get('report'))==rp
             and _read_pin(rp.parent,report.get('candidate'))==source
             and report.get('blink_frame_contract')==profile['blink_frame_contract'],'hand Blink source differs from rig profile')
        blink_pins={rp:origin['report']['sha256'],cp:origin['receipt']['sha256']}
    bound=job.get('construction_source') or {}
    need(set(bound)=={'id','path','sha256','objects','appearance_sources'} and bound.get('id')
         and bound.get('sha256')==profile['input_scene']['sha256']
         and _resolve(repo_root,bound['path'])==source and bound['appearance_sources']==[],'construction source differs from rig profile')
    objects=bound['objects']
    need(isinstance(objects,list) and len(objects)==len(set(objects))
         and set(objects)==set(profile['mesh_weights']),'source mesh inventory differs from profile')
    root=_resolve(repo_root,job['staging']);receipt=_resolve(repo_root,job['receipt'])
    need(not root.exists() and not root.is_symlink(),'fresh staging directory required')
    need(receipt==root/'receipt.json','receipt must be staging/receipt.json')
    need(all(root!=p and root not in p.parents for p in (source,pp,identity_path,job_path,*blink_pins)), 'output overlaps input')
    paths={'root':root,'candidate':root/'rigged.blend','proof':root/'source-consumption.json',
           'report':root/'rig-report.json','receipt':receipt}
    return {'profile':profile,'contract':contract,'source':source,'profile_path':pp,'identity_path':identity_path,
            'job_path':job_path,'job_sha256':sha(job_path),'paths':paths,'blink_pins':blink_pins}

def _rehash(inputs):
    p=inputs['profile']
    for path,want in ((inputs['source'],p['input_scene']['sha256']),
                      (inputs['identity_path'],p['identity_contract']['sha256']),
                      (inputs['job_path'],inputs['job_sha256'])):
        need(sha(path)==want,'bound input changed during rigging')
    job=json.loads(inputs['job_path'].read_text('utf-8'))
    need(sha(inputs['profile_path'])==job['acceptance']['rig_profile']['sha256'],'rig profile changed during rigging')
    for path,want in inputs.get('blink_pins',{}).items():need(sha(path)==want,'hand Blink ancestry changed during rigging')


def blink_frame_fields(profile,shape_snapshots):
    from factory.dcc import relay_blink_frames as B
    coordinates={n:{} if s is None else {b['name']:b['coordinates'] for b in s['blocks']} for n,s in shape_snapshots.items()}
    need(not any(B.has_helpers(v) for n,v in coordinates.items() if n!='Relay_Body'),'Blink helpers on an unexpected mesh')
    body=coordinates.get('Relay_Body',{});origin=profile.get('blink_frame_source',{})
    return B.rebind(profile.get('blink_frame_contract'),origin.get('report'),origin.get('json_pointer'),body,body)

def rest_proof(name,before,after,minimum_samples):
    from blender_scripts.qa.relay_normal_roundtrip import compare_snapshots
    need(type(minimum_samples) is int and 1<=minimum_samples<=1000000,'bounded positive interior count required')
    comparison=compare_snapshots(before,after)
    need(comparison['exactly_preserved'],'rig changed source rest attributes')
    f=np.asarray(before['loop_vertices']).reshape(-1,3)
    need(len(f)>0 and np.all(before['polygon_loop_total']==3),'triangular source required')
    count=max(minimum_samples,len(f));ids=np.arange(count)%len(f)
    def world(snap):
        m=np.asarray(snap['matrix_world'],float)
        return np.asarray(snap['positions'],float)@m[:3,:3].T+m[:3,3]
    left,right=world(before),world(after)
    vertices=np.linalg.norm(left-right,axis=1)*1000
    centers=np.linalg.norm(left[f[ids]].mean(1)-right[f[ids]].mean(1),axis=1)*1000
    samples=np.r_[vertices,centers].tolist()
    return {'candidate_object':name,'candidate_vertex_count':len(right),'source_vertex_count':len(left),
       'source_face_ids':list(range(len(f))),
       'sampling':{'candidate_vertices':len(right),'source_vertices':len(left),
                   'candidate_face_interior':count,'source_face_interior':count,
                   'method':'Exact unchanged topology correspondence: every vertex and every triangle centroid; cycle centroids only when bound floor exceeds face count.'},
       'samples':{'candidate_to_source_mm':samples,'source_to_candidate_mm':list(samples)},
       'rest_preservation':comparison}

def _write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')

def write_evidence(job,inputs,rows,report):
    _rehash(inputs);paths=inputs['paths'];binding={'path':paths['candidate'].name,'sha256':sha(paths['candidate'])}
    if inputs['profile']['schema']=='af-relay-rig-profile/2':
        p=inputs['profile'];origin=p['blink_frame_source']
        need(report.get('blink_frame_contract')==p['blink_frame_contract'] and
             report.get('blink_frame_source')=={k:origin[k] for k in ('report','json_pointer')}, 'rig Blink output binding missing or changed')
    _write(paths['report'],report)
    proof={'schema':'af-source-consumption-proof/1','operation_id':job['operation_id'],'action':job['action'],
           'candidate':binding,'construction_source':job['construction_source'],'appearance_sources':[],
           'per_object':rows,'diagnostics':{'source_postflight_sha256':sha(inputs['source']),
             'rig_profile_sha256':sha(inputs['profile_path']),'report':{'path':paths['report'].name,'sha256':sha(paths['report'])}}}
    _write(paths['proof'],proof);summary={}
    for name,row in rows.items():
        summary[name]={}
        for direction in ('candidate_to_source','source_to_candidate'):
            values=np.asarray(row['samples'][direction+'_mm'],float)
            summary[name][direction]={'p50_mm':float(np.percentile(values,50)),'p99_mm':float(np.percentile(values,99)),
                                     'max_mm':float(values.max()),'n':len(values)}
    receipt={'schema':'af-relay-rig-receipt/1','operation_id':job['operation_id'],'action':job['action'],
             'candidate':binding,'source_consumption':{'proof':{'path':paths['proof'].name,'sha256':sha(paths['proof'])},'summary':summary},
             'rig_profile':job['acceptance']['rig_profile'],'rig_report':{'path':paths['report'].name,'sha256':sha(paths['report'])},
             'status':'RIG_BASELINE_FOR_INSPECTION','acceptance_gate':False,'motion_accepted':False}
    _write(paths['receipt'],receipt)
    return receipt

def verify_bones(profile,actual):
    need(set(actual)==set(profile['bones']),'actual bone inventory differs')
    maximum=0.;frame_error=0.
    for name,b in profile['bones'].items():
        got=actual[name]
        need(all(got[k]==b[k] for k in ('parent','connect','deform')),'actual bone ancestry/flags differ')
        err=max(float(np.linalg.norm(np.asarray(got[k])-b[k])) for k in ('head','tail'))
        maximum=max(maximum,err);need(err<=1e-6,'actual bone coordinates differ: '+name)
        delta=float(np.max(np.abs(np.asarray(got['frame'])-bone_frame(b['head'],b['tail'],b['roll_reference']))))
        frame_error=max(frame_error,delta);need(delta<=1e-5,'actual bone frame differs: '+name)
    return {'bone_count':len(actual),'max_head_tail_float_error':maximum,'max_basis_component_error':frame_error,
            'bones':actual,'limits':'Storage comparisons only; no anatomical or motion acceptance.'}

def weight_report(matrices,required_deform):
    masses={};rows={}
    for obj,(matrix,names) in matrices.items():
        w=np.asarray(matrix,dtype=float)
        need(w.ndim==2 and len(w)>0 and w.shape[1]==len(names) and len(names)==len(set(names)), 'invalid weight inventory')
        need(np.isfinite(w).all() and np.all(w>=0),'nonfinite/negative final weights')
        sums=w.sum(1);counts=np.sum(w>0,axis=1)
        need(np.allclose(sums,1,rtol=0,atol=1e-6) and counts.max()<=4 and counts.min()>0,'weight sums/influence count invalid')
        for i,name in enumerate(names):masses[name]=masses.get(name,0.)+float(w[:,i].sum())
        rows[obj]={'vertex_count':len(w),'groups':names,'matrix_sha256':array_fingerprint({'weights':w,'groups':names}),
                   'min_sum':float(sums.min()),'max_sum':float(sums.max()),'max_influences':int(counts.max()),
                   'zero_influence_vertices':int(np.sum(counts==0))}
    need(all(masses.get(name,0)>0 for name in required_deform),'declared deform bone is unused: '+str(sorted(n for n in required_deform if masses.get(n,0)<=0)))
    need(not(set(masses)-set(required_deform)),'unexpected weight group')
    return {'meshes':rows,'per_bone_mass':masses,'status':'NORMALIZED_BASELINE_NOT_DEFORMATION_PROOF'}

def _rig_snapshot(rig):
    return {b.name:{'head':list(b.head_local),'tail':list(b.tail_local),'parent':b.parent.name if b.parent else None,
                   'connect':b.use_connect,'deform':b.use_deform,
                   'frame':np.asarray(b.matrix_local,dtype=float)[:3,:3].tolist()} for b in rig.data.bones}

def _mesh_inventory(bpy,profile,with_rig=False):
    want=set(profile['mesh_weights'])|({'Relay_Armature'} if with_rig else set())
    need({o.name for o in bpy.data.objects}==want and {o.name for o in bpy.context.scene.objects}==want,'missing or extra scene objects')
    objects={n:bpy.data.objects[n] for n in profile['mesh_weights']}
    need(all(o.type=='MESH' and o.library is None for o in objects.values()),'unsupported linked or nonmesh input')
    need(len({o.data.as_pointer() for o in objects.values()})==len(objects),'shared mesh datablocks unsupported')
    return objects

def _construct_armature(bpy,profile,contract):
    from mathutils import Vector
    ordered=validate_profile(profile,contract)
    arm=bpy.data.armatures.new('Relay_ArmatureData');rig=bpy.data.objects.new('Relay_Armature',arm)
    bpy.context.scene.collection.objects.link(rig)
    for o in bpy.context.view_layer.objects:o.select_set(False)
    rig.select_set(True);bpy.context.view_layer.objects.active=rig
    need(bpy.ops.object.mode_set(mode='EDIT')=={'FINISHED'},'cannot enter armature Edit Mode')
    made={}
    for name,row in ordered.items():
        bone=arm.edit_bones.new(name);bone.head=Vector(row['head']);bone.tail=Vector(row['tail'])
        bone.align_roll(Vector(row['roll_reference']))
        bone.parent=made.get(row['parent']);bone.use_connect=row['connect'];bone.use_deform=row['deform'];made[name]=bone
    need(bpy.ops.object.mode_set(mode='OBJECT')=={'FINISHED'},'cannot exit armature Edit Mode')
    verify_bones(profile,_rig_snapshot(rig))
    return rig

def _assign_weights(bpy,objects,rig,profile):
    # Reuse only g2's data helpers and the permitted generic heat baseline.
    # Its historical region names, dimensional caps and fallback are not used.
    from blender_scripts.authoring.lb_rig.g2_weights import read_weights,write_weights
    matrices={}
    for name,obj in objects.items():
        spec=profile['mesh_weights'][name]
        if spec['mode']=='AUTO_MASKED':
            for other in bpy.context.view_layer.objects:other.select_set(False)
            obj.select_set(True);rig.select_set(True);bpy.context.view_layer.objects.active=rig
            # A failed heat solve is a real failure. No envelope or orphan rescue.
            need(bpy.ops.object.parent_set(type='ARMATURE_AUTO')=={'FINISHED'},'automatic weights did not finish')
            matrix,names=read_weights(obj)
            need(names and set(names)<=set(profile['bones']),'automatic weights created no/foreign bone groups')
            allowed=np.zeros(matrix.shape,dtype=bool)
            for i,bone in enumerate(names):
                ids=spec['allowed_vertices'].get(bone,[]);allowed[ids,i]=True
            matrix=gate_weights(matrix,allowed);write_weights(obj,matrix,names)
        else:
            world=obj.matrix_world.copy();obj.parent=rig;obj.matrix_parent_inverse=rig.matrix_world.inverted();obj.matrix_world=world
            modifier=obj.modifiers.new('Relay_Armature','ARMATURE');modifier.object=rig
            write_weights(obj,np.ones((len(obj.data.vertices),1)),[spec['bone']])
        need(obj.parent==rig and len(obj.modifiers)==1 and obj.modifiers[0].type=='ARMATURE'
             and obj.modifiers[0].object==rig,'unsupported post-weight deformation stack')
        obj.modifiers[0].use_deform_preserve_volume=False
        matrices[name]=read_weights(obj)
    return weight_report(matrices,{n for n,b in profile['bones'].items() if b['deform']})

def _diagnostic_action(bpy,rig):
    from mathutils import Quaternion
    frames=[]
    for i,angle in enumerate((0,30,60,90,120)):
        frame=1+i*10
        for side in ('Left','Right'):
            bone=rig.pose.bones[side+'LowerArm'];bone.rotation_mode='QUATERNION'
            bone.rotation_quaternion=Quaternion((1.,0.,0.),float(np.deg2rad(angle)))
            bone.keyframe_insert(data_path='rotation_quaternion',frame=frame,group=bone.name)
        frames.append({'frame':frame,'elbow_flexion_degrees':angle})
    rig.animation_data.action.name='Relay_ElbowDiagnostic_NOT_MOTION_APPROVAL'
    bpy.context.scene.frame_start=1;bpy.context.scene.frame_end=41;bpy.context.scene.frame_set(1)
    bpy.context.view_layer.update()
    return frames

def _neutral_evaluation(bpy,objects):
    from blender_scripts.qa.relay_normal_roundtrip import _snapshot
    dependency=bpy.context.evaluated_depsgraph_get();rows={}
    for name,obj in objects.items():
        raw=_snapshot(obj);evaluated=_snapshot(obj.evaluated_get(dependency))
        need(np.array_equal(raw['loop_vertices'],evaluated['loop_vertices']),'neutral evaluated topology differs')
        need(raw['positions'].shape==evaluated['positions'].shape,'neutral evaluated vertex count differs')
        position_error=float(np.linalg.norm(raw['positions'].astype(float)-evaluated['positions'],axis=1).max())
        normal_error=float(np.linalg.norm(raw['corner_normals'].astype(float)-evaluated['corner_normals'],axis=1).max())
        need(position_error<=1e-6 and normal_error<=2e-4,'neutral modifier changed visible rest surface')
        rows[name]={'max_position_error_blender_units':position_error,'max_corner_normal_vector_error':normal_error,
                    'limits':{'position':1e-6,'normal_vector':2e-4}}
    return rows

def run_blender(job,inputs):
    import bpy
    from blender_scripts.qa.relay_normal_roundtrip import _snapshot
    from blender_scripts.qa.normal_transfer_surface import _material_snapshot
    from blender_scripts.authoring.lb_rig.g2_weights import read_weights
    p=inputs['profile'];paths=inputs['paths']
    bpy.ops.wm.open_mainfile(filepath=str(inputs['source']),load_ui=False)
    need(bpy.context.mode=='OBJECT','input must open in Object Mode')
    objects=_mesh_inventory(bpy,p)
    need(not bpy.data.armatures and not bpy.data.actions,'input contains existing rig or animation')
    need(all(not o.parent and not o.modifiers and not o.vertex_groups
             and not o.animation_data and not o.data.animation_data for o in objects.values()),'input already has mechanics/hierarchy')
    before={n:_snapshot(o) for n,o in objects.items()}
    prepared_shapes={n:_shape_snapshot(o) for n,o in objects.items()}
    blink_fields=blink_frame_fields(p,prepared_shapes)
    materials={n:_material_snapshot(o) for n,o in objects.items()}
    for name,snap in before.items():
        spec=p['mesh_weights'][name]
        bind_shape_keys(prepared_shapes[name],snap['positions'],spec)
        need(len(snap['positions'])==spec['vertex_count'] and array_fingerprint(snap)==spec['surface_sha256'],'working mesh differs from bound profile surface')
        need(np.all(snap['polygon_loop_total']==3),'triangular working mesh required')
    palms=verify_palm_axes(p,before)
    rig=_construct_armature(bpy,p,inputs['contract'])
    initial_weights=_assign_weights(bpy,objects,rig,p)
    frames=_diagnostic_action(bpy,rig)
    _mesh_inventory(bpy,p,with_rig=True)
    samples=job['acceptance']['correspondence']['min_face_interior_samples']
    rows={n:rest_proof(n,before[n],_snapshot(o),samples) for n,o in objects.items()}
    need(materials=={n:_material_snapshot(o) for n,o in objects.items()},'rig changed original materials/images')
    shape_report=verify_shape_keys(prepared_shapes,{n:_shape_snapshot(o) for n,o in objects.items()})
    neutral=_neutral_evaluation(bpy,objects)
    bones=verify_bones(p,_rig_snapshot(rig));_rehash(inputs)
    need(not paths['candidate'].exists(),'candidate already exists')
    bpy.ops.wm.save_as_mainfile(filepath=str(paths['candidate']),check_existing=False)
    _sr_stage_report.write_stage_report(_SRPath(str(paths['candidate'])), stage='relay_rig')
    bpy.ops.wm.open_mainfile(filepath=str(paths['candidate']),load_ui=False)
    objects=_mesh_inventory(bpy,p,with_rig=True);rig=bpy.data.objects['Relay_Armature']
    need(bpy.context.scene.frame_current==1,'saved diagnostic is not in neutral frame')
    loaded_rows={n:rest_proof(n,before[n],_snapshot(o),samples) for n,o in objects.items()}
    need(loaded_rows==rows,'save/reload changed source surface proof')
    need(materials=={n:_material_snapshot(o) for n,o in objects.items()},'save/reload changed original materials/images')
    loaded_shape_report=verify_shape_keys(prepared_shapes,{n:_shape_snapshot(o) for n,o in objects.items()})
    loaded_blink_fields=blink_frame_fields(p,{n:_shape_snapshot(o) for n,o in objects.items()})
    need(loaded_blink_fields==blink_fields,'saved/reopened Blink frames differ')
    need(loaded_shape_report==shape_report,'saved/reopened prepared shapes differ')
    loaded_bones=verify_bones(p,_rig_snapshot(rig));need(loaded_bones==bones,'save/reload changed armature')
    weights=weight_report({n:read_weights(o) for n,o in objects.items()},{n for n,b in p['bones'].items() if b['deform']})
    need(weights==initial_weights,'save/reload changed weights')
    loaded_neutral=_neutral_evaluation(bpy,objects);_rehash(inputs)
    report={'schema':'af-relay-rig-report/1','status':'RIG_BASELINE_FOR_INSPECTION','acceptance_gate':False,
       'product':'relay','lineage_id':'relay-v1','blender_version':bpy.app.version_string,
       'source_scene':p['input_scene'],'rig_profile':job['acceptance']['rig_profile'],'identity_contract':p['identity_contract'],
       'saved_reload_verified':True,'bones':bones,'weights':weights,'elbow_palm_frames':palms,
       'neutral_evaluation_before_save':neutral,'neutral_evaluation_after_reload':loaded_neutral,
       'rest_surface_fingerprints':{n:array_fingerprint(s) for n,s in before.items()},
       'material_fingerprint':array_fingerprint(materials),'original_materials_unchanged':True,
       'prepared_shape_keys_preservation':loaded_shape_report,
       **loaded_blink_fields,
       'diagnostic_pose_frames':frames,'diagnostic_action':rig.animation_data.action.name,
       'runtime_features':{'humanoid':'UNVERIFIED','voice_mouth':'NOT_IMPLEMENTED_BY_THIS_STAGE',
         'eye_look':'BONES_ONLY_UNVERIFIED','blink':'NOT_IMPLEMENTED_BY_THIS_STAGE',
         'emotions':'NOT_IMPLEMENTED_BY_THIS_STAGE','receiver_fins':'BONE_WEIGHT_BASELINE_NO_RUNTIME_DRIVER'},
       'limits':['Automatic weights are only a generic baseline; region deformation requires inspection and authored correction.',
         'Diagnostic elbow animation is not a motion certificate, anatomy verdict or Unity/VRChat proof.',
         'Rest raw arrays/materials must remain exact; neutral modifier evaluation uses declared numeric bounds.',
         'No visual approval, promotion, publishing or human-test readiness.']}
    return loaded_rows,report

def run(job,job_path,*,repo_root=REPO):
    assert_inherited_transaction(STAGE)
    from factory.supervisor.attest import SOURCE_ENV
    need(os.environ.get(SOURCE_ENV) and Path(os.environ[SOURCE_ENV]).resolve()==Path(job_path).resolve(),
         'launcher source must be the exact stamped rig job')
    from tools.lb_qa import require_product_authority
    try:
        authority=require_product_authority(STAGE,(),repo_root=repo_root,product=job.get('avatar_id') or job.get('product'),job=job)
    except SystemExit as exc:
        # Keep launcher-level authority refusal inside this stage's refusal
        # contract.  Callers must never mistake an unregistered Relay job for
        # a process-level usage exit, and no Blender work has begun here.
        raise Refused(f'registered Relay writer required: {exc}') from exc
    need(authority is not None,'registered Relay writer required')
    inputs=load_inputs(job,job_path,repo_root);paths=inputs['paths'];paths['root'].mkdir(parents=True,exist_ok=False)
    try:
        rows,report=run_blender(job,inputs)
        receipt=write_evidence(job,inputs,rows,report)
        from factory.qa.sourcegate import postflight
        bad=postflight(job,receipt,paths['root']);need(not bad,'source postflight refused: '+repr(bad))
        return receipt
    except Exception as exc:
        _write(paths['root']/'error.json',{'status':'RIG_FAILED','acceptance_gate':False,'error':str(exc),'type':type(exc).__name__})
        raise

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True,type=Path)
    args=parser.parse_args(argv)
    receipt=run(json.loads(args.job.read_text('utf-8')),args.job)
    print(json.dumps({'status':receipt['status'],'acceptance_gate':False,'candidate':receipt['candidate']}))

if __name__=='__main__':main(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
