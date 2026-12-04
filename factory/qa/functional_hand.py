"""Finite Relay hand preparation verification; no appearance/runtime acceptance.

This verifies a leased stage's saved/reloaded snapshots against independently
recomputed source arrays. It does not parse a .blend on the host, certify the
inherited defects, or replace live model inspection.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
import numpy as np
from factory.qa import functional_face as face

DERIVATION='FUNCTIONAL_HAND_INTEGRATION'
SCHEMA='af-functional-hand-sources/1'
ROLES=('source_body','target_body','source_hand','target_hand')
PINS=('face_receipt','face_report','face_parameters','donor_repair_plan','hand_parameters')
OBJECTS=face.OBJECTS
SETTINGS={'functional_hand':dict(diagnostic_only=True,preserve_face_shapes=True,normal_error_max=.0002)}
STATUS='FUNCTIONAL_HAND_PREPARED_REVIEW_REQUIRED'
CAP=dict(material_slot=7,base_color=[.08,.08,.08,1],metallic=0,roughness=1)
FEATURES=dict(humanoid_rig='NOT_BOUND',automatic_eye_look='NOT_BOUND',automatic_blink='NOT_BOUND',vrchat_runtime='UNVERIFIED')
_hash=face._hash
_resolve=face._resolve


def need(ok,message):
    from factory.avatar.project import ProjectError
    if not ok:raise ProjectError('functional hand: '+message)


def shape(b):
    need(isinstance(b,dict) and set(b)=={'schema','operation','face_scene',*ROLES,*PINS}
         and b['schema']==SCHEMA and b['operation']=='FUNCTIONAL_HAND_INTEGRATE','exact hand source container required')
    for role in ROLES:
        face.pin(b[role],('id','path','sha256','objects'))
        need(isinstance(b[role]['id'],str) and b[role]['id'] and b[role]['objects']==[face.OBJECT],'one explicit source primitive required')
    for key in ('id','path','sha256'):need(len({b[k][key] for k in ROLES})==4,'distinct body and donor sources required')
    face.pin(b['face_scene'],('path','sha256','objects'));need(b['face_scene']['objects']==OBJECTS,'all face objects must be bound')
    for role in PINS:face.pin(b[role],('path','sha256'))


def acceptance(a):
    need(a==SETTINGS and a['functional_hand']['diagnostic_only'] is True
         and a['functional_hand']['preserve_face_shapes'] is True,'fixed diagnostic hand settings required')


def work(project,action,w,root,objects):
    from factory.avatar import project as P
    need(project['product_id']=='relay' and w.get('status')=='SCHEDULABLE','Relay schedulable writer required')
    need(objects is None and not any(k in w for k in ('objects','functional_face','appearance_source_ids','appearance_authority_id','normal_surface','assembly','construction_sources','assembly_inputs')),'mixed input conventions')
    spec=w.get('functional_hand');need(isinstance(spec,dict) and set(spec)=={*(k+'_id' for k in ROLES),'face_scene',*PINS},'explicit hand input roles required')
    need(w.get('source_ids')==[spec[k+'_id'] for k in ROLES],'source role inventory differs')
    b=dict(schema=SCHEMA,operation='FUNCTIONAL_HAND_INTEGRATE')
    for role in ROLES:
        src=P.source(project,spec[role+'_id']);need(src.get('kind')=='3d' and face.OBJECT in (src.get('objects') or {}),'known 3D primitive required')
        b[role]={**P.verify_source(root,src),'objects':[face.OBJECT]}
    for role in ('face_scene',*PINS):b[role]=copy.deepcopy(spec[role])
    shape(b);acceptance(w.get('acceptance'))
    for role in ('face_scene',*PINS):need(_hash(_resolve(root,b[role]['path']))==b[role]['sha256'],role+' changed')
    return dict(product='relay',action=action,region=w['region'],derivation=DERIVATION,construction_source=b,acceptance=copy.deepcopy(w['acceptance']),appearance_authority=None)


def _json(path):return json.loads(Path(path).read_text('utf-8'))


def _same_pin(a,b,root):
    return a['sha256']==b['sha256'] and _resolve(root,a['path'])==_resolve(root,b['path'])


def validate_parameters(p,b,root):
    need(isinstance(p,dict),'exact hand parameters required')
    tangent_join=p.get('schema')=='af-relay-hand-parameters/6'
    normal_policy=p.get('schema') in ('af-relay-hand-parameters/5','af-relay-hand-parameters/6')
    if 'donor_normal_policy' in p:need(normal_policy,'donor normal policy requires schema5 or schema6')
    extra={'topology_coordinates'} if 'topology_coordinates' in p else set()
    if normal_policy:extra.add('donor_normal_policy')
    need(set(p)=={'schema','product_id','lineage_id','coordinate_frame','fit_proposal','sides','hidden_cap','compact_unused'}|extra,'exact hand parameters required')
    if extra:need(p['schema'] in ('af-relay-hand-parameters/2','af-relay-hand-parameters/3','af-relay-hand-parameters/4','af-relay-hand-parameters/5','af-relay-hand-parameters/6') and p.get('topology_coordinates')=='STORED_FLOAT32','unsupported topology coordinates')
    if normal_policy:need(p['donor_normal_policy']=='EXACT_POSITION_AREA_WEIGHTED_SOURCE_CHECKED','unsupported donor normal policy')
    relocated=p['schema'] in ('af-relay-hand-parameters/3','af-relay-hand-parameters/4','af-relay-hand-parameters/5','af-relay-hand-parameters/6')
    local_patch=p['schema'] in ('af-relay-hand-parameters/4','af-relay-hand-parameters/5','af-relay-hand-parameters/6')
    if relocated:need(p.get('topology_coordinates')=='STORED_FLOAT32','relocated hand requires stored topology coordinates')
    need(p['schema'] in ('af-relay-hand-parameters/1','af-relay-hand-parameters/2','af-relay-hand-parameters/3','af-relay-hand-parameters/4','af-relay-hand-parameters/5','af-relay-hand-parameters/6') and p['product_id']=='relay' and p['lineage_id']=='relay-v1'
         and p['coordinate_frame']=='BODY_TARGET_NATIVE_GLTF_Y_UP' and p['hidden_cap']==CAP and p['compact_unused'] is True,'unsupported hand preparation settings')
    face.pin(p['fit_proposal'],('path','sha256'));path=_resolve(root,p['fit_proposal']['path'])
    need(_hash(path)==p['fit_proposal']['sha256'],'fit proposal changed');proposal=_json(path)
    need(proposal.get('product_id')=='relay' and proposal.get('lineage_id')==p['lineage_id'],'foreign fit proposal')
    parent=None
    if relocated:
        pin=proposal.get('parent_proposal');face.pin(pin,('path','sha256'));parent_path=_resolve(root,pin['path'])
        need(_hash(parent_path)==pin['sha256'],'parent fit proposal changed');parent=_json(parent_path)
        need(parent.get('product_id')=='relay' and parent.get('lineage_id')==p['lineage_id'],'foreign parent fit proposal')
    for a,k in [('body_source','source_body'),('body_target','target_body'),('hand_source','source_hand'),('hand_target','target_hand')]:
        need(_same_pin(proposal['assets'][a],b[k],root),'fit asset differs: '+a)
        if parent is not None:need(_same_pin(parent['assets'][a],b[k],root),'parent fit asset differs: '+a)
    need(isinstance(p['sides'],dict) and set(p['sides'])=={'Left','Right'},'both explicit sides required')
    for side,s in p['sides'].items():
        extra={'transition_subdivision'} if p['schema'] in ('af-relay-hand-parameters/2','af-relay-hand-parameters/3','af-relay-hand-parameters/4','af-relay-hand-parameters/5','af-relay-hand-parameters/6') else set()
        if local_patch:extra.add('local_retopology')
        if tangent_join:extra.add('wrist_tangent_join')
        need(set(s)=={'matrix','reflection','body_original_face_ids','origin','normal','width_axis','donor_station_offset'}|extra,'unexpected side authoring fields')
        if extra:
            from blender_scripts.authoring import relay_hand_integrate as H
            try:H.validate_end_plane_option(s['transition_subdivision'],s['donor_station_offset'])
            except H.Refused as exc:need(False,str(exc))
            if local_patch:
                try:H.validate_wrist_patch(s['local_retopology'])
                except H.Refused as exc:need(False,str(exc))
            if tangent_join:
                try:H.validate_tangent_option(s['wrist_tangent_join'])
                except H.Refused as exc:need(False,str(exc))
            need(s['transition_subdivision']['mode']==('SOURCE_END_PLANE_RELOCATED' if relocated else 'SOURCE_END_PLANE'),
                 'source end-plane mode differs from parameter schema')
        measured=proposal['sides'][side];pin=measured['cut_map'];face.pin(pin,('path','sha256'));cut_path=_resolve(root,pin['path'])
        need(_hash(cut_path)==pin['sha256'],'cut map changed');cut=_json(cut_path)
        expected=dict(matrix=measured['chosen_proposal']['matrix_donor_target_to_body_target'],reflection=measured['chosen_proposal']['declared_reflection'],
             body_original_face_ids=cut['body_patch_face_ids'],origin=measured['cut_plane']['origin'],normal=measured['cut_plane']['normal_toward_fingers'],width_axis=measured['cut_plane']['width_axis'])
        need(all(s[k]==v for k,v in expected.items()),'hand placement/cut differs from sealed measured proposal')
        need(type(s['donor_station_offset']) in (int,float) and np.isfinite(s['donor_station_offset']) and 0<s['donor_station_offset']<=(.05 if relocated else .02),'bounded authored wrist band required')
        if relocated:
            from factory.dcc.relay_hand_fit import unit
            plane=measured['cut_plane'];old=parent['sides'][side];old_plane=old['cut_plane']
            offset=plane.get('parent_axial_offset')
            need(type(offset) in (int,float) and np.isfinite(offset) and -.04<=offset<0,'bounded proximal seam offset required')
            need(plane.get('held_original_end_station')==.010,'original 10mm end plane must remain fixed')
            need(plane.get('parent_origin')==old_plane['origin'] and measured['chosen_proposal']==old['chosen_proposal']
                 and all(plane[k]==old_plane[k] for k in ('normal_toward_fingers','width_axis')),'relocation changed parent placement or frame')
            origin=np.asarray(old_plane['origin'],float);normal=unit(old_plane['normal_toward_fingers'])
            need(np.array_equal(np.asarray(s['origin']),origin+offset*normal),'relocated origin differs from bound parent offset')
            need(s['donor_station_offset']==.010-offset,'relocation moved the original distal end plane')
    return p


def measurements(v,path=()):
    """Serialize scalars without rounding semantic matrices or source parameters."""
    if isinstance(v,dict):return {k:measurements(x,path+(k,)) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [measurements(x,path+(i,)) for i,x in enumerate(v)]
    if isinstance(v,(float,np.floating)):
        need(np.isfinite(v),'nonfinite report measurement')
        # This summary statistic alone has the pre-existing 1e-12 target-unit
        # resolution. Split provenance retains full values; see report_equal.
        return round(float(v),12) if path[-2:]==('source_band','max_displacement') else float(v)
    if isinstance(v,np.integer):return int(v)
    return v


def report_equal(actual,expected,path=()):
    """Rederived cut fractions and named wrist diagnostics have a 1e-12 bound.

    A rounded decimal can straddle its last digit across numeric runtimes.
    This never applies to geometry, hashes, source parameters, matrices or IDs.
    """
    if isinstance(expected,dict):
        return isinstance(actual,dict) and set(actual)==set(expected) and all(report_equal(actual[k],v,path+(k,)) for k,v in expected.items())
    if isinstance(expected,list):
        return isinstance(actual,list) and len(actual)==len(expected) and all(report_equal(a,b,path+(i,)) for i,(a,b) in enumerate(zip(actual,expected)))
    fraction=(len(path)==6 and path[0]=='sides' and path[1] in ('Left','Right') and type(path[4]) is int and path[5]=='t'
        and ((path[2] in ('body_cut','donor_cut') and path[3]=='new_vertex_sources')
             or (path[2]=='source_band' and path[3] in ('body_boundary_splits','donor_boundary_splits'))
             or (path[2]=='station_subdivision' and path[3]=='new_vertices')))
    local=(len(path)>=6 and path[0]=='sides' and path[1] in ('Left','Right')
           and path[2:4]==('station_subdivision','local_retopology'))
    suffix=path[4:] if local else ()
    diagnostic=(local and (
        (len(suffix)==3 and suffix[0]=='patches' and type(suffix[1])is int and suffix[2] in ('worst_coarse_aspect','maximum_geometry_delta'))
        or (len(suffix)==4 and suffix[0]=='new_vertices' and type(suffix[1])is int and suffix[2] in ('source_barycentric','mapped_barycentric') and type(suffix[3])is int)
        or (len(suffix)==2 and suffix[0]=='geometry_delta' and suffix[1] in ('maximum','rms'))))
    if fraction or diagnostic:
        return type(actual) in (float,int) and type(expected) in (float,int) and np.isfinite([actual,expected]).all() and abs(actual-expected)<=1e-12
    return type(actual) is type(expected) and actual==expected


def blink_frame_fields(parent_report,report_pin,source_body,output_body):
    from factory.dcc import relay_blink_frames as B
    from blender_scripts.authoring import relay_face_prepare as F
    def coordinates(data):
        return {n:F.importer.convert_positions(data['positions']+d) for n,d in data['shapes'].items()}
    return B.rebind(parent_report.get('construction',{}).get('blink_frame_contract'),report_pin,
                    '/construction/blink_frame_contract',coordinates(source_body),coordinates(output_body))


def reconstruct(b,root):
    from blender_scripts.authoring import relay_face_prepare as F,relay_hand_integrate as H
    shape(b);paths={k:_resolve(root,b[k]['path']) for k in (*ROLES,'face_scene',*PINS)}
    need(len({paths[k] for k in ROLES})==4,'resolved source aliases forbidden')
    for k,path in paths.items():need(_hash(path)==b[k]['sha256'],'input changed: '+k)
    receipt=_json(paths['face_receipt']);report=_json(paths['face_report']);parent=receipt['construction_source']
    for a,k in [('source','source_body'),('target','target_body'),('parameters','face_parameters')]:need(_same_pin(parent[a],b[k],root),'parent face source differs')
    need(_same_pin(dict(path=str(paths['face_scene'].parent/receipt['candidate']['path']),sha256=receipt['candidate']['sha256']),b['face_scene'],root),'parent face candidate differs')
    need(_same_pin(dict(path=str(paths['face_scene'].parent/receipt['report']['path']),sha256=receipt['report']['sha256']),b['face_report'],root),'parent face report differs')
    launch=receipt['job'];jp=_resolve(root,launch['path']);need(_hash(jp)==launch['sha256'],'parent face job changed')
    bad=face.postflight({**_json(jp),'repo_root':str(root)},receipt,paths['face_scene'].parent,None)
    need(not bad,'parent face postflight refused: '+'; '.join(bad))
    params=_json(paths['hand_parameters']);validate_parameters(params,b,root)
    target=F.normal_stage.load_target(paths['target_body'],b['target_body']['sha256'])
    face_result=F.compile_face(target,_json(paths['face_parameters']))
    plan=_json(paths['donor_repair_plan'])
    need(plan['source_sha256']==b['source_hand']['sha256'] and plan['remesh_sha256']==b['target_hand']['sha256'],'foreign donor repair plan')
    donor,repair=H.prepare_donor(paths['source_hand'],paths['target_hand'],plan)
    normal_report=None
    if params.get('donor_normal_policy'):
        raw_hand=F.importer.load_source(paths['source_hand'],b['source_hand']['sha256'])
        target_hand=F.normal_stage.load_target(paths['target_hand'],b['target_hand']['sha256'])
        donor,normal_report=H.apply_donor_normal_policy(donor,raw_hand,target_hand,params['donor_normal_policy'])
        normal_report['source_bindings']={k:copy.deepcopy(b[k]) for k in ('source_hand','target_hand','donor_repair_plan')}
    compiled=H.compile_source_band(face_result['body'],target['indices'],donor,params['sides'],
                                  topology_coordinates=params.get('topology_coordinates','AUTHORING_FLOAT64'))
    if normal_report is not None:
        compiled['body'],normal_report['final_surface']=H.finalize_donor_normal_continuity(compiled['body'],compiled['sides'],
            sides=params['sides'] if params['schema']=='af-relay-hand-parameters/6' else None)
        compiled['report']['donor_normal_comparison']=normal_report
        compiled['report']['preserved_source_comparison']=H.compare_held_source_regions(
            face_result['body'],target['indices'],donor,params['sides'],compiled['body'],compiled['sides'],authored_caps=compiled['patches'])
    compact,mapping=H.compact_output(compiled['body'])
    # Mapping binds every surviving source row and every authored append row.
    result=dict(body=compact,eyes=face_result['eyes'],uncompacted=compiled['body'],mapping=mapping,face_result=face_result,
        parent_report=report,parameters=params,paths=paths,construction=measurements(compiled['report']),repair=measurements(repair),
        sides=measurements(compiled['sides']),patches=compiled['patches'],targets={
          'target_hand':F.normal_stage.load_target(paths['target_hand'],b['target_hand']['sha256']),
          'source_hand':F.importer.load_source(paths['source_hand'],b['source_hand']['sha256'])})
    for k,path in paths.items():need(_hash(path)==b[k]['sha256'],'input changed during reconstruction: '+k)
    result['blink_frame_fields']=blink_frame_fields(report,b['face_report'],face_result['body'],compact)
    return result


def array_evidence(data):
    from blender_scripts.authoring import relay_face_prepare as F
    coords=F.importer.convert_positions(data['positions']);keys={}
    if data.get('shapes'):keys['Basis']=dict(sha256=F.importer.array_hash(coords),value=0,relative='Basis',interpolation='KEY_LINEAR')
    for key,delta in data.get('shapes',{}).items():keys[key]=dict(sha256=F.importer.array_hash(F.importer.convert_positions(data['positions']+delta)),value=0,relative='Basis',interpolation='KEY_LINEAR')
    return dict(vertices=len(coords),triangles=len(data['faces']),positions=F.importer.array_hash(coords),faces=F.face_index_hash(data['faces']),
         uv=F.importer.array_hash(F.importer.convert_uv(data['uv'])[data['faces']].reshape(-1,2)),material_indices=np.asarray(data['materials']).tolist(),
         point_normal_storage=dict(domain='POINT',type='FLOAT_VECTOR',sha256=F.importer.array_hash(F.point_normal_values(data['normals']))),
         shape_keys=keys,matrix=np.eye(4).tolist())


def evidence(result):
    return dict(compiled_arrays={name:array_evidence(data) for name,data in [('Relay_Body',result['body']),*[(f'Relay_{s.capitalize()}Eye',d) for s,d in result['eyes'].items()]]},
        compaction=result['mapping'],source_shape_prefix_preserved=True,measurement_resolution_target_units=1e-12,
        split_fraction_absolute_report_error=1e-12)


def validate_material(material,target,*,normal):
    baseline=copy.deepcopy(material)
    if normal:
        nodes={n['name']:n for n in baseline[0]['nodes']};links=baseline[0]['links'];shader=[n for n in nodes.values() if n['type']=='BSDF_PRINCIPLED']
        need(len(shader)==1,'one donor surface shader required');shader=shader[0]
        incoming=[x for x in links if x[2:]==[shader['name'],'Normal']]
        need(len(incoming)==1 and incoming[0][1]=='Normal','raw donor normal route missing')
        normal_node=nodes[incoming[0][0]];need(normal_node['type']=='NORMAL_MAP' and normal_node.get('space')=='TANGENT'
            and normal_node.get('uv_map','') in ('','UVMap') and normal_node['inputs'].get('Strength')==1,'raw donor normal basis changed')
        colors=[x for x in links if x[2:]==[normal_node['name'],'Color']]
        need(len(colors)==1 and colors[0][1]=='Color','raw donor normal color route changed');image=nodes[colors[0][0]]
        need(image['type']=='TEX_IMAGE' and image['image']['sha256']==target['material_roles']['normal']
             and image['image']['colorspace']=='Non-Color' and image.get('interpolation')=='Linear' and image.get('extension')=='REPEAT'
             and not any(x[2:]==[image['name'],'Vector'] for x in links),'raw donor normal image/sampling differs')
        need(not any(x[2:]==[normal_node['name'],'Strength'] for x in links),'normal strength driven')
        baseline[0]['links'].remove(incoming[0])
    face.validate_original_material(baseline,target)
    need(len(material)==1 and {i['sha256'] for i in material[0]['images']}==set(target['image_hashes']),'donor image inventory changed')


def validate_cap(material):
    nodes=material['nodes'];links=material['links'];shader=[n for n in nodes if n['type']=='BSDF_PRINCIPLED'];output=[n for n in nodes if n['type']=='OUTPUT_MATERIAL']
    need(len(nodes)==2 and len(shader)==len(output)==1 and not material['images'],'untextured hidden cap graph required')
    s=shader[0];need(links==[[s['name'],'BSDF',output[0]['name'],'Surface']],'hidden cap route changed')
    for k,v in [('Base Color',CAP['base_color']),('Metallic',0),('Roughness',1),('Alpha',1)]:need(np.allclose(s['inputs'].get(k),v,rtol=0,atol=1e-7),'hidden cap setting differs: '+k)
    strength=s['inputs'].get('Emission Strength',0);color=s['inputs'].get('Emission Color',[0,0,0,1])
    need(np.isfinite([strength,*color]).all() and all(x*strength==0 for x in color[:3]),'hidden cap emission changed')


def validate_key_settings(settings,names):
    need(isinstance(settings,dict) and set(settings)=={'use_relative','eval_time','reference_key','show_only_shape_key','active_shape_key_index','animation','blocks'},'full shape settings required')
    need(settings['use_relative'] is True and settings['show_only_shape_key'] is False and settings['reference_key']=='Basis'
         and settings['animation']=={'present':False,'has_action':False,'drivers':0,'nla_tracks':0},'relative undriven neutral shapes required')
    need(type(settings['active_shape_key_index']) is int and 0<=settings['active_shape_key_index']<len(names) and np.isfinite(settings['eval_time']),'invalid shape state')
    blocks=settings['blocks'];need([x['name'] for x in blocks]==names,'shape order changed')
    for x in blocks:
        need(set(x)=={'name','relative_key','value','slider_min','slider_max','mute','interpolation','vertex_group'},'unknown shape settings')
        need(x['relative_key']=='Basis' and x['value']==0 and x['mute'] is False and x['interpolation']=='KEY_LINEAR' and x['vertex_group']==''
             and np.isfinite([x['slider_min'],x['slider_max']]).all() and x['slider_min']<=0<=x['slider_max'],'shape behavior changed')


def _expectations(result):
    """Only independently compiled evidence needed by the artifact verifier."""
    return dict(lineage_id=result['parameters']['lineage_id'],evidence=evidence(result),
        parent_scene=result['parent_report']['scene']['after'],blink_frame_fields=result['blink_frame_fields'],
        **{k:result[k] for k in ('construction','repair','sides','patches')},
        targets={k:{f:v[f] for f in ('image_hashes','material_roles')} for k,v in result['targets'].items()})


def _prepare_in_process_postflight(job,job_path,result,root,launcher_binding):
    """Seal this invocation's expectations before bpy can mutate any result.

    Private, memory-only closure; no job/receipt field enables reuse. Public
    postflight below always reconstructs. The launcher therefore still performs
    its independent reconstruction after Blender has exited.
    """
    from factory.avatar import project as P
    root=Path(root).resolve();job_path=Path(job_path).resolve();P.canonical_work(job)
    shape(job.get('construction_source'));acceptance(job.get('acceptance'))
    clean=lambda j:{k:v for k,v in j.items() if k!='repo_root'}
    need(clean(_json(job_path))==clean(job),'foreign hand job before expectation seal')
    job_json=json.dumps(clean(job),sort_keys=True,allow_nan=False)
    b=job['construction_source'];pins={}
    def capture(row):
        path=_resolve(root,row['path']).resolve();digest=row['sha256']
        need(path.is_file() and _hash(path)==digest,'input changed before expectation seal: '+str(path))
        need(path not in pins or pins[path]==digest,'conflicting sealed input identity')
        pins[path]=digest
        return path
    for role in (*ROLES,'face_scene',*PINS):capture(b[role])
    need(isinstance(launcher_binding,dict) and Path(launcher_binding.get('path','')).resolve()==job_path
         and launcher_binding.get('sha256')==_hash(job_path),'verified hand launcher binding differs before seal')
    launch_json=json.dumps(launcher_binding,sort_keys=True,allow_nan=False);capture(launcher_binding)
    params=_json(_resolve(root,b['hand_parameters']['path']))
    need(params==result['parameters'],'compiled hand parameters differ before seal')
    validate_parameters(params,b,root)
    fit=_json(capture(params['fit_proposal']))
    if 'parent_proposal' in fit:capture(fit['parent_proposal'])
    for side in ('Left','Right'):capture(fit['sides'][side]['cut_map'])
    parent=_json(_resolve(root,b['face_receipt']['path']));capture(parent['job'])
    face_params=_json(_resolve(root,b['face_parameters']['path']))
    for row in (face_params['registration'],*face_params['guides']):capture(row)
    # A JSON string contains no mutable reference to result, its arrays,
    # material descriptors, job bindings or parent scene dictionaries.
    expectation_json=json.dumps(_expectations(result),allow_nan=False)
    sealed_pins=tuple(pins.items())
    def rehash():
        for path,digest in sealed_pins:
            need(path.is_file() and _hash(path)==digest,'sealed hand input changed: '+str(path))
    rehash()
    def finish(current_job,receipt,staging,started=None):
        try:
            need(json.dumps(clean(current_job),sort_keys=True,allow_nan=False)==job_json,'hand operation changed after expectation seal')
            need('repo_root' not in current_job or Path(current_job['repo_root']).resolve()==root,'sealed hand root changed')
            need(receipt.get('job')==json.loads(launch_json),'sealed hand launcher binding changed')
            rehash()
            problems=_postflight_checks({**json.loads(job_json),'repo_root':str(root)},receipt,staging,started,
                                        lambda:json.loads(expectation_json))
            rehash()
            return problems
        except (P.ProjectError,RuntimeError,ValueError,KeyError,TypeError,OSError,AttributeError,IndexError) as exc:
            return [str(exc)]
    return finish


def postflight(job,receipt,staging,started):
    """Public/launcher entry: never trusts cached or declared expectations."""
    root=job.get('repo_root') or Path(__file__).resolve().parents[2]
    return _postflight_checks(job,receipt,staging,started,
                             lambda:_expectations(reconstruct(job['construction_source'],root)))


def _postflight_checks(job,receipt,staging,started,load_expectations):
    from factory.qa import sourcegate as G
    from factory.avatar import project as P
    errors=[]
    try:
        P.canonical_work(job)
        staging=Path(staging);shape(job.get('construction_source'));acceptance(job.get('acceptance'))
        need(job.get('derivation')==DERIVATION and all(job.get(k) for k in ('action','operation_id','lineage_id')),'hand operation identity missing')
        need(isinstance(receipt,dict),'receipt missing')
        expected=dict(schema='af-functional-hand-receipt/1',derivation=DERIVATION,operation_id=job['operation_id'],action=job['action'],lineage_id=job['lineage_id'],construction_source=job['construction_source'],acceptance=job['acceptance'],output_objects=OBJECTS,status=STATUS,acceptance_gate=False,runtime_ready=False)
        need(all(receipt.get(k)==v for k,v in expected.items()) and receipt.get('acceptance_gate') is False and receipt.get('runtime_ready') is False,'receipt binding/status differs')
        paths={}
        for role in ('candidate','report','proof'):
            p,bad=G._artifact(receipt.get(role),staging,'hand '+role,started);errors+=bad
            if p:paths[role]=p
        if len(paths)!=3:return errors or ['hand artifacts missing']
        need(all(paths[k].name==v for k,v in [('candidate','hand.blend'),('report','report.json'),('proof','proof.json')]),'fixed hand output names required')
        need(not({p.relative_to(staging).as_posix() for p in staging.rglob('*') if p.is_file()}-{'hand.blend','report.json','proof.json','receipt.json'}),'unexpected hand output')
        launch=receipt.get('job') or {};jp=Path(str(launch.get('path','')))
        need(jp.is_file() and _hash(jp)==launch.get('sha256'),'attested hand job changed')
        need({k:v for k,v in _json(jp).items() if k!='repo_root'}=={k:v for k,v in job.items() if k!='repo_root'},'foreign hand job')
        result=load_expectations()
        need(result['lineage_id']==job['lineage_id'],'foreign hand lineage')
        report=_json(paths['report']);proof=_json(paths['proof']);scene=report.get('scene') or {}
        need(report.get('schema')=='af-functional-hand-report/1' and report.get('status')==STATUS and report.get('acceptance_gate') is False and report.get('runtime_ready') is False,'invalid diagnostic hand report')
        need(report.get('construction_source')==job['construction_source'] and report.get('candidate')==receipt['candidate'] and report.get('launcher_binding')==launch,'report identity differs')
        need(all(report_equal(report.get(k),result[k],(k,)) for k in ('construction','repair','sides','patches')),'hand construction cannot be recomputed')
        need({k:report[k] for k in ('blink_frame_contract','blink_frame_source') if k in report}==result['blink_frame_fields'],
             'hand Blink contract differs from recomputed source/output arrays')
        expected_proof=dict(schema='af-functional-hand-proof/1',candidate=receipt['candidate'],construction_source=job['construction_source'],acceptance_gate=False,runtime_ready=False,**result['evidence'])
        need(proof==expected_proof and proof['acceptance_gate'] is False and proof['runtime_ready'] is False,'hand proof differs from recomputed arrays')
        parent=result['parent_scene'];before=scene.get('before');after=scene.get('after')
        need(scene.get('input')==parent and set(before or {})==set(OBJECTS) and before==after and scene.get('saved_reloaded_exact') is True,'full input and saved/reloaded scene required')
        for name in OBJECTS[1:]:need(before[name]==parent[name],'separate eye or its state changed')
        arrays=result['evidence']['compiled_arrays']
        for name,want in arrays.items():
            row=before[name];need(all(row.get(k)==v for k,v in want.items()),'saved arrays differ: '+name)
            err=scene.get('float_vector_point_normal_max_component_error',{}).get(name)
            need(type(err) in (int,float) and np.isfinite(err) and 0<=err<=.0002,'normal precision missing')
        body=before['Relay_Body'];need(body.get('face_metadata')==parent['Relay_Body'].get('face_metadata'),'face metadata changed')
        mats=body.get('materials') or [];need(len(mats)==8 and mats[:5]==parent['Relay_Body']['materials'],'face material slots changed')
        for role,slot in [('target_hand',5),('source_hand',6)]:
            material=scene.get('imported_'+role+'_material');validate_material(material,result['targets'][role],normal=role=='source_hand')
            need(mats[slot:slot+1]==material,'donor material slot differs')
        validate_cap(mats[7])
        settings=scene.get('key_settings') or {};need(set(settings)=={'input','before','after'} and settings['input']==settings['before']==settings['after'],'shape settings not preserved')
        validate_key_settings(settings['input'],list(arrays['Relay_Body']['shape_keys']))
        need(report.get('features')==FEATURES,'unimplemented runtime feature claim')
    except (P.ProjectError,RuntimeError,ValueError,KeyError,TypeError,OSError,AttributeError,IndexError) as exc:errors.append(str(exc))
    return errors
