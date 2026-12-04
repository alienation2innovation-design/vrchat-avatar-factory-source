"""Two-source PNG-only normal-bake diagnostic binding; never avatar acceptance."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
import re

DERIVATION = 'NORMAL_SURFACE_DIAGNOSTIC'
SCHEMA = 'af-normal-surface-sources/1'
OBJECT = 'node-0.mesh-0.primitive-0'
SELECTION = dict(node=0, mesh=0, primitive=0, material=0, texcoord=0, blender_uv='UVMap')

def need(condition, message):
    from factory.avatar.project import ProjectError
    if not condition: raise ProjectError('normal diagnostic: '+message)

def parameters(p):
    import numpy as np
    need(isinstance(p,dict) and set(p)=={'source_selection','target_selection','target_to_source_gltf','resolution','cage_extrusion','max_ray_distance','margin'},'exact bake parameters required')
    need(p['target_selection']==SELECTION,'unsupported target selection')
    s=p['source_selection']
    need(isinstance(s,dict) and set(s)==set(SELECTION)|{'normal_image_sha256'} and {k:s[k] for k in SELECTION}==SELECTION and re.fullmatch('[0-9a-f]{64}',str(s['normal_image_sha256'])),'source selection/normal image hash required')
    try: m=np.asarray(p['target_to_source_gltf'],dtype=float)
    except (TypeError,ValueError): need(False,'invalid transform')
    need(m.shape==(4,4) and np.isfinite(m).all() and np.array_equal(m[3],[0,0,0,1]),'finite affine transform required')
    a=m[:3,:3]; g=a.T@a; scale2=np.trace(g)/3
    need(scale2>0 and math.isfinite(scale2) and np.linalg.det(a)>0 and np.allclose(g,np.eye(3)*scale2,rtol=1e-8,atol=1e-12*scale2),'proper uniform similarity required')
    size=p['resolution']; need(type(size) is int and 64<=size<=4096 and size & (size-1)==0,'bounded power-of-two resolution required')
    for k in ('cage_extrusion','max_ray_distance'):
        need(type(p[k]) in (int,float) and math.isfinite(p[k]),'finite '+k+' required')
    need(p['cage_extrusion']>=0 and p['max_ray_distance']>0,'bounded positive ray required')
    need(type(p['margin']) is int and p['margin']==0,'padding is unsupported')

def acceptance(a):
    need(isinstance(a,dict) and set(a)=={'diagnostic_only','normal_surface'} and a['diagnostic_only'] is True,'diagnostic-only acceptance required')
    parameters(a['normal_surface'])

def shape(bound):
    need(isinstance(bound,dict) and set(bound)=={'schema','operation','source','target'} and bound['schema']==SCHEMA and bound['operation']=='NORMAL_ONLY_BAKE','exact two-source normal container required')
    for role in ('source','target'):
        p=bound[role]
        need(isinstance(p,dict) and set(p)=={'id','path','sha256','objects'} and isinstance(p['id'],str) and p['id'] and isinstance(p['path'],str) and p['path'] and re.fullmatch('[0-9a-f]{64}',str(p['sha256'])) and p['objects']==[OBJECT],'invalid '+role+' binding')
    for key in ('id','path','sha256'):
        need(bound['source'][key]!=bound['target'][key],'distinct source/target required')

def work(project, action, writer, root, objects):
    from factory.avatar import project as P
    need(writer.get('status')=='SCHEDULABLE','writer not schedulable')
    need(objects is None and not any(k in writer for k in ('objects','appearance_source_ids','appearance_authority_id','assembly','construction_sources','assembly_inputs')),'mixed source fields')
    spec=writer.get('normal_surface')
    need(isinstance(spec,dict) and set(spec)=={'source_id','target_id','objects'} and spec['objects']==[OBJECT],'explicit input roles required')
    need(writer.get('source_ids')==[spec['source_id'],spec['target_id']],'source_ids differ from ordered roles')
    bound={'schema':SCHEMA,'operation':'NORMAL_ONLY_BAKE'}
    for role in ('source','target'):
        src=P.source(project,spec[role+'_id'])
        need(src.get('kind')=='3d' and OBJECT in (src.get('objects') or {}),'known 3D primitive required')
        bound[role]={**P.verify_source(root,src),'objects':[OBJECT]}
    shape(bound); acceptance(writer.get('acceptance'))
    return dict(product=project['product_id'],action=action,region=writer['region'],derivation=DERIVATION,construction_source=bound,acceptance=copy.deepcopy(writer['acceptance']),appearance_authority=None)

def postflight(job, receipt, staging, started):
    from factory.qa import sourcegate as G
    from factory.avatar import project as P
    errors=[]
    try: shape(job.get('construction_source')); acceptance(job.get('acceptance'))
    except P.ProjectError as exc: return [str(exc)]
    if not isinstance(receipt,dict): return ['normal diagnostic receipt missing']
    for key,want in dict(schema='af-normal-surface-receipt/1',operation_id=job.get('operation_id'),action=job.get('action'),lineage_id=job.get('lineage_id'),derivation=DERIVATION,construction_source=job['construction_source'],acceptance=job['acceptance'],acceptance_gate=False,candidate=None,scene_saved=False).items():
        if key not in receipt or receipt[key]!=want or (key in ('acceptance_gate','scene_saved') and receipt[key] is not False): errors.append('diagnostic receipt differs: '+key)
    if not all(job.get(k) for k in ('operation_id','action','lineage_id')): errors.append('missing diagnostic operation identity')
    outputs=receipt.get('outputs')
    if not isinstance(outputs,dict) or set(outputs)!= {'normal','coverage','report'}: return errors+['exact diagnostic outputs required']
    paths={}
    for role in outputs:
        path,bad=G._artifact(outputs[role],staging,'diagnostic '+role,started); errors+=bad
        if path: paths[role]=path
    expected={'normal.png','coverage.json','report.json','receipt.json'}
    files={str(p.relative_to(staging)).replace('\\','/') for p in Path(staging).rglob('*') if p.is_file()}
    if files-expected: errors.append('diagnostic wrote unsupported outputs: '+str(sorted(files-expected)))
    if len(paths)!=3:return errors
    if any(paths[k].name!={'normal':'normal.png','coverage':'coverage.json','report':'report.json'}[k] for k in paths): errors.append('wrong diagnostic output names')
    pin=receipt.get('job') or {}; jobpath=Path(str(pin.get('path','')))
    try:
        if G._sha_file(jobpath)!=pin.get('sha256') or json.loads(jobpath.read_text('utf-8'))!=job: errors.append('diagnostic job file changed or is foreign')
        report=json.loads(paths['report'].read_text('utf-8')); coverage=json.loads(paths['coverage'].read_text('utf-8'))
        png_head=paths['normal'].read_bytes()[:26]
        if len(png_head)<26 or png_head[:8]!=b'\x89PNG\r\n\x1a\n' or png_head[24]!=8 or png_head[25] not in (2,6):
            return errors+['normal PNG must be 8-bit RGB/RGBA']
        from PIL import Image
        with Image.open(paths['normal']) as image:
            if image.format!='PNG' or image.size!=(job['acceptance']['normal_surface']['resolution'],)*2: errors.append('normal PNG dimensions/format mismatch')
    except (OSError,ValueError,TypeError) as exc: return errors+['unreadable diagnostic evidence: '+str(exc)]
    for k,v in dict(schema='af-normal-surface-report/1',acceptance_gate=False,construction_source=job['construction_source'],settings=job['acceptance']['normal_surface'],scene_saved=False,candidate=None,original_materials_unchanged=True).items():
        if k not in report or report[k]!=v: errors.append('diagnostic report differs: '+k)
    for role in ('source','target'):
        bound=job['construction_source'][role]
        # Canonical stamps may store paths relative to the bound repository.
        src=Path(bound['path'])
        if not src.is_absolute():
            root=Path(job.get('repo_root') or Path(__file__).resolve().parents[2])
            src=root/src
        try:
            if G._sha_file(src)!=bound['sha256'] or report.get(role+'_postflight_sha256')!=bound['sha256']: errors.append(role+' input changed')
        except OSError: errors.append(role+' input unavailable for rehash')
    normal_report=report.get('normal') or {}
    if {k:normal_report.get(k) for k in ('path','sha256')}!=outputs['normal'] or report.get('coverage')!=outputs['coverage']: errors.append('report output binding differs')
    size=job['acceptance']['normal_surface']['resolution']
    if normal_report.get('png_header')!=dict(width=size,height=size,bit_depth=8,color_type=png_head[25]): errors.append('report PNG header differs')
    launch=report.get('launcher_binding') or {}
    if launch.get('path')!=pin.get('path') or launch.get('sha256')!=pin.get('sha256'): errors.append('report launcher job differs')
    preservation=report.get('geometry_uv_corner_normal_preservation')
    if not isinstance(preservation,dict) or set(preservation)!= {'NS_source','NS_target'} or any(v.get('exactly_preserved') is not True for v in preservation.values() if isinstance(v,dict)) or any(not isinstance(v,dict) for v in preservation.values()): errors.append('original surface preservation unproven')
    if coverage.get('schema')!='af-normal-surface-coverage/1' or coverage.get('acceptance_gate') is not False or coverage.get('correct_surface_correspondence')!='UNVERIFIED' or coverage.get('padding')!='NONE': errors.append('coverage overclaims diagnostic scope')
    allowed={'DIAGNOSTIC_COVERAGE_OBSERVED','DIAGNOSTIC_MISSES_OR_AMBIGUITY'}
    if receipt.get('status') not in allowed or receipt.get('status')!=report.get('status') or report.get('status')!=coverage.get('status'): errors.append('diagnostic status mismatch')
    errors += preservation_problems(preservation)
    errors += coverage_problems(coverage, job['acceptance']['normal_surface']['resolution'], paths['normal'])
    return errors


def coverage_problems(c, size, normal_path=None):
    """Recompute mask partitions/counts; a reported hit is not correspondence."""
    import base64
    import zlib
    import numpy as np
    errors=[]; masks={}; names=('interior','partial_footprint','hit','miss','ambiguous','invalid_normal_on_hit')
    try:
        need(c['shape']==[size,size] and c['atlas_texels']==size*size,'coverage dimensions mismatch')
        need(set(c['masks'])==set(names),'coverage masks missing/extra')
        length=(size*size+7)//8
        for k in names:
            d=c['masks'][k]
            need(d['shape']==[size,size] and d['encoding']=='zlib-base64-packbits-big-row-major','invalid mask shape/encoding')
            packed=base64.b64decode(d['data'],validate=True); dec=zlib.decompressobj()
            data=dec.decompress(packed,length+1)
            need(len(data)==length and dec.eof and not dec.unused_data,'invalid/bloated mask data')
            masks[k]=np.unpackbits(np.frombuffer(data,dtype=np.uint8))[:size*size].astype(bool)
        i,h,m,a,b,partial=(masks[k] for k in ('interior','hit','miss','ambiguous','invalid_normal_on_hit','partial_footprint'))
        need(not np.any((h&m)|(h&a)|(m&a)) and np.array_equal(i,h|m|a),'coverage partition differs')
        need(not np.any(b&~h) and not np.any(i&partial),'invalid coverage subsets')
        if normal_path is not None:
            from PIL import Image
            with Image.open(normal_path) as image:
                pixels=np.asarray(image.convert('RGB'),dtype=np.float32)[::-1].reshape(-1,3)/255.0
            lengths=np.linalg.norm(2*pixels-1,axis=1)
            need(np.array_equal(b,h & ((lengths<.95)|(lengths>1.05))),'normal PNG differs from invalid-normal mask')
        counts={'covered_interior_texels':i.sum(),'confirmed_hit_texels':h.sum(),'miss_texels':m.sum(),'ambiguous_hit_texels':a.sum(),'invalid_normal_on_hit_texels':b.sum(),'partial_footprint_texels':partial.sum()}
        need(i.sum()>0,'no covered interior')
        for k,v in counts.items(): need(type(c[k]) is int and c[k]==int(v),'mask count differs: '+k)
        fraction=c['confirmed_hit_fraction_of_interior']
        need(type(fraction) in (float,int) and math.isfinite(fraction) and abs(fraction-float(h.sum()/i.sum()))<1e-12,'hit fraction differs')
        status='DIAGNOSTIC_MISSES_OR_AMBIGUITY' if m.any() or a.any() or b.any() else 'DIAGNOSTIC_COVERAGE_OBSERVED'
        need(c['status']==status,'coverage status overclaims masks')
    except (KeyError,ValueError,TypeError,zlib.error) as exc: errors.append('malformed coverage: '+str(exc))
    except Exception as exc:
        from factory.avatar.project import ProjectError
        if not isinstance(exc,ProjectError): raise
        errors.append(str(exc))
    return errors


def preservation_problems(rows):
    arrays={'positions','loop_vertices','polygon_loop_start','polygon_loop_total','polygon_material_index','polygon_use_smooth','corner_normals','matrix_world'}
    problems=[]
    if not isinstance(rows,dict):return ['preservation rows missing']
    for name,row in rows.items():
        try:
            need(isinstance(row,dict),'invalid preservation row')
            before,after=row['before'],row['after']
            for snapshot in (before,after):
                counts=snapshot['counts']
                need(set(counts)=={'vertices','loops','polygons','uv_layers'} and all(type(v) is int and v>0 for v in counts.values()),'invalid measured counts')
                need(counts['loops']==3*counts['polygons'] and counts['uv_layers']==1,'triangle snapshot required')
                need(set(snapshot['arrays_sha256'])==arrays and all(re.fullmatch('[0-9a-f]{64}',str(v)) for v in snapshot['arrays_sha256'].values()),'raw array hashes missing')
                need(set(snapshot['uv_sha256'])=={'UVMap'} and re.fullmatch('[0-9a-f]{64}',str(snapshot['uv_sha256']['UVMap'])),'UV hashes missing')
                need(snapshot['uv_active']=='UVMap' and snapshot['uv_render']==['UVMap'],'UV selectors changed')
                need(snapshot['custom_normal']==dict(name='custom_normal',type='FLOAT_VECTOR',domain='POINT',length=counts['vertices']) and snapshot['has_custom_normals'] is True,'full precision vertex storage missing')
            need(json.dumps(before,sort_keys=True,allow_nan=False)==json.dumps(after,sort_keys=True,allow_nan=False),'surface hashes changed')
            need(row['array_equality']=={k:True for k in arrays} and all(v is True for v in row['array_equality'].values()),'array equality claim differs')
            for key in ('uv_preserved','geometry_preserved','normal_vectors_preserved','normal_storage_preserved','exactly_preserved'):
                need(row[key] is True,'preservation flag differs')
            delta=row['normal_delta']
            need(delta['comparable'] is True and all(type(delta[k]) in (int,float) and delta[k]==0 for k in ('max_vector_error','p99_vector_error','changed_corners','corners_over_2e4')),'normal deltas differ')
        except (KeyError,TypeError,ValueError) as exc: problems.append(name+': malformed preservation '+str(exc))
        except Exception as exc:
            from factory.avatar.project import ProjectError
            if not isinstance(exc,ProjectError):raise
            problems.append(name+': '+str(exc))
    return problems
