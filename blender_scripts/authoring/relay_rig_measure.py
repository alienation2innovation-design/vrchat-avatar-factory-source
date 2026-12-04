"""Read-only Relay rig profile preparation. No rig, model save or runtime verdict."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import Counter

import numpy as np

REPO=Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))
from blender_scripts.authoring import relay_rig as rig
from factory.preserve.distance import closest_point_on_triangles
from factory.supervisor.lease import assert_inherited_transaction

STAGE='relay_rig_measure'
DIGITS=('Thumb','Index','Middle','Ring','Little')
SIDES=('Left','Right')
TO_BLENDER=np.array([[1.,0,0,0],[0,0,-1.,0],[0,1.,0,0],[0,0,0,1.]])


class Refused(RuntimeError):pass


def need(ok,message):
    if not ok:raise Refused(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_pin(root,pin):
    rig._pin(pin)
    p=Path(pin['path']);p=p.resolve() if p.is_absolute() else (Path(root)/p).resolve()
    need(p.is_file() and sha(p)==pin['sha256'],'bound file missing/changed: '+str(p))
    return p


def write_new(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False);f.write('\n')


def matrix(value):
    m=np.asarray(value,float)
    need(m.shape==(4,4) and np.isfinite(m).all() and np.array_equal(m[3],[0,0,0,1]),'finite affine matrix required')
    gram=m[:3,:3].T@m[:3,:3];scale=np.trace(gram)/3
    need(scale>1e-16 and np.allclose(gram,np.eye(3)*scale,rtol=1e-8,atol=1e-12),'similarity transform required')
    return m


def points(value,transform):
    p=np.asarray(value,float);m=matrix(transform)
    need(p.shape[-1:]==(3,) and np.isfinite(p).all(),'finite XYZ required')
    return p@m[:3,:3].T+m[:3,3]


def _surface(v,f,n=None):
    v=np.asarray(v,float);f=np.asarray(f)
    need(v.ndim==2 and v.shape[1]==3 and len(v)>0 and np.isfinite(v).all(),'finite source positions required')
    need(f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.dtype.kind in 'iu'
         and f.min()>=0 and f.max()<len(v),'valid source triangles required')
    tri=v[f];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    need(np.isfinite(area).all() and np.all(area>0),'degenerate source support triangles')
    if n is not None:
        n=np.asarray(n,float);need(n.shape==v.shape and np.isfinite(n).all(),'finite source vertex normals required')
    return v,f,n


def vector(value):
    a=np.asarray(value)
    need(a.shape==(3,) and a.dtype.kind in 'fiu' and np.isfinite(a).all(),'finite numeric XYZ required')
    return a.astype(float)


def nearest_support(v,f,n,point,*,max_distance):
    """Exact closest over the given domain. Viewer surface strings are not used."""
    v,f,n=_surface(v,f,n);q=vector(point)
    need(type(max_distance) in (float,int) and 0<max_distance<=.1,'explicit bounded source attribution distance required')
    closest,bary=closest_point_on_triangles(np.broadcast_to(q,(len(f),3)),v[f])
    distances=np.linalg.norm(closest-q,axis=1);i=int(np.argmin(distances))
    need(float(distances[i])<=max_distance,'source pick exceeds attribution distance')
    normal=rig._unit(bary[i]@n[f[i]],'source support normal')
    return {'triangle':i,'vertices':f[i].tolist(),'barycentrics':bary[i].tolist(),
      'point':closest[i].tolist(),'normal':normal.tolist(),'distance':float(distances[i]),
      'distance_limit':float(max_distance),'status':'NEAREST_SURFACE_ATTRIBUTION_NOT_ANATOMY_PROOF'}


def center_station(v,f,station,*,axis,axis_bounds):
    """Finite original triangle ray hits; outer-hit midpoint is an authored choice."""
    v,f,_=_surface(v,f);q=vector(station);bounds=np.asarray(axis_bounds,float)
    need(type(axis)is int and axis in (0,1,2) and bounds.shape==(2,) and np.isfinite(bounds).all()
         and bounds[0]<bounds[1],'explicit ray axis and enclosing interval required')
    other=[i for i in range(3) if i!=axis];tri=v[f];a=tri[:,0,other];b=tri[:,1,other]-a;c=tri[:,2,other]-a
    d=q[other]-a;det=b[:,0]*c[:,1]-b[:,1]*c[:,0];valid=det!=0
    u=np.zeros(len(f));w=np.zeros(len(f))
    u[valid]=(d[valid,0]*c[valid,1]-d[valid,1]*c[valid,0])/det[valid]
    w[valid]=(b[valid,0]*d[valid,1]-b[valid,1]*d[valid,0])/det[valid]
    bary=np.column_stack((1-u-w,u,w));hit=np.einsum('ij,ijk->ik',bary,tri)
    ids=np.flatnonzero(valid & (bary.min(1)>=-1e-12) & (hit[:,axis]>=bounds[0]) & (hit[:,axis]<=bounds[1]))
    ids=ids[np.argsort(hit[ids,axis],kind='stable')];unique=[]
    for i in ids:
        if not unique or abs(hit[i,axis]-hit[unique[-1],axis])>1e-10:unique.append(int(i))
    need(len(unique)>=2,'station has fewer than two distinct source surface hits')
    first,last=unique[0],unique[-1];center=(hit[first]+hit[last])/2
    return {'point':center.tolist(),'axis':axis,'axis_bounds':bounds.tolist(),'unique_hits':len(unique),
      'outer_hits':[{'triangle':i,'vertices':f[i].tolist(),'barycentrics':bary[i].tolist(),'point':hit[i].tolist()} for i in (first,last)],
      'status':'AUTHORED_OUTER_HIT_MIDPOINT_NOT_ANATOMICAL_PROOF'}


def transform_joint_proposal(proposal,body_matrix,hand_matrices):
    need(set(hand_matrices)==set(SIDES),'independent bilateral donor matrices required')
    need(proposal.get('schema')=='relay-finite-joint-input-proposal/1','unsupported joint proposal')
    rows=proposal['proposed_body_and_donor_pivots'];names=[r['name'] for r in rows]
    need(len(names)==len(set(names)),'duplicate proposed joints')
    donor={digit+part for digit in DIGITS for part in ('Proximal','Intermediate','Distal')}
    need(donor<=set(names),'five independently measured donor chains required')
    result={}
    for row in rows:
        if row['name'] in donor:
            for side in SIDES:result[side+row['name']]=points(row['raw_xyz'],hand_matrices[side]).tolist()
        else:result[row['name']]=points(row['raw_xyz'],body_matrix).tolist()
    return result


def _ids(value,count,label,*,empty=False):
    need(isinstance(value,list) and (value or empty) and all(type(x)is int and 0<=x<count for x in value)
         and len(value)==len(set(value)),label+' invalid/duplicate IDs')
    return np.asarray(value,np.int64)


def mapped_hand(snapshot,record,old_to_new):
    lookup=np.asarray(old_to_new)
    need(lookup.ndim==1 and len(lookup)>0 and lookup.dtype.kind in 'iu' and lookup.min()>=-1
         and lookup.max()<len(snapshot['positions']),'invalid compaction map')
    used=lookup[lookup>=0]
    need(len(used)==len(snapshot['positions']) and np.array_equal(np.sort(used),np.arange(len(used))),'compaction must cover final rows bijectively')
    fids=_ids(record['final_face_ids'],len(snapshot['polygon_loop_start']),'donor final faces')
    raw=np.asarray(record['precompaction_triangles'])
    need(raw.shape==(len(fids),3) and raw.dtype.kind in 'iu' and raw.min()>=0 and raw.max()<len(lookup),'invalid precompaction donor triangle')
    need(np.all(lookup[raw]>=0),'donor face contains removed compaction row')
    starts=np.asarray(snapshot['polygon_loop_start'])[fids]
    need(np.all(np.asarray(snapshot['polygon_loop_total'])[fids]==3),'donor final faces must be triangles')
    actual=np.asarray(snapshot['loop_vertices'])[starts[:,None]+np.arange(3)]
    need(np.array_equal(actual,lookup[raw]),'donor mapping differs from final oriented triangles')
    allids=_ids(record['precompaction_vertex_ids'],len(lookup),'donor vertices')
    need(set(raw.reshape(-1))<=set(allids),'donor face escapes declared vertex range')
    source=record['source_target_face_ids']
    need(isinstance(source,list) and len(source)==len(raw) and all(type(x)is int and x>=-1 for x in source),'donor source face map invalid')
    moved=_ids(record['transition_modified_precompaction_vertices'],len(lookup),'transition vertices',empty=True)
    need(set(moved)<=set(allids),'modified transition escapes donor')
    return fids,raw,lookup[allids][lookup[allids]>=0],moved


def map_palm_support(snapshot,record,old_to_new,source_face,world_point,*,max_distance):
    fids,raw,_,moved=mapped_hand(snapshot,record,old_to_new)
    at=np.flatnonzero(np.asarray(record['source_target_face_ids'])==source_face)
    need(len(at)>0 and not np.isin(raw[at],moved).any(),'palm source face unavailable or modified at wrist')
    starts=np.asarray(snapshot['polygon_loop_start'])[fids[at]];corners=starts[:,None]+np.arange(3)
    local=np.asarray(snapshot['positions'])[np.asarray(snapshot['loop_vertices'])[corners]]
    world=points(local,snapshot['matrix_world']);m=matrix(snapshot['matrix_world'])
    normals=np.asarray(snapshot['corner_normals'])[corners]@np.linalg.inv(m[:3,:3])
    # A local soup preserves exact per-corner normals even at split render rows.
    support=nearest_support(world.reshape(-1,3),np.arange(len(at)*3).reshape(-1,3),normals.reshape(-1,3),world_point,max_distance=max_distance)
    fid=int(fids[at[support['triangle']]])
    return {'support':{'object':'Relay_Body','triangle':fid,'barycentrics':support['barycentrics']},
      'point':support['point'],'normal':support['normal'],'distance':support['distance'],'original_donor_target_triangle':source_face}


def build_bones(heads,terminal_tails,rolls,palms,anterior,contract):
    """No absent joint/tip is borrowed or mirrored; incomplete output is diagnostic."""
    required=contract['core_bones']['required']+list(rig.FIN_NAMES)
    parents=dict(contract['core_bones']['ancestry']['descendant_of']);parents.update({n:'Head' for n in rig.FIN_NAMES});parents['Hips']=None
    child={'Hips':'Spine','Spine':'Chest','Chest':'UpperChest','UpperChest':'Neck','Neck':'Head'}
    for side in SIDES:
        for a,b in (('Shoulder','UpperArm'),('UpperArm','LowerArm'),('LowerArm','Hand'),('UpperLeg','LowerLeg'),('LowerLeg','Foot'),('Foot','Toes')):child[side+a]=side+b
        for digit in DIGITS:
            child[side+digit+'Proximal']=side+digit+'Intermediate';child[side+digit+'Intermediate']=side+digit+'Distal'
    need(set(heads)<=set(required) and set(terminal_tails)<=set(required)-set(child)
         and set(rolls)<=set(required),'unknown or nonterminal authored bone override')
    result={};missing=[]
    for name in required:
        head=heads.get(name);tail=heads.get(child[name]) if name in child else terminal_tails.get(name)
        if head is None:missing.append(name+'.head')
        if tail is None:missing.append(name+'.tail')
        ref=rolls.get(name,anterior)
        side=next((s for s in SIDES if name.startswith(s)),None)
        if side and (name==side+'LowerArm' or any(name.startswith(side+d) for d in DIGITS)):
            if side not in palms:missing.append(name+'.palm_frame');ref=None
            else:ref=palms[side]['normal']
        if head is None or tail is None or ref is None:continue
        rig.bone_frame(head,tail,list(ref))
        result[name]={'head':list(head),'tail':list(tail),'roll_reference':list(ref),'parent':parents[name],
                      'connect':False,'deform':name!='Jaw','status':'PROPOSED_AUTHORED'}
    return result,sorted(set(missing))


def baseline_masks(world_positions,bones,domains,fin_masks):
    """Nearest declared segment plus its in-domain relatives; never creates weights."""
    v=np.asarray(world_positions,float);need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all(),'finite world positions required')
    count=len(v);occupied=set();masks={}
    for name,record in fin_masks.items():
        need(name in rig.FIN_NAMES and name in bones,'foreign fin ownership')
        ids=_ids(record['vertices'],count,'fin ownership');excluded=_ids(record['excluded_head_hair_vertices'],count,'head/hair exclusion')
        need(not set(ids)&set(excluded) and not occupied.intersection(ids),'fin ownership overlaps head/hair or other fin')
        occupied.update(map(int,ids));masks[name]=ids.tolist()
    for domain in domains.values():
        ids=_ids(domain['vertices'],count,'region vertices');names=domain['bones']
        need(isinstance(names,list) and names and len(names)==len(set(names)) and all(n in bones and bones[n]['deform'] and n not in rig.FIN_NAMES for n in names),'invalid region bones')
        need(not occupied.intersection(ids),'region ownership overlaps fin/other domain');occupied.update(map(int,ids))
        heads=np.asarray([bones[n]['head'] for n in names]);tails=np.asarray([bones[n]['tail'] for n in names]);vec=tails-heads
        norm=np.sum(vec*vec,axis=1);need(np.all(norm>0),'zero-length mask segment')
        delta=v[ids,None,:]-heads;fraction=np.clip(np.sum(delta*vec,axis=2)/norm,0,1)
        distance=np.sum((delta-fraction[:,:,None]*vec)**2,axis=2);nearest=np.argmin(distance,axis=1)
        for i,name in enumerate(names):
            family={i}|{j for j,n in enumerate(names) if bones[n]['parent']==name or bones[name]['parent']==n}
            assigned=ids[np.isin(nearest,list(family))]
            if len(assigned):masks.setdefault(name,[]).extend(assigned.tolist())
    need(occupied==set(range(count)),'region masks leave unowned vertices')
    return {k:sorted(set(v)) for k,v in masks.items()}


def bind_mesh(snapshot,shapes,masks=None,*,rigid_bone=None):
    spec={'mode':'RIGID' if rigid_bone else 'AUTO_MASKED','vertex_count':len(snapshot['positions']),
          'surface_sha256':rig.array_fingerprint(snapshot)}
    if rigid_bone:spec['bone']=rigid_bone
    else:spec['allowed_vertices']=masks
    if shapes is not None:spec['shape_keys_sha256']=rig.array_fingerprint(shapes)
    rig.bind_shape_keys(shapes,snapshot['positions'],spec)
    return spec


def fin_component(v,f,base,tip,seed_vertex,*,radial_limit=None,base_margin,
                  end_margin=None,side_plane_min=None,side_plane_max=None,depth_min=None,depth_max=None):
    """A clipped connected surface proposal, never a confirmed fin extraction."""
    v,f,_=_surface(v,f);base=vector(base);tip=vector(tip);axis=rig._unit(tip-base,'fin direction')
    need(type(seed_vertex)is int and 0<=seed_vertex<len(v),'fin seed unavailable')
    if end_margin is None:end_margin=base_margin
    need(all(type(x) in (int,float) and np.isfinite(x) and 0<=x<=.05 for x in (base_margin,end_margin)),
         'bounded explicit fin end margins required')
    delta=v-base;along=delta@axis;radial=np.linalg.norm(delta-along[:,None]*axis,axis=1)
    allowed=(along>=-base_margin)&(along<=np.linalg.norm(tip-base)+end_margin)
    limits=(side_plane_min,side_plane_max,depth_min,depth_max)
    if radial_limit is not None:
        need(type(radial_limit) in (int,float) and 0<radial_limit<=.2 and all(x is None for x in limits),
             'cylinder and measured box are exclusive')
        allowed &= radial<=radial_limit
        envelope={'kind':'CYLINDER','radial_limit':radial_limit,'base_margin':base_margin,'end_margin':end_margin}
    else:
        need(all(type(x) in (int,float) and np.isfinite(x) and abs(x)<=.2 for x in limits)
             and side_plane_min<0<side_plane_max and depth_min<0<depth_max,'bounded explicit measured box required')
        transverse=rig._unit(np.cross([1.,0,0],axis),'fin transverse direction')
        depth=np.cross(axis,transverse)
        across=delta@transverse;through=delta@depth
        allowed &= (across>=side_plane_min)&(across<=side_plane_max)&(through>=depth_min)&(through<=depth_max)
        envelope={'kind':'MEASURED_AXIS_BOX','base_margin':base_margin,'end_margin':end_margin,
          'side_plane_min':side_plane_min,'side_plane_max':side_plane_max,'depth_min':depth_min,'depth_max':depth_max}
    need(allowed[seed_vertex],'fin seed outside declared envelope')
    # Exact position adjacency joins normal/UV wedges, but never nearby hair.
    _,labels=np.unique(v,axis=0,return_inverse=True);adj={}
    for tri in f[np.all(allowed[f],axis=1)]:
        nodes=labels[tri].tolist()
        for a,b in ((nodes[0],nodes[1]),(nodes[1],nodes[2]),(nodes[2],nodes[0])):
            adj.setdefault(a,set()).add(b);adj.setdefault(b,set()).add(a)
    seed=int(labels[seed_vertex]);need(seed in adj,'fin seed has no retained connected triangles')
    reached={seed};pending=[seed]
    while pending:
        for neighbor in adj[pending.pop()]-reached:reached.add(neighbor);pending.append(neighbor)
    ids=np.flatnonzero(allowed & np.isin(labels,list(reached)));faces=np.flatnonzero(np.all(np.isin(f,ids),axis=1))
    return {'vertices':ids.tolist(),'complete_faces':faces.tolist(),'base':base.tolist(),'tip':tip.tolist(),'envelope':envelope,
      'bounds':[v[ids].min(0).tolist(),v[ids].max(0).tolist()],
      'status':'CONNECTED_CLIPPED_PROPOSAL_REQUIRES_INSPECTION','acceptance_gate':False,
      'limitations':['Connected adjacent hair is not automatically distinguishable. Inspect this exact proposed set and declare head/hair exclusions before rigging.']}


def _fin_key(point):return np.asarray(point,dtype='<f4').tobytes().hex()


def _fin_triangle_hash(v,faces):
    signatures=[]
    for face in faces:
        keys=tuple(_fin_key(v[i]) for i in face)
        signatures.append('|'.join(min(keys,keys[1:]+keys[:1],keys[2:]+keys[:2])))
    return hashlib.sha256('\n'.join(sorted(signatures)).encode()).hexdigest()


def fin_coordinate_binding(v,f,vertices):
    """Exact float32 ownership plus its incident surface, independent of row IDs.

    UV/normal wedges sharing coordinates are expected, but their multiplicities
    must match and every row must participate in the source surface. Incident
    triangles also bind the unselected side of the fin/head boundary.
    """
    v,f,_=_surface(v,f);ids=_ids(vertices,len(v),'fin selection')
    need(np.array_equal(v,np.asarray(v,dtype=np.float32).astype(float)),'exact Blender float32 coordinates required')
    need(set(ids)<=set(f.reshape(-1)),'orphan selected fin row')
    mask=np.zeros(len(v),bool);mask[ids]=True
    complete=f[np.all(mask[f],axis=1)];incident=f[np.any(mask[f],axis=1)]
    need(len(complete)>0,'fin selection has no complete triangles')
    counts=Counter(_fin_key(v[i]) for i in ids)
    # Ownership cannot select only some wedges at the same position.
    all_counts=Counter(_fin_key(x) for x in v)
    need(all(all_counts[k]==count for k,count in counts.items()),'ambiguous partial coordinate ownership')
    return {'schema':'af-fin-coordinate-binding/1','coordinate_counts':dict(sorted(counts.items())),
      'complete_triangles':len(complete),'incident_triangles':len(incident),
      'complete_sha256':_fin_triangle_hash(v,complete),'incident_sha256':_fin_triangle_hash(v,incident)}


def map_fin_coordinate_binding(binding,v,f):
    """Derive new IDs only when selected coordinates and boundary faces match."""
    v,f,_=_surface(v,f)
    need(isinstance(binding,dict) and binding.get('schema')=='af-fin-coordinate-binding/1'
         and isinstance(binding.get('coordinate_counts'),dict) and binding['coordinate_counts'],'exact fin coordinate binding required')
    wanted=binding['coordinate_counts'];ids=[i for i,p in enumerate(v) if _fin_key(p) in wanted]
    need(ids and fin_coordinate_binding(v,f,ids)==binding,'fin coordinate multiplicity or oriented topology changed')
    return ids


def load_fin_rebind(declaration,repo_root,source_target,bindings):
    """Read the exact technical inspection; a historical row ID grants no scope."""
    need(set(declaration)=={'schema','proposal','inspection'} and declaration['schema']=='af-relay-fin-rebind/1',
         'exact fin rebind declaration required')
    def read(row):
        path=read_pin(repo_root,row);bindings.append({'path':str(path),'sha256':row['sha256']})
        return json.loads(path.read_text('utf-8'))
    proposal=read(declaration['proposal']);inspection=read(declaration['inspection'])
    need(proposal.get('schema')=='relay-fin-complete-proposal/1' and proposal.get('product')=='relay'
         and proposal.get('lineage_id')=='relay-v1' and proposal.get('acceptance_gate') is False
         and set(proposal.get('proposals',{}))==set(SIDES),'foreign fin proposal')
    target=read_pin(repo_root,proposal['source_target'])
    need(target==Path(source_target[0]).resolve() and proposal['source_target']['sha256']==source_target[1],
         'fin proposal target differs from hand source')
    bindings.append({'path':str(target),'sha256':source_target[1]})
    for k in ('source_measurements','fit_proposal'):read(proposal[k])
    diagnostic=read_pin(repo_root,proposal['diagnostic_candidate'])
    bindings.append({'path':str(diagnostic),'sha256':proposal['diagnostic_candidate']['sha256']})
    need(set(inspection)=={'schema','status','reviewer','candidate','proposal','live_selection','captures',
         'observations','limitations','aesthetic_approval','runtime_verified','model_saved'},
         'exact technical fin inspection fields required')
    need(inspection['schema']=='af-relay-fin-live-inspection/1' and inspection['status']=='INSPECTED_TECHNICAL_SELECTION'
         and isinstance(inspection['reviewer'],str) and inspection['reviewer'].strip()
         and all(inspection[k] is False for k in ('aesthetic_approval','runtime_verified','model_saved')),
         'technical fin selection inspection required')
    need(inspection['proposal']==declaration['proposal'] and inspection['candidate']==proposal['diagnostic_candidate'],
         'inspection names another proposal/candidate')
    # The reviewer's observations remain attributed prose, not anatomy labels
    # inferred by the geometry selector or a stronger aesthetic/runtime verdict.
    need(all(isinstance(inspection[k],list) and inspection[k]
         and all(isinstance(x,str) and x.strip() for x in inspection[k]) for k in ('observations','limitations')),
         'technical inspection observations and limitations required')
    need(isinstance(inspection['captures'],list) and len(inspection['captures'])==4,
         'four live inspection captures required')
    capture_paths=set();capture_hashes=set()
    for row in inspection['captures']:
        path=read_pin(repo_root,row);need(path.suffix.lower() in ('.png','.jpg','.jpeg'),'inspection image required')
        need(path not in capture_paths and row['sha256'] not in capture_hashes,'repeated inspection capture')
        capture_paths.add(path);capture_hashes.add(row['sha256'])
        bindings.append({'path':str(path),'sha256':row['sha256']})
    selected=read(inspection['live_selection'])
    need(selected.get('schema')=='relay-fin-selection-diagnostic/1'
         and selected.get('candidate')==inspection['candidate'] and selected.get('proposal')==declaration['proposal']
         and selected.get('acceptance_gate') is False and selected.get('model_saved') is False
         and set(selected.get('proposals',{}))==set(SIDES),'foreign live fin selection receipt')
    for side in SIDES:
        row=selected['proposals'][side];source=proposal['proposals'][side]
        need(row.get('source_coordinate_and_oriented_face_match') is True
             and row.get('source_target_vertex_ids_are_not_final_ids') is True
             and len(row.get('vertices',[]))==source['vertex_rows']
             and len(row.get('complete_faces',[]))==source['complete_triangle_count'],
             'live source-coordinate selection was not verified')
    return {'proposal':proposal,'inspection':inspection,'selection':selected}


def rebind_inspected_fins(record,source_v,source_f,body,measurement,limits,derived):
    """Transfer only unchanged inspected fin geometry; recompute every final ID."""
    proposal=record['proposal'];confirmed={};all_ids=set()
    positions=np.asarray(body['positions']);faces=np.asarray(body['loop_vertices']).reshape(-1,3)
    for side in SIDES:
        row=proposal['proposals'][side];fin=measurement['fin_points'][side]
        need(limits[side]==proposal['limits'],'current fin envelope differs from inspected proposal')
        need(all(np.allclose(vector(row[k]),vector(fin[k]),rtol=0,atol=1e-12) for k in ('base','mid','tip')),
             'current source fin picks differ from inspected proposal')
        seed=int(np.argmin(np.linalg.norm(source_v-fin['mid'],axis=1)))
        actual=fin_component(source_v,source_f,fin['base'],fin['tip'],seed,**limits[side])
        need(actual['vertices']==row['source_target_vertex_ids']
             and actual['complete_faces']==row['source_target_complete_face_ids'],'source fin selection changed')
        binding=fin_coordinate_binding(source_v,source_f,actual['vertices'])
        need(binding['complete_sha256']==row['selected_oriented_triangle_sha256']
             and len(actual['vertices'])==row['vertex_rows']
             and binding['complete_triangles']==row['complete_triangle_count']
             and len(binding['coordinate_counts'])==row['unique_position_count']
             and set(binding['coordinate_counts'])=={_fin_key(p) for p in row['unique_coordinates']},
             'inspected coordinates/topology contradict source')
        ids=map_fin_coordinate_binding(binding,positions,faces);name=side+'ReceiverFin'
        need(ids==derived[name]['vertices'],'final connected fin proposal differs from exact source ownership')
        need(not all_ids.intersection(ids),'bilateral fin overlap');all_ids.update(ids)
        confirmed[name]={'vertices':ids,'review_status':'INSPECTED_TECHNICAL_SELECTION',
          'evidence':record['inspection']['reviewer']+'; exact source-coordinate transfer from inspected diagnostic candidate',
          'inspection_candidate':record['inspection']['candidate'],'coordinate_binding':binding}
    # Existing mask consumer calls this field head/hair; explicitly preserve its
    # actual meaning here: every unselected vertex at head height, not a labeler.
    excluded=np.flatnonzero((positions[:,2]>=.80)&~np.isin(np.arange(len(positions)),list(all_ids))).tolist()
    need(excluded,'geometric head-level complement missing')
    for row in confirmed.values():
        row.update(excluded_head_hair_vertices=excluded,
          exclusion_semantics='GEOMETRIC_HEAD_LEVEL_COMPLEMENT_Z_GE_0.80_NOT_ANATOMICAL_CLASSIFICATION',
          final_scene_binding='CURRENT_MEASUREMENT_INPUT_SCENE',acceptance_gate=False)
    return confirmed


def load_inputs(job,job_path,repo_root):
    need(job.get('derivation')=='READ_ONLY' and job.get('avatar_id',job.get('product'))=='relay'
         and job.get('lineage_id')=='relay-v1','Relay read-only measurement job required')
    jp=Path(job_path).resolve();need(jp.is_file() and json.loads(jp.read_text('utf-8'))==job,'job differs from bound file')
    need('acceptance' in job and job['acceptance'] is None,'READ_ONLY acceptance must be null')
    need('rig_measure' in job,'top-level rig_measure binding required')
    bindings=[]
    def pin(root,row):
        path=read_pin(root,row);bindings.append({'path':str(path),'sha256':row['sha256']});return path
    pp=pin(repo_root,job['rig_measure']);p=json.loads(pp.read_text('utf-8'))
    need(set(p)=={'schema','input_scene','identity_contract','joint_proposal','hand_fit','hand_receipt',
         'tip_picks','toe_picks','fin_picks','fin_limits','fin_ownership','display_tail_lengths','attribution_limits'},'exact measurement parameter fields required')
    need(p['schema']=='af-relay-rig-measure-inputs/1','unsupported measurement parameters')
    paths={k:pin(repo_root,p[k]) for k in ('input_scene','identity_contract','joint_proposal','hand_fit','hand_receipt')}
    need(paths['input_scene'].suffix.lower()=='.blend','exact final Blender scene required')
    need(paths['identity_contract']==(Path(repo_root)/'contracts/identity/relay.json').resolve(),'foreign identity contract path')
    values={k:json.loads(path.read_text('utf-8')) for k,path in paths.items() if k!='input_scene'}
    receipt=values['hand_receipt'];need(receipt.get('schema')=='af-functional-hand-receipt/1','functional hand receipt required')
    rp=paths['hand_receipt'].parent
    need(pin(rp,receipt['candidate'])==paths['input_scene'],'hand receipt names different final scene')
    for k in ('report','proof'):
        path=pin(rp,receipt[k]);values['hand_'+k]=json.loads(path.read_text('utf-8'))
        need(values['hand_'+k]['candidate']==receipt['candidate'],'hand report/proof candidate differs')
        need(values['hand_'+k].get('schema')=='af-functional-hand-'+k+'/1'
             and values['hand_'+k].get('construction_source')==receipt.get('construction_source')
             and isinstance(receipt.get('construction_source'),dict),'hand report/proof construction provenance differs')
    proposal=values['joint_proposal'];fit=values['hand_fit']
    need(proposal.get('product_id')=='relay' and proposal.get('lineage_id')=='relay-v1','foreign joint proposal')
    sources={}
    for name in ('body_source','hand_source','body_target','hand_target'):
        row=fit['assets'][name];path=pin(repo_root,{k:row[k] for k in ('path','sha256')});sources[name]=(path,row['sha256'])
    need(proposal['sources']['body']['sha256']==sources['body_source'][1]
         and proposal['sources']['donor']['sha256']==sources['hand_source'][1],'joint source differs from fit source')
    source_keys={'body_source':'source_body','hand_source':'source_hand','body_target':'target_body','hand_target':'target_hand'}
    for name,key in source_keys.items():
        need(values['hand_report']['construction_source'][key]['sha256']==sources[name][1],'final hand source differs from measured fit')
    limits=p['attribution_limits']
    need(set(limits)=={'source','donor_target'} and all(type(v) in (int,float) and 0<v<=.1 for v in limits.values()),'explicit bounded source attribution limits required')
    lengths=p['display_tail_lengths']
    need(set(lengths)=={'Head','Jaw','eyes'} and all(type(v) in (int,float) and 0<v<=.1 for v in lengths.values()),'explicit bounded display lengths required')
    need(set(p['tip_picks'])=={'Thumb','Ring'} and set(p['toe_picks'])==set(SIDES)
         and set(p['fin_picks'])==set(SIDES) and set(p['fin_limits'])==set(SIDES),'independent live pick bindings required')
    picks={}
    for digit,row in p['tip_picks'].items():picks['tip_'+digit]=json.loads(pin(repo_root,row).read_text('utf-8'))
    for side in SIDES:
        need(set(p['toe_picks'][side])=={'station','end'} and set(p['fin_picks'][side])=={'base','tip','mid'},'exact toe/fin pick roles required')
        for kind in ('toe','fin'):
            for role,row in p[kind+'_picks'][side].items():picks[kind+'_'+side+'_'+role]=json.loads(pin(repo_root,row).read_text('utf-8'))
    if isinstance(p['fin_ownership'],dict) and 'schema' in p['fin_ownership']:
        values['fin_rebind']=load_fin_rebind(p['fin_ownership'],repo_root,sources['body_target'],bindings)
    staging=Path(job['staging']);staging=staging.resolve() if staging.is_absolute() else (Path(repo_root)/staging).resolve()
    need(not staging.exists() and staging.is_relative_to((Path(repo_root)/'builds/_work').resolve()),'fresh work staging required')
    receiptpath=Path(job['receipt']);receiptpath=receiptpath.resolve() if receiptpath.is_absolute() else (Path(repo_root)/receiptpath).resolve()
    need(receiptpath==staging/'receipt.json','receipt must be staging/receipt.json')
    bindings.append({'path':str(jp),'sha256':sha(jp)})
    need(all(staging!=Path(b['path']) and staging not in Path(b['path']).parents for b in bindings),'output overlaps input')
    return {'parameters':p,'values':values,'paths':paths,'sources':sources,'picks':picks,'bindings':bindings,'staging':staging}


def _rehash(inputs):
    for binding in inputs['bindings']:read_pin(REPO,binding)


def _load_source(pin):
    from factory.dcc.relay_remesh_repair import _load
    _,_,_,a,f=_load(pin[0],pin[1],'rig measurement source')
    return a['POSITION'],f,a['NORMAL']


def _pick(row,source,mesh,limit):
    need(row.get('sha256')==source[1],'live pick names different source')
    q=row.get('hit',{}).get('position',{});need(set(q)=={'x','y','z'},'live pick XYZ missing')
    return nearest_support(*mesh,[q[k] for k in ('x','y','z')],max_distance=limit)


def measure_sources(inputs):
    """All original-source measurements in host arithmetic, no scene mutations."""
    p=inputs['parameters'];v=inputs['values'];fit=v['hand_fit'];proposal=v['joint_proposal'];limits=p['attribution_limits']
    source={name:_load_source(inputs['sources'][name]) for name in ('body_source','hand_source','hand_target')}
    body_m=TO_BLENDER@np.linalg.inv(matrix(fit['target_to_original_registration']['body']))
    raw_to_target=np.linalg.inv(matrix(fit['target_to_original_registration']['hand']))
    hand_m={};hand_target_m={}
    for side in SIDES:
        choice=fit['sides'][side]['chosen_proposal'];m=matrix(choice['matrix_donor_target_to_body_target'])
        need(type(choice['declared_reflection'])is bool and (np.linalg.det(m[:3,:3])<0)==choice['declared_reflection'],'hand reflection differs from declaration')
        hand_target_m[side]=TO_BLENDER@m;hand_m[side]=hand_target_m[side]@raw_to_target
    heads=transform_joint_proposal(proposal,body_m,hand_m);tails={};support={};fin_points={}
    for digit in DIGITS:
        mesh=source['hand_source']
        if digit in ('Thumb','Ring'):pick=_pick(inputs['picks']['tip_'+digit],inputs['sources']['hand_source'],mesh,limits['source'])
        else:
            candidates=[r for r in proposal['supports'] if r['id']=='donor-right-'+digit.lower()+'-tip']
            need(len(candidates)==1,'missing independent donor endpoint')
            pick=nearest_support(*mesh,candidates[0]['raw_xyz'],max_distance=limits['source'])
        depth=center_station(mesh[0],mesh[1],pick['point'],axis=2,axis_bounds=[float(mesh[0][:,2].min()),float(mesh[0][:,2].max())])
        support['tip_'+digit]={'surface':pick,'depth':depth}
        for side in SIDES:tails[side+digit+'Distal']=points(depth['point'],hand_m[side]).tolist()
    mesh=source['body_source']
    for side in SIDES:
        bounds=[0.,float(mesh[0][:,0].max())] if side=='Left' else [float(mesh[0][:,0].min()),0.]
        for role in ('station','end'):
            pick=_pick(inputs['picks']['toe_'+side+'_'+role],inputs['sources']['body_source'],mesh,limits['source'])
            center=center_station(mesh[0],mesh[1],pick['point'],axis=0,axis_bounds=bounds)
            support['toe_'+side+'_'+role]={'surface':pick,'center':center}
            (heads if role=='station' else tails)[side+'Toes']=points(center['point'],body_m).tolist()
        fin_points[side]={}
        for role in ('base','tip','mid'):
            pick=_pick(inputs['picks']['fin_'+side+'_'+role],inputs['sources']['body_source'],mesh,limits['source'])
            support['fin_'+side+'_'+role]=pick;fin_points[side][role]=points(pick['point'],body_m).tolist()
        # Later independent live picks supersede only this explicitly named fin
        # pivot, never silently move any shoulder/elbow/leg/body joint.
        heads[side+'ReceiverFin']=fin_points[side]['base'];tails[side+'ReceiverFin']=fin_points[side]['tip']
        tails[side+'Hand']=heads[side+'MiddleProximal']
    palms=[r for r in proposal['supports'] if r['id']=='donor-right-palm-center-confirmation']
    need(len(palms)==1,'independent donor palm source missing')
    raw=nearest_support(*source['hand_source'],palms[0]['raw_xyz'],max_distance=limits['source'])
    target=nearest_support(*source['hand_target'],points(raw['point'],raw_to_target),max_distance=limits['donor_target'])
    expected=rig._unit(np.linalg.inv(raw_to_target[:3,:3]).T@raw['normal'],'transformed raw palm normal')
    need(np.dot(expected,target['normal'])>0,'target palm is on opposite-facing surface')
    support['palm']={'original':raw,'remesh':target,'normal_dot':float(np.dot(expected,target['normal']))}
    return {'heads':heads,'tails':tails,'source_support':support,'fin_points':fin_points,'hand_target_matrices':hand_target_m,
      'body_matrix':body_m,'hand_matrices':hand_m,'target_palm':target,
      'anterior':rig._unit(body_m[:3,:3]@proposal['source_anterior_direction_raw'],'body anterior').tolist()}


def assemble_profile(inputs,measurement,snapshots,shapes,metadata):
    p=inputs['parameters'];values=inputs['values'];contract=values['identity_contract'];body=snapshots['Relay_Body']
    need(set(snapshots)==set(shapes)==set(metadata)=={'Relay_Body','Relay_LeftEye','Relay_RightEye'},'exact final three-mesh inventory required')
    need(all(np.array_equal(s['matrix_world'],np.eye(4)) for s in snapshots.values()),'current compiler output must retain identity object transforms')
    for name,snapshot in snapshots.items():
        key_binding={} if shapes[name] is None else {'shape_keys_sha256':rig.array_fingerprint(shapes[name])}
        rig.bind_shape_keys(shapes[name],snapshot['positions'],key_binding)
    mapping=values['hand_proof']['compaction']['old_to_new'];sides=values['hand_report']['sides'];palms={};hand_ids={};fin_proposals={}
    heads=dict(measurement['heads']);tails=dict(measurement['tails']);rolls={};missing=[]
    for side in SIDES:
        record=sides[side]['donor_mapping']
        need(np.array_equal(matrix(record['matrix_donor_target_to_body_target']),matrix(values['hand_fit']['sides'][side]['chosen_proposal']['matrix_donor_target_to_body_target'])),'final hand fit differs from joint transform')
        _,_,ids,_=mapped_hand(body,record,mapping);hand_ids[side]=ids
        q=points(measurement['target_palm']['point'],measurement['hand_target_matrices'][side])
        palms[side]=map_palm_support(body,record,mapping,measurement['target_palm']['triangle'],q,max_distance=2e-7)
        eye=metadata['Relay_'+side+'Eye'];head=rig._vector(eye['pivot_blender']);forward=rig._unit(eye['forward_blender'],'actual eye forward')
        heads[side+'Eye']=head.tolist();tails[side+'Eye']=(head+forward*p['display_tail_lengths']['eyes']).tolist();rolls[side+'Eye']=[0.,0.,1.]
        fin=measurement['fin_points'][side];positions=np.asarray(body['positions']);seed=int(np.argmin(np.linalg.norm(positions-fin['mid'],axis=1)))
        fin_proposals[side+'ReceiverFin']=fin_component(positions,np.asarray(body['loop_vertices']).reshape(-1,3),fin['base'],fin['tip'],seed,**p['fin_limits'][side])
        y=rig._unit(np.asarray(fin['tip'])-fin['base'],'fin axis');hinge=measurement['body_matrix'][:3,:3]@np.array([0,0,1.])
        x=rig._unit(hinge-y*np.dot(hinge,y),'projected source fin hinge');rolls[side+'ReceiverFin']=np.cross(x,y).tolist()
    need(not set(hand_ids['Left'])&set(hand_ids['Right']),'bilateral hand ownership overlaps')
    for name,direction in [('Head',np.asarray(heads['Head'])-heads['Neck']),('Jaw',measurement['anterior'])]:
        tails[name]=(np.asarray(heads[name])+rig._unit(direction,name+' display direction')*p['display_tail_lengths'][name]).tolist()
    rolls['Jaw']=rig._unit(measurement['body_matrix'][:3,:3]@np.array([0.,1.,0.]),'source up for jaw display').tolist()
    bones,bone_missing=build_bones(heads,tails,rolls,palms,measurement['anterior'],contract);missing.extend(bone_missing)
    confirmed=p['fin_ownership']
    if 'fin_rebind' in values:
        source_v,source_f,_=_load_source(inputs['sources']['body_target'])
        confirmed=rebind_inspected_fins(values['fin_rebind'],points(source_v,TO_BLENDER),source_f,
                                        body,measurement,p['fin_limits'],fin_proposals)
    if not isinstance(confirmed,dict) or set(confirmed)!=set(rig.FIN_NAMES):missing.append('confirmed_final_fin_ownership_and_head_hair_exclusions')
    report={'schema':'af-relay-rig-measure-report/1','acceptance_gate':False,'input_scene':p['input_scene'],
      'source_measurements':measurement['source_support'],'body_raw_to_final':measurement['body_matrix'].tolist(),
      'donor_raw_to_final':{s:m.tolist() for s,m in measurement['hand_matrices'].items()},'bones':bones,
      'elbow_palms':palms,'fin_proposals':fin_proposals,'unresolved':missing,
      'fin_ownership_rebinding':None if 'fin_rebind' not in values else {
          'declaration':p['fin_ownership'],'input_scene':p['input_scene'],'ownership':confirmed,
          'technical_inspection':values['fin_rebind']['inspection'],
          'review_status':'INSPECTED_TECHNICAL_SELECTION_TRANSFERRED_ONLY_BY_EXACT_SOURCE_MATCH',
          'acceptance_gate':False},
      'surface_sha256':{n:rig.array_fingerprint(s) for n,s in snapshots.items()},
      'shape_keys_sha256':{n:None if shapes[n] is None else rig.array_fingerprint(shapes[n]) for n in snapshots},
      'status':'INCOMPLETE_MEASUREMENT' if missing else 'PROFILE_READY_FOR_RIG_BASELINE_ONLY',
      'limitations':['No Blender rig, weights, motion, visual approval or runtime test is produced.',
        'Source-ray midpoints and short terminal display lengths are authored engineering choices, not measured anatomy.',
        'Influence masks are a generic nearest-declared-segment baseline inside distinct ownership domains, not deformation proof.']}
    if missing:return None,report
    for name,row in confirmed.items():
        need(row.get('review_status')=='INSPECTED_TECHNICAL_SELECTION' and isinstance(row.get('evidence'),str) and row['evidence'],'fin selection lacks inspection evidence')
        need(set(row['vertices'])<=set(fin_proposals[name]['vertices']),'confirmed fin escapes this derived connected proposal')
    fin_ids=set().union(*(set(row['vertices']) for row in confirmed.values()));hands=set(hand_ids['Left'])|set(hand_ids['Right'])
    need(not fin_ids&hands,'fin mask overlaps hands')
    body_ids=sorted(set(range(len(body['positions'])))-hands-fin_ids)
    finger_names={s+d+j for s in SIDES for d in DIGITS for j in ('Proximal','Intermediate','Distal')}
    body_bones=[n for n,b in bones.items() if b['deform'] and n not in finger_names|set(rig.FIN_NAMES)|{'LeftHand','RightHand','LeftEye','RightEye'}]
    domains={'body':{'vertices':body_ids,'bones':body_bones}}
    for side in SIDES:domains[side]={'vertices':hand_ids[side].tolist(),'bones':[side+'LowerArm',side+'Hand']+sorted(n for n in finger_names if n.startswith(side))}
    masks=baseline_masks(body['positions'],bones,domains,confirmed)
    specs={'Relay_Body':bind_mesh(body,shapes['Relay_Body'],masks)}
    for side in SIDES:specs['Relay_'+side+'Eye']=bind_mesh(snapshots['Relay_'+side+'Eye'],shapes['Relay_'+side+'Eye'],rigid_bone=side+'Eye')
    profile={'schema':rig.SCHEMA,'product':'relay','lineage_id':'relay-v1','coordinate_space':'BLENDER_WORLD',
      'input_scene':p['input_scene'],'identity_contract':p['identity_contract'],'bones':bones,'mesh_weights':specs,
      'elbows':{s:{'bone':s+'LowerArm','axis_world':rig.bone_frame(bones[s+'LowerArm']['head'],bones[s+'LowerArm']['tail'],bones[s+'LowerArm']['roll_reference'])[:,0].tolist(),
                    'palm_support':palms[s]['support']} for s in SIDES}}
    blink=values['hand_report'].get('blink_frame_contract')
    if blink is not None:
        parent=values['hand_receipt']['report']
        report_path=(inputs['paths']['hand_receipt'].parent/parent['path']).resolve()
        profile.update(schema='af-relay-rig-profile/2',blink_frame_contract=blink,
          blink_frame_source={'report':{'path':str(report_path),'sha256':parent['sha256']},
            'receipt':p['hand_receipt'],'json_pointer':'/blink_frame_contract'})
    report.update(rig.blink_frame_fields(profile,shapes))
    rig.validate_profile(profile,contract);rig.verify_palm_axes(profile,snapshots)
    report['mask_method']='NEAREST_DECLARED_SEGMENT_PLUS_IN_DOMAIN_PARENT_CHILD_NO_ZERO_WEIGHT_RESCUE'
    report['mask_counts']={n:len(v) for n,v in masks.items()}
    return profile,report


def run_blender(inputs):
    import bpy
    from blender_scripts.qa.relay_normal_roundtrip import _snapshot
    measurement=measure_sources(inputs)
    bpy.ops.wm.open_mainfile(filepath=str(inputs['paths']['input_scene']),load_ui=False)
    need(bpy.context.mode=='OBJECT' and not bpy.data.armatures and not bpy.data.actions,'neutral unrigged final scene required')
    names={'Relay_Body','Relay_LeftEye','Relay_RightEye'}
    need({o.name for o in bpy.data.objects}==names and {o.name for o in bpy.context.scene.objects}==names,'unexpected final scene object inventory')
    objects={n:bpy.data.objects[n] for n in names}
    need(all(o.type=='MESH' and not o.library and not o.parent and not o.modifiers and not o.vertex_groups
             and not o.animation_data and not o.data.animation_data for o in objects.values()),'unsupported existing mechanics/animation')
    before={n:_snapshot(o) for n,o in objects.items()};shapes={n:rig._shape_snapshot(o) for n,o in objects.items()}
    metadata={n:json.loads(o['relay_face_metadata']) for n,o in objects.items()}
    profile,report=assemble_profile(inputs,measurement,before,shapes,metadata)
    need(all(rig.array_fingerprint(before[n])==rig.array_fingerprint(_snapshot(o)) and rig.array_fingerprint(shapes[n])==rig.array_fingerprint(rig._shape_snapshot(o))
             for n,o in objects.items()),'read-only measurement changed scene arrays')
    return profile,report


def run(job,job_path,*,repo_root=REPO):
    assert_inherited_transaction(STAGE)
    from factory.supervisor.attest import SOURCE_ENV
    need(os.environ.get(SOURCE_ENV) and Path(os.environ[SOURCE_ENV]).resolve()==Path(job_path).resolve(),'exact stamped measurement job required')
    from tools.lb_qa import require_product_authority
    authority=require_product_authority(STAGE,(),repo_root=repo_root,product='relay',job=job)
    need(authority is not None,'current registered Relay writer required')
    inputs=load_inputs(job,job_path,repo_root);profile,report=run_blender(inputs);_rehash(inputs)
    out=inputs['staging'];out.mkdir(parents=True,exist_ok=False)
    write_new(out/'report.json',report)
    receipt={'schema':'af-relay-rig-measure-receipt/1','operation_id':job['operation_id'],'action':job['action'],
      'status':report['status'],'acceptance_gate':False,'input_scene':inputs['parameters']['input_scene'],
      'report':{'path':'report.json','sha256':sha(out/'report.json')},'bindings':inputs['bindings'],'profile':None}
    if profile is not None:
        write_new(out/'profile.json',profile);receipt['profile']={'path':'profile.json','sha256':sha(out/'profile.json')}
    write_new(out/'receipt.json',receipt)
    return receipt


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',type=Path,required=True);args=parser.parse_args(argv)
    result=run(json.loads(args.job.read_text('utf-8')),args.job)
    print(json.dumps({'status':result['status'],'profile':result['profile'],'acceptance_gate':False}))


if __name__=='__main__':main(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
