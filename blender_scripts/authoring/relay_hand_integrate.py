"""Bounded Relay hand integration compiler and leased diagnostic scene writer.

Coordinates are the bound body target's unchanged native glTF frame. Existing
face preparation is reconstructed by the caller and compared before cutting.
All authoring is limited to the declared two distal patches and wrist joins.
"""
from __future__ import annotations
from collections import Counter,defaultdict
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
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
from factory.dcc import relay_hand_fit as fit

STAGE='relay_hand_integrate'
DERIVATION='FUNCTIONAL_HAND_INTEGRATION'


class Refused(RuntimeError):pass


def need(ok,message):
    if not ok:raise Refused(message)


def verify_input(expected,actual):
    for key in ('positions','normals','uv','faces','materials','source_face'):
        need(key in actual and np.array_equal(expected[key],actual[key]),'input '+key+' differs from reconstructed face preparation')
    need(list(expected['shapes'])==list(actual['shapes']),'input shape names/order differ')
    for key,value in expected['shapes'].items():
        need(np.array_equal(value,actual['shapes'][key]),'input shape '+key+' differs')


def map_source_faces(body,original_faces,ids):
    source=np.asarray(body['source_face']);f=np.asarray(original_faces);ids=np.asarray(ids)
    need(ids.ndim==1 and len(ids)>0 and ids.dtype.kind in 'iu' and ids.min()>=0 and ids.max()<len(f)
         and len(np.unique(ids))==len(ids),'unique valid original source face IDs required')
    result=[]
    for fi in ids:
        at=np.flatnonzero(source==fi)
        need(len(at)==1 and np.array_equal(body['faces'][at[0]],f[fi]),'source face mapping missing, ambiguous or changed')
        result.append(int(at[0]))
    return np.asarray(result,np.int64)


def _attributes(surface):
    return {'POSITION':np.asarray(surface['positions']), 'NORMAL':np.asarray(surface['normals']), 'TEXCOORD_0':np.asarray(surface['uv'])}


def donor_inventory(attributes,primitive_faces,repair_report):
    need(len(primitive_faces)==2,'exact retained-target and source-atlas repair primitives required')
    kept=repair_report['retained_original_face_ids_in_output_order'];removed=repair_report['removed_original_faces']
    need(len(kept)==len(primitive_faces[0]) and len(set(kept))==len(kept) and all(type(x)is int and x>=0 for x in kept)
         and not set(kept).intersection(removed),'invalid retained donor original-face map')
    patches=repair_report['patches']
    need(patches and all(p['material_source']=='SOURCE_ATLAS' for p in patches),'donor repair must use raw-source atlas')
    need(sum(p['replacement_triangles'] for p in patches)==len(primitive_faces[1]),'source-atlas repair face count changed')
    f=np.concatenate(primitive_faces).astype(np.int64);fit._mesh(attributes,f)
    need(len(f)==repair_report['output_triangles'],'repaired donor face inventory incomplete')
    return {'attributes':attributes,'faces':f,'materials':np.r_[np.full(len(primitive_faces[0]),5),np.full(len(primitive_faces[1]),6)].astype(np.int64),
            'source_face':np.r_[kept,np.full(len(primitive_faces[1]),-1)].astype(np.int64)}


def prepare_donor(raw_path,target_path,repair_plan):
    """Reuse the existing hash-bound two-source local repair, entirely in memory."""
    from factory.dcc import relay_remesh_repair as repair,gltfcheck
    data,report=repair.build_diagnostic_repair(raw_path,target_path,repair_plan)
    size=struct.unpack_from('<I',data,12)[0];doc=json.loads(data[20:20+size]);binary=data[28+size:]
    primitives=doc['meshes'][0]['primitives'];first=primitives[0]['attributes']
    need(all(p['attributes']==first for p in primitives),'repaired primitive attributes do not share explicit rows')
    attrs={k:gltfcheck.read_accessor(doc,[binary],v,k).astype(np.float64) for k,v in first.items()}
    faces=[gltfcheck.read_accessor(doc,[binary],p['indices'],'indices').astype(np.int64).reshape(-1,3) for p in primitives]
    return donor_inventory(attrs,faces,report),report


def apply_donor_normal_policy(donor,raw_source,target_source,policy):
    """Opt-in source-supported shading correction before any wrist transport.

    No vertices are welded/moved. A creased/opposed raw source refuses this
    particular policy instead of erasing source shading intent. The one-degree
    source checks define supported input, not a final visual acceptance cap.
    """
    if policy=='PRESERVE':return donor,None
    need(policy=='EXACT_POSITION_AREA_WEIGHTED_SOURCE_CHECKED','unsupported donor normal policy')
    from factory.qa import relay_surface_compare as C
    from blender_scripts.authoring.relay_face_prepare import continuous_source_normals,Refused as FaceRefused
    def smooth(p,f,n):
        try:return continuous_source_normals(p,f,n)
        except FaceRefused as exc:raise Refused(str(exc)) from exc
    raw=C.normal_census(raw_source['positions'],raw_source['indices'],raw_source['normals'])
    target=C.normal_census(target_source['positions'],target_source['indices'],target_source['normals'])
    need(raw['reference_disagreement_rows_over_1_degree']==0,'raw source has intentional or unresolved normal disagreement')
    source_smooth=smooth(raw_source['positions'],raw_source['indices'],raw_source['normals'])
    used=np.unique(raw_source['indices']);angle=C.angles(raw_source['normals'][used],source_smooth[used])
    need(np.all(angle<=1),'raw source normal field is not supported continuous area shading')
    out=copy.deepcopy(donor);a=out['attributes']
    before=C.normal_census(a['POSITION'],out['faces'],a['NORMAL'])
    a['NORMAL']=smooth(a['POSITION'],out['faces'],a['NORMAL'])
    after=C.normal_census(a['POSITION'],out['faces'],a['NORMAL'])
    need(after['reference_disagreement_rows_over_1_degree']==0,'donor correction retains normal disagreement')
    for key in a:
        if key!='NORMAL':need(np.array_equal(a[key],donor['attributes'][key]),'normal policy changed donor '+key)
    for key in ('faces','materials','source_face'):need(np.array_equal(out[key],donor[key]),'normal policy changed donor '+key)
    report=dict(policy=policy,acceptance_gate=False,raw_source=raw,target_before=target,repaired_before=before,repaired_after=after,
                source_area_normal_max_degrees=round(float(angle.max()),6),source_angle_limit_degrees=1,
                non_normal_arrays_exact=True,geometry_uv_material_source_face_ids_unchanged=True,
                scope='DONOR_ONLY_BEFORE_WRIST_NORMAL_TRANSPORT',
                unverified=['tangent normal-map compatibility','rendered shading','deformation','unsampled intersection absence'])
    return out,report


def compare_held_source_regions(face_body,original_body_faces,donor,sides,final,records,*,authored_caps=()):
    """Source-relative invariants for the new shading path, before compaction.

    Mechanical transition faces are intentionally outside whole-face equality.
    Their existing source, topology and local patch guards remain authoritative.
    """
    from factory.qa import relay_surface_compare as C
    count=len(face_body['positions'])
    for key in ('positions','normals','uv'):
        need(np.array_equal(final[key][:count],face_body[key]),'preserved body '+key+' changed')
    need(set(final['shapes'])==set(face_body['shapes']),'preserved body shape inventory changed')
    for key in face_body['shapes']:
        need(np.array_equal(final['shapes'][key][:count],face_body['shapes'][key]),'preserved body shape changed')
    all_donor=np.concatenate([np.asarray(records[s]['donor_mapping']['final_face_ids'],int) for s in sides])
    need(len(np.unique(all_donor))==len(all_donor),'duplicate bilateral donor ownership')
    cap_ids=[]
    for cap_record in authored_caps:
        ids=np.asarray(cap_record['faces'],int)
        need(cap_record.get('role')=='AUTHORED_HIDDEN_INTERIOR_CAP_UNTEXTURED'
             and cap_record.get('side') in sides and len(ids)>0 and ids.min()>=0 and ids.max()<len(final['faces'])
             and np.array_equal(final['faces'][ids],cap_record['precompaction_triangles'])
             and np.all(final['materials'][ids]==7) and np.all(final['source_face'][ids]==-1),'authored cap identity differs')
        cap_ids.extend(ids.tolist())
    need(len(set(cap_ids))==len(cap_ids) and not set(cap_ids).intersection(all_donor),'cap and donor ownership overlap')
    # Reconstruct the untouched/cut body independently of compiler-owned donor
    # row intervals. Otherwise a second shell appended in fresh rows can evade
    # the interval census by being mislabeled as body.
    expected_body=copy.deepcopy(face_body)
    for s in sides.values():
        ids=map_source_faces(expected_body,original_body_faces,s['body_original_face_ids'])
        o=np.asarray(s['origin'],float);n=fit.unit(s['normal'])
        before_cut_rows=len(expected_body['positions'])
        body_cut=cut_surface(expected_body,ids,o,n,keep_positive=False);expected_body=body_cut['surface']
        if body_cut['provenance']['new_vertex_sources']:
            rings=[r for r in plane_boundaries(expected_body,o,n) if any(v>=before_cut_rows for v in r)]
            need(len(rings)==1,'source body cut contour ambiguous');br=rings[0];u=fit.unit(s['width_axis'])
            attrs,df=fit.transform_attributes(donor['attributes'],donor['faces'],s['matrix'],declared_reflection=s['reflection'])
            part=dict(positions=attrs['POSITION'],normals=attrs['NORMAL'],uv=attrs['TEXCOORD_0'],faces=df,
                      materials=donor['materials'],source_face=donor['source_face'],shapes={})
            part=cut_surface(part,np.arange(len(df)),o,n,keep_positive=True)['surface']
            dr=plane_boundaries(part,o,n);need(len(dr)==2,'source donor cut contours differ')
            areas=[abs(sum(_cross(a,b) for a,b in zip(_xy(part['positions'][r],n,u),np.roll(_xy(part['positions'][r],n,u),-1,axis=0)))) for r in dr]
            outer=dr[np.argsort(areas)[::-1][0]];centre=np.mean(expected_body['positions'][br],axis=0);splits=[]
            # Derive the same union of source contour directions without using
            # candidate-created vertices, or running the donor displacement.
            for p,r in ((expected_body['positions'],br),(part['positions'],outer)):
                xy=_xy(p[r]-centre,n,u)
                for angle in np.arctan2(xy[:,1],xy[:,0]):
                    _,a,b,t=_radial_hit(expected_body['positions'],br,centre,n,u,angle)
                    if 1e-9<t<1-1e-9:
                        q=(1-t)*expected_body['positions'][a]+t*expected_body['positions'][b]
                        if not any(np.max(np.abs(q-x['position']))<1e-10 for x in splits):splits.append(dict(edge=[a,b],t=t,position=q.tolist()))
            expected_body,_=split_boundary(expected_body,splits)
    body_ids=np.setdiff1d(np.arange(len(final['faces'])),np.r_[all_donor,cap_ids].astype(int))
    need(len(body_ids)==len(expected_body['faces']),'final body face inventory differs from source cuts')
    def triangle_key(points):return min(tuple(np.roll(points,k,axis=0).reshape(-1)) for k in range(3))
    lookup=defaultdict(list)
    for i in body_ids:lookup[triangle_key(final['positions'][final['faces'][i]])].append(int(i))
    matched=[]
    for fi,tri in enumerate(expected_body['faces']):
        candidates=lookup[triangle_key(expected_body['positions'][tri])]
        need(len(candidates)==1,'source body face missing or ambiguous in final inventory')
        ci=candidates.pop();matched.append(ci)
        need(final['source_face'][ci]==expected_body['source_face'][fi],'body source attribution differs')
        other=final['faces'][ci]
        shifts=[k for k in range(3) if np.array_equal(np.roll(expected_body['positions'][tri],k,axis=0),final['positions'][other])]
        need(len(shifts)==1 and np.array_equal(np.roll(expected_body['normals'][tri],shifts[0],axis=0),final['normals'][other]),'body corner normals differ')
    C.verify_preserved_faces(expected_body,final,np.arange(len(expected_body['faces'])),matched,np.arange(len(expected_body['faces'])))
    rows={}
    for side,s in sides.items():
        n=fit.unit(s['normal']);o=np.asarray(s['origin'],float);mapping=records[side]['donor_mapping']
        a,ff=fit.transform_attributes(donor['attributes'],donor['faces'],s['matrix'],declared_reflection=s['reflection'])
        src=dict(positions=a['POSITION'],normals=a['NORMAL'],uv=a['TEXCOORD_0'],faces=ff,
                 materials=donor['materials'],shapes={k:np.zeros_like(a['POSITION']) for k in final['shapes']})
        held=np.flatnonzero(np.min((a['POSITION'][ff]-o)@n,axis=1)>s['donor_station_offset'])
        need(len(held)>0,'no measured held donor faces')
        ids=np.asarray(mapping['final_face_ids'],int);source_ids=np.asarray(mapping['source_target_face_ids'],int)
        start=records[side]['donor_vertex_offset'];end=start+mapping['vertex_count']
        actual=np.setdiff1d(np.flatnonzero(np.all((final['faces']>=start)&(final['faces']<end),axis=1)),cap_ids)
        need(np.array_equal(np.sort(ids),actual) and len(ids)==len(source_ids),'donor face inventory omits or duplicates final geometry')
        expected_ids=np.asarray(donor['source_face'])[held];cids=[];mapped=[]
        for si,original_id in zip(held,expected_ids):
            possible=ids[source_ids==original_id]
            if original_id<0:
                tri=a['POSITION'][ff[si]]
                possible=np.asarray([ci for ci in possible if any(np.array_equal(np.roll(tri,k,axis=0),final['positions'][final['faces'][ci]]) for k in range(3))],int)
            need(len(possible)==1,'held donor source face missing, duplicated or changed')
            cids.append(int(possible[0]));mapped.append(int(si))
        kept=C.verify_preserved_faces(src,final,held,cids,mapped)
        original=np.asarray(original_body_faces)[s['body_original_face_ids']]
        removed=np.asarray(s['body_original_face_ids'],int)[np.min((face_body['positions'][original]-o)@n,axis=1)>0]
        old=C.verify_removed_source_faces(np.asarray(final['source_face'])[body_ids],removed)
        rows[side]=dict(held_faces=kept,old_hand_removal=old,
                       final_donor_normals=C.normal_census(final['positions'],final['faces'][ids],final['normals']))
    return dict(acceptance_gate=False,body_prefix_positions_normals_uv_shapes_exact=True,
                exhaustive_face_ownership=dict(body_faces=len(body_ids),donor_faces=len(all_donor),authored_cap_faces=len(cap_ids),total_faces=len(final['faces'])),sides=rows,
                unverified=['transition geometry visual quality','unsampled self-intersections','runtime deformation'])


def finalize_donor_normal_continuity(final,records,*,sides=None):
    """Normalize authored wrist shading only within explicit donor ownership.

    Stored float32 positions define coincident render rows. Only normals are
    assigned; those positions are a measurement copy, never candidate geometry.
    Protected body normals are not averaged into or rewritten by this policy.
    """
    from factory.qa import relay_surface_compare as C
    from blender_scripts.authoring.relay_face_prepare import continuous_source_normals,Refused as FaceRefused
    out=copy.deepcopy(final);p=np.asarray(final['positions'],dtype='<f4').astype(float)
    owned=set();rows={}
    for side,record in records.items():
        m=record['donor_mapping'];ids=np.asarray(m['final_face_ids'],int)
        need(len(ids)>0 and ids.min()>=0 and ids.max()<len(final['faces']),'invalid donor faces')
        used=np.unique(final['faces'][ids]);start=record['donor_vertex_offset'];end=start+m['vertex_count']
        need(used.min()>=start and used.max()<end and not owned.intersection(used),'donor normal ownership crosses protected rows')
        owned.update(map(int,used))
        before=C.normal_census(p,final['faces'][ids],out['normals'])
        try:n=continuous_source_normals(p,final['faces'][ids],out['normals'])
        except FaceRefused as exc:raise Refused(str(exc)) from exc
        out['normals'][used]=n[used]
        after=C.normal_census(p,final['faces'][ids],out['normals'])
        need(after['reference_disagreement_rows_over_1_degree']==0,'final donor normal discontinuity remains')
        rows[side]=dict(before=before,after=after,changed_render_rows=int(np.any(final['normals'][used]!=out['normals'][used],axis=1).sum()))
    protected=np.setdiff1d(np.arange(len(p)),list(owned))
    need(np.array_equal(out['normals'][protected],final['normals'][protected]),'protected body normals changed')
    protected_used=np.intersect1d(protected,np.unique(final['faces']));lookup={}
    for i in protected_used:lookup.setdefault(tuple(p[i]),int(i))
    pairs=[(i,lookup[tuple(p[i])]) for i in sorted(owned) if tuple(p[i]) in lookup]
    if sides is not None:
        for side,s in sides.items():
            if 'wrist_tangent_join' not in s:continue
            validate_tangent_option(s['wrist_tangent_join'])
            record=records[side]
            need(record.get('station_subdivision',{}).get('tangent_join',{}).get('mode')==s['wrist_tangent_join']['mode'],
                 'tangent normal policy lacks measured surface correction')
            m=record['donor_mapping'];used=np.unique(final['faces'][m['final_face_ids']]);own=set(map(int,used))
            seam=[(a,b) for a,b in pairs if a in own];need(seam,'tangent normal seam missing')
            n=fit.unit(s['normal']);u=fit.unit(s['width_axis']);v=np.cross(n,u);o=np.asarray(s['origin'])
            centre=p[[a for a,b in seam]].mean(0);L=s['donor_station_offset'];station=(p[used]-o)@n
            theta=np.arctan2((p[[a for a,b in seam]]-centre)@v,(p[[a for a,b in seam]]-centre)@u)
            order=np.argsort(theta);theta=theta[order];values=out['normals'][[seam[i][1] for i in order]]
            target_angles=np.arctan2((p[used]-centre)@v,(p[used]-centre)@u)
            target=np.stack([np.interp(target_angles,theta,values[:,i],period=2*np.pi) for i in range(3)],axis=1)
            local_ids=record['station_subdivision']['tangent_join']['normal_active_vertex_ids']
            active=np.isin(used,np.asarray(local_ids,int)+record['donor_vertex_offset'])
            z=np.clip(station/L,0,1);weight=(1-z)**2*(1+2*z)
            blended=(1-weight[:,None])*out['normals'][used]+weight[:,None]*target
            length=np.linalg.norm(blended,axis=1);need(np.all(length[active]>1e-12),'opposed source tangent normals')
            out['normals'][used[active]]=blended[active]/length[active,None]
            # The tangent writer prepared exact pre-correction donor area
            # normals on held rows. Final face-area averaging must not move
            # the distal normal boundary while repairing the proximal seam.
            out['normals'][used[~active]]=final['normals'][used[~active]]
            for a,b in seam:out['normals'][a]=final['normals'][b]
            rows[side]['source_tangent_normal_join']=dict(boundary_rows=len(seam),body_normals_exact=True,
                held_distal_normals_exact=True,blend_length=L,policy='PROTECTED_BODY_NORMAL_TO_DONOR_AREA_NORMAL')
            rows[side]['area_normal_intermediate_after']=rows[side]['after']
            rows[side]['after']=C.normal_census(p,final['faces'][m['final_face_ids']],out['normals'])
            rows[side]['changed_render_rows']=int(np.any(final['normals'][used]!=out['normals'][used],axis=1).sum())
    angles=C.angles(out['normals'][[a for a,b in pairs]],out['normals'][[b for a,b in pairs]]) if pairs else np.array([],float)
    if sides is not None:
        for index,(a,b) in enumerate(pairs):
            if np.array_equal(out['normals'][a],out['normals'][b]):angles[index]=0.0
    return out,dict(acceptance_gate=False,policy='DONOR_OWNED_STORED_POSITION_AREA_WEIGHTED',coordinate_encoding='FLOAT32_BODY_TARGET_POSITIONS',
         sides=rows,protected_body_normals_exact=True,
         body_donor_interface=dict(exact_position_pairs=len(pairs),rows_over_1_degree=int((angles>1).sum()),
              maximum_angle_degrees=round(float(angles.max()),6) if len(angles) else None,body_averaged=False),
         unverified=(['normal-map tangent compatibility','live appearance'] if sides is not None else ['protected body/donor shading continuity','normal-map tangent compatibility','live appearance']))


def cut_surface(surface,ids,origin,normal,*,keep_positive):
    r=fit.clip_patch(_attributes(surface),surface['faces'],ids,origin,normal,keep_positive=keep_positive)
    old=r['retained_original_face_ids'];cross=r['new_face_source_ids'];allids=old+cross
    out={k:r['attributes'][a] for k,a in [('positions','POSITION'),('normals','NORMAL'),('uv','TEXCOORD_0')]}
    out.update(faces=r['faces'],materials=np.asarray(surface['materials'])[allids],source_face=np.asarray(surface['source_face'])[allids],shapes={})
    for key,value in surface['shapes'].items():
        value=np.asarray(value);need(value.shape==np.shape(surface['positions']) and np.isfinite(value).all(),'invalid shape delta')
        added=[(1-p['t'])*value[p['edge'][0]]+p['t']*value[p['edge'][1]] for p in r['new_vertex_sources']]
        out['shapes'][key]=np.r_[value,np.asarray(added).reshape(-1,3)]
    return {'surface':out,'provenance':{k:v for k,v in r.items() if k not in ('attributes','faces')}}


def _edges(surface):
    p=np.asarray(surface['positions']);f=np.asarray(surface['faces']);need(np.isfinite(p).all(),'nonfinite positions')
    xyz,inv=np.unique(p,axis=0,return_inverse=True);rows=defaultdict(list)
    for fi,tri in enumerate(f):
        for a,b in zip(tri,np.roll(tri,-1)):
            ga,gb=int(inv[a]),int(inv[b]);rows[tuple(sorted((ga,gb)))].append((ga,gb,int(a),int(b),fi))
    return xyz,inv,rows


def topology(surface,*,coordinate_encoding='AUTHORING_FLOAT64'):
    """Count exact geometric incidence in the declared coordinate representation.

    Blender stores float32 positions. An opt-in report on those actual values
    avoids counting unstable float64 residuals as seams. No epsilon welding or
    mutation of the construction arrays occurs; legacy reports remain readable.
    """
    need(coordinate_encoding in ('AUTHORING_FLOAT64','STORED_FLOAT32'),'unsupported topology coordinates')
    if coordinate_encoding=='STORED_FLOAT32':
        surface={**surface,'positions':np.asarray(surface['positions'],np.float32)}
    _,inv,rows=_edges(surface);f=inv[surface['faces']]
    return {'boundary_edges':sum(len(r)==1 for r in rows.values()),'overused_edges':sum(len(r)>2 for r in rows.values()),
            'inconsistent_edges':sum(len(r)==2 and r[0][:2]!=r[1][:2][::-1] for r in rows.values()),
            'duplicate_faces':len(f)-len(np.unique(np.sort(f,axis=1),axis=0))}


def assert_no_new_defects(before,after):
    def inventory(surface):
        xyz,inv,rows=_edges(surface);result={k:{} for k in ('boundary','overused','inconsistent','duplicate')}
        for key,rr in rows.items():
            identity=tuple(sorted(tuple(xyz[x]) for x in key))
            if len(rr)==1:result['boundary'][identity]=1
            if len(rr)>2:result['overused'][identity]=len(rr)
            balance=abs(sum(1 if r[0]<r[1] else -1 for r in rr))
            if len(rr)>=2 and balance:result['inconsistent'][identity]=balance
        seen=Counter()
        for tri in inv[surface['faces']]:
            identity=tuple(sorted(tuple(xyz[x]) for x in tri))
            seen[identity]+=1
        result['duplicate']={key:value-1 for key,value in seen.items() if value>1}
        return result
    a,b=inventory(before),inventory(after)
    for kind in a:
        for key,value in b[kind].items():
            need(key in a[kind],'new '+kind+' defect outside inherited exact geometry')
            need(value<=a[kind][key],'worsened '+kind+' incidence/multiplicity at inherited geometry')


def plane_boundaries(surface,origin,normal):
    xyz,_,rows=_edges(surface);d=(xyz-np.asarray(origin))@fit.unit(normal);edges=[]
    for key,rr in rows.items():
        if len(rr)==1 and np.max(np.abs(d[list(key)]))<=2e-7:edges.append(rr[0])
    need(edges,'no boundary at declared wrist station')
    nxt={a:(b,ra,rb) for a,b,ra,rb,_ in edges}
    need(len(nxt)==len(edges) and len({e[1] for e in edges})==len(edges),'branched wrist boundary')
    left=set(nxt);loops=[]
    while left:
        start=min(left);at=start;loop=[]
        while True:
            need(at in left,'broken wrist boundary cycle');left.remove(at);b,ra,_=nxt[at];loop.append(ra);at=b
            if at==start:break
        need(len(loop)>=3,'short wrist boundary');loops.append(loop)
    return loops


def _xy(points,normal,width):
    n=fit.unit(normal);u=fit.unit(width)
    need(abs(n@u)<1e-8,'width axis must be perpendicular to cut normal')
    return np.asarray(points)@np.array([u,np.cross(n,u)]).T


def _cross(a,b):return float(a[0]*b[1]-a[1]*b[0])


def cap(points,loop,normal,width):
    """Ear-clip the reverse of an existing boundary; never fan a nonconvex hole."""
    ids=list(reversed(loop));xy=_xy(points,normal,width);area=sum(_cross(xy[a],xy[b]) for a,b in zip(ids,np.roll(ids,-1)))/2
    need(abs(area)>1e-14,'degenerate or self-crossing cap')
    sign=1 if area>0 else -1;out=[]
    while len(ids)>3:
        found=False
        for i,b in enumerate(ids):
            a=ids[i-1];c=ids[(i+1)%len(ids)]
            if sign*_cross(xy[b]-xy[a],xy[c]-xy[b])<=1e-14:continue
            if any(all(sign*_cross(xy[v]-xy[u],xy[x]-xy[u])>=-1e-14 for u,v in ((a,b),(b,c),(c,a))) for x in ids if x not in (a,b,c)):continue
            out.append([a,b,c]);ids.pop(i);found=True;break
        need(found,'cap polygon not simple or not triangulable')
    need(sign*_cross(xy[ids[1]]-xy[ids[0]],xy[ids[2]]-xy[ids[0]])>1e-14,'degenerate cap ear')
    return np.asarray(out+[ids],np.int64)


def annulus(points,body_ring,donor_ring,normal,width):
    """Monotone angular zip of two separately measured, star-shaped rings."""
    p=np.asarray(points);xy=_xy(p,normal,width);centre=np.mean(xy[body_ring],axis=0)
    def ordered(loop):
        ids=np.asarray(loop,np.int64);q=xy[ids]-centre;a=np.mod(np.arctan2(q[:,1],q[:,0]),2*np.pi)
        edges=np.mod(np.roll(a,-1)-a,2*np.pi)
        if edges.sum()>3*np.pi:ids=ids[::-1];a=a[::-1];edges=np.mod(np.roll(a,-1)-a,2*np.pi)
        need(abs(edges.sum()-2*np.pi)<1e-8 and np.all((edges>1e-10)&(edges<np.pi)),'wrist loop not simple star-shaped about measured centre')
        start=int(np.argmin(a));ids=np.roll(ids,-start);a=np.roll(a,-start)
        return ids,np.r_[a,a[0]+2*np.pi]
    b,ba=ordered(body_ring);d,da=ordered(donor_ring);i=j=0;faces=[]
    while i<len(b) or j<len(d):
        if j==len(d) or (i<len(b) and ba[i+1]<=da[j+1]):
            faces.append([b[i%len(b)],b[(i+1)%len(b)],d[j%len(d)]]);i+=1
        else:
            faces.append([b[i%len(b)],d[(j+1)%len(d)],d[j%len(d)]]);j+=1
    out=np.asarray(faces,np.int64)
    # The strip must oppose the actual boundary of each retained surface.
    directed={(int(a),int(z)) for t in out for a,z in zip(t,np.roll(t,-1))}
    for loop in (body_ring,donor_ring):
        need(all((int(z),int(a)) in directed for a,z in zip(loop,np.roll(loop,-1))),'transition winding contradicts retained boundary')
    xyz=p[out];normalv=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]);radial=xyz.mean(1)-np.mean(p[body_ring],axis=0);n=fit.unit(normal);radial-=np.outer(radial@n,n)
    need(np.all(np.sum(normalv*radial,axis=1)>1e-15),'folded or degenerate transition triangle')
    return out


def _append_surface(body,part):
    count=len(body['positions']);out={k:np.r_[body[k],part[k]] for k in ('positions','normals','uv')}
    out.update(faces=np.r_[body['faces'],part['faces']+count],materials=np.r_[body['materials'],part['materials']],
               source_face=np.r_[body['source_face'],np.full(len(part['faces']),-1,dtype=np.int64)],
               shapes={k:np.r_[v,part['shapes'].get(k,np.zeros_like(part['positions']))] for k,v in body['shapes'].items()})
    return out,count


def compile_hands(face_body,original_body_faces,donor,sides):
    """Compile topology/retained arrays only; new patch UV transfer is explicit pending work.

    No model file is written. New triangles are returned separately as patches
    with source rings; their placeholder attributes cannot be exported as a
    ready material. Existing source rows and shape deltas remain exact.
    """
    need(set(sides)=={'Left','Right'},'exact bilateral side scope required')
    body=copy.deepcopy(face_body);before=topology(body);claimed=set();records={};patches=[]
    for side in ('Left','Right'):
        s=sides[side];ids=s['body_original_face_ids']
        need(not claimed.intersection(ids),'overlapping bilateral source scopes');claimed.update(ids)
        need(s['reflection'] is (side=='Right'),'explicit side chirality required')
        offset=s['donor_station_offset'];need(type(offset) in (int,float) and np.isfinite(offset) and offset>0,'positive explicit transition station required')
        n=fit.unit(s['normal']);o=np.asarray(s['origin'],float);_xy(np.zeros((1,3)),n,s['width_axis'])
        mapped=map_source_faces(body,original_body_faces,ids)
        cut=cut_surface(body,mapped,o,n,keep_positive=False);body=cut['surface']
        bodyloops=plane_boundaries(body,o,n);need(len(bodyloops)==1,'body skin interface must have one ring');br=bodyloops[0]
        attrs,df=fit.transform_attributes(donor['attributes'],donor['faces'],s['matrix'],declared_reflection=s['reflection'])
        part={'positions':attrs['POSITION'],'normals':attrs['NORMAL'],'uv':attrs['TEXCOORD_0'],'faces':df,
              'materials':np.asarray(donor['materials']), 'source_face':np.asarray(donor['source_face']),'shapes':{}}
        donor_origin=o+offset*n;dc=cut_surface(part,np.arange(len(df)),donor_origin,n,keep_positive=True);part=dc['surface']
        loops=plane_boundaries(part,donor_origin,n);need(len(loops)==2,'donor must expose declared outer/inner rings')
        areas=[abs(sum(_cross(a,b) for a,b in zip(_xy(part['positions'][loop],n,s['width_axis']),np.roll(_xy(part['positions'][loop],n,s['width_axis']),-1,axis=0)))) for loop in loops]
        outer,inner=[loops[i] for i in np.argsort(areas)[::-1]]
        body,start=_append_surface(body,part);outer=[v+start for v in outer];inner=[v+start for v in inner]
        join=annulus(body['positions'],br,outer,n,s['width_axis']);closure=cap(body['positions'],inner,n,s['width_axis'])
        new=np.r_[join,closure];base=len(body['faces']);body['faces']=np.r_[body['faces'],new]
        body['materials']=np.r_[body['materials'],np.full(len(new),-1,np.int64)]
        body['source_face']=np.r_[body['source_face'],np.full(len(new),-1,np.int64)]
        patches.append({'side':side,'transition_faces':list(range(base,base+len(join))),'hidden_cap_faces':list(range(base+len(join),base+len(new))),
                        'texture_transfer':'REQUIRED_NOT_EXPORTABLE','material_index':-1})
        records[side]={'body_ring':br,'outer_ring':outer,'inner_ring':inner,'body_cut':cut['provenance'],'donor_cut':dc['provenance'],
                       'donor_vertex_offset':start,'donor_source_face_map':part['source_face'].tolist(),'transition_triangles':len(join),'cap_triangles':len(closure)}
    after=topology(body)
    for key in before:need(after[key]<=before[key],'integration adds '+key)
    need(np.array_equal(body['positions'][:len(face_body['positions'])],face_body['positions']),'neutral body prefix changed')
    return {'body':body,'sides':records,'patches':patches,'report':{'status':'COMPILED_UNRIGGED_DIAGNOSTIC','acceptance_gate':False,
            'exportable':False,'topology_before':before,'topology_after':after,'triangles':len(body['faces']),
            'limitations':['New wrist/cap patches require source-atlas transfer; material -1 is deliberate and cannot be exported.',
                           'No saved Blender model, rig, deformation, self-intersection, appearance or runtime proof.']}}


def split_boundary(surface,splits):
    """Subdivide named boundary edges using their own source attribute rows."""
    out=copy.deepcopy(surface);p=surface['positions'];xyz,labels,edges=_edges(surface);requests=defaultdict(list)
    for r in splits:
        a,b=r['edge'];t=r['t'];q=np.asarray(r['position'],float)
        need(type(a)is int and type(b)is int and 0<=a<len(p) and 0<=b<len(p) and type(t)in(int,float) and 0<t<1,'invalid boundary split')
        need(q.shape==(3,) and np.isfinite(q).all() and np.max(np.abs(q-((1-t)*p[a]+t*p[b])))<2e-7,'boundary split moved outside its source edge')
        key=tuple(sorted((int(labels[a]),int(labels[b]))));need(key in edges and len(edges[key])==1,'split edge is not a boundary')
        row=edges[key][0];x,y=row[2:4];tt=t if labels[a]==labels[x] else 1-t
        requests[row[4]].append((x,y,tt,q))
    records=[];faces=[];materials=[];source=[]
    added={k:[] for k in ('positions','normals','uv')};added_shapes={k:[] for k in out['shapes']}
    for fi,tri in enumerate(surface['faces']):
        rr=requests.get(fi,[])
        if not rr:faces.append(tri.tolist());materials.append(surface['materials'][fi]);source.append(surface['source_face'][fi]);continue
        need(len({tuple(r[:2]) for r in rr})==1,'multiple subdivided boundary edges in one face unsupported')
        x,y=rr[0][:2];z=next(int(v) for v in tri if v not in (x,y));last=x
        order=sorted(rr,key=lambda r:r[2]);need(all(b[2]-a[2]>1e-10 for a,b in zip(order[:-1],order[1:])),'duplicate boundary split')
        for _,_,t,q in order:
            idx=len(p)+len(records)
            for key in added:
                value=(1-t)*surface[key][x]+t*surface[key][y]
                if key=='positions':value=q
                if key=='normals':value=fit.unit(value)
                added[key].append(value)
            for key,value in surface['shapes'].items():added_shapes[key].append((1-t)*value[x]+t*value[y])
            records.append({'vertex':idx,'edge':[x,y],'t':t,'source_face':int(surface['source_face'][fi])})
            faces.append([last,idx,z]);materials.append(surface['materials'][fi]);source.append(surface['source_face'][fi]);last=idx
        faces.append([last,y,z]);materials.append(surface['materials'][fi]);source.append(surface['source_face'][fi])
    for key in added:out[key]=np.r_[surface[key],np.asarray(added[key]).reshape(-1,surface[key].shape[1])]
    out['shapes']={key:np.r_[value,np.asarray(added_shapes[key]).reshape(-1,3)] for key,value in surface['shapes'].items()}
    out.update(faces=np.asarray(faces,np.int64),materials=np.asarray(materials,np.int64),source_face=np.asarray(source,np.int64))
    return out,records


def _radial_hit(points,loop,centre,normal,width,theta):
    xy=_xy(points,normal,width)-_xy([centre],normal,width)[0];ray=np.array([np.cos(theta),np.sin(theta)])
    hits=[]
    for a,b in zip(loop,np.roll(loop,-1)):
        edge=xy[b]-xy[a];det=_cross(ray,edge)
        if abs(det)<1e-14:continue
        radius=_cross(xy[a],edge)/det;t=_cross(xy[a],ray)/det
        if radius>0 and -1e-9<=t<=1+1e-9:hits.append((radius,int(a),int(b),float(np.clip(t,0,1))))
    need(hits,'ray misses measured wrist contour')
    radii=[r[0] for r in hits];need(max(radii)-min(radii)<2e-7,'wrist contour is not star-shaped')
    return min(hits,key=lambda r:(min(r[3],1-r[3]),r[1]))


def _radial_derivative(points,loop,centre,normal,width,theta):
    """Angular derivative of the active polygon edge's radial intersection.

    A polygon corner has two one-sided derivatives. Their mean defines the
    normal there, matching the symmetric derivative convention without small
    position subtractions. No contour point or warp position is changed.
    """
    xy=_xy(points,normal,width)-_xy([centre],normal,width)[0]
    ray=np.array([np.cos(theta),np.sin(theta)]);perp=np.array([-ray[1],ray[0]])
    hit=_radial_hit(points,loop,centre,normal,width,theta);derivatives=[]
    for a,b in zip(loop,np.roll(loop,-1)):
        edge=xy[b]-xy[a];det=_cross(ray,edge)
        if abs(det)<1e-14:continue
        radius=_cross(xy[a],edge)/det;t=_cross(xy[a],ray)/det
        if radius>0 and -1e-9<=t<=1+1e-9:
            derivatives.append(-radius*_cross(perp,edge)/det)
    need(derivatives and np.isfinite(derivatives).all(),'undefined wrist contour derivative')
    return hit[0],float(np.mean(derivatives))


def source_band_jacobian(q,body_points,body_ring,donor_points,donor_ring,centre,origin,normal,width,length):
    """Analytic derivative of the existing radial smoothstep wrist warp."""
    q=np.asarray(q,float);n=fit.unit(normal);u=fit.unit(width);v=np.cross(n,u)
    need(q.shape==(3,) and np.isfinite(q).all() and np.isfinite(length) and length>0,'invalid wrist derivative input')
    xy=np.array([np.dot(q-centre,u),np.dot(q-centre,v)]);radius=float(np.linalg.norm(xy))
    need(radius>1e-14,'undefined wrist derivative at contour centre')
    theta=np.arctan2(xy[1],xy[0]);direction=np.cos(theta)*u+np.sin(theta)*v
    tangent=-np.sin(theta)*u+np.cos(theta)*v
    r1,d1=_radial_derivative(body_points,body_ring,centre,n,u,theta)
    r0,d0=_radial_derivative(donor_points,donor_ring,centre,n,u,theta)
    z=float(np.clip(np.dot(q-origin,n)/length,0,1));w=1-z;w=w*w*(3-2*w)
    dw=-6*z*(1-z)/length
    return np.eye(3)+np.outer((r1-r0)*direction,dw*n)+w*np.outer((d1-d0)*direction+(r1-r0)*tangent,tangent/radius)


def source_band_join(body,part,body_ring,donor_ring,origin,normal,width,length,*,end_plane_rows=()):
    """Use the donor's own wrist surface as the collar; no cross-atlas UV blend.

    Both boundary polygons are split at their union of radial directions. The
    donor's short exterior band is morphed to the measured body contour, with
    source UVs and triangle ownership retained. Other donor vertices stay exact.
    """
    n=fit.unit(normal);u=fit.unit(width);v=np.cross(n,u);centre=np.mean(body['positions'][body_ring],axis=0)
    def angles(surface,loop):
        xy=_xy(surface['positions'][loop]-centre,n,u)
        return np.arctan2(xy[:,1],xy[:,0])
    btheta=angles(body,body_ring);dtheta=angles(part,donor_ring);bs=[];ds=[];matches=[]
    for angle in np.r_[btheta,dtheta]:
        bh=_radial_hit(body['positions'],body_ring,centre,n,u,angle);dh=_radial_hit(part['positions'],donor_ring,centre,n,u,angle)
        _,a,b,t=bh;point=body['positions'][a] if t<1e-9 else body['positions'][b] if t>1-1e-9 else (1-t)*body['positions'][a]+t*body['positions'][b]
        _,x,y,k=dh
        if 1e-9<t<1-1e-9:bs.append({'edge':[a,b],'t':t,'position':point.tolist()})
        dp=part['positions'][x] if k<1e-9 else part['positions'][y] if k>1-1e-9 else (1-k)*part['positions'][x]+k*part['positions'][y]
        if 1e-9<k<1-1e-9:ds.append({'edge':[x,y],'t':k,'position':dp.tolist()})
        values={key:(1-t)*delta[a]+t*delta[b] for key,delta in body['shapes'].items()}
        matches.append((dp.copy(),point.copy(),values))
    def unique(rows):
        result=[]
        for row in rows:
            if not any(np.max(np.abs(np.array(row['position'])-r['position']))<1e-10 for r in result):result.append(row)
        return result
    newbody,br=split_boundary(body,unique(bs));newpart,dr=split_boundary(part,unique(ds))
    p=newpart['positions'];station=(p-np.asarray(origin))@n
    if len(end_plane_rows):
        ids=np.asarray(end_plane_rows)
        need(ids.ndim==1 and ids.dtype.kind in 'iu' and len(np.unique(ids))==len(ids)
             and ids.min()>=0 and ids.max()<len(part['positions'])
             and not set(map(int,ids)).intersection(donor_ring),'invalid source end-plane identities')
        # Derived plane intersection identity, not a coordinate tolerance:
        # reprojecting a new row can be one last bit above/below the end plane.
        station[ids]=length
    # The hollow inner shell is never included: only the low-station face
    # component incident to the named OUTER cut ring is eligible.
    xyz,labels,edges=_edges(newpart);eligible=np.min(station[newpart['faces']],axis=1)<length
    ringlabels=set(labels[donor_ring]);seeds={fi for rr in edges.values() for a,b,_,_,fi in rr if a in ringlabels and b in ringlabels and eligible[fi]}
    adjacency=defaultdict(set)
    for rr in edges.values():
        fs=[r[4] for r in rr if eligible[r[4]]]
        if len(fs)==2:adjacency[fs[0]].add(fs[1]);adjacency[fs[1]].add(fs[0])
    selected=set(seeds);pending=list(seeds)
    while pending:
        for fi in adjacency[pending.pop()]-selected:selected.add(fi);pending.append(fi)
    need(selected,'source wrist exterior band not found')
    rows=np.unique(newpart['faces'][sorted(selected)]);moved=rows[station[rows]<length]
    newpart['shapes']={key:np.zeros_like(p) for key in body['shapes']}
    def warp(q):
        s=float((q-np.asarray(origin))@n);w=1-np.clip(s/length,0,1);w=w*w*(3-2*w)
        xy=np.array([np.dot(q-centre,u),np.dot(q-centre,v)]);theta=np.arctan2(xy[1],xy[0]);direction=np.cos(theta)*u+np.sin(theta)*v
        r1=_radial_hit(body['positions'],body_ring,centre,n,u,theta)[0];r0=_radial_hit(part['positions'],donor_ring,centre,n,u,theta)[0]
        return q+w*(r1-r0)*direction
    for row in moved:
        q=p[row].copy();newpart['positions'][row]=warp(q)
        J=source_band_jacobian(q,body['positions'],body_ring,part['positions'],donor_ring,centre,np.asarray(origin),n,u,length)
        need(np.isfinite(J).all() and np.linalg.det(J)>0,'wrist band deformation folded')
        newpart['normals'][row]=fit.unit(np.linalg.solve(J.T,newpart['normals'][row]))
        theta=np.arctan2(np.dot(q-centre,v),np.dot(q-centre,u));_,a,b,t=_radial_hit(body['positions'],body_ring,centre,n,u,theta)
        w=1-np.clip(station[row]/length,0,1);w=w*w*(3-2*w)
        for key,delta in body['shapes'].items():newpart['shapes'][key][row]=w*((1-t)*delta[a]+t*delta[b])
    # Canonical exact surface coordinates, including attribute-seam copies.
    for dp,bp,values in matches:
        # Added rows are ordered by source face rather than request order.
        candidates=[r for r in rows if abs(station[r])<2e-7 and np.linalg.norm(newpart['positions'][r]-bp)<2e-7]
        need(candidates,'weld correspondence missing after source band deformation')
        for row in candidates:
            newpart['positions'][row]=bp
            for key,value in values.items():newpart['shapes'][key][row]=value
    original_count=len(part['positions']);distal=np.flatnonzero(station[:original_count]>=length)
    need(np.array_equal(newpart['positions'][distal],part['positions'][distal]),'distal hand moved')
    need(np.array_equal(newpart['uv'][:original_count],part['uv']),'source wrist UV rows changed')
    return newbody,newpart,{'moved_vertices':len(moved),'moved_vertex_ids':moved.tolist(),
       'moved_vertex_space':'SIDE_DONOR_AFTER_CUT_AND_BOUNDARY_SPLIT',
       'max_displacement':float(np.max(np.linalg.norm(newpart['positions'][:original_count]-part['positions'],axis=1))),
       'distal_positions_exact':True,'original_uv_rows_exact':True,'body_boundary_splits':br,'donor_boundary_splits':dr,
       'donor_band_source_faces':sorted(set(map(int,newpart['source_face'][list(selected)]))),
       'normal_method':'inverse-transpose of analytic source-band deformation Jacobian; mean one-sided contour-corner derivative; changed band only'}



END_PLANE_OPTION=dict(mode='SOURCE_END_PLANE',baseline_length=.006,end_station=.01)


def validate_end_plane_option(option,length):
    if isinstance(option,dict) and option.get('mode')=='SOURCE_END_PLANE_RELOCATED':
        need(set(option)==set(END_PLANE_OPTION)
             and all(type(x) in (int,float) for x in (length,option['baseline_length'],option['end_station']))
             and np.isfinite([length,option['baseline_length'],option['end_station']]).all()
             and option['baseline_length']==.006 and .01<length<=.05 and option['end_station']==length,
             'bounded relocated source end-plane option required')
        return
    need(isinstance(option,dict) and set(option)==set(END_PLANE_OPTION)
         and option==END_PLANE_OPTION and type(length) in (int,float) and length==.01,
         'exact source end-plane option and 10mm band required')
    need(all(type(option[k]) in (int,float) for k in ('baseline_length','end_station')),
         'finite numeric source end-plane lengths required')


def split_source_station(surface,face_ids,origin,normal,station):
    """Split selected source triangles at one plane, preserving their surface.

    Original rows remain an exact prefix. New rows name source render edges
    and fractions. Coincident UV-seam copies keep distinct attributes.
    """
    fit._mesh(_attributes(surface),surface['faces'])
    ids=np.asarray(face_ids);p=np.asarray(surface['positions']);origin=np.asarray(origin,float);n=fit.unit(normal)
    need(ids.ndim==1 and len(ids)>0 and ids.dtype.kind in 'iu' and len(np.unique(ids))==len(ids)
         and ids.min()>=0 and ids.max()<len(surface['faces']),'valid station face scope required')
    need(origin.shape==(3,) and np.isfinite(origin).all() and type(station) in (int,float)
         and np.isfinite(station),'finite source station required')
    d=(p-origin)@n-station;selected=set(map(int,ids));_,_,edges=_edges(surface)
    for rr in edges.values():
        a,b=rr[0][2:4]
        if d[a]*d[b]<0 and any(r[4] in selected for r in rr):
            need(all(r[4] in selected for r in rr),'incomplete crossing-edge station scope')
    out=copy.deepcopy(surface);added={k:[] for k in ('positions','normals','uv')}
    shape_rows={k:[] for k in surface['shapes']};cache={};records=[];faces=[];materials=[];sources=[];split_faces=[]
    def crossing(a,b):
        key=tuple(sorted((a,b)))
        if key in cache:return cache[key]
        a,b=sorted((a,b),key=lambda v:tuple(p[v]));t=float(d[a]/(d[a]-d[b]))
        need(np.isfinite(t) and 0<t<1,'invalid station source interpolation')
        row=len(p)+len(records);cache[key]=row
        for k in added:
            value=(1-t)*surface[k][a]+t*surface[k][b]
            added[k].append(fit.unit(value) if k=='normals' else value)
        for k in shape_rows:shape_rows[k].append((1-t)*surface['shapes'][k][a]+t*surface['shapes'][k][b])
        records.append(dict(vertex=row,edge=[a,b],t=t));return row
    for fi,tri in enumerate(surface['faces']):
        if fi not in selected or not (d[tri].min()<0<d[tri].max()):pieces=[tri.tolist()]
        else:
            split_faces.append(fi);pieces=[]
            for sign in (-1,1):
                polygon=[]
                for a,b in zip(tri,np.roll(tri,-1)):
                    if sign*d[a]>=0:polygon.append(int(a))
                    if d[a]*d[b]<0:polygon.append(crossing(int(a),int(b)))
                pieces.extend([[polygon[0],polygon[i],polygon[i+1]] for i in range(1,len(polygon)-1)])
        for tri in pieces:
            faces.append(tri);materials.append(surface['materials'][fi]);sources.append(surface['source_face'][fi])
    for k in added:out[k]=np.r_[surface[k],np.asarray(added[k]).reshape(-1,surface[k].shape[1])]
    out['shapes']={k:np.r_[surface['shapes'][k],np.asarray(v).reshape(-1,3)] for k,v in shape_rows.items()}
    out.update(faces=np.asarray(faces,np.int64),materials=np.asarray(materials,np.int64),source_face=np.asarray(sources,np.int64))
    return out,dict(mode='SOURCE_END_PLANE',station=float(station),input_triangles=len(surface['faces']),output_triangles=len(faces),
         vertex_space='SIDE_DONOR_AFTER_CUT_BEFORE_BOUNDARY_SPLIT',new_vertices=records,split_input_face_ids=split_faces,
         split_source_face_ids=sorted(set(map(int,surface['source_face'][split_faces]))))


def _outer_band_faces(part,ring,origin,normal,length):
    station=(part['positions']-np.asarray(origin))@fit.unit(normal);_,labels,edges=_edges(part)
    eligible=np.min(station[part['faces']],axis=1)<length;ring_labels=set(labels[ring]);adjacency=defaultdict(set)
    selected={fi for rr in edges.values() for a,b,_,_,fi in rr if a in ring_labels and b in ring_labels and eligible[fi]}
    for rr in edges.values():
        faces=[r[4] for r in rr if eligible[r[4]]]
        if len(faces)==2:adjacency[faces[0]].add(faces[1]);adjacency[faces[1]].add(faces[0])
    pending=list(selected)
    while pending:
        for fi in adjacency[pending.pop()]-selected:selected.add(fi);pending.append(fi)
    need(selected,'station subdivision exterior scope missing')
    return sorted(selected)


def source_band_orientation(body,part,br,dr,origin,normal,width,length,after,band):
    """Finite analytic centroid-differential comparison, never a surface pass."""
    p=part['positions'];rows=band['donor_boundary_splits']
    raw=np.r_[p,np.asarray([(1-r['t'])*p[r['edge'][0]]+r['t']*p[r['edge'][1]] for r in rows]).reshape(-1,3)]
    faces=after['faces'];changed=np.any(raw!=after['positions'],axis=1);ids=np.flatnonzero(np.any(changed[faces],axis=1))
    centre=np.mean(body['positions'][br],axis=0);opposed=[]
    for fi in ids:
        before=raw[faces[fi]];current=after['positions'][faces[fi]]
        a=np.cross(before[1]-before[0],before[2]-before[0]);b=np.cross(current[1]-current[0],current[2]-current[0])
        need(np.linalg.norm(a)>0 and np.linalg.norm(b)>0,'degenerate station triangle')
        J=source_band_jacobian(before.mean(axis=0),body['positions'],br,p,dr,centre,origin,normal,width,length)
        need(np.isfinite(J).all() and np.linalg.det(J)>0,'nonpositive station centroid Jacobian')
        mapped=np.linalg.solve(J.T,a)
        if np.dot(mapped,b)<=0:opposed.append(int(fi))
    return dict(method='ANALYTIC_SOURCE_CENTROID_DIFFERENTIAL',acceptance_gate=False,checked_faces=len(ids),
        opposed_part_face_ids=opposed,opposed_source_face_ids=sorted(set(map(int,after['source_face'][opposed]))),
        limitations=['Finite centroid samples are not continuous inversion or collision certification.'])


def require_no_new_opposed(baseline,candidate):
    need(set(candidate['opposed_source_face_ids'])<=set(baseline['opposed_source_face_ids']),
         'new opposed source face after station subdivision')


def wrist_surface_identity(surface):
    """Bind local rows to stored float32 source attributes and exact topology."""
    import hashlib
    digest=hashlib.sha256()
    for key in ('positions','normals','uv','faces','materials','source_face'):
        value=np.asarray(surface[key],dtype='<f4' if key in ('positions','normals','uv') else '<i8')
        digest.update(key.encode('ascii')+b'\0')
        digest.update(np.asarray(value.shape,dtype='<i8').tobytes())
        digest.update(value.tobytes(order='C'))
    return digest.hexdigest()


def validate_wrist_patch(option,surface=None):
    need(isinstance(option,dict) and set(option)=={'mode','apex_rows','apex_source_positions','source_surface_array_sha256'}
         and option['mode']=='SOURCE_CHART_DISK_OVERLAY','explicit local wrist patch required')
    rows=option['apex_rows'];pin=option['source_surface_array_sha256']
    need(isinstance(rows,list) and 1<=len(rows)<=16 and all(type(i)is int and i>=0 for i in rows)
         and len(set(rows))==len(rows),'explicit unique wrist apex rows required')
    p=np.asarray(option['apex_source_positions'],float)
    need(p.shape==(len(rows),3) and np.isfinite(p).all(),'finite source wrist apex coordinates required')
    need(isinstance(pin,str) and len(pin)==64 and all(c in '0123456789abcdef' for c in pin),'valid source wrist identity required')
    if surface is not None:
        need(wrist_surface_identity(surface)==pin,'source wrist identity changed')
        need(max(rows)<len(surface['positions']) and np.array_equal(np.asarray(surface['positions'][rows],np.float32),p),'stored source wrist apex coordinates changed')


def unreplaced_wrist_orientation(orientation,mapped,patch):
    """The radial-map diagnostic only applies to faces that retain that map."""
    kept=set(patch['kept_input_face_ids'])
    opposed=[i for i in orientation['opposed_part_face_ids'] if i in kept]
    result={**orientation,'opposed_part_face_ids':opposed,
        'opposed_source_face_ids':sorted(set(map(int,mapped['source_face'][opposed]))),
        'scope':'ORIGINAL_RADIAL_MAP_OUTSIDE_REPLACED_DISKS',
        'original_evaluation_face_count':orientation['checked_faces'],
        'replacement_check':'Independent source-chart orientation, exact coverage and nonadjacent donor intersection checks in local_retopology report.'}
    result.pop('checked_faces')
    return result


def validate_tangent_option(option):
    need(isinstance(option,dict) and set(option)=={'mode','max_displacement'}
         and option['mode']=='SOURCE_CONTOUR_TANGENT_HERMITE','explicit source tangent option required')
    limit=option['max_displacement']
    need(type(limit) in (int,float) and np.isfinite(limit) and 0<limit<=.01,'bounded tangent displacement required')


def _tangent_crossings(surface,changed,*,stored=False):
    """Pair-normalized interval test; tiny wrist areas are not length epsilons."""
    from factory.motion.topology import triangles_intersect
    p=np.asarray(surface['positions'],np.float32 if stored else np.float64).astype(float);f=surface['faces'];tri=p[f]
    lo=tri.min(1);hi=tri.max(1);_,labels=np.unique(p.astype(np.float32),axis=0,return_inverse=True)
    pairs=set();checked=set()
    for i in changed:
        for j in np.flatnonzero(np.all(lo<=hi[i],axis=1)&np.all(hi>=lo[i],axis=1)):
            if i==j or np.intersect1d(labels[f[i]],labels[f[j]]).size:continue
            pair=tuple(sorted((int(i),int(j))))
            if pair in checked:continue
            checked.add(pair);points=np.r_[tri[i],tri[j]];origin=points[0];scale=float(np.ptp(points,axis=0).max())
            need(np.isfinite(scale) and scale>0,'undefined intersection pair scale')
            points=(points-origin)/scale
            if triangles_intersect(points[:3].tolist(),points[3:].tolist(),eps=1e-12):pairs.add(pair)
    return sorted(pairs),len(checked)


def match_source_wrist_tangent(body,source,br,dr,mapped,band,origin,normal,width,length,option):
    """Match a source-measured axial tangent inside the existing wrist band.

    The additional Hermite displacement is zero at both held contours and has
    zero derivative at the distal contour. Geometry normals, not newly authored
    shading normals, supply the two source slopes. No source row is subdivided.
    """
    from blender_scripts.authoring import relay_face_prepare as F,relay_wrist_patch as P
    validate_tangent_option(option)
    n=fit.unit(normal);u=fit.unit(width);v=np.cross(n,u);o=np.asarray(origin,float)
    need(type(length) in (int,float) and np.isfinite(length) and length>0,'finite tangent band required')
    centre=np.mean(body['positions'][br],axis=0)
    bn=F.continuous_source_normals(np.asarray(body['positions'],np.float32).astype(float),body['faces'],body['normals'])
    dn=F.continuous_source_normals(np.asarray(source['positions'],np.float32).astype(float),source['faces'],source['normals'])
    theta=np.unique(np.r_[np.arctan2((body['positions'][br]-centre)@v,(body['positions'][br]-centre)@u),
                         np.arctan2((source['positions'][dr]-centre)@v,(source['positions'][dr]-centre)@u)])
    slopes=[]
    for t in theta:
        _,a,b,k=_radial_hit(body['positions'],br,centre,n,u,t)
        _,c,d,h=_radial_hit(source['positions'],dr,centre,n,u,t)
        B=fit.unit((1-k)*bn[a]+k*bn[b]);D=fit.unit((1-h)*dn[c]+h*dn[d]);direction=np.cos(t)*u+np.sin(t)*v
        need(B@direction>.1 and D@direction>.1,'source tangent is not a supported outward radial surface')
        slopes.append(float(-B@n/(B@direction)+D@n/(D@direction)))
    out=copy.deepcopy(mapped);p=mapped['positions'];s=(p-o)@n
    used=np.unique(mapped['faces']);eligible=np.asarray(band['moved_vertex_ids'],int)
    need(eligible.ndim==1 and len(eligible)>0 and len(np.unique(eligible))==len(eligible)
         and eligible.min()>=0 and eligible.max()<len(p),'explicit tangent band scope required')
    # The source-contour correspondence is exact in stored coordinates. Hold
    # every attribute copy even when a plane dot product has a last-bit residue.
    body_positions={tuple(q) for q in np.asarray(body['positions'],np.float32)}
    boundary=np.array([tuple(q) in body_positions for q in np.asarray(p,np.float32)])
    selected=np.intersect1d(eligible,used);selected=selected[(s[selected]>0)&(s[selected]<length)&~boundary[selected]]
    need(len(selected)>0,'empty interior tangent band scope')
    angle=np.arctan2((p[selected]-centre)@v,(p[selected]-centre)@u)
    slope=np.interp(angle,theta,slopes,period=2*np.pi);z=s[selected]/length
    delta=s[selected]*(1-z)**2*slope
    direction=np.cos(angle)[:,None]*u+np.sin(angle)[:,None]*v
    out['positions'][selected]+=delta[:,None]*direction
    maximum=float(np.linalg.norm(out['positions']-p,axis=1).max())
    need(maximum<=option['max_displacement'],'source tangent displacement exceeds explicit bound')
    changed=np.flatnonzero(np.any(out['positions']!=p,axis=1));faces=np.flatnonzero(np.isin(mapped['faces'],changed).any(1))
    intersection={}
    for stored in (False,True):
        dtype=np.float32 if stored else np.float64
        before=np.asarray(p,dtype).astype(float)[mapped['faces'][faces]]
        after=np.asarray(out['positions'],dtype).astype(float)[mapped['faces'][faces]]
        a=np.cross(before[:,1]-before[:,0],before[:,2]-before[:,0]);b=np.cross(after[:,1]-after[:,0],after[:,2]-after[:,0])
        need(np.all(np.einsum('ij,ij->i',a,b)>0),'source tangent creates opposed/degenerate triangle')
        combined_before=dict(positions=np.r_[body['positions'],mapped['positions']],faces=np.r_[body['faces'],mapped['faces']+len(body['positions'])])
        combined_after=dict(positions=np.r_[body['positions'],out['positions']],faces=combined_before['faces'])
        old_pairs,_=_tangent_crossings(combined_before,faces+len(body['faces']),stored=stored)
        new_pairs,checked=_tangent_crossings(combined_after,faces+len(body['faces']),stored=stored)
        added=set(map(tuple,new_pairs))-set(map(tuple,old_pairs))
        need(not added,'source tangent creates nonadjacent intersection')
        intersection['stored_float32' if stored else 'authoring_float64']=dict(existing_pairs=len(old_pairs),after_pairs=len(new_pairs),new_pairs=[],tested_pairs=checked,
            predicate='PAIR_NORMALIZED_INTERVAL',normalized_epsilon=1e-12)
    need(P._defects(mapped)==P._defects(out),'source tangent changes stored topology defects')
    # Finite seam comparison uses actual face areas on each side, independently
    # of the requested derivative and the later shader normal policy.
    before_n=F.continuous_source_normals(np.asarray(p,np.float32).astype(float),mapped['faces'],mapped['normals'])
    after_n=F.continuous_source_normals(np.asarray(out['positions'],np.float32).astype(float),out['faces'],out['normals'])
    lookup={tuple(q):i for i,q in enumerate(np.asarray(body['positions'],np.float32))}
    pairs=[(i,lookup[tuple(np.asarray(p[i],np.float32))]) for i in used if boundary[i]]
    need(pairs,'tangent seam correspondence missing')
    def angles(nn):
        return np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i',nn[[i for i,j in pairs]],bn[[j for i,j in pairs]]),-1,1)))
    old=angles(before_n);new=angles(after_n)
    out['normals'][used]=before_n[used];out['normals'][changed]=after_n[changed]
    return out,dict(schema='af-relay-source-tangent-join/1',acceptance_gate=False,mode=option['mode'],
        source_slope_delta_min=float(np.float32(min(slopes))),source_slope_delta_max=float(np.float32(max(slopes))),
        source_contour_samples=len(theta),changed_vertex_ids=changed.tolist(),changed_face_ids=faces.tolist(),
        normal_active_vertex_ids=changed.tolist(),
        held_boundary_exact=True,held_distal_exact=True,uv_faces_materials_shapes_exact=True,
        geometry_delta=dict(maximum=float(np.float32(maximum)),changed_vertices=len(changed)),intersection_check=intersection,
        scalar_summary_encoding='FLOAT32_SLOPE_AND_DISPLACEMENT_SUMMARIES_ONLY',
        seam_geometry=dict(pairs=len(pairs),before_max_degrees=float(old.max()),after_max_degrees=float(new.max()),
                           before_mean_degrees=float(old.mean()),after_mean_degrees=float(new.mean())),
        limitations=['Finite triangle-direction and interval-intersection controls, not continuous-volume proof.',
                     'Coplanar overlaps are outside the interval predicate; live wrist appearance remains unverified.'])


def subdivided_source_band_join(body,part,br,dr,origin,normal,width,length,option,*,local_retopology=None,tangent_join=None):
    validate_end_plane_option(option,length)
    base=source_band_join(body,part,br,dr,origin,normal,width,option['baseline_length'])
    baseline=source_band_orientation(body,part,br,dr,origin,normal,width,option['baseline_length'],base[1],base[2])
    ids=_outer_band_faces(part,dr,origin,normal,length)
    split,record=split_source_station(part,ids,origin,normal,length)
    result=source_band_join(body,split,br,dr,origin,normal,width,length,
                           end_plane_rows=[r['vertex'] for r in record['new_vertices']])
    orientation=source_band_orientation(body,split,br,dr,origin,normal,width,length,result[1],result[2])
    if local_retopology is not None:
        from blender_scripts.authoring import relay_wrist_patch as patch
        # Reconstruct the unwarped source using the very same cut/split rows.
        requests=[dict(r,position=((1-r['t'])*split['positions'][r['edge'][0]]+r['t']*split['positions'][r['edge'][1]]).tolist())
                  for r in result[2]['donor_boundary_splits']]
        raw=split_boundary(split,requests)[0]
        validate_wrist_patch(local_retopology,raw)
        try:
            corrected,proof=patch.retopologize_source_band(raw,result[1],local_retopology['apex_rows'],
                    origin=origin,normal=normal,held_station=length)
        except patch.Refused as exc:raise Refused(str(exc)) from exc
        need(proof['geometry_delta']['maximum']<=.0025,'local wrist correction exceeds 2.5mm bound')
        original_orientation=orientation
        orientation=unreplaced_wrist_orientation(orientation,result[1],proof)
        proof['source_identity']=copy.deepcopy(local_retopology)
        proof['radial_map_before_replacement']=original_orientation
        record['local_retopology']=proof
        band=copy.deepcopy(result[2])
        band['moved_vertex_ids']=sorted(set(band['moved_vertex_ids'])|set(proof['new_vertex_ids']))
        band['moved_vertices']=len(band['moved_vertex_ids'])
        band['moved_vertex_space']='SIDE_DONOR_AFTER_CUT_BOUNDARY_SPLIT_AND_LOCAL_RETOPOLOGY'
        band['normal_method']+='; local disks use per-source/coarse-triangle tangent transport'
        result=(result[0],corrected,band)
    require_no_new_opposed(baseline,orientation)
    record.update(baseline_length=option['baseline_length'],baseline_orientation=baseline,orientation=orientation,no_new_opposed_source_faces=True)
    if tangent_join is not None:
        corrected,proof=match_source_wrist_tangent(result[0],part,br,dr,result[1],result[2],origin,normal,width,length,tangent_join)
        result=(result[0],corrected,result[2]);record['tangent_join']=proof
    if option['mode']=='SOURCE_END_PLANE_RELOCATED':record['parameter_mode']=option['mode']
    return (*result,record)

def compile_source_band(face_body,original_body_faces,donor,sides,*,topology_coordinates='AUTHORING_FLOAT64'):
    need(set(sides)=={'Left','Right'},'exact bilateral side scope required')
    body=copy.deepcopy(face_body);before=topology(body,coordinate_encoding=topology_coordinates);claimed=set();records={};caps=[];donor_maps={}
    for side in ('Left','Right'):
        s=sides[side]
        if 'wrist_tangent_join' in s:
            need('transition_subdivision' in s and 'local_retopology' in s,'tangent correction requires explicit source subdivision and patch')
            validate_tangent_option(s['wrist_tangent_join'])
        ids=s['body_original_face_ids'];need(not claimed.intersection(ids),'overlapping bilateral source scopes');claimed.update(ids)
        need(s['reflection'] is (side=='Right'),'explicit side chirality required')
        length=s['donor_station_offset'];need(type(length)in(int,float) and np.isfinite(length) and length>0,'positive explicit transition length required')
        if 'transition_subdivision' in s:validate_end_plane_option(s['transition_subdivision'],length)
        n=fit.unit(s['normal']);o=np.asarray(s['origin'],float);u=fit.unit(s['width_axis']);_xy([o],n,u)
        cut=cut_surface(body,map_source_faces(body,original_body_faces,ids),o,n,keep_positive=False);body=cut['surface']
        loops=plane_boundaries(body,o,n);need(len(loops)==1,'body cut must have one contour');br=loops[0]
        attrs,df=fit.transform_attributes(donor['attributes'],donor['faces'],s['matrix'],declared_reflection=s['reflection'])
        part={'positions':attrs['POSITION'],'normals':attrs['NORMAL'],'uv':attrs['TEXCOORD_0'],'faces':df,'materials':np.asarray(donor['materials']),
              'source_face':np.asarray(donor['source_face']),'shapes':{}}
        dc=cut_surface(part,np.arange(len(df)),o,n,keep_positive=True);part=dc['surface'];loops=plane_boundaries(part,o,n)
        need(len(loops)==2,'donor cut must expose outer and inner contours')
        areas=[abs(sum(_cross(a,b) for a,b in zip(_xy(part['positions'][r],n,u),np.roll(_xy(part['positions'][r],n,u),-1,axis=0)))) for r in loops]
        outer,inner=[loops[i] for i in np.argsort(areas)[::-1]]
        subdivision=None
        if 'transition_subdivision' in s:
            body,part,band,subdivision=subdivided_source_band_join(body,part,br,outer,o,n,u,length,s['transition_subdivision'],local_retopology=s.get('local_retopology'),tangent_join=s.get('wrist_tangent_join'))
        else:body,part,band=source_band_join(body,part,br,outer,o,n,u,length)
        body,start=_append_surface(body,part)
        donor_maps[side]={'precompaction_triangles':(part['faces']+start).tolist(),
             'source_target_face_ids':part['source_face'].tolist(),'material_slots':part['materials'].tolist(),
             'precompaction_vertex_ids':list(range(start,start+len(part['positions']))),'vertex_count':len(part['positions']),
             'transition_modified_precompaction_vertices':[start+v for v in band['moved_vertex_ids']],
             'repaired_donor_vertex_count':len(donor['attributes']['POSITION']),
             'matrix_donor_target_to_body_target':copy.deepcopy(s['matrix']),'winding_reversed':s['reflection'],
             'source_atlas_faces_have_target_id':-1}
        inner=[x+start for x in inner];closure=cap(body['positions'],inner,n,u)
        base=len(body['faces']);body['faces']=np.r_[body['faces'],closure];body['materials']=np.r_[body['materials'],np.full(len(closure),7,np.int64)]
        body['source_face']=np.r_[body['source_face'],np.full(len(closure),-1,np.int64)]
        caps.append({'side':side,'faces':list(range(base,base+len(closure))),'precompaction_triangles':closure.tolist(),
                     'material_index':7,'role':'AUTHORED_HIDDEN_INTERIOR_CAP_UNTEXTURED'})
        records[side]={'body_cut':cut['provenance'],'donor_cut':dc['provenance'],'source_band':band,'donor_vertex_offset':start,'inner_ring':inner}
        if subdivision is not None:records[side]['station_subdivision']=subdivision
    lookup=defaultdict(list)
    for i,triangle in enumerate(body['faces']):lookup[tuple(map(int,triangle))].append(i)
    for side,mapping in donor_maps.items():
        ids=[]
        for triangle in mapping['precompaction_triangles']:
            matches=lookup[tuple(triangle)];need(len(matches)==1,'donor final triangle correspondence missing or ambiguous');ids.append(matches[0])
        mapping['final_face_ids']=ids;records[side]['donor_mapping']=mapping
    for patch in caps:
        ids=[]
        for triangle in patch['precompaction_triangles']:
            matches=lookup[tuple(triangle)];need(len(matches)==1,'cap final triangle correspondence missing or ambiguous');ids.append(matches[0])
        patch['faces']=ids
    after=topology(body,coordinate_encoding=topology_coordinates)
    for key in before:need(after[key]<=before[key],'integration adds '+key)
    assert_no_new_defects(face_body,body)
    if topology_coordinates=='STORED_FLOAT32':
        assert_no_new_defects({**face_body,'positions':np.asarray(face_body['positions'],np.float32)},
                             {**body,'positions':np.asarray(body['positions'],np.float32)})
    for key in ('positions','normals','uv'):
        need(np.array_equal(body[key][:len(face_body[key])],face_body[key]),'original body '+key+' prefix changed')
    for key,delta in face_body['shapes'].items():need(np.array_equal(body['shapes'][key][:len(delta)],delta),'original facial shape changed')
    return {'body':body,'sides':records,'patches':caps,'report':{'status':'COMPILED_SOURCE_BAND_DIAGNOSTIC','acceptance_gate':False,'exportable':False,
         'topology_before':before,'topology_after':after,'triangles':len(body['faces']),
         **({'topology_coordinate_encoding':topology_coordinates} if topology_coordinates=='STORED_FLOAT32' else {}),
         'limits':['Bounded source-band surface deformation, not unchanged wrist geometry.','Hidden interior cap is authored and untextured.',
                   'No Blender scene, weight, self-intersection, visual or runtime acceptance.']}}


def compact_output(body):
    """Remove only unused attribute rows; preserve faces, corners and all keys.

    Existing cut/transition provenance remains in PRECOMPACTION render IDs.
    Both maps are retained so source face/shape masks cannot silently drift.
    """
    p=np.asarray(body['positions']);f=np.asarray(body['faces']);n=len(p)
    need(p.ndim==2 and p.shape[1]==3 and f.ndim==2 and f.shape[1]==3 and len(f)>0
         and f.dtype.kind in 'iu' and f.min()>=0 and f.max()<n,'invalid compaction geometry')
    for key,width in [('positions',3),('normals',3),('uv',2)]:
        a=np.asarray(body[key]);need(a.shape==(n,width) and np.isfinite(a).all(),'invalid compaction '+key)
    for key,delta in body['shapes'].items():
        a=np.asarray(delta);need(a.shape==p.shape and np.isfinite(a).all(),'invalid compaction shape '+key)
    for key in ('materials','source_face'):
        a=np.asarray(body[key]);need(a.shape==(len(f),) and a.dtype.kind in 'iu','invalid face metadata '+key)
    used=np.unique(f);mapping=np.full(n,-1,np.int64);mapping[used]=np.arange(len(used))
    out=copy.deepcopy(body)
    for key in ('positions','normals','uv'):out[key]=body[key][used].copy()
    out['faces']=mapping[f];out['shapes']={k:d[used].copy() for k,d in body['shapes'].items()}
    return out,{'new_to_old':used.tolist(),'old_to_new':mapping.tolist(),'removed_unused_vertices':int(n-len(used)),
                'provenance_vertex_space':'PRECOMPACTION_RENDER_VERTEX_IDS'}


def storage_values(data):
    from blender_scripts.authoring import relay_source_import as importer
    positions=importer.convert_positions(data['positions']);normals=importer.convert_positions(data['normals']).astype(float)
    lengths=np.linalg.norm(normals,axis=1);need(np.isfinite(lengths).all() and np.all(lengths>1e-12),'invalid stored normal values')
    normals=(normals/lengths[:,None]).astype(np.float32)
    uv=importer.convert_uv(data['uv'])[data['faces']].reshape(-1,2)
    keys={}
    if data.get('shapes'):
        keys={'Basis':positions,**{name:importer.convert_positions(data['positions']+delta) for name,delta in data['shapes'].items()}}
    return dict(positions=positions,normals=normals,uv=uv,faces=np.asarray(data['faces']),materials=np.asarray(data['materials']),shape_coordinates=keys)


def verify_stored_arrays(data,actual):
    """Compare real Blender storage to the recompiled arrays, not just counts."""
    want=storage_values(data)
    for key in ('positions','normals','uv','faces','materials'):
        need(key in actual and np.array_equal(actual[key],want[key]),'actual mesh '+key+' differs')
    need(np.array_equal(actual['matrix'],np.eye(4)),'unexpected object transform')
    need(actual['normal_storage']=={'name':'custom_normal','domain':'POINT','type':'FLOAT_VECTOR','length':len(want['positions'])},'exact POINT normal storage required')
    need(actual['uv_names']==['UVMap'] and actual['uv_active']=='UVMap' and actual['uv_render']==['UVMap'],'active/render UVMap required')
    keys=actual['shape_coordinates'];need(list(keys)==list(want['shape_coordinates']),'actual shape inventory/order differs')
    for name,value in want['shape_coordinates'].items():need(np.array_equal(keys[name],value),'actual shape '+name+' differs')
    expected=want['normals'][want['faces']].reshape(-1,3);got=np.asarray(actual['corner_normals'])
    need(got.shape==expected.shape and np.isfinite(got).all(),'invalid actual corner normals')
    error=float(np.max(np.abs(got-expected)));need(error<=.0002,'actual corner normal precision exceeds fixed bound')
    return error


def key_settings(snapshot):
    need(isinstance(snapshot,dict),'prepared body has no shape keys')
    return {**{k:copy.deepcopy(v) for k,v in snapshot.items() if k!='blocks'},
            'blocks':[{k:copy.deepcopy(v) for k,v in block.items() if k!='coordinates'} for block in snapshot['blocks']]}


def check_attribute_scope(records):
    allowed={'position':('POINT','FLOAT_VECTOR'),'custom_normal':('POINT','FLOAT_VECTOR'),'UVMap':('CORNER','FLOAT2'),
         '.edge_verts':('EDGE','INT32_2D'),'.corner_vert':('CORNER','INT'),'.corner_edge':('CORNER','INT'),
         'material_index':('FACE','INT'),'sharp_face':('FACE','BOOLEAN'),'sharp_edge':('EDGE','BOOLEAN'),
         '.select_vert':('POINT','BOOLEAN'),'.select_edge':('EDGE','BOOLEAN'),'.select_poly':('FACE','BOOLEAN')}
    for row in records:
        need(row['name'] in allowed and (row['domain'],row['type'])==allowed[row['name']],
             'unsupported mesh attribute would be lost: '+row['name'])


def verify_structural_attributes(attributes,mesh):
    """Blender 4.5 built-ins must be aliases of the checked mesh structure.

    Pinned io_scene_fbx/fbx_utils.py declares .edge_verts as EDGE/INT32_2D
    (the RNA enum includes D), with two integers in its ``value`` property.
    No arbitrary hidden attribute is ignored. Corner links are checked against
    polygon winding as well as the public MeshVertex/Edge/Loop views.
    """
    p=np.asarray(mesh['positions']);e=np.asarray(mesh['edges']);f=np.asarray(mesh['faces'])
    lv=np.asarray(mesh['loop_vertices']);le=np.asarray(mesh['loop_edges'])
    starts=np.asarray(mesh['loop_starts']);totals=np.asarray(mesh['loop_totals'])
    need(p.ndim==2 and p.shape[1]==3 and len(p)>0 and np.isfinite(p).all(),'invalid structural positions')
    need(e.ndim==2 and e.shape[1]==2 and len(e)>0 and e.dtype.kind in 'iu'
         and e.min()>=0 and e.max()<len(p),'invalid structural edge endpoints')
    need(f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.dtype.kind in 'iu'
         and f.min()>=0 and f.max()<len(p),'invalid structural polygon vertices')
    count=len(f)*3
    need(lv.shape==le.shape==(count,) and lv.dtype.kind in 'iu' and le.dtype.kind in 'iu'
         and lv.min()>=0 and lv.max()<len(p) and le.min()>=0 and le.max()<len(e),'invalid structural corners')
    need(starts.dtype.kind in 'iu' and totals.dtype.kind in 'iu'
         and np.array_equal(starts,np.arange(0,count,3))
         and np.array_equal(totals,np.full(len(f),3)),'polygon loop ranges differ from triangle structure')
    need(np.array_equal(lv,f.reshape(-1)),'polygon winding differs from corner vertices')
    next_vertex=np.roll(f,-1,axis=1).reshape(-1)
    need(np.array_equal(np.sort(e[le],axis=1),np.sort(np.column_stack((lv,next_vertex)),axis=1)),
         'corner edge endpoints differ from consecutive polygon vertices')
    for name,want in [('position',p),('.edge_verts',e),('.corner_vert',lv),('.corner_edge',le)]:
        need(name in attributes and np.array_equal(attributes[name],want),'structural attribute differs from mesh: '+name)


def _read_object(obj):
    from blender_scripts.authoring import relay_rig as rig
    need(obj.type=='MESH' and obj.parent is None and not obj.modifiers and not obj.vertex_groups
         and not obj.constraints and not obj.animation_data and not obj.data.animation_data,'unrigged undriven source mesh required')
    me=obj.data;layer=me.attributes.get('custom_normal')
    need(layer is not None,'missing original point normal attribute')
    need(me.uv_layers.active is not None,'missing original active UV')
    check_attribute_scope([{'name':a.name,'domain':a.domain,'type':a.data_type} for a in me.attributes])
    need(all(len(p.vertices)==3 and p.use_smooth for p in me.polygons),'smooth source triangles required')
    structural={'positions':np.array([v.co[:] for v in me.vertices],np.float32),
        'edges':np.array([e.vertices[:] for e in me.edges],np.int64),
        'faces':np.array([p.vertices[:] for p in me.polygons],np.int64),
        'loop_vertices':np.array([l.vertex_index for l in me.loops],np.int64),
        'loop_edges':np.array([l.edge_index for l in me.loops],np.int64),
        'loop_starts':np.array([p.loop_start for p in me.polygons],np.int64),
        'loop_totals':np.array([p.loop_total for p in me.polygons],np.int64)}
    attributes={}
    for name,field,width,dtype in [('position','vector',3,np.float32),('.edge_verts','value',2,np.int64),
                                  ('.corner_vert','value',1,np.int64),('.corner_edge','value',1,np.int64)]:
        attr=me.attributes.get(name);need(attr is not None,'missing structural mesh attribute: '+name)
        attributes[name]=np.array([getattr(v,field)[:] if width>1 else getattr(v,field) for v in attr.data],dtype=dtype)
    verify_structural_attributes(attributes,structural)
    shapes=rig._shape_snapshot(obj)
    if shapes is not None:
        rig.bind_shape_keys(shapes,np.array([v.co[:] for v in me.vertices],np.float32),{'shape_keys_sha256':rig.array_fingerprint(shapes)})
    return {'positions':structural['positions'],'faces':structural['faces'],
        'uv':np.array([v.uv[:] for v in me.uv_layers.active.data],np.float32),
        'normals':np.array([v.vector[:] for v in layer.data],np.float32),
        'corner_normals':np.array([v.vector[:] for v in me.corner_normals],np.float32),
        'materials':np.array([p.material_index for p in me.polygons],np.int64),'matrix':np.array(obj.matrix_world),
        'normal_storage':{'name':layer.name,'type':layer.data_type,'domain':layer.domain,'length':len(layer.data)},
        'uv_names':[v.name for v in me.uv_layers],'uv_active':me.uv_layers.active.name,
        'uv_render':[v.name for v in me.uv_layers if v.active_render],
        'shape_coordinates':{} if shapes is None else {b['name']:b['coordinates'] for b in shapes['blocks']}}


def output_paths(job,root):
    def resolve(p):
        p=Path(p);return (p if p.is_absolute() else Path(root)/p).resolve()
    staging=resolve(job['staging'])
    need(staging.is_relative_to(resolve('builds/_work')),'staging outside mutable work namespace')
    need(not staging.exists(),'fresh hand staging required')
    need(resolve(job['receipt'])==staging/'receipt.json','fixed staging receipt required')
    return dict(staging=staging,candidate=staging/'hand.blend',report=staging/'report.json',proof=staging/'proof.json',receipt=staging/'receipt.json')


def _write(path,data):
    need(not path.exists(),'output already exists: '+str(path))
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n','utf-8')


def _rebuild_body(bpy,obj,data,materials,settings):
    """Replace only body mesh data, retaining the object and all face metadata."""
    want=storage_values(data);old=obj.data;me=bpy.data.meshes.new('Relay_HandIntegratedBody')
    me.from_pydata(want['positions'].tolist(),[],want['faces'].tolist());me.update()
    for mat in materials:me.materials.append(mat)
    for polygon,slot in zip(me.polygons,want['materials']):polygon.material_index=int(slot);polygon.use_smooth=True
    uv=me.uv_layers.new(name='UVMap');uv.active_render=True;uv.data.foreach_set('uv',want['uv'].ravel())
    layer=me.attributes.new(name='custom_normal',type='FLOAT_VECTOR',domain='POINT')
    need(layer.name=='custom_normal' and layer.domain=='POINT' and layer.data_type=='FLOAT_VECTOR','exact point normal storage unavailable')
    layer.data.foreach_set('vector',want['normals'].ravel());me.update();obj.data=me
    need(list(want['shape_coordinates'])==[b['name'] for b in settings['blocks']],'compiled/input shape order differs')
    blocks={}
    for row in settings['blocks']:
        key=obj.shape_key_add(name=row['name'],from_mix=False);key.data.foreach_set('co',want['shape_coordinates'][row['name']].ravel());blocks[row['name']]=key
    for row in settings['blocks']:
        key=blocks[row['name']];key.relative_key=blocks[row['relative_key']]
        for name in ('value','slider_min','slider_max','mute','interpolation','vertex_group'):setattr(key,name,row[name])
    me.shape_keys.use_relative=settings['use_relative'];me.shape_keys.eval_time=settings['eval_time']
    obj.show_only_shape_key=settings['show_only_shape_key'];obj.active_shape_key_index=settings['active_shape_key_index']
    need(old.users==0,'old body mesh unexpectedly shared');bpy.data.meshes.remove(old)


def run_blender(job,paths,result):
    import bpy
    from blender_scripts.authoring import relay_face_prepare as face,relay_rig as rig
    from factory.qa import functional_hand as contract
    normal=face.normal_stage
    bpy.ops.wm.open_mainfile(filepath=str(result['paths']['face_scene']),load_ui=False)
    names=set(contract.OBJECTS)
    need({o.name for o in bpy.data.objects}==names and {o.name for o in bpy.context.scene.objects}==names,'exact parent face object inventory required')
    original=face._scene_snapshot(bpy)
    need(original==result['parent_report']['scene']['after'],'actual face scene differs from parent receipt')
    body=bpy.data.objects['Relay_Body'];props=copy.deepcopy(dict(body.items()))
    input_keys=rig._shape_snapshot(body);settings=key_settings(input_keys)
    contract.validate_key_settings(settings,['Basis',*result['face_result']['body']['shapes']])
    input_data={'Relay_Body':result['face_result']['body'],**{f'Relay_{s.capitalize()}Eye':d for s,d in result['eyes'].items()}}
    for name,data in input_data.items():verify_stored_arrays(data,_read_object(bpy.data.objects[name]))
    old_materials=list(body.data.materials);need(len(old_materials)==5,'exact original five face materials required')
    imported={};materials=old_materials.copy()
    for role in ('target_hand','source_hand'):
        obj=normal._import(bpy,result['targets'][role],'Relay_Imported_'+role)
        snapshot=normal._material_snapshot(obj);contract.validate_material(snapshot,result['targets'][role],normal=role=='source_hand')
        imported['imported_'+role+'_material']=snapshot;materials.append(obj.data.materials[0]);temp_mesh=obj.data
        bpy.data.objects.remove(obj,do_unlink=True);need(temp_mesh.users==0,'temporary donor mesh unexpectedly shared');bpy.data.meshes.remove(temp_mesh)
    cap=bpy.data.materials.new('Relay_HiddenWristInterior');cap.use_nodes=True;shader=cap.node_tree.nodes.get('Principled BSDF')
    settings_cap=result['parameters']['hidden_cap']
    for socket,value in [('Base Color',settings_cap['base_color']),('Metallic',settings_cap['metallic']),('Roughness',settings_cap['roughness'])]:shader.inputs[socket].default_value=value
    materials.append(cap)
    _rebuild_body(bpy,body,result['body'],materials,settings)
    need(dict(body.items())==props,'existing facial object metadata changed')
    bpy.context.view_layer.update();bpy.context.evaluated_depsgraph_get().update()
    expected={'Relay_Body':result['body'],**{f'Relay_{s.capitalize()}Eye':d for s,d in result['eyes'].items()}}
    errors={name:verify_stored_arrays(data,_read_object(bpy.data.objects[name])) for name,data in expected.items()}
    before=face._scene_snapshot(bpy);before_settings=key_settings(rig._shape_snapshot(body))
    need(before_settings==settings,'hand construction changed facial key settings')
    for name in contract.OBJECTS[1:]:need(before[name]==original[name],'hand construction changed an eye object')
    need(before['Relay_Body']['materials'][:5]==original['Relay_Body']['materials'],'hand construction changed a face material')
    contract.validate_cap(before['Relay_Body']['materials'][7])
    evaluated=body.evaluated_get(bpy.context.evaluated_depsgraph_get());mesh=evaluated.to_mesh()
    try:need(np.array_equal(np.array([v.co[:] for v in mesh.vertices],np.float32),storage_values(result['body'])['positions']),'evaluated neutral differs from compiled body')
    finally:evaluated.to_mesh_clear()
    need(not paths['candidate'].exists(),'fresh candidate required')
    bpy.ops.wm.save_as_mainfile(filepath=str(paths['candidate']),check_existing=False)
    _sr_stage_report.write_stage_report(_SRPath(str(paths['candidate'])), stage='relay_hand_integrate')
    bpy.ops.wm.open_mainfile(filepath=str(paths['candidate']),load_ui=False)
    need({o.name for o in bpy.data.objects}==names and {o.name for o in bpy.context.scene.objects}==names,'saved object inventory differs')
    after=face._scene_snapshot(bpy);after_settings=key_settings(rig._shape_snapshot(bpy.data.objects['Relay_Body']))
    need(before==after and settings==after_settings,'saved/reopened hand scene differs')
    for name,data in expected.items():
        errors[name]=max(errors[name],verify_stored_arrays(data,_read_object(bpy.data.objects[name])))
    return {'blender_version':bpy.app.version_string,'input':original,'before':before,'after':after,'saved_reloaded_exact':True,
         'key_settings':{'input':settings,'before':before_settings,'after':after_settings},
         'float_vector_point_normal_max_component_error':errors,**imported,
         'normal_runtime_render_compatibility':'UNVERIFIED; no render or Unity test performed by this stage'}


def run(job,job_path,*,repo_root=REPO):
    from factory.supervisor.lease import assert_inherited_transaction
    assert_inherited_transaction(STAGE)  # Before importing bpy or staging anything.
    from blender_scripts.qa import normal_transfer_surface as normal
    from factory.qa import functional_hand as contract
    from tools.lb_qa import require_product_authority
    launch=normal.verify_attested_job(job,job_path)
    authority=require_product_authority(STAGE,(),repo_root=repo_root,product=job.get('avatar_id') or job.get('product'),job=job)
    need(authority is not None,'registered current hand writer required')
    need(job.get('derivation')==DERIVATION,'unsupported hand derivation')
    contract.shape(job.get('construction_source'));contract.acceptance(job.get('acceptance'))
    result=contract.reconstruct(job['construction_source'],repo_root)
    finish=contract._prepare_in_process_postflight(job,job_path,result,repo_root,launch)
    paths=output_paths(job,repo_root);paths['staging'].mkdir(parents=True,exist_ok=False)
    try:
        scene=run_blender(job,paths,result);binding=job['construction_source']
        sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for role,path in result['paths'].items():need(sha(path)==binding[role]['sha256'],'input changed during hand integration: '+role)
        need(sha(job_path)==launch['sha256'],'attested job changed during hand integration')
        candidate={'path':'hand.blend','sha256':sha(paths['candidate'])}
        report={'schema':'af-functional-hand-report/1','status':contract.STATUS,'acceptance_gate':False,'runtime_ready':False,
             'construction_source':binding,'launcher_binding':launch,'candidate':candidate,'scene':scene,
             **{k:result[k] for k in ('construction','repair','sides','patches')},'features':contract.FEATURES,
             **result['blink_frame_fields'],
             'limitations':['Source band, cuts and hidden caps are authored technical preparation, not unchanged wrist geometry.',
               'All original facial expressions retained; parent facial appearance defects remain unresolved.',
               'No skin weights, rig, fist sweep, joint motion, live visual approval, Unity or VRChat testing.',
               'Inherited topology defects remain; local non-worsening checks do not prove self-intersection-free geometry.']}
        proof={'schema':'af-functional-hand-proof/1','candidate':candidate,'construction_source':binding,'acceptance_gate':False,'runtime_ready':False,**contract.evidence(result)}
        _write(paths['report'],report);_write(paths['proof'],proof)
        receipt={'schema':'af-functional-hand-receipt/1','operation_id':job['operation_id'],'action':job['action'],'lineage_id':job['lineage_id'],
             'derivation':DERIVATION,'construction_source':binding,'acceptance':job['acceptance'],'job':launch,'candidate':candidate,
             'report':{'path':'report.json','sha256':sha(paths['report'])},'proof':{'path':'proof.json','sha256':sha(paths['proof'])},
             'output_objects':contract.OBJECTS,'status':contract.STATUS,'acceptance_gate':False,'runtime_ready':False}
        problems=finish({**job,'repo_root':str(repo_root)},receipt,paths['staging']);need(not problems,'hand postflight refused: '+repr(problems))
        _write(paths['receipt'],receipt);return receipt
    except Exception as exc:
        if not (paths['staging']/'error.json').exists():_write(paths['staging']/'error.json',{'error':str(exc),'acceptance_gate':False,'candidate_accepted':False})
        raise


def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args(argv)
    path=Path(args.job).resolve();return run(json.loads(path.read_text('utf-8')),path)


if __name__=='__main__':main(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
