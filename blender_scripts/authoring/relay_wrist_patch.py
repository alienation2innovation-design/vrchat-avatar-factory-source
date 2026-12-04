"""Source-chart-preserving local wrist disk retopology.

Pure numerical helper: no files, applications, configuration, or authority edits.
The caller supplies the exact unwarped and mapped surfaces after the same source
cuts. Only the selected apex one-rings are retriangulated. A rational overlay
retains each source UV/material domain; it does not average across an atlas seam.
This is a finite geometric check, not visual/runtime approval or a volume proof.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from fractions import Fraction as Q
import copy
import hashlib
import math
import numpy as np


class Refused(RuntimeError):pass


def _need(ok,message):
    if not ok:raise Refused(message)


def _unit(value):
    value=np.asarray(value,float);length=float(np.linalg.norm(value))
    _need(np.isfinite(value).all() and length>0,'undefined patch frame/normal')
    return value/length


def _hash(value):return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
def _cross(a,b):return a[0]*b[1]-a[1]*b[0]
def _sub(a,b):return a[0]-b[0],a[1]-b[1]
def _orient(a,b,c):return _cross(_sub(b,a),_sub(c,a))
def _area(poly):return sum(_cross(a,b) for a,b in zip(poly,poly[1:]+poly[:1]))/2


def _bary(point,tri):
    a,b,c=tri;den=_orient(a,b,c);_need(den>0,'nonpositive source chart triangle')
    return _orient(point,b,c)/den,_orient(a,point,c)/den,_orient(a,b,point)/den


def _clip(subject,triangle):
    """Exact rational convex clipping in the measured parameter domain."""
    p=list(subject)
    for a,b in zip(triangle,triangle[1:]+triangle[:1]):
        out=[]
        for x,y in zip(p,p[1:]+p[:1]):
            dx,dy=_orient(a,b,x),_orient(a,b,y)
            if dx>=0:out.append(x)
            if dx*dy<0:
                t=dx/(dx-dy);out.append((x[0]+t*(y[0]-x[0]),x[1]+t*(y[1]-x[1])))
        p=[]
        for q in out:
            if not p or q!=p[-1]:p.append(q)
        if len(p)>1 and p[0]==p[-1]:p.pop()
        if len(p)<3:return []
    return p if _area(p)>0 else []


def _strict_cross(a,b,c,d):
    return _orient(a,b,c)*_orient(a,b,d)<0 and _orient(c,d,a)*_orient(c,d,b)<0


def _inside(p,poly):
    winding=0
    for a,b in zip(poly,poly[1:]+poly[:1]):
        if _orient(a,b,p)==0 and min(a[0],b[0])<=p[0]<=max(a[0],b[0]) and min(a[1],b[1])<=p[1]<=max(a[1],b[1]):return True
        if a[1]<=p[1]<b[1] and _orient(a,b,p)>0:winding+=1
        elif b[1]<=p[1]<a[1] and _orient(a,b,p)<0:winding-=1
    return winding!=0


def _simple(poly):
    n=len(poly)
    if len(set(poly))!=n:return False
    for i in range(n):
        for j in range(i+1,n):
            if len({i,(i+1)%n,j,(j+1)%n})<4:continue
            a,b,c,d=poly[i],poly[(i+1)%n],poly[j],poly[(j+1)%n]
            if _strict_cross(a,b,c,d):return False
            # Non-adjacent touching or overlapping edges are also not simple.
            for p,x,y in ((a,c,d),(b,c,d),(c,a,b),(d,a,b)):
                if _orient(x,y,p)==0 and min(x[0],y[0])<=p[0]<=max(x[0],y[0]) and min(x[1],y[1])<=p[1]<=max(x[1],y[1]):return False
    return True


def _coarse(poly,world,normal):
    """Bounded deterministic minimax aspect triangulation, no vertex motion."""
    n=len(poly);_need(3<=n<=256 and _area(poly)>0 and _simple(poly),'invalid source disk boundary')
    def diagonal(i,j):
        if (i-j)%n in (1,n-1):return True
        a,b=poly[i],poly[j];middle=((a[0]+b[0])/2,(a[1]+b[1])/2)
        return _inside(middle,poly) and not any(_strict_cross(a,b,poly[k],poly[(k+1)%n]) for k in range(n) if len({i,j,k,(k+1)%n})==4)
    valid={(i,j):diagonal(i,j) for i in range(n) for j in range(i+1,n)};cost={};choice={}
    for i in range(n-1):cost[i,i+1]=0
    for size in range(2,n):
        for i in range(n-size):
            j=i+size
            if not valid[i,j]:continue
            for k in range(i+1,j):
                if (i,k) not in cost or (k,j) not in cost or _orient(poly[i],poly[k],poly[j])<=0:continue
                tri=world[[i,k,j]];cross=np.cross(tri[1]-tri[0],tri[2]-tri[0]);double_area=np.linalg.norm(cross)
                if double_area<=0 or cross@normal<=0:continue
                aspect=float(np.sum(np.linalg.norm(np.roll(tri,-1,axis=0)-tri,axis=1)**2)/double_area)
                value=max(cost[i,k],cost[k,j],aspect)
                if (i,j) not in cost or value<cost[i,j]:cost[i,j]=value;choice[i,j]=k
    _need((0,n-1) in cost,'no orientation-preserving destination triangulation')
    result=[]
    def walk(i,j):
        if j<=i+1:return
        k=choice[i,j];result.append([i,k,j]);walk(i,k);walk(k,j)
    walk(0,n-1)
    _need(sum(_orient(poly[a],poly[b],poly[c])/2 for a,b,c in result)==_area(poly),'coarse coverage mismatch')
    return np.asarray(result,int),cost[0,n-1]


def _stored_coarse_aspect(world,triangles):
    """Report the selected triangles' stored geometry, not solver float noise."""
    points=np.asarray(world,dtype='<f4').astype(float);ratios=[]
    for indices in triangles:
        a,b,c=points[indices].tolist()
        ab=[b[i]-a[i] for i in range(3)];ac=[c[i]-a[i] for i in range(3)]
        cross=[ab[1]*ac[2]-ab[2]*ac[1],ab[2]*ac[0]-ab[0]*ac[2],ab[0]*ac[1]-ab[1]*ac[0]]
        area=math.sqrt(math.fsum(x*x for x in cross))
        _need(area>0,'stored coarse triangle is degenerate')
        edges=math.fsum((q[i]-p[i])**2 for p,q in ((a,b),(b,c),(c,a)) for i in range(3))
        ratios.append(edges/area)
    return max(ratios)


def _edges(surface,stored=False):
    p=np.asarray(surface['positions'],np.float32 if stored else np.float64);xyz,labels=np.unique(p,axis=0,return_inverse=True);edges=defaultdict(list)
    for fi,tri in enumerate(surface['faces']):
        for a,b in zip(tri,np.roll(tri,-1)):
            ga,gb=int(labels[a]),int(labels[b]);edges[tuple(sorted((ga,gb)))].append((ga,gb,int(a),int(b),fi))
    return xyz,labels,edges


def _defects(surface):
    xyz,labels,edges=_edges(surface,True);result={k:{} for k in ('boundary_edges','overused_edges','inconsistent_edges','duplicate_faces')}
    for (a,b),rows in edges.items():
        identity=tuple(sorted((tuple(xyz[a]),tuple(xyz[b]))))
        if len(rows)==1:result['boundary_edges'][identity]=1
        if len(rows)>2:result['overused_edges'][identity]=len(rows)
        if len(rows)==2 and rows[0][:2]!=rows[1][:2][::-1]:result['inconsistent_edges'][identity]=1
    census=Counter(tuple(sorted(tuple(xyz[g]) for g in tri)) for tri in labels[surface['faces']])
    result['duplicate_faces']={k:v-1 for k,v in census.items() if v>1}
    return result


def _components(surface,apex_rows):
    _,labels,edges=_edges(surface);f=surface['faces'];selected=set(np.flatnonzero(np.any(np.isin(labels[f],labels[apex_rows]),axis=1)).tolist());adj=defaultdict(set)
    for rows in edges.values():
        ids={r[4] for r in rows}&selected
        for i in ids:adj[i]|=ids-{i}
    result=[]
    while selected:
        start=min(selected);selected.remove(start);piece={start};pending=[start]
        while pending:
            more=adj[pending.pop()]&selected;selected-=more;piece|=more;pending+=sorted(more)
        _need(len(piece)<=256,'local patch exceeds bounded face scope');result.append(sorted(piece))
    return result


def _validate_surface(surface):
    _need(isinstance(surface,dict) and all(k in surface for k in ('positions','normals','uv','faces','materials','source_face','shapes')),'complete source surface required')
    count=len(surface['positions'])
    for key,width in (('positions',3),('normals',3),('uv',2)):
        value=np.asarray(surface[key]);_need(value.shape==(count,width) and value.dtype.kind=='f' and np.isfinite(value).all(),'invalid '+key)
    f=np.asarray(surface['faces']);_need(f.ndim==2 and f.shape[1]==3 and f.dtype.kind in 'iu' and len(f)>0 and f.min()>=0 and f.max()<count,'invalid faces')
    for key in ('materials','source_face'):
        x=np.asarray(surface[key]);_need(x.shape==(len(f),) and x.dtype.kind in 'iu','invalid '+key)
    _need(isinstance(surface['shapes'],dict),'shape mapping required')
    for x in surface['shapes'].values():_need(np.shape(x)==(count,3) and np.isfinite(x).all(),'invalid shape array')


def _overlay(raw,mapped,ids,apex_rows):
    _,labels,edges=_edges(raw);ids=set(ids);f=raw['faces'];boundary=[]
    for rows in edges.values():
        selected=[r for r in rows if r[4] in ids]
        if len(selected)==1:boundary.append(selected[0])
    nxt={r[0]:(r[1],r[2]) for r in boundary}
    _need(len(nxt)==len(boundary) and len({r[1] for r in boundary})==len(boundary),'patch boundary is not a disk')
    _need(not set(map(int,labels[apex_rows]))&set(nxt),'apex must be interior to its source disk')
    at=min(nxt);start=at;loop=[]
    for _ in range(len(nxt)):
        other,row=nxt[at];loop.append(row);at=other
        if at==start:break
    _need(at==start and len(loop)==len(nxt),'multiple patch boundaries')
    p=raw['positions'];verts=np.unique(f[sorted(ids)]);mean=p[verts].mean(0);a=p[f[sorted(ids)]]
    normal=_unit(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]).sum(0));u=_unit(p[loop[1]]-p[loop[0]]);u=_unit(u-(u@normal)*normal);v=np.cross(normal,u)
    xy=(p-mean)@np.column_stack((u,v));params={int(i):(Q(float(xy[i,0])),Q(float(xy[i,1]))) for i in verts}
    triangles={fi:[params[int(i)] for i in f[fi]] for fi in sorted(ids)}
    _need(all(_orient(*tri)>0 for tri in triangles.values()),'source projected triangle folded')
    poly=[params[i] for i in loop];_need(_simple(poly) and _area(poly)>0,'source boundary self-crosses')
    _need(sum(_orient(*tri)/2 for tri in triangles.values())==_area(poly),'source projection does not tile disk')
    dst=mapped['positions'][loop];coarse,_=_coarse(poly,dst,normal)
    dst2=[(Q(float(q@u)),Q(float(q@v))) for q in dst]
    _need(_simple(dst2) and _area(dst2)>0,'destination projected boundary self-crosses/reverses')
    _need(all(_orient(*[dst2[i] for i in t])>0 for t in coarse),'destination projected triangle reverses')
    _need(sum(_orient(*[dst2[i] for i in t])/2 for t in coarse)==_area(dst2),'destination coverage mismatch')
    cache={params[row]:mapped['positions'][row].copy() for row in loop};out={k:[] for k in ('positions','normals','uv')};shapes={k:[] for k in mapped['shapes']}
    faces=[];materials=[];sources=[];ancestry=[];coverage=Q(0);deltas=[]
    for ci,corners in enumerate(coarse):
        ct=[poly[i] for i in corners];target=dst[corners];cf=np.array([[float(q[0]),float(q[1])] for q in ct]);D=(target[1:]-target[0]).T@np.linalg.inv((cf[1:]-cf[0]).T)
        for fi,st in triangles.items():
            overlap=_clip(st,ct)
            if not overlap:continue
            coverage+=_area(overlap);rows=f[fi];sp=p[rows];sf=np.array([[float(q[0]),float(q[1])] for q in st]);S=(sp[1:]-sp[0]).T@np.linalg.inv((sf[1:]-sf[0]).T)
            ns=_unit(np.cross(S[:,0],S[:,1]));nt=_unit(np.cross(D[:,0],D[:,1]));J=np.column_stack((D,nt))@np.linalg.inv(np.column_stack((S,ns)))
            begin=len(out['positions'])
            for q in overlap:
                bs=np.array([float(x) for x in _bary(q,st)]);bt=np.array([float(x) for x in _bary(q,ct)])
                if q not in cache:cache[q]=bt@target
                out['positions'].append(cache[q]);out['uv'].append(bs@raw['uv'][rows]);out['normals'].append(_unit(np.linalg.solve(J.T,bs@raw['normals'][rows])))
                for key in shapes:shapes[key].append(bt@mapped['shapes'][key][np.asarray(loop)[corners]])
                deltas.append(float(np.linalg.norm(cache[q]-bs@mapped['positions'][rows])))
                ancestry.append(dict(source_input_face=int(fi),source_face_id=int(raw['source_face'][fi]),source_barycentric=bs.tolist(),mapped_boundary_rows=np.asarray(loop)[corners].tolist(),mapped_barycentric=bt.tolist()))
            for k in range(1,len(overlap)-1):
                if _orient(overlap[0],overlap[k],overlap[k+1])==0:continue
                faces.append([begin,begin+k,begin+k+1]);materials.append(raw['materials'][fi]);sources.append(raw['source_face'][fi])
    _need(coverage==_area(poly),'source UV overlay coverage mismatch')
    _need(len(faces)<=8192,'source chart overlay exceeds bounded output')
    for key in out:out[key]=np.asarray(out[key],float)
    out.update(faces=np.asarray(faces,np.int64),materials=np.asarray(materials,np.int64),source_face=np.asarray(sources,np.int64),shapes={k:np.asarray(x,float) for k,x in shapes.items()})
    for dtype in (np.float64,np.float32):
        tri=out['positions'].astype(dtype).astype(float)[out['faces']];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        _need(np.all(cross@normal>0),'stored overlay has opposed/degenerate geometry')
    record=dict(removed_input_face_ids=sorted(ids),affected_source_face_ids=sorted(set(map(int,raw['source_face'][sorted(ids)]))),
        source_triangle_count=len(ids),boundary_rows=loop,boundary_positions_sha256=_hash(np.asarray(mapped['positions'][loop],dtype='<f4')),
        boundary_coordinate_encoding='STORED_FLOAT32_LITTLE_ENDIAN',boundary_coordinates_exact=True,
        independent_projection_orientation=True,source_chart_coverage_exact=True,coarse_triangle_count=len(coarse),coarse_triangles=coarse.tolist(),worst_coarse_aspect=_stored_coarse_aspect(dst,coarse),
        coarse_aspect_coordinate_encoding='STORED_FLOAT32_LITTLE_ENDIAN',
        overlay_triangle_count=len(faces),maximum_geometry_delta=max(deltas,default=0),
        orientation_scope='Independent source/destination projected disk orientation and exact coverage, plus positive source-frame face direction before/after float32 storage.',
        normal_scope='Per source/coarse-triangle affine tangent transport with unit-normal extension; not independent inversion evidence.')
    return out,record,ancestry,deltas


def _crossings(surface,changed,*,stored=False):
    from factory.motion.topology import triangles_intersect
    p=np.asarray(surface['positions'],np.float32 if stored else np.float64).astype(float);f=surface['faces'];tri=p[f];lo=tri.min(1);hi=tri.max(1);_,labels=np.unique(p.astype(np.float32),axis=0,return_inverse=True);pairs=set();checked=set()
    for i in changed:
        for j in np.flatnonzero(np.all(lo<=hi[i]+1e-9,axis=1)&np.all(hi>=lo[i]-1e-9,axis=1)):
            if i==j or np.intersect1d(labels[f[i]],labels[f[j]]).size:continue
            pair=tuple(sorted((int(i),int(j))))
            if pair in checked:continue
            checked.add(pair)
            if triangles_intersect(tri[i].tolist(),tri[j].tolist(),eps=1e-9):pairs.add(pair)
    return sorted(pairs),len(checked)


def retopologize_source_band(source_surface,mapped_surface,apex_rows,*,origin,normal,held_station):
    """Return a new mapped surface and measured, source-attributed report.

    ``apex_rows`` names used source render rows, expanded to exact-position
    copies; 1..16 are supported. Source and mapped arrays must share topology,
    UV/material identities. The held plane and all local disk boundaries stay
    exact. Reports map every appended row to source and coarse-boundary rows.
    No radial-map Jacobian gate is silently applied to this different mapping.
    """
    _validate_surface(source_surface);_validate_surface(mapped_surface)
    raw=source_surface;mapped=mapped_surface
    _need(np.shape(raw['positions'])==np.shape(mapped['positions']),'source/mapped row counts differ')
    for key in ('faces','uv','materials','source_face'):_need(np.array_equal(raw[key],mapped[key]),'source/mapped '+key+' mismatch')
    _need(isinstance(apex_rows,(list,tuple)) and 1<=len(apex_rows)<=16 and all(type(i)is int for i in apex_rows)
        and len(set(apex_rows))==len(apex_rows) and min(apex_rows)>=0 and max(apex_rows)<len(raw['positions']),'valid explicit apex identities required')
    _need(set(apex_rows)<=set(map(int,np.unique(raw['faces']))),'apex is unused')
    o=np.asarray(origin,float);n=_unit(normal)
    _need(o.shape==(3,) and np.isfinite(o).all() and n.shape==(3,) and type(held_station)in(int,float) and np.isfinite(held_station) and held_station>0,'explicit finite held plane required')
    station=(raw['positions']-o)@n
    _need(np.all((station[apex_rows]>0)&(station[apex_rows]<held_station)),'apex must be interior to held source band')
    held=station>=held_station
    _need(np.array_equal(raw['positions'][held],mapped['positions'][held]),'held source positions already changed')
    pieces=[];records=[];ancestry=[];deltas=[]
    for ids in _components(raw,apex_rows):
        # Only a boundary may touch the held endpoint; it is copied exactly.
        interior=set(map(int,np.unique(raw['faces'][ids])))
        patch,record,rows,distances=_overlay(raw,mapped,ids,apex_rows)
        boundary_positions={tuple(raw['positions'][i]) for i in record['boundary_rows']}
        interior={i for i in interior if tuple(raw['positions'][i]) not in boundary_positions}
        _need(not any(station[i]>=held_station for i in interior),'patch interior crosses held source plane')
        pieces.append(patch);records.append(record);ancestry.append(rows);deltas+=distances
    removed={i for r in records for i in r['removed_input_face_ids']};kept=np.array([i for i in range(len(mapped['faces'])) if i not in removed],np.int64)
    output=copy.deepcopy(mapped)
    for key in ('faces','materials','source_face'):output[key]=output[key][kept]
    first=len(kept);offset=len(output['positions']);new_vertices=[]
    for piece,rows in zip(pieces,ancestry):
        for i,row in enumerate(rows):new_vertices.append(dict(row,output_vertex=offset+i))
        for key in ('positions','normals','uv'):output[key]=np.r_[output[key],piece[key]]
        output['faces']=np.r_[output['faces'],piece['faces']+offset]
        for key in ('materials','source_face'):output[key]=np.r_[output[key],piece[key]]
        for key in output['shapes']:output['shapes'][key]=np.r_[output['shapes'][key],piece['shapes'][key]]
        offset+=len(piece['positions'])
    before=_defects(mapped);after=_defects(output)
    _need(before==after,'retopology changes stored topology defect identities')
    crossings,checked=_crossings(output,range(first,len(output['faces'])))
    _need(not crossings,'new wrist patch intersects nonadjacent surface')
    stored_crossings,stored_checked=_crossings(output,range(first,len(output['faces'])),stored=True)
    _need(not stored_crossings,'stored wrist patch intersects nonadjacent surface')
    report=dict(schema='af-relay-wrist-source-overlay/1',acceptance_gate=False,patches=records,kept_input_face_ids=kept.tolist(),new_vertices=new_vertices,
        affected_source_face_ids=sorted({i for r in records for i in r['affected_source_face_ids']}),
        new_output_face_ids=list(range(first,len(output['faces']))),new_vertex_ids=list(range(len(mapped['positions']),len(output['positions']))),
        outside_patch_faces_exact=bool(np.array_equal(output['faces'][:first],mapped['faces'][kept])),
        original_attribute_prefix_exact=all(np.array_equal(output[k][:len(mapped[k])],mapped[k]) for k in ('positions','normals','uv')),
        topology_coordinates='STORED_FLOAT32',topology_before={k:len(v) for k,v in before.items()},topology_after={k:len(v) for k,v in after.items()},
        geometry_delta=dict(maximum=max(deltas,default=0),rms=float(np.sqrt(np.mean(np.square(deltas)))),measured_at='overlay vertices against proposed source-triangle interpolation; not Hausdorff distance'),
        intersection_check=dict(new_patch_crossing_pairs=[],stored_float32_crossing_pairs=[],broad_phase_tested_pairs=checked,stored_broad_phase_tested_pairs=stored_checked,epsilon=1e-9,scope='float64 and stored float32 new patches against complete supplied donor; stored-position adjacency excluded; existing interval predicate excludes coplanar area overlaps'),
        limitations=['No whole assembled-body collision proof, continuous volume guarantee, visual approval, or runtime acceptance.','Source UV/chart bytes are preserved by interpolation; filtering/tangent shader behavior still requires live inspection.','Global intersection predicate excludes coplanar area overlaps; local disk projection coverage is separately exact.'])
    return output,report
