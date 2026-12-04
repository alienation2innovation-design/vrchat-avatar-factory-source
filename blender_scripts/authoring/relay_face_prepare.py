"""Finite source-addressed Relay functional face preparation; leased Blender only.

Pure geometry routines are host-testable. A prepared surface is never runtime
proof or aesthetic approval. Source artifacts remain immutable.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import heapq
import json
from pathlib import Path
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
from blender_scripts.authoring.lb_face import faceops, shapelib
from blender_scripts.authoring import relay_source_import as importer
from blender_scripts.qa import normal_transfer_surface as normal_stage
STAGE='relay_face_prepare'
DERIVATION='FUNCTIONAL_FACE_PREPARATION'

class Refused(RuntimeError):pass

def need(c,message):
    if not c:raise Refused(message)

sha=importer.sha


def face_index_hash(faces):
    # Windows NumPy 1 and 2 use different native ``int`` widths.
    return importer.array_hash(np.asarray(faces,dtype='<i8'))


def report_measurement(value):
    # Report precision only; geometry, weights and all refusal checks retain
    # their full precision. Cross-BLAS residuals of algebraic zero vary at 1e-17.
    need(np.isfinite(value),'nonfinite measurement')
    return float(round(float(value),12))

def unit(x):
    x=np.asarray(x,float);need(x.shape==(3,) and np.isfinite(x).all() and np.linalg.norm(x)>1e-12,'invalid direction')
    return x/np.linalg.norm(x)

def boundary_loop(faces):
    edges=np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    _,ix,count=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    need(count.max()<=2,'overused patch edge')
    rows=defaultdict(list)
    for a,b in edges:rows[tuple(sorted((int(a),int(b))))].append((int(a),int(b)))
    need(all(len(v)==1 or v[0]==v[1][::-1] for v in rows.values()),'inconsistent patch orientation')
    b=edges[ix[count==1]];need(len(b)>=3,'missing boundary')
    nxt={int(a):int(z) for a,z in b}
    need(len(nxt)==len(b) and len(set(nxt.values()))==len(b),'branched boundary')
    loop=[int(b[0,0])]
    while nxt[loop[-1]]!=loop[0]:
        loop.append(nxt[loop[-1]]);need(len(loop)<=len(b),'invalid boundary walk')
    need(len(loop)==len(b),'multiple boundary loops')
    return loop

def _cross(a,b):return float(a[0]*b[1]-a[1]*b[0])

def _triangulate(poly,xy):
    p=list(poly);out=[]
    while len(p)>3:
        found=False
        for i,b in enumerate(p):
            a=p[i-1];c=p[(i+1)%len(p)]
            if _cross(xy[b]-xy[a],xy[c]-xy[b])<=1e-13:continue
            others=[x for x in p if x not in (a,b,c)]
            if any(all(_cross(xy[v]-xy[u],xy[x]-xy[u])>=-1e-13 for u,v in ((a,b),(b,c),(c,a))) for x in others):continue
            out.append([a,b,c]);p.pop(i);found=True;break
        need(found,'ambiguous local incision triangulation')
    need(_cross(xy[p[1]]-xy[p[0]],xy[p[2]]-xy[p[0]])>1e-13,'degenerate incision triangle')
    return out+[p]

def subdivide_cut(positions,faces,normals,uv,segments,points):
    """Constrained subdivision in original triangle barycentric coordinates.

    Only triangles named by the target-addressed incision are subdivided. New
    vertices interpolate that triangle's original UV and authored normal.
    """
    v=np.asarray(positions,float);f=np.asarray(faces,int);n=np.asarray(normals,float);t=np.asarray(uv,float);points=np.asarray(points,float)
    need(points.ndim==2 and points.shape[1]==3 and len(points)>=3 and np.isfinite(points).all(),'invalid cut points')
    byface=defaultdict(list)
    for s in segments:
        fi=s['face'];b=np.asarray(s['bary'],float);ids=s['points']
        need(type(fi) is int and 0<=fi<len(f) and b.shape==(2,3) and len(ids)==2 and len(set(ids))==2,'invalid segment')
        need(all(type(i)is int and 0<=i<len(points) for i in ids),'invalid point address')
        need(np.isfinite(b).all() and b.min()>=-1e-9 and np.allclose(b.sum(1),1,atol=1e-10,rtol=0),'invalid barycentric')
        need(np.max(np.abs(b@v[f[fi]]-points[ids]))<2e-7,'cut point does not reconstruct from target face')
        byface[fi].append(s)
    vertices=v.tolist();norm=n.tolist();tex=t.tolist();out=[];origin=[];point_rows=defaultdict(list);provenance=[]
    for fi,tri in enumerate(f):
        if fi not in byface:out.append(tri.tolist());origin.append(fi);continue
        bary=[np.eye(3)[j] for j in range(3)];local_ids=list(map(int,tri));pid_local={};constraints=[]
        for s in byface[fi]:
            ends=[]
            for pid,bc in zip(s['points'],s['bary']):
                bc=np.asarray(bc,float)
                if pid not in pid_local:
                    coincident=[j for j,x in enumerate(bary) if np.max(np.abs(x-bc))<1e-10]
                    if coincident:li=coincident[0]
                    else:
                        li=len(bary);bary.append(bc);local_ids.append(len(vertices));vertices.append(points[pid].tolist())
                        nn=bc@n[tri];need(np.linalg.norm(nn)>1e-10,'undefined interpolated normal');norm.append((nn/np.linalg.norm(nn)).tolist());tex.append((bc@t[tri]).tolist())
                        provenance.append({'vertex':local_ids[-1],'target_face':fi,'barycentric':bc.tolist(),'cut_point':pid})
                    pid_local[pid]=li;point_rows[pid].append(local_ids[li])
                ends.append(pid_local[pid])
            constraints.append(ends)
        bary=np.asarray(bary);xy=bary[:,1:];edges={tuple(sorted(e)) for e in constraints}
        for a,b,opposite in ((0,1,2),(1,2,0),(2,0,1)):
            ids=np.flatnonzero(np.abs(bary[:,opposite])<1e-9);ids=sorted(ids,key=lambda j:bary[j,b])
            edges.update(tuple(sorted((int(x),int(y)))) for x,y in zip(ids[:-1],ids[1:]))
        inside=np.flatnonzero(bary.min(1)>1e-9)
        need(len(inside)<=1,'multiple interior incision bends in one target triangle unsupported')
        for j in inside:
            edges.update(tuple(sorted((int(j),k))) for k in range(3))
        adj=defaultdict(list)
        for a,b in edges:adj[a].append(b);adj[b].append(a)
        for a in adj:adj[a].sort(key=lambda b:np.arctan2(*(xy[b]-xy[a])[::-1]))
        seen=set();cycles=[]
        for a,b in sorted((a,b) for a in adj for b in adj[a]):
            if (a,b) in seen:continue
            cycle=[];start=(a,b);edge=start
            while edge not in seen:
                seen.add(edge);u,w=edge;cycle.append(u);at=adj[w];edge=(w,at[(at.index(u)-1)%len(at)])
            need(edge==start,'invalid planar incision graph')
            area=sum(_cross(xy[x],xy[y]) for x,y in zip(cycle,np.roll(cycle,-1)))/2
            if area>1e-12:cycles.append(cycle)
        area=0
        for cycle in cycles:
            for row in _triangulate(cycle,xy):
                area+=_cross(xy[row[1]]-xy[row[0]],xy[row[2]]-xy[row[0]])/2
                out.append([local_ids[j] for j in row]);origin.append(fi)
        need(abs(area-.5)<1e-9,'incision did not preserve full triangle coverage')
    need(set(point_rows)==set(range(len(points))),'unrepresented cut point')
    return dict(positions=np.asarray(vertices),faces=np.asarray(out,int),normals=np.asarray(norm),uv=np.asarray(tex),
                source_face=np.asarray(origin,int),seam_geometric_ids=[point_rows[i][0] for i in range(len(points))],provenance=provenance)

def split_slit(positions,faces,normals,uv,path,*,up):
    v=np.asarray(positions,float);f=np.asarray(faces,int);n=np.asarray(normals,float);t=np.asarray(uv,float)
    g,inv=np.unique(v,axis=0,return_inverse=True);gf=inv[f];path=np.asarray(path,int);gp=inv[path];up=unit(up)
    need(len(gp)>=3 and len(set(gp))==len(gp),'mouth path must be simple and open')
    cut={tuple(sorted((int(a),int(b)))) for a,b in zip(gp[:-1],gp[1:])}
    edge_faces=defaultdict(list)
    for fi,tri in enumerate(gf):
        for a,b in zip(tri,np.roll(tri,-1)):edge_faces[tuple(sorted((int(a),int(b))))].append(fi)
    need(all(len(edge_faces[e])==2 for e in cut),'cut must follow two-incident original geometric edges')
    out=f.copy();vv=v.tolist();nn=n.tolist();tt=t.tolist();sides=[0]*len(v);upper=[int(path[0])];lower=[int(path[0])]
    for gid,pv in zip(gp[1:-1],path[1:-1]):
        incident=set(np.flatnonzero(np.any(gf==gid,axis=1)));adj={i:set() for i in incident}
        for key,rows in edge_faces.items():
            if gid not in key or key in cut:continue
            need(len(rows)<=2,'nonmanifold incision fan')
            for a in rows:adj[a].update(set(rows)-{a})
        comps=[]
        while incident:
            todo=[min(incident)];seen=set(todo)
            while todo:
                for q in adj[todo.pop()]-seen:seen.add(q);todo.append(q)
            comps.append(seen);incident-=seen
        need(len(comps)==2,'incision fan does not separate into two sides')
        comp=min(comps,key=lambda ids:float((v[f[list(ids)]].mean(axis=(0,1))-g[gid])@up))
        remap={}
        for fi in comp:
            for k,vid in enumerate(f[fi]):
                if inv[vid]!=gid:continue
                if int(vid) not in remap:
                    remap[int(vid)]=len(vv);vv.append(v[vid].tolist());nn.append(n[vid].tolist());tt.append(t[vid].tolist());sides.append(2)
                out[fi,k]=remap[int(vid)]
        for vid in np.flatnonzero(inv==gid):sides[int(vid)]=1
        upper.append(int(pv));lower.append(next(iter(remap.values())))
    upper.append(int(path[-1]));lower.append(int(path[-1]))
    need(np.array_equal(np.asarray(vv)[out],v[f]) and np.array_equal(np.asarray(tt)[out],t[f]),'neutral slit changed exterior')
    return dict(positions=np.asarray(vv),faces=out,normals=np.asarray(nn),uv=np.asarray(tt),upper=upper,lower=lower,seam_sides=np.asarray(sides,int))

def geodesic_weight(positions,faces,seeds,radius,*,sides=None):
    v=np.asarray(positions,float);need(np.isfinite(radius) and radius>0,'positive falloff required')
    keys=np.column_stack((v,np.zeros(len(v)) if sides is None else sides));_,inv=np.unique(keys,axis=0,return_inverse=True)
    adj=defaultdict(dict)
    for a,b in np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]]):
        ga,gb=int(inv[a]),int(inv[b]);w=float(np.linalg.norm(v[a]-v[b]));adj[ga][gb]=w;adj[gb][ga]=w
    dist={int(inv[i]):0. for i in seeds};heap=[(0.,i) for i in dist];heapq.heapify(heap)
    while heap:
        d,a=heapq.heappop(heap)
        if d!=dist[a]:continue
        for b,w in adj[a].items():
            q=d+w
            if q<radius and q<dist.get(b,np.inf):dist[b]=q;heapq.heappush(heap,(q,b))
    t=np.array([max(0.,1-dist.get(int(i),np.inf)/radius) for i in inv]);return t*t*(3-2*t)

def close_lid_delta(positions,rim,weight,*,center,axis,up,forward,front):
    v=np.asarray(positions,float);c=np.asarray(center,float);up=unit(up);forward=unit(forward);unit(axis)
    # The constructed margin closes on a line in front of the retained eye patch.
    delta=-(v-c)@up[:,None]*up[None,:]
    lift=np.maximum(0.,front-v@forward);delta+=lift[:,None]*forward
    return delta*np.asarray(weight)[:,None]


BLINK_TRAJECTORY='SOURCE_CLEARANCE_FRAMES_025_050_075_100'


def _lid_clearance_frames(e,opened,closed,faces,interior,source,basis,clip,area,bary):
    """Bounded new-tissue trajectory; original source remains stationary.

    Coverage means local projected source-overlap constraints at sixteen
    specified weights, not global intersections or continuous-time proof.
    """
    op=(opened-e['center'])@basis.T;cp=(closed-e['center'])@basis.T
    broad=(np.all(source[:,:,:2].max(1)>=cp[:,:2].min(0)-1e-12,axis=1)&np.all(source[:,:,:2].min(1)<=cp[:,:2].max(0)+1e-12,axis=1)
           &(source[:,:,2].max(1)>cp[:,2].min()-.003)&(np.abs(np.cross(source[:,1]-source[:,0],source[:,2]-source[:,0])[:,2])>1e-14))
    src=source[broad];need(len(src)>0,'missing trajectory source');lo=src[:,:,:2].min(1);hi=src[:,:,:2].max(1)
    def overlaps(q):
        near=np.flatnonzero(np.all(hi>=q.min(0)-1e-12,axis=1)&np.all(lo<=q.max(0)+1e-12,axis=1))
        for j in near:
            poly=clip(q,src[j,:,:2]);a=area(poly)
            if a>1e-18:yield bary(poly,q),bary(poly,src[j,:,:2])@src[j,:,2],a
    # Move only the invisible newly authored strip toward its local source,
    # then conservatively bury every grid triangle below that near surface.
    for vi,point in enumerate(op):
        near=np.flatnonzero(np.all(hi>=point[:2]-1e-12,axis=1)&np.all(lo<=point[:2]+1e-12,axis=1));depth=[]
        for j in near:
            bc=bary([point[:2]],src[j,:,:2])[0]
            if bc.min()>=-1e-9:depth.append(float(bc@src[j,:,2]))
        need(bool(depth),'neutral strip lacks source support');op[vi,2]=max(depth)-.0001
    lower=np.zeros(len(op));neutral_tests=[]
    for fi,ids in enumerate(faces):
        covered=0.
        for bc,z,a in overlaps(op[ids,:2]):
            gap=bc@op[ids,2]-z+.0001
            if gap.min()>.003:continue
            need(gap.max()<.003,'ambiguous neutral source layers')
            lower[ids]=np.maximum(lower[ids],max(0.,float(gap.max())));covered+=a;neutral_tests.append((fi,bc,z))
        need(covered>=area(op[ids,:2])-1e-16,'neutral strip has unsupported projected area')
    op[:,2]-=lower
    original=(opened-e['center'])@basis.T;neutral_move=op[:,2]-original[:,2]
    need(np.abs(neutral_move).max()<=.001,'neutral new strip adjustment exceeds1mm bound')
    opened=opened+neutral_move[:,None]*basis[2]
    lifts=np.zeros((5,len(cp)));constraints=[];samples=[i/16 for i in range(1,17)]
    for factor in samples:
        pose=op+(cp-op)*factor;k=min(3,int(factor*4));alpha=factor*4-k
        for fi in interior:
            ids=faces[fi];covered=0.
            for bc,z,a in overlaps(pose[ids,:2]):
                required=max(0.,float(np.max(z+.0002-bc@pose[ids,2])))
                if k==0:lifts[1,ids]=np.maximum(lifts[1,ids],required/alpha)
                else:
                    if alpha<1:lifts[k,ids]=np.maximum(lifts[k,ids],required)
                    if alpha>0:lifts[k+1,ids]=np.maximum(lifts[k+1,ids],required)
                covered+=a;constraints.append((factor,fi,bc,z))
            need(covered>=area(pose[ids,:2])-1e-16,'moving interior lacks projected source coverage')
    # A bounded upper-envelope diffusion reduces isolated lift steps. It only
    # raises new interior offsets and can never exceed their existing maximum.
    active=np.unique(faces[interior]);neighbors=[set() for _ in range(len(cp))]
    for row in faces:
        for a in row:neighbors[int(a)].update(int(b) for b in row if b!=a)
    _,shared=np.unique(np.round(closed,10),axis=0,return_inverse=True)
    for k in range(1,5):
        for _ in range(8):
            previous=lifts[k].copy()
            for v in active:lifts[k,v]=max(previous[v],float(np.mean(previous[sorted(neighbors[v])])))
            common=np.zeros(shared.max()+1);np.maximum.at(common,shared,lifts[k]);lifts[k]=common[shared]
    bound=min(.003,e['height']*.2);need(lifts.max()<=bound,'intermediate lid clearance exceeds existing bound')
    frames={k*25:opened+(closed-opened)*(k/4)+lifts[k,:,None]*basis[2] for k in range(1,5)}
    stored={0:opened.astype(np.float32).astype(float),**{k:v.astype(np.float32).astype(float) for k,v in frames.items()}}
    projected={k:(v-e['center'])@basis.T for k,v in stored.items()};clearance=np.inf;occlusion=np.inf
    for fi,bc,z in neutral_tests:occlusion=min(occlusion,float(np.min(z-bc@projected[0][faces[fi],2])))
    need(occlusion>=.0001-2e-7,'stored neutral lid becomes visible')
    for factor,fi,bc,z in constraints:
        k=min(3,int(factor*4));a=factor*4-k
        xyz=projected[k*25]*(1-a)+projected[(k+1)*25]*a
        clearance=min(clearance,float(np.min(bc@xyz[faces[fi],2]-z)))
    need(clearance>=.0002-2e-7,'stored interpolated lid misses source-clearance bound')
    report=dict(method=BLINK_TRAJECTORY,sampled_weights=samples,interior_grid_faces=len(interior),source_overlap_polygons=len(constraints),
                minimum_sampled_source_clearance_target_units=report_measurement(clearance),storage_clearance_tolerance_target_units=2e-7,
                maximum_lift_by_frame={str(k*25):report_measurement(lifts[k].max()) for k in range(1,5)},lift_limit_target_units=bound,
                neutral_occlusion=dict(all_grid_faces_checked=True,source_overlap_polygons=len(neutral_tests),minimum_burial_target_units=report_measurement(occlusion),maximum_new_tissue_adjustment_target_units=report_measurement(np.abs(neutral_move).max())),
                border_status='RETRACTED_OUTER_GRID_RING_NOT_COVERAGE_CERTIFIED',projection_overlap_uniqueness='UNVERIFIED',continuous_interval='UNVERIFIED_BETWEEN_SIXTEENTH_SAMPLES',global_self_intersection='UNVERIFIED')
    return opened,frames,report


def _lid_uv_surface(target,e,opened,closed,skin,faces,envelope_faces):
    """Split a new lid at the actual adjacent source atlas's geometric edges.

    A single output triangle samples just one source triangle's UV chart.
    Interpolating unrelated chart coordinates across a seam is forbidden.
    Source-projected area must cover each requested local skin triangle once.
    """
    axis=unit(e['axis']);up=unit(e['up']);forward=unit(e['forward']);basis=np.array([axis,up,forward])
    source=(np.asarray(target['positions'])-e['center'])@basis.T;sf=np.asarray(target['indices']);st=source[sf];suv=np.asarray(target['uv'])[sf]
    skin_local=(skin-e['center'])@basis.T;lo=skin_local.min(0)-.003;hi=skin_local.max(0)+.003
    normal=np.cross(st[:,1]-st[:,0],st[:,2]-st[:,0])
    use=np.flatnonzero(np.all(st.max(1)>=lo,axis=1)&np.all(st.min(1)<=hi,axis=1)&(normal[:,2]>1e-14))
    st=st[use];suv=suv[use];out0=[];out1=[];outuv=[];outf=[];addresses=[]
    def area(poly):
        if len(poly)<3:return 0.
        q=np.asarray(poly);return abs(sum(_cross(a,b) for a,b in zip(q-q[0],np.roll(q-q[0],-1,axis=0))))/2
    def clip(poly,tri):
        out=[np.array(x) for x in poly]
        if _cross(tri[1]-tri[0],tri[2]-tri[0])<0:tri=tri[::-1]
        for a,b in zip(tri,np.roll(tri,-1,axis=0)):
            old=out;out=[]
            if not old:break
            for p,q in zip(old,old[1:]+old[:1]):
                dp=_cross(b-a,p-a);dq=_cross(b-a,q-a)
                if dp>=0:out.append(p)
                if (dp<0)!=(dq<0):out.append(p+(q-p)*(dp/(dp-dq)))
            cleaned=[]
            for point in out:
                if not cleaned or np.linalg.norm(point-cleaned[-1])>1e-10:cleaned.append(point)
            if len(cleaned)>1 and np.linalg.norm(cleaned[0]-cleaned[-1])<=1e-10:cleaned.pop()
            out=cleaned
        return out
    def bary(points,tri):
        ab=(np.asarray(points)-tri[2])@np.linalg.inv(np.stack((tri[0]-tri[2],tri[1]-tri[2]),1)).T
        return np.column_stack((ab,1-ab.sum(1)))
    frame_positions=None
    if e['functional_lids'].get('trajectory')==BLINK_TRAJECTORY:
        opened,frame_positions,envelope=_lid_clearance_frames(e,opened,closed,faces,envelope_faces,source[sf],basis,clip,area,bary)
        closed=frame_positions[100]
    else:
        # Build a conservative piecewise-linear envelope over the retained source.
        # Source bumps between grid vertices otherwise poke through a closed lid.
        # Increasing only shared grid vertices closes every sampled polygon vertex
        # constraint; UV splitting below subsequently preserves the same envelope.
        cp=(closed-e['center'])@basis.T;all_tri=source[sf];lift=np.zeros(len(closed));pieces=0
        broad=(np.all(all_tri[:,:,:2].max(1)>=cp[:,:2].min(0)-1e-12,axis=1)&np.all(all_tri[:,:,:2].min(1)<=cp[:,:2].max(0)+1e-12,axis=1)
               &(all_tri[:,:,2].max(1)>=cp[:,2].min()-.003)&(np.abs(np.cross(all_tri[:,1]-all_tri[:,0],all_tri[:,2]-all_tri[:,0])[:,2])>1e-14))
        all_tri=all_tri[broad];tri_min=all_tri[:,:,:2].min(1);tri_max=all_tri[:,:,:2].max(1);tri_z=all_tri[:,:,2].max(1)
        for fi in envelope_faces:
            ids=faces[fi];q=cp[ids,:2]
            near=np.flatnonzero(np.all(tri_max>=q.min(0)-1e-12,axis=1)&np.all(tri_min<=q.max(0)+1e-12,axis=1)&(tri_z>=cp[ids,2].min()-.003))
            maximum=0.
            for j in near:
                poly=clip(q,all_tri[j,:,:2])
                if area(poly)<=1e-18:continue
                bc=bary(poly,all_tri[j,:,:2]);local=bary(poly,q)
                maximum=max(maximum,float(np.max(bc@all_tri[j,:,2]+.0002-local@cp[ids,2])));pieces+=1
            need(maximum<=min(.003,e['height']*.2),'source clearance exceeds bounded functional lid construction')
            lift[ids]=np.maximum(lift[ids],maximum)
        # Upper and lower margins meet at the same closed source position. Sharing
        # the maximum lift keeps that seam closed from oblique views as well.
        _,shared=np.unique(np.round(closed,10),axis=0,return_inverse=True);shared_lift=np.zeros(shared.max()+1)
        np.maximum.at(shared_lift,shared,lift);lift=shared_lift[shared]
        closed=closed+lift[:,None]*forward
        envelope={'method':'SOURCE_PROJECTED_TRIANGLE_VERTEX_ENVELOPE','interior_grid_faces':len(envelope_faces),'source_overlap_polygons':pieces,
                  'minimum_closed_clearance_target_units':.0002,'maximum_grid_lift_target_units':report_measurement(lift.max()),
                  'border_status':'RETRACTED_OUTER_GRID_RING_NOT_COVERAGE_CERTIFIED','global_self_intersection':'UNVERIFIED'}
    split_frames={k:[] for k in (frame_positions or {})}
    for fi,ids in enumerate(faces):
        domain=skin_local[ids];q=domain[:,:2];wanted=area(q);need(wanted>1e-15,'degenerate skin sampling domain')
        near=np.flatnonzero(np.all(st[:,:,:2].max(1)>=q.min(0)-1e-12,axis=1)&np.all(st[:,:,:2].min(1)<=q.max(0)+1e-12,axis=1))
        covered=0.
        for j in near:
            poly=clip(q,st[j,:,:2]);a=area(poly)
            if a<=1e-18:continue
            local=bary(poly,q);bc=bary(poly,st[j,:,:2])
            depth_difference=bc@st[j,:,2]-local@domain[:,2]
            # The back of a head can share this projection. A triangle wholly
            # farther behind the already source-addressed skin is not its layer.
            if depth_difference.max()<-.003:continue
            need(np.max(np.abs(depth_difference))<.003,'ambiguous skin source layer')
            start=len(out0);out0.extend(local@opened[ids]);out1.extend(local@closed[ids]);outuv.extend(bc@suv[j]);covered+=a
            for weight,pose in (frame_positions or {}).items():split_frames[weight].extend(local@pose[ids])
            for k in range(1,len(poly)-1):
                row=[start,start+k,start+k+1]
                # UV-domain orientation may differ from the moving tissue.
                tri=np.asarray(out1)[row]
                if np.cross(tri[1]-tri[0],tri[2]-tri[0])@forward<0:row.reverse()
                outf.append(row);addresses.append({'grid_face':fi,'target_skin_face':int(use[j]),'skin_barycentric':bc[[i-start for i in row]].tolist()})
        need(abs(covered-wanted)<=max(1e-17,wanted*1e-7),'skin source does not uniquely cover the new lid UV domain')
    need(bool(outf),'missing lid texture support')
    return np.asarray(out0),np.asarray(out1),np.asarray(outuv),np.asarray(outf,int),addresses,envelope,{k:np.asarray(v) for k,v in split_frames.items()}


def lid_storage_pose_report(opened,closed,faces,forward,frames=None):
    """Report from exact saved endpoints; never round the authored geometry.

    Compressed neutral strips make area ratios ill-conditioned with respect to
    unstored float64 residuals. Saved endpoints are float32. Explicit component
    arithmetic avoids BLAS reduction order differences in these diagnostics.
    This samples float64 linear interpolation of saved endpoints, not a claim
    about the renderer's interpolation, occlusion or full motion interval.
    """
    start=np.asarray(opened,dtype='<f4').astype('<f8');end=np.asarray(closed,dtype='<f4').astype('<f8')
    forward=np.asarray(forward,dtype='<f4').astype('<f8')
    need(start.shape==end.shape and start.ndim==2 and start.shape[1]==3 and np.isfinite(start).all() and np.isfinite(end).all(),'invalid stored lid endpoints')
    need(forward.shape==(3,) and np.isfinite(forward).all(),'invalid stored lid forward')
    length=np.sqrt((forward[0]*forward[0]+forward[1]*forward[1])+forward[2]*forward[2]);need(length>0,'zero stored lid forward')
    forward=forward/length;rows=[];reference=None
    if frames:
        need(set(frames)=={25,50,75,100},'complete stored lid frames required')
        stored={0:start,**{k:np.asarray(v,dtype='<f4').astype('<f8') for k,v in frames.items()}}
        need(all(v.shape==start.shape and np.isfinite(v).all() for v in stored.values()),'invalid stored lid frames')
    for factor in (i/(16 if frames else 8) for i in range(17 if frames else 9)):
        if frames:
            k=min(3,int(factor*4));alpha=factor*4-k
            pose=stored[k*25]+(stored[(k+1)*25]-stored[k*25])*alpha
        else:pose=start+(end-start)*factor
        tri=pose[faces]
        a=tri[:,1]-tri[:,0];b=tri[:,2]-tri[:,0]
        x=a[:,1]*b[:,2]-a[:,2]*b[:,1];y=a[:,2]*b[:,0]-a[:,0]*b[:,2];z=a[:,0]*b[:,1]-a[:,1]*b[:,0]
        twice_area=np.sqrt((x*x+y*y)+z*z);oriented=(x*forward[0]+y*forward[1])+z*forward[2]
        need(np.isfinite(twice_area).all() and np.all(oriented>0),'stored endpoint lid triangles collapse or reverse')
        area=twice_area/2
        if reference is None:reference=area
        rows.append(dict(factor=factor,min_area=report_measurement(area.min()),max_area=report_measurement(area.max()),min_forward_normal_dot=report_measurement((oriented/twice_area).min()),max_area_vs_retracted=report_measurement((area/reference).max()),float32_nonpositive_triangles=0))
    return dict(measurement_geometry='FLOAT32_FRAMES_FLOAT64_PIECEWISE_LINEAR_INTERPOLATION' if frames else 'FLOAT32_ENDPOINTS_FLOAT64_LINEAR_INTERPOLATION',poses=[q['factor'] for q in rows],triangles_per_pose=len(faces),nonpositive_oriented_triangles=0,rows=rows)


def compile_lid_panels(target,e):
    """New moving tissue, with target-addressed geometry and adjacent skin UVs.

    The original face is stationary. Open strips retract behind its surface;
    closure sweeps their inner margins over the opening. Source image bytes are
    never modified. These local samples do not prove occlusion or appearance.
    """
    p=e.get('functional_lids',{});need(isinstance(p,dict) and p.get('schema')=='af-source-supported-lid-panels/1','invalid functional lid packet')
    need(p.get('trajectory') in (None,BLINK_TRAJECTORY),'unknown functional lid trajectory')
    need(not any(k in e for k in ('blink_full_closure_target_vertices','blink_mask_target_faces')),'functional lids cannot use the rejected broad collapse mask')
    cols=p.get('columns');rows=p.get('rows')
    need(type(cols)is int and type(rows)is int and 5<=cols<=65 and 3<=rows<=12,'bounded lid grid dimensions required')
    need(set(p.get('panels',{}))=={'upper','lower'},'both functional lid panels required')
    for key,low,high in (('open_compression',.005,.08),('retraction',.0001,.003),('clearance',.00005,.001),('border_inset',.00005,.001)):
        value=p.get(key);need(type(value)in (int,float) and np.isfinite(value) and low<=value<=high,'unbounded lid '+key)
    center=np.asarray(e['center']);forward=unit(e['forward']);axis=unit(e['axis']);up=unit(e['up'])
    source=np.asarray(target['positions']);source_uv=np.asarray(target['uv']);faces=np.asarray(target['indices'])
    def support(records):
        need(isinstance(records,list) and len(records)==cols*rows,'complete lid source support required')
        pts=[];uv=[]
        for a in records:
            need(isinstance(a,dict) and set(a)=={'target_face','barycentric'},'exact lid support address required')
            fi=a['target_face'];bc=np.asarray(a['barycentric'],float)
            need(type(fi)is int and 0<=fi<len(faces) and bc.shape==(3,) and np.isfinite(bc).all() and bc.min()>=-1e-9 and abs(bc.sum()-1)<1e-9,'invalid lid source barycentric address')
            pts.append(bc@source[faces[fi]]);uv.append(bc@source_uv[faces[fi]])
        pts=np.asarray(pts);uv=np.asarray(uv)
        need(np.linalg.norm(pts-center,axis=1).max()<max(e['width'],e['height'])*1.5,'lid support leaves measured eye neighborhood')
        return pts.reshape(cols,rows,3),uv.reshape(cols,rows,2)
    opened=[];closed=[];tex=[];ff=[];parts={};skin_points=[];envelope_faces=[]
    for name,sign in (('upper',1),('lower',-1)):
        panel=p['panels'][name];need(isinstance(panel,dict) and set(panel)=={'surface_support','skin_uv_support'},'surface and skin support required')
        surface,_=support(panel['surface_support']);skin,uv=support(panel['skin_uv_support'])
        x=(surface-center)@axis;y=(surface-center)@up
        need(np.all(np.diff(x,axis=0)>1e-7) and np.all(sign*np.diff(y,axis=1)<-1e-7),'lid grid reverses or collapses in the measured frame')
        need(np.linalg.norm(skin-surface,axis=2).max()<e['height']*2,'skin UV support is not adjacent to the lid')
        # Each neutral strip is a positive-area compressed version of the same
        # source-supported domain, buried behind the retained face/eye surface.
        start=surface[:,:1];neutral=start+(surface-start)*p['open_compression']-forward*p['retraction']
        u=np.linspace(0,1,cols)[:,None];v=np.linspace(0,1,rows)[None,:]
        taper=np.minimum(np.minimum(u,1-u)*cols,1)*np.minimum(v*4,1)
        offset=p['clearance']*taper-p['border_inset']*(1-taper)
        finish=surface+offset[:,:,None]*forward
        base=len(opened);opened.extend(neutral.reshape(-1,3));closed.extend(finish.reshape(-1,3));tex.extend(uv.reshape(-1,2));skin_points.extend(skin.reshape(-1,3));part_faces=[]
        for i in range(cols-1):
            for j in range(rows-1):
                a=base+i*rows+j;b=a+rows
                pair=[[a,b,b+1],[a,b+1,a+1]]
                if sign==1:pair=[row[::-1] for row in pair]
                if 0<i<cols-2 and j>0:envelope_faces.extend([len(ff)+len(part_faces),len(ff)+len(part_faces)+1])
                part_faces.extend(pair)
        first=len(ff);ff.extend(part_faces);parts[name]={'vertices':list(range(base,len(opened))),'faces':list(range(first,len(ff)))}
    opened=np.asarray(opened);closed=np.asarray(closed);ff=np.asarray(ff,int);tex=np.asarray(tex)
    grid_faces=len(ff);opened,closed,tex,ff,addresses,envelope,frames=_lid_uv_surface(target,e,opened,closed,np.asarray(skin_points),ff,envelope_faces)
    parts={name:{'faces':[i for i,a in enumerate(addresses) if a['grid_face'] in data['faces']]} for name,data in parts.items()}
    need(np.linalg.norm(closed-opened,axis=1).max()<e['height']*1.5,'functional lid displacement exceeds measured bound')
    poses={0:opened,**frames}
    for factor in np.linspace(0,1,17 if frames else 9):
        if frames:
            k=min(3,int(factor*4));a=factor*4-k;pose=poses[k*25]+(poses[(k+1)*25]-poses[k*25])*a
        else:pose=opened+(closed-opened)*factor
        tri=pose[ff];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)/2;oriented=cross@forward
        need(np.isfinite(cross).all() and np.all(oriented>1e-20),'functional lid creates reversed or degenerate local triangles')
        stored=pose.astype(np.float32).astype(float)[ff];stored_cross=np.cross(stored[:,1]-stored[:,0],stored[:,2]-stored[:,0])
        need(np.all(stored_cross@forward>0),'stored float32 lid triangles collapse or reverse')
    pose_checks=lid_storage_pose_report(opened,closed,ff,forward,frames)
    tri=closed[ff];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normal=np.zeros_like(closed)
    # UV seam copies share one smooth tissue normal, not independently shaded
    # strips. Only new lid vertices participate; source normals stay exact.
    _,normal_group=np.unique(np.round(closed,10),axis=0,return_inverse=True);grouped=np.zeros((normal_group.max()+1,3))
    for k in range(3):np.add.at(grouped,normal_group[ff[:,k]],cross)
    normal=grouped[normal_group]
    need(np.all(np.linalg.norm(normal,axis=1)>1e-20),'undefined new lid normal')
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    return dict(positions=opened,closed_positions=closed,frame_positions=frames,normals=normal,uv=tex,faces=ff,parts=parts,
                checks={'method':'SOURCE_SUPPORTED_MOVING_LID_PANELS','original_body_blink_vertices':0,'added_vertices':len(opened),'added_triangles':len(ff),'uv_grid_triangles':grid_faces,'skin_triangle_support':addresses,'closed_source_envelope':envelope,'all_sampled_poses':pose_checks,'runtime_closure':'UNVERIFIED','neutral_occlusion':'REQUIRES_VIEW_CHECK','source_texture_bytes':'UNCHANGED','new_uv_status':'SOURCE_SUPPORTED_ADJACENT_SKIN; textured appearance requires inspection'})

def compose_visemes(atomics):
    required=set().union(*(r.keys() for r in shapelib.VISEMES.values()))
    need(required<=set(atomics),'missing viseme atomic input: '+str(sorted(required-set(atomics))))
    return {'vrc.v_'+name:sum(atomics[k]*w for k,w in shapelib.VISEMES[name].items()) for name in shapelib.VISEME_ORDER}


def ellipsoid(center,radii,*,segments=12,rings=6):
    c=np.asarray(center,float);r=np.asarray(radii,float);need(np.all(r>0),'positive oral-part dimensions')
    v=[c+[0,r[1],0]]
    for j in range(1,rings):
        theta=np.pi*j/rings
        for i in range(segments):
            phi=2*np.pi*i/segments;v.append(c+r*np.array([np.sin(theta)*np.cos(phi),np.cos(theta),np.sin(theta)*np.sin(phi)]))
    v.append(c-[0,r[1],0]);faces=[]
    for i in range(segments):faces.append([0,1+(i+1)%segments,1+i])
    for j in range(rings-2):
        a=1+j*segments;b=a+segments
        for i in range(segments):
            k=(i+1)%segments;faces.extend([[a+i,a+k,b+k],[a+i,b+k,b+i]])
    a=1+(rings-2)*segments
    for i in range(segments):faces.append([len(v)-1,a+i,a+(i+1)%segments])
    v=np.asarray(v);n=(v-c)/(r*r);n/=np.linalg.norm(n,axis=1)[:,None]
    return dict(positions=v,faces=np.asarray(faces,int),normals=n,uv=np.zeros((len(v),2)))

def validate_packet(p,target):
    need(p.get('schema')=='af-relay-face-parameters/1' and p.get('status')=='AUTHORED_TECHNICAL_PROPOSAL_NOT_VISUAL_APPROVAL'
         and p.get('acceptance_gate') is False,'authored, source-bound face packet required')
    need(p['target']['sha256']==target['source_sha256'],'face packet target changed')
    if 'lid_transition' in p:
        settings=p['lid_transition']
        need(type(settings)is dict and settings.get('schema')=='af-relay-lid-transition/1','explicit lid transition settings required')
        from blender_scripts.authoring import relay_lid_transition as transition
        need(settings in (transition.SETTINGS,transition.SMOOTH_SETTINGS),'unsupported lid transition settings')
        need(all(e.get('functional_lids',{}).get('trajectory')==BLINK_TRAJECTORY for e in p['eyes'].values()),
             'lid transition requires bilateral intermediate-frame cores')
    m=p['mouth'];w=m['width'];need(np.isfinite(w) and .005<w<.2,'mouth span outside bounded scope')
    need(0<m['jaw_angle_degrees']<=25 and 0<m['cavity_depth']<w*.6 and 0<m['motion']<w*.1
         and 0<m['falloff']<w and np.isfinite([m['jaw_angle_degrees'],m['cavity_depth'],m['motion'],m['falloff']]).all(),'unbounded mouth mechanics')
    need(np.asarray(m['jaw_pivot']).shape==(3,) and np.isfinite(m['jaw_pivot']).all(),'invalid authored jaw pivot')
    unit(m['jaw_axis']);need(set(p['eyes'])=={'left','right'},'bilateral eye inputs required')
    if any('functional_lids' in e for e in p['eyes'].values()):
        need(all('functional_lids' in e for e in p['eyes'].values()),'functional lid mode must be bilateral')
        modes=[e['functional_lids'].get('trajectory') for e in p['eyes'].values()]
        need(all(mode==modes[0] and mode in (None,BLINK_TRAJECTORY) for mode in modes),'bilateral functional lid trajectory required')
    used=set();F=target['indices'];V=target['positions'];G,inv=np.unique(V,axis=0,return_inverse=True)
    for side,e in p['eyes'].items():
        ids=e['target_face_ids'];need(len(ids)>=2 and len(ids)==len(set(ids)) and all(type(i)is int and 0<=i<len(F) for i in ids),'invalid eye face selection')
        need(not used.intersection(ids),'eye ownership overlaps');used.update(ids)
        loop=boundary_loop(inv[F[ids]]);need(set(loop)==set(e['target_geometric_boundary']),'eye boundary differs from target')
        for key in ('center','axis','up','forward','pivot'):
            need(np.asarray(e[key]).shape==(3,) and np.isfinite(e[key]).all(),'invalid eye '+key)
        axes=np.asarray([unit(e['axis']),unit(e['up']),unit(e['forward'])]);need(np.allclose(axes@axes.T,np.eye(3),atol=1e-7),'nonorthogonal eye frame')
        need(0<e['gaze_degrees']<=10 and 0<e['radius']<.1 and 0<e['falloff']<.1 and np.isfinite([e['gaze_degrees'],e['radius'],e['falloff'],e['closure_front']]).all(),'unbounded eye settings')
        need(np.linalg.norm(np.asarray(e['pivot'])-e['center'])<e['radius'],'eye pivot outside authored backing')
        if 'blink_full_closure_target_vertices' in e or 'blink_mask_target_faces' in e:
            seeds=e.get('blink_full_closure_target_vertices');faces=e.get('blink_mask_target_faces')
            need(isinstance(seeds,list) and 0<len(seeds)<=128 and len(set(seeds))==len(seeds)
                 and all(type(i)is int and 0<=i<len(V) for i in seeds),'invalid target-bound blink vertices')
            need(isinstance(faces,list) and 0<len(faces)<=64 and len(set(faces))==len(faces)
                 and all(type(i)is int and 0<=i<len(F) for i in faces),'invalid target-bound blink face support')
            need(np.isin(inv[seeds],inv[F[ids+faces]].ravel()).all(),'blink vertex lacks selected source-face support')
            need(np.linalg.norm(V[seeds]-e['center'],axis=1).max()<max(e['width'],e['height'])*1.5,'blink mask leaves measured eye neighborhood')
    need(not used.intersection(s['face'] for s in m['cut_segments']),'mouth/eye cut scope overlaps')
    return p

def continuous_source_normals(positions, faces, original_normals):
    """Shade exact coincident source vertices continuously; never weld or move.

    Opt-in correction for split render vertices with inconsistent Meshy normals.
    Unreferenced vertices keep their source normals. Referenced cancelling fans
    refuse instead of inventing a direction. UV coordinates remain independent.
    """
    v=np.asarray(positions,float);f=np.asarray(faces,int);n=np.asarray(original_normals,float)
    need(v.ndim==2 and v.shape[1]==3 and n.shape==v.shape and np.isfinite(v).all() and np.isfinite(n).all(),'invalid source normal arrays')
    need(f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.min()>=0 and f.max()<len(v),'invalid source normal faces')
    unique,group=np.unique(v,axis=0,return_inverse=True)
    accumulated=np.zeros_like(unique);tri=v[f]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    for corner in range(3):np.add.at(accumulated,group[f[:,corner]],cross)
    used=np.unique(group[f]);length=np.linalg.norm(accumulated,axis=1)
    need(np.isfinite(length).all() and np.all(length[used]>1e-20),'undefined continuous source normal')
    accumulated[used]/=length[used,None]
    out=n.copy();mask=np.isin(group,used);out[mask]=accumulated[group[mask]]
    return out


def compile_face(target,p):
    """Return arrays only. No filesystem, Blender import or model write."""
    validate_packet(p,target);m=p['mouth']
    policy=p.get('source_normal_policy','PRESERVE')
    need(policy in ('PRESERVE','EXACT_POSITION_AREA_WEIGHTED'),'unsupported source normal policy')
    if policy!='PRESERVE':
        target={**target,'normals':continuous_source_normals(target['positions'],target['indices'],target['normals'])}
    r=subdivide_cut(target['positions'],target['indices'],target['normals'],target['uv'],m['cut_segments'],m['cut_points'])
    q=split_slit(r['positions'],r['faces'],r['normals'],r['uv'],r['seam_geometric_ids'],up=[0,1,0])
    baseV=q['positions'];baseF=q['faces'];baseN=q['normals'];baseT=q['uv'];sides=q['seam_sides']
    eye_ids=set(i for e in p['eyes'].values() for i in e['target_face_ids']);keep=~np.isin(r['source_face'],list(eye_ids))
    V=baseV.tolist();N=baseN.tolist();UV=baseT.tolist();F=baseF[keep].tolist();materials=[0]*len(F);source_faces=r['source_face'][keep].tolist()
    protected_original_faces=int(sum(i not in eye_ids and i not in {s['face'] for s in m['cut_segments']} for i in range(len(target['indices']))))
    # Mouth geodesics use slit side labels, so coincident UV copies move together
    # without rejoining upper and lower lips across the newly cut seam.
    wu=geodesic_weight(baseV,baseF[keep],q['upper'][1:-1],m['falloff'],sides=sides)
    wl=geodesic_weight(baseV,baseF[keep],q['lower'][1:-1],m['falloff'],sides=sides)
    lower=wl*np.clip((wl-wu)*4,0,1);upper=wu*np.clip((wu-wl)*4,0,1);oral=lower+upper
    jaw=lower.tolist();upper_w=upper.tolist();lower_w=lower.tolist();mouth_w=oral.tolist();tongue=[];eyes={};blink_fields={}
    def append_vertex(pt,normal,uv,*,j=0,u=0,l=0,o=0):
        k=len(V);V.append(np.asarray(pt).tolist());N.append(np.asarray(normal).tolist());UV.append(np.asarray(uv).tolist());jaw.append(float(j));upper_w.append(float(u));lower_w.append(float(l));mouth_w.append(float(o));return k
    def append_face(row,material):F.append(list(row));materials.append(material);source_faces.append(-1)
    def socket(rim,positions,apex,material,weights=None):
        previous=list(rim)
        for ring in positions:
            new=[]
            for i,pt in enumerate(ring):
                root=int(rim[i]);nn=np.asarray(pt)-np.asarray(apex);nn=nn/np.linalg.norm(nn) if np.linalg.norm(nn)>1e-12 else np.array([0,0,1.])
                new.append(append_vertex(pt,nn,[0,0],j=jaw[root],u=upper_w[root],l=lower_w[root],o=mouth_w[root]))
            for i,a in enumerate(previous):
                j=(i+1)%len(previous);append_face([a,previous[j],new[j]],material);append_face([a,new[j],new[i]],material)
            previous=new
        ci=append_vertex(apex,[0,0,1],[0,0],j=float(np.mean([jaw[i] for i in rim])))
        for i,a in enumerate(previous):append_face([a,previous[(i+1)%len(previous)],ci],material)
        return list(range(min(previous),len(V)))
    # A closed neutral slit opens into a constructed hidden oral cavity.
    rim=q['upper'][::-1]+q['lower'][1:-1];rp=baseV[rim];c=np.asarray(m['center']);depth=m['cavity_depth']
    side_sign=np.r_[np.ones(len(q['upper'])), -np.ones(len(q['lower'])-2)]
    rings=[]
    for shrink,d in ((.95,depth*.30),(.75,depth*.72),(.45,depth)):
        ring=c+(rp-c)*shrink+np.array([0,0,-d]);ring[:,1]+=side_sign*d*.25;rings.append(ring)
    socket(rim,rings,c+[0,0,-depth*1.15],1)
    # Small hidden oral volumes, on the body mesh so native visemes move them
    # without requiring an independent companion FX controller.
    for name,offset,radii,material,jweight in (
        ('upper_teeth',[0,m['width']*.065,-depth*.24],[m['width']*.34,m['width']*.035,depth*.14],2,0),
        ('lower_teeth',[0,-m['width']*.065,-depth*.25],[m['width']*.30,m['width']*.030,depth*.13],2,1),
        ('tongue',[0,-m['width']*.075,-depth*.50],[m['width']*.25,m['width']*.034,depth*.40],3,1)):
        a=ellipsoid(c+offset,radii);start=len(V)
        for pt,nn,uv in zip(a['positions'],a['normals'],a['uv']):append_vertex(pt,nn,uv,j=jweight)
        for row in a['faces']:append_face(row+start,material)
        if name=='tongue':tongue=list(range(start,len(V)))
    # Retain actual imported eye-facing triangles and texture coordinates;
    # only their hidden backing and the body socket are newly constructed.
    G,inv=np.unique(baseV,axis=0,return_inverse=True)
    for side,e in p['eyes'].items():
        ef=baseF[np.isin(r['source_face'],e['target_face_ids'])];used,flat=np.unique(ef,return_inverse=True)
        ev=baseV[used].copy();en=baseN[used].copy();et=baseT[used].copy();eflocal=flat.reshape(-1,3)
        loop=boundary_loop(inv[ef]);rim=[int(np.flatnonzero(inv==g)[0]) for g in loop]
        pivot=np.asarray(e['pivot']);forward=unit(e['forward']);rad=e['radius'];cp=baseV[rim]
        ring=pivot+(cp-pivot)*.75-forward*rad*.25;socket(rim,[ring],pivot-forward*rad*.45,1)
        # Construct eye backing using its compact original front boundary.
        eg,ei=np.unique(ev,axis=0,return_inverse=True);el=boundary_loop(ei[eflocal]);er=[int(np.flatnonzero(ei==g)[0]) for g in el]
        outv=ev.tolist();outn=en.tolist();outt=et.tolist();outf=eflocal.tolist();outmat=[0]*len(outf)
        back=[]
        for i in er:
            pt=pivot+(ev[i]-pivot)*.75-forward*rad*.25;back.append(len(outv));outv.append(pt.tolist());nn=unit(pt-pivot);outn.append(nn.tolist());outt.append([0,0])
        for i,a in enumerate(er):
            k=(i+1)%len(er);outf.extend([[er[k],a,back[i]],[er[k],back[i],back[k]]]);outmat.extend([4,4])
        cap=len(outv);outv.append((pivot-forward*rad*.45).tolist());outn.append((-forward).tolist());outt.append([0,0])
        for i,b in enumerate(back):outf.append([back[(i+1)%len(back)],b,cap]);outmat.append(4)
        eyes[side]=dict(positions=np.asarray(outv),normals=np.asarray(outn),uv=np.asarray(outt),faces=np.asarray(outf,int),materials=np.asarray(outmat,int),source_face_ids=e['target_face_ids'],source_front_vertex_count=len(ev),pivot=pivot)
        closure_seeds=np.unique(np.r_[rim,e.get('blink_full_closure_target_vertices',[])].astype(int))
        w=geodesic_weight(baseV,baseF[keep],closure_seeds,e['falloff'],sides=sides)
        look_weight=geodesic_weight(baseV,baseF[keep],rim,e['falloff'],sides=sides) if e.get('blink_full_closure_target_vertices') else w
        blink_fields[side]=(w,rim,closure_seeds,look_weight)
    lid_panels={}
    for side,e in p['eyes'].items():
        if 'functional_lids' not in e:continue
        panel=compile_lid_panels(target,e);start=len(V);first_face=len(F)
        for pt,nn,uv in zip(panel['positions'],panel['normals'],panel['uv']):append_vertex(pt,nn,uv)
        for row in panel['faces']:append_face(row+start,0)
        panel['vertex_start']=start;panel['face_start']=first_face;lid_panels[side]=panel
    V=np.asarray(V);N=np.asarray(N);UV=np.asarray(UV);F=np.asarray(F,int)
    jw=np.asarray(jaw);upw=np.asarray(upper_w);loww=np.asarray(lower_w);mw=np.asarray(mouth_w);amount=m['motion'];zero=np.zeros_like(V)
    atoms={name:zero.copy() for name in set().union(*(z.keys() for z in shapelib.VISEMES.values()))}
    atoms['JawOpen']=faceops.rotate_about(V,[],jw,m['jaw_pivot'],m['jaw_axis'],np.deg2rad(m['jaw_angle_degrees']))
    atoms['MouthUpperUp']=faceops.translate(V,upw,[0,1,0],amount)
    atoms['MouthPress']=faceops.translate(V,loww-upw,[0,1,0],amount*.12)
    atoms['LipBite']=faceops.translate(V,loww,[0,1,-1],amount*.55)
    horizontal=np.clip((V[:,0]-c[0])/(m['width']*.5),-1,1)
    atoms['MouthStretchLeft']=faceops.translate(V,mw*np.clip(horizontal,0,1),[1,0,0],amount)
    atoms['MouthStretchRight']=faceops.translate(V,mw*np.clip(-horizontal,0,1),[-1,0,0],amount)
    atoms['LipPucker']=faceops.translate(V,mw*horizontal,[-1,0,0],amount)
    atoms['LipFunnel']=faceops.translate(V,mw,[0,0,1],amount)
    tongue_w=np.zeros(len(V));tongue_w[tongue]=1
    atoms['TongueOut']=faceops.translate(V,tongue_w,[0,0,1],amount*1.2)
    atoms['TongueUp']=faceops.translate(V,tongue_w,[0,1,0],amount*.8)
    shapes=compose_visemes(atoms);shapes['JawOpen']=atoms['JawOpen'];blink=zero.copy();look=zero.copy();lid_checks={}
    intermediate=any(panel['frame_positions'] for panel in lid_panels.values())
    frames={weight:zero.copy() for weight in (25,50,75)} if intermediate else {}
    for side,e in p['eyes'].items():
        w,rim,closure_seeds,look_weight=blink_fields[side];full=np.zeros(len(V));full[:len(w)]=w
        look_full=np.zeros(len(V));look_full[:len(look_weight)]=look_weight
        look+=faceops.translate(V,look_full,e['up'],e['height']*.07)
        if side in lid_panels:
            panel=lid_panels[side];start=panel['vertex_start'];end=start+len(panel['positions'])
            blink[start:end]=panel['closed_positions']-panel['positions']
            for weight,delta in frames.items():delta[start:end]=panel['frame_positions'][weight]-panel['positions']
            # Report-only rounding; construction and saved array hashes retain
            # full precision. Host and Blender may use different BLAS builds.
            checks={**panel['checks'],'skin_barycentric_report_resolution':1e-9,
                    'skin_triangle_support':[{**a,'skin_barycentric':np.round(a['skin_barycentric'],9).tolist()} for a in panel['checks']['skin_triangle_support']]}
            lid_checks[side]={**checks,'body_vertex_start':start,'body_face_start':panel['face_start'],'parts':panel['parts'],'gaze_degrees_authored':e['gaze_degrees'],'runtime_gaze':'UNVERIFIED'}
            continue
        delta=close_lid_delta(V,rim,full,center=e['center'],axis=e['axis'],up=e['up'],forward=e['forward'],front=e['closure_front'])
        need(np.linalg.norm(delta,axis=1).max()<=e['height']*1.5,'blink displacement exceeds measured local bound')
        blink+=delta
        lid_checks[side]={'margin_max_closed_vertical_error':report_measurement(np.max(np.abs((V[rim]+delta[rim]-e['center'])@np.asarray(e['up'])))), 'full_closure_seed_count':len(closure_seeds),'max_displacement_target_units':report_measurement(np.linalg.norm(delta,axis=1).max()),'gaze_degrees_authored':e['gaze_degrees'],'runtime_gaze':'UNVERIFIED'}
    shapes.update(Blink=blink,LookUp=look,LookDown=-look)
    shapes.update({'AF_Blink_'+str(weight).zfill(3):delta for weight,delta in frames.items()})
    corner_weight=mw*np.abs(horizontal)
    smile=faceops.translate(V,corner_weight,[0,1,0],amount)
    shapes['exp_happy']=smile*.75+(frames[25]*(.12/.25) if intermediate else blink*.12);shapes['exp_sad']=-smile*.65
    frame_contract={}
    if intermediate:
        frame_contract={'blink_frame_contract':dict(schema='af-relay-blink-frames/1',mesh='Relay_Body',final_shape='Blink',coordinate_encoding='BLENDER_LOCAL_FLOAT32_POSITIONS',frames=[dict(weight=weight,source_shape=name,coordinate_sha256=importer.array_hash(importer.convert_positions(V+shapes[name]))) for weight,name in ((25,'AF_Blink_025'),(50,'AF_Blink_050'),(75,'AF_Blink_075'),(100,'Blink'))],runtime_binding='NOT_BOUND',acceptance_gate=False)}
    need(all(np.isfinite(a).all() and a.shape==V.shape for a in shapes.values()),'invalid facial delta')
    need(all(np.any(shapes['vrc.v_'+name]) for name in shapelib.VISEME_ORDER),'empty required viseme')
    upper_ids=np.asarray(q['upper'][1:-1]);lower_ids=np.asarray(q['lower'][1:-1]);gap=(V[upper_ids]+shapes['vrc.v_aa'][upper_ids])[:,1]-(V[lower_ids]+shapes['vrc.v_aa'][lower_ids])[:,1]
    need(np.all(gap>0),'AA does not open the constructed lip seam')
    changed=np.flatnonzero(np.any(np.stack(list(shapes.values()))!=0,axis=(0,2)))
    result={'body':dict(positions=V,normals=N,uv=UV,faces=F,materials=np.asarray(materials),shapes=shapes,source_face=np.asarray(source_faces)), 'eyes':eyes,
            'report':{**frame_contract,'source_normal_policy':policy,'source_body_triangles':len(target['indices']),'body_triangles':len(F),'eye_triangles':{s:len(e['faces']) for s,e in eyes.items()},'protected_original_faces':protected_original_faces,
                      'mouth_cut_target_faces':sorted({s['face'] for s in m['cut_segments']}),'interpolated_vertices':r['provenance'],'shape_changed_vertices':changed.tolist(),
                      'measurement_resolution_target_units':1e-12,'aa_lip_gap_target_units':{'min':report_measurement(gap.min()),'max':report_measurement(gap.max())},'lid_margin_checks':lid_checks,
                      'visual_approval':False,'runtime_features':'UNVERIFIED','full_body_rig':'NOT_CREATED','emotion_menu':'NOT_CREATED'}}
    if 'lid_transition' in p:_apply_lid_transition(target,p,result,lid_panels)
    return result


def _apply_lid_transition(target,p,result,cores):
    """Replace addressed source faces without changing any existing vertex row.

    Residuals retain all source-prefix shape fields. Only the new collar's Blink
    trajectories are overridden by the bounded transition compiler. Hidden old
    backing stays intact; its connection to the new front requires inspection.
    """
    from blender_scripts.authoring import relay_lid_transition as transition
    body=result['body'];report=result['report'];count=len(target['positions'])
    need(set(cores)==set(p['eyes'])=={'left','right'},'bilateral transition cores required')
    need(np.array_equal(body['positions'][:count],target['positions']),'transition source prefix changed')
    inherited={name:delta[:count] for name,delta in body['shapes'].items()}
    blink_names={25:'AF_Blink_025',50:'AF_Blink_050',75:'AF_Blink_075',100:'Blink'}
    need(set(blink_names.values())<=set(inherited),'transition needs all existing Blink frames')
    original_count=len(body['positions']);original_faces=body['faces'];original_source=body['source_face']
    prefix={key:importer.array_hash(body[key]) for key in ('positions','normals','uv')}
    prefix_shapes={name:importer.array_hash(delta) for name,delta in body['shapes'].items()}
    smooth=p['lid_transition']==transition.SMOOTH_SETTINGS
    before_normals=body['normals'].copy() if smooth else None
    before_shapes={name:a.copy() for name,a in body['shapes'].items()} if smooth else None
    repaired_rows=[]
    outputs={};replaced=set();mouth=set(report['mouth_cut_target_faces']);eye_sources={}
    for side,e in p['eyes'].items():
        out=transition.compile_transition(target,e,cores[side],target['normals'],p['lid_transition'])
        if '_repaired_core' in out:
            need(smooth,'core correction requires explicit policy')
            old=cores[side];new=out['_repaired_core'];start=old['vertex_start'];end=start+len(old['positions'])
            need(start>=count and end<=original_count,'core correction leaves new tissue')
            need(all(np.array_equal(new[k],old[k]) for k in ('positions','uv','faces')),
                 'core correction changed neutral, UV or topology')
            need(set(new['frame_positions'])=={25,50,75,100},'core correction frame inventory changed')
            previous=body['shapes']['AF_Blink_025'][start:end].copy()
            for weight,name in blink_names.items():
                frame=np.asarray(new['frame_positions'][weight]);need(frame.shape==old['positions'].shape and np.isfinite(frame).all(),'invalid corrected core frame')
                body['shapes'][name][start:end]=frame-old['positions']
            body['shapes']['exp_happy'][start:end]+=(body['shapes']['AF_Blink_025'][start:end]-previous)*(.12/.25)
            need(np.asarray(new['normals']).shape==old['normals'].shape and np.isfinite(new['normals']).all(),'invalid corrected core normals')
            body['normals'][start:end]=new['normals'];repaired_rows.extend(range(start,end))
            row=report['lid_margin_checks'][side]
            row['previous_core_pose_checks']={k:row.pop(k) for k in ('closed_source_envelope','all_sampled_poses') if k in row}
            row['closed_source_envelope']=out['report']['core_surface_correction']
            row['all_sampled_poses']=transition.assess_stored_orientation({0:new['positions'],**new['frame_positions']},new['faces'],np.asarray(e['forward']))
        else:need(not smooth,'smooth policy omitted corrected core')
        ids=out['source_face_replacements']
        need(isinstance(ids,list) and ids and len(set(ids))==len(ids)
             and all(type(i)is int and 0<=i<len(target['indices']) for i in ids),'invalid transition replacement IDs')
        need(not replaced.intersection(ids) and not mouth.intersection(ids),'transition replacement scopes overlap')
        other=set(p['eyes']['left' if side=='right' else 'right']['target_face_ids'])
        need(not other.intersection(ids),'transition addresses opposite eye')
        replaced.update(ids);outputs[side]=out
        eye=result['eyes'][side];front=np.sort(np.asarray(e['target_face_ids'],int));nfront=len(front)
        need(np.array_equal(eye['positions'][eye['faces'][:nfront]],target['positions'][target['indices'][front]]),
             'eye front source face order changed')
        need(np.array_equal(eye['uv'][eye['faces'][:nfront]],target['uv'][target['indices'][front]])
             and np.array_equal(eye['normals'][eye['faces'][:nfront]],target['normals'][target['indices'][front]])
             and np.all(eye['materials'][:nfront]==0),'eye front source UV/normal/material correspondence changed')
        eye_sources[side]=np.r_[front,np.full(len(eye['faces'])-nfront,-1,dtype=int)]
    if smooth:
        mask=np.zeros(original_count,bool);mask[repaired_rows]=True
        need(np.array_equal(body['normals'][~mask],before_normals[~mask]),'core correction changed protected normals')
        allowed=set(blink_names.values())|{'exp_happy'}
        need(all(np.array_equal(body['shapes'][name][~mask],a[~mask]) and
                 (name in allowed or np.array_equal(body['shapes'][name],a)) for name,a in before_shapes.items()),
             'core correction changed protected shape field')
        need(all(importer.array_hash(body[k])==prefix[k] for k in ('positions','uv')),'core correction changed neutral or UV')
        prefix['normals']=importer.array_hash(body['normals'])
        prefix_shapes={name:importer.array_hash(delta) for name,delta in body['shapes'].items()}
    # Every address must remove exactly one original face from its original
    # owner; post-mouth IDs and constructed backing are never source addresses.
    inventory=np.r_[original_source,*(eye_sources[s] for s in p['eyes'])]
    need(all(np.count_nonzero(inventory==i)==1 for i in replaced),'ambiguous or missing source replacement face')
    keep=~np.isin(original_source,list(replaced));face_map=np.full(len(original_faces),-1,int);face_map[keep]=np.arange(keep.sum())
    for key in ('faces','materials','source_face'):body[key]=body[key][keep]
    for side,source in eye_sources.items():
        eye=result['eyes'][side];mask=~np.isin(source,outputs[side]['source_face_replacements'])
        eye['faces']=eye['faces'][mask];eye['materials']=eye['materials'][mask];eye['source_face']=source[mask]
    for side,core in cores.items():
        old=np.arange(core['face_start'],core['face_start']+len(core['faces']));mapped=face_map[old]
        need(np.array_equal(mapped,np.arange(mapped[0],mapped[0]+len(old))),'transition changed original core faces')
        report['lid_margin_checks'][side]['body_face_start']=int(mapped[0])
        report['lid_margin_checks'][side]['body_face_ids']=mapped.tolist()

    def append(mesh,piece,source_faces,*,moving=False):
        start=len(mesh['positions']);first_face=len(mesh['faces']);addresses=piece['vertex_source']
        fields=transition.interpolate_fields(target,addresses,inherited)
        need(len(addresses)==len(piece['positions']) and len(source_faces)==len(piece['faces']),
             'transition source provenance length differs')
        need(all(all(addresses[int(i)]['target_face']==int(source) for i in face)
             for face,source in zip(piece['faces'],source_faces)),'transition triangle/source addresses differ')
        need('materials' not in piece or np.all(np.asarray(piece['materials'])==0),'transition source material differs')
        reconstructed=transition.interpolate_fields(target,addresses,{'positions':target['positions'],'uv':target['uv']})
        need(np.allclose(piece['positions'],reconstructed['positions'],atol=1e-12,rtol=0)
             and np.allclose(piece['uv'],reconstructed['uv'],atol=1e-12,rtol=0),'transition neutral/source UV reconstruction differs')
        if moving:
            need(set(piece['frames'])=={0,25,50,75,100} and np.array_equal(piece['frames'][0],piece['positions']),
                 'transition neutral frame differs')
            for weight,name in blink_names.items():fields[name]=piece['frames'][weight]-piece['positions']
            if smooth:fields['exp_happy']+=(fields['AF_Blink_025']-transition.interpolate_fields(target,addresses,{'old':inherited['AF_Blink_025']})['old'])*(.12/.25)
        existing=mesh.get('shapes',{})
        need(set(existing)<=set(fields),'unmapped existing shape field')
        mesh['shapes']={name:np.concatenate([existing[name] if name in existing else np.zeros((start,3)),delta]) for name,delta in fields.items()}
        for key in ('positions','normals','uv'):mesh[key]=np.concatenate([mesh[key],piece[key]])
        mesh['faces']=np.concatenate([mesh['faces'],np.asarray(piece['faces'],int)+start])
        mesh['materials']=np.r_[mesh['materials'],np.zeros(len(piece['faces']),dtype=int)]
        mesh['source_face']=np.r_[mesh['source_face'],np.full(len(source_faces),-1,int) if moving else source_faces]
        return {'vertex_start':start,'vertex_count':len(piece['positions']),'face_start':first_face,
                'face_count':len(piece['faces']),'vertex_source':report_addresses(addresses),'triangle_source':np.asarray(source_faces).tolist()}

    def report_addresses(addresses):
        # Existing core support uses the same report precision. Full source
        # barycentrics still drive interpolation and every reconstruction check.
        return [{**a,'barycentric':np.round(a['barycentric'],9).tolist()} if 'barycentric' in a else dict(a) for a in addresses]

    details={}
    for side,out in outputs.items():
        residuals=out['residuals'];need(set(residuals)=={'BODY','EYE'},'complete transition residual ownership required')
        records={}
        for owner,mesh in (('BODY',body),('EYE',result['eyes'][side])):
            piece=residuals[owner];source=np.asarray(piece['triangle_source'],int)
            need(set(source)<=set(out['source_face_replacements']),'residual leaves addressed source')
            if owner=='EYE':need(set(source)<=set(p['eyes'][side]['target_face_ids']),'eye residual lacks original eye ownership')
            records[owner]=append(mesh,piece,source)
        collar_sources=[r['target_face'] for r in out['triangle_source']]
        need(set(collar_sources)<=set(out['source_face_replacements']),'collar leaves addressed source')
        collar=append(body,out,collar_sources,moving=True)
        collar['triangle_source']=report_addresses(out['triangle_source'])
        collar['stationary_outer_vertex_ids']=(np.asarray(out['stationary_outer_vertex_ids'])+collar['vertex_start']).tolist()
        front=set(p['eyes'][side]['target_face_ids']);cut=front.intersection(out['source_face_replacements'])
        details[side]={'source_face_replacements':out['source_face_replacements'],'residuals':records,'collar':collar,'compiler':out['report'],
          'source_roles':{'original_eye_front_faces':sorted(front),'retained_whole_eye_front_faces':sorted(front-cut),
            'replaced_eye_front_faces':sorted(cut),'original_hidden_backing_faces':int(np.count_nonzero(eye_sources[side]<0)),
            ('retained_core_topology_faces' if smooth else 'unchanged_moving_core_faces'):len(cores[side]['faces']),'original_front_correspondence':'EXACT_POSITIONS_UV_POLICY_NORMALS_MATERIAL_0'}}
    need(all(importer.array_hash(body[k][:original_count])==h for k,h in prefix.items()),'transition changed original body rows')
    need(all(importer.array_hash(body['shapes'][name][:original_count])==h for name,h in prefix_shapes.items()),'transition changed original shape/core frames')
    need(all(a.shape==mesh['positions'].shape and np.isfinite(a).all()
         for mesh in (body,*result['eyes'].values()) for a in mesh['shapes'].values()),'invalid extended shape fields')
    report['body_triangles']=len(body['faces']);report['body_vertices']=len(body['positions'])
    report['eye_triangles']={s:len(e['faces']) for s,e in result['eyes'].items()}
    report['eye_vertices']={s:len(e['positions']) for s,e in result['eyes'].items()}
    report['protected_original_faces']-=int(np.count_nonzero(np.isin(original_source,list(replaced))))
    report['shape_changed_vertices']=np.flatnonzero(np.any(np.stack(list(body['shapes'].values()))!=0,axis=(0,2))).tolist()
    for row in report['blink_frame_contract']['frames']:
        row['coordinate_sha256']=importer.array_hash(importer.convert_positions(body['positions']+body['shapes'][row['source_shape']]))
    for eye in result['eyes'].values():eye['source_face_ids']=np.unique(eye['source_face'][eye['source_face']>=0]).tolist()
    stored_prefix={'positions':importer.array_hash(importer.convert_positions(body['positions'][:original_count])),
      'normals':importer.array_hash(point_normal_values(body['normals'][:original_count])),
      'uv':importer.array_hash(importer.convert_uv(body['uv'][:original_count]))}
    stored_shapes={name:importer.array_hash(importer.convert_positions(body['positions'][:original_count]+delta[:original_count])) for name,delta in body['shapes'].items()}
    report['lid_transition']={'schema':'af-relay-lid-transition-integration/1','settings':p['lid_transition'],
      'source_sha256':target['source_sha256'],'source_normal_policy':report['source_normal_policy'],
      'original_body_vertex_count':original_count,'source_barycentric_report_resolution':1e-9,
      'original_body_stored_prefix_sha256':stored_prefix,'original_stored_shape_prefix_sha256':stored_shapes,
      'sides':details,'acceptance_gate':False,'status':'HOST_COMPILED_REQUIRES_LIVE_INSPECTION',
      'limitations':['Original hidden eye backing and body sockets remain; new front boundaries may expose gaps during gaze.',
                    'Core expression fields remain unchanged; collar inherits source expressions except its authored Blink frames. Combined expressions require inspection.',
                    'Host construction alone does not establish visual approval, saved-scene verification, continuous intersection or runtime behavior.']}
    if smooth:
        report['lid_transition']['core_correction']={'policy':'SOURCE_MARGIN_SMOOTH_V1',
            'vertex_ids':repaired_rows,'neutral_source_and_other_channels_exact':True,
            'changed_channels':['AF_Blink_025','AF_Blink_050','AF_Blink_075','Blink','exp_happy','new core normals'],
            'pose_geometry':'DIAGNOSTIC_REQUIRES_MATCHED_LIVE_REVIEW'}
        report['lid_transition']['limitations'][1]='New core/collar Blink and derived Happy fields changed; other expression fields remain exact. Collar interior slope and meeting-line readability require live inspection.'
        def measured(value):
            # Report-only canonical decimal representation. All geometry,
            # guards and stored hashes above use the unrounded values.
            if isinstance(value,(float,np.floating)):return report_measurement(value)
            if isinstance(value,dict):return {k:measured(v) for k,v in value.items()}
            if isinstance(value,list):return [measured(v) for v in value]
            return value
        report['lid_transition']=measured(report['lid_transition'])
        for row in report['lid_margin_checks'].values():
            row['closed_source_envelope']=measured(row['closed_source_envelope'])
            row['all_sampled_poses']=measured(row['all_sampled_poses'])

def _resolve(root,path):
    p=Path(path);return p.resolve() if p.is_absolute() else (Path(root)/p).resolve()

def bound_paths(job,root):
    need(job.get('derivation')==DERIVATION,'unsupported face derivation')
    b=job.get('construction_source',{})
    need(b.get('schema')=='af-relay-face-sources/1' and b.get('operation')=='FUNCTIONAL_FACE_PREPARE'
         and all(isinstance(b.get(k),dict) for k in ('source','target','parameters')),'exact face source bindings required')
    need(job.get('acceptance',{}).get('functional_face')=={'diagnostic_only':True,'preserve_neutral_exterior':True,'normal_error_max':.0002},'fixed preparation-only preservation settings required')
    for k in ('source','target'):
        need(b[k].get('objects')==[importer.SOURCE_OBJECT],'one exact primitive binding required')
    paths={}
    for k in ('source','target','parameters'):
        row=b[k];path=_resolve(root,row['path']);need(path.is_file() and sha(path)==row.get('sha256'),k+' hash mismatch');paths[k]=path
    staging=_resolve(root,job['staging']);need(staging.is_relative_to(_resolve(root,'builds/_work')),'staging outside mutable work namespace')
    need(not staging.exists(),'fresh face staging required')
    paths.update(staging=staging,candidate=staging/'face.blend',report=staging/'report.json',receipt=staging/'receipt.json')
    return paths

def validate_support(p,target,root):
    """Reconstruct sealed target support, not transfer raw render IDs."""
    for row in [p['registration'],*p['guides']]:
        path=_resolve(root,row['path']);need(path.is_file() and sha(path)==row['sha256'],'guide/registration evidence hash changed')
    registry=json.loads(_resolve(root,p['registration']['path']).read_text('utf-8'))
    matches=[r for r in registry['components'] if r['source_sha256']==p['source']['sha256'] and r['target_sha256']==p['target']['sha256']]
    need(len(matches)==1,'registration does not bind this source and target')
    actual=matches[0]['registration'];reg=p['registration']
    need(all(reg[k]==actual[v] for k,v in (('target_to_source_scale','target_to_source_scale'),('row_rotation','row_rotation'),('translation','translation'))),'registration values changed')
    rot=np.asarray(reg['row_rotation']);scale=reg['target_to_source_scale'];offset=np.asarray(reg['translation'])
    guide=json.loads(_resolve(root,p['guides'][0]['path']).read_text());mouth=json.loads(_resolve(root,p['guides'][1]['path']).read_text())
    need(guide['source']['sha256']==mouth['source_sha256']==p['source']['sha256'],'raw guide source mismatch')
    support=[];raw=[]
    for side,e in p['eyes'].items():
        rows=e['source_guide_to_target'];src=[r['raw_xyz'] for r in guide['eyes'][side]['anchor_contour']]
        need(len(rows)==len(src),'incomplete eye support');support.extend(rows);raw.extend(src)
    line=[]
    for path in mouth['paths']:
        for s in path['segments']:
            if not line:line.append(s['endpoint_raw_xyz'][0])
            line.append(s['endpoint_raw_xyz'][1])
    need(len(p['mouth']['guide_to_target'])==len(line),'incomplete mouth support')
    support.extend(p['mouth']['guide_to_target']);raw.extend(line)
    for row,q in zip(support,(np.asarray(raw)-offset)@rot.T/scale):
        face=row['target_face'];bc=np.asarray(row['barycentric']);need(type(face)is int and 0<=face<len(target['indices']) and bc.shape==(3,) and bc.min()>=-1e-9 and abs(bc.sum()-1)<1e-9,'bad target guide support')
        tri=target['indices'][face];pt=bc@target['positions'][tri]
        need(np.allclose(q,row['query_target_xyz'],atol=1e-9,rtol=0) and np.allclose(pt,row['target_xyz'],atol=1e-9,rtol=0),'target guide position differs')
        need(np.allclose(bc@target['uv'][tri],row['target_uv'],atol=1e-9,rtol=0),'target guide UV differs')
        need(abs(np.linalg.norm(pt-q)-row['distance'])<1e-9 and row['distance']<.001,'source guide correspondence exceeds bound')
    return {'source_guides_attributed':len(support),'position_bound_target_units':.001,'proof':'sealed source guide plus actual target triangle barycentric reconstruction; not anatomical pivot proof'}

def _write(path,data):
    need(not path.exists(),'output already exists: '+str(path));path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n','utf-8')

def point_normal_values(normals):
    n=importer.convert_positions(normals).astype(float);length=np.linalg.norm(n,axis=1)
    need(np.isfinite(n).all() and np.all(length>1e-12),'invalid point normal')
    return (n/length[:,None]).astype(np.float32)

def _scene_snapshot(bpy):
    out={}
    for obj in sorted(bpy.context.scene.objects,key=lambda o:o.name):
        need(obj.type=='MESH' and not obj.parent and not obj.modifiers and not obj.vertex_groups,'unexpected rig or scene object')
        me=obj.data;v=np.array([x.co[:] for x in me.vertices],np.float32);faces=np.array([x.vertices[:] for x in me.polygons],int)
        uv=np.array([x.uv[:] for x in me.uv_layers.active.data],np.float32);norm=np.array([x.vector[:] for x in me.corner_normals],np.float32)
        need(np.isfinite(norm).all(),'nonfinite saved corner normals')
        keys={}
        if me.shape_keys:
            for key in me.shape_keys.key_blocks:
                a=np.array([x.co[:] for x in key.data],np.float32);need(np.isfinite(a).all(),'nonfinite saved shape')
                keys[key.name]={'sha256':importer.array_hash(a),'value':key.value,'relative':key.relative_key.name,'interpolation':key.interpolation}
        out[obj.name]={'vertices':len(v),'triangles':len(faces),'positions':importer.array_hash(v),'faces':face_index_hash(faces),'uv':importer.array_hash(uv),
                       'corner_normals':importer.array_hash(norm),'point_normal_storage':{'domain':me.attributes['custom_normal'].domain,'type':me.attributes['custom_normal'].data_type,'sha256':importer.array_hash(np.array([x.vector[:] for x in me.attributes['custom_normal'].data],np.float32))},'materials':normal_stage._material_snapshot(obj),
                       'material_indices':[x.material_index for x in me.polygons],'shape_keys':keys,'matrix':np.array(obj.matrix_world).tolist(),
                       'face_metadata':obj.get('relay_face_metadata')}
    return out

def verify_material_preservation(imported,objects):
    need(isinstance(imported,list) and len(imported)==1 and imported[0].get('nodes') and imported[0].get('images'),'missing imported material baseline')
    need(set(objects)=={'Relay_Body','Relay_LeftEye','Relay_RightEye'},'incomplete material object inventory')
    for row in objects.values():
        need(row.get('materials',[])[:1]==imported,'source material graph changed')
    return imported


def run_blender(job,paths,p,target,result):
    import bpy
    need(not bpy.data.filepath,'fresh Blender session required')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(paths['target']),import_pack_images=True,merge_vertices=False,import_shading='NORMALS')
    imported=[o for o in bpy.context.scene.objects if o.type=='MESH'];need(len(imported)==1,'ambiguous imported target')
    original=imported[0];need(len(original.data.materials)==1,'target material count changed');material=original.data.materials[0]
    original_material=normal_stage._material_snapshot(original)
    image_hashes={r['sha256'] for x in original_material for r in x['images']}
    need(image_hashes==set(target['image_hashes']),'target image payloads changed')
    materials=[material]
    for name,color,roughness in (('Relay_Oral',(.045,.010,.013,1),.9),('Relay_Teeth',(.83,.82,.74,1),.45),('Relay_Tongue',(.35,.075,.085,1),.8),('Relay_EyeBacking',(.82,.86,.86,1),.45)):
        mat=bpy.data.materials.new(name);mat.use_nodes=True;shader=mat.node_tree.nodes.get('Principled BSDF');shader.inputs['Base Color'].default_value=color;shader.inputs['Roughness'].default_value=roughness;materials.append(mat)
    errors={}
    def mesh_object(name,data,metadata):
        me=bpy.data.meshes.new(name);coords=importer.convert_positions(data['positions']);me.from_pydata(coords.tolist(),[],data['faces'].tolist());me.update()
        obj=bpy.data.objects.new(name,me);bpy.context.scene.collection.objects.link(obj)
        for mat in materials:me.materials.append(mat)
        for polygon,mi in zip(me.polygons,data['materials']):polygon.material_index=int(mi);polygon.use_smooth=True
        uv=me.uv_layers.new(name='UVMap');uv.active_render=True;target_uv=importer.convert_uv(data['uv'])[data['faces']].reshape(-1,2);uv.data.foreach_set('uv',target_uv.ravel())
        want=point_normal_values(data['normals'])
        # Native point domain retains the source's render-vertex normal values.
        # The separate real Cycles probe found CORNER storage unsafe on this input.
        layer=me.attributes.new(name='custom_normal',type='FLOAT_VECTOR',domain='POINT')
        need(layer.name=='custom_normal' and layer.data_type=='FLOAT_VECTOR' and layer.domain=='POINT','exact point-normal storage unavailable')
        layer.data.foreach_set('vector',want.ravel());me.update()
        stored=np.array([x.vector[:] for x in layer.data],np.float32);need(np.array_equal(stored,want),'point-normal storage changed values')
        got=np.array([x.vector[:] for x in me.corner_normals]);expected=want[data['faces']].reshape(-1,3)
        error=float(np.max(np.abs(got-expected)));need(np.isfinite(error) and error<=.0002,'corner normal import exceeds fixed precision bound');errors[name]=error
        obj['relay_face_metadata']=json.dumps(metadata,sort_keys=True)
        if data.get('shapes'):
            obj.shape_key_add(name='Basis',from_mix=False)
            for key,delta in data['shapes'].items():
                shape=obj.shape_key_add(name=key,from_mix=False);shape.data.foreach_set('co',importer.convert_positions(data['positions']+delta).ravel());shape.value=0
        # Source texture graph remains exactly the imported graph on every visible part.
        need(normal_stage._material_snapshot(obj)[:1]==original_material,'source material changed')
        actual=np.array([v.co[:] for v in me.vertices],np.float32)
        need(np.array_equal(actual,coords) and np.array_equal(np.array([x.uv[:] for x in uv.data],np.float32),target_uv),'mesh storage changed intended neutral arrays')
        return obj
    body=mesh_object('Relay_Body',result['body'],{'role':'body_with_functional_face','source_target_sha256':target['source_sha256'],'jaw_pivot_blender':importer.convert_positions([p['mouth']['jaw_pivot']])[0].tolist(),
         'jaw_axis_blender':importer.convert_positions([p['mouth']['jaw_axis']])[0].tolist(),'pivot_status':'AUTHORED_TECHNICAL_NOT_ANATOMICAL_MEASUREMENT','runtime':'UNVERIFIED'})
    for side,e in result['eyes'].items():
        settings=p['eyes'][side];mesh_object('Relay_'+side.capitalize()+'Eye',e,{'role':side+'_eye','source_target_sha256':target['source_sha256'],
            'pivot_blender':importer.convert_positions([e['pivot']])[0].tolist(),'forward_blender':importer.convert_positions([settings['forward']])[0].tolist(),
            'gaze_limit_degrees':settings['gaze_degrees'],'pivot_status':'AUTHORED_TECHNICAL_NOT_ANATOMICAL_MEASUREMENT','runtime':'UNVERIFIED'})
    bpy.data.objects.remove(original,do_unlink=True);bpy.context.view_layer.update()
    # Neutral evaluated mesh must agree; modifiers/rig remain a separate stage.
    ev=body.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    try:need(np.array_equal(np.array([x.co[:] for x in ev.vertices],np.float32),importer.convert_positions(result['body']['positions'])),'evaluated neutral differs')
    finally:body.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    before=_scene_snapshot(bpy)
    verify_material_preservation(original_material,before)
    need(not paths['candidate'].exists(),'candidate already exists')
    bpy.ops.wm.save_as_mainfile(filepath=str(paths['candidate']),check_existing=False)
    _sr_stage_report.write_stage_report(_SRPath(str(paths['candidate'])), stage='relay_face_prepare')
    bpy.ops.wm.open_mainfile(filepath=str(paths['candidate']),load_ui=False)
    after=_scene_snapshot(bpy);need(before==after,'saved/reopened face differs')
    return {'blender_version':bpy.app.version_string,'imported_target_material':original_material,'saved_reloaded_exact':True,'before':before,'after':after,'float_vector_point_normal_max_component_error':errors,
            'normal_runtime_render_compatibility':'UNVERIFIED; no Cycles or Unity render was performed by this stage'}

def run(job,job_path,*,repo_root=REPO):
    assert_inherited_transaction(STAGE)
    launch=normal_stage.verify_attested_job(job,job_path)
    from tools.lb_qa import require_product_authority
    authority=require_product_authority(STAGE,(),repo_root=repo_root,product=job.get('avatar_id') or job.get('product'),job=job)
    need(authority is not None,'registered current face writer required')
    paths=bound_paths(job,repo_root);p=json.loads(paths['parameters'].read_text('utf-8'));b=job['construction_source']
    for k in ('source','target'):
        need(p[k]['sha256']==b[k]['sha256'] and _resolve(repo_root,p[k]['path'])==paths[k],'parameter source binding mismatch')
    target=normal_stage.load_target(paths['target'],b['target']['sha256']);support=validate_support(p,target,repo_root)
    result=compile_face(target,p)
    paths['staging'].mkdir(parents=True,exist_ok=False)
    try:
        runtime=run_blender(job,paths,p,target,result)
        for k in ('source','target','parameters'):need(sha(paths[k])==b[k]['sha256'],'input changed during face preparation')
        need(sha(job_path)==launch['sha256'],'attested job changed')
        report={'schema':'af-relay-face-preparation-report/1','status':'FUNCTIONAL_FACE_PREPARED_REVIEW_REQUIRED','acceptance_gate':False,
                'construction_source':b,'parameters_sha256':b['parameters']['sha256'],'launcher_binding':launch,'support':support,
                'construction':result['report'],'scene':runtime,'candidate':{'path':'face.blend','sha256':sha(paths['candidate'])},
                'features':{'mouth_visemes':'AUTHORED_NOT_RUNTIME_VERIFIED','eyelid_shapes':'AUTHORED_NOT_RUNTIME_VERIFIED','eye_parts':'AUTHORED_UNRIGGED',
                            'automatic_eye_look':'NOT_BOUND','automatic_blink':'NOT_BOUND','emotion_shapes':'AUTHORED','emotion_controls':'NOT_BOUND'},
                'limitations':['No visual approval, full body rig, Unity import, VRChat runtime or headset readiness',
                               'Eye margins follow coarse target triangles and include possible lash pixels; require live inspection',
                               'New backing/teeth/tongue/cavity are technical construction choices, not original Meshy surface',
                               'No full self-intersection, oral containment or animation-combination acceptance',
                               'Existing target topology/material defects remain; the normal-transfer diagnostic is separate']}
        _write(paths['report'],report)
        receipt={'schema':'af-relay-face-preparation-receipt/1','operation_id':job['operation_id'],'action':job['action'],'lineage_id':job['lineage_id'],
                 'derivation':DERIVATION,'construction_source':b,'acceptance':job['acceptance'],'job':launch,'candidate':report['candidate'],
                 'report':{'path':'report.json','sha256':sha(paths['report'])},'output_objects':['Relay_Body','Relay_LeftEye','Relay_RightEye'],
                 'status':report['status'],'acceptance_gate':False,'runtime_ready':False}
        from factory.qa.sourcegate import postflight
        problems=postflight({**job,'repo_root':str(repo_root)},receipt,paths['staging']);need(not problems,'face postflight refused: '+repr(problems))
        _write(paths['receipt'],receipt);return receipt
    except Exception as exc:
        if not (paths['staging']/'error.json').exists():_write(paths['staging']/'error.json',{'error':str(exc),'acceptance_gate':False,'candidate_accepted':False})
        raise

def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args(argv)
    path=Path(args.job).resolve();return run(json.loads(path.read_text('utf-8')),path)

if __name__=='__main__':main(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
