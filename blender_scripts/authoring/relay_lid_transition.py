"""Bounded host compiler for source-clipped Relay eyelid transitions.

This module never reads/writes model files or starts applications. The caller
binds the exact source and settings through its existing factory transaction.
The output is diagnostic geometry, not a visual, runtime or topology approval.
It preserves the existing nonlinear core and replaces only addressed source
pieces; all source UV domains are carried by original-face barycentrics.
"""
import numpy as np
from factory.dcc.uv_surface import _clip

SETTINGS = dict(schema='af-relay-lid-transition/1',inner_grid_row=1,
                outer_offset=.002,outer_extra_search=.001,inner_offset=.0003,
                interface_forward_offset=.00015,source_layer_limit=.003,
                clearance=.00005,maximum_lift=.003,sample_steps=16)
SMOOTH_SETTINGS = dict(SETTINGS,surface_policy='SOURCE_MARGIN_SMOOTH_V1')

class Refused(RuntimeError):
    def __init__(self,message,diagnostic=None):
        super().__init__(message);self.diagnostic=diagnostic

def need(value,message):
    if not value:raise Refused(message)


def fixed_dot(a,b):
    """Small fixed-order products; BLAS/FMA must not decide clip topology."""
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    need(a.ndim>=1 and b.ndim in (1,2) and a.shape[-1]==b.shape[0] and b.shape[0]>0,'invalid fixed product')
    if b.ndim==1:
        result=a[...,0]*b[0]
        for j in range(1,len(b)):result=result+a[...,j]*b[j]
    else:
        result=a[...,0,None]*b[0]
        for j in range(1,len(b)):result=result+a[...,j,None]*b[j]
    return result

def _validate_source(target,normals):
    v=np.asarray(target['positions']);f=np.asarray(target['indices']);uv=np.asarray(target['uv']);n=np.asarray(normals)
    need(v.ndim==2 and v.shape[1:]==(3,) and len(v)>0 and np.isfinite(v).all(),'invalid source positions')
    need(f.ndim==2 and f.shape[1:]==(3,) and f.dtype.kind in 'iu' and len(f)>0 and f.min()>=0 and f.max()<len(v),'invalid source indices')
    need(uv.shape==(len(v),2) and np.isfinite(uv).all(),'invalid source UV')
    need(n.shape==v.shape and np.isfinite(n).all() and np.all(np.linalg.norm(n,axis=1)>1e-12),'invalid source normals')

def _addresses(target,records):
    faces=np.asarray(target['indices']);ids=[];weights=[]
    for record in records:
        fi=record.get('target_face');bc=np.asarray(record.get('barycentric'),float)
        need(type(fi)is int and 0<=fi<len(faces) and bc.shape==(3,) and np.isfinite(bc).all() and bc.min()>=-1e-9 and abs(bc.sum()-1)<1e-9,'invalid source address')
        ids.append(faces[fi]);weights.append(bc)
    return np.asarray(ids,int).reshape(-1,3),np.asarray(weights).reshape(-1,3)

def interpolate_fields(target,addresses,fields):
    """Interpolate every supplied original-vertex field, including shape deltas.

    No field names are selected or dropped. Caller supplies the original source
    prefix's fields, not a foreign mesh's vertex IDs. No normalization is done.
    """
    ids,bc=_addresses(target,addresses);out={};count=len(target['positions'])
    for name,field in fields.items():
        a=np.asarray(field)
        need(a.ndim>=1 and len(a)==count and np.isfinite(a).all(),'invalid source field '+name)
        out[name]=np.einsum('ij,ij...->i...',bc,a[ids])
    return out

def _validate_motion(collar,core,eye):
    frames=collar.get('frames',{});need(set(frames)=={0,25,50,75,100},'complete collar frames required')
    shape=np.asarray(frames[0]).shape
    need(len(shape)==2 and shape[1]==3 and all(np.asarray(v).shape==shape and np.isfinite(v).all() for v in frames.values()),'invalid collar frames')
    f=np.asarray(collar['faces']);fixed=np.asarray(collar['stationary_outer_vertex_ids'])
    need(f.ndim==2 and f.shape[1:]==(3,) and f.dtype.kind in 'iu' and len(f)>0 and f.min()>=0 and f.max()<shape[0],'invalid collar faces')
    need(fixed.ndim==1 and fixed.dtype.kind in 'iu' and (not len(fixed) or (fixed.min()>=0 and fixed.max()<shape[0])),'invalid stationary boundary')
    for k in frames:need(np.array_equal(frames[k][fixed],frames[0][fixed]),'declared stationary rows move')
    need(set(core.get('frame_positions',{}))=={25,50,75,100},'complete core frames required')
    xyz=np.asarray(core['positions']);cf=np.asarray(core['faces'])
    need(xyz.ndim==2 and xyz.shape[1:]==(3,) and np.isfinite(xyz).all(),'invalid core coordinates')
    need(cf.ndim==2 and cf.shape[1:]==(3,) and cf.dtype.kind in 'iu' and len(cf)>0 and cf.min()>=0 and cf.max()<len(xyz),'invalid core triangles')
    need(all(np.asarray(v).shape==xyz.shape and np.isfinite(v).all() for v in core['frame_positions'].values()),'invalid core frames')
    basis=np.asarray([eye[k] for k in ('axis','up','forward')]);center=np.asarray(eye['center'])
    need(basis.shape==(3,3) and np.isfinite(basis).all() and np.allclose(fixed_dot(basis,basis.T),np.eye(3),atol=1e-7,rtol=0) and center.shape==(3,) and np.isfinite(center).all(),'invalid eye frame')
    need(assess_stored_orientation(frames,f,basis[2])['nonpositive_triangle_samples']==0,'input stored collar orientation failure')

def area(poly):
    if len(poly)<3:return 0.
    p=np.asarray(poly);q=p-p[0]
    return abs(np.sum(q[:,0]*np.roll(q[:,1],-1)-q[:,1]*np.roll(q[:,0],-1)))/2

def subtract_convex(subject,cut):
    cut=np.asarray(cut,float)
    signed=np.sum(cut[:,0]*np.roll(cut[:,1],-1)-cut[:,1]*np.roll(cut[:,0],-1))
    if signed<0:cut=cut[::-1]
    def half(poly,a,b,positive):
        out=[]
        for p,q in zip(poly,np.roll(poly,-1,axis=0)):
            edge=b-a;dp=edge[0]*(p-a)[1]-edge[1]*(p-a)[0];dq=edge[0]*(q-a)[1]-edge[1]*(q-a)[0]
            if (dp>=0) if positive else (dp<=0):out.append(p)
            if (dp<0 and dq>0) or (dp>0 and dq<0):out.append(p+(q-p)*(dp/(dp-dq)))
        clean=[]
        for p in out:
            if not clean or np.linalg.norm(p-clean[-1])>1e-13:clean.append(p)
        if len(clean)>1 and np.linalg.norm(clean[0]-clean[-1])<=1e-13:clean.pop()
        return np.asarray(clean)
    remaining=[];inside=np.asarray(subject,float)
    for a,b in zip(cut,np.roll(cut,-1,axis=0)):
        if len(inside)<3:break
        outside=half(inside,a,b,False)
        if area(outside)>1e-20:remaining.append(outside)
        inside=half(inside,a,b,True)
    return remaining,inside


def assess_stored_orientation(frames, faces, forward):
    frames={k:np.asarray(v,np.float32).astype(float) for k,v in frames.items()}
    records=[]
    for i in range(17):
        factor=i/16;k=min(3,int(factor*4));a=factor*4-k
        v=frames[k*25]*(1-a)+frames[(k+1)*25]*a
        tri=v[faces];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);d=fixed_dot(cross,forward)
        bad=np.flatnonzero(d<=0)
        records.append(dict(factor=factor,nonpositive=len(bad),example_face_ids=bad[:12].tolist(),minimum_forward_twice_area=float(d.min())))
    return dict(nonpositive_triangle_samples=sum(r['nonpositive'] for r in records),samples=records)
def bary(points,tri):
    tri=np.asarray(tri,dtype=np.float64);d=np.asarray(points,dtype=np.float64)-tri[2]
    x=tri[0]-tri[2];y=tri[1]-tri[2];det=x[0]*y[1]-x[1]*y[0]
    if det==0:raise np.linalg.LinAlgError('singular source triangle')
    a=(d[:,0]*y[1]-d[:,1]*y[0])/det;b=(x[0]*d[:,1]-x[1]*d[:,0])/det
    return np.c_[a,b,1-(a+b)]

def inside_loop(point,loop):
    hit=False;x,y=point
    for a,b in zip(loop,np.roll(loop,-1,axis=0)):
        if (a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:hit=not hit
    return hit

def raw_grid_frames(target,e):
    from blender_scripts.authoring import relay_face_prepare as F
    """Reproduce current v4 pre-UV grid via its unchanged clearance kernel."""
    p=e['functional_lids'];cols=p['columns'];rows=p['rows']
    source=np.asarray(target['positions']);sf=np.asarray(target['indices'])
    center=np.asarray(e['center']);forward=F.unit(e['forward']);axis=F.unit(e['axis']);up=F.unit(e['up']);basis=np.asarray([axis,up,forward])
    opened=[];closed=[];ff=[];interior=[]
    for name,sign in (('upper',1),('lower',-1)):
        records=p['panels'][name]['surface_support']
        surface=np.asarray([fixed_dot(np.asarray(r['barycentric']),source[sf[r['target_face']]]) for r in records]).reshape(cols,rows,3)
        start=surface[:,:1];neutral=start+(surface-start)*p['open_compression']-forward*p['retraction']
        u=np.linspace(0,1,cols)[:,None];v=np.linspace(0,1,rows)[None,:]
        taper=np.minimum(np.minimum(u,1-u)*cols,1)*np.minimum(v*4,1)
        offset=p['clearance']*taper-p['border_inset']*(1-taper)
        finish=surface+offset[:,:,None]*forward
        base=len(opened);opened.extend(neutral.reshape(-1,3));closed.extend(finish.reshape(-1,3));part=[]
        for i in range(cols-1):
            for j in range(rows-1):
                a=base+i*rows+j;b=a+rows;pair=[[a,b,b+1],[a,b+1,a+1]]
                if sign==1:pair=[r[::-1] for r in pair]
                if 0<i<cols-2 and j>0:interior.extend([len(ff)+len(part),len(ff)+len(part)+1])
                part.extend(pair)
        ff.extend(part)
    def clip(poly,tri):
        out=[np.array(x) for x in poly]
        if F._cross(tri[1]-tri[0],tri[2]-tri[0])<0:tri=tri[::-1]
        for a,b in zip(tri,np.roll(tri,-1,axis=0)):
            old=out;out=[]
            if not old:break
            for p,q in zip(old,old[1:]+old[:1]):
                dp=F._cross(b-a,p-a);dq=F._cross(b-a,q-a)
                if dp>=0:out.append(p)
                if (dp<0)!=(dq<0):out.append(p+(q-p)*(dp/(dp-dq)))
            cleaned=[]
            for point in out:
                if not cleaned or np.linalg.norm(point-cleaned[-1])>1e-10:cleaned.append(point)
            if len(cleaned)>1 and np.linalg.norm(cleaned[0]-cleaned[-1])<=1e-10:cleaned.pop()
            out=cleaned
        return out
    opened,frames,report=F._lid_clearance_frames(e,np.asarray(opened),np.asarray(closed),np.asarray(ff),interior,(fixed_dot(source-center,basis.T))[sf],basis,clip,area,bary)
    return {0:opened,**frames}

def _compile_annulus(target,e,compiled_lid,source_normals,*,grid_frames=None,inner_grid_row=1):
    from blender_scripts.authoring import relay_face_prepare as F
    """Return source-clipped stationary-outside/moving-inside collar arrays.

    This baseline does NOT yet clear the unchanged core; clearance report must
    be consumed before recommending any candidate. Original target face IDs
    refer only to the sealed target, never current post-mouth body face order.
    """
    V=np.asarray(target['positions']);sf=np.asarray(target['indices']);UV=np.asarray(target['uv'])
    N=np.asarray(source_normals);side='bound eye'
    core=compiled_lid
    before={str(k):F.importer.array_hash(a.astype(np.float32)) for k,a in {0:core['positions'],**core['frame_positions']}.items()}
    raw=raw_grid_frames(target,e) if grid_frames is None else grid_frames
    capture={'opened':raw[0], 'frames':{k:raw[k] for k in (25,50,75,100)}}
    center=np.asarray(e['center']);basis=np.asarray([e[k] for k in ('axis','up','forward')]);forward=basis[2]
    src=fixed_dot(V-center,basis.T);tri=src[sf];normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);lo=tri[:,:,:2].min(1);hi=tri[:,:,:2].max(1)
    cols=e['functional_lids']['columns'];rows=e['functional_lids']['rows'];surfaces=[]
    inner_row=rows-1 if inner_grid_row is None else inner_grid_row
    if type(inner_row) is not int or not 1<=inner_row<rows:raise Refused('inner grid interface must be one existing nonouter row')
    for name in ('upper','lower'):
        r=e['functional_lids']['panels'][name]['surface_support']
        surfaces.append(np.asarray([fixed_dot(np.asarray(a['barycentric']),V[sf[a['target_face']]]) for a in r]).reshape(cols,rows,3))
    def loop(upper,lower):return np.r_[(upper[0]+lower[0])[None]/2,upper[1:-1],(upper[-1]+lower[-1])[None]/2,lower[-2:0:-1]]
    path3=loop(surfaces[0][:,0],surfaces[1][:,0]);path=fixed_dot(path3-center,basis.T);count=len(path)
    origin=path[:,:2].mean(0);radial=path[:,:2]-origin;radial/=np.linalg.norm(radial,axis=1)[:,None]
    outerxy=path[:,:2]+radial*.002;innerxy=path[:,:2]-radial*.0003;xy=np.r_[outerxy,innerxy]
    virtual=[];addresses=[]
    for k,initial in enumerate(xy.copy()):
        for extra in (0.,.0002,.0004,.0006,.0008,.001):
            point=initial+radial[k%count]*extra if k<count else initial
            near=np.flatnonzero(np.all(hi>=point-1e-12,axis=1)&np.all(lo<=point+1e-12,axis=1)&(normal[:,2]>1e-14));found=[]
            for si in near:
                bc=bary([point],tri[si,:,:2])[0];z=float(fixed_dot(bc,tri[si,:,2]))
                if bc.min()>=-1e-9 and abs(z-path[k%count,2])<.003:found.append((z,int(si),bc))
            need(bool(found),'missing source skin support: '+str(k))
            z,si,bc=max(found,key=lambda a:a[0])
            if k>=count or si not in e['target_face_ids']:break
        xy[k]=point;virtual.append(fixed_dot(bc,V[sf[si]]))
        addresses.append(dict(target_face=si,barycentric=bc.tolist(),is_extracted_eye=si in e['target_face_ids']))
    virtual=np.asarray(virtual);vf=[]
    for i in range(count):
        j=(i+1)%count
        for row in ([i,j,count+j],[i,count+j,count+i]):
            q=xy[row]
            if ((q[1,0]-q[0,0])*(q[2,1]-q[0,1])-(q[1,1]-q[0,1])*(q[2,0]-q[0,0]))<0:row=row[::-1]
            vf.append(row)
    vf=np.asarray(vf,int);cells=xy[vf]
    # Validate the ring itself before using it as a partition mask.
    overlap_pairs=[]
    for a in range(len(cells)):
        for b in range(a):
            if np.all(cells[a].max(0)>=cells[b].min(0)) and np.all(cells[b].max(0)>=cells[a].min(0)):
                common=area(_clip(cells[a],cells[b]))
                if common>1e-16:overlap_pairs.append([a,b,common])
    need(not overlap_pairs,'annulus source cells overlap')
    frames_virtual={0:virtual}
    for k,pose in capture['frames'].items():
        a=pose[:cols*rows].reshape(cols,rows,3);b=pose[cols*rows:].reshape(cols,rows,3)
        rim=loop(a[:,inner_row],b[:,inner_row]);frame=virtual.copy();frame[count:]=rim+forward*.00015;frames_virtual[k]=frame
    revised=[];diagonal_changes=[];unresolved_cells=[]
    for i in range(count):
        j=(i+1)%count;options=([[i,j,count+j],[i,count+j,count+i]],[[i,j,count+i],[j,count+j,count+i]])
        tested=[]
        for rows_option in options:
            rr=[]
            for row in rows_option:
                q=xy[row]
                if ((q[1,0]-q[0,0])*(q[2,1]-q[0,1])-(q[1,1]-q[0,1])*(q[2,0]-q[0,0]))<0:row=row[::-1]
                rr.append(row)
            check=assess_stored_orientation(frames_virtual,np.asarray(rr),forward)
            tested.append((check['nonpositive_triangle_samples'],min(s['minimum_forward_twice_area'] for s in check['samples']),rr))
        winner=max(range(2),key=lambda n:(-tested[n][0],tested[n][1]))
        if winner:diagonal_changes.append(i)
        if tested[winner][0]:unresolved_cells.append(i)
        revised.extend(tested[winner][2])
    vf=np.asarray(revised);cells=xy[vf];triangulation_failures=[]
    vertices=[];uv=[];nn=[];faces=[];vertex_support=[];outframes={k:[] for k in frames_virtual};provenance=[];residual=[];changed=[];partition=[];center_adjustments=[];virtual_support=[]
    near=np.flatnonzero(np.all(hi>=xy.min(0)-1e-12,axis=1)&np.all(lo<=xy.max(0)+1e-12,axis=1)&(normal[:,2]>1e-14)&(tri[:,:,2].max(1)>path[:,2].min()-.003)&(tri[:,:,2].min(1)<path[:,2].max()+.003))
    for si in near:
        original=tri[si,:,:2];remain=[original];pieces=[];source_area=area(original)
        candidates=np.flatnonzero(np.all(cells.max(1)>=original.min(0)-1e-12,axis=1)&np.all(cells.min(1)<=original.max(0)+1e-12,axis=1))
        for ci in candidates:
            next_remaining=[]
            for poly in remain:
                outside,inside=subtract_convex(poly,cells[ci])
                if area(inside)>1e-18:
                    depth=fixed_dot(bary(inside,original),tri[si,:,2])-fixed_dot(bary(inside,cells[ci]),(fixed_dot(virtual[vf[ci]]-center,basis.T))[:,2])
                    if depth.max()<-.003:next_remaining.append(poly);continue
                    if np.max(np.abs(depth))>.003:raise Refused('ambiguous source collar layer: '+str((int(si),int(ci),depth.tolist())))
                    pieces.append((int(ci),inside))
                next_remaining.extend(outside)
            remain=next_remaining
        if not pieces:continue
        covered=sum(area(poly) for _,poly in pieces)+sum(area(poly) for poly in remain)
        need(abs(covered-source_area)<max(1e-16,source_area*1e-7),'source collar partition mismatch')
        changed.append(int(si));partition.append(dict(target_face=int(si),source_projected_area=source_area,replacement_area=sum(area(poly) for _,poly in pieces),residual_area=sum(area(poly) for poly in remain),error=covered-source_area))
        for poly in remain:residual.append(dict(target_face=int(si),barycentric=bary(poly,original).tolist()))
        for ci,poly in pieces:
            bc=bary(poly,original);vc=bary(poly,cells[ci]);points=fixed_dot(bc,V[sf[si]])
            # Center fan keeps collinear boundary split points without making
            # triangles from three points on the same original source edge.
            uniform=np.ones(len(poly))/len(poly);weights=uniform
            rawframes={k:points+fixed_dot(vc,pose[vf[ci]]-virtual[vf[ci]]) for k,pose in frames_virtual.items()}
            signed=sum(fixed_dot(np.cross(points[(j+1)%len(poly)]-points[j],points.mean(0)-points[j]),forward) for j in range(len(poly)))
            def center_score(w):
                allframes={k:np.r_[a,(fixed_dot(w,a))[None]].astype(np.float32).astype(float) for k,a in rawframes.items()};score=np.inf
                for it in range(17):
                    fac=it/16;k=min(3,int(fac*4));alpha=fac*4-k
                    xyz=allframes[k*25]*(1-alpha)+allframes[(k+1)*25]*alpha
                    dots=fixed_dot(np.cross(xyz[:-1]-xyz[-1],np.roll(xyz[:-1],-1,axis=0)-xyz[-1]),forward)
                    score=min(score,float(dots.min() if signed>0 else -dots.max()))
                return score
            best=center_score(weights)
            if best<=0:
                for strength in (.1,.25,.5):
                    for vi in range(len(poly)):
                        trial=uniform*(1-strength);trial[vi]+=strength;score=center_score(trial)
                        if score>best:best=score;weights=trial
                center_adjustments.append(dict(target_face=int(si),virtual_cell=int(ci),minimum_stored_forward_twice_area=best,weights=weights.tolist()))
            bc=np.r_[bc,(fixed_dot(weights,bc))[None]];vc=np.r_[vc,(fixed_dot(weights,vc))[None]];points=fixed_dot(bc,V[sf[si]]);start=len(vertices)
            vertex_support.extend(dict(target_face=int(si),barycentric=b.tolist()) for b in bc)
            virtual_support.extend((vf[ci].copy(),b.copy()) for b in vc)
            vertices.extend(points);uv.extend(fixed_dot(bc,UV[sf[si]]));normals=fixed_dot(bc,N[sf[si]]);normals/=np.linalg.norm(normals,axis=1)[:,None];nn.extend(normals)
            pieceframes={k:points+fixed_dot(vc,pose[vf[ci]]-virtual[vf[ci]]) for k,pose in frames_virtual.items()}
            for k,pose in pieceframes.items():outframes[k].extend(pose)
            ears=[[len(poly),j,(j+1)%len(poly)] for j in range(len(poly))]
            signed=sum(fixed_dot(np.cross(points[(j+1)%len(poly)]-points[j],points[-1]-points[j]),forward) for j in range(len(poly)))
            if signed<0:ears=[q[::-1] for q in ears]
            for ear in ears:
                row=(start+np.asarray(ear)).tolist()
                faces.append(row);provenance.append(dict(target_face=int(si),virtual_cell=ci,barycentric=bc[np.asarray(row)-start].tolist(),neutral_owner='EYE' if si in e['target_face_ids'] else 'BODY'))
    faces=np.asarray(faces,int);vertices=np.asarray(vertices);uv=np.asarray(uv);nn=np.asarray(nn);outframes={k:np.asarray(a) for k,a in outframes.items()}
    need(np.array_equal(outframes[0],vertices),'neutral collar differs from source')
    need(len(faces)>0,'empty source collar')
    orientation=assess_stored_orientation(outframes,faces,forward)
    need(not unresolved_cells and orientation['nonpositive_triangle_samples']==0,'source collar stored orientation failure')
    anchors=addresses;innerxy=xy[count:]
    for r in residual:
        pts=fixed_dot(np.asarray(r['barycentric']),V[sf[r['target_face']]])
        r['owner']='BODY' if r['target_face'] not in e['target_face_ids'] or not inside_loop((fixed_dot(pts-center,basis.T))[:,:2].mean(0),innerxy) else 'EYE'
    after={str(k):F.importer.array_hash(a.astype(np.float32)) for k,a in {0:core['positions'],**core['frame_positions']}.items()}
    need(before==after,'core input mutated')
    stationary=np.flatnonzero(np.max(np.abs(np.stack([a-vertices for k,a in outframes.items() if k])),axis=(0,2))<1e-10)
    outframes=pin_stored_stationary(outframes,stationary)
    return dict(positions=vertices,uv=uv,normals=nn,faces=faces,frames=outframes,
        _virtual_positions=virtual,_virtual_support=virtual_support,_virtual_count=count,
        vertex_source=vertex_support,triangle_source=provenance,
        source_face_replacements=changed,residual_polygons=residual,
        stationary_outer_vertex_ids=stationary,anchors=addresses,
        report=dict(acceptance_gate=False,status='CORE_CLEARANCE_NOT_YET_PASSED',
            core_arrays_unchanged=before,source_partition=partition,orientation=orientation,
            unresolved_virtual_quads=unresolved_cells,interior_center_adjustments=center_adjustments,
            inner_grid_row=inner_row,bounds=dict(outer_offset=.002,outer_search_extra_max=.001,inner_offset=.0003,source_layer_distance_max=.003),
            limitations=['No renderer observation','No global self-intersection proof','Floating clipping; negligible contacts below1e-18 excluded','Source ownership changes must be integrated into both body and eye']))
def clear_core(collar,core,eye,*,clearance=.00005,max_lift=.003):
    _validate_motion(collar,core,eye)
    need(clearance==.00005 and max_lift==.003,'fixed clearance and lift bounds required')
    frames={k:np.asarray(v).copy() for k,v in collar['frames'].items()}
    faces=np.asarray(collar['faces']);center=np.asarray(eye['center']);basis=np.asarray([eye[k] for k in ('axis','up','forward')]);forward=basis[2]
    oldframes={0:core['positions'],**core['frame_positions']};cf=np.asarray(core['faces'])
    source0=frames[0].astype(np.float32)
    _,groups=np.unique(source0,axis=0,return_inverse=True);ng=int(groups.max()+1)
    fixed=np.zeros(ng,bool);fixed[groups[np.asarray(collar['stationary_outer_vertex_ids'],int)]]=True
    lifts=np.zeros((5,ng));constraints=[];samples=[];zero_free=[]
    # Geometry is never changed while collecting constraints. Forward-only lift
    # preserves the eye-local XY domain; stored quantization is checked after.
    for it in range(1,17):
        factor=it/16;k=min(3,int(factor*4));alpha=factor*4-k
        a=frames[k*25].astype(np.float32).astype(float)*(1-alpha)+frames[(k+1)*25].astype(np.float32).astype(float)*alpha
        b=oldframes[k*25].astype(np.float32).astype(float)*(1-alpha)+oldframes[(k+1)*25].astype(np.float32).astype(float)*alpha
        xyz=fixed_dot(a-center,basis.T);tris=(fixed_dot(b-center,basis.T))[cf];lo=tris[:,:,:2].min(1);hi=tris[:,:,:2].max(1)
        count=0;worst=0.
        for fi,row in enumerate(faces):
            q=xyz[row,:2]
            near=np.flatnonzero(np.all(hi>=q.min(0)-1e-12,axis=1)&np.all(lo<=q.max(0)+1e-12,axis=1))
            for j in near:
                poly=_clip(q,tris[j,:,:2])
                if area(poly)<=1e-18:continue
                bc=bary(poly,q);corez=fixed_dot(bary(poly,tris[j,:,:2]),tris[j,:,2])
                shortfall=corez+clearance-fixed_dot(bc,xyz[row,2]);gg=groups[row];free=~fixed[gg]
                constraints.append((k,alpha,fi,int(j),bc,shortfall));count+=1;worst=max(worst,float(shortfall.max()))
                for weights,required in zip(bc,shortfall):
                    if required<=0:continue
                    denom=float(weights[free].sum());coef=alpha if k==0 else 1.
                    if denom<=1e-12 or coef<=0:
                        zero_free.append(dict(factor=factor,collar_face=fi,core_face=int(j),required=float(required),free_weight=denom));continue
                    change=float(required)/(denom*coef)
                    for gid in gg[free]:
                        if k:lifts[k,gid]=max(lifts[k,gid],change)
                        lifts[k+1,gid]=max(lifts[k+1,gid],change)
        samples.append(dict(factor=factor,overlap_polygons=count,maximum_unmodified_shortfall=worst))

    maxactual=float(lifts.max());failed=bool(zero_free or maxactual>max_lift)
    proposal={0:frames[0]}
    for k in (1,2,3,4):proposal[k*25]=frames[k*25]+lifts[k,groups,None]*forward
    need(np.array_equal(proposal[0],frames[0]),'neutral clearance coordinates changed')
    for k in frames:need(np.array_equal(proposal[k][fixed[groups]],frames[k][fixed[groups]]),'stationary source boundary changed')
    orientation=assess_stored_orientation(proposal,faces,forward)
    worst=np.inf;bad=[];checked=0
    # Recalculate polygons on final stored XY; never assume ideal forward-only
    # arithmetic also preserved float32 projection exactly.
    for it in range(1,17):
        factor=it/16;k=min(3,int(factor*4));alpha=factor*4-k
        a=proposal[k*25].astype(np.float32).astype(float)*(1-alpha)+proposal[(k+1)*25].astype(np.float32).astype(float)*alpha
        b=oldframes[k*25].astype(np.float32).astype(float)*(1-alpha)+oldframes[(k+1)*25].astype(np.float32).astype(float)*alpha
        xyz=fixed_dot(a-center,basis.T);tris=(fixed_dot(b-center,basis.T))[cf];lo=tris[:,:,:2].min(1);hi=tris[:,:,:2].max(1)
        for fi,row in enumerate(faces):
            q=xyz[row,:2]
            if area(q)<=1e-20:continue
            near=np.flatnonzero(np.all(hi>=q.min(0)-1e-12,axis=1)&np.all(lo<=q.max(0)+1e-12,axis=1))
            for j in near:
                poly=_clip(q,tris[j,:,:2])
                if area(poly)<=1e-18:continue
                try:gap=fixed_dot(bary(poly,q),xyz[row,2])-fixed_dot(bary(poly,tris[j,:,:2]),tris[j,:,2])
                except np.linalg.LinAlgError:
                    bad.append(dict(factor=factor,collar_face=fi,core_face=int(j),singular=True));continue
                g=float(gap.min());worst=min(worst,g);checked+=1
                if g<clearance-2e-7 and len(bad)<20:bad.append(dict(factor=factor,collar_face=fi,core_face=int(j),minimum_gap=g))
    failed=failed or orientation['nonpositive_triangle_samples']>0 or bool(bad)
    report=dict(status='REFUSED' if failed else 'BOUNDED_SAMPLES_PASS_REQUIRES_RENDER',acceptance_gate=False,
        clearance=clearance,lift_limit=max_lift,maximum_required_lift=maxactual,
        maximum_lift_by_frame={str(k*25):float(lifts[k].max()) for k in range(1,5)},
        fixed_outer_vertices=int(fixed[groups].sum()),zero_free_constraints=zero_free[:20],zero_free_count=len(zero_free),
        orientation=orientation,samples=samples,checked_final_overlap_polygons=checked,
        minimum_final_collar_minus_core_gap=worst,clearance_failures=bad,
        limits=['17 sampled float32 poses, not continuous time','No new collar self-intersection proof','No renderer/appearance approval','No global source intersection proof'])
    if failed:raise Refused('collar clearance or stored orientation refused',report)
    return dict(frames=proposal,lifts=lifts[:,groups],report=report)

def _ear_faces(bc,stored,source_normal):
    xy=np.asarray(bc)[:,1:];active=list(range(len(xy)));out=[]
    def cross(a,b,q):
        v=xy[b]-xy[a];d=xy[q]-xy[a];return v[0]*d[...,1]-v[1]*d[...,0]
    def valid(row):
        a,b,c=row
        return float(cross(a,b,c))>0 and fixed_dot(np.cross(stored[b]-stored[a],stored[c]-stored[a]),source_normal)>0
    def ears(ids):
        options=[]
        for k,b in enumerate(ids):
            a=ids[k-1];c=ids[(k+1)%len(ids)];row=[a,b,c]
            if not valid(row):continue
            other=np.asarray([v for v in ids if v not in row],int)
            inside=(cross(a,b,other)>=-1e-15)&(cross(b,c,other)>=-1e-15)&(cross(c,a,other)>=-1e-15)
            if not np.any(inside):options.append((float(cross(a,b,c)),k,row))
        return sorted(options,reverse=True)
    def finish(ids):
        if len(ids)==3:return [ids] if valid(ids) else None
        for _,k,row in ears(ids):
            tail=finish(ids[:k]+ids[k+1:])
            if tail is not None:return [row]+tail
        return None
    while len(active)>8:
        choices=ears(active);need(bool(choices),'no positive source residual ear')
        _,k,row=choices[0];out.append(row);active.pop(k)
    tail=finish(active);need(tail is not None,'stored static residual reverses or collapses')
    return out+tail


def _residual_faces(bc,source):
    """Triangulate a coarse outline, then restore EVERY original boundary row.

    Near-collinear points are omitted from the ear predicate only, not from the
    emitted surface. Each coarse triangle gets an interior source-supported
    center fan with its complete subdivided boundary, avoiding float32 needles.
    """
    bc=np.asarray(bc);normal=np.cross(source[1]-source[0],source[2]-source[0])
    try:return bc,np.asarray(_ear_faces(bc,(fixed_dot(bc,source)).astype(np.float32).astype(float),normal),int)
    except Refused:pass
    xy=bc[:,1:];corners=list(range(len(bc)));changed=True
    while changed and len(corners)>3:
        changed=False
        for k,b in enumerate(corners):
            a=corners[k-1];c=corners[(k+1)%len(corners)];d=xy[c]-xy[a];dd=float(fixed_dot(d,d))
            if dd<=0:continue
            t=float(fixed_dot(xy[b]-xy[a],d)/dd);distance=abs(d[0]*(xy[b,1]-xy[a,1])-d[1]*(xy[b,0]-xy[a,0]))/np.sqrt(dd)
            if 0<t<1 and distance<=1e-11:corners.pop(k);changed=True;break
    normal=np.cross(source[1]-source[0],source[2]-source[0]);coarse=bc[corners]
    coarse_faces=_ear_faces(coarse,(fixed_dot(coarse,source)).astype(np.float32).astype(float),normal)
    next_corner={a:corners[(k+1)%len(corners)] for k,a in enumerate(corners)}
    vertices=bc.tolist();faces=[]
    for row in coarse_faces:
        ids=[corners[k] for k in row];boundary=[]
        for a,b in zip(ids,ids[1:]+ids[:1]):
            boundary.append(a)
            if next_corner.get(a)==b:
                v=(a+1)%len(bc)
                while v!=b:boundary.append(v);v=(v+1)%len(bc)
        center=len(vertices);candidate=bc[ids].mean(0);stored_boundary=(fixed_dot(bc[boundary],source)).astype(np.float32).astype(float)
        def score(point):
            pos=(fixed_dot(point,source)).astype(np.float32).astype(float)
            return float((fixed_dot(np.cross(stored_boundary-pos,np.roll(stored_boundary,-1,axis=0)-pos),normal)).min())
        best=score(candidate)
        if best<=0:
            for strength in (.1,.25,.5,.75,.9):
                for corner in ids:
                    alternative=bc[ids].mean(0)*(1-strength)+bc[corner]*strength;value=score(alternative)
                    if value>best:candidate=alternative;best=value
        need(best>0,'static residual has no positive bounded interior fan')
        vertices.append(candidate.tolist())
        for a,b in zip(boundary,boundary[1:]+boundary[:1]):faces.append([center,a,b])
    result=np.asarray(vertices);f=np.asarray(faces,int);stored=(fixed_dot(result,source)).astype(np.float32).astype(float);tri=stored[f]
    need(np.all(fixed_dot(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),normal)>0),'stored static residual reverses or collapses')
    need(set(range(len(bc)))<=set(f.ravel()),'residual boundary point dropped')
    return result,f


def compile_residuals(target,source_normals,records):
    """Static source pieces, preserving owner and every outside boundary point."""
    _validate_source(target,source_normals);out={};source_v=np.asarray(target['positions']);sf=np.asarray(target['indices'])
    for owner in ('BODY','EYE'):
        addresses=[];faces=[];sourcefaces=[]
        for record in records:
            need(record.get('owner') in ('BODY','EYE'),'unknown residual owner')
            if record['owner']!=owner:continue
            bc=np.asarray(record['barycentric']);need(bc.ndim==2 and bc.shape[1:]==(3,) and len(bc)>=3,'invalid residual polygon')
            local=[dict(target_face=record['target_face'],barycentric=a.tolist()) for a in bc]
            _addresses(target,local);start=len(addresses);source=source_v[sf[record['target_face']]]
            try:
                if record.get('triangulation')=='SOURCE_PARTITION_FAN':
                    # Retain the complete pre-union convex source cell when
                    # the bounded union triangulator cannot preserve it.
                    newbc=np.vstack((bc,bc.mean(0)))
                    rows=np.asarray([[len(bc),j,(j+1)%len(bc)] for j in range(len(bc))],int)
                    fanarea=sum(area(newbc[r,1:]) for r in rows)
                    need(abs(fanarea-area(bc[:,1:]))<=max(1e-13,area(bc[:,1:])*1e-8),'retained source fan changes area')
                else:
                    need('triangulation' not in record,'unknown residual triangulation')
                    newbc,rows=_residual_faces(bc,source)
            except Refused as ex:raise Refused(str(ex),record) from ex
            addresses.extend(dict(target_face=record['target_face'],barycentric=a.tolist()) for a in newbc)
            faces.extend((np.asarray(rows)+start).tolist());sourcefaces.extend([record['target_face']]*len(rows))
        fields=interpolate_fields(target,addresses,dict(positions=target['positions'],uv=target['uv'],normals=source_normals))
        normal=fields['normals'];length=np.linalg.norm(normal,axis=1);need(np.all(length>1e-12),'undefined residual normal');normal=normal/length[:,None]
        rows=np.asarray(faces,int).reshape(-1,3)
        if len(rows):
            coords=fields['positions'].astype(np.float32).astype(float);tri=coords[rows];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            source=source_v[sf[sourcefaces]];sn=np.cross(source[:,1]-source[:,0],source[:,2]-source[:,0])
            need(np.all(np.einsum('ij,ij->i',cross,sn)>0),'stored static residual reverses or collapses')
        out[owner]=dict(positions=fields['positions'],uv=fields['uv'],normals=normal,faces=rows,materials=np.zeros(len(rows),int),vertex_source=addresses,triangle_source=np.asarray(sourcefaces,int))
    return out


def coalesce_residuals(target,records):
    """Cancel only internal residual edges within one original face and owner.

    Repeated addresses are grouped ONLY by bit-identical stored source XYZ
    and UV. Their source triangle and owner must also be identical. Original
    external boundary vertices remain. Holes/branches/overused edges refuse.
    """
    groups={};out=[];reports=[]
    for row in records:
        need(row.get('owner') in ('BODY','EYE'),'unknown residual owner')
        groups.setdefault((row['target_face'],row['owner']),[]).append(row)
    for (fi,owner),polys in sorted(groups.items()):
        keys={};bc=[];loops=[];sv=np.asarray(target['positions'])[target['indices'][fi]];uv=np.asarray(target['uv'])[target['indices'][fi]]
        before_area=0.
        for row in polys:
            pts=np.asarray(row['barycentric']);_addresses(target,[dict(target_face=fi,barycentric=a.tolist()) for a in pts]);ids=[]
            before_area+=area(pts[:,1:])
            for point in pts:
                key=((fixed_dot(point,sv)).astype(np.float32).tobytes(),(fixed_dot(point,uv)).astype(np.float32).tobytes())
                if key not in keys:keys[key]=len(bc);bc.append(point)
                else:
                    prior=bc[keys[key]]
                    need(np.array_equal((fixed_dot(point,sv)).astype(np.float32),(fixed_dot(prior,sv)).astype(np.float32)) and np.array_equal((fixed_dot(point,uv)).astype(np.float32),(fixed_dot(prior,uv)).astype(np.float32)),'coalescing changes stored boundary')
                ids.append(keys[key])
            need(len(set(ids))==len(ids),'coalescing collapses a source polygon edge');loops.append(ids)
        bc=np.asarray(bc);xy=bc[:,1:];edges={};split_count=0
        for ids in loops:
            for a,b in zip(ids,ids[1:]+ids[:1]):
                d=xy[b]-xy[a];length=float(fixed_dot(d,d));need(length>0,'zero source residual edge')
                t=fixed_dot(xy-xy[a],d)/length;perp=np.abs(d[0]*(xy[:,1]-xy[a,1])-d[1]*(xy[:,0]-xy[a,0]))/np.sqrt(length)
                mid=np.flatnonzero((t>1e-11)&(t<1-1e-11)&(perp<=1e-11));chain=[a]+sorted(mid.tolist(),key=lambda k:float(t[k]))+[b]
                split_count+=len(mid)
                for x,y in zip(chain,chain[1:]):edges[(x,y)]=edges.get((x,y),0)+1
        boundary=[];internal=0;seen=set()
        for (a,b),count in edges.items():
            if (a,b) in seen:continue
            opposite=edges.get((b,a),0);seen.update(((a,b),(b,a)))
            need(count<=1 and opposite<=1,'duplicate residual domain edge')
            if count==opposite:internal+=1
            else:boundary.append((a,b))
        outgoing={};incoming={}
        for a,b in boundary:
            need(a not in outgoing and b not in incoming,'branched residual boundary: '+str((fi,owner,a,b,outgoing.get(a),incoming.get(b))));outgoing[a]=b;incoming[b]=a
        need(set(outgoing)==set(incoming),'open residual boundary')
        pending=set(outgoing);cycles=[]
        while pending:
            start=min(pending);cycle=[];v=start
            while v not in cycle:
                need(v in pending,'residual boundary joins another cycle');pending.remove(v);cycle.append(v);v=outgoing[v]
            need(v==start and len(cycle)>=3,'bad residual boundary cycle');pts=xy[cycle]
            signed=np.sum(pts[:,0]*np.roll(pts[:,1],-1)-pts[:,1]*np.roll(pts[:,0],-1))/2
            need(signed>0,'residual hole requires supported triangulation');cycles.append(cycle)
        after_area=sum(area(xy[c]) for c in cycles)
        need(abs(before_area-after_area)<=max(1e-13,before_area*1e-8),'residual coalescing changes area')
        selected=[dict(target_face=fi,owner=owner,barycentric=bc[cycle].tolist()) for cycle in cycles]
        retained_reason=None
        try:
            for candidate in selected:_residual_faces(np.asarray(candidate['barycentric']),sv)
        except Refused as ex:
            # No coalescing guard is waived. Only the triangulation proposal
            # is abandoned, restoring every original cell in this face/owner.
            # compile_residuals still checks every stored triangle orientation.
            retained_reason=str(ex)
            selected=[dict(row,triangulation='SOURCE_PARTITION_FAN') for row in polys]
        out.extend(selected)
        reports.append(dict(target_face=fi,owner=owner,status='SOURCE_PARTITION_RETAINED' if retained_reason else 'COALESCED',retained_reason=retained_reason,input_polygons=len(polys),output_polygons=len(selected),internal_edges_removed=0 if retained_reason else internal,boundary_edges=len(boundary),area_error=0. if retained_reason else after_area-before_area,tjunction_splits=split_count))
    return out,dict(original_polygons=len(records),coalesced_polygons=len(out),stored_boundary_preserved=True,source_triangle_and_owner_separated=True,point_key='EXACT_STORED_FLOAT32_SOURCE_XYZ_AND_UV',collinearity_tolerance_barycentric=1e-11,groups=reports)


def compile_transition(target,eye,core,source_normals,settings):
    """Compile one source-bound diagnostic with fixed, explicit current settings.

    Root integrates original-face replacement in body AND eye front, appends
    moving collar and static residuals, preserves old core, then rebinds the
    complete-body Blink frame hashes after all ownership/compaction changes.
    """
    need(type(settings)is dict and settings in (SETTINGS,SMOOTH_SETTINGS),'unsupported lid transition settings')
    _validate_source(target,source_normals)
    collar=_compile_annulus(target,eye,core,source_normals,inner_grid_row=1)
    if settings==SMOOTH_SETTINGS:
        from blender_scripts.authoring import relay_lid_smooth as smooth
        frames,grid_report=smooth.grid_surface(target,eye,raw_grid_frames(target,eye))
        repaired=smooth.remap_core(target,eye,core,frames)
        collar['frames'],weights,surface_report=smooth.collar_surface(target,collar,eye,frames)
        collar['frames'],clearance_report=smooth.clear_collar(collar,repaired,eye,weights)
        collar['_repaired_core']=repaired
        collar['report']['input_core_array_hashes']=collar['report'].pop('core_arrays_unchanged')
        collar['report']['baseline_collar_orientation']=collar['report']['orientation']
        collar['report']['orientation']=clearance_report['orientation']
        collar['report']['core_surface_correction']=dict(grid=grid_report,collar=surface_report,
            allowed_changes=['new tissue posed Blink frames','derived Happy contribution','new core normals'],
            neutral_unchanged=True,topology_uv_materials_unchanged=True,
            remaining_concern='Steep collar interior remains in sampled geometry; matched live review required')
        cleared=dict(report=clearance_report)
    else:
        cleared=clear_core(collar,core,eye);collar['frames']=cleared['frames']
    collar['closed_positions']=collar['frames'][100];collar['frame_positions']={k:collar['frames'][k] for k in (25,50,75,100)}
    residuals,union_report=coalesce_residuals(target,collar['residual_polygons'])
    collar['coalesced_residual_polygons']=residuals
    collar['residuals']=compile_residuals(target,source_normals,residuals)
    collar['report']['residual_coalescing']=union_report
    collar['report'].update(status='BOUNDED_DIAGNOSTIC_REQUIRES_RENDER',settings=dict(settings),clearance=cleared['report'],
        source_sha256=target.get('source_sha256'),source_material_slot=0,normal_policy='INTERPOLATE_CALLER_SOURCE_NORMALS; normalized per new vertex',
        projected_self_overlap='NOT_ZERO_CERTIFIED; prototype measured positive float32 slivers; no global3D proof')
    return collar


def pin_stored_stationary(frames,ids):
    """Remove only unstored arithmetic residue; any actual stored move refuses."""
    ids=np.asarray(ids,int);out={k:np.asarray(v).copy() for k,v in frames.items()}
    for k,v in out.items():
        need(np.array_equal(v[ids].astype(np.float32),out[0][ids].astype(np.float32)),'stored stationary coordinates differ')
        v[ids]=out[0][ids]
    return out
