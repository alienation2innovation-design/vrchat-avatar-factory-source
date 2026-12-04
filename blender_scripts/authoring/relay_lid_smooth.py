"""Pure bounded depth-field correction for newly authored Relay eyelid tissue.

No source positions, textures, UVs or application state are written here.
The caller must verify stored geometry and inspect the actual rendered output.
"""
import numpy as np
from blender_scripts.authoring.relay_lid_transition import Refused,need,fixed_dot

def boundary_weight(t):
    t=np.asarray(t,dtype=float)
    need(np.isfinite(t).all() and np.all((t>=-1e-8)&(t<=1+1e-8)),'invalid boundary coordinate')
    t=np.clip(t,0,1)
    return t*t*t*(10+t*(-15+6*t))

def _design(xy):
    x,y=np.asarray(xy).T
    return np.c_[np.ones(len(x)),x,y,x*x,x*y,y*y]

def fit_margin_field(points):
    p=np.asarray(points,float)
    need(p.ndim==2 and p.shape[1]==3 and len(p)>=12 and np.isfinite(p).all(),'invalid source margin field')
    origin=np.mean(p[:,:2],axis=0);scale=np.max(np.ptp(p[:,:2],axis=0))
    need(1e-5<scale<.3,'degenerate or unbounded margin field')
    a=_design((p[:,:2]-origin)/scale)
    # Six scalar columns, fixed reduction order; never let an interior eye-depth
    # observation enter this fit. A tiny regularizer selects a stable quadratic
    # when a single elliptic boundary leaves one curvature mode undetermined.
    gram=np.array([[sum(a[:,i]*a[:,j]) for j in range(6)] for i in range(6)])
    rhs=np.array([sum(a[:,i]*p[:,2]) for i in range(6)])
    coef=np.linalg.solve(gram+np.diag([0,0,0,1e-10,1e-10,1e-10]),rhs)
    need(np.isfinite(coef).all(),'margin field solve failed')
    return dict(origin=origin,scale=float(scale),coefficients=coef)

def field_depth(field,xy):
    return fixed_dot(_design((np.asarray(xy)-field['origin'])/field['scale']),field['coefficients'])

def global_lift(base,weights,required,max_lift=.003):
    base=np.asarray(base,float);w=np.asarray(weights,float);r=np.asarray(required,float)-base
    need(base.shape==w.shape==r.shape and np.isfinite([base,w,r]).all() and np.all(w>=0),'invalid clearance field')
    need(not np.any((r>2e-7)&(w<=1e-12)),'stationary boundary clearance conflict')
    amplitude=max(0.,float(np.max(np.divide(r,w,out=np.zeros_like(r),where=w>1e-12))))
    need(amplitude<=max_lift,'smooth clearance exceeds lift bound')
    return w*amplitude

def grid_surface(target,eye,original_frames):
    """Replace only new tissue's depth with a smooth source-margin field.

    The exact neutral grid and every XY trajectory are retained. Clearance
    raises each interior frame by a single scalar, never by isolated vertices.
    """
    from blender_scripts.authoring import relay_lid_transition as T
    p=eye['functional_lids'];cols=p['columns'];rows=p['rows'];basis=np.asarray([eye[k] for k in ('axis','up','forward')]);center=np.asarray(eye['center'])
    v=np.asarray(target['positions']);sf=np.asarray(target['indices']);source=fixed_dot(v-center,basis.T);tri=source[sf]
    controls=[];gridfaces=[];active=[]
    for part,name in enumerate(('upper','lower')):
        records=p['panels'][name]['surface_support'];surface=np.array([fixed_dot(np.asarray(a['barycentric']),v[sf[a['target_face']]]) for a in records]).reshape(cols,rows,3)
        # Outer margins only. Interior source addresses are deliberately not fit
        # controls; they can contain the recessed eye surface under the new lid.
        controls.extend(fixed_dot(surface[:,0]-center,basis.T))
        for i in range(cols-1):
            for j in range(rows-1):
                a=part*cols*rows+i*rows+j;b=a+rows;pair=[[a,b,b+1],[a,b+1,a+1]]
                if name=='upper':pair=[q[::-1] for q in pair]
                if 0<i<cols-2 and j>0:active.extend([len(gridfaces),len(gridfaces)+1])
                gridfaces.extend(pair)
    field=fit_margin_field(np.asarray(controls));faces=np.asarray(gridfaces,int)
    frames={k:fixed_dot(np.asarray(a)-center,basis.T) for k,a in original_frames.items()}
    weights=np.tile(np.r_[0.,np.ones(rows-1)],2*cols)
    for k in (25,50,75,100):
        frames[k][:,2]=frames[k][:,2]*(1-weights)+weights*field_depth(field,frames[k][:,:2])
    lo=tri[:,:,:2].min(1);hi=tri[:,:,:2].max(1);normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);amplitudes=np.zeros(5);checks=[]
    bbox0=np.min(np.concatenate(list(frames.values())),axis=0);bbox1=np.max(np.concatenate(list(frames.values())),axis=0)
    use=np.flatnonzero(np.all(hi>=bbox0[:2]-1e-12,1)&np.all(lo<=bbox1[:2]+1e-12,1)&(tri[:,:,2].max(1)>bbox0[2]-.003)&(np.abs(normal[:,2])>1e-14))
    src=tri[use];slo=lo[use];shi=hi[use]
    for it in range(1,17):
        factor=it/16;k=min(3,int(factor*4));a=factor*4-k;pose=frames[k*25]*(1-a)+frames[(k+1)*25]*a
        for fi in active:
            ids=faces[fi];q=pose[ids,:2];covered=0.
            near=np.flatnonzero(np.all(shi>=q.min(0)-1e-12,1)&np.all(slo<=q.max(0)+1e-12,1))
            for sj in near:
                poly=T._clip(q,src[sj,:,:2]);ar=T.area(poly)
                if ar<=1e-18:continue
                bc=T.bary(poly,q);z=fixed_dot(T.bary(poly,src[sj,:,:2]),src[sj,:,2]);need(np.max(z-fixed_dot(bc,pose[ids,2]))<.01,'ambiguous source clearance layer')
                required=max(0.,float(np.max(z+.0002-fixed_dot(bc,pose[ids,2]))));covered+=ar
                if k==0:amplitudes[1]=max(amplitudes[1],required/a)
                else:
                    if a<1:amplitudes[k]=max(amplitudes[k],required)
                    if a>0:amplitudes[k+1]=max(amplitudes[k+1],required)
                checks.append((it,fi,bc,z))
            need(covered>=T.area(q)-1e-16,'smooth lid lacks source coverage')
    bound=min(.003,eye['height']*.2);need(amplitudes.max()<=bound,'smooth core source clearance exceeds bound')
    result={0:np.asarray(original_frames[0]).copy()}
    for k in (1,2,3,4):
        local=frames[k*25].copy();local[:,2]+=weights*amplitudes[k]
        result[k*25]=center+fixed_dot(local,basis)
    projected={k:fixed_dot(a.astype(np.float32).astype(float)-center,basis.T) for k,a in result.items()};minimum=np.inf
    for it,fi,bc,z in checks:
        k=min(3,it//4);a=it/4-k;pose=projected[k*25]*(1-a)+projected[(k+1)*25]*a
        minimum=min(minimum,float(np.min(fixed_dot(bc,pose[faces[fi],2])-z)))
    need(minimum>=.0002-2e-7,'stored smooth core misses source clearance')
    need(T.assess_stored_orientation(result,faces,basis[2])['nonpositive_triangle_samples']==0,'smooth core grid orientation failed')
    report=dict(method='MARGIN_QUADRATIC_UNIFORM_FRAME_CLEARANCE',margin_control_count=len(controls),interior_eye_depth_controls=0,
                uniform_frame_lifts={str(k*25):float(amplitudes[k]) for k in range(1,5)},lift_limit=bound,minimum_sampled_source_clearance=float(minimum),checked_overlap_polygons=len(checks),
                neutral_exact=True,xy_trajectory_exact=True,limits=['16 finite clearance samples; not global/continuous intersection proof','Authored new tissue; requires matched live inspection'])
    return result,report

def remap_core(target,eye,core,frames):
    """Map revised grid poses through the existing exact skin-chart partition."""
    import copy
    from blender_scripts.authoring import relay_lid_transition as T
    p=eye['functional_lids'];cols=p['columns'];rows=p['rows'];v=np.asarray(target['positions']);sf=np.asarray(target['indices']);basis=np.asarray([eye[k] for k in ('axis','up','forward')]);center=np.asarray(eye['center'])
    skin=[];gf=[]
    for name in ('upper','lower'):
        base=len(skin)
        for q in p['panels'][name]['skin_uv_support']:skin.append(fixed_dot(np.asarray(q['barycentric']),v[sf[q['target_face']]]))
        for i in range(cols-1):
            for j in range(rows-1):
                a=base+i*rows+j;b=a+rows;pair=[[a,b,b+1],[a,b+1,a+1]]
                gf.extend([q[::-1] for q in pair] if name=='upper' else pair)
    skin=fixed_dot(np.asarray(skin)-center,basis.T);gf=np.asarray(gf,int);out=copy.deepcopy(core);ff=out['faces'];support=core['checks']['skin_triangle_support'];mapped={k:np.zeros_like(out['positions']) for k in (25,50,75,100)};seen=np.zeros(len(out['positions']),bool)
    need(len(support)==len(ff),'core source mapping count changed')
    for ids,q in zip(ff,support):
        points=fixed_dot(np.asarray(q['skin_barycentric']),v[sf[q['target_skin_face']]])
        grid=gf[q['grid_face']];bc=T.bary(fixed_dot(points-center,basis.T)[:,:2],skin[grid,:2])
        for k in mapped:
            a=fixed_dot(bc,frames[k][grid]);mask=seen[ids]
            need(not mask.any() or np.max(np.abs(mapped[k][ids[mask]]-a[mask]))<2e-7,'inconsistent source-chart core mapping')
            mapped[k][ids]=a
        seen[ids]=True
    need(seen.all(),'unmapped core rows')
    out['frame_positions']=mapped;out['closed_positions']=mapped[100]
    need(T.assess_stored_orientation({0:out['positions'],**mapped},ff,basis[2])['nonpositive_triangle_samples']==0,'mapped smooth core orientation failed')
    tri=mapped[100][ff];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);_,groups=np.unique(np.round(mapped[100],9),axis=0,return_inverse=True);acc=np.zeros((groups.max()+1,3))
    for k in range(3):np.add.at(acc,groups[ff[:,k]],cross)
    nn=acc[groups];need(np.all(np.linalg.norm(nn,axis=1)>1e-20),'undefined repaired core normal');out['normals']=nn/np.linalg.norm(nn,axis=1)[:,None]
    return out

def collar_surface(target,collar,eye,frames):
    """Retain XY motion and join a smooth closing field to source outer skin."""
    from blender_scripts.authoring import relay_lid_transition as T
    p=eye['functional_lids'];cols=p['columns'];rows=p['rows'];basis=np.asarray([eye[k] for k in ('axis','up','forward')]);center=np.asarray(eye['center']);fw=basis[2];count=collar['_virtual_count'];virtual=collar['_virtual_positions']
    def loop(a,b):return np.r_[(a[0]+b[0])[None]/2,a[1:-1],(a[-1]+b[-1])[None]/2,b[-2:0:-1]]
    ids=np.asarray([q[0] for q in collar['_virtual_support']]);bc=np.asarray([q[1] for q in collar['_virtual_support']]);s=np.sum(bc*(ids>=count),axis=1);w=boundary_weight(s)
    source=fixed_dot(np.asarray(target['positions'])-center,basis.T)[np.asarray(target['indices'])];lo=source[:,:,:2].min(1);hi=source[:,:,:2].max(1);cross=np.cross(source[:,1]-source[:,0],source[:,2]-source[:,0]);orig=fixed_dot(collar['positions']-center,basis.T)
    nearall=np.flatnonzero(np.all(hi>=orig[:,:2].min(0)-.005,1)&np.all(lo<=orig[:,:2].max(0)+.005,1)&(cross[:,2]>1e-14));tri=source[nearall];lo=lo[nearall];hi=hi[nearall]
    result={0:collar['positions'].copy()};interior=np.tile(np.arange(rows)>0,2*cols)
    for k in (25,50,75,100):
        a,b=frames[k][:cols*rows].reshape(cols,rows,3),frames[k][cols*rows:].reshape(cols,rows,3)
        pose=virtual.copy();pose[count:]=loop(a[:,1],b[:,1])+fw*.00015
        disp=np.sum(bc[:,:,None]*(pose[ids]-virtual[ids]),axis=1)
        base=collar['frames'][k];local=fixed_dot(base-center,basis.T)
        depth=[]
        for point,initial in zip(local,orig):
            near=np.flatnonzero(np.all(hi>=point[:2]-1e-12,1)&np.all(lo<=point[:2]+1e-12,1));found=[]
            for si in near:
                b=T.bary([point[:2]],tri[si,:,:2])[0]
                if b.min()>=-1e-9:
                    z=float(fixed_dot(b,tri[si,:,2]))
                    if abs(z-initial[2])<.005:found.append(z)
            need(bool(found),'smooth collar source-depth support absent');depth.append(max(found))
        field=fit_margin_field(fixed_dot(frames[k][interior]-center,basis.T))
        local[:,2]=(1-w)*np.asarray(depth)+w*(field_depth(field,local[:,:2])+.00015)
        oldz=fixed_dot(base-center,basis.T)[:,2];result[k]=base+(local[:,2]-oldz)[:,None]*fw
    result=T.pin_stored_stationary(result,collar['stationary_outer_vertex_ids'])
    result,protected,plane_report=boundary_planes(collar,result,fw);w[protected]=0
    result,storage_edits=oriented_storage(result,collar['faces'],fw,collar['stationary_outer_vertex_ids'])
    orientation=T.assess_stored_orientation(result,collar['faces'],fw)

    if orientation['nonpositive_triangle_samples']:raise Refused('smooth collar orientation failure',orientation)
    return result,w,dict(orientation=orientation,source_tangent_planes=plane_report,
        stored_rounding_adjustments=storage_edits,depth_support_distance_limit=.005,
        source_plane_bound=.003,neutral_exact=True,
        limits=['Outer adjacent triangle planes constrained; interior collar slope still needs live review'])

def clear_collar(collar,core,eye,weights):
    """One bounded smooth scalar per frame; no isolated-vertex repair spikes."""
    from blender_scripts.authoring import relay_lid_transition as T
    T._validate_motion(collar,core,eye)
    frames={k:np.asarray(v).copy() for k,v in collar['frames'].items()};faces=np.asarray(collar['faces']);center=np.asarray(eye['center']);basis=np.asarray([eye[k] for k in ('axis','up','forward')]);fw=basis[2];cf=np.asarray(core['faces']);old={0:core['positions'],**core['frame_positions']};amplitudes=np.zeros(5);checks=[]
    for it in range(1,17):
        k=min(3,it//4);alpha=it/4-k;a=frames[k*25].astype(np.float32).astype(float)*(1-alpha)+frames[(k+1)*25].astype(np.float32).astype(float)*alpha;b=old[k*25].astype(np.float32).astype(float)*(1-alpha)+old[(k+1)*25].astype(np.float32).astype(float)*alpha
        xyz=fixed_dot(a-center,basis.T);tris=fixed_dot(b-center,basis.T)[cf];lo=tris[:,:,:2].min(1);hi=tris[:,:,:2].max(1)
        for fi,row in enumerate(faces):
            q=xyz[row,:2];near=np.flatnonzero(np.all(hi>=q.min(0)-1e-12,1)&np.all(lo<=q.max(0)+1e-12,1))
            for j in near:
                poly=T._clip(q,tris[j,:,:2])
                if T.area(poly)<=1e-18:continue
                bc=T.bary(poly,q);z=fixed_dot(T.bary(poly,tris[j,:,:2]),tris[j,:,2]);short=z+.00005-fixed_dot(bc,xyz[row,2]);w=fixed_dot(bc,weights[row]);need(not np.any((short>2e-7)&(w<1e-12)),'smooth collar stationary overlap')
                lift=max(0.,float(np.max(np.divide(short,w,out=np.zeros_like(short),where=w>1e-12))))
                if k==0:amplitudes[1]=max(amplitudes[1],lift/alpha)
                else:
                    if alpha<1:amplitudes[k]=max(amplitudes[k],lift)
                    if alpha>0:amplitudes[k+1]=max(amplitudes[k+1],lift)
                checks.append((it,fi,bc,z))
    need(amplitudes.max()<=.003,'smooth collar clearance exceeds bounded lift: '+str(amplitudes.tolist()))
    for k in (1,2,3,4):frames[k*25]+=weights[:,None]*amplitudes[k]*fw
    frames=T.pin_stored_stationary(frames,collar['stationary_outer_vertex_ids']);orientation=T.assess_stored_orientation(frames,faces,fw);need(orientation['nonpositive_triangle_samples']==0,'smooth collar stored orientation failed')
    minimum=np.inf
    for it,fi,bc,z in checks:
        k=min(3,it//4);alpha=it/4-k;pose=frames[k*25].astype(np.float32).astype(float)*(1-alpha)+frames[(k+1)*25].astype(np.float32).astype(float)*alpha
        depth=fixed_dot(fixed_dot(pose[faces[fi]]-center,basis.T)[:,2],bc.T);minimum=min(minimum,float(np.min(depth-z)))
    need(minimum>=.00005-2e-7,'smooth collar stored clearance failed')
    tangent=measure_tangent(collar,frames)
    return frames,dict(method='SINGLE_QUINTIC_WEIGHTED_FRAME_LIFT',maximum_frame_amplitude=float(amplitudes.max()),frame_amplitudes=amplitudes[1:].tolist(),minimum_sampled_collar_minus_core_gap=minimum,checked_polygons=len(checks),orientation=orientation,final_source_boundary_tangent=tangent,acceptance_gate=False,limits=['Finite17 stored poses; no continuous/global self-intersection proof'])

def measure_tangent(collar,frames):
    """Check the final stored boundary triangles, including all later repairs."""
    v=np.asarray(collar['positions']);faces=np.asarray(collar['faces']);fixed=set(map(int,collar['stationary_outer_vertex_ids']));ids=[]
    for fi,row in enumerate(faces):
        edge=[int(i) for i in row if int(i) in fixed]
        if len(edge)>=2 and max(np.linalg.norm(v[a]-v[b]) for a in edge for b in edge)>=.0001:ids.append(fi)
    if not ids:return dict(checked_boundary_triangles=0,status='NO_DECLARED_BOUNDARY_EDGES',maximum_angle_change_degrees=0.)
    f=faces[ids]
    def normals(a):
        t=a[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);length=np.linalg.norm(n,axis=1)
        need(np.all(length>1e-20),'undefined boundary tangent');return n/length[:,None]
    reference=normals(frames[0].astype(np.float32).astype(float));maximum=0.;samples=[]
    for it in range(17):
        k=min(3,it//4);a=it/4-k;pose=frames[k*25].astype(np.float32).astype(float)*(1-a)+frames[(k+1)*25].astype(np.float32).astype(float)*a
        angle=np.degrees(np.arccos(np.clip(np.sum(reference*normals(pose),axis=1),-1,1)));value=float(angle.max());maximum=max(maximum,value);samples.append(dict(factor=it/16,maximum_angle_change_degrees=value))
    need(maximum<=5.,'stored source boundary tangent regression')
    return dict(checked_boundary_triangles=len(ids),minimum_edge_length=.0001,angle_increase_limit_degrees=5.,maximum_angle_change_degrees=maximum,samples=samples,limits=['Finite17 poses and declared outer edges >=0.1mm; not interior smoothness or global geometry proof'])

def boundary_planes(collar,frames,forward):
    """Project boundary-adjacent new tissue to the exact adjoining source plane.

    The source boundary itself stays fixed. Only newly authored posed tissue is
    constrained; this is an explicit finite mesh tangent condition, not a claim
    that a smooth scalar function alone survives coarse triangulation.
    """
    from blender_scripts.authoring import relay_lid_transition as T
    v=collar['positions'];f=collar['faces'];_,groups=np.unique(np.round(v,9),axis=0,return_inverse=True);fixed=set(groups[collar['stationary_outer_vertex_ids']]);constraints={};edges=0
    for row in f:
        if sum(groups[row[j]] in fixed for j in range(3))<2:continue
        a,b,c=v[row];n=np.cross(b-a,c-a);length=np.linalg.norm(n)
        if length<=1e-20:continue
        n=n/length;offset=float(fixed_dot(n,a));edges+=1
        for gid in groups[row]:
            if gid not in fixed:constraints.setdefault(int(gid),[]).append((n,offset))
    result={k:a.copy() for k,a in frames.items()};maximum=0.
    for k in (25,50,75,100):
        for gid,rows in constraints.items():
            ids=np.flatnonzero(groups==gid);a=result[k][ids[0]];ns=np.asarray([q[0] for q in rows]);b=np.asarray([q[1] for q in rows]);den=fixed_dot(ns,np.asarray(forward));need(np.min(np.abs(den))>1e-8,'source tangent plane perpendicular');zs=(b-fixed_dot(ns,a))/den;correction=np.asarray(forward)*float(np.mean(zs));point=a+correction
            need(np.max(np.abs(fixed_dot(ns,point)-b))<2e-7,'incompatible source boundary planes')
            maximum=max(maximum,float(np.linalg.norm(correction)));result[k][ids]=point
    need(maximum<.003,'source tangent correction exceeds bound')
    result=T.pin_stored_stationary(result,collar['stationary_outer_vertex_ids'])
    return result,np.isin(groups,list(constraints)),dict(source_boundary_triangles=edges,constrained_groups=len(constraints),maximum_tangent_projection=maximum)

def oriented_storage(frames,faces,forward,stationary):
    """Select adjacent float32 storage points for near-collinear new tissue only.

    Does not discard/reverse faces or tolerate a nonpositive area. Any actual
    fold, neutral defect, stationary edit, or unresolved finite check refuses.
    """
    from blender_scripts.authoring import relay_lid_transition as T
    out={k:a.copy() for k,a in frames.items()};fixed=set(map(int,stationary));edits=[]
    for attempt in range(8):
        report=T.assess_stored_orientation(out,faces,forward)
        if report['nonpositive_triangle_samples']==0:return out,edits
        bad=next(q for q in report['samples'] if q['nonpositive']);need(bad['factor']>0 and bad['minimum_forward_twice_area']>-1e-11,'materially folded stored lid')
        fac=bad['factor']*4;k=min(3,int(fac));alpha=fac-k;keys=[k*25] if alpha==0 else [k*25,(k+1)*25];keys=[q for q in keys if q>0];row=faces[bad['example_face_ids'][0]];best=None
        for key in keys:
            for vid in row:
                if int(vid) in fixed:continue
                equivalents=np.flatnonzero(np.all(out[key].astype(np.float32)==out[key][vid].astype(np.float32),axis=1))
                if any(int(q) in fixed for q in equivalents):continue
                for axis in np.argsort(-np.abs(forward)):
                    old=out[key][vid,axis];stored=np.float32(old)
                    for sign in (-np.inf,np.inf):
                        value=float(np.nextafter(stored,np.float32(sign)));need(abs(value-old)<1e-7,'unbounded storage displacement')
                        proposal={q:a.copy() for q,a in out.items()};proposal[key][equivalents,axis]=value;trial=T.assess_stored_orientation(proposal,faces,forward);score=(trial['nonpositive_triangle_samples'],-min(a['minimum_forward_twice_area'] for a in trial['samples']))
                        if score<(report['nonpositive_triangle_samples'],np.inf) and (best is None or score<best[0]):best=(score,proposal,dict(frame=key,vertex_ids=equivalents.tolist(),axis=int(axis),displacement=value-old))
        need(best is not None and best[0][0]<report['nonpositive_triangle_samples'],'stored orientation cannot be restored within one ULP')
        out=best[1];edits.append(best[2])
    raise Refused('stored orientation repair bound exhausted')
