"""Source-only diagnostic face contour proposals. Does not write geometry."""
from inspect_local import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from collections import defaultdict

def unit(v): return v/np.linalg.norm(v,axis=-1,keepdims=True)
def fit_sphere(q):
    mean=q.mean(0); x=q-mean
    a=np.c_[2*x,np.ones(len(x))]; b=np.sum(x*x,axis=1)
    coeff,_,_,s=np.linalg.lstsq(a,b,rcond=None); center=coeff[:3]+mean
    radius=np.sqrt(max(0,coeff[3]+coeff[:3]@coeff[:3]))
    fit=least_squares(lambda t:np.linalg.norm(q-t[:3],axis=1)-t[3],np.r_[center,radius],max_nfev=1000)
    center=fit.x[:3]; radius=fit.x[3]; err=np.linalg.norm(q-center,axis=1)-radius
    shape=np.linalg.svd(x,compute_uv=False)
    return {'center_raw_xyz':center.tolist(),'radius_source_units':float(radius),
            'rms_residual_source_units':float(np.sqrt(np.mean(err**2))),
            'max_absolute_residual_source_units':float(abs(err).max()),
            'p95_absolute_residual_source_units':float(np.percentile(abs(err),95)),
            'point_cloud_singular_values':shape.tolist(),'algebraic_condition':float(s.max()/s.min()),
            'solver_success':bool(fit.success),'surface_samples':len(q)}

def main():
    p,uv,n,f,image,m,points=load(); p=p.astype(float)
    xyz,first,inv=np.unique(p,axis=0,return_index=True,return_inverse=True)
    gf=inv[f]; facepos=p[f].mean(1); rgb=sample(image,uv); frgb=sample(image,uv[f].mean(1))
    copies=defaultdict(list)
    for i,g in enumerate(inv):copies[int(g)].append(i)
    edges=np.unique(np.sort(np.concatenate((gf[:,[0,1]],gf[:,[1,2]],gf[:,[2,0]])),axis=1),axis=0)
    gpcolors=np.zeros((len(xyz),3));np.add.at(gpcolors,inv,rgb);gpcolors/=np.bincount(inv)[:,None]
    attribution={r['label']:r for r in m['surface_attribution']}
    def anchor(label):
        r=attribution[label]; ids=f[r['closest_triangle_id']]
        i=int(ids[np.linalg.norm(p[ids]-points[label],axis=1).argmin()]);g=int(inv[i])
        return {'label':label,'picked_xyz':points[label].tolist(),'triangle_id':r['closest_triangle_id'],
                'geometric_vertex_id':g,'render_vertex_ids':copies[g],
                'snapped_xyz':xyz[g].tolist(),'snap_error':float(np.linalg.norm(xyz[g]-points[label]))}
    def vertex_record(g):
        ids=copies[int(g)]
        return {'geometric_vertex_id':int(g),'render_vertex_ids':ids,'raw_xyz':xyz[g].tolist(),
                'render_uvs':uv[ids].tolist(),'base_color_srgb':rgb[ids].tolist()}
    def patch(ids):
        ee=np.sort(np.concatenate((gf[ids][:,[0,1]],gf[ids][:,[1,2]],gf[ids][:,[2,0]])),axis=1)
        unique,counts=np.unique(ee,axis=0,return_counts=True);boundary=unique[counts==1]
        adj=defaultdict(list)
        for a,b in boundary:adj[int(a)].append(int(b));adj[int(b)].append(int(a))
        bad={str(k):len(v) for k,v in adj.items() if len(v)!=2};loops=[]
        if not bad:
            remaining=set(adj)
            while remaining:
                start=min(remaining); loop=[start];prev=None; cur=start
                while True:
                    nxt=next(v for v in adj[cur] if v!=prev)
                    if nxt==start:break
                    if nxt in loop:raise ValueError('non simple graph loop')
                    loop.append(nxt);prev,cur=cur,nxt
                remaining-=set(loop);loops.append(loop)
        return loops,bad,boundary
    def face_component(ids,seed):
        emap=defaultdict(list)
        for loc,row in enumerate(gf[ids]):
            for a,b in ((row[0],row[1]),(row[1],row[2]),(row[2],row[0])):emap[tuple(sorted((a,b)))].append(loc)
        pairs=[]
        for rows in emap.values():
            for a in rows:
                for b in rows:
                    if a!=b:pairs.append((a,b))
        if pairs:
            rows,cols=np.array(pairs).T;graph=csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(ids),len(ids)))
        else:graph=csr_matrix((len(ids),len(ids)))
        _,labels=connected_components(graph,directed=False)
        near=int(np.argmin(np.linalg.norm(facepos[ids]-seed,axis=1)))
        return ids[labels==labels[near]]
    result={'schema':'relay-face-contour-proposals/1','status':'DIAGNOSTIC_NOT_AUTHORING_AUTHORITY','acceptance_gate':False,
            'source':{'path':str(SOURCE.relative_to(ROOT)),'sha256':sha(SOURCE),'node':0,'mesh':0,'primitive':0,'material':0,
                      'position_accessor':0,'uv_accessor':1,'normal_accessor':2,'indices_accessor':3},
            'measurement_sha256':sha(MEASURE),'coordinate_units':'Original glTF source units; no physical calibration',
            'equivalence':'Exact numerical POSITION equality, no distance welding; every render ID and UV is retained',
            'eyes':{},'mouth':{}}
    for side in ('right','left'):
        names=[side+'_eye_inner_corner_surface',side+'_upper_lid_midpoint_surface',side+'_eye_outer_corner_surface',side+'_lower_lid_midpoint_surface']
        anchors=[anchor(k) for k in names]; aq=np.array([points[k] for k in names]); center=aq.mean(0)
        lower=aq.min(0);upper=aq.max(0);span=upper-lower
        # Diagnostic search margin only. It does not define a cut or authoring radius.
        lo=lower-span*.25;hi=upper+span*.25
        region=np.flatnonzero(((facepos>lo)&(facepos<hi)).all(1))
        # Cool/neutral sclera/iris/eyelash versus warm skin, from the embedded base-color image.
        select=region[(frgb[region,2]>.80*frgb[region,0])&(frgb[region,1]>.80*frgb[region,0])]
        ids=face_component(select,points[side+'_visible_iris_center_surface'])
        loops,bad,boundary=patch(ids)
        verts=np.unique(gf[ids]);fit=fit_sphere(xyz[verts])
        radial=unit(xyz[verts]-np.array(fit['center_raw_xyz']));nn=unit(n[first[verts]])
        dots=np.sum(radial*nn,axis=1)
        fit['outward_radial_vs_source_normal_dot_median']=float(np.median(dots))
        fit['outward_radial_vs_source_normal_dot_min']=float(dots.min())
        fits={}
        for axis in (0,1):
            median=np.median(xyz[verts,axis])
            for name,mask in [('low',xyz[verts,axis]<=median),('high',xyz[verts,axis]>=median)]:
                fits[f'axis{axis}_{name}']=fit_sphere(xyz[verts[mask]])
        centers=np.array([v['center_raw_xyz'] for v in fits.values()]);radii=[v['radius_source_units'] for v in fits.values()]
        fit['half_patch_center_displacement_from_all_max']=float(np.linalg.norm(centers-fit['center_raw_xyz'],axis=1).max())
        fit['half_patch_radius_range']=[min(radii),max(radii)]
        blue=ids[(frgb[ids,2]>frgb[ids,0]+.10)&(frgb[ids,1]>frgb[ids,0]+.06)]
        blue=face_component(blue,points[side+'_visible_iris_center_surface'])
        blueverts=np.unique(gf[blue]);bluefit=fit_sphere(xyz[blueverts])
        radial=unit(xyz[blueverts]-bluefit['center_raw_xyz'])
        bluefit['outward_radial_vs_source_normal_dot_median']=float(np.median(np.sum(radial*unit(n[first[blueverts]]),axis=1)))
        bluesub=[]
        for axis in (0,1):
            med=np.median(xyz[blueverts,axis])
            for take in (xyz[blueverts,axis]<=med,xyz[blueverts,axis]>=med):bluesub.append(fit_sphere(xyz[blueverts[take]]))
        bluefit['half_patch_radius_range']=[min(r['radius_source_units'] for r in bluesub),max(r['radius_source_units'] for r in bluesub)]
        bluefit['half_patch_center_displacement_from_all_max']=float(max(np.linalg.norm(np.array(r['center_raw_xyz'])-bluefit['center_raw_xyz']) for r in bluesub))
        # Anchor constrained graph path: shortest surface edges biased toward source color boundary.
        local=np.flatnonzero(((xyz>lo)&(xyz<hi)).all(1));allowed=np.zeros(len(xyz),bool);allowed[local]=True
        ee=edges[allowed[edges].all(1)]; mids=xyz[ee].mean(1); lengths=np.linalg.norm(xyz[ee[:,1]]-xyz[ee[:,0]],axis=1)
        btree=cKDTree(xyz[np.unique(boundary)]);bd=btree.query(mids)[0]
        ordered=[];paths=[]
        for ia in range(4):
            aa=anchors[ia]['geometric_vertex_id'];bb=anchors[(ia+1)%4]['geometric_vertex_id']
            a=xyz[aa];b=xyz[bb];v=b-a;t=np.clip(((mids-a)@v)/(v@v),0,1);off=np.linalg.norm(mids-(a+t[:,None]*v),axis=1)
            width=np.linalg.norm(v)*.3
            weights=lengths*(1+2*(off/width)**2+2*(bd/width)**2)
            graph=csr_matrix((np.r_[weights,weights],(np.r_[ee[:,0],ee[:,1]],np.r_[ee[:,1],ee[:,0]])),shape=(len(xyz),len(xyz)))
            dist,pred=dijkstra(graph,directed=False,indices=aa,return_predecessors=True)
            assert np.isfinite(dist[bb]);seq=[bb]
            while seq[-1]!=aa:seq.append(int(pred[seq[-1]]))
            seq.reverse();ordered.extend(seq[:-1]);paths.append(seq)
        repeated=len(ordered)-len(set(ordered))
        result['eyes'][side]={'anchors':anchors,'patch_face_ids':ids.tolist(),'patch_face_count':len(ids),
            'patch_geometric_vertices':len(verts),'color_threshold':{'blue_over_red_min':.8,'green_over_red_min':.8},
            'patch_boundary_bad_degree':bad,'patch_boundary_loops':[[vertex_record(g) for g in loop] for loop in loops],
            'anchor_contour':[vertex_record(g) for g in ordered],'anchor_contour_repeated_vertex_count':repeated,
            'sphere_fit':fit,'half_patch_fits':fits,
            'blue_iris_subset_face_ids':blue.tolist(),'blue_iris_subset_fit':bluefit,
            'provisional_pivot_status':'NOT_IDENTIFIED: diagnostic sphere fit only; evaluate curvature/normal consistency and subset stability',
            'search_bounds_raw_xyz':[lo.tolist(),hi.tolist()]}
    # Bounded mouth seam through picked corner/closed-line anchors. No inferred aperture.
    labels=['mouth_right_corner_surface','closed_mouth_line_midpoint_surface','mouth_left_corner_surface']
    anchors=[anchor(k) for k in labels]; aq=np.array([points[k] for k in labels]);
    upperp=points['upper_lip_midline_surface'];lowerp=points['lower_lip_midline_surface']
    lo=np.minimum(aq.min(0),lowerp)-[.002,.001,.004];hi=np.maximum(aq.max(0),upperp)+[.002,.001,.004]
    allowed=((xyz>=lo)&(xyz<=hi)).all(1);ee=edges[allowed[edges].all(1)];mid=xyz[ee].mean(1);length=np.linalg.norm(xyz[ee[:,1]]-xyz[ee[:,0]],axis=1)
    # Prefer a dark crease relative to other local warm skin, but keep the measured line corridor.
    lum=gpcolors@np.array([.2126,.7152,.0722]);el=lum[ee].mean(1);q10,q90=np.percentile(el,[10,90]);shade=np.clip((el-q10)/(q90-q10),0,1)
    ordered=[]
    for ia in range(2):
        aa=anchors[ia]['geometric_vertex_id'];bb=anchors[ia+1]['geometric_vertex_id'];a=xyz[aa];b=xyz[bb];v=b-a
        t=np.clip(((mid-a)@v)/(v@v),0,1);off=np.linalg.norm(mid-(a+t[:,None]*v),axis=1)
        width=np.linalg.norm(upperp-lowerp)*.25
        weights=length*(1+4*shade**2+3*(off/width)**2)
        graph=csr_matrix((np.r_[weights,weights],(np.r_[ee[:,0],ee[:,1]],np.r_[ee[:,1],ee[:,0]])),shape=(len(xyz),len(xyz)))
        distance,pred=dijkstra(graph,directed=False,indices=aa,return_predecessors=True);assert np.isfinite(distance[bb]);seq=[bb]
        while seq[-1]!=aa:seq.append(int(pred[seq[-1]]))
        seq.reverse();ordered.extend(seq if ia==1 else seq[:-1])
    upperseed=anchor('upper_lip_midline_surface');lowerseed=anchor('lower_lip_midline_surface')
    result['mouth']={'anchors':anchors,'upper_seed':upperseed,'lower_seed':lowerseed,
                     'ordered_seam':[vertex_record(g) for g in ordered],'repeated_vertex_count':len(ordered)-len(set(ordered)),
                     'search_bounds_raw_xyz':[lo.tolist(),hi.tolist()],
                     'method':'Two source-edge shortest paths through observed closed-line centre; dark crease preference within anchor corridor. No cut or gap.',
                     'separation_status':'Seeds are distinct, no closed-boundary surface partition or jaw hinge established'}
    result['source_postflight_sha256']=sha(SOURCE);assert result['source_postflight_sha256']==SHA
    (OUT/'contours.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    # Source geometry projection with diagnostic overlay. Not an image edit or model render.
    canvas=Image.new('RGB',(1600,1350),'#ced1d6');draw=ImageDraw.Draw(canvas)
    def pixel(q):return (int((q[0]+.075)*10200)+25,int((.816-q[1])*10200)+45)
    region=np.flatnonzero((abs(p[:,0])<.075)&(p[:,1]>.692)&(p[:,1]<.815)&(p[:,2]>.019))
    for i in region[np.argsort(p[region,2])]:
        x,y=pixel(p[i]);draw.ellipse((x-2,y-2,x+2,y+2),fill=tuple((rgb[i]*255).astype(int)))
    for side,item in result['eyes'].items():
        for loop in item['patch_boundary_loops']:
            q=[pixel(row['raw_xyz']) for row in loop];draw.line(q+[q[0]],fill='cyan',width=3)
        q=[pixel(row['raw_xyz']) for row in item['anchor_contour']];draw.line(q+[q[0]],fill='#ff8800',width=3)
        for a in item['anchors']:
            x,y=pixel(a['picked_xyz']);draw.ellipse((x-4,y-4,x+4,y+4),fill='red')
    draw.line([pixel(row['raw_xyz']) for row in result['mouth']['ordered_seam']],fill='#00ff55',width=4)
    guide_path=OUT/'mouth-surface-guide.json'
    if guide_path.exists():
        guide=json.loads(guide_path.read_text());assert guide['source_sha256']==SHA
        for section in guide['paths']:
            draw.line([pixel(row['raw_xyz']) for row in section['ordered_points']],fill='#dd00bb',width=4)
    for a in anchors+[upperseed,lowerseed]:
        x,y=pixel(a['picked_xyz']);draw.ellipse((x-4,y-4,x+4,y+4),fill='red');draw.text((x+6,y),a['label'].replace('_surface',''),fill='red')
    draw.text((15,10),'DIAGNOSTIC original mesh XY / cyan color boundary / orange anchored edge path / green mouth edge path / purple exact-pick guide / red root picks',fill='black')
    canvas.save(OUT/'contours-front.png')
    print(json.dumps({s:{k:v for k,v in r.items() if k in ['patch_face_count','patch_geometric_vertices','patch_boundary_bad_degree','anchor_contour_repeated_vertex_count','sphere_fit']} for s,r in result['eyes'].items()},indent=2))
    print('mouth seam vertices',len(ordered),'contours SHA',sha(OUT/'contours.json'))

if __name__=='__main__':main()
