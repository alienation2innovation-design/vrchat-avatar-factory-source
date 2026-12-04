"""Exact source-triangle piecewise planar mouth guide; diagnostic only."""
from inspect_local import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from collections import defaultdict

def bary(q,tri):
    a,b,c=tri; v=b-a;w=c-a;z=q-a;cross=np.cross(v,w);denom=cross@cross
    b1=np.cross(z,w)@cross/denom;b2=np.cross(v,z)@cross/denom
    return np.array([1-b1-b2,b1,b2])

def main():
    p,uv,n,f,image,m,points=load();p=p.astype(float)
    xyz,inv=np.unique(p,axis=0,return_inverse=True);gf=inv[f]
    rows={r['label']:r for r in m['surface_attribution']}
    labels=['mouth_right_corner_surface','closed_mouth_line_midpoint_surface','mouth_left_corner_surface']
    q=np.array([points[k] for k in labels]);up=points['upper_lip_midline_surface'];down=points['lower_lip_midline_surface']
    lo=np.minimum(q.min(0),down)-[.004,.004,.005];hi=np.maximum(q.max(0),up)+[.004,.004,.007]
    tris=p[f];roi=np.flatnonzero(((tris.max(1)>=lo)&(tris.min(1)<=hi)).all(1))
    paths=[]
    for part in range(2):
        a=q[part];b=q[part+1];direction=b-a;normal=np.array([direction[1],-direction[0],0.]);normal/=np.linalg.norm(normal)
        sd=(xyz-a)@normal;keys={};vertices=[];edges=[];pairface={};sections={}
        def node(key,pt,source):
            if key not in keys:keys[key]=len(vertices);vertices.append({'key':key,'point':pt,'source':source})
            return keys[key]
        def edge(v0,v1,fid):
            if v0==v1:return
            pair=tuple(sorted((v0,v1)));edges.append(pair);pairface[pair]=int(fid)
        for fid in roi:
            row=gf[fid];dist=sd[row]
            if dist.min()>0 or dist.max()<0:continue
            hit=[]
            for ia,ib in ((0,1),(1,2),(2,0)):
                ga,gb=sorted((int(row[ia]),int(row[ib])))
                if sd[ga]==0:hit.append(node(('v',ga),xyz[ga],{'geometric_vertex_id':ga}))
                if sd[gb]==0:hit.append(node(('v',gb),xyz[gb],{'geometric_vertex_id':gb}))
                if sd[ga]*sd[gb]<0:
                    t=float(sd[ga]/(sd[ga]-sd[gb]));pt=xyz[ga]+t*(xyz[gb]-xyz[ga])
                    hit.append(node(('e',ga,gb),pt,{'geometric_edge_vertex_ids':[ga,gb],'edge_parameter':t}))
            hit=list(dict.fromkeys(hit))
            if len(hit)==2:sections[int(fid)]=hit;edge(*hit,fid)
            elif len(hit)>2:raise ValueError('Guide coincides with a source face; unsupported ambiguous intersection')
        endpoints=[]
        for label,pt in ((labels[part],a),(labels[part+1],b)):
            fid=rows[label]['closest_triangle_id'];assert fid in sections,(label,fid)
            special=node(('picked',label),pt,{'root_label':label,'source_triangle_id':fid})
            for other in sections[fid]:edge(special,other,fid)
            endpoints.append(special)
        ee=np.array(sorted(set(edges)));v=np.array([x['point'] for x in vertices]);length=np.linalg.norm(v[ee[:,1]]-v[ee[:,0]],axis=1)
        graph=csr_matrix((np.r_[length,length],(np.r_[ee[:,0],ee[:,1]],np.r_[ee[:,1],ee[:,0]])),shape=(len(v),len(v)))
        dist,pred=dijkstra(graph,indices=endpoints[0],directed=False,return_predecessors=True);assert np.isfinite(dist[endpoints[1]])
        seq=[endpoints[1]]
        while seq[-1]!=endpoints[0]:seq.append(int(pred[seq[-1]]))
        seq.reverse();segments=[];maxerror=0
        for v0,v1 in zip(seq[:-1],seq[1:]):
            fid=pairface[tuple(sorted((v0,v1)))];tri=p[f[fid]];barys=np.array([bary(v[v0],tri),bary(v[v1],tri)])
            assert barys.min()>-1e-10 and barys.max()<1+1e-10
            error=float(np.max(np.linalg.norm(barys@tri-v[[v0,v1]],axis=1)));assert error<1e-10;maxerror=max(maxerror,error)
            segments.append({'source_triangle_id':fid,'source_render_vertex_ids':f[fid].tolist(),
                             'endpoint_barycentrics':barys.tolist(),'endpoint_raw_xyz':v[[v0,v1]].tolist(),
                             'endpoint_uv':(barys@uv[f[fid]]).tolist(),'length_source_units':float(np.linalg.norm(v[v1]-v[v0]))})
        paths.append({'from_label':labels[part],'to_label':labels[part+1],'plane_normal_raw_xyz':normal.tolist(),
                      'plane_point_raw_xyz':a.tolist(),'total_length_source_units':float(dist[endpoints[1]]),
                      'max_source_triangle_reconstruction_error':maxerror,'segments':segments,
                      'ordered_points':[{'raw_xyz':v[i].tolist(),'provenance':vertices[i]['source']} for i in seq]})
    # Bounded spatial side classification for later scoped authoring; it is not anatomy approval.
    region_faces=[];mixed=[];upper=[];lower=[]
    for fid in roi:
        tri=tris[fid];centroid=tri.mean(0)
        if not(q[0,0]<=centroid[0]<=q[-1,0] and down[1]<=centroid[1]<=up[1]):continue
        part=0 if centroid[0]<=q[1,0] else 1;a=q[part];b=q[part+1]
        t=(tri[:,0]-a[0])/(b[0]-a[0]);liney=a[1]+t*(b[1]-a[1]);s=tri[:,1]-liney
        region_faces.append(int(fid))
        if s.min()<0<s.max():mixed.append(int(fid))
        elif s.min()>=0:upper.append(int(fid))
        else:lower.append(int(fid))
    seed_sides={}
    for label in ('upper_lip_midline_surface','lower_lip_midline_surface'):
        pt=points[label];part=0 if pt[0]<=q[1,0] else 1;a=q[part];b=q[part+1]
        signed=float(pt[1]-(a[1]+(pt[0]-a[0])/(b[0]-a[0])*(b[1]-a[1])))
        seed_sides[label]={'picked_xyz':pt.tolist(),'source_triangle_id':rows[label]['closest_triangle_id'],
                           'signed_y_from_piecewise_guide':signed,'side':'upper' if signed>0 else 'lower'}
    output={'schema':'relay-mouth-source-guide/1','status':'DIAGNOSTIC_PIECEWISE_GUIDE_NOT_CUT_AUTHORITY',
        'source_sha256':sha(SOURCE),'measurement_sha256':sha(MEASURE),'paths':paths,
        'choice':'Piecewise straight XY line through three measured picks, extruded in glTF Z, intersected with unchanged source surface. The interior trajectory is an explicit diagnostic design choice, not a measured lip seam.',
        'bounded_lip_side_candidates':{'source_face_ids':region_faces,'upper_face_ids':upper,'lower_face_ids':lower,'crossed_face_ids':mixed,'seeds':seed_sides},
        'source_postflight_unchanged':sha(SOURCE)==SHA,'acceptance_gate':False}
    (OUT/'mouth-surface-guide.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({'segments':[len(r['segments']) for r in paths],'lengths':[r['total_length_source_units'] for r in paths],
        'maximum_reconstruction_error':max(r['max_source_triangle_reconstruction_error'] for r in paths),
        'upper_lower_crossed_faces':[len(upper),len(lower),len(mixed)],'seed_sides':seed_sides,
        'sha256':sha(OUT/'mouth-surface-guide.json')},indent=2))

if __name__=='__main__':main()
