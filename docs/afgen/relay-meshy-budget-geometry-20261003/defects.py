"""Local connectivity and source-hit evidence; no mesh repair or file rewriting."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from factory.dcc import gltfcheck
from factory.preserve.distance import TriangleIndex
HERE=Path(__file__).resolve().parent


def load(path):
    doc,b= gltfcheck.load_document(path);p=doc['meshes'][0]['primitives'][0]
    a={k:gltfcheck.read_accessor(doc,b,v,k) for k,v in p['attributes'].items()}
    f=gltfcheck.read_accessor(doc,b,p['indices'],'indices').astype(np.int64).reshape(-1,3)
    return a,f


def normals(v,f):
    tri=v[f];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-30)


def dump(name,record):
    p=HERE/name
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}),flush=True)


body=json.loads((HERE/'body.json').read_text());reg=body['registration']
sa,sf=load(body['source_path']);ta,tf=load(body['target_path']);sv,tv=sa['POSITION'],ta['POSITION']
R=np.array(reg['row_rotation']);scale=reg['target_to_source_scale'];translation=np.array(reg['translation'])
source_index=TriangleIndex(sv,sf);sn=normals(sv,sf);tn=normals(tv,tf)
unique,labels=np.unique(tv,axis=0,return_inverse=True);w=labels[tf]
directed=np.concatenate((w[:,[0,1]],w[:,[1,2]],w[:,[2,0]]));edges,inverse,counts=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
bad=np.flatnonzero(counts!=2);bad_set=set(map(int,bad));members={int(e):[] for e in bad}
for slot in np.flatnonzero(np.isin(inverse,bad)):
    members[int(inverse[slot])].append(int(slot%len(tf)))
parent={int(e):int(e) for e in bad}
def find(x):
    while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
    return x
def join(a,b):parent[find(a)]=find(b)
vertex_owner={};face_owner={}
for e in bad:
    e=int(e)
    for v in edges[e]:
        if int(v) in vertex_owner:join(e,vertex_owner[int(v)])
        else:vertex_owner[int(v)]=e
    for face in members[e]:
        if face in face_owner:join(e,face_owner[face])
        else:face_owner[face]=e
groups={}
for e in bad:groups.setdefault(find(int(e)),[]).append(int(e))
components=[]
for component,group in enumerate(sorted(groups.values(),key=lambda g:min(g))):
    ev=edges[group];verts=np.unique(ev);positions=unique[verts];faces=sorted(set(i for e in group for i in members[e]))
    centroids=tv[tf[faces]].mean(axis=1);mapped=scale*centroids@R+translation
    dist,hits,bary,closest=source_index.closest(mapped,max_m=.02)
    valid=hits>=0
    ndot=np.full(len(faces),np.nan);ndot[valid]=np.sum((tn[faces]@R)[valid]*sn[hits[valid]],axis=1)
    points=unique[ev];boundary=[e for e in group if counts[e]==1]
    boundary_vertices,boundary_degree=np.unique(edges[boundary],return_counts=True)
    nearby_vertex_faces=np.flatnonzero(np.isin(w,verts).any(axis=1))
    junctions=[]
    # Geometric T-junction hypothesis only: endpoint nearly interior to another defect edge.
    for vertex in verts:
        eligible=[e for e in group if vertex not in edges[e]]
        if not eligible:continue
        seg=unique[edges[eligible]];ab=seg[:,1]-seg[:,0]
        fraction=np.sum((unique[vertex]-seg[:,0])*ab,axis=1)/np.sum(ab*ab,axis=1)
        projected=seg[:,0]+fraction[:,None]*ab
        separation=np.linalg.norm(projected-unique[vertex],axis=1)
        mask=(fraction>1e-6)&(fraction<1-1e-6)&(separation<1e-7)
        for k in np.flatnonzero(mask):junctions.append({'vertex_position':unique[vertex].tolist(),'edge_positions':seg[k].tolist(),'fraction':float(fraction[k]),'distance':float(separation[k])})
    pair_evidence=[]
    for e in group:
        if counts[e]<=2:continue
        incident=members[e];pairs=[]
        for i in range(len(incident)):
            for j in range(i+1,len(incident)):
                fi,fj=incident[i],incident[j]
                vi=tv[tf[fi]];vj=tv[tf[fj]]
                plane_distance=float(np.max(np.abs((vj-vi[0])@tn[fi])))
                pairs.append({'faces':[fi,fj],'normal_dot':float(tn[fi]@tn[fj]),'plane_distance':plane_distance})
        pair_evidence.append({'edge':e,'positions':unique[edges[e]].tolist(),'incidence':int(counts[e]),'faces':incident,'pairs':pairs})
    component_row={'component':component,'defect_edge_ids':group,'geometric_vertex_ids':verts.tolist(),
                   'boundary_edges':len(boundary),'overused_edges':int(np.sum(counts[group]>2)),
                   'boundary_degree_histogram':{str(int(k)):int(np.sum(boundary_degree==k)) for k in np.unique(boundary_degree)},
                   'bounds':[positions.min(0).tolist(),positions.max(0).tolist()],
                   'diameter_target_units':float(np.linalg.norm(positions[:,None]-positions[None,:],axis=2).max()),
                   'incident_target_faces':faces,'incident_target_vertex_triples':tf[faces].tolist(),
                   'one_geometric_vertex_ring_target_faces':nearby_vertex_faces.tolist(),
                   'source_nearest_centroid_hits':[{'target_face':f,'distance_source_units':float(dist[k]) if valid[k] else None,
                                                   'source_face':int(hits[k]),'source_vertex_triple':sf[hits[k]].tolist() if valid[k] else None,
                                                   'source_hit_position':closest[k].tolist(),'source_barycentric':bary[k].tolist(),
                                                   'geometric_normal_dot':float(ndot[k]) if valid[k] else None}
                                                  for k,f in enumerate(faces)],
                   't_junction_candidates_under_1e_minus_7':junctions,'overused_pair_evidence':pair_evidence}
    components.append(component_row)
summary={'schema':'relay-body-defect-components/1','target_sha256':body['target_sha256'],'source_sha256':body['source_sha256'],
         'acceptance_gate':False,'model_edits':0,'connectivity':'defect edges sharing exact geometric vertex or incident face',
         'component_count':len(components),'boundary_edges':int(np.sum(counts==1)),'overused_edges':int(np.sum(counts>2)),
         'incidence_histogram':{str(int(k)):int(np.sum(counts==k)) for k in np.unique(counts)},'components':components,
         'limits':['component edge IDs are audit IDs, target triangle IDs index unchanged GLB primitive0',
                   'closest centroid source hits are sampled correspondence, not source-face ownership proof',
                   'near-collinear endpoint checks are diagnostic only and do not authorize welding or deletion']}
dump('body-defect-components.json',summary)
print(json.dumps({'components':len(components),'diameters':[round(c['diameter_target_units'],6) for c in components],
                  'boundary_only':sum(c['overused_edges']==0 for c in components),'t_junction_candidates':sum(len(c['t_junction_candidates_under_1e_minus_7']) for c in components)}),flush=True)

hand=json.loads((HERE/'hand.json').read_text());reg=hand['registration'];sa,sf=load(hand['source_path']);ta,tf=load(hand['target_path'])
sv,tv=sa['POSITION'],ta['POSITION'];sn,tn=normals(sv,sf),normals(tv,tf);R=np.array(reg['row_rotation']);source_index=TriangleIndex(sv,sf)
negative=[]
for row in reg['registered_target_to_source']['addresses']:
    target_face=row['query_face'];source_face=row['hit_face'];query_n=tn[target_face]@R
    if query_n@sn[source_face]>=0:continue
    point=np.array(row['query_position']);allowed=np.flatnonzero(sn@query_n>0)
    dist,faces,bary,closest=source_index.closest(point[None,:],candidate_faces=allowed,max_m=.02)
    hit=int(faces[0]);source_shading=np.array(row['hit_barycentric'])@sa['NORMAL'][sf[source_face]]
    target_shading=np.array(row['query_barycentric'])@ta['NORMAL'][tf[target_face]]@R
    alternative={'source_face':hit,'distance':float(dist[0]) if hit>=0 else None,
                 'position':closest[0].tolist(),'barycentric':bary[0].tolist(),
                 'normal_dot':float(query_n@sn[hit]) if hit>=0 else None,'vertex_triple':sf[hit].tolist() if hit>=0 else None}
    negative.append({'sample':row,'target_vertex_triple':tf[target_face].tolist(),'target_vertices_original':tv[tf[target_face]].tolist(),
                     'target_geometric_normal_in_source_frame':query_n.tolist(),
                     'nearest_source_geometric_normal':sn[source_face].tolist(),
                     'nearest_source_triangle':sv[sf[source_face]].tolist(),
                     'nearest_geometric_normal_dot':float(query_n@sn[source_face]),
                     'interpolated_shading_normal_dot':float(source_shading@target_shading/(np.linalg.norm(source_shading)*np.linalg.norm(target_shading))),
                     'normal_consistent_alternative':alternative,
                     'two_hit_separation':float(np.linalg.norm(closest[0]-row['hit_position'])) if hit>=0 else None})
dump('hand-opposing-nearest-hit.json',{'schema':'relay-hand-normal-consistent-projection-diagnostic/1','source_sha256':hand['source_sha256'],
                                    'target_sha256':hand['target_sha256'],'acceptance_gate':False,'samples':negative,
                                    'rule':'alternative searches all source faces with positive geometric normal dot, within0.02sourceunits',
                                    'limitations':'positive hemisphere is an exploratory domain, not validated anatomy ownership/cage or texture projection'})
print(json.dumps({'hand_negative_samples':negative}),flush=True)
