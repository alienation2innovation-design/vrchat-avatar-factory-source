"""Read-only local topology classification and counterfactual edge diagnostics.
Does not emit a mesh, replacement arrays, or repair authorization.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from factory.dcc import gltfcheck
from factory.preserve.distance import TriangleIndex
HERE=Path(__file__).resolve().parent

def load(path):
 d,b=gltfcheck.load_document(path);pr=d['meshes'][0]['primitives'][0]
 a={k:gltfcheck.read_accessor(d,b,i,k) for k,i in pr['attributes'].items()}
 return a,gltfcheck.read_accessor(d,b,pr['indices'],'indices').astype(np.int64).reshape(-1,3)
def normal(v,f):
 t=v[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);length=np.linalg.norm(n,axis=1)
 return n/length[:,None],length*.5
def graph(v,f):
 u,labels=np.unique(v,axis=0,return_inverse=True);w=labels[f]
 directed=np.concatenate((w[:,[0,1]],w[:,[1,2]],w[:,[2,0]]))
 ed,iv,ct=np.unique(np.sort(directed,axis=1),axis=0,return_inverse=True,return_counts=True)
 order=np.argsort(iv,kind='stable');off=np.r_[0,np.cumsum(ct)]
 return u,w,directed,ed,iv,ct,order,off
def save(name,r):
 p=HERE/name
 if p.exists():raise FileExistsError(p)
 p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n',encoding='utf-8')
 print(json.dumps({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}),flush=True)

r=json.loads((HERE/'body.json').read_text());reg=r['registration'];a,f=load(r['target_path']);v=a['POSITION'];n,area=normal(v,f)
u,w,directed,ed,iv,ct,order,off=graph(v,f);pa=np.arange(len(f))
def find(x):
 while pa[x]!=x:pa[x]=pa[pa[x]];x=pa[x]
 return x
for e in np.flatnonzero(ct==2):
 first,second=order[off[e]:off[e+1]]%len(f);pa[find(first)]=find(second)
roots=np.array([find(x) for x in range(len(f))]);rr,rc=np.unique(roots,return_counts=True);core=rr[np.argmax(rc)];small=roots!=core
# Edge census only; no derivative index array is created or exported.
hyp=np.bincount(iv,weights=np.tile(~small,3),minlength=len(ct)).astype(int)
components=json.loads((HERE/'body-defect-components.json').read_text())['components']
sa,sf=load(r['source_path']);sv=sa['POSITION'];sn,_=normal(sv,sf);idx=TriangleIndex(sv,sf)
R=np.array(reg['row_rotation']);s=reg['target_to_source_scale'];t=np.array(reg['translation'])
sheets=[]
for ri,count in zip(rr,rc):
 if ri==core:continue
 ids=np.flatnonzero(roots==ri);ev=np.unique(iv.reshape(3,-1)[:,ids]);be=ev[ct[ev]!=2];positions=v[np.unique(f[ids])]
 dist,hits,bary,cp=idx.closest(s*v[f[ids]].mean(1)@R+t,max_m=.02)
 ndot=np.sum((n[ids]@R)*sn[hits],axis=1)
 sheets.append({'sheet_id':int(ri),'triangles':ids.tolist(),'triangle_count':int(count),'original_vertex_triples':f[ids].tolist(),
  'bounds_target_units':[positions.min(0).tolist(),positions.max(0).tolist()],
  'diameter_target_units':float(np.linalg.norm(positions[:,None]-positions[None,:],axis=2).max()),
  'surface_area_target_units_squared':float(area[ids].sum()),
  'defect_components':[c['component'] for c in components if set(ids)&set(c['incident_target_faces'])],
  'boundary_edge_count':int(np.sum(ct[be]==1)),
  'attachment_edges':[{'geometric_edge_id':int(e),'position_endpoints':u[ed[e]].tolist(),'total_incidence':int(ct[e]),
                       'this_sheet_incidence':int(np.sum(np.isin(order[off[e]:off[e+1]]%len(f),ids)))} for e in be if ct[e]>2],
  'nearest_source_centroid_hits':[{'target_face':int(fi),'source_face':int(hits[k]),'source_vertex_triple':sf[hits[k]].tolist(),
                                 'distance_source_units':float(dist[k]),'normal_dot':float(ndot[k]),'source_barycentric':bary[k].tolist()}
                                for k,fi in enumerate(ids)]})
remaining=[]
for c in components:
 es=c['defect_edge_ids'];bad=[e for e in es if hyp[e] not in (0,2)]
 if bad:remaining.append({'component':c['component'],'incident_target_faces':c['incident_target_faces'],'one_ring_target_faces':c['one_geometric_vertex_ring_target_faces'],
   'bounds_target_units':c['bounds'],'diameter_target_units':c['diameter_target_units'],
   'remaining_edge_ids_incidence':[[int(e),int(hyp[e])] for e in bad],
   'nearest_source_centroid_hits':c['source_nearest_centroid_hits'],'overused_pair_evidence':c['overused_pair_evidence']})
summary={'schema':'relay-body-topology-sheet-diagnosis/1','acceptance_gate':False,'model_writes':0,
 'source_path':r['source_path'],'source_sha256':r['source_sha256'],'target_path':r['target_path'],'target_sha256':r['target_sha256'],
 'definition':'Face components joined only across exact-position geometric edges with exactly two incident faces.',
 'sheet_count':len(rr),'main_sheet_triangles':int(rc.max()),'small_sheet_count':len(sheets),'small_sheet_triangles':int(small.sum()),
 'small_sheet_size_histogram':{str(int(x)):int(np.sum(rc[rr!=core]==x)) for x in np.unique(rc[rr!=core])},
 'hypothetical_remove_all_small_sheets_edge_census':{'boundary':int(np.sum(hyp==1)),'overused':int(np.sum(hyp>2)),
 'note':'Counterfactual census only. No repair or derivative mesh was produced; deletion is not appearance-authorized.'},
 'remaining_defect_components':remaining,'small_sheets':sheets,
 'limitations':['A small sheet can still carry visible source detail; neither size nor backwards nearest-source normal alone authorizes removal.',
                'No exact duplicate faces or endpoint-on-defect-edge T junction under 1e-7 were found by preceding audit; nearly overlapping sheets are not exact duplicates.',
                'Full connectedness through nonmanifold edges is not proof of a valid surface. Source and target use distinct UV atlases.']}
save('body-topology-sheet-diagnosis.json',summary)
print(json.dumps({'body_main_sheet':int(rc.max()),'small_sheet_faces':int(small.sum()),'remaining_components':[c['component'] for c in remaining]}),flush=True)

r=json.loads((HERE/'hand.json').read_text());reg=r['registration'];sa,sf=load(r['source_path']);a,f=load(r['target_path']);v=a['POSITION'];sv=sa['POSITION'];n,area=normal(v,f);sn,_=normal(sv,sf)
u,w,directed,ed,iv,ct,order,off=graph(v,f);R=np.array(reg['row_rotation']);s=reg['target_to_source_scale'];t=np.array(reg['translation']);idx=TriangleIndex(sv,sf)
focus=2317;neighborhood=np.flatnonzero(np.isin(w,w[focus]).any(1));samples=np.array([[1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]])
points=np.einsum('sc,fcd->fsd',samples,v[f[neighborhood]]).reshape(-1,3);mapped=s*points@R+t;dist,hits,bary,cp=idx.closest(mapped,max_m=.02)
rows=[]
for k,fi in enumerate(neighborhood):
 addresses=[]
 for j,weights in enumerate(samples):
  kk=k*len(samples)+j;hit=hits[kk]
  addresses.append({'query_barycentric':weights.tolist(),'source_face':int(hit),'source_vertex_triple':sf[hit].tolist(),'source_barycentric':bary[kk].tolist(),
   'distance_source_units':float(dist[kk]),'geometric_normal_dot':float((n[fi]@R)@sn[hit]),'hit_source_position':cp[kk].tolist()})
 rows.append({'target_face':int(fi),'target_vertex_triple':f[fi].tolist(),'geometric_vertex_triple':w[fi].tolist(),
 'area_target_units_squared':float(area[fi]),'target_geometric_normal':n[fi].tolist(),'stored_corner_normals':a['NORMAL'][f[fi]].tolist(),
 'uv_corners':a['TEXCOORD_0'][f[fi]].tolist(),'source_sample_hits':addresses})
flips=[];edge_lookup={tuple(e):i for i,e in enumerate(ed)};face_lookup={tuple(sorted(x)):i for i,x in enumerate(w)}
for j in range(3):
 first,second,third=map(int,w[focus][[j,(j+1)%3,(j+2)%3]]);eid=edge_lookup[tuple(sorted((first,second)))];neigh=[int(x%len(f)) for x in order[off[eid]:off[eid+1]] if x%len(f)!=focus]
 if len(neigh)!=1:continue
 other=neigh[0];fourth=int(next(x for x in w[other] if x not in (first,second)))
 # The abstract 2-to-2 diagonal has triangles (third,first,fourth), (third,fourth,second).
 # Only diagnostic normal/duplicate calculations; no mesh or full index buffer is created.
 virtual=np.array([[third,first,fourth],[third,fourth,second]]);vn,va=normal(u,virtual)
 virtual_hits=idx.closest(s*u[virtual].mean(1)@R+t,max_m=.02);ds,hs,bs,cps=virtual_hits
 common=set(w[focus])&set(w[other]);uvdelta=[]
 for vertex in common:
  ai=int(np.flatnonzero(w[focus]==vertex)[0]);bi=int(np.flatnonzero(w[other]==vertex)[0]);uvdelta.append(float(np.linalg.norm(a['TEXCOORD_0'][f[focus,ai]]-a['TEXCOORD_0'][f[other,bi]])))
 flips.append({'old_faces':[focus,other],'old_shared_edge_positions':u[[first,second]].tolist(),
  'alternative_diagonal_positions':u[[third,fourth]].tolist(),'alternative_diagonal_already_exists':tuple(sorted((third,fourth))) in edge_lookup,
  'duplicate_existing_faces':[face_lookup.get(tuple(sorted(x))) for x in virtual],
  'abstract_new_triangle_source_centroid_normal_dots':[float((vn[k]@R)@sn[hs[k]]) for k in range(2)],
  'abstract_new_triangle_areas':va.tolist(),'old_shared_edge_uv_coordinate_differences':uvdelta,
  'source_hits':[{'source_face':int(hs[k]),'distance':float(ds[k]),'barycentric':bs[k].tolist()} for k in range(2)],
  'note':'A geometrically admissible diagonal does not establish UV/material continuity, source coverage or authorize changing the model.'})
save('hand-local-fold-diagnosis.json',{'schema':'relay-hand-local-fold-diagnosis/1','acceptance_gate':False,'model_writes':0,
 'source_path':r['source_path'],'source_sha256':r['source_sha256'],'target_path':r['target_path'],'target_sha256':r['target_sha256'],
 'focus_face':focus,'neighborhood_definition':'all triangles sharing any exact POSITION with focus face','neighborhood':rows,
 'diagonal_counterfactuals':flips,'projection_rule_proposal':'Reject backwards target patches and absent normal-consistent source domains. Do not widen rays to fetch unrelated surfaces. Restore local target embedding first, then bind cage/domain and check sampled distances plus geometric/stored-normal compatibility.',
 'limits':'Finite closest-point probes and counterfactual edge checks are diagnosis only; no surface-intersection or image/tangent-quality certificate.'})
print(json.dumps({'hand_diagonal_diagnostics':flips}),flush=True)
