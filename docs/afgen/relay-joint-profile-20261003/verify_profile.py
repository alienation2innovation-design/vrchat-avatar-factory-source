"""Re-read original source arrays and check local proposal attribution only."""
from pathlib import Path
import hashlib, json, sys
import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT))
from factory.dcc.gltfcheck import load_document, read_accessor

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 profile=json.loads((OUT/'profile.json').read_text(encoding='utf-8'))
 overlay=json.loads((OUT/'overlay-proposal.json').read_text(encoding='utf-8'))
 assert profile['acceptance_gate'] is False and overlay['acceptance_gate'] is False
 assets={}
 for role,source in profile['sources'].items():
  path=ROOT/source['path'];assert sha(path)==source['sha256']
  d,b=load_document(path);node=d['nodes'][source['node']]
  assert node['mesh']==source['mesh']
  assert not any(k in node for k in ['translation','rotation','scale'])
  assert node.get('matrix',np.eye(4).reshape(-1).tolist())==np.eye(4).reshape(-1).tolist()
  primitive=d['meshes'][source['mesh']]['primitives'][source['primitive']]
  assert primitive['material']==source['material']
  attrs={k:read_accessor(d,b,v,k).astype(float) for k,v in primitive['attributes'].items()}
  faces=read_accessor(d,b,primitive['indices'],'indices').astype(np.int64).reshape(-1,3)
  assets[role]=(attrs,faces)
 for binding in profile['bindings']:assert sha(ROOT/binding['path'])==binding['sha256']
 ids=set();max_xyz=0.;max_uv=0.;max_normal=0.
 for row in profile['supports']:
  assert row['id'] not in ids;ids.add(row['id'])
  a,f=assets[row['role']];tri=f[row['source_triangle_id']];w=np.array(row['barycentrics'])
  assert tri.tolist()==row['source_render_vertex_ids']
  assert abs(w.sum()-1)<1e-12 and w.min()>=-1e-10
  q=w@a['POSITION'][tri];uv=w@a['TEXCOORD_0'][tri]
  n=w@a['NORMAL'][tri];n/=np.linalg.norm(n)
  err=float(np.linalg.norm(q-row['raw_xyz']));ue=float(np.linalg.norm(uv-row['uv']));ne=float(np.linalg.norm(n-row['normal']))
  max_xyz=max(max_xyz,err);max_uv=max(max_uv,ue);max_normal=max(max_normal,ne)
  assert err<1e-12 and ue<1e-12 and ne<1e-12
  if 'original_live_pick_xyz' in row:
   measured=float(np.linalg.norm(q-row['original_live_pick_xyz']))
   assert abs(measured-row['original_pick_to_surface_distance_source_units'])<1e-12
 lookup={r['id']:r for r in profile['supports']}
 for row in profile['proposed_body_and_donor_pivots']:
  assert row['status']=='PROPOSED_AUTHORED'
  pair=[lookup[k] for k in row['surface_support_ids']]
  assert all(r['role']==row['role'] for r in pair)
  assert np.allclose(np.mean([r['raw_xyz'] for r in pair],axis=0),row['raw_xyz'],rtol=0,atol=1e-14)
  q=row['raw_xyz'];assert row['blender_xyz']==[q[0],-q[2],q[1]]
 fin=json.loads((OUT/'fin-spatial-roi-ids.json').read_text(encoding='utf-8'))
 p=assets['body'][0]['POSITION'];f=assets['body'][1];c=p[f].mean(1)
 for row in profile['fin_regions']:
  binding=row['source_face_ids_binding'];assert sha(OUT/binding['path'])==binding['sha256']
  xmin,xmax,ymin,ymax=row['centroid_xy_bounds']
  actual=np.flatnonzero((c[:,0]>=xmin)&(c[:,0]<=xmax)&(c[:,1]>=ymin)&(c[:,1]<=ymax)).tolist()
  assert actual==fin['regions'][row['name']] and len(actual)==row['face_count']
 for row in overlay['points']:
  expected=lookup[row['id']]
  assert row['position']==expected['raw_xyz'] and row['normal']==expected['normal']
  assert row['source_sha256']==profile['sources'][row['source_role']]['sha256']
 result={'status':'ATTRIBUTION_CHECK_PASS_NOT_ANATOMY_OR_RIG_ACCEPTANCE','exit_code':0,'acceptance_gate':False,
  'support_count':len(ids),'pivot_count':len(profile['proposed_body_and_donor_pivots']),
  'max_xyz_reconstruction_difference':max_xyz,'max_uv_reconstruction_difference':max_uv,
  'max_normal_reconstruction_difference':max_normal,'source_hashes_match':True,
  'profile_sha256':sha(OUT/'profile.json'),'overlay_sha256':sha(OUT/'overlay-proposal.json'),
  'checker_sha256':sha(__file__),'limitations':'Checks addresses and declared arithmetic against original arrays. Does not establish anatomical labels, live visual alignment, joint quality or functional rig behavior.'}
 (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
 print(json.dumps(result,indent=2))

if __name__=='__main__':main()
