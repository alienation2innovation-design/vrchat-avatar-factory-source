from measure import *
def main():
 d=np.load(NPZ);r=json.loads((STAGE/'report.json').read_text());V=d['body_positions'];F=d['body_faces'];out={}
 for s,q in r['construction']['lid_transition']['sides'].items():
  c=q['collar'];res=q['residuals']['BODY'];cf=np.arange(c['face_start'],c['face_start']+c['face_count']);rf=np.arange(res['face_start'],res['face_start']+res['face_count']);ids=np.r_[cf,rf];fs=F[ids]
  _,g=np.unique(np.round(V*1e7).astype(np.int64),axis=0,return_inverse=True);edges=collections.defaultdict(list)
  for j,row in enumerate(fs):
   for a,b in zip(row,np.roll(row,-1)):edges[tuple(sorted((int(g[a]),int(g[b]))))].append((j,int(a),int(b)))
  pairs=[]
  for key,rows in edges.items():
   if len(rows)!=2 or (rows[0][0]<len(cf))==(rows[1][0]<len(cf)):continue
   if np.linalg.norm(V[rows[0][1]]-V[rows[0][2]])<1e-4:continue
   pairs.append(rows)
  sr={}
  for k,name in [(0,None),(50,'AF_Blink_050'),(100,'Blink')]:
   v=(V if name is None else V+d['body_shape_'+name]).astype(np.float32).astype(float);n,a=geom(v,fs);vals=[];examples=[]
   for aa,bb in pairs:
    fi,fj=aa[0],bb[0];gap=min(np.max(np.linalg.norm(v[[aa[1],aa[2]]]-v[[bb[1],bb[2]]],axis=1)),np.max(np.linalg.norm(v[[aa[1],aa[2]]]-v[[bb[2],bb[1]]],axis=1)));ang=float(angle(n[fi:fi+1],n[fj:fj+1])[0]);vals.append(ang)
    crow=aa if fi<len(cf) else bb;stationary=set(c['stationary_outer_vertex_ids']);kind='DECLARED_STATIONARY_OUTER' if crow[1] in stationary and crow[2] in stationary else 'MOVING_INNER_OR_MIXED'
    examples.append(dict(kind=kind,body_face_ids=[int(ids[fi]),int(ids[fj])],dihedral_deg=ang,edge_max_gap=gap,gltf_position=v[[aa[1],aa[2]]].mean(0).tolist(),edge_length_mm=float(np.linalg.norm(v[aa[1]]-v[aa[2]])*1000)))
   sr[str(k)]={kind:dict(matched_edges=len(sel),dihedral_deg=summary([e['dihedral_deg'] for e in sel]),max_edge_gap=max([e['edge_max_gap'] for e in sel],default=0),examples=sorted(sel,key=lambda a:a['dihedral_deg'],reverse=True)[:8]) for kind in ['DECLARED_STATIONARY_OUTER','MOVING_INNER_OR_MIXED'] if (sel:=[e for e in examples if e['kind']==kind])}
  out[s]=sr
 (OUT/'interface.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({s:{k:{kind:{x:y for x,y in v.items() if x!='examples'} for kind,v in q.items()} for k,q in r.items()} for s,r in out.items()},indent=2))
if __name__=='__main__':main()
