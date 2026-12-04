"""Read existing compiled arrays; no Blender/model mutations. Measures geometry, not appearance."""
from pathlib import Path
import hashlib,json,collections
import numpy as np

OUT=Path(__file__).parent
R=Path('C:/Projects/vrchat-avatar-factory')
STAGE=R/'builds/_work/relay-v1/functional-face-blink-v5-transition-20261004T065605Z'
NPZ=Path('C:/Users/developer/.codex/worktrees/relay-identity-support/vrchat-avatar-factory/.local/relay-lid-transition-integration-20261004/final-host-01/host-candidate.npz')
PARAM=R/'.local/relay-face-working-20261004/parameters-blink-v5-transition.json'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
ah=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def cp(v):
    a=np.asarray(v,np.float32)[:,[0,2,1]].copy();a[:,1]*=-1;return a
def cu(v):
    a=np.asarray(v,np.float32).copy();a[:,1]*=-1;a[:,1]+=1;return a
def summary(x):
    return dict(zip(('min','p50','p90','p99','max'),map(float,np.percentile(x,[0,50,90,99,100])))) if len(x) else {}
def geom(v,f):
    t=v[f];n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);l=np.linalg.norm(n,axis=1);return n/np.maximum(l[:,None],1e-30),l/2
def angle(a,b):return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=-1),-1,1)))
def adjacency(v,f):
    # Quantized 0.1 micrometre positions join chart-split rows for local slope measurements only.
    _,inverse=np.unique(np.round(v*1e7).astype(np.int64),axis=0,return_inverse=True)
    edges=collections.defaultdict(list)
    for j,row in enumerate(inverse[f]):
        for a,b in zip(row,np.roll(row,-1)):edges[tuple(sorted((int(a),int(b))))].append(j)
    return np.asarray([x for e,x in edges.items() if e[0]!=e[1] and len(x)==2],int).reshape(-1,2)

def main():
    data=np.load(NPZ);r=json.loads((STAGE/'report.json').read_text());p=json.loads(PARAM.read_text())
    V=data['body_positions'];F=data['body_faces'];N=data['body_normals'];UV=data['body_uv']
    scene=r['scene']['after']['Relay_Body'];norm=cp(N).astype(float);norm=(norm/np.linalg.norm(norm,axis=1)[:,None]).astype(np.float32)
    checks={'positions':ah(cp(V))==scene['positions'],'faces':ah(F.astype('<i8'))==scene['faces'],'uv':ah(cu(UV)[F])==scene['uv'],'point_normals':ah(norm)==scene['point_normal_storage']['sha256']}
    for name,q in scene['shape_keys'].items():checks['shape:'+name]=ah(cp(V if name=='Basis' else V+data['body_shape_'+name]))==q['sha256']
    assert all(checks.values()),checks
    report={'candidate_sha256':sha(STAGE/'face.blend'),'report_sha256':sha(STAGE/'report.json'),'parameters_sha256':sha(PARAM),'cached_npz_sha256':sha(NPZ),'saved_array_bindings':checks,'method':'Cached host arrays exactly match recorded saved Blender positions, triangle order, corner UV, POINT normals and all complete key arrays. No new Blender extraction. Positions below are stored float32, converted back to glTF frame; neighbour joins round position to 1e-7 units only for local dihedral measurement. Tiny area tails reported separately from >0.01mm2 faces.','sides':{}}
    for side,rec in r['construction']['lid_transition']['sides'].items():
        m=r['construction']['lid_margin_checks'][side];vs=m['body_vertex_start'];ve=vs+m['added_vertices'];collar=rec['collar'];res=rec['residuals']['BODY']
        groups={'core':np.flatnonzero(np.all((F>=vs)&(F<ve),axis=1)), 'collar':np.arange(collar['face_start'],collar['face_start']+collar['face_count']), 'residual':np.arange(res['face_start'],res['face_start']+res['face_count'])}
        basis=np.asarray([p['eyes'][side][k] for k in ('axis','up','forward')]);center=np.asarray(p['eyes'][side]['center']);fw=basis[2]
        poses={k:(V+(0 if k==0 else data['body_shape_'+({25:'AF_Blink_025',50:'AF_Blink_050',75:'AF_Blink_075',100:'Blink'}[k])])).astype(np.float32).astype(float) for k in (0,25,50,75,100)}
        sr={'groups':{name:dict(face_count=len(ids),face_range=[int(ids.min()),int(ids.max())]) for name,ids in groups.items()},'poses':{}}
        adj={name:adjacency(poses[0],F[ids]) for name,ids in groups.items()}
        for k,pos in poses.items():
            row={}
            for name,ids in groups.items():
                f=F[ids];n,a=geom(pos,f);n0,a0=geom(poses[0],f);large=a>1e-8;edges=adj[name];dih=angle(n[edges[:,0]],n[edges[:,1]])
                orig=angle(n0[edges[:,0]],n0[edges[:,1]])
                tilt=np.degrees(np.arccos(np.clip(n@fw,-1,1)))
                q=dict(area_mm2=summary(a*1e6),normal_tilt_from_forward_deg=summary(tilt),tilt_largefaces_deg=summary(tilt[large]),normal_change_from_neutral_deg=summary(angle(n,n0)),dihedral_deg=summary(dih),large_face_area_fraction_tilt_over_60=float(a[tilt>60].sum()/a.sum()),neighbor_count=len(edges),new_dihedrals_over_45=int(((dih>45)&(orig<20)).sum()))
                rank=np.argsort(dih-orig)[-8:][::-1];examples=[]
                for z in rank:
                    if dih[z]<35:continue
                    fi=ids[edges[z]];xyz=pos[F[fi]].mean(axis=(0,1));examples.append(dict(body_face_ids=fi.tolist(),neutral_dihedral_deg=float(orig[z]),posed_dihedral_deg=float(dih[z]),gltf_position=xyz.tolist(),blender_position=cp(xyz[None])[0].tolist(),source_face_ids=data['body_source_face'][fi].tolist(),areas_mm2=(a[edges[z]]*1e6).tolist()))
                q['largest_new_dihedral_examples']=examples;row[name]=q
            sr['poses'][str(k)]=row
        report['sides'][side]=sr
    (OUT/'geometry.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('saved',OUT/'geometry.json')
    print('bindings',len(checks),'PASS')
    for s,q in report['sides'].items():
        for k in ('0','50','100'):
            print(s,k,{g:dict(tilt=x['tilt_largefaces_deg'],dihedral=x['dihedral_deg'],new45=x['new_dihedrals_over_45'],tilt60area=x['large_face_area_fraction_tilt_over_60']) for g,x in q['poses'][k].items()})
if __name__=='__main__':main()
