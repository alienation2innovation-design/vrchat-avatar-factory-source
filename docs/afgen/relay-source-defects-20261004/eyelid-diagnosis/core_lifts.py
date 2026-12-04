"""Reconstruct pre-clearance closed grid from sealed source supports; no new solve."""
from measure import *
import sys
sys.path.insert(0,str(Path(__file__).parents[2]))
from blender_scripts.qa import normal_transfer_surface as importer
def bary(points,t):
    ab=np.linalg.solve(np.stack((t[0]-t[2],t[1]-t[2]),1),(points-t[2]).T).T
    return np.column_stack([ab,1-ab.sum(1)])
def main():
    r=json.loads((STAGE/'report.json').read_text());p=json.loads(PARAM.read_text());d=np.load(NPZ)
    target=importer.load_target(p['target']['path'],p['target']['sha256']);V=target['positions'];F=target['indices'];body=d['body_positions'];bf=d['body_faces'];closed=(body+d['body_shape_Blink']).astype(np.float32).astype(float)
    out={'method':'Reconstruct authored pre-clearance closed grid from exact target/source supports, then use recorded skin barycentrics rounded1e-9 to map final core triangles. This has report reconstruction error; report tangential residual explicitly. No optimizer or avatar write.','sides':{}}
    for s,e in p['eyes'].items():
        lp=e['functional_lids'];cols=lp['columns'];rows=lp['rows'];basis=np.array([e[k] for k in ['axis','up','forward']]);ctr=np.array(e['center']);fw=basis[2]
        gf=[];skin=[];finish=[]
        for name,sign in [('upper',1),('lower',-1)]:
            pts=[]
            for k in ['surface_support','skin_uv_support']:
                pts.append(np.array([np.array(q['barycentric'])@V[F[q['target_face']]] for q in lp['panels'][name][k]]).reshape(cols,rows,3))
            surface,sk=pts;u=np.linspace(0,1,cols)[:,None];v=np.linspace(0,1,rows)[None,:];taper=np.minimum(np.minimum(u,1-u)*cols,1)*np.minimum(v*4,1);offset=lp['clearance']*taper-lp['border_inset']*(1-taper)
            base=len(finish);finish.extend((surface+offset[:,:,None]*fw).reshape(-1,3));skin.extend(sk.reshape(-1,3))
            for i in range(cols-1):
                for j in range(rows-1):
                    a=base+i*rows+j;b=a+rows;pair=[[a,b,b+1],[a,b+1,a+1]]
                    if sign==1:pair=[q[::-1] for q in pair]
                    gf.extend(pair)
        gf=np.array(gf);finish=np.array(finish);skin=np.array(skin);sl=(skin-ctr)@basis.T
        m=r['construction']['lid_margin_checks'][s];vs=m['body_vertex_start'];ve=vs+m['added_vertices'];ids=np.flatnonzero(np.all((bf>=vs)&(bf<ve),axis=1));assert len(ids)==len(m['skin_triangle_support'])
        ideal=[];provenance=[]
        for q in m['skin_triangle_support']:
            gl=gf[q['grid_face']];points=np.array(q['skin_barycentric'])@V[F[q['target_skin_face']]];bc=bary(((points-ctr)@basis.T)[:,:2],sl[gl,:2]);ideal.append(bc@finish[gl]);provenance.append(q['grid_face'])
        ideal=np.array(ideal);actual=closed[bf[ids]];delta=actual-ideal;lift=delta@fw;tangent=delta-lift[:,:,None]*fw
        triind=np.arange(len(ideal)*3).reshape(-1,3);ni,ai=geom(ideal.reshape(-1,3),triind);na,aa=geom(actual.reshape(-1,3),triind);edges=adjacency(closed,bf[ids]);di=angle(ni[edges[:,0]],ni[edges[:,1]]);da=angle(na[edges[:,0]],na[edges[:,1]])
        rows=[]
        for z in np.argsort(da-di)[::-1]:
            local=edges[z]
            if da[z]<35 or min(aa[local])<1e-8:continue
            xyz=actual[local].mean(axis=(0,1));rows.append(dict(body_face_ids=ids[local].tolist(),grid_face_ids=np.array(provenance)[local].tolist(),target_skin_faces=[m['skin_triangle_support'][j]['target_skin_face'] for j in local],preclearance_dihedral_deg=float(di[z]),actual_dihedral_deg=float(da[z]),triangle_area_mm2=(aa[local]*1e6).tolist(),per_corner_clearance_lift_mm=(lift[local]*1000).tolist(),gltf_position=xyz.tolist(),blender_position=cp(xyz[None])[0].tolist()))
            if len(rows)==8:break
        out['sides'][s]=dict(columns=cols,rows=rows if False else lp['rows'],clearance_lift_mm=summary(lift.ravel()*1000),max_tangent_reconstruction_residual=float(np.linalg.norm(tangent,axis=2).max()),normal_change_from_preclearance_deg=summary(angle(na,ni)),largeface_new_dihedral_over45=int(((da>45)&(di<20)&(aa[edges].min(1)>1e-8)).sum()),examples=rows)
    (OUT/'core-lifts.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2)[:6500])
if __name__=='__main__':main()
