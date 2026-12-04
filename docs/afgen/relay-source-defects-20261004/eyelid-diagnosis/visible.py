"""Local parallel-ray sample attribution; not a renderer or whole-surface proof."""
from measure import *

def visible_centers(local_tris,points):
    lo=local_tris[:,:,:2].min(1);hi=local_tris[:,:,:2].max(1)
    abc=local_tris[:,:,:2];edge0=abc[:,1]-abc[:,0];edge1=abc[:,2]-abc[:,0]
    den=edge0[:,0]*edge1[:,1]-edge0[:,1]*edge1[:,0]
    depths=np.full(len(points),-np.inf);owner=np.full(len(points),-1,int)
    for i,p in enumerate(points):
        near=np.flatnonzero(np.all(lo<=p[:2]+1e-10,1)&np.all(hi>=p[:2]-1e-10,1)&(np.abs(den)>1e-16))
        q=p[:2]-abc[near,0];e0=edge0[near];e1=edge1[near];d=den[near]
        b=(q[:,0]*e1[:,1]-q[:,1]*e1[:,0])/d;c=(e0[:,0]*q[:,1]-e0[:,1]*q[:,0])/d;a=1-b-c
        ok=(a>=-1e-8)&(b>=-1e-8)&(c>=-1e-8);near=near[ok];a=a[ok];b=b[ok];c=c[ok]
        if len(near):
            z=a*local_tris[near,0,2]+b*local_tris[near,1,2]+c*local_tris[near,2,2];j=int(np.argmax(z));depths[i]=z[j];owner[i]=near[j]
    return depths,owner

def main():
    data=np.load(NPZ);r=json.loads((STAGE/'report.json').read_text());p=json.loads(PARAM.read_text());out={'method':'Each candidate group face centroid plus three interior quarter points, parallel eye-forward local rays through actual stored body and both eyes. Count only within 1e-7 of nearest positive-depth hit. Sampling can miss occlusion within a triangle; visibility is not live-view pixel attribution. Includes backfaces in maximum depth, which is conservative for attributing visibility.','sides':{}}
    V=data['body_positions'];F=data['body_faces'];bc=np.array([[1/3]*3,[.5,.25,.25],[.25,.5,.25],[.25,.25,.5]])
    for side,rec in r['construction']['lid_transition']['sides'].items():
        m=r['construction']['lid_margin_checks'][side];vs=m['body_vertex_start'];ve=vs+m['added_vertices'];collar=rec['collar'];res=rec['residuals']['BODY']
        groups={'core':np.flatnonzero(np.all((F>=vs)&(F<ve),axis=1)), 'collar':np.arange(collar['face_start'],collar['face_start']+collar['face_count']), 'residual':np.arange(res['face_start'],res['face_start']+res['face_count'])}
        basis=np.array([p['eyes'][side][k] for k in ('axis','up','forward')]);center=np.array(p['eyes'][side]['center']);sr={}
        for k,key in ((50,'AF_Blink_050'),(100,'Blink')):
            body=(V+data['body_shape_'+key]).astype(np.float32).astype(float);t=(body-center)@basis.T;worldt=t[F]
            eye=[((data[s+'_eye_positions']+data[s+'_eye_shape_'+key]).astype(np.float32).astype(float)-center)@basis.T for s in ['right','left']]
            full=np.concatenate([worldt]+[e[data[s+'_eye_faces']] for e,s in zip(eye,['right','left'])])
            use=np.flatnonzero(np.all(full.max(1)>=np.array([-.055,-.04,-.02]),1)&np.all(full.min(1)<=np.array([.055,.04,.04]),1))
            local=full[use];row={}
            for name,ids in groups.items():
                pts=np.einsum('pi,fij->fpj',bc,worldt[ids]);depth,owner=visible_centers(local,pts.reshape(-1,3));visible=(depth-pts.reshape(-1,3)[:,2]<=1e-7).reshape(-1,4)
                n,a=geom(body,F[ids]);tilt=np.degrees(np.arccos(np.clip(n@basis[2],-1,1)));weight=visible.mean(1);good=np.any(visible,axis=1)&(a>1e-8)
                row[name]={'sample_visible_faces':int(good.sum()),'visible_weighted_area_mm2':float((a*weight).sum()*1e6),'visible_tilt_over60_area_fraction':float((a*weight*(tilt>60)).sum()/max((a*weight).sum(),1e-30)),'visible_tilt_deg':summary(tilt[good]),'examples':[]}
                ranks=np.argsort(np.where(good,a*weight*(tilt>55),0))[-6:][::-1]
                for j in ranks:
                    if not good[j] or tilt[j]<55:continue
                    fi=int(ids[j]);xyz=body[F[fi]].mean(0);entry=dict(body_face_id=fi,tilt_deg=float(tilt[j]),area_mm2=float(a[j]*1e6),samples_visible=visible[j].tolist(),gltf_position=xyz.tolist(),blender_position=cp(xyz[None])[0].tolist())
                    if name=='core':entry['source_support']=m['skin_triangle_support'][j]
                    elif name=='collar':entry['source_support']=collar['triangle_source'][j]
                    else:entry['source_face']=res['triangle_source'][j]
                    row[name]['examples'].append(entry)
            sr[str(k)]=row
        out['sides'][side]=sr
    (OUT/'visible.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({s:{k:{g:{a:b for a,b in v.items() if a!='examples'} for g,v in q.items()} for k,q in d.items()} for s,d in out['sides'].items()},indent=2))
if __name__=='__main__':main()
