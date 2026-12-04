import sys, json, numpy as np
sys.path.insert(0,'.')
from scipy.spatial import cKDTree
from tools.phase.s6t_run import body_parts
OUT='C:/Users/developer/AppData/Local/Temp/claude/stage-trace/'
B='C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4/'
bd=np.load('C:/s/z1/lod-z2.npz'); BV=bd['V'].astype(np.float64); parts=body_parts()
t=BV[parts['tail']]; root=t[t[:,2]>t[:,2].max()-0.03].mean(0)
print('tail root xyz',root, 'tail z range',t[:,2].min(),t[:,2].max())
rng=np.random.default_rng(1)
def samples(V,F,sp=0.002,center=None,rad=0.12,zlo=0.78,zhi=1.07):
    tri=V[F]; c=tri.mean(1)
    sel=(np.hypot(c[:,0]-root[0],c[:,1]-root[1])<rad+0.03)&(c[:,2]>zlo)&(c[:,2]<zhi)
    tri=tri[sel]; a=0.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    n=np.maximum(1,np.round(a/(sp*sp)).astype(int)); idx=np.repeat(np.arange(len(tri)),n)
    r1,r2=rng.random(len(idx)),rng.random(len(idx)); f=r1+r2>1; r1[f]=1-r1[f]; r2[f]=1-r2[f]
    P=tri[idx,0]+r1[:,None]*(tri[idx,1]-tri[idx,0])+r2[:,None]*(tri[idx,2]-tri[idx,0])
    return P
def rough(P,r):
    tr=cKDTree(P); m=np.hypot(P[:,0]-root[0],P[:,1]-root[1])<0.12
    # subsample query points
    q=np.flatnonzero(m); q=q[::max(1,len(q)//4000)]
    nb=tr.query_ball_point(P[q],r)
    sv=[];res=[]
    for i,ix in zip(q,nb):
        if len(ix)<12: continue
        X=P[ix]-P[ix].mean(0); w,v=np.linalg.eigh(X.T@X/len(ix))
        sv.append(w[0]/w.sum()); res.append(np.sqrt(max(w[0],0))*1000)
    sv=np.array(sv); res=np.array(res)
    return len(sv),float(np.median(res)),float(np.percentile(res,90)),float(np.percentile(res,99)),float((res>1.0).mean())
def dihedral(V,F,rad=0.12):
    if len(F)>50000:
        key=np.round(V/1e-6).astype(np.int64); _,first,inv=np.unique(key,axis=0,return_index=True,return_inverse=True); inv=inv.reshape(-1); V=V[first]; F=inv[F]
        cc=V[F].mean(1); sel=(np.hypot(cc[:,0]-root[0],cc[:,1]-root[1])<rad+0.01)&(cc[:,2]>0.78); F=F[sel]
    tri=V[F]; n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); n/=np.maximum(np.linalg.norm(n,axis=1),1e-12)[:,None]
    e={}
    for fi,f in enumerate(F):
        for a,b in ((0,1),(1,2),(2,0)):
            k=(min(f[a],f[b]),max(f[a],f[b])); e.setdefault(k,[]).append(fi)
    c=tri.mean(1); ang=[]
    for k,fs in e.items():
        if len(fs)==2:
            ci=c[fs[0]]
            if np.hypot(ci[0]-root[0],ci[1]-root[1])<rad and ci[2]>0.78:
                ang.append(np.degrees(np.arccos(np.clip(n[fs[0]]@n[fs[1]],-1,1))))
    ang=np.array(ang); return len(ang),float(np.median(ang)),float(np.percentile(ang,95)),float((ang>30).mean()),float((ang>60).mean())
rows={}
S=np.load(OUT+'post_snaps.npz'); Fp=S['F']
st=[('source.npz',B+'trousers.source.npz'),('prefit(retopo+notch split)',None),('final trousers.npz',B+'trousers.npz')]
src=np.load(B+'trousers.source.npz'); fin=np.load(B+'trousers.npz')
cases=[('source (dense, 1.5M f)',src['V'].astype(float),src['F']),('prefit',S['prefit'],Fp)]+[(k,S[k],Fp) for k in ['tail_rim','cuff_rims','fit_smooth','exact_repair_2.4','face_floor','enforce_standoff','face_floor_3.0']]+[('final saved (UV-split)',fin['V'].astype(float),fin['F'])]
print('stage | n | rough median/p90/p99 (mm,r=8mm) | frac>1mm | r=16mm p90 | dihedral n,med,p95,>30,>60')
for nm,V,F in cases:
    P=samples(V,F)
    r8=rough(P,0.008); r16=rough(P,0.016)
    dh=dihedral(V,F)
    print(nm,len(P),'r8',[round(x,3) for x in r8[1:]],'r16 p90',round(r16[2],3),'dih',[round(x,3) for x in dh] if dh else '-',flush=True)
    rows[nm]=dict(n_samples=len(P),r8=r8,r16=r16,dihedral=dh)
with open(OUT+'tail_rough.json','w',newline='\n') as fh: json.dump(rows,fh,indent=1)
