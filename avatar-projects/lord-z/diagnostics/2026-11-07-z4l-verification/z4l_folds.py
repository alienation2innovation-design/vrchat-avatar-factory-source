import json, numpy as np
from pathlib import Path
A=Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar")
Di=A/"lord-z-ship-z4i-fxdiag/before/dump"; Dl=A/"lord-z-ship-z4l/midraise/dump"
Wi=A/"lord-z-ship-z4i/regression/walk/dump"; Wl=A/"lord-z-ship-z4l/regression/walk/dump"
g=json.load(open(Dl/"geometry.json")); T=np.array(g["triangles"]).reshape(-1,3); piece=np.array(g["piece"]); ps=np.zeros(g["vertices"],bool); ps[piece]=True
tp=T[ps[T].all(1)]; print("piece tris",len(tp))
R=np.fromfile(Dl/"bind_V.f32",dtype="<f4").reshape(-1,3)
def nrm(V,t):
    n=np.cross(V[t[:,1]]-V[t[:,0]],V[t[:,2]]-V[t[:,0]]); return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
e={}
for i,t in enumerate(tp):
    for a,b in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])):
        e.setdefault((min(a,b),max(a,b)),[]).append(i)
pairs=np.array([v for v in e.values() if len(v)==2]); print("pairs",len(pairs))
nR=nrm(R,tp)
def folds(V):
    n=nrm(V,tp); keep=(nR[pairs[:,0]]*nR[pairs[:,1]]).sum(1)>0; op=(n[pairs[:,0]]*n[pairs[:,1]]).sum(1)<0
    idx=np.where(keep&op)[0]
    res=[]
    for k in idx:
        a,b=pairs[k]; c=V[tp[[a,b]]].reshape(-1,3).mean(0); r=R[tp[[a,b]]].reshape(-1,3)
        d=(n[a]*n[b]).sum(); sz=np.linalg.norm(np.cross(R[tp[a,1]]-R[tp[a,0]],R[tp[a,2]]-R[tp[a,0]]))/2+np.linalg.norm(np.cross(R[tp[b,1]]-R[tp[b,0]],R[tp[b,2]]-R[tp[b,0]]))/2
        res.append(tuple(np.round([c[0],c[1],c[2],np.degrees(np.arccos(np.clip(d,-1,1))),sz*1e6],3)))
    return res
for lab,da,db,poses in (("mid",Di,Dl,["lhip20","lhip30","lhip45","lhip45k90","lhip60","rhip30","rhip45","rhip45k90","rhip60","w0","w3"]),):
    for p in poses:
        a=np.fromfile(da/f"{p}_driven_V.f32",dtype="<f4").reshape(-1,3); b=np.fromfile(db/f"{p}_driven_V.f32",dtype="<f4").reshape(-1,3)
        print(p,"z4i",len(folds(a)),"z4l",len(folds(b))); 
        for f in folds(b)[:6]: print("   z4l x,y,z,angle,area_mm2",f)
d=np.linalg.norm(np.fromfile(Di/"lhip30_driven_V.f32",dtype="<f4").reshape(-1,3)-np.fromfile(Dl/"lhip30_driven_V.f32",dtype="<f4").reshape(-1,3),axis=1)
non=np.where((d>1e-5)&~ps)[0]; pv=np.where((d>1e-5)&ps)[0]
print("moved non-piece bbox rest",R[non].min(0),R[non].max(0)); print("moved piece bbox rest",R[pv].min(0),R[pv].max(0)); print("piece bbox",R[piece].min(0),R[piece].max(0))
# banner per-frame jump across the walk cycle
frames=["w0","w1","w2","w3","w4","w5","w0"]
for lab,D in (("z4i",Wi),("z4l",Wl)):
    prev=None; out=[]
    for f in frames:
        V=np.fromfile(D/f"{f}_driven_V.f32",dtype="<f4").reshape(-1,3)
        H=None
        if prev is not None: out.append(round(float(np.linalg.norm(V[piece]-prev,axis=1).max()*1000),1))
        prev=V[piece]
    print(lab,"max banner vertex travel between walk frames mm",out)
# hip driven by which bones? rigid part subtract: compare piece minus hips motion unavailable
# body delta location
a=np.fromfile(Di/"rest_driven_body.f32",dtype="<f4").reshape(-1,3); b=np.fromfile(Dl/"rest_driven_body.f32",dtype="<f4").reshape(-1,3); d=np.linalg.norm(a-b,axis=1); i=d.argmax(); print("body rest max delta m",d[i],"at",b[i],"n>1e-7",(d>1e-7).sum())
