import json, numpy as np, re, difflib
from pathlib import Path
from factory.avatar import capture_chain as CC
A=Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar"); U=Path(r"C:/Projects/vrchat-avatar-factory/builds/_unity")
Di=A/"lord-z-ship-z4i-fxdiag/before/dump"; Dl=A/"lord-z-ship-z4l/midraise/dump"
g=json.load(open(Dl/"geometry.json")); T=np.array(g["triangles"]).reshape(-1,3); ps=np.zeros(g["vertices"],bool); piece=np.array(g["piece"]); ps[piece]=True; tp=T[ps[T].all(1)]; host=np.array(g["host"])
e={}
for i,t in enumerate(tp):
    for a,b in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])): e.setdefault((min(a,b),max(a,b)),[]).append(i)
pairs=np.array([v for v in e.values() if len(v)==2])
def n(V):
    c=np.cross(V[tp[:,1]]-V[tp[:,0]],V[tp[:,2]]-V[tp[:,0]]);return c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-12)
ang=lambda m: np.degrees(np.arccos(np.clip((m[pairs[:,0]]*m[pairs[:,1]]).sum(1),-1,1)))
R=np.fromfile(Dl/"bind_V.f32",dtype="<f4").reshape(-1,3); aR=ang(n(R))
print("== fold-over pairs: rest angle -> z4i pose angle -> z4l pose angle, rest position")
seen=set()
for p in ["w0","lhip20","lhip30","lhip45","rhip45"]:
    a=np.fromfile(Di/f"{p}_driven_V.f32",dtype="<f4").reshape(-1,3); b=np.fromfile(Dl/f"{p}_driven_V.f32",dtype="<f4").reshape(-1,3)
    aa,ab=ang(n(a)),ang(n(b))
    idx=np.where((aR<90)&(ab>90))[0]
    for k in idx:
        c=R[tp[pairs[k]].reshape(-1)].mean(0)
        print(p,"pair",k,"rest %.1f z4i %.1f z4l %.1f"%(aR[k],aa[k],ab[k]),"rest xyz",np.round(c,3), "NEW" if aa[k]<=90 else "already")
print("rest-flat pairs (rest angle<45) past 45 deg in any pose z4l:", sum(int(((aR<45)&(ang(n(np.fromfile(Dl/f'{p}_driven_V.f32',dtype='<f4').reshape(-1,3)))>45)).sum()) for p in ["w0","lhip20","lhip30","lhip45","lhip60","rhip30","rhip45","rhip60"]))
print("== clearance of banner lower half to nearest trouser vertex (mm): median / p95 / max")
low=piece[R[piece,1]<np.percentile(R[piece,1],50)]
from scipy.spatial import cKDTree
for p in ["rest","w0","w1","w3","lhip20","lhip30","lhip45","lhip45k90","lhip60","rhip30","rhip45","rhip60"]:
    out=[]
    for D in (Di,Dl):
        V=np.fromfile(D/f"{p}_driven_V.f32",dtype="<f4").reshape(-1,3); d=cKDTree(V[host]).query(V[low])[0]*1000; out.append("%.0f/%.0f/%.0f"%(np.median(d),np.percentile(d,95),d.max()))
    print(p,"z4i",out[0],"z4l",out[1])
print("== body noise")
for p in ["rest","w0","lhip45"]:
    a=np.fromfile(Di/f"{p}_driven_body.f32",dtype="<f4").reshape(-1,3); b=np.fromfile(Dl/f"{p}_driven_body.f32",dtype="<f4").reshape(-1,3); d=np.linalg.norm(a-b,axis=1)
    i=np.where(d>0)[0]; print(p,"changed",len(i),"of",len(d),"max mm %.6f"%(d.max()*1000),"bbox",np.round(b[i].min(0),3),np.round(b[i].max(0),3)); j=np.where(d>5e-8)[0]; print("   >0.00005mm",len(j),np.round(b[j].min(0),3) if len(j) else "",np.round(b[j].max(0),3) if len(j) else "")
print("== FX controller normalized diff")
for t in ("z4i","z4l"): pass
def ctl(t):
    p=U/f"lord-z-ship-{t}"; txt=(p/"Assets/LordZ/Fx/FX_Combined.controller").read_text(encoding="utf-8")
    return txt
a,b=ctl("z4i"),ctl("z4l")
names=lambda s:set(re.findall(r"m_Name: (\S+)",s)); print("controller names only z4l",sorted(names(b)-names(a))[:12],"only z4i",sorted(names(a)-names(b))[:12])
print("layers",len(re.findall(r"m_StateMachine:",a)),len(re.findall(r"m_StateMachine:",b)),"pair blend children count", a.count("m_Motion:"),b.count("m_Motion:"))
