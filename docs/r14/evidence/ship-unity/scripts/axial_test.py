import numpy as np, json
from br import *
d=np.load(M+r"\gw_z2e.npz"); V,W,names=d["V"],d["W"].copy(),[str(n) for n in d["names"]]
n=3466; ix={k:names.index(k) for k in names if "Leg" in k}
def ss(t): t=np.clip(t,0,1); return t*t*(3-2*t)
def scheme(h, zk=0.37):
    W2=W.copy()
    for side,sign in (("Left",1),("Right",-1)):
        m=(np.arange(len(V))<n)&(sign*V[:,0]>0.02)&(V[:,2]<0.62)
        t=ss((zk+h-V[m][:,2])/(2*h))
        W2[m,:]=0; idx=np.flatnonzero(m); W2[idx,ix[side+"UpperLeg"]]=t; W2[idx,ix[side+"LowerLeg"]]=1-t
    return W2
poses=[["stand",0,0],["knee90",0,90],["sit",90,90],["crouch",110,135]]
res={}
for h in (0.02,0.04,0.07,0.12):
    tag=int(h*1000); W2=scheme(h); np.savez(M+r"\W_axial_%d.npz"%tag,W=W2,names=np.array(names))
    spec={"blend":S+r"\ship\lord-z-asm-v5i-ship-z2e.blend","out_json":M+r"\lp_axial_%d.json"%tag,"poses":poses,"weights_npz":M+r"\W_axial_%d.npz"%tag}
    json.dump(spec,open(M+r"\lp_spec2.json","w")); run(None,M+r"\legpose.py",[M+r"\lp_spec2.json"],"legpose axial %d"%tag,factory=True)
    res[h]=json.load(open(spec["out_json"]))
b=json.load(open(M+r"\lp_z2e.json"))
print("scheme  pose  radius_p05  area p95/p99/max  clip")
for p in b["poses"]:
    if p["pose"] in [x[0] for x in poses]: print("z2e   ",p["pose"],round(p["radius_ratio_p05"],2),round(p["area_ratio_p95"],2),round(p["area_ratio_p99"],2),round(p["area_ratio_max"],2),round(p["clip_body_frac"],3))
for h,r in res.items():
    for p in r["poses"]: print("ax%3d "%int(h*1000),p["pose"],round(p["radius_ratio_p05"],2),round(p["area_ratio_p95"],2),round(p["area_ratio_p99"],2),round(p["area_ratio_max"],2),round(p["clip_body_frac"],3))
