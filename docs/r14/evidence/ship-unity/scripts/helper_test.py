import numpy as np, json, sys
from br import *
d=np.load(M+r"\gw_z2e.npz"); V,W,names=d["V"],d["W"].copy(),[str(n) for n in d["names"]]
n=3466
def ss(t): t=np.clip(t,0,1); return t*t*(3-2*t)
def scheme(h, zk=0.37):
    nm=names+["LeftKneeSupport","RightKneeSupport"]; W2=np.zeros((len(V),len(nm)),np.float32); W2[:,:W.shape[1]]=W
    ix={k:nm.index(k) for k in nm}
    for side,sign in (("Left",1),("Right",-1)):
        m=(np.arange(len(V))<n)&(sign*V[:,0]>0.02)&(V[:,2]<0.62); idx=np.flatnonzero(m)
        a=ss((zk+h-V[m][:,2])/(2*h)); a=1-a   # 0 thigh side .. 1 shin side  (z high = thigh)
        a=np.clip(1-ss((V[m][:,2]-(zk-h))/(2*h)),0,1)
        wul=np.clip(1-2*a,0,1); wh=1-np.abs(2*a-1); wll=np.clip(2*a-1,0,1)
        W2[idx,:]=0; W2[idx,ix[side+"UpperLeg"]]=wul; W2[idx,ix[side+"KneeSupport"]]=wh; W2[idx,ix[side+"LowerLeg"]]=wll
    return W2,nm
poses=[["stand",0,0],["knee90",0,90],["sit",90,90],["crouch",110,135]]
helpers=[{"name":"LeftKneeSupport","parent":"LeftUpperLeg","at":"LeftLowerLeg","fraction":0.5},{"name":"RightKneeSupport","parent":"RightUpperLeg","at":"RightLowerLeg","fraction":0.5}]
hs=[float(x) for x in sys.argv[1:]] or [0.08,0.12,0.16]
for h in hs:
    tag="kh%d"%int(h*1000); W2,nm=scheme(h); np.savez(M+r"\W_%s.npz"%tag,W=W2,names=np.array(nm))
    import os; os.makedirs(M+r"\lp_render_%s"%tag,exist_ok=True)
    spec={"blend":S+r"\ship\lord-z-asm-v5i-ship-z2e.blend","out_json":M+r"\lp_%s.json"%tag,"poses":poses,"weights_npz":M+r"\W_%s.npz"%tag,"helpers":helpers,"render_dir":M+r"\lp_render_%s"%tag}
    json.dump(spec,open(M+r"\lp_spec3.json","w")); r=run(None,M+r"\legpose.py",[M+r"\lp_spec3.json"],"legpose "+tag,factory=True)
    res=json.load(open(spec["out_json"]))
    for p in res["poses"]: print(tag,p["pose"],"rad p05 %.2f area p95/p99/max %.2f/%.2f/%.2f clip %.3f"%(p["radius_ratio_p05"],p["area_ratio_p95"],p["area_ratio_p99"],p["area_ratio_max"],p["clip_body_frac"]))
