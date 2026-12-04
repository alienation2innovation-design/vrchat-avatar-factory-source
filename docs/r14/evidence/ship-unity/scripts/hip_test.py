import numpy as np, json, sys, os
from br import *
d=np.load(M+r"\gw_z2e.npz"); V,W,names=d["V"],d["W"].copy(),[str(n) for n in d["names"]]
n=3466
def ss(t): t=np.clip(t,0,1); return t*t*(3-2*t)
def scheme(frac_gain=1.0, knee_h=None, zlo=0.55, zhi=1.05):
    nm=names+["LeftHipSupport","RightHipSupport"]+(["LeftKneeSupport","RightKneeSupport"] if knee_h else [])
    W2=np.zeros((len(V),len(nm)),np.float32); W2[:,:W.shape[1]]=W; ix={k:nm.index(k) for k in nm}
    for side,sign in (("Left",1),("Right",-1)):
        m=(np.arange(len(V))<n)&(sign*V[:,0]>0.0)&(V[:,2]>=zlo)&(V[:,2]<zhi); idx=np.flatnonzero(m)
        wul=W[idx,ix[side+"UpperLeg"]]; whp=W[idx,ix["Hips"]]; s=wul+whp; q=np.where(s>1e-6,wul/np.maximum(s,1e-6),0)
        q=np.clip(q*frac_gain,0,1)
        W2[idx,ix["Hips"]]=s*np.clip(1-2*q,0,1); W2[idx,ix[side+"HipSupport"]]=s*(1-np.abs(2*q-1)); W2[idx,ix[side+"UpperLeg"]]=s*np.clip(2*q-1,0,1)
    if knee_h:
        zk=0.37; h=knee_h
        for side,sign in (("Left",1),("Right",-1)):
            m=(np.arange(len(V))<n)&(sign*V[:,0]>0.02)&(V[:,2]<0.62); idx=np.flatnonzero(m)
            a=np.clip(1-ss((V[m][:,2]-(zk-h))/(2*h)),0,1)
            W2[idx,:]=0; W2[idx,ix[side+"UpperLeg"]]=np.clip(1-2*a,0,1); W2[idx,ix[side+"KneeSupport"]]=1-np.abs(2*a-1); W2[idx,ix[side+"LowerLeg"]]=np.clip(2*a-1,0,1)
    return W2,nm
helpers_h=[{"name":"LeftHipSupport","parent":"Hips","at":"LeftUpperLeg","fraction":0.5},{"name":"RightHipSupport","parent":"Hips","at":"RightUpperLeg","fraction":0.5}]
helpers_k=[{"name":"LeftKneeSupport","parent":"LeftUpperLeg","at":"LeftLowerLeg","fraction":0.5},{"name":"RightKneeSupport","parent":"RightUpperLeg","at":"RightLowerLeg","fraction":0.5}]
poses=[["stand",0,0],["hip60",60,0],["hip90",90,0],["sit",90,90],["crouch",110,135]]
def go(tag,W2,nm,helpers,render=False):
    np.savez(M+r"\W_%s.npz"%tag,W=W2,names=np.array(nm)); spec={"blend":S+r"\ship\lord-z-asm-v5i-ship-z2e.blend","out_json":M+r"\lp_%s.json"%tag,"poses":poses,"weights_npz":M+r"\W_%s.npz"%tag,"helpers":helpers}
    if render: os.makedirs(M+r"\lp_render_%s"%tag,exist_ok=True); spec["render_dir"]=M+r"\lp_render_%s"%tag
    json.dump(spec,open(M+r"\lp_spec4.json","w")); run(None,M+r"\legpose.py",[M+r"\lp_spec4.json"],"legpose "+tag,factory=True)
    for p in json.load(open(spec["out_json"]))["poses"]:
        print(tag,p["pose"],"HIP area %.2f/%.2f/%.2f clip %.3f | LEG area %.2f/%.2f/%.2f clip %.3f rad_p05 %.2f"%(p["hip_area_p95"],p["hip_area_p99"],p["hip_area_max"],p["hip_clip_frac"],p["area_ratio_p95"],p["area_ratio_p99"],p["area_ratio_max"],p["clip_body_frac"],p["radius_ratio_p05"]))
for g in (1.0,):
    W2,nm=scheme(g); go("hs%d"%int(g*10),W2,nm,helpers_h)
W2,nm=scheme(1.0,knee_h=0.16); go("hk",W2,nm,helpers_h+helpers_k,render=True)
