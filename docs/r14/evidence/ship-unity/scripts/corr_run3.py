import numpy as np, json, sys
sys.path.insert(0, r"C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration")
from tools.phase import joint_correctives as JC, skin_opt as SO
M=r"C:\Users\developer\AppData\Local\Temp\claude\mission"
dd=np.load(M+r"\dump_corr.npz"); gw=np.load(M+r"\gw_z2e.npz")
bn=[str(x) for x in dd["bone_names"]]; names=[str(x) for x in gw["names"]]
W=gw["W"][:,[names.index(b) for b in bn]]; W=W/W.sum(1,keepdims=True)
V0=dd["V0"].astype(float); F0=dd["F0"]; mats=dd["mats"]; BV=dd["BV"].astype(float); BF=dd["BF"]; B0=dd["B0"].astype(float); pn=[str(x) for x in dd["pose_names"]]
NT=3466; tri=np.arange(len(V0))<NT; sm=JC.smoothstep; x,z=V0[:,0],V0[:,2]
def side_w(sign): return sm(sign*x/0.03)
def knee_zone(sign): return tri*side_w(sign)*sm((z-0.16)/0.12)*sm((0.72-z)/0.12)
def hip_zone(sign): return tri*side_w(sign)*sm((z-0.50)/0.14)*sm((1.06-z)/0.08)
ak=(float(sys.argv[1]),float(sys.argv[2])); ah=(float(sys.argv[3]),float(sys.argv[4]))
keys={}
for side,sign,L in (("L",1,"L"),("R",-1,"R")):
    keys["Knee90_"+L]=JC.slim_key(V0,F0,B0,BF,knee_zone(sign),alpha=ak[0]); keys["Knee135_"+L]=JC.slim_key(V0,F0,B0,BF,knee_zone(sign),alpha=ak[1])
    keys["Hip90_"+L]=JC.slim_key(V0,F0,B0,BF,hip_zone(sign),alpha=ah[0]); keys["Hip110_"+L]=JC.slim_key(V0,F0,B0,BF,hip_zone(sign),alpha=ah[1])
poses={"Knee90_L":"Lknee90","Knee135_L":"Lknee135","Knee90_R":"Rknee90","Knee135_R":"Rknee135","Hip90_L":"Lhip90","Hip110_L":"Lhip110","Hip90_R":"Rhip90","Hip110_R":"Rhip110"}
for k in list(keys):
    sign=1 if k.endswith("_L") else -1; zone=knee_zone(sign) if k.startswith("Knee") else hip_zone(sign); i=pn.index(poses[k])
    keys[k],nl=JC.lift_violators(V0,F0,W,mats[i],BV[i],BF,keys[k],zone); print("  lift",k,nl)
np.savez(M+r"\corr_keys_s.npz",**keys)
Ft=F0[np.all(F0<NT,axis=1)]
def area(V,F): t=V[F]; return np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)/2
a0=area(V0,Ft)
for pose,ks in (("knee90",["Knee90_L","Knee90_R"]),("hip90",["Hip90_L","Hip90_R"]),("sit",["Hip90_L","Hip90_R","Knee90_L","Knee90_R"]),("crouch",["Hip110_L","Hip110_R","Knee135_L","Knee135_R"])):
    i=pn.index(pose); tot=sum(keys[k] for k in ks)
    for lab,d in (("base",0*tot),("corr",tot)):
        P,_=SO.lbs(V0+d,W,mats[i][None]); r=area(P[0],Ft)/np.maximum(a0,1e-12); c=JC.clearance(P[0][:NT],BV[i],BF)
        print("%-7s %-5s area p95/p99/max %.2f/%.2f/%.2f  clip %.3f  clearance p5/median %.1f/%.1f mm"%(pose,lab,np.percentile(r,95),np.percentile(r,99),r.max(),(c<0).mean(),np.percentile(c,5)*1000,np.median(c)*1000))
print("rest displacement max mm",max(float(np.linalg.norm(v,axis=1).max()*1000) for v in keys.values()))
