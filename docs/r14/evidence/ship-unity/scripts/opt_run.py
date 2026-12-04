import numpy as np, json, sys, time
sys.path.insert(0, r"C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration")
from tools.phase import skin_opt as SO
M=r"C:\Users\developer\AppData\Local\Temp\claude\mission"
dd=np.load(M+r"\dump_z2e.npz"); gw=np.load(M+r"\gw_z2e.npz")
bn=[str(x) for x in dd["bone_names"]]; names=[str(x) for x in gw["names"]]
order=[names.index(b) for b in bn]; W_all=gw["W"][:,order]                      # columns in armature bone order
V0=dd["V0"].astype(float); F0=dd["F0"]; mats=dd["mats"]; BV=dd["BV"].astype(float); BF=dd["BF"]
NT=3466; tmask=np.arange(len(V0))<NT
Ft=F0[np.all(tmask[F0],axis=1)]
free=tmask&(V0[:,2]>0.12)&(V0[:,2]<1.05)
S=[bn.index(k) for k in ("Hips","Spine","LeftUpperLeg","LeftLowerLeg","RightUpperLeg","RightLowerLeg","LeftFoot","RightFoot")]
sub=np.flatnonzero(tmask)                                                         # work on the trouser vertices only (indices 0..NT-1 are the same)
V0t=V0[:NT]; W0t=W_all[:NT]/W_all[:NT].sum(1,keepdims=True); mt=mats; free_t=free[:NT]
base=SO.pose_metrics(V0t,Ft,W0t,mt,BV,free_t)
args=dict(w_stretch=float(sys.argv[1]) if len(sys.argv)>1 else 1.0, w_clip=float(sys.argv[2]) if len(sys.argv)>2 else 1.0, w_smooth=float(sys.argv[3]) if len(sys.argv)>3 else 0.05, w_prox=float(sys.argv[4]) if len(sys.argv)>4 else 0.02, iters=int(sys.argv[5]) if len(sys.argv)>5 else 250, max_step=float(sys.argv[7]) if len(sys.argv)>7 else 0.05)
t=time.time(); Wn,rep=SO.optimise(V0t,Ft,W0t,mt,BV,BF,free_t,S,**args); print("opt %.0fs"%(time.time()-t))
Wn=SO.top4(Wn)
new=SO.pose_metrics(V0t,Ft,Wn,mt,BV,free_t)
pn=[str(x) for x in dd["pose_names"]]
print("pose           area p95/p99/max  base -> opt")
for i,p in enumerate(pn): print("%-14s %.2f/%.2f/%.2f -> %.2f/%.2f/%.2f"%(p,base[i]["area_p95"],base[i]["area_p99"],base[i]["area_max"],new[i]["area_p95"],new[i]["area_p99"],new[i]["area_max"]))
print([(h['iter'],round(h['E'],1),round(h['stretch'],1),round(h['clip'],1)) for h in rep['history']][::3])
Wfull=W_all.copy(); Wfull[:NT]=Wn
tag=sys.argv[6] if len(sys.argv)>6 else "opt1"
np.savez(M+r"\W_%s.npz"%tag,W=Wfull,names=np.array(bn))
