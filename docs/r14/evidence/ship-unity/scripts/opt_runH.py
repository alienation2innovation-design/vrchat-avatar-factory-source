import numpy as np, json, sys, time
sys.path.insert(0, r"C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration")
from tools.phase import skin_opt as SO
M=r"C:\Users\developer\AppData\Local\Temp\claude\mission"
dd=np.load(M+r"\dump_z2e_H.npz"); gw=np.load(M+r"\gw_z2e.npz")
bn=[str(x) for x in dd["bone_names"]]; names=[str(x) for x in gw["names"]]
Wg=gw["W"]/gw["W"].sum(1,keepdims=True)
W_all=np.zeros((Wg.shape[0],len(bn)),np.float32)
for j,nm in enumerate(names): W_all[:,bn.index(nm)]=Wg[:,j]
V0=dd["V0"].astype(float); F0=dd["F0"]; mats=dd["mats"]; BV=dd["BV"].astype(float); BF=dd["BF"]
NT=3466; tmask=np.arange(len(V0))<NT
Ft=F0[np.all(F0<NT,axis=1)]
free=(V0[:NT,2]>0.12)&(V0[:NT,2]<1.05)
core=("Hips","Spine","LeftUpperLeg","LeftLowerLeg","RightUpperLeg","RightLowerLeg","LeftFoot","RightFoot")
helpers=[b for b in bn if "Support" in b]
S=[bn.index(k) for k in core+tuple(helpers)]
args=dict(w_stretch=1.0,w_clip=float(sys.argv[1]),w_smooth=float(sys.argv[2]),w_prox=float(sys.argv[3]),iters=int(sys.argv[4]),max_step=0.05)
tag=sys.argv[5]
base=SO.pose_metrics(V0[:NT],Ft,W_all[:NT],mats,BV,free)
t=time.time(); Wn,rep=SO.optimise(V0[:NT],Ft,W_all[:NT],mats,BV,BF,free,S,**args); print("opt %.0fs"%(time.time()-t),[(h['iter'],round(h['E'],1),round(h['stretch'],1),round(h['clip'],1)) for h in rep['history']][::4])
Wn=SO.top4(Wn); new=SO.pose_metrics(V0[:NT],Ft,Wn,mats,BV,free)
for i,p in enumerate([str(x) for x in dd["pose_names"]]): print("%-14s %.2f/%.2f/%.2f -> %.2f/%.2f/%.2f"%(p,base[i]["area_p95"],base[i]["area_p99"],base[i]["area_max"],new[i]["area_p95"],new[i]["area_p99"],new[i]["area_max"]))
used=(Wn[:,[bn.index(h) for h in helpers]].sum(1)>0.01).sum(); print("vertices using helpers:",used)
Wfull=W_all.copy(); Wfull[:NT]=Wn
np.savez(M+r"\W_%s.npz"%tag,W=Wfull,names=np.array(bn))
