import json, re
from pathlib import Path
import numpy as np
A=Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar")
def rows(fs):
    o={}
    for f in fs:
        for r in json.load(open(f))["poses"]:o.setdefault(r["pose"],r)
    return o
I=rows([A/"lord-z-ship-z4i/regression/walk/garment.json",A/"lord-z-ship-z4i-fxdiag/before/garment.json",A/"lord-z-ship-z4i/captures/stills/garment.json"])
M=rows([A/"lord-z-ship-z4m/verification/garment.json"])
print("pose | banner behind % z4i z4m | banner fold | banner stretch | trouser inside % | trouser >2x edges | trouser folds | trouser stretch max")
for p in M:
    a,b=I.get(p),M[p]
    if not a: print(p,"no z4i row",round(b["piece"]["behind_host_fraction"]*100,2)); continue
    print(f'{p:10s} {a["piece"]["behind_host_fraction"]*100:5.2f} {b["piece"]["behind_host_fraction"]*100:5.2f} | {a["piece"]["fold_overs"]} {b["piece"]["fold_overs"]} | {a["piece"]["edge_stretch_max"]:.3f} {b["piece"]["edge_stretch_max"]:.3f} | {a["host"].get("inside_body_fraction",0)*100:.2f} {b["host"].get("inside_body_fraction",0)*100:.2f} | {a["host"].get("edges_over_2x")} {b["host"].get("edges_over_2x")} | {a["host"].get("fold_overs")} {b["host"].get("fold_overs")} | {a["host"].get("edge_stretch_max",0):.2f} {b["host"].get("edge_stretch_max",0):.2f} | {b.get("driven_weights_over_0_5","")[:70]}')
ti=json.load(open(A/"lord-z-ship-z4i/motion-review/side/garment.json"))["transition"]; tm=json.load(open(A/"lord-z-ship-z4m/motion-review/side/garment.json"))["transition"]
w=range(60); bi=np.array([ti[i]["piece_behind_host_fraction"] for i in range(110)])*100; bm=np.array([tm[i]["piece_behind_host_fraction"] for i in range(110)])*100
print("walk mean behind z4i %.2f z4m %.2f max %.2f %.2f; frames>3%% %d %d; worse frames all %s; peak banner stretch %.3f %.3f; peak folds %d %d"%(bi[:60].mean(),bm[:60].mean(),bi[:60].max(),bm[:60].max(),(bi[:60]>3).sum(),(bm[:60]>3).sum(),[(i,round(bi[i],1),round(bm[i],1)) for i in range(110) if bm[i]>bi[i]+1e-6][:15],max(r["piece_edge_stretch_max"] for r in ti),max(r["piece_edge_stretch_max"] for r in tm),max(r["piece_fold_overs"] for r in ti),max(r["piece_fold_overs"] for r in tm)))
print("hip60 ramps",[(i,round(bi[i],1),round(bm[i],1)) for i in range(72,80)])
