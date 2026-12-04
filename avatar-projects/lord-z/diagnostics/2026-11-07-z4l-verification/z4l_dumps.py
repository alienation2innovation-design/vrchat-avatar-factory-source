import json, numpy as np
from pathlib import Path
R=Path(r"C:/Projects/vrchat-avatar-factory/builds"); A=R/"_avatar"; U=R/"_unity"
print("== verify_angles per project vs override value")
import re
for p in sorted(U.glob("lord-z-ship-z4*")):
    a=A/p.name/"fx-spec.json"
    va=json.load(open(a)).get("verify_angles") if a.is_file() else None
    print(p.name,va)
g=json.load(open(A/"lord-z-ship-z4l/midraise/dump/geometry.json"))
piece=np.array(g["piece"]); host=np.array(g["host"]); n=g["vertices"]
def cmp(da,db,label):
    names=sorted(x.name for x in Path(db).glob("*_driven_V.f32"))
    print("==",label)
    for nm in names:
        fa=Path(da)/nm
        if not fa.is_file(): print(nm,"no parent"); continue
        a=np.fromfile(fa,dtype="<f4").reshape(-1,3); b=np.fromfile(Path(db)/nm,dtype="<f4").reshape(-1,3)
        d=np.linalg.norm(a-b,axis=1)*1000
        mask=np.ones(len(d),bool); mask[piece]=False
        out=[nm.replace("_driven_V.f32",""),"max %.4f mm"%d.max(),"piece max %.2f changed>0.01mm %d/%d"%(d[piece].max(),(d[piece]>0.01).sum(),len(piece)),"non-piece max %.4f n>0.01mm %d"%(d[mask].max(),(d[mask]>0.01).sum())]
        fb=Path(db)/nm.replace("_driven_V","_driven_body")
        if fb.is_file() and (Path(da)/fb.name).is_file():
            ba=np.fromfile(Path(da)/fb.name,dtype="<f4").reshape(-1,3); bb=np.fromfile(fb,dtype="<f4").reshape(-1,3)
            bd=np.linalg.norm(ba-bb,axis=1)*1000 if len(ba)==len(bb) else np.array([-1])
            out.append("body n=%d max %.5f mm"%(len(bb),bd.max()))
        print(" | ".join(out))
cmp(A/"lord-z-ship-z4i-fxdiag/before/dump",A/"lord-z-ship-z4l/midraise/dump","mid-raise: z4i own controller (diagnostic copy) vs z4l")
cmp(A/"lord-z-ship-z4i/regression/walk/dump",A/"lord-z-ship-z4l/regression/walk/dump","walk regression: z4i vs z4l")
print("== per pose garment guards")
def rows(f): return {r["pose"]:r for r in json.load(open(f))["poses"]}
pa=rows(A/"lord-z-ship-z4i/regression/walk/garment.json"); pb=rows(A/"lord-z-ship-z4l/regression/walk/garment.json")
print("walk poses",list(pb))
for k in pb:
    a,b=pa.get(k),pb[k]
    if a: print(k,"behind %.4f->%.4f behind_med %s->%s fold %s->%s stretch %.3f->%.3f inside %s->%s drive %s -> %s"%(a["piece"]["behind_host_fraction"],b["piece"]["behind_host_fraction"],a["piece"].get("behind_host_median_m"),b["piece"].get("behind_host_median_m"),a["piece"]["fold_overs"],b["piece"]["fold_overs"],a["piece"]["edge_stretch_max"],b["piece"]["edge_stretch_max"],a["host"].get("inside_body_fraction"),b["host"].get("inside_body_fraction"),a.get("driven_weights_over_0_5"),b.get("driven_weights_over_0_5")))
print(sorted(pb["w0"]["piece"]))
