import json, hashlib, numpy as np
from pathlib import Path
from tools.phase import cloth_measure as CM
A=Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar")
h=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]
print("same picture? z4i w0 side vs before lhip30 side", h(A/"lord-z-ship-z4i/regression/walk/w0_close_side.png"), h(A/"lord-z-ship-z4i-fxdiag/before-images/lhip30_close_side.png"))
print("before-images DONE",(A/"lord-z-ship-z4i-fxdiag/before-images/DONE.json").read_text()[:300]); print((A/"lord-z-ship-z4i-fxdiag/DIAGNOSTIC.json").read_text()[:500])
def poses(f): return {r["pose"]:r for r in json.load(open(f))["poses"]}
pa=poses(A/"lord-z-ship-z4i/captures/stills/garment.json"); pb=poses(A/"lord-z-ship-z4l/captures/stills/garment.json")
print("== stills (crouch, sit, hip90)")
for k in pb:
    if k in pa:
        x,y=pa[k],pb[k]
        print(k,"behind",round(x["piece"]["behind_host_fraction"],4),round(y["piece"]["behind_host_fraction"],4),"fold",x["piece"]["fold_overs"],y["piece"]["fold_overs"],"stretch",round(x["piece"]["edge_stretch_max"],3),round(y["piece"]["edge_stretch_max"],3),"inside",round(x["host"]["inside_body_fraction"],4),round(y["host"]["inside_body_fraction"],4),"|",x.get("driven_weights_over_0_5")==y.get("driven_weights_over_0_5"))
g=json.load(open(A/"lord-z-ship-z4l/midraise/dump/geometry.json"))
T=np.array(g["triangles"]).reshape(-1,3); ps=np.zeros(g["vertices"],bool); ps[np.array(g["piece"])]=True; tp=T[ps[T].all(1)]; piece=np.array(g["piece"])
e={}
for i,t in enumerate(tp):
    for a,b in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])): e.setdefault((min(a,b),max(a,b)),[]).append(i)
pairs=np.array([v for v in e.values() if len(v)==2])
def n(V):
    c=np.cross(V[tp[:,1]]-V[tp[:,0]],V[tp[:,2]]-V[tp[:,0]]);return c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-12)
R=np.fromfile(A/"lord-z-ship-z4l/midraise/dump/bind_V.f32",dtype="<f4").reshape(-1,3); nr=n(R); keep=(nr[pairs[:,0]]*nr[pairs[:,1]]).sum(1)>.9
def crease(V):
    m=n(V); ang=np.degrees(np.arccos(np.clip((m[pairs[keep,0]]*m[pairs[keep,1]]).sum(1),-1,1)));return ang
Di=A/"lord-z-ship-z4i-fxdiag/before/dump"; Dl=A/"lord-z-ship-z4l/midraise/dump"
print("== crease angle between triangles flat at rest: pose | z4i p99 max n>45 | z4l p99 max n>45 | banner tip standoff from its z4i position mm")
tip=np.where(ps&(R[:,1]<R[piece,1].min()+.03))[0]
for p in ["rest","w0","w1","w3","lhip20","lhip30","lhip45","lhip45k90","lhip60","rhip30","rhip45","rhip60"]:
    a=np.fromfile(Di/f"{p}_driven_V.f32",dtype="<f4").reshape(-1,3); b=np.fromfile(Dl/f"{p}_driven_V.f32",dtype="<f4").reshape(-1,3)
    ca,cb=crease(a),crease(b)
    print(p,"| %.1f %.1f %d | %.1f %.1f %d | tip %.1f mm, tip z %.3f -> %.3f"%(np.percentile(ca,99),ca.max(),(ca>45).sum(),np.percentile(cb,99),cb.max(),(cb>45).sum(),np.linalg.norm(a[tip]-b[tip],axis=1).max()*1000,a[tip,2].max(),b[tip,2].max()))
