import numpy as np, json
from PIL import Image
from scipy import ndimage as ndi
d=np.load("body_z2e.npz"); V=d["V"]; F=d["F"]; UVL=d["UVL"].reshape(-1,3,2)
A=np.asarray(Image.open(r"C:\Projects\vrchat-avatar-factory\builds\_work\base-v1\clothing-ready\ship\textures-r3\albedo-SW2.png").convert("RGB")).astype(int)
H,Wt=A.shape[:2]; cen=V[F].mean(1); out={}
for name,side in (("L",1),("R",-1)):
    z=np.load(f"eye_masks_{name}.npz"); green,pupil,outline,isl,faces=z["green"],z["pupil"],z["outline"],z["isl"],z["faces"]
    hull=ndi.binary_dilation(green|outline|pupil,iterations=3)
    # per face: fraction of its UV triangle samples inside the mask (centroid + 3 vertices pulled toward centroid)
    sel=[]
    for f in faces:
        t=UVL[f]; c=t.mean(0); pts=[c]+[c+(p-c)*0.6 for p in t]
        hit=0
        for p in pts:
            x=int(p[0]*Wt); y=int((1-p[1])*H)
            hit+=bool(hull[min(max(y,0),H-1),min(max(x,0),Wt-1)])
        if hit>=2: sel.append(int(f))
    sel=np.array(sel); c3=cen[sel].mean(0)
    print(name,"island faces",len(faces),"eye faces",len(sel),"center",c3.round(4),"x/z extent",np.ptp(cen[sel,0]).round(4),np.ptp(cen[sel,2]).round(4))
    # lid colour: skin pixels within 30px of the eye in the island, excluding the eye mask dilated
    ring=ndi.binary_dilation(hull,iterations=25)&~ndi.binary_dilation(hull,iterations=8)&isl
    skin=A[ring]; lid=skin.mean(0); print("  lid colour",lid.round(1),"from",ring.sum(),"px")
    out[name]={"faces":sel.tolist(),"center":c3.tolist(),"lid_rgb":lid.tolist(),"pupil_px":int(pupil.sum())}
json.dump(out,open("eye_prep.json","w"))
# 3D check render data: colour eye faces
