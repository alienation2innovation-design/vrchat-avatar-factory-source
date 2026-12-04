import numpy as np, json
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
d=np.load("body_z2e.npz"); V=d["V"]; F=d["F"]; UVL=d["UVL"].reshape(-1,3,2)
A=np.asarray(Image.open(r"C:\Projects\vrchat-avatar-factory\builds\_work\base-v1\clothing-ready\ship\textures-r3\albedo-SW2.png").convert("RGB")).astype(int)
H,Wt=A.shape[:2]
cen=V[F].mean(1)
# UV occupancy (all faces)
occ=Image.new("L",(Wt,H),0); dr=ImageDraw.Draw(occ)
for t in UVL: dr.polygon([(float(u*Wt),float((1-v)*H)) for u,v in t],fill=255)
occ=np.asarray(occ)>0
free=~ndi.binary_dilation(occ,iterations=8)
lab,n=ndi.label(free); sizes=ndi.sum(free,lab,range(1,n+1)); print("free regions",n,"largest",sorted(sizes)[-3:])
# a 64x64 free block
dist=ndi.distance_transform_edt(free); y,x=np.unravel_index(dist.argmax(),dist.shape); print("most free pixel",x,y,"radius",dist.max())
out={"free_block_center_px":[int(x),int(y)],"free_radius_px":float(dist.max())}
res={}
for side,name in ((1,"L"),(-1,"R")):
    m=(np.sign(cen[:,0])==side)&(np.abs(cen[:,0]-side*0.062)<0.03)&(np.abs(cen[:,2]-1.602)<0.025)&(cen[:,1]<-0.1)
    fi=np.flatnonzero(m)
    # keep faces in the island whose UV is near the median (single island)
    u=UVL[fi].mean(1); med=np.median(u,0); keep=np.linalg.norm(u-med,axis=1)<0.03; fi=fi[keep]
    isl=Image.new("L",(Wt,H),0); dr=ImageDraw.Draw(isl)
    for f in fi: dr.polygon([(float(a*Wt),float((1-b)*H)) for a,b in UVL[f]],fill=255)
    isl=np.asarray(isl)>0
    R,G,B=A[...,0],A[...,1],A[...,2]
    green=(G>R+20)&(G>B+60)&isl
    lab,nn=ndi.label(ndi.binary_dilation(green,iterations=1)); 
    # largest green component
    sz=ndi.sum(green,lab,range(1,nn+1)); gi=1+int(np.argmax(sz)); gmask=(lab==gi)&green
    hull=ndi.binary_closing(ndi.binary_fill_holes(ndi.binary_dilation(gmask,iterations=3)),iterations=6)
    dark=(A.sum(2)<200)&isl
    pupil=dark&ndi.binary_fill_holes(ndi.binary_closing(gmask,iterations=5))&~gmask
    outline=dark&~pupil&ndi.binary_dilation(hull,iterations=8)
    ys,xs=np.nonzero(gmask); print(name,"faces",len(fi),"green px",gmask.sum(),"pupil px",pupil.sum(),"outline px",outline.sum(),"bbox",xs.min(),xs.max(),ys.min(),ys.max())
    res[name]={"faces":fi.tolist(),"green":int(gmask.sum()),"pupil":int(pupil.sum()),"outline":int(outline.sum())}
    np.savez(f"eye_masks_{name}.npz",green=gmask,pupil=pupil,outline=outline,isl=isl,faces=fi)
    x0,x1=xs.min()-14,xs.max()+14; y0,y1=ys.min()-14,ys.max()+14
    vis=A[y0:y1,x0:x1].astype(np.uint8).copy()
    vis[pupil[y0:y1,x0:x1]]=[255,0,0]; vis[outline[y0:y1,x0:x1]]=[0,0,255]
    Image.fromarray(np.concatenate([A[y0:y1,x0:x1].astype(np.uint8),vis],axis=1)).resize(((x1-x0)*2*8,(y1-y0)*8),Image.NEAREST).save(f"eye_mask_{name}.png")
json.dump(out,open("eye_free.json","w"))
