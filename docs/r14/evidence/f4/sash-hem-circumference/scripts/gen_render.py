import numpy as np
from PIL import Image, ImageDraw
P="C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
d=np.load(P+'/gen.npz'); V,F,UV=d['V'],d['F'],d['UV']
tex=np.asarray(Image.open(P+'/gen_tex.png')).astype(np.uint8)
H,W=tex.shape[:2]
u=np.clip((UV[:,0]%1.0)*W,0,W-1).astype(int); v=np.clip((1-UV[:,1]%1.0)*H,0,H-1).astype(int)
col=tex[v,u]
np.save(P+'/gen_vcol.npy',col)
def render(view,sc,z0,z1,x0,x1,name):
    # view 'front': camera at -y looking +y; image right=+x. 'back': camera at +y; image right=-x. depth: nearer = smaller y for front
    zz=V[:,2]; xx=V[:,0] if view=='front' else -V[:,0]; dep=V[:,1] if view=='front' else -V[:,1]
    w=int((x1-x0)*sc); h=int((z1-z0)*sc)
    px=((xx-x0)*sc).astype(int); py=((z1-zz)*sc).astype(int)
    ok=(px>=0)&(px<w)&(py>=0)&(py<h)
    img=np.zeros((h,w,3),np.uint8)+40; zb=np.full((h,w),1e9)
    idx=np.where(ok)[0]; order=np.argsort(-dep[idx])  # far first
    idx=idx[order]
    img[py[idx],px[idx]]=col[idx]
    return img
for view in ['front','back']:
    img=render(view,700,-0.95,0.95,-0.55,0.55,view)
    im=Image.fromarray(img)
    dr=ImageDraw.Draw(im)
    for z in np.arange(-0.9,0.95,0.1):
        y=int((0.95-z)*700); dr.line([(0,y),(30,y)],fill=(255,255,0)); dr.text((32,y-5),'%.2f'%z,fill=(255,255,255))
    im.save(P+'/gen_%s.png'%view)
