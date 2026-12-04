import numpy as np, json
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
P="C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
IMG='assets/reference/lord-z/outfit-packs/void-pharaoh-v1/refined/B2_trousers.jpg'
im0=Image.open(IMG).convert('RGB'); im=np.asarray(im0).astype(float); L=im.mean(2)
guess={'front':[(462,110),(470,113),(480,118),(490,123),(500,128),(510,133),(520,139),(530,144),(540,148),(560,151),(580,152),(600,151),(620,146),(640,134),(650,129),(660,124),(680,116),(690,110),(700,102)],
       'back':[(1250,121),(1270,118),(1290,113),(1310,108),(1330,103)]}
res={}
for view,pts in guess.items():
    xs=np.array([p[0] for p in pts]); ys=np.array([p[1] for p in pts])
    out=[]
    for x in range(xs.min(),xs.max()+1,2):
        yg=np.interp(x,xs,ys)
        col=L[:,x-2:x+3].mean(1); s=gaussian_filter1d(col,1.2); g=np.gradient(s)
        lo,hi=int(round(yg-6)),int(round(yg+6))
        i=lo+int(np.argmin(g[lo:hi]))
        out.append((x,i,float(yg),float(g[i])))
    res[view]=out
json.dump(res,open(P+'/hem_sheet_trace.json','w'))
ov=im0.copy(); d=ImageDraw.Draw(ov)
for view,out in res.items():
    for x,i,yg,gg in out:
        d.point((x,i),fill=(255,0,0)); d.point((x,round(yg)),fill=(255,255,0))
ov.crop((440,80,730,180)).resize((1450,500),Image.NEAREST).save(P+'/hem_overlay_front2.png')
