import sys, json, numpy as np
from PIL import Image
OUT='C:/Users/developer/AppData/Local/Temp/claude/stage-trace/'
B='C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4/'
GEN='C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH/gen.npz'
g=np.load(GEN); UV=g['UV']; nV=len(g['V'])
tex=np.asarray(Image.open(B+'trousers_source_albedo.png').convert('RGB')).astype(float)
h,w,_=tex.shape; print(tex.shape)
px=tex[np.clip(((1-UV[:,1])*(h-1)).astype(int),0,h-1),np.clip((UV[:,0]*(w-1)).astype(int),0,w-1)]
R,G_,Bc=px[:,0],px[:,1],px[:,2]
gold=(R>G_+8)&(G_>Bc+15)&(R>90)   # warm/yellow: R>G>B
print('gold verts',gold.sum(),'of',nV)
Z=np.load(OUT+'stages.npz'); inv=Z['inv']; Gf=Z['G']; keep=Z['keep']&~Z['port']
used=np.zeros(nV,bool); used[np.unique(g['F'][keep].reshape(-1))]=True
st=['s0_raw','s1_profilefit','s2_enforce_snap','s3_envelope_layercap','s4_shape']
P={n:Z[n][inv] for n in st}
# faces-based trim: face is gold if >=2 verts gold; restrict region z 0.5-1.02
zc=P['s0_raw'][:,2]
for nm,m in [('gold',gold&used),('non-gold',(~gold)&used)]:
    for lo,hi in [(0.5,0.8),(0.8,0.83),(0.83,1.02)]:
        mm=m&(zc>=lo)&(zc<hi)
        row=[]
        for a,b in zip(st[:-1],st[1:]):
            d=np.linalg.norm(P[b][mm]-P[a][mm],axis=1)*1000; row.append('%s p50=%.1f p95=%.1f max=%.1f'%(b[:6],np.median(d),np.percentile(d,95),d.max()))
        print(nm,lo,hi,mm.sum(),'|',' | '.join(row))
# displacement raw->final-source, and local gradient scrambling: neighbour spread. compare displacement field smoothness: for gold verts, std of displacement among vertices within 5mm (raw space)
from scipy.spatial import cKDTree
mm=np.flatnonzero(used&(zc>0.5)&(zc<1.02))
d_tot=P['s4_shape']-P['s0_raw']
tr=cKDTree(P['s0_raw'][mm]); sub=mm[::7]
nb=tr.query_ball_point(P['s0_raw'][sub],0.005)
dd=[np.linalg.norm(d_tot[mm[ix]]-d_tot[i],axis=1).max()*1000 if len(ix)>1 else 0 for i,ix in zip(sub,nb)]
dd=np.array(dd); gs=gold[sub]
print('displacement discontinuity within 5mm raw neighbourhood (max |dd|, mm): gold p50 %.1f p95 %.1f | non-gold p50 %.1f p95 %.1f'%(np.median(dd[gs]),np.percentile(dd[gs],95),np.median(dd[~gs]),np.percentile(dd[~gs],95)))
for a,b in zip(st[:-1],st[1:]):
    d_=P[b]-P[a]; dd=np.array([np.linalg.norm(d_[mm[ix]]-d_[i],axis=1).max()*1000 if len(ix)>1 else 0 for i,ix in zip(sub,nb)])
    print('  stage',b,'neighbour-discontinuity gold p95 %.1f  non-gold p95 %.1f  gold p50 %.2f non-gold p50 %.2f'%(np.percentile(dd[gs],95),np.percentile(dd[~gs],95),np.median(dd[gs]),np.median(dd[~gs])))
