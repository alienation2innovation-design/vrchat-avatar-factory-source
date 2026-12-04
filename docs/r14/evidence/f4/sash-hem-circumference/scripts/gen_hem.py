import numpy as np, json
from scipy.spatial import cKDTree
P="C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
d=np.load(P+'/gen.npz'); V=d['V']; col=np.load(P+'/gen_vcol.npy').astype(int)
rec=json.load(open('C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4/trousers.derivation.json'))
r=rec['registration']; pw=r['piecewise']
cx,cy=r['centre_src']; zmin=r['zmin_src']; y0=r['y0']
u=V[:,2]-zmin
uu,zz,ss=np.array(pw['u']),np.array(pw['z']),np.array(pw['s_xy'])
s=np.interp(u,uu,ss)
Xb=(V[:,0]-cx)*s; Yb=(V[:,1]-cy)*s+y0; Zb=np.interp(u,uu,zz)
gold=((col[:,0]>110)&(col[:,0]-col[:,2]>35))
print('gold verts',gold.sum(),len(V))
Rgen=u/(0.667*(V[:,2].max()-zmin))   # R in leg units from generation proportions
np.savez(P+'/gen_reg.npz',Xb=Xb,Yb=Yb,Zb=Zb,gold=gold,Rgen=Rgen,u=u)
