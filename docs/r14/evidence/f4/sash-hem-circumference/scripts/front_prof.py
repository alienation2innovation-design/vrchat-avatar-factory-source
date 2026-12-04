import numpy as np
P="C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
g=np.load(P+'/gen_reg.npz'); Xb,Yb,Zb,gold,Rg,u=[g[k] for k in ['Xb','Yb','Zb','gold','Rgen','u']]
YC=-0.0215
th=np.degrees(np.arctan2(Xb,-(Yb-YC))); r=np.hypot(Xb,Yb-YC)
for lo,hi in [(-8,8),(8,24),(-24,-8)]:
    m=(th>lo)&(th<hi)
    print('sector',lo,hi)
    for z in np.arange(1.004,1.05,0.002):
        mm=m&(Zb>=z)&(Zb<z+0.002)
        if mm.sum()<3: print('%.3f n=%d'%(z,mm.sum()));continue
        print('%.3f n=%3d rmax=%.4f rmed=%.4f Rgen=%.3f'%(z,mm.sum(),r[mm].max(),np.median(r[mm]),Rg[mm].mean()))
