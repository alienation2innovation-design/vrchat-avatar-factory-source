import numpy as np, json
SH='C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-s6t3/sash.npz'
d=np.load(SH); V=d['V'].astype(float)
YC=-0.0215
th=np.degrees(np.arctan2(V[:,0],-(V[:,1]-YC))); r=np.hypot(V[:,0],V[:,1]-YC)
print('z range',V[:,2].min(),V[:,2].max())
res=[]
for s in range(36):
    lo=-90+10*s; hi=lo+10
    m=((th-lo)%360)<10
    z=np.sort(V[m,2]); 
    if len(z)==0: res.append(None); continue
    # continuity from top
    zz=z[::-1]; cont=zz[0]
    for q in zz[1:]:
        if cont-q>0.01: break
        cont=q
    res.append((s,lo,float(z.min()),float(cont),int(m.sum())))
    print(s,'theta [%d,%d)'%(lo,hi),'min z %.3f  continuous-from-top %.3f  n=%d  rmax=%.3f'%(z.min(),cont,m.sum(),r[m].max()))
json.dump(res,open(P+'/built_hem.json','w'))
