import numpy as np, json
P="C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
g=np.load(P+'/gen_reg.npz'); Xb,Yb,Zb,gold,Rg=[g[k] for k in ['Xb','Yb','Zb','gold','Rgen']]
YC=-0.0215
th=np.degrees(np.arctan2(Xb,-(Yb-YC))); r=np.hypot(Xb,Yb-YC)
lm=json.load(open('C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4/trousers.derivation.json'))['registration']['landmarks']
out=[]
for s in range(36):
    lo=-90+10*s
    m=((th-lo)%360)<10
    e={'sector':s,'theta_lo':lo}
    # radial lip onset: 2mm bins, rmax; onset when rmax(z..z+4mm) - median(rmax over [z-14,z-6]mm) >= 8 mm
    zb=np.arange(0.95,1.16,0.002); rm=[]
    for z in zb:
        mm=m&(Zb>=z)&(Zb<z+0.002)
        rm.append(r[mm].max() if mm.sum()>=3 else np.nan)
    rm=np.array(rm); lip=None
    for i in range(8,len(zb)-3):
        ref=np.nanmedian(rm[i-7:i-3]) if np.isfinite(rm[i-7:i-3]).sum()>=2 else np.nan
        nxt=rm[i:i+3]
        if np.isfinite(ref) and np.isfinite(nxt).sum()>=2 and np.nanmin(nxt)-ref>=0.008:
            lip=float(zb[i]); break
    e['lip_onset_z_f4frame']=lip
    # topmost gold vertex (hem >= this where gold only lies below the hem)
    gm=m&gold&(Zb<1.14)
    e['gold_top_z']=float(Zb[gm].max()) if gm.any() else None
    out.append(e)
    print(s,lo,lip,None if e['gold_top_z'] is None else round(e['gold_top_z'],4))
json.dump(out,open(P+'/gen_sectors.json','w'))
