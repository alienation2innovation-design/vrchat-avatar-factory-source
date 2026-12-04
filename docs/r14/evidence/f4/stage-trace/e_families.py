import sys, json, numpy as np
sys.path.insert(0,'.')
exec(open('C:/Users/developer/AppData/Local/Temp/claude/stage-trace/b_replay.py').read().split("st={}")[0])
P=model['params']; ms=model['models']
Vc=W.copy(); Vc[:,2]=np.clip(W[:,2],P['z_lo'],P['z_leg_hi']-1e-6)
Lf=PR._lookup(ms['L'],Vc); Rf=PR._lookup(ms['R'],Vc); w=np.clip((W[:,0]+0.02)/0.04,0,1)
legs=w[:,None]*Lf+(1-w)[:,None]*Rf
Vp=W.copy(); Vp[:,2]=np.clip(W[:,2],P['z_pel_lo'],P['z_hi']-1e-6)
pel=PR._lookup(ms['P'],Vp)
final=PR.apply(W,model)
used=np.zeros(len(W),bool); used[np.unique(G[keep].reshape(-1))]=True
def ext(X,z,win=0.002):
    m=used&(abs(W[:,2]-z)<win); return X[m][:,0].max()*1000, -X[m][:,0].min()*1000
print('z  raw | legs-family only | pelvis-family only | blended(s)')
for z in (0.78,0.79,0.795,0.80,0.805,0.81,0.815,0.82,0.825,0.83,0.84):
    s=np.clip((z-P['z_pel_lo'])/(P['z_leg_hi']-P['z_pel_lo']),0,1); s=s*s*(3-2*s)
    print('%.3f raw %6.1f | legs %6.1f | pelvis %6.1f | blend %6.1f  s=%.2f'%(z,ext(W,z)[0],ext(legs,z)[0],ext(pel,z)[0],ext(final,z)[0],s))
