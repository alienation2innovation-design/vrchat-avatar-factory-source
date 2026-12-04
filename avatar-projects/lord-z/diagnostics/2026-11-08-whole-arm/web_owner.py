import sys, json
sys.path.insert(0, 'C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration')
import numpy as np
from pathlib import Path
from tools.phase import arm_weight_predict as AW
T = Path('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-motion-t1')
cap = AW.Capture(T); rest = cap.rest; tri = cap.tri
fr = cap.meta['body_frame']; up = np.array(fr['up']); fwd = np.array(fr['forward'])
def baked(p): return np.fromfile(T/'dump'/f'{p}_r0_baked.f32', dtype=np.float32).reshape(cap.n,3).astype(float)
def tri_area(P): return 0.5*np.linalg.norm(np.cross(P[tri[:,1]]-P[tri[:,0]], P[tri[:,2]]-P[tri[:,0]]),axis=1)
ar = tri_area(rest)
reg = AW.regions(cap)
out = {}
for side,t in (('Left','L'),('Right','R')):
    j = np.array(cap.rows['rest']['bones'][side+'UpperArm']); e=np.array(cap.rows['rest']['bones'][side+'LowerArm'])
    ax=(e-j)/np.linalg.norm(e-j); rel=rest-j; ta=rel@ax; rad=np.linalg.norm(rel-np.outer(ta,ax),axis=1)
    ua=cap.bone(side+'UpperArm')
    arm = (ta>0.06)&(ta<0.12)&(cap.W[:,ua]>0.9)
    R = np.median(rad[arm])
    web=set()
    for pose in (f'{t}_lat_e40',f'{t}_lat_e60',f'{t}_fwd_e45'):
        P=baked(pose); r=tri_area(P)/np.maximum(ar,1e-12)
        back = (np.linalg.norm(rel,axis=1)<0.16)&(-(rel@fwd)>0)&(rel@up<0.03)
        bad = back[tri].all(axis=1)&((r>2)|(r<0.5))
        web |= set(np.unique(tri[bad]).tolist())
    web=np.array(sorted(web))
    # UA weight on torso-surface vertices behind vs in front, by radial distance from the arm axis (outside the arm cylinder)
    torso = (np.linalg.norm(rel,axis=1)<0.18)&(ta<0.03)
    def prof(m):
        rows=[]
        for lo,hi in ((0,1.0),(1.0,1.5),(1.5,2.0),(2.0,2.5),(2.5,3.5)):
            mm=m&(rad>=lo*R)&(rad<hi*R)
            rows.append((f'{lo}-{hi}R', int(mm.sum()), round(float(cap.W[mm,ua].mean()),2) if mm.any() else None))
        return rows
    behind = torso&(-(rel@fwd)>0.03); front=torso&((rel@fwd)>0.03)
    print(side,'arm radius R=%.0f mm'%(R*1000))
    print('  UA weight by distance from arm axis, BACK  :',prof(behind))
    print('  UA weight by distance from arm axis, FRONT :',prof(front))
    print('  web verts',len(web),'radial/R median %.2f'%np.median(rad[web]/R),'range %.2f..%.2f'%((rad[web]/R).min(),(rad[web]/R).max()),
          'outside arm cylinder (>1.2R):',int((rad[web]>1.2*R).sum()), 'UA mean %.2f'%cap.W[web,ua].mean())
    out[side]=dict(R=R,web=web,j=j,ax=ax,rad=rad,ta=ta)
np.savez('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-web-cause/web.npz', **{s+'_web':out[s]['web'] for s in out})
# what the earlier experiments changed on the web vertices
def cap_ua(W0,s):
    W=W0.copy()
    for side,m in reg.items():
        j=np.array(cap.rows['rest']['bones'][side+'UpperArm']); rel=rest-j; d=np.linalg.norm(rel,axis=1)
        topfront=m&((rel@up>0)|(rel@fwd>0))&(rel@up>-0.02)
        ramp=np.clip(1-d/0.12,0,1); ramp=ramp*ramp*(3-2*ramp)
        ua=cap.bone(side+'UpperArm')
        for b in ('UpperChest',side+'Shoulder'):
            k=cap.bone(b); mv=W[topfront,k]*s*ramp[topfront]; W[topfront,k]-=mv; W[topfront,ua]+=mv
    return AW._limit4(W)
base=AW._limit4(cap.W)
for name,W in (('E1 cap_ua 0.25',cap_ua(cap.W,0.25)),('E1 cap_ua 0.5',cap_ua(cap.W,0.5)),('clavicle:1',AW.scheme(cap,'clavicle:1',reg)),('smooth:8',AW.scheme(cap,'smooth:8',reg))):
    for side in ('Left','Right'):
        w=out[side]['web']; ua=cap.bone(side+'UpperArm'); d=np.abs(W[w]-base[w]).sum(axis=1)
        print(f'{name:16s} {side}: web verts changed {int((d>1e-4).sum())}/{len(w)}, max |dW| {d.max():.3f}, UA mean {base[w,ua].mean():.2f} -> {W[w,ua].mean():.2f}')
