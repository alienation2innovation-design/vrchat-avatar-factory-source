import sys, json
sys.path.insert(0, 'C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration')
import numpy as np
from pathlib import Path
from tools.phase import arm_weight_predict as AW, arm_surface as AS
T = Path('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-motion-t1')
OUT = Path('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-web-cause'); OUT.mkdir(exist_ok=True)
cap = AW.Capture(T); rest = cap.rest
fr = cap.meta['body_frame']; up = np.array(fr['up']); fwd = np.array(fr['forward'])
W = cap.W.copy(); info={}
for side in ('Left','Right'):
    j=np.array(cap.rows['rest']['bones'][side+'UpperArm']); e=np.array(cap.rows['rest']['bones'][side+'LowerArm'])
    ax=(e-j)/np.linalg.norm(e-j); rel=rest-j; ta=rel@ax; rad=np.linalg.norm(rel-np.outer(ta,ax),axis=1)
    ua,sh,uc=cap.bone(side+'UpperArm'),cap.bone(side+'Shoulder'),cap.bone('UpperChest')
    R=np.median(rad[(ta>0.06)&(ta<0.12)&(cap.W[:,ua]>0.9)])
    sel=(np.linalg.norm(rel,axis=1)<0.18)&(ta<0.04)&(-(rel@fwd)>0.0)&(rad>1.1*R)&(W[:,ua]>0)
    x=np.clip((rad[sel]/R-1.1)/0.5,0,1); keep=1-x*x*(3-2*x)          # UA share kept: 1 at 1.1R, 0 at 1.6R and beyond (the front's own profile)
    mv=W[sel,ua]*(1-keep); tot=W[sel,sh]+W[sel,uc]
    fs=np.where(tot>0,W[sel,sh]/np.maximum(tot,1e-12),0.0)
    W[sel,ua]-=mv; W[sel,sh]+=mv*fs; W[sel,uc]+=mv*(1-fs)
    info[side]={'R_mm':round(R*1000,1),'vertices_changed':int((mv>1e-6).sum()),'ua_moved_mean':round(float(mv[mv>1e-6].mean()),3)}
W=AW._limit4(W)
changed=np.abs(W-AW._limit4(cap.W)).sum(axis=1)>1e-6
print(info,'total changed',int(changed.sum()))
poses=[p for p in cap.rows if (T/'dump'/f'{p}_r0_bonemats.f32').is_file()]
posb={p:cap.skin_fast(cap.W,p) for p in poses}; posc={p:cap.skin_fast(W,p) for p in poses}
print('bind max change mm %.4f, rest max change mm %.2f'%(np.abs(posc['bind']-posb['bind']).max()*1000, np.linalg.norm(posc['rest']-posb['rest'],axis=1).max()*1000))
sb=AS.analyse(T,0,positions=posb); sc=AS.analyse(T,0,positions=posc)
rows={}
for side,t in (('Left','L'),('Right','R')):
    for p in sorted(sb['sides'][side]['poses']):
        if not p.startswith(t+'_'): continue
        zb=sb['sides'][side]['poses'][p]['zones']; zc=sc['sides'][side]['poses'][p]['zones']
        f=lambda z:(z['back']['stretched']+z['back']['compressed'], z['back']['fold_edges'], sum(v['fold_edges'] for v in z.values()), z['under']['stretched']+z['under']['compressed'], z['top']['compressed'])
        rows[p]={'baseline':f(zb),'reassigned':f(zc)}
json.dump({'scope':'OFFLINE DIAGNOSTIC (counterfactual weights, never applied)','info':info,'columns':['back bad tris','back folds','all folds','under bad tris','top compressed'],'rows':rows},open(OUT/'counterfactual.json','w'),indent=1)
np.savez(OUT/'counterfactual_positions.npz', **{p:posc[p] for p in poses if p!='bind'})
np.save(OUT/'W_reassigned.npy', W)
for p,v in rows.items():
    if any(k in p for k in ('lat_e40','lat_e60','fwd_e45','fwd_e0','overhead','utwist','ftwist_p10','elbow90','lat_e20','return')):
        print(f'{p:32s} base {v["baseline"]}  reassigned {v["reassigned"]}')
