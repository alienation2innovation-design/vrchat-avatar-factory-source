"""Counterfactual C (OFFLINE, never applied): the opposite direction of web_sheet.py's A/B -- the back-of-armpit skin is given MORE UpperArm ownership (torso share moved to UpperArm), fully up to 1.6R from the arm axis, fading to the
candidate's own weights at 2.4R.  Same capture, predictor, metrics and cameras as A/B."""
import sys, json
sys.path.insert(0, 'C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration')
import numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tools.phase import arm_weight_predict as AW, arm_surface as AS
sys.path.insert(0, str(Path(__file__).parent))
T = Path('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-motion-t1'); O = Path('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-web-cause')
cap = AW.Capture(T); rest = cap.rest; fwd = np.array(cap.meta['body_frame']['forward'])
W = cap.W.copy()
for side in ('Left', 'Right'):
    j=np.array(cap.rows['rest']['bones'][side+'UpperArm']); e=np.array(cap.rows['rest']['bones'][side+'LowerArm'])
    ax=(e-j)/np.linalg.norm(e-j); rel=rest-j; ta=rel@ax; rad=np.linalg.norm(rel-np.outer(ta,ax),axis=1)
    ua,sh,uc=cap.bone(side+'UpperArm'),cap.bone(side+'Shoulder'),cap.bone('UpperChest')
    R=np.median(rad[(ta>0.06)&(ta<0.12)&(cap.W[:,ua]>0.9)])
    sel=(np.linalg.norm(rel,axis=1)<0.18)&(ta<0.04)&(-(rel@fwd)>0.0)&(W[:,ua]>0)
    x=np.clip((rad[sel]/R-1.6)/0.8,0,1); g=1-x*x*(3-2*x)                      # 1 inside 1.6R ... 0 at 2.4R
    for b in (sh,uc):
        mv=W[sel,b]*g; W[sel,b]-=mv; W[sel,ua]+=mv
W=AW._limit4(W)
poses=[p for p in cap.rows if (T/'dump'/f'{p}_r0_bonemats.f32').is_file()]
b=AS.analyse(T,0,positions={p:cap.skin_fast(cap.W,p) for p in poses}); s=AS.analyse(T,0,positions={p:cap.skin_fast(W,p) for p in poses})
bad=lambda z:z['back']['stretched']+z['back']['compressed']; folds=lambda z:sum(v['fold_edges'] for v in z.values())
res={}
for p in ('L_lat_e40','L_lat_e60','R_lat_e60','L_fwd_e45','R_fwd_e45','L_fwd_e0','L_lat_e60_shmax','L_fwd_elbow90_utwist_p10'):
    sd='Left' if p[0]=='L' else 'Right'; zb=b['sides'][sd]['poses'][p]['zones']; zs=s['sides'][sd]['poses'][p]['zones']
    res[p]={'back_bad_tris':[bad(zb),bad(zs)],'all_folds':[folds(zb),folds(zs)]}; print(p,res[p])
json.dump({'scope':'OFFLINE DIAGNOSTIC counterfactual C (more UpperArm on the back-of-armpit skin), never applied','rows':res},open(O/'counterfactual_C.json','w'),indent=1)
import web_sheet as WS  # noqa: E402  (reuses its draw(); importing re-renders A/B identically)
cases=[('L_lat_e60','shoulderL_back34'),('L_fwd_e45','shoulderL_back34'),('R_lat_e60','shoulderR_back34'),('R_fwd_e45','shoulderR_back34')]
fig,axs=plt.subplots(2,4,figsize=(16.8,7),dpi=90)
for i,(pose,view) in enumerate(cases):
    WS.draw(axs[0,i],cap.skin_fast(cap.W,pose),pose,view); axs[0,i].set_title(f'{pose}: baseline (z4m weights)',fontsize=8)
    WS.draw(axs[1,i],cap.skin_fast(W,pose),pose,view); axs[1,i].set_title(f'{pose}: C more UpperArm on the web (offline, NOT applied)',fontsize=8)
fig.tight_layout(); fig.savefig(O/'web_cause_counterfactual_C.png'); plt.close(fig)
