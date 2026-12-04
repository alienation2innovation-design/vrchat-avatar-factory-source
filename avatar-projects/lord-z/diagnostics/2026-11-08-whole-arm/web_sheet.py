import sys, json
sys.path.insert(0, 'C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration')
import numpy as np
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from tools.phase import arm_weight_predict as AW, arm_surface as AS
T = Path('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-motion-t1')
OUT = Path('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-web-cause')
cap = AW.Capture(T); rest=cap.rest
fr = cap.meta['body_frame']; fwd=np.array(fr['forward'])
web = np.load('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-web-cause/web.npz')
def reassign(lo, hi):
    W=cap.W.copy()
    for side in ('Left','Right'):
        j=np.array(cap.rows['rest']['bones'][side+'UpperArm']); e=np.array(cap.rows['rest']['bones'][side+'LowerArm'])
        ax=(e-j)/np.linalg.norm(e-j); rel=rest-j; ta=rel@ax; rad=np.linalg.norm(rel-np.outer(ta,ax),axis=1)
        ua,sh,uc=cap.bone(side+'UpperArm'),cap.bone(side+'Shoulder'),cap.bone('UpperChest')
        R=np.median(rad[(ta>0.06)&(ta<0.12)&(cap.W[:,ua]>0.9)])
        sel=(np.linalg.norm(rel,axis=1)<0.18)&(ta<0.04)&(-(rel@fwd)>0.0)&(rad>lo*R)&(W[:,ua]>0)
        x=np.clip((rad[sel]/R-lo)/(hi-lo),0,1); keep=1-x*x*(3-2*x)
        mv=W[sel,ua]*(1-keep); tot=W[sel,sh]+W[sel,uc]; fs=np.where(tot>0,W[sel,sh]/np.maximum(tot,1e-12),0.0)
        W[sel,ua]-=mv; W[sel,sh]+=mv*fs; W[sel,uc]+=mv*(1-fs)
    return AW._limit4(W)
Ws={'baseline (z4m weights)':cap.W,'A: back UpperArm share faded 1.1R-1.6R':reassign(1.1,1.6),'B: faded 1.0R-2.4R (wider)':reassign(1.0,2.4)}
def draw(ax,P,pose,view,hl=None,wcol=None):
    row=cap.rows[pose]; M=np.array(row['renders_world_to_clip']['%s_%s.png'%(pose,view)],float).reshape(4,4)
    H=np.c_[P,np.ones(len(P))]@M.T; ndc=H[:,:3]/H[:,3:4]; t=cap.tri
    keep=(np.abs(ndc[t][:,:,:2])<1.3).all(axis=(1,2))&(H[t][:,:,3]>0).all(axis=1); t=t[keep]
    nrm,_=AS._normals(P,t); cam=np.linalg.inv(M); eye=cam@np.array([0,0,-1.0,1.0]); eye=eye[:3]/eye[3]
    f=np.einsum('ij,ij->i',nrm,P[t].mean(axis=1)-eye)<0; t,nrm=t[f],nrm[f]
    L=np.array([0.35,0.6,0.7]);L/=np.linalg.norm(L); sh=0.35+0.65*np.clip(np.abs(nrm@L),0,1)
    o=np.argsort(-ndc[t][:,:,2].mean(axis=1))
    col=np.c_[0.62*sh,0.52*sh,0.80*sh]
    if wcol is not None:
        w=wcol[t].mean(axis=1); col=np.c_[sh*(0.3+0.7*w),sh*0.35,sh*(1-0.7*w)]
    if hl is not None:
        m=np.isin(t,hl).all(axis=1); col[m]=np.c_[0.95*sh[m],0.75*sh[m],0.1*sh[m]]
    ax.add_collection(PolyCollection(ndc[t][:,:,:2][o],facecolors=col[o],edgecolors='none'))
    ax.set_xlim(-1,1);ax.set_ylim(-1,1);ax.set_xticks([]);ax.set_yticks([])
cases=[('L_lat_e60','shoulderL_back34','Left'),('L_fwd_e45','shoulderL_back34','Left'),('R_lat_e60','shoulderR_back34','Right'),('R_fwd_e45','shoulderR_back34','Right'),('L_fwd_e0','shoulderL_back34','Left'),('L_lat_e60_shmax','shoulderL_back34','Left')]
fig,axs=plt.subplots(len(cases),4,figsize=(4*4.2,len(cases)*3.5),dpi=90)
for i,(pose,view,side) in enumerate(cases):
    P0=np.fromfile(T/'dump'/f'{pose}_r0_baked.f32',dtype=np.float32).reshape(cap.n,3).astype(float)
    draw(axs[i,0],P0,pose,view,hl=web[side+'_web']); axs[i,0].set_title(f'{pose} {view}\nUnity baked; web vertices yellow',fontsize=8)
    for k,(name,W) in enumerate(Ws.items()):
        P=cap.skin_fast(W,pose); draw(axs[i,k+1],P,pose,view); axs[i,k+1].set_title(f'{pose}: {name}\n(offline exact LBS, NOT applied)',fontsize=8)
fig.tight_layout(); fig.savefig(OUT/'web_cause_counterfactual.png'); plt.close(fig)
# rest ownership: UpperArm weight on the back at rest
fig,axs=plt.subplots(1,2,figsize=(9,4.2),dpi=100)
for k,(side,view) in enumerate((('Left','shoulderL_back34'),('Right','shoulderR_back34'))):
    w=cap.W[:,cap.bone(side+'UpperArm')]
    P=np.fromfile(T/'dump'/'rest_r0_baked.f32',dtype=np.float32).reshape(cap.n,3).astype(float)
    pose='%s_lat_e60'%side[0]
    draw(axs[k],cap.skin_fast(cap.W,pose),pose,view,wcol=w); axs[k].set_title(f'{side}: UpperArm weight (red=1, blue=0), shown at lat 60',fontsize=8)
fig.tight_layout(); fig.savefig(OUT/'web_ua_ownership.png'); plt.close(fig)
for name,W in Ws.items():
    if name.startswith('baseline'): continue
    poses=[p for p in cap.rows if (T/'dump'/f'{p}_r0_bonemats.f32').is_file()]
    pos={p:cap.skin_fast(W,p) for p in poses}; s=AS.analyse(T,0,positions=pos); pb={p:cap.skin_fast(cap.W,p) for p in poses}; b=AS.analyse(T,0,positions=pb)
    tot=lambda a,keyf:sum(keyf(a['sides'][sd]['poses'][p]['zones']) for sd in ('Left','Right') for p in a['sides'][sd]['poses'] if p.startswith(sd[0]+'_'))
    bad=lambda z:z['back']['stretched']+z['back']['compressed']; folds=lambda z:sum(v['fold_edges'] for v in z.values()); topc=lambda z:z['top']['compressed']
    print(name,'| back bad tris %d -> %d | all folds %d -> %d | top compressed %d -> %d | rest max move %.2f mm'%(tot(b,bad),tot(s,bad),tot(b,folds),tot(s,folds),tot(b,topc),tot(s,topc),np.linalg.norm(pos['rest']-cap.rest,axis=1).max()*1000))
    for p in ('L_lat_e60','R_lat_e60','L_fwd_e45','R_fwd_e45','L_fwd_e0','L_lat_e60_shmax','L_fwd_elbow90_utwist_p10'):
        sd='Left' if p[0]=='L' else 'Right'; zb=b['sides'][sd]['poses'][p]['zones']; zs=s['sides'][sd]['poses'][p]['zones']
        print('   %-26s back bad %3d->%3d folds %3d->%3d'%(p,bad(zb),bad(zs),folds(zb),folds(zs)))
