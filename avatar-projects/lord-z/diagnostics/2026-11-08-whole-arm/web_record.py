import sys, json, hashlib
sys.path.insert(0, 'C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration')
import numpy as np
from pathlib import Path
from tools.phase import arm_weight_predict as AW
T = Path('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-motion-t1'); O=Path('C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/arm-web-cause')
cap=AW.Capture(T); rest=cap.rest; fr=cap.meta['body_frame']; up=np.array(fr['up']); fwd=np.array(fr['forward'])
web=np.load(O/'web.npz'); sides={}
for side in ('Left','Right'):
    w=web[side+'_web']; j=np.array(cap.rows['rest']['bones'][side+'UpperArm']); e=np.array(cap.rows['rest']['bones'][side+'LowerArm']); ax=(e-j)/np.linalg.norm(e-j)
    rel=rest[w]-j; ta=rel@ax; rad=np.linalg.norm(rel-np.outer(ta,ax),axis=1)
    ua=cap.bone(side+'UpperArm'); R=np.median(np.linalg.norm((rest-j)-np.outer((rest-j)@ax,ax),axis=1)[((rest-j)@ax>0.06)&((rest-j)@ax<0.12)&(cap.W[:,ua]>0.9)])
    infl={}
    for b in range(cap.nb):
        if cap.W[w,b].sum()>0: infl[cap.hum[b] or 'bone%d'%b]={'mean':round(float(cap.W[w,b].mean()),3),'vertices':int((cap.W[w,b]>0).sum())}
    u=cap.W[w,ua]
    sides[side]={'vertex_count':int(len(w)),'vertex_indices_renderer0':w.tolist(),
      'bone_influences':dict(sorted(infl.items(),key=lambda x:-x[1]['mean'])),
      'upperarm_weight_histogram':{'<0.2':int((u<0.2).sum()),'0.2-0.8':int(((u>=0.2)&(u<=0.8)).sum()),'>0.8':int((u>0.8).sum())},
      'rest_location_mm':{'behind_joint_median':round(float(np.median(-(rel@fwd)))*1000,1),'below_joint_median':round(float(np.median(-(rel@up)))*1000,1),'along_arm_median':round(float(np.median(ta))*1000,1),
                          'arm_radius_R':round(float(R)*1000,1),'distance_from_arm_axis_over_R_median':round(float(np.median(rad/R)),2),'outside_arm_cylinder_1p2R':int((rad>1.2*R).sum())}}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
ev=[O/'web_cause_counterfactual.png',O/'web_ua_ownership.png',O/'counterfactual.json']
json.dump({'sides':sides,'evidence':[{'path':p.as_posix(),'sha256':sha(p)} for p in ev]},open(O/'web_vertices.json','w'),indent=1)
for s,v in sides.items(): print(s,v['vertex_count'],list(v['bone_influences'].items())[:5],v['upperarm_weight_histogram'],v['rest_location_mm'])
