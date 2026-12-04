import sys, json, time, numpy as np
sys.path.insert(0,'.')
from tools.phase import s6t_landmarks as LM, s6_profile as PR, s6_shell as SH, s6_hybrid as HY, s6t_envelope as EV, s6t_shape as SHP, s6_garment_derive as S6
from tools.phase import silhouette as SIL
from tools.phase.s6t_run import body_parts, weld_map
B='C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/'
GEN='C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH/gen.npz'
OUT='C:/Users/developer/AppData/Local/Temp/claude/stage-trace/'
d=json.load(open(B+'pieces-f4/trousers.derivation.json')); R=d['registration']
params=d['profile']['params']; hy=R['hybrid']; A=R['anchors']
g=np.load(GEN); V,F=g['V'].astype(np.float64),g['F']
cx,cy=R['centre_src']; y0=R['y0']; zmin=R['zmin_src']
Va=LM.apply_piecewise(V,zmin,R['piecewise'],cx,cy,y0)
bd=np.load('C:/s/z1/lod-z2.npz'); BV,BF=bd['V'].astype(np.float64),bd['F']
parts=body_parts(); lm=R['landmarks']
W,inv,G=weld_map(Va,F)
keep,oinfo=SH.open_generation(W,G,A,None)
used0=np.unique(G[keep].reshape(-1))
tp0=SH.tail_profile(BV,parts['tail']); root_mask=np.zeros(len(BV),bool)
for z,x,y,rad in tp0:
    m_=(np.abs(BV[:,2]-z)<0.06)&(np.hypot(BV[:,0]-x,BV[:,1]-y)<rad+0.04); root_mask|=m_&(BV[:,2]>0.80)
pf=dict(parts); pf['torso']=parts['torso']&~root_mask; pf['thighs']=parts['thighs']&~root_mask
t=time.time(); model=PR.build(W[used0],BV,pf,params); print('model',time.time()-t,flush=True)
st={}
st['s0_raw']=W.copy()
Ws=PR.apply(W,model); st['s1_profilefit']=Ws.copy()
bo=HY.BodyOffset(BV,BF)
Ws,enf=HY.enforce_standoff(Ws,BV,BF,hy['off_m'],hy['z_full'],hy['z_zero'],bo=bo,snap=hy.get('snap'),eps=hy.get('eps',0)); st['s2_enforce_snap']=Ws.copy(); print(enf)
lc=hy['envelope']['layer_cap']
Ws,einfo=EV.cap_outer_standoff(Ws,bo,hy['envelope']['knots'],layer_cap=(lc['T0_m'],lc['z0'],lc['z1'])); st['s3_envelope_layercap']=Ws.copy(); print(einfo)
# tail port
tp=SH.tail_profile(BV,parts['tail']); C=Ws[G].mean(1)
d_port=np.full(len(G),np.inf)
for z,x,y,rad in tp:
    m=np.abs(C[:,2]-z)<0.006
    if m.any(): d_port[m]=np.minimum(d_port[m],np.linalg.norm(C[m,:2]-np.array([x,y]),axis=1)-(rad+0.003))
port=d_port<0
np.save(OUT+'keep_open.npy',keep); np.save(OUT+'port_dport.npy',port)
used_k=np.unique(G[keep&~port].reshape(-1))
SHP.Z_TOL_RAMP=tuple(R['shape_cfg'].get('tol_ramp',SHP.Z_TOL_RAMP))
T_=SHP.build_targets(np.round(np.arange(0.24,0.951,0.01),3),Ws[used_k],BV,parts,Va,lm['z_crotch'],lm['z_cuff'])
Ws2,si=SHP.shape_to_profile(Ws,T_,y0,z_out=(hy['z_zero'],hy['z_full'])); st['s4_shape']=Ws2.copy(); print('shape max',si['max_shift_mm'])
np.savez(OUT+'stages.npz',G=G,inv=inv,keep=keep,port=port,**st)
np.savez(OUT+'targets.npz',zs=T_['zs'],cur=T_['cur'],tgt=T_['tgt'],body=T_['body'],raw=T_['raw'],axis_x=T_['axis_x'])
print('done',time.time()-t)
