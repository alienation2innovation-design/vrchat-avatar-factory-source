import numpy as np, json, math, hashlib
P="C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
exec(open(P+'/main.py').read().split("tr=json.load")[0])   # constants + helpers
S=json.load(open(P+'/sheet_sectors.json')); pts=S['pts']
GEN=json.load(open(P+'/gen_sectors.json'))
# ---- hem curve (green sash hem) as function of theta, interpolated across gaps < 30 deg ------------------------------------------------
hem=[p for p in pts if str(p[6]).startswith('sash_hem')]
def unwrap(t): return ((t+90)%360)-90
th=np.array([unwrap(p[0]) for p in hem]); R=np.array([p[1] for p in hem]); sg=np.array([p[2] for p in hem])
o=np.argsort(th); th,R,sg=th[o],R[o],sg[o]
def curve(t):
    """hem R at theta (deg, [-90,270)); returns (R, kind, sigma_px) ; kind MEASURED if a data point within 4 deg, INTERPOLATED if bracketed within 30 deg gap, else None"""
    d=np.abs(th-t)
    if d.min()<=4.0:
        j=np.argmin(d); return float(np.interp(t,th,R)),'MEASURED',float(sg[j])
    lo=th[th<=t]; hi=th[th>t]
    if len(lo) and len(hi) and hi.min()-lo.max()<=30:
        return float(np.interp(t,th,R)),'INTERPOLATED',8.0
    return None,'NONE',None
rows=[]
for s in range(36):
    lo=-90+10*s
    ts=np.linspace(lo+0.5,lo+9.5,10)
    cs=[curve(t) for t in ts]
    ok=[c for c in cs if c[0] is not None]
    e={'sector':s,'theta_lo':lo,'theta_hi':lo+10,'theta_centre':(lo+5+180)%360-180}
    if len(ok)>=7:
        Rv=np.array([c[0] for c in ok]); kinds=[c[1] for c in ok]
        e.update({'sheet_R_mean':float(Rv.mean()),'sheet_R_max':float(Rv.max()),'sheet_R_min':float(Rv.min()),'sheet_z_mean':zR(Rv.mean()),'sheet_z_max':zR(Rv.max()),
                  'sheet_kind':'MEASURED' if all(k=='MEASURED' for k in kinds) else 'INTERPOLATED','sigma_px':float(max(c[2] for c in ok))})
    else:
        e['sheet_kind']='NONE'
    g=GEN[s]
    e['gen_lip_z_f4frame']=g['lip_onset_z_f4frame']; e['gen_gold_top_z_f4frame']=g['gold_top_z']
    rows.append(e)
# ---- overlap at planar rim ------------------------------------------------------------------------------------------------------------------------------
for e in rows:
    if e['sheet_kind']!='NONE':
        e['overlap_planar_mean_mm']=(RIM-e['sheet_z_mean'])*1000; e['overlap_planar_T13_mm']=(RIM-e['sheet_z_max'])*1000   # T13 uses hem MAX in a sector
# ---- Monte Carlo ----------------------------------------------------------------------------------------------------------------------------------------
rng=np.random.default_rng(20261024); N=400000
SIG_ZC,SIG_ZCR=0.003,0.003
SIG_FID_R=5.0/PPL_F    # sheet fiducial rows +-5 px (contract row_uncertainty_px) : common to the whole profile
SIG_NAVEL=0.010
def mc(R_mean,sig_px,variant,sig_k):
    zc=rng.normal(ZC,SIG_ZC,N); zcr=rng.normal(ZCR,SIG_ZCR,N); leg=zcr-zc
    Rh=R_mean+rng.normal(0,sig_px/PPL_F,N)+rng.normal(0,SIG_FID_R,N)
    k=1.0 if variant=='A' else rng.normal(1.0,sig_k,N)
    zhem=zc+k*Rh*leg
    if variant=='A': zr=zc+1.34*leg+0.007
    elif variant=='B': zr=zc+k*1.34*leg+0.007
    else: zr=rng.normal(RIM-0.007,SIG_NAVEL,N)+0.007
    ov=(zr-zhem)*1000
    return ov
SCEN={'L1_pm3cm_is_95pct':0.0167,'L2_pm3cm_is_1sigma':0.033}
mcres={}
for e in rows:
    if e['sheet_kind']=='NONE': continue
    r={}
    for vname in ['A','B','C']:
        for sn,sk in SCEN.items():
            if vname=='A' and sn!='L1_pm3cm_is_95pct': continue
            ov=mc(e['sheet_R_mean'],e['sigma_px'],vname,sk)
            key=vname if vname=='A' else vname+'_'+sn.split('_')[0]
            r[key]={'mean_mm':float(ov.mean()),'sd_mm':float(ov.std()),'p05_mm':float(np.percentile(ov,5)),'p95_mm':float(np.percentile(ov,95)),'P_ge_20mm':float((ov>=20).mean())}
    e['mc']=r
# ---- analytic decomposition at centre and at a hip sector ----------------------------------------------------------------------------------------------
def analytic(Rh,sig_px,sk):
    leg=LEG
    # variant C: overlap = (navel+0.007) - (zc + k*Rh*leg)
    d={'zc': (1-Rh)*SIG_ZC, 'zcr': Rh*SIG_ZCR, 'k':Rh*leg*sk, 'Rh_trace':leg*sig_px/PPL_F, 'Rh_fid':leg*SIG_FID_R, 'navel':SIG_NAVEL}
    # note: dz_hem/dzc = 1-k*Rh ; /dzcr = k*Rh
    tot=math.sqrt(sum(v*v for v in d.values()))
    return {k:v*1000 for k,v in d.items()}, tot*1000
def analyticB(Rh,sig_px,sk):
    leg=LEG; dR=1.34-Rh
    d={'zc':(1-1.34 -(1-Rh))*SIG_ZC,'zcr':(1.34-Rh)*SIG_ZCR,'k':dR*leg*sk,'Rh_trace':leg*sig_px/PPL_F,'Rh_fid':leg*SIG_FID_R}
    tot=math.sqrt(sum(v*v for v in d.values()))
    return {k:v*1000 for k,v in d.items()},tot*1000
cent=[e for e in rows if e['sector']==9][0]
ana={}
for sn,sk in SCEN.items():
    ana[sn]={'C':analytic(cent['sheet_R_mean'],cent['sigma_px'],sk),'B':analyticB(cent['sheet_R_mean'],cent['sigma_px'],sk)}
print(json.dumps(ana,indent=1,default=float)[:1800])
json.dump({'rows':rows,'analytic_centre':ana,'constants':{'ZC':ZC,'ZCR':ZCR,'LEG':LEG,'RIM':RIM,'SASH_TOP':SASH_TOP,'FLOOR':FLOOR,'CEIL':CEIL}},open(P+'/final_rows.json','w'),default=float)
print('s  th_c  kind   R_mean  z_mean  z_max | planar overlap mean/T13(max) | A p05 | B_L1 p05 P20 | C_L1 mean sd p05 P20 | C_L2 p05 P20 | gen lip, gold')
for e in rows:
    if e['sheet_kind']=='NONE': print(e['sector'],e['theta_centre'],'NONE', 'gen lip',e['gen_lip_z_f4frame'],'gold',None if e['gen_gold_top_z_f4frame'] is None else round(e['gen_gold_top_z_f4frame'],3)); continue
    m=e['mc']
    print('%2d %5d %-12s %.3f %.4f %.4f | %6.1f %6.1f | %6.1f | %6.1f %.2f | %6.1f %5.1f %6.1f %.2f | %6.1f %.2f | %s %s'%(e['sector'],e['theta_centre'],e['sheet_kind'][:6],e['sheet_R_mean'],e['sheet_z_mean'],e['sheet_z_max'],e['overlap_planar_mean_mm'],e['overlap_planar_T13_mm'],m['A']['p05_mm'],m['B_L1']['p05_mm'],m['B_L1']['P_ge_20mm'],m['C_L1']['mean_mm'],m['C_L1']['sd_mm'],m['C_L1']['p05_mm'],m['C_L1']['P_ge_20mm'],m['C_L2']['p05_mm'],m['C_L2']['P_ge_20mm'],e['gen_lip_z_f4frame'],None if e['gen_gold_top_z_f4frame'] is None else round(e['gen_gold_top_z_f4frame'],3)))
