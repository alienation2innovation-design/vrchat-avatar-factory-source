import sys, json, time
LIM=float(sys.argv[1])
sys.argv=['x','C:/Users/developer/AppData/Local/Temp/claude/cycle3/m14_artifacts.pkl','/dev/null']
sys.path.insert(0,'docs/r14/evidence/f4/support-trace'); sys.path.insert(0,'.')
import numpy as np
import proposal_local_validate as PV
T=PV.T; import tools.phase.s6_refit as RF
orig=RF.refine_worst
RF.refine_worst=lambda *a,**k: orig(*a,**{**k,'limit_mm':LIM})
t0=time.time()
loV,loF,cen0,corr,md_hi,topo=T.retopologise(PV.hV,PV.hF,PV.P['budget'],PV.BV,PV.BF,PV.parts,t0)
loV,loF,n=T.refine_notch_edges(loV,loF,PV.parts,PV.BV,md_hi)
PV.loV0,PV.loF=loV,loF
d=PV.run('WIRED')
print('RESULT',LIM,json.dumps({'tris':len(loF),'retopo_fid_p95':round(corr['p95_mm'],2),'retopo_fid_max':round(corr['max_mm'],2),**{k:d.get(k) for k in ('post_fit_refused','T9_net_max_mm','T4_required_push_mm','T5','T15','clearance_min_mm_vertices','T3_rim_clearance_mm','integrity_max_edge_stretch','integrity_min_area_ratio')}},default=float),flush=True)
