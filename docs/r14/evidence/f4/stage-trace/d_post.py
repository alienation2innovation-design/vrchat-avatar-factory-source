import sys, json, numpy as np
sys.path.insert(0,'.')
from tools.phase import displacement as DP, s6t_run as RUN, s2_garment_derive as D_
OUT='C:/Users/developer/AppData/Local/Temp/claude/stage-trace/'
B='C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4/'
snaps={}
orig=DP.Ledger.step
def step(self,name,V):
    snaps[name+('' if name not in snaps else '_2')]=np.asarray(V,float).copy(); return orig(self,name,V)
DP.Ledger.step=step
d=json.load(open(B+'trousers.derivation.json')); reg=d['registration']
z=np.load(B+'trousers.prefit.npz'); loV,loF=z['V'].astype(np.float64),z['F']
bd=np.load('C:/s/z1/lod-z2.npz'); BV,BF=bd['V'].astype(np.float64),bd['F']
D_.install_robust_sign(); parts=RUN.body_parts()
V2,fit=RUN.run_post(loV,loF,BV,BF,parts,reg['hybrid'],{'z_band':reg['lobes_cut']['z_band']},reg['shape_cfg'])
fin=np.load(B+'trousers.npz')['V'].astype(np.float64)
from scipy.spatial import cKDTree
dd=cKDTree(fin).query(V2)[0]; print("replay vs saved final: max nearest-vertex dist mm",dd.max()*1000,"p99",np.percentile(dd,99)*1000,list(snaps))
np.savez(OUT+'post_snaps.npz',prefit=loV,F=loF,**snaps)
