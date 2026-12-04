import sys, json, numpy as np
sys.path.insert(0,'.')
from tools.phase import silhouette as SIL, s6t_landmarks as LM, b2_sheet_profile as SH
from tools.phase.s6t_run import body_parts
B='C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/'
GEN='C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH/gen.npz'
OUT='C:/Users/developer/AppData/Local/Temp/claude/stage-trace/'
def rec(p): return json.load(open(B+p+'/trousers.derivation.json'))
r4=rec('pieces-f4'); R=r4['registration']
zs=np.round(np.arange(0.50,1.0657,0.005),4); zs=np.append(zs,1.0656)
g=np.load(GEN); gV,gF=g['V'].astype(np.float64),g['F']
cx,cy=R['centre_src']; Va=LM.apply_piecewise(gV,R['zmin_src'],R['piecewise'],cx,cy,R['y0'])
bd=np.load('C:/s/z1/lod-z2.npz'); BV,BF=bd['V'].astype(np.float64),bd['F']
parts=body_parts(); keep=np.zeros(len(BV),bool)
for n in ("thighs","lower-legs","torso"): keep|=parts[n]
bf=BF[keep[BF].all(1)]
res={}
def ext(name,V,F):
    e=SIL.slice_extents(V,F,zs,0.32); res[name]={'xmax':e['xmax'].tolist(),'xmin':e['xmin'].tolist(),'ymax':e['ymax'].tolist(),'ymin':e['ymin'].tolist()}
    print(name,flush=True)
ext('raw_registered',Va,gF)
for nm,f in [('f4_source','pieces-f4/trousers.source.npz'),('f4_prefit','pieces-f4/trousers.prefit.npz'),('f4_final','pieces-f4/trousers.npz'),('f3_final','pieces-f3/trousers.npz'),('f2_final','pieces-f2/trousers.npz')]:
    try:
        z=np.load(B+f); ext(nm,z['V'].astype(np.float64),z['F'])
    except Exception as ex: print(nm,'ERR',ex)
ext('body',BV,bf)
leg=R['landmarks']['z_crotch']-R['landmarks']['z_cuff']
c=SH.load_contract(); hw,u=SH.sheet_at(c,(zs-R['landmarks']['z_cuff'])/leg)
res['sheet_hw']=(hw*leg).tolist(); res['sheet_tol']=(SH.tolerance_leg(c,hw,u)*leg).tolist()
res['zs']=zs.tolist(); res['leg']=leg
json.dump(res,open(OUT+'profiles.json','w'),newline='\n') if False else None
with open(OUT+'profiles.json','w',newline='\n') as fh: json.dump(res,fh)
