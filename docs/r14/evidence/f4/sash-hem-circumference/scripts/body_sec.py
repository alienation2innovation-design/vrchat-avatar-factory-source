import numpy as np, trimesh, json
P="C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
d=np.load('C:/s/z1/lod-z2.npz'); V=d['V'].astype(float);F=d['F']
m=trimesh.Trimesh(V,F,process=False)
def torso_loop(z):
    s=m.section(plane_origin=[0,0,z],plane_normal=[0,0,1])
    best=None
    for pl in s.discrete:
        p=pl[:,:2]
        if p[:,0].max()-p[:,0].min()>0.8: continue
        if abs(p[:,0].mean())>0.1: continue
        if best is None or len(p)>len(best): best=p
    return best
out={}
for z in np.arange(0.80,1.20,0.005):
    p=torso_loop(z)
    if p is None: continue
    out['%.3f'%z]=p.tolist()
json.dump(out,open(P+'/body_sections.json','w'))
for z in [0.9,0.95,1.0,1.04,1.065,1.1,1.16]:
    p=np.array(out['%.3f'%(round(z/0.005)*0.005)]); print(z,'x',p[:,0].min().round(3),p[:,0].max().round(3),'y',p[:,1].min().round(3),p[:,1].max().round(3), 'cen',((p.min(0)+p.max(0))/2).round(4))
