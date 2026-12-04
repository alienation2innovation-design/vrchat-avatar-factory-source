import sys, json, numpy as np
sys.path.insert(0,'.')
from tools.phase import silhouette as SIL
OUT='C:/Users/developer/AppData/Local/Temp/claude/stage-trace/'
Z=np.load(OUT+'stages.npz'); G=Z['G']; keep=Z['keep']; port=Z['port']
Fk=G[keep&~port]
pr=json.load(open(OUT+'profiles.json')); zs=np.array(pr['zs'])
names=['s0_raw','s1_profilefit','s2_enforce_snap','s3_envelope_layercap','s4_shape']
ext={}
for n in names:
    e=SIL.slice_extents(Z[n],Fk,zs,0.32); ext[n]={k:v.tolist() for k,v in e.items()}; print(n,flush=True)
pr['replay']=ext
with open(OUT+'profiles_replay.json','w',newline='\n') as fh: json.dump(pr,fh)
# displacement per stage in band
used=np.unique(Fk.reshape(-1)); 
band=lambda P,lo,hi:(P[:,2]>=lo)&(P[:,2]<=hi)
rows=[]
for a,b in zip(names[:-1],names[1:]):
    d=Z[b]-Z[a]; 
    for lo,hi in [(0.78,0.795),(0.795,0.806),(0.806,0.815),(0.815,0.83),(0.83,0.86)]:
        m=np.zeros(len(d),bool); m[used]=True; m&=band(Z['s0_raw'],lo,hi)  # band by raw z... use z after previous
        m2=np.zeros(len(d),bool); m2[used]=True; m2&=band(Z[a],lo,hi)
        mm=m2
        rad=np.hypot(Z[a][:,0],Z[a][:,1]); 
        # outward lateral component: sign(x)*dx
        dx=np.sign(Z[a][:,0])*d[:,0]
        rows.append((b,lo,hi,int(mm.sum()),float(np.median(dx[mm])*1000),float(np.percentile(dx[mm],5)*1000),float(np.percentile(dx[mm],95)*1000),float(np.median(d[mm,2])*1000)))
print('stage band n median_dx_out p5 p95 median_dz (mm)')
for r in rows: print('%-22s %.3f-%.3f n=%6d  dx_med=%7.2f p5=%7.2f p95=%7.2f dz_med=%6.2f'%r)
json.dump(rows,open(OUT+'disp_rows.json','w'))
