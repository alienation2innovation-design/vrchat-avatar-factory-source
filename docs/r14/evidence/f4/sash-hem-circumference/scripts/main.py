import numpy as np, json, hashlib, math
P="C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
rec=json.load(open('C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4/trousers.derivation.json'))
lm=rec['registration']['landmarks']
ZC,ZCR,LEG=lm['z_cuff'],lm['z_crotch'],lm['leg_m']
RIM=lm['z_rim']; SASH_TOP=lm['sash_top_expected']; 
FLOOR=RIM-0.010; CEIL=SASH_TOP-0.040
con=json.load(open('contracts/pipeline/b2-sheet-profile.json'))
PPL_F=con['fiducials']['px_per_leg_unit']; CUFF_F=con['fiducials']['front_cuff_bottom_row']
CUFF_B,TOP_B=con['fiducials']['back_rows'][1],con['fiducials']['back_rows'][0]
PPL_B=(CUFF_B-TOP_B)/1.5
SLIT_F,SLIT_B=551.5,1238.5
PXM_F=PPL_F/LEG; VIEW_RATIO=0.967; PXM_B=PXM_F*VIEW_RATIO
A_S,B_S=0.18,0.14
def Rf(row): return (CUFF_F-row)/PPL_F
def Rb(row): return (CUFF_B-row)/PPL_B
def zR(R): return ZC+R*LEG
def theta_front(col):
    xb=(col-SLIT_F)/PXM_F; t=math.asin(max(-0.999,min(0.999,xb/A_S)))
    return math.degrees(math.atan2(xb,B_S*math.cos(t)))
def theta_back(col):
    xb=-(col-SLIT_B)/PXM_B; t=math.asin(max(-0.999,min(0.999,xb/A_S)))
    return (180-math.degrees(math.atan2(xb,B_S*math.cos(t))))%360
tr=json.load(open(P+'/hem_sheet_trace.json'))
pts=[]  # (theta, R, sigma_px, view, col, row, kind)
for x,i,yg,g in tr['front']:
    s=3 if 510<=x<=626 else 5
    pts.append((theta_front(x),Rf(i),s,'front',x,i,'sash_hem_green'))
for x,i,yg,g in tr['back']:
    pts.append((theta_back(x),Rb(i),3,'back',x,i,'sash_hem_green'))
for x,i in [(1240,113),(1200,108),(1160,111),(1140,117),(1120,128),(1100,140),(1085,155),(1076,168)]:
    pts.append((theta_back(x),Rb(i),6,'back',x,i,'sash_hem_green_hand_trim_top'))
flap=[(theta_back(x),Rb(i),6,'back',x,i,'flap_lower_edge') for x,i in [(1240,115),(1200,130),(1160,143),(1120,158),(1090,178),(1075,208)]]
pts_hem=[p for p in pts if p[6].startswith('sash_hem')]
def unwrap(t): return ((t+90)%360)-90   # range [-90,270)
arr=np.array([(unwrap(p[0]),p[1],p[2]) for p in pts_hem]); o=np.argsort(arr[:,0]); arr=arr[o]
print('theta coverage front: %.1f..%.1f ; back: %.1f..%.1f'%(arr[arr[:,0]<120][:,0].min(),arr[arr[:,0]<120][:,0].max(),arr[arr[:,0]>=85][:,0].min(),arr[arr[:,0]>=85][:,0].max()))
# per T13 sector
sec=[]
for s in range(36):
    lo=-90+10*s; hi=lo+10; c=lo+5
    tt=[unwrap(lo+(hi-lo)*u/10) for u in range(11)]
    m=(arr[:,0]>=lo-0.0)&(arr[:,0]<hi)
    # interpolate within each contiguous group: use points inside + linear interp across gaps < 8 deg
    sub=arr[m]
    entry={'sector':s,'theta_lo':lo,'theta_hi':hi,'theta_c':c%360 if c%360<=180 else c%360-360,'n_pts':int(m.sum())}
    if m.sum()>=1:
        R=sub[:,1]; entry.update({'R_mean':float(R.mean()),'R_max':float(R.max()),'R_min':float(R.min()),'sigma_trace_R':float(np.sqrt(np.mean((sub[:,2]**2)))/PPL_F+0.0),'z_mean':zR(float(R.mean())),'z_max':zR(float(R.max()))})
        entry['theta_span_with_data']=[float(sub[:,0].min()),float(sub[:,0].max())]
        entry['coverage']='SHEET' if (sub[:,0].max()-sub[:,0].min())>=5 else 'SHEET_PARTIAL'
    else:
        entry['coverage']='NONE'
    sec.append(entry)
for e in sec: print(e['sector'],e['theta_lo'],e['coverage'],e.get('n_pts'),None if 'R_mean' not in e else (round(e['R_mean'],3),round(e['z_mean'],4),round(e['z_max'],4)))
json.dump({'sec':sec,'pts':[list(map(lambda v: v if not isinstance(v,(np.floating,)) else float(v),p)) for p in pts]+[list(p) for p in flap]},open(P+'/sheet_sectors.json','w'))
