import numpy as np, json
from PIL import Image
P="C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
IMG='assets/reference/lord-z/outfit-packs/void-pharaoh-v1/refined/B2_trousers.jpg'
a=np.asarray(Image.open(IMG).convert('RGB')).astype(int); ch=a.max(2)-a.min(2)
con=json.load(open('contracts/pipeline/b2-sheet-profile.json'))
fid=con['fiducials']; ppl=fid['px_per_leg_unit']; cuffF=fid['front_cuff_bottom_row']; cuffB,topB=fid['back_rows'][1],fid['back_rows'][0]; pplB=(cuffB-topB)/1.5
LEG=0.6668349719047546; ZC=0.165
SF,SB=551.5,1238.5
def edges(y,x0,x1):
    xs=np.where(ch[y,x0:x1]>6)[0]; return (xs.min()+x0,xs.max()+x0)
def half(R,view):
    if view=='front': y=int(round(cuffF-R*ppl)); x0,x1,ax=150,900,SF
    else: y=int(round(cuffB-R*pplB)); x0,x1,ax=900,1700,SB
    L=[];Rr=[]
    for yy in range(y-3,y+4):
        l,r=edges(yy,x0,x1); L.append(ax-l); Rr.append(r-ax)
    return float(np.median(L)),float(np.median(Rr)),y
# view ratio from total widths R .2-.5
rat=[]
for R in np.arange(0.2,0.52,0.02):
    lf,rf,_=half(R,'front'); lb,rb,_=half(R,'back'); rat.append((lb+rb)/(lf+rf))
ratio=float(np.mean(rat)); print('back/front width ratio R.2-.5 mean %.4f sd %.4f'%(ratio,np.std(rat)))
rows=[]
for R in np.arange(0.20,1.42,0.02):
    lf,rf,yf=half(R,'front'); lb,rb,yb=half(R,'back')
    r={'R':round(float(R),3),'z':ZC+R*LEG,'F_minus_x':lf,'F_plus_x':rf,'B_minus_x':rb/ratio,'B_plus_x':lb/ratio}
    r['asym_front_px']=lf-rf; r['asym_back_px']=r['B_minus_x']-r['B_plus_x']; r['xview_minus_x_px']=lf-r['B_minus_x']; r['xview_plus_x_px']=rf-r['B_plus_x']
    rows.append(r)
base=[r for r in rows if r['R']<=0.58]
sd_ab=float(np.std([r['asym_back_px'] for r in base])); sd_af=float(np.std([r['asym_front_px'] for r in base])); mu_ab=float(np.mean([r['asym_back_px'] for r in base])); mu_af=float(np.mean([r['asym_front_px'] for r in base]))
print('baseline (R<=0.58) asym_back mean %.2f sd %.2f ; asym_front mean %.2f sd %.2f'%(mu_ab,sd_ab,mu_af,sd_af))
pxm=ppl/LEG
print('R    z    Fx- Fx+ | Bx- Bx+ | asymF asymB | xview-x xview+x  (px; mm=px/%.1f)'%pxm)
for r in rows:
    print('%.2f %.3f %5.1f %5.1f | %5.1f %5.1f | %+5.1f %+5.1f | %+5.1f %+5.1f'%(r['R'],r['z'],r['F_minus_x'],r['F_plus_x'],r['B_minus_x'],r['B_plus_x'],r['asym_front_px'],r['asym_back_px'],r['xview_minus_x_px'],r['xview_plus_x_px']))
json.dump({'ratio':ratio,'baseline':{'asym_back_mean':mu_ab,'asym_back_sd':sd_ab,'asym_front_mean':mu_af,'asym_front_sd':sd_af},'rows':rows,'px_per_m':pxm},open(P+'/occl.json','w'))
