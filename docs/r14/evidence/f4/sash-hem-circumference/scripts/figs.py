import numpy as np, json, math, os
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P = "C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
OUT = 'docs/r14/evidence/f4/sash-hem-circumference'
os.makedirs(OUT, exist_ok=True)
IMG = 'assets/reference/lord-z/outfit-packs/void-pharaoh-v1/refined/B2_trousers.jpg'
D = json.load(open('docs/r14/evidence/f4/sash-hem-circumference.json'))
K = D['landmarks']; ZC, LEG, RIM = K['z_cuff'], K['leg_m'], K['z_rim_planar']
FLOOR, CEIL = K['z_rim_floor_T6'], K['z_rim_ceiling_T6']
S = json.load(open(P + '/sheet_sectors.json'))
tr = json.load(open(P + '/hem_sheet_trace.json'))
PPLF, CUFFF = 619.3333, 963
CUFFB, TOPB = 965, 30
PPLB = (CUFFB - TOPB) / 1.5
im0 = Image.open(IMG).convert('RGB')
Rrim = (RIM - ZC) / LEG; Rlim = (RIM - 0.020 - ZC) / LEG; Rexp = 1.31
SLIT_F, SLIT_B, PXM_F = 551.5, 1238.5, 619.3333 / LEG
A_S, B_S = 0.18, 0.14

def theta_front(col):
    xb = (col - SLIT_F) / PXM_F; t = math.asin(max(-0.999, min(0.999, xb / A_S)))
    return math.degrees(math.atan2(xb, B_S * math.cos(t)))

def theta_back(col):
    xb = -(col - SLIT_B) / (PXM_F * 0.9776); t = math.asin(max(-0.999, min(0.999, xb / A_S)))
    return (180 - math.degrees(math.atan2(xb, B_S * math.cos(t)))) % 360

def annotate(x0, y0, x1, y1, sc, view, out, pts_green, pts_flap=None):
    c = im0.crop((x0, y0, x1, y1)).resize(((x1 - x0) * sc, (y1 - y0) * sc), Image.LANCZOS)
    d = ImageDraw.Draw(c)
    cuff, ppl = (CUFFF, PPLF) if view == 'front' else (CUFFB, PPLB)
    for R, col, lab in [(Rrim, (255, 255, 0), 'planar rim z=%.4f (R %.3f)' % (RIM, Rrim)), (Rlim, (255, 140, 0), 'hem must be at/below here for 20 mm overlap (z=%.4f, R %.3f)' % (RIM - 0.02, Rlim)),
                        (Rexp, (0, 255, 255), 'expected hem R 1.31 (z=%.4f)' % (ZC + Rexp * LEG))]:
        y = (cuff - R * ppl - y0) * sc
        d.line([(0, y), (c.size[0], y)], fill=col, width=1)
        d.text((4, y - 11), lab, fill=col)
    for x, i in pts_green:
        d.ellipse([(x - x0) * sc - 3, (i - y0) * sc - 3, (x - x0) * sc + 3, (i - y0) * sc + 3], outline=(255, 0, 0), width=2)
    for x, i in (pts_flap or []):
        d.ellipse([(x - x0) * sc - 3, (i - y0) * sc - 3, (x - x0) * sc + 3, (i - y0) * sc + 3], outline=(0, 255, 0), width=2)
    th = theta_front if view == 'front' else theta_back
    for t in range(-40, 230, 10):
        for col in range(x0, x1):
            if abs(((th(col) - t + 180) % 360) - 180) < 0.08 and (view == 'front' and -45 < t < 75 or view == 'back' and (t > 85 and t < 225)):
                d.line([((col - x0) * sc, 0), ((col - x0) * sc, 14)], fill=(255, 255, 255), width=1)
                d.text(((col - x0) * sc + 2, 14), '%d' % t, fill=(255, 255, 255)); break
    for y in range(((y0 // 10) + 1) * 10, y1, 10):
        d.text((c.size[0] - 52, (y - y0) * sc - 5), 'row %d' % y, fill=(180, 180, 180))
    c.save(out)

fp = [(x, i) for x, i, yg, g in tr['front']]
annotate(430, 70, 730, 200, 4, 'front', OUT + '/fig1_B2_front_hem_trace.png', fp)
bp = [(x, i) for x, i, yg, g in tr['back']] + [(1240, 113), (1200, 108), (1160, 111), (1140, 117), (1120, 128), (1100, 140), (1085, 155), (1076, 168)]
fl = [(1240, 115), (1200, 130), (1160, 143), (1120, 158), (1090, 178), (1075, 208)]
annotate(1050, 70, 1350, 240, 4, 'back', OUT + '/fig2_B2_back_hem_trace.png', bp, fl)

# ---- fig3: sector chart ----------------------------------------------------------------------------------------------------------------------
rows = D['sectors']
fig, ax = plt.subplots(figsize=(14, 7))
tc = np.array([e['theta_lo'] + 5 for e in rows])
order = np.argsort(tc)
m = [e for e in rows if e['sheet_kind'] != 'NONE']
x = [e['theta_lo'] + 5 for e in m]
ax.errorbar(x, [e['sheet_z_mean'] for e in m], yerr=[[e['mc']['A']['sd_mm'] / 1000 for e in m], [e['mc']['A']['sd_mm'] / 1000 for e in m]], fmt='o', color='tab:red', capsize=3, label='B2 sheet hem (sector mean, +-1 sd evidence error, variant A)')
ax.plot(x, [e['sheet_z_max'] for e in m], 'v', color='darkred', ms=5, label='B2 sheet hem, sector max (T13 convention)')
ax.errorbar(x, [e['sheet_z_mean'] for e in m], yerr=[[e['mc']['C_L1']['sd_mm'] / 1000 for e in m], [e['mc']['C_L1']['sd_mm'] / 1000 for e in m]], fmt='none', ecolor='salmon', alpha=0.5, capsize=0, lw=6, label='+-1 sd if rim is body-anchored (variant C, L1)')
for e in m:
    if e['sheet_kind'] == 'INTERPOLATED':
        ax.plot(e['theta_lo'] + 5, e['sheet_z_mean'], 'o', mfc='white', mec='tab:red')
g = [e for e in rows if e['gen_lip_z_f4frame'] is not None and -50 <= e['theta_lo'] <= 30]
ax.plot([e['theta_lo'] + 5 for e in g], [e['gen_lip_z_f4frame'] for e in g], 's', color='tab:blue', label='raw generation hem lip (f4 registered frame)')
gg = [e for e in rows if e['gen_gold_top_z_f4frame'] is not None]
ax.plot([e['theta_lo'] + 5 for e in gg], [e['gen_gold_top_z_f4frame'] for e in gg], '.', color='tab:cyan', label='generation: topmost gold vertex (lower bound on hem where ornament lies only below it)')
bd = [e for e in rows if not e['built_s6t3_legacy']['is_drape_sector']]
ax.plot([e['theta_lo'] + 5 for e in bd], [e['built_s6t3_legacy']['min_z'] for e in bd], 'x', color='tab:green', label='built sash pieces-s6t3 band hem (LEGACY registration)')
ax.axhline(RIM, color='k', lw=2, label='planar rim %.4f' % RIM)
ax.axhline(FLOOR, color='k', ls=':', label='T6 floor %.4f' % FLOOR)
ax.axhline(CEIL, color='k', ls='--', label='T6 ceiling (sash top - 40 mm) %.4f' % CEIL)
ax.axhline(RIM - 0.02, color='orange', ls='-.', label='hem limit for 20 mm under planar rim (%.4f)' % (RIM - 0.02))
ax.step([e['theta_lo'] for e in m] + [m[-1]['theta_lo'] + 10], [e['required_rim']['A_as_constructed']['rim_lower_bound_z'] for e in m] + [m[-1]['required_rim']['A_as_constructed']['rim_lower_bound_z']], where='post', color='tab:purple', lw=1.5, label='rim lower bound for 95% demonstration, variant A')
ax.step([e['theta_lo'] for e in m] + [m[-1]['theta_lo'] + 10], [e['required_rim']['C_independent_L1']['rim_lower_bound_z'] for e in m] + [m[-1]['required_rim']['C_independent_L1']['rim_lower_bound_z']], where='post', color='tab:brown', lw=1.5, label='rim lower bound, variant C (L1)')
ax.set_xlabel('azimuth theta (deg): 0 = front (-y), +90 = +x flank, 180 = back, -90/270 = -x flank (knot/drape side)')
ax.set_ylabel('z (m, lod-z2 frame)')
ax.set_xlim(-90, 270); ax.set_ylim(0.88, 1.17)
ax.grid(alpha=0.3); ax.legend(fontsize=7, loc='upper center', ncol=2)
ax.set_title('Sash hem by sector from independent evidence vs the planar trouser rim (open circles = interpolated across a silhouette gap)')
fig.tight_layout(); fig.savefig(OUT + '/fig3_sector_hem_vs_rim.png', dpi=110); plt.close(fig)

# ---- fig4: occlusion --------------------------------------------------------------------------------------------------------------------------
OC = D['occlusion']; r = OC['rows']; base = OC['baseline']
Rv = np.array([q['R'] for q in r]); zv = ZC + Rv * LEG
fig = plt.figure(figsize=(16, 8))
a1 = fig.add_axes([0.02, 0.05, 0.50, 0.9]); a1.imshow(im0); a1.set_xlim(150, 1700); a1.set_ylim(1000, 0); a1.axis('off')
for view, (cuff, ppl, xs) in {'front': (CUFFF, PPLF, (300, 800)), 'back': (CUFFB, PPLB, (990, 1500))}.items():
    for R, col, lab in [(1.10, 'yellow', 'R 1.10 (z 0.898) Lead boundary'), (0.62, 'cyan', 'R 0.62')]:
        y = cuff - R * ppl
        a1.plot(xs, [y, y], color=col, lw=1)
    a1.text(xs[0], cuff - 1.10 * ppl - 4, 'R 1.10 / z 0.898', color='yellow', fontsize=7)
tips = [(332, 475, 'front -x drape tip R 0.79'), (765, 455, 'front +x flap tip R 0.82'), (1478, 580, 'back -x strap tip R 0.62'), (1073, 215, 'back +x trim reaches silhouette R 1.20')]
for x, y, t in tips:
    a1.plot([x], [y], 'o', color='red', ms=7, mfc='none', mew=2); a1.text(x + (12 if x < 900 or x > 1300 else 12), y, t, color='red', fontsize=8)
a2 = fig.add_axes([0.58, 0.55, 0.40, 0.38])
a2.plot(Rv, [q['asym_back_px'] - base['asym_back_mean'] for q in r], color='tab:red', label='back view: (-x) minus (+x) half-width, baseline-subtracted')
a2.plot(Rv, [q['asym_front_px'] - base['asym_front_mean'] for q in r], color='tab:blue', label='front view: (-x) minus (+x), baseline-subtracted')
a2.axhline(0, color='k', lw=0.5); a2.axvline(1.10, color='gold', lw=2, label='R 1.10 (z 0.898)'); a2.axvline(0.62, color='tab:red', ls=':'); a2.axvline(0.80, color='tab:blue', ls=':')
a2.set_xlabel('R (leg units)'); a2.set_ylabel('px (928.8 px = 1 m)'); a2.set_xlim(0.2, 1.4); a2.grid(alpha=0.3); a2.legend(fontsize=7)
a2.set_title('left/right silhouette asymmetry about the slit axis', fontsize=9)
a3 = fig.add_axes([0.58, 0.07, 0.40, 0.38])
a3.plot(Rv, [q['xview_minus_x_px'] for q in r], color='tab:red', label='-x edge: front minus back (px, back scaled to front)')
a3.plot(Rv, [q['xview_plus_x_px'] for q in r], color='tab:blue', label='+x edge: front minus back')
a3.axhline(0, color='k', lw=0.5); a3.axvline(1.10, color='gold', lw=2)
a3.set_xlabel('R (leg units)'); a3.set_xlim(0.2, 1.4); a3.grid(alpha=0.3); a3.legend(fontsize=7)
a3.set_title('same physical edge seen from the two views', fontsize=9)
fig.savefig(OUT + '/fig4_B2_occlusion_asymmetry.png', dpi=100); plt.close(fig)
print('figs done')
