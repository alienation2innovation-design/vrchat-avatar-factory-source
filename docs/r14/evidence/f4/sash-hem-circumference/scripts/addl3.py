import json
OUT = 'docs/r14/evidence/f4/sash-hem-circumference.json'
D = json.load(open(OUT))
K = D['landmarks']; ZC, LEG, RIM = K['z_cuff'], K['leg_m'], K['z_rim_planar']
Rc = 1.10          # sheet slit closure R (contract crotch.closure_R_range 1.07..1.12 -> 1.10)
k = 1.0 / Rc
top_k = ZC + k * 1.5 * LEG
ceil_k = top_k - 0.040
D['scale_sensitivity_L3_crotch_registered'] = {
    'definition': 'vertical map z = z_cuff + (R / R_c) * leg with R_c = 1.10 = the height (sheet R units) where the sheet slit between the legs closes (b2-sheet-profile.json crotch.closure_R_range 1.07-1.12), i.e. the sheet crotch is registered to the body crotch instead of the cuff-to-sash-top 1.5 fiducial',
    'k': k, 'sash_top_z': top_k, 'T6_ceiling_equiv_z': ceil_k, 'planar_rim_above_ceiling_mm': (RIM - ceil_k) * 1000,
    'supporting_evidence': 'A_front.jpg and C_sash_fitted.jpg (approved pack, whole/waist views on a body) show the sash top about 0.02-0.06 m BELOW the bare navel and the sash hem about 0.13-0.18 m below it; the landmark map used by the writer puts the sash top 0.107 m ABOVE the navel and the hem at the navel',
    'sectors': []}
for e in D['sectors']:
    if e['sheet_kind'] == 'NONE':
        continue
    zh = ZC + k * e['sheet_R_mean'] * LEG
    zhm = ZC + k * e['sheet_R_max'] * LEG
    D['scale_sensitivity_L3_crotch_registered']['sectors'].append({'sector': e['sector'], 'hem_z_mean': zh, 'hem_z_max': zhm, 'planar_rim_overlap_T13_mm': (RIM - zhm) * 1000})
ov = [s['planar_rim_overlap_T13_mm'] for s in D['scale_sensitivity_L3_crotch_registered']['sectors']]
D['scale_sensitivity_L3_crotch_registered']['planar_rim_overlap_T13_mm_range'] = [min(ov), max(ov)]
print(min(ov), max(ov), top_k, ceil_k, (RIM - ceil_k) * 1000)
json.dump(D, open(OUT, 'w', newline='\n'), indent=1, default=float)
