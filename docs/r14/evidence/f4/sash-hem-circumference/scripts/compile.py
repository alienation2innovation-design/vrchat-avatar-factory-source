import numpy as np, json, hashlib, os, subprocess
P = "C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/diagH"
OUT = 'docs/r14/evidence/f4'
FR = json.load(open(P + '/final_rows.json')); rows = FR['rows']; K = FR['constants']
OC = json.load(open(P + '/occl.json'))
RIM, FLOOR, CEIL, ZC, LEG = K['RIM'], K['FLOOR'], K['CEIL'], K['ZC'], K['LEG']
d = np.load('C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-s6t3/sash.npz'); V = d['V'].astype(float)
YC = -0.0215; th = np.degrees(np.arctan2(V[:, 0], -(V[:, 1] - YC)))
built = []
for s in range(36):
    lo = -90 + 10 * s; m = ((th - lo) % 360) < 10; z = V[m, 2]
    built.append({'min_z': float(z.min()), 'is_drape_sector': bool(z.min() < 0.8)})
sig_scen = {'A_as_constructed': 'A', 'C_independent_L1': 'C_L1', 'C_independent_L2': 'C_L2'}
for e, b in zip(rows, built):
    e['built_s6t3_legacy'] = b
    if e['sheet_kind'] == 'NONE':
        continue
    zmax = e['sheet_z_max']; zmean = e['sheet_z_mean']
    e['planar_rim_overlap_T13_mm'] = (RIM - zmax) * 1000
    e['planar_rim_overlap_mean_mm'] = (RIM - zmean) * 1000
    req = {}
    for name, key in sig_scen.items():
        sd = e['mc'][key]['sd_mm'] / 1000
        r = zmax + 0.020 + 1.645 * sd
        lower = max(FLOOR, r)
        feas = lower <= CEIL
        req[name] = {'sd_mm': sd * 1000, 'rim_required_z': r, 'rim_lower_bound_z': lower, 'binding': ('T6_floor' if FLOOR >= r else 'overlap_margin'),
                     'feasible_under_ceiling': bool(feas), 'ceiling_margin_mm': (CEIL - lower) * 1000, 'zone_C_width_mm_at_lower_bound': (lower - zmean) * 1000, 'rim_R': (lower - ZC) / LEG}
    r0 = zmax + 0.020
    req['nominal_no_margin'] = {'rim_required_z': r0, 'rim_lower_bound_z': max(FLOOR, r0), 'binding': ('T6_floor' if FLOOR >= r0 else 'overlap'), 'feasible_under_ceiling': bool(max(FLOOR, r0) <= CEIL),
                                'ceiling_margin_mm': (CEIL - max(FLOOR, r0)) * 1000, 'zone_C_width_mm_at_lower_bound': (max(FLOOR, r0) - zmean) * 1000}
    e['required_rim'] = req
    e['demonstrable_20mm_at_95pct_planar_rim'] = {k: bool(e['mc'][k]['p05_mm'] >= 20) for k in e['mc']}
meas = [e for e in rows if e['sheet_kind'] != 'NONE']
def cnt(f):
    return int(sum(1 for e in meas if f(e)))
summary = {'sectors_total': 36, 'sectors_with_sheet_hem': len(meas), 'sectors_measured_directly': cnt(lambda e: e['sheet_kind'] == 'MEASURED'), 'sectors_interpolated': cnt(lambda e: e['sheet_kind'] == 'INTERPOLATED'),
           'sectors_no_sheet_evidence': 36 - len(meas),
           'planar_rim_overlap_T13_mm_min': float(min(e['planar_rim_overlap_T13_mm'] for e in meas)), 'planar_rim_overlap_T13_mm_max': float(max(e['planar_rim_overlap_T13_mm'] for e in meas)),
           'sectors_planar_overlap_ge_20mm_nominal': cnt(lambda e: e['planar_rim_overlap_T13_mm'] >= 20), 'sectors_planar_hem_above_rim_gap': cnt(lambda e: e['planar_rim_overlap_T13_mm'] < 0),
           'sectors_demonstrable_95_any_variant': cnt(lambda e: any(e['demonstrable_20mm_at_95pct_planar_rim'].values())),
           'sectors_required_rim_infeasible_nominal': cnt(lambda e: not e['required_rim']['nominal_no_margin']['feasible_under_ceiling']),
           'sectors_required_rim_infeasible_A': cnt(lambda e: not e['required_rim']['A_as_constructed']['feasible_under_ceiling']),
           'sectors_required_rim_infeasible_C_L1': cnt(lambda e: not e['required_rim']['C_independent_L1']['feasible_under_ceiling']),
           'sectors_required_rim_infeasible_C_L2': cnt(lambda e: not e['required_rim']['C_independent_L2']['feasible_under_ceiling']),
           'max_hem_z_for_planar_20mm_nominal': RIM - 0.020, 'max_hem_R_for_planar_20mm_nominal': (RIM - 0.020 - ZC) / LEG}
print(json.dumps(summary, indent=1))
def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()
inputs = {'B2_trousers.jpg': sha('assets/reference/lord-z/outfit-packs/void-pharaoh-v1/refined/B2_trousers.jpg'),
          'B3_sash.jpg': sha('assets/reference/lord-z/outfit-packs/void-pharaoh-v1/refined/B3_sash.jpg'),
          'A_front.jpg': sha('assets/reference/lord-z/outfit-packs/void-pharaoh-v1/A_front.jpg'),
          'C_sash_fitted.jpg': sha('assets/reference/lord-z/outfit-packs/void-pharaoh-v1/C_sash_fitted.jpg'),
          'b2-sheet-profile.json': sha('contracts/pipeline/b2-sheet-profile.json'),
          'lod-z2.npz': sha('C:/s/z1/lod-z2.npz'),
          'raw_generation_model.glb(01a15d6f)': sha('C:/Projects/vrchat-avatar-factory/builds/_vault/generation/meshy/01a15d6f-029e-7704-b008-0ffb38f1f7a6/model.glb'),
          'pieces-f4/trousers.derivation.json': sha('C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4/trousers.derivation.json'),
          'pieces-f4/trousers.npz': sha('C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4/trousers.npz'),
          'pieces-s6t3/sash.npz': sha('C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-s6t3/sash.npz')}
head = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
doc = {'schema': 'sash-hem-circumference/1', 'repo_head': head, 'status': 'HOST-ONLY ANALYSIS; no gate, no verdict, no approval', 'inputs_sha256': inputs,
       'landmarks': {'z_cuff': ZC, 'z_crotch': K['ZCR'], 'leg_m': LEG, 'z_rim_planar': RIM, 'z_rim_floor_T6': FLOOR, 'z_rim_ceiling_T6': CEIL, 'z_sash_top_landmark': K['SASH_TOP'], 'overlap_min_m': 0.020,
                     'sector_convention': 'T13/rim_profile: 36 sectors, sector s covers atan2(y-cy,x-cx) in [-180+10s,-170+10s) deg, i.e. theta in [-90+10s,-80+10s) with theta=0 front (-y) and +90 = +x'},
       'sheet_scale_and_mapping': {'front_cuff_row': 963, 'px_per_leg_unit_front': 619.3333, 'back_rows': [30, 965], 'view_width_ratio_back_over_front': OC['ratio'], 'R_to_z': 'z = z_cuff + R*leg',
                                   'theta_mapping': 'column -> x_b via slit centre (front 551.5, back 1238.5) and 928.8 px/m (back x0.978); ellipse a=0.18 b=0.14 -> geometric azimuth; +-5 deg'},
       'uncertainty_model': {'z_cuff_sd_m': 0.003, 'z_crotch_sd_m': 0.003, 'hem_R_trace_sd_px': '3 clean edge / 5-8 hand-assisted or interpolated', 'hem_R_fiducial_sd_px': 5, 'navel_sd_m': 0.010,
                             'k_sd_L1_pm3cm_is_95pct': 0.0167, 'k_sd_L2_pm3cm_is_1sigma': 0.033, 'MC_draws': 400000, 'seed': 20261024,
                             'variants': {'A': 'as constructed: rim = z_cuff+1.34 leg+0.007 and hem = z_cuff+R_h leg from the same landmarks, k=1 (common mode through leg)',
                                          'B': 'common scale: both scaled by k ~ N(1,sd_k) (cancels)',
                                          'C': 'design evidence: rim body-anchored at the navel (+-10 mm), hem sheet-derived with k'}},
       'summary': summary, 'sectors': rows, 'occlusion': {'view_ratio': OC['ratio'], 'baseline': OC['baseline'], 'rows': OC['rows']}}
json.dump(doc, open(OUT + '/sash-hem-circumference.json', 'w', newline='\n'), indent=1, default=float)
json.dump(rows, open(P + '/rows_compiled.json', 'w'), default=float)
print('wrote')
