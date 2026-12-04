import json
D = json.load(open('docs/r14/evidence/f4/sash-hem-circumference.json'))
K = D['landmarks']; S = D['summary']
rows = D['sectors']
def f(x, n=4):
    return '-' if x is None else ('%.' + str(n) + 'f') % x
tab = ['| s | theta (deg) | evidence | R | hem z mean | hem z max | planar-rim overlap, T13 (max hem) mm | mean-hem mm | A: p05 mm / P(>=20) | C-L1: sd mm / P(>=20) | rim lower bound: nominal / A-95 / C-L1-95 (z, m) | gen lip z (f4 frame) | gen gold-top z | built s6t3 band hem z |',
       '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
for e in rows:
    b = e['built_s6t3_legacy']
    bs = ('%.3f' % b['min_z']) if not b['is_drape_sector'] else 'drape/%.2f' % b['min_z']
    if e['sheet_kind'] == 'NONE':
        tab.append('| %d | %d..%d | NONE | | | | | | | | | %s | %s | %s |' % (e['sector'], e['theta_lo'], e['theta_hi'], f(e['gen_lip_z_f4frame'], 3), f(e['gen_gold_top_z_f4frame'], 3), bs))
        continue
    m = e['mc']; r = e['required_rim']
    def fl(k):
        return ('%.4f' % r[k]['rim_lower_bound_z']) + ('' if r[k]['feasible_under_ceiling'] else '!')
    tab.append('| %d | %d..%d | %s | %.3f | %.4f | %.4f | %.1f | %.1f | %.1f / %.2f | %.1f / %.2f | %s / %s / %s | %s | %s | %s |' % (
        e['sector'], e['theta_lo'], e['theta_hi'], e['sheet_kind'].lower(), e['sheet_R_mean'], e['sheet_z_mean'], e['sheet_z_max'], e['planar_rim_overlap_T13_mm'], e['planar_rim_overlap_mean_mm'],
        m['A']['p05_mm'], m['A']['P_ge_20mm'], m['C_L1']['sd_mm'], m['C_L1']['P_ge_20mm'], fl('nominal_no_margin'), fl('A_as_constructed'), fl('C_independent_L1'),
        f(e['gen_lip_z_f4frame'], 3), f(e['gen_gold_top_z_f4frame'], 3), bs))
table = '\n'.join(tab)
L3 = D['scale_sensitivity_L3_crotch_registered']
md = r"""# Sash hem around the full circumference: feasibility of the 20 mm overlap, correlated landmark uncertainty, and sheet occlusion

Lane H, host-only analysis, 2026-10-24, repo HEAD %(head)s (worktree relay-producer-integration). Read-only on code and contracts; no Blender, Unity or Meshy run; nothing committed. Status: **evidence and arithmetic only. It is not a gate, a verdict or an approval, and it chooses no height.** Machine-readable twin: `docs/r14/evidence/f4/sash-hem-circumference.json` (sources, input sha256, per-sector hem and overlap, Monte Carlo results, occlusion rows). Images and the scripts that produced everything: `docs/r14/evidence/f4/sash-hem-circumference/` (`fig1..fig4`, `scripts/`).

Landmarks used (f4 receipt `registration.landmarks`, body lod-z2 sha 84d2d545..): z_cuff %(zc).4f, z_crotch %(zcr).4f, leg %(leg).4f m, planar rim z %(rim).4f (R 1.3506, i.e. R 1.34 + 7 mm), T6 floor %(floor).4f (rim - 10 mm), T6 ceiling %(ceil).4f (sash top 1.1653 - 40 mm), overlap minimum 20 mm. Sector convention: the one `trousers_instruments.rim_profile`/T13 use, 36 sectors, sector s = atan2(y - cy, x - cx) in [-180+10 s, -170+10 s); in the table below theta = 0 is the front (-y), +90 the +x flank, 180 the back, 270 / -90 the -x flank (the side with the knot and the long drape). T13 compares rim_min with the sash hem MAX in each sector, so the "T13" column uses the sector's maximum hem.

## Headline

1. **A planar rim at 1.0656 cannot give 20 mm everywhere, and it cannot be demonstrated at 95 percent in any sector with credible evidence.** On the B2 sheet the sash hem is lowest at the front centre (R 1.313, z 1.0404) and climbs to R 1.33-1.38 (z 1.054-1.093) toward both hips and across the whole back. Under the planar rim the overlap (T13 convention) is **+24.6 mm at the front centre (sector 9)**, 21-22 mm in sectors 8 and 10, 6 mm at theta 30-40, **-2.8 mm at theta 40-50 and negative (hem ABOVE the rim, a bare band showing) in %(gap)d of the %(nm)d sectors with evidence, down to -26.9 mm at theta 210-220**. Only 5 sectors reach 20 mm nominally (8, 9, 10 and the two low-confidence flank sectors 18, 19). The Lead's "about 0.3-0.6 mm at the hips" is confirmed for theta 40-50 / 120-130 (mean-hem overlap +1.3 / +0.6 mm).
2. **Even the best sector fails 20 mm at 95 percent under the planar rim.** Sector 9: mean 25.1 mm, p05 14.8 mm in the most favourable model (rim and hem both placed from the same landmarks, A), 61 percent / 57 percent probability of >= 20 mm if the rim is anchored to the body navel (C, L1 / L2). The single sector that passes (18, theta 90-100, p05 +27 mm) rests on ONE hand-read point at the silhouette edge that the generation contradicts (see section 1.3); I do not accept it as evidence.
3. **Common-mode cancels the landmark errors only when rim and hem are both PLACED by the same formula** (z_cuff, z_crotch, leg, and the sheet-to-body scale k). Then overlap = 0.007 + k*leg*(1.34 - R_hem): the landmark and scale terms drop to 0.1-0.3 mm and what is left is the sheet-trace error (6.3 mm 1-sigma). It does NOT cancel when the rim is anchored to the body (navel, +-10 mm) and the hem is anchored to the sheet through k (design-evidence view): then sd = 19.2 mm (L1) / 31.5 mm (L2), dominated by k.
4. **What would be required to demonstrate 20 mm at 95 percent** (rim lower bound per sector, table below): the rim must follow the hem. Variant A: rim z from 1.0713 (front centre) up to 1.1228 (theta 210-220), which is 2.5 mm under the ceiling 1.1253; feasible in every sector, zone C (mean hem to rim) 31 mm at the front centre and 31-50 mm elsewhere (20-36 mm if no statistical margin is added). Variant C (body-anchored rim) needs z up to 1.1451 (L1) / 1.1666 (L2): above the ceiling in %(c1)d (L1) and %(c2)d (L2) of the %(nm)d sectors, so **it cannot be demonstrated there at all by moving the rim; the hem would have to move down instead** (planar rim: hem must be <= 1.0456 for the nominal 20 mm and <= 1.0352 for 95 percent under A, versus 1.075-1.093 measured on the sheet over the back and the hips: 29-47 mm lower than the sheet's own hem line for the nominal 20 mm, 40-58 mm for 95 percent).
5. **The vertical scale is the controlling unknown, not noise, and two pieces of approved evidence disagree with the map the writer uses** (section 2.3). Registering the sheet's own crotch (slit closure R 1.07-1.12) to the body crotch lowers the sash hem 80 mm; the approved whole-figure views (A_front, C_sash_fitted) show the sash top below the bare navel and the hem 0.13-0.18 m below it, while the landmark map puts the sash top 0.107 m ABOVE the navel and the hem at it. Needs a ruling before any rim(theta) is chosen.
6. **Occlusion (section 3): the Lead's R 1.10 / z 0.898 is contradicted, not supported.** The sash, drape, flap and strap define the sheet silhouette on three of the four silhouette edges from R 0.62-0.82 (z 0.58-0.71), well below 0.898. Only the back +x edge is trouser-only (up to R 1.20). Relabel 0.898 a CONSTRUCTION DETERMINATION; the evidence gives per-edge onsets (table in section 3) and a clean-edge profile that is 7-10 mm narrower than the contract's four-edge mean from R 0.62 up (about 3 mm of that is the figure's own left/right baseline asymmetry).

## 1. The sash hem, per sector, from independent evidence

### 1.1 Where "R = 1.31 centrally, 1.35 at the hips" comes from (verified)
* Origin: `docs/r14/evidence/f2/placement-diagnosis.md` section 2, read by eye off B2 front view: "sash lower edge front-centre y ~ 150, at the hip sides ~ 125", crotch to cuff 617 px (+-10 px) -> R 1.308 / 1.348. `tools/phase/s6t_landmarks.SASH_HEM_R = 1.31` stores only the centre value; `contracts/components/lord-z/intent/sash.json` carries the factor 1.31 with +-0.05 R and cites "centre 1.31, hips 1.35" from the diagnosis. No other measurement stands behind 1.35.
* Verification: I traced the hem edge on the actual pixels (steepest luminance drop from the lit sash to its contact shadow, hand-assisted where the drape or flap covers it; overlays `fig1`, `fig2`). Front centre (x 540-620, theta -10..25): row 152 -> R = (963-152)/619.33 = **1.309-1.315**, z 1.040-1.042: **the 1.31 is confirmed to +-0.008 R (+-5 mm)**. The hem is not level, though: it rises on both sides to R 1.33 at theta -15 / +25, 1.358 at -25, 1.364 at +55, 1.379 at +65 (front, +x side) and 1.365-1.380 over the back (theta 180-215). So **1.35 is a mid-hip value, not a hip maximum**: the sheet's hem is R 1.36-1.38 by theta +-55..65 and across the back. The diagnosis's pixel reads were +-10 px (+-0.016 R); the sheet gives no hem at all for theta -90..-40 and 215..270 (knot and drape), and a one-point hand reading at the +x flank (theta 90-100) that I do not trust.

### 1.2 Evidence sources and what each can say
| source | what it measures | theta coverage | uncertainty |
|---|---|---|---|
| (b) B2 sheet front and back (`fig1`, `fig2`) | the green sash's lower edge, rows -> R with the contract fiducials (front cuff 963, scale 619.33 px per leg unit; back rows 30..965 = 623.33), z = z_cuff + R*leg; columns -> theta through the slit axis (front 551.5, back 1238.5), 928.8 px/m (back x0.978, the view-width ratio measured at R 0.2-0.5) and an ellipse a 0.18 m, b 0.14 m | front theta -39..+70, back 180..222, back-left trim edge 92..170 (hand traced, +-6 px), 70..92 interpolated across the silhouette gap | trace 3 px (clean edge) to 5-8 px (hand assisted / interpolated) = 2-5 mm; fiducial rows +-5 px = 5.4 mm common to all sectors; theta +-5 deg (ellipse axes); NOT in the table: perspective of a near-surface hem against the cuff fiducial, the sheet's R scale assumption (section 2) |
| (a) raw generation 01a15d6f (sha 97606460..), registered with the f4 receipt's piecewise map | the radial lip where the wrap overhangs the lattice (outer radius jumps >= 8 mm), per sector; and the topmost gold (lattice/trim) vertex per sector, a lower bound on the hem wherever ornament lies only below it | lip: theta -40..+30 and +36 only (flush at the flanks, no lip); gold-top: all sectors | lip +-4 mm in raw frame; the f4 map's own assumptions (CROTCH_FRAC_GEN 0.667, crotch landing -4.5 mm) are inside it |
| (c) built `pieces-s6t3/sash.npz` (sha 5c59132d..) | the built sash's band hem per sector (lowest z of the connected band; the drape sectors theta -90..-10 run down to 0.56-0.66) | all | exact, but it is the LEGACY registration (zmap band 0.905-1.015; top 1.016), not a measurement of the design. No `pieces-s6t4/sash.npz` exists (s6t4 holds trousers only) |

### 1.3 Comparison
* **Front centre.** Sheet z 1.0404-1.0422 (R 1.313-1.315). Raw generation lip 1.020 (R 1.282 in the f4 frame, 1.286 in generation proportions). The generation's hem is **20-22 mm below the sheet's**: about 1.2 sigma of the combined error (sheet 6 mm, generation mapping 15-20 mm). The two agree to within the +-0.05 R the intent carries; they do not agree to 5 mm.
* **Hip sectors (theta -40..-30).** Sheet 1.071-1.083, generation lip 1.028-1.036: **43-47 mm apart**, and after removing the 21 mm centre offset still 22-26 mm: the generation's hem rises less steeply toward the knot side than the sheet's. The gold-top lower bounds (1.031-1.039 there) are consistent with both.
* **+x flank (theta 80-100).** Sheet hand reading 1.022-1.033 (R 1.285-1.30) at the silhouette versus the generation's gold-top lower bound **1.081-1.084** at theta 80-100 and the sheet front reading 1.085 at theta 65: the dip is almost certainly the trim flap's top edge read as the hem. Treat sectors 16-19 as UNRESOLVED; they carry the most favourable (and least credible) overlap numbers.
* **Legacy built sash** (hem 0.887-0.926, band 0.915 typical, R 1.12) is 0.11-0.17 m below the sheet-mapped hem (1.04-1.09); it is not a placement estimate for the current rim.

### 1.4 Per-sector table (all 36 sectors)
`MEASURED` = a traced hem point within 4 deg; `INTERPOLATED` = bracketed within 30 deg, linear in theta; `NONE` = no sheet evidence (theta -90..-40 and 220..270, the knot and drape side). Overlap = planar rim 1.0656 minus hem. `!` after a rim bound = above the T6 ceiling 1.1253 (infeasible). A = rim and hem placed from the same landmarks (no scale term); C-L1 = rim anchored to the body navel (+-10 mm), hem through the sheet-to-body scale with the +-3 cm claim read as 95 percent. Rim lower bound = max(T6 floor, hem_max + 20 mm + 1.645 sd); nominal = no statistical margin (hem placed by construction at that z).

%(table)s

Sector counts: %(nm)d with sheet evidence (%(meas)d traced, %(interp)d interpolated), %(none)d with none. Planar-rim overlap range over sectors with evidence: %(omin).1f to %(omax).1f mm; sectors >= 20 mm nominal: %(ge20)d; sectors where the hem is above the rim: %(gap)d. (`fig3_sector_hem_vs_rim.png` plots all of it.)

## 2. Correlated landmark uncertainty

### 2.1 Model
Everything is in metres in the lod-z2 frame; z_x = z_cuff + k * R_x * leg, leg = z_crotch - z_cuff.
* z_cuff ~ N(0.165, 3 mm); z_crotch ~ N(0.8318, 3 mm) (measured body vertices; the claim "+-3 cm on every height above" is NOT these terms, it is the model term k).
* **k**: the sheet-to-body vertical proportion (the assumption that the sheet's cuff / crotch / sash-top proportions equal this body's; `placement-diagnosis` section 2: "+-5 percent on R, about +-3 cm on every height"). The total landmark claim is split as: z_cuff 3 mm and z_crotch 3 mm (amplified by 1-R and R: 1.0 and 4.0 mm of z at R 1.34) and the rest in k. Two readings of "+-3 cm": **L1** = it is a 95 percent half-width (total sd 1.5 cm -> sd_k 0.0167); **L2** = it is one sigma (sd_k 0.033).
* Hem R: R_trace ~ N(0, 3-8 px / 619.33) per sector (independent between sectors) plus R_fid ~ N(0, 5 px / 619.33 = 0.0081) (the contract's `row_uncertainty_px`; common to every sector).
* Rim variants. **A, as constructed**: z_rim = z_cuff + 1.34 leg + 0.007 and z_hem = z_cuff + R_hem leg, k = 1 (this is what the writer does: both read the same landmarks). **B, common scale**: both multiplied by k. **C, design evidence**: z_rim = navel + 0.007 with navel ~ N(1.0586, 10 mm) (the one board-pixel measurement; the formula reproduces it to 0.56 mm), hem sheet-derived through k.
* 400,000 draws, seed 20261024 (`scripts/final.py`).

### 2.2 Analytic decomposition at the front centre (sector 9, R_hem 1.313)
| term (sd, mm) | A | B (L1) | C, L1 | C, L2 |
|---|---|---|---|
| z_cuff 3 mm | 0.08 | 0.08 | 0.9 | 0.9 |
| z_crotch 3 mm | 0.08 | 0.08 | 3.9 | 3.9 |
| k | 0 (k = 1) | 0.30 | 14.6 | 28.9 |
| hem trace (3 px) | 3.2 | 3.2 | 3.2 | 3.2 |
| sheet fiducial rows (5 px) | 5.4 | 5.4 | 5.4 | 5.4 |
| navel (rim anchor) | - | - | 10.0 | 10.0 |
| **total sd** | **6.3** | **6.3** | **19.2** | **31.5** |
The Monte Carlo agrees (A 6.28, B 6.29 / 6.31, C 19.23 / 31.47). **Cancels:** z_cuff, z_crotch, leg and k, but only to the extent the rim and hem are both derived from them (overlap = 0.007 + k leg (1.34 - R_hem), and 1.34 - R_hem is about 0.03, so the common terms enter at 3 percent of their size). **Does not cancel:** the sheet-trace error (3.2 mm) and the fiducial-row error (5.4 mm) because they belong to the hem alone; and, if the rim is anchored to the body, the whole of k (14.6-28.9 mm) and the navel measurement (10 mm).

### 2.3 Results and what "demonstrated" can mean
* **Planar rim, 95 percent (p05 of overlap >= 20 mm):** A: best sector 9 p05 14.8 mm: **not demonstrated in any sector** except the untrusted sector 18; B equals A to 0.02 mm; C: p05 -6.6 mm (L1) / -26.7 mm (L2) at the front centre. P(overlap >= 20 mm) at the front centre: 0.79 (A), 0.61 (C-L1), 0.57 (C-L2); at theta +-35..45 it is 0.00-0.14 in A.
* **Rim needed (feasible interval per sector).** Lower bound = max(T6 floor 1.0556, hem_max + 20 mm + 1.645 sd), upper bound = ceiling 1.1253 (sash top - 40 mm; sash top itself carries +-3 cm through k, which cancels between rim and ceiling only in A/B). From the table: the overlap margin is the binding constraint in all 26 sectors (the T6 floor binds nowhere); the ceiling binds in no sector for the nominal and A bounds (tightest: sector 30, bound 1.1228, 2.5 mm to the ceiling) and **in 14 sectors under C-L1 and 19 under C-L2**.
* **Zone C (hem to rim, the fitted waistband the Lead's determination sizes at 26 mm).** Under the planar rim it is 25 mm at the front centre, 12 mm at theta 30-40, 1 mm at 40-50, and **negative (the hem is above the rim: no zone C, and a bare band between rim and hem) over %(gap)d sectors**: the Lead's 26 mm holds only at the front centre (23-25 mm within theta -10..+20, 12 mm by theta 35). With rim following the hem it is 20-36 mm (nominal) or 31-50 mm (A-95) measured to the mean hem, but it sits at z up to 1.11-1.12 and zone B (the gather corridor, 0.898 to the hem) then runs up to 1.09 on the back and the hips.
* **Consequences of a hem-following rim.** The trousers-alone shape (sash toggled off) would be tilted: rim 1.07 at the front centre, 1.10-1.12 at the hips and back, i.e. up to 5-6 cm above the navel-level landmark T6 calls "intended" (T6's floor 1.0556 stays satisfied; its premise that the rim is one planar navel-level number does not). The alternative is a flatter sash hem than the sheet draws. That is a design ruling, not something these numbers decide.

### 2.4 The scale k is a decision, not a nuisance term
Two independent facts say k = 1 (cuff and sash-top 1.5 fiducials) is not established:
* The sheet's own crotch: the slit between the legs closes at **R 1.0721 (front) / 1.1173 (back)** (contract `crotch`), while the body crotch is R = 1 by definition. If the sheet crotch is registered to the body crotch (k = 1/1.10 = 0.909, **L3**) every sheet height drops: hem at the front centre 0.961 (80 mm lower), sash top 1.074 (not 1.165), T6 ceiling 1.034. Planar-rim overlap under L3 is +57..+118 mm (T13 convention, 26 sectors), the planar rim then stands **%(l3c).0f mm above the T6 ceiling**, and the sash top lands only 16 mm above the navel (1.058) instead of 107 mm.
* The approved whole-figure views on a body: `A_front.jpg` (sha 0c22eb53..) and `C_sash_fitted.jpg` (sha %(csha).8s..) show the navel bare, the sash top about **0.02-0.06 m below the navel** and the sash hem on the hip about **0.13-0.18 m below it** (C_sash_fitted: navel row 15, sash top rows 45-90, right-hip hem row about 250; skin waist width 354-365 px taken as the lod-z2 waist 0.272 m gives 1,300-1,340 px/m; using the band height (0.127 m on B2) as the scale gives 0.15 m; A_front: navel row 402, sash top about 430, hem about 470, 129 px for 0.272 m). The landmark map says top +0.107 m and hem -0.02 m (centre) / +0.007 m (hips) relative to the navel: **0.13-0.2 m apart**. The legacy build (hem 0.915-0.925) sits where these two views put it; the f2 diagnosis moved it up 0.12 m on the strength of the B2 R scale. Limits: the figures are stylised 2D renders whose body is not lod-z2 (the scale is the waist width, +-15 percent), a single close-up and a single whole view agree with each other, and I did not re-derive the diagnosis's CROTCH_FRAC_GEN (the generation's lowest centreline cloth is at 0.577 of its height, the assumption 0.667, the sheet slit apex 0.733 of cuff-to-sash-top, and these differ by 0.16 of the garment height).
* So the +-3 cm / +-5 percent used in L1 and L2 may understate the true vertical-map uncertainty by a factor of 3-4. L3 is reported as a sensitivity, not as the answer. **A rim(theta) chosen from the landmark map is only as good as k**; under L3 it would be 30 mm above its own ceiling at the front centre.

## 3. Sheet occlusion and sash contamination

Method: the contract's mask (chroma > 6) on `B2_trousers.jpg` (sha 2d0666d3..), same rows as the contract profile (R = (963 - row)/619.33, back (965 - row)/623.33), half-widths measured about the **slit centre** between the legs (front 551.5, back 1238.5 px, measured per row, constant to +-1.5 px for R 0.2-1.06; the contract's back axis 1242 is 3.5 px off it, because the strap pulls the silhouette centre), back scaled to front by the view-width ratio %(ratio).4f (measured on R 0.2-0.5, sd 0.013). Physical sides: -x = front-left and back-right, +x = front-right and back-left. Table and plots: `sash-hem-circumference.json` `occlusion`, `fig4_B2_occlusion_asymmetry.png`. Baseline asymmetry (R <= 0.58): back %(abm).1f +- %(abs).1f px, front %(afm).1f +- %(afs).1f px (the figure is not perfectly symmetric about the slit).

### 3.1 What the pixels show
| edge | annotation (visual tip or contact, `fig4`) | measured onset | amount |
|---|---|---|---|
| back -x | tip of the long tail strap with gold trim at row 580 (R 0.62, z 0.578) | R 0.60 -> 0.62: back-view (-x) minus (+x) jumps +6 -> +16 px, stays at +11..+13 px above baseline through R 1.18 (z 0.95), then returns to baseline | +10..+13 px = 11-14 mm of silhouette (4-6 percent of the half-width) |
| front -x | tip of the drape at row ~475 (R 0.79, z 0.69), its gold edge merges with the outline | the same physical edge: front minus back (-x) goes from -11 px (R 0.62-0.78, strap only in the back) to -2 px (R >= 0.84) | the front drape outline reaches the back's widened outline by R 0.82 |
| front +x | tip of the silver-trim flap at row ~455 (R 0.82, z 0.71), the flap's outer edge runs along the outline | front minus back (+x): +4..+5 px (R 0.62-0.80) -> +10..+12 px from R 0.84 | +7 px (about 8 mm) from R 0.82 |
| back +x | the trim band reaches the outline only at row ~217 (R 1.20, z 0.965) | none below R 1.20 | clean |
The front view alone (left minus right) shows no asymmetry beyond +-3 px below R 1.18: drape on one side and flap on the other widen the front outline by about the same amount, so symmetry in one view does not show absence of contamination.

### 3.2 Is there an occlusion boundary in the sheet at z 0.898?
**No annotation or measurement establishes one, and the evidence contradicts it.** No annotation exists in the sheet (it is an unlabelled render). The measurable boundaries are per edge: **R 0.62 (z 0.578) on the back -x edge, R 0.80-0.82 (z 0.70-0.71) on the front -x and +x edges, R 1.20 (z 0.965) on the back +x edge**, +-0.03 R (the tip positions are read at 6x zoom; the step at the back -x tip is sharp to 0.02 R). At R 1.10 / z 0.898 three of the four silhouette edges are already sash-defined. The value 0.898 is the sheet's slit closure (R 1.0721-1.1173), a crotch fact, not an occlusion fact. **Relabel it a CONSTRUCTION DETERMINATION** (it may still be a defensible place to start the gather corridor; the sheet does not say so).
* Size of the contamination in the contract profile (the mean of four edges, `half_width_leg`): clean back +x edge, normalised to front scale, versus the four-edge mean, in mm: R 0.62: 244.0 vs 251.5 (-7.5); R 0.80: 225.2 vs 231.9 (-6.7); R 1.00: 204.3 vs 213.7 (-9.4); R 1.10: **193.3 vs 202.8 (-9.5)** (the contract's own table has 200.8 at z 0.898). About 2.7 mm of each difference is the figure's baseline asymmetry about the slit (the +x half is 5 px narrower than the -x half below R 0.58 where nothing overlays it), so the contamination estimate is 4-7 mm net of it. The contract tolerance there is sqrt(u_meas^2 + (0.05 hw)^2) about 11 mm: the gross difference uses about 85 percent of it (about 40-65 percent net of the baseline asymmetry), and the T14 upper bound is high by roughly 4-10 mm from R 0.62 up.
* What the evidence would give instead: a trouser-only half-width from the single clean edge (back +x) to R 1.20 (z 0.965), scaled by the view ratio (+-2.5 mm for the ratio, +-3 mm for the slit axis, +-3 mm trace), and nothing from the sheet above R 1.20. For the corridor between R 0.62 and 1.20 the four-edge mean is an upper bound, with the clean-edge value 6-10 mm below it as the better estimate.

## 4. What needs a ruling (not decided here)
1. **Vertical scale of the sheet on the body** (k, section 2.4): keep the cuff / sash-top-1.5 landmark map, register the sheet crotch (R 1.10) to the body crotch, or follow the fitted views (A_front, C_sash_fitted). Moves the sash hem by up to 80-180 mm and decides whether the sash top covers or sits below the navel and whether the trouser rim stands above or under its own ceiling.
2. **Rim shape**: planar (T6 as written), hem-following (rim(theta) = hem + 20 mm + margin, up to 1.12 at the back and hips), or a flatter sash hem than the sheet draws (29-58 mm lower than the sheet over the back and hips).
3. **Which sash hem T13 should measure** in the knot / drape sectors (theta -90..-40 and 220..270 have no sheet evidence; the legacy build's drape runs to 0.56-0.66) and at the +x flank (sectors 16-19, unresolved).
4. Relabel R 1.10 / z 0.898 a construction determination (section 3.2).

## 5. What I could not determine
* The hem for 10 sectors (theta -90..-40, 220..270): knot, drape and tail strap cover it in both views; the raw generation has no lip or detectable edge there either. Not interpolated.
* The +x flank hem (theta 70-100): two hand readings and a gap; the generation's gold-top bound contradicts the low reading.
* The scale k (section 2.4) and the generation's crotch fraction (0.577 / 0.667 / 0.733); the perspective of the sheet; the depth of the sash and drape (no side view; theta uses an assumed ellipse, +-5 deg).
* The sash top landmark (R 1.5 is the knot top at row 34; the sash upper edge reads R 1.48) and therefore the ceiling to better than a few mm.
* Whether T13's rim loop centre (plan centre of the rim) moves any sector boundary against my body-axis centre (+-5 deg at the flanks; sector values near a boundary could move one sector).
* Everything here is a measurement of the sheet and the raw generation; it says nothing about the final bytes. T13 on the built trousers and sash measures those directly and will give an exact number that needs no statistics.

## Files
* `docs/r14/evidence/f4/sash-hem-circumference.json` (inputs with sha256, constants, per-sector rows, MC, occlusion rows, L3 sensitivity)
* `docs/r14/evidence/f4/sash-hem-circumference/fig1_B2_front_hem_trace.png`, `fig2_B2_back_hem_trace.png` (annotated hem traces with theta ticks, the planar rim, the 20 mm limit and the expected 1.31 lines), `fig3_sector_hem_vs_rim.png`, `fig4_B2_occlusion_asymmetry.png`
* `docs/r14/evidence/f4/sash-hem-circumference/scripts/` (analysis scripts; the paths at the top of each point at the lane scratchpad `.../scratchpad/diagH/`, where the intermediate arrays were written)
""" % {
    'head': D['repo_head'][:8], 'zc': K['z_cuff'], 'zcr': K['z_crotch'], 'leg': K['leg_m'], 'rim': K['z_rim_planar'], 'floor': K['z_rim_floor_T6'], 'ceil': K['z_rim_ceiling_T6'],
    'gap': S['sectors_planar_hem_above_rim_gap'], 'nm': S['sectors_with_sheet_hem'], 'c1': S['sectors_required_rim_infeasible_C_L1'], 'c2': S['sectors_required_rim_infeasible_C_L2'],
    'table': table, 'meas': S['sectors_measured_directly'], 'interp': S['sectors_interpolated'], 'none': S['sectors_no_sheet_evidence'], 'omin': S['planar_rim_overlap_T13_mm_min'], 'omax': S['planar_rim_overlap_T13_mm_max'],
    'ge20': S['sectors_planar_overlap_ge_20mm_nominal'], 'l3c': L3['planar_rim_above_ceiling_mm'], 'csha': D['inputs_sha256']['C_sash_fitted.jpg'],
    'ratio': D['occlusion']['view_ratio'], 'abm': D['occlusion']['baseline']['asym_back_mean'], 'abs': D['occlusion']['baseline']['asym_back_sd'], 'afm': D['occlusion']['baseline']['asym_front_mean'], 'afs': D['occlusion']['baseline']['asym_front_sd']}
open('docs/r14/evidence/f4/sash-hem-circumference-feasibility.md', 'w', encoding='utf-8', newline='\n').write(md)
print(len(md))
