"""HOST DIAGNOSTIC (post-fit completion; no writer, nothing saved).  How do the post-fit law's rim parameters trade the three measurements the replay found red from this prefit: T15 transition slope (back, z 0.945), T16 tail-opening roughness
against the source, and T5 fidelity to the fitted source, with T3 (rim 2.0-3.5 mm) and the guards held?

python -B docs/r14/evidence/f4/support-trace/post_fit_quality_diag.py"""
import copy, json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_make as MK, s6t_run as T, deformation_integrity as DI, budget_ledger as BLG, surface_distance as SD
from tools.phase import trousers_instruments as TI, visual_defects as VD, opening_defects as OD, s6_refit as RF
from tests.unit.pipeline import trousers_fixtures as X

A2 = Path("C:/Users/developer/AppData/Local/Temp/claude/cycle3/a2")
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", "x", "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035", "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit", "--registration", "landmark-piecewise",
         "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005", "--layer-cap", "0.007,0.55,0.70", "--budget", "10500"]
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
z = np.load(A2 / "trousers.prefit.npz")
loV, loF = z["V"].astype(np.float64), z["F"]
BV, BF, parts, txy = X.load_body()
bpar = T.body_parts()
keep = np.zeros(len(BV), bool)
for n in TI.KEEP_PARTS:
    keep |= parts[n]
fit_src = np.load(A2 / "trousers.fitted_source.npz")
src = np.load(A2 / "trousers.source.npz")
mdf = SD.MeshDistance(fit_src["V"].astype(float), fit_src["F"], per_face=2, exact=True)
tri = loV[loF]
budget = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2) / BLG.allocation_for("trousers")["delivery_tris"]


def measure(V2, tag):
    rim = TI.rim_profile(V2, loF, min_z=0.5)
    t15 = VD.transition_defects(V2, loF, rim["z_min"], exclude_xy=txy, body=(BV, BF, keep))
    t16 = OD.tail_port_roughness(V2, loF, txy, (src["V"].astype(float), src["F"]))
    m, _, _ = RF.fidelity(V2, loF, mdf)
    out = {"tag": tag, "T15": {k: t15.get(k) for k in ("status", "max_abs_slope", "worst_z", "worst_direction", "shelf_heights", "pinches")}, "T16": {k: t16.get(k) for k in ("status", "share_over_1mm", "reference_share_over_1mm", "ratio")}, "T5": {"p95_mm": round(m["p95_mm"], 2), "max_mm": round(m["max_mm"], 2)}}
    print(json.dumps(out, default=float), flush=True)
    return out


res = [measure(loV, "prefit (no post-fit)")]
base = {"rim_window": 9, "rim_radius_m": 0.06, "clear_cell_m": 0.03, "clear_gain": 3.0, "clear_rounds": 30, "target_mm": 2.8}
for over in ({}, {"rim_radius_m": 0.10}, {"rim_radius_m": 0.15}, {"rim_radius_m": 0.10, "rim_window": 15}):
    hyb = copy.deepcopy(kw["hybrid"]); hyb["post_fit_law"] = {**base, **over}
    T.GUARD.clear(); T.GUARD.update(collapse_budget_m2=budget, collapse_spent_m2=0.0)
    try:
        V2, fit = T.run_post(loV, loF, BV, BF, bpar, hyb, kw["lobes"], kw["shape_cfg"])
        DI.require_intact(loV, V2, loF, stage="post-fit", collapse_budget_m2=budget)
        o = measure(V2, json.dumps(over))
        o["T3_rim_mm"] = [round(x, 2) for x in fit["tail_rim"]["clearance_final_bytes_mm"]]; o["applied_max_mm"] = round(fit["applied_displacement_max_mm"], 1)
        res.append(o)
    except DI.DeformationError as e:
        print(json.dumps(over), "REFUSED", e.report["stage"], e.report["problems"], flush=True)
Path(__file__).with_name("post-fit-quality-diag.json").write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
