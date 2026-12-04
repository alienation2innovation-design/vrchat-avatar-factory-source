"""LOCAL measurement (not a replay, not a candidate file, no writer gate) of the PROPOSED post-retopology crotch apex lift, on the exact saved m16 stages, against the m16 baseline, with the SAME measurement suite and gate inventory the full replay uses
(tools/phase/local_checks).  Two placements are measured and both are disclosed as local revisions:
  A  on the retopologised shell after the retopology-section corrections, BEFORE post-fit (the pipeline-natural place: post-fit sees it, the T9 baseline is the matched shell)
  B  on the final shell after post-fit (the earlier prediction)
python -B post_retopology_lift_measure.py M16_ARTIFACTS.pkl M16_REPORT.json OUT.json [OUT_PKL]"""
import io
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import local_checks as LC, s6t_make as MK, s6t_run as T, trousers_instruments as TI_      # noqa: E402

art = pickle.loads(Path(sys.argv[1]).read_bytes())
rep = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", "C:/Users/developer/AppData/Local/Temp/claude/cycle3/keep-nowrite", "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035",
         "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit", "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005",
         "--layer-cap", "0.007,0.55,0.70", "--budget", "10500", "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]})]
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
hybrid, shape_cfg, lobes = kw["hybrid"], kw["shape_cfg"], kw["lobes"]
b = np.load(kw["body_npz"])
BV, BF, parts = b["V"].astype(float), b["F"].astype(np.int64), T.body_parts()
pre = np.load(io.BytesIO(art["trousers.prefit.npz"]))
loV, loF = pre["V"].astype(np.float64), pre["F"].astype(np.int64)
fin = np.load(io.BytesIO(art["trousers.npz"]))
z_crotch = rep["measurements"]["landmarks"]["z_crotch"]
floor_z = z_crotch - TI_.HUG_MM / 1000.0 - TI_.BRIDGE_SLACK_M
base = LC.measure(fin["V"].astype(float), fin["F"], rep["receipt"]["fit"], rep["receipt"], art, kw["body_npz"])
out = {"floor_z": floor_z, "baseline_m16": LC.numbers(base), "baseline_gates": LC.gates(base)[0]}


def edge_stretch(V0, V1, F):
    e0 = np.linalg.norm(V0[F[:, [0, 1, 2]]] - V0[F[:, [1, 2, 0]]], axis=2)
    e1 = np.linalg.norm(V1[F[:, [0, 1, 2]]] - V1[F[:, [1, 2, 0]]], axis=2)
    r = e1 / np.maximum(e0, 1e-9)
    return float(r.max())


def report(tag, V2, fit, lift_info, V_before):
    rec = LC.measure(V2, loF, fit, rep["receipt"], art, kw["body_npz"])
    g, bad = LC.gates(rec)
    d = np.linalg.norm(V2 - V_before, axis=1) * 1000.0
    out[tag] = {"numbers": LC.numbers(rec), "gates": g, "not_true": bad, "lift": lift_info, "vertices_moved_over_0p05mm": int((d > 0.05).sum()), "max_move_vs_before_mm": float(d.max()), "edge_stretch_max_ratio": edge_stretch(V_before, V2, loF),
                "T3_tail_rim": {k: rec["T3_tail_rim"].get(k) for k in ("pass", "status")}, "T16": {k: rec["T16_tail_opening"].get(k) for k in ("pass", "status")}, "T2": {s: rec["T2_cuff_rings"][s].get("pass") for s in ("L", "R")},
                "T7": rec["T7_fitted_standoff"].get("pass"), "T8": rec["T8_outer_envelope"].get("pass"), "T10b": rec["T10b_sample_excess"].get("pass"), "T11": rec["T11_profile_slope"].get("pass"), "T14": rec["T14_billow_sheet_profile"].get("pass"),
                "status": LC.local_status(rec)["overall"], "candidate_sha256": rec["local_candidate"]["npz_sha256"]}
    print(tag, json.dumps(out[tag]["numbers"]), g["T12_crotch_profile"], bad, flush=True)
    return rec


t0 = time.time()
# A: lift the retopologised shell (after outline match), then post-fit
VA, infoA = T.crotch_apex_lift(loV, loF, floor_z, hybrid["crotch_lift"])
V2A, fitA = T.run_post(VA, loF, BV, BF, parts, hybrid, lobes, shape_cfg)
recA = report("A_before_post_fit", V2A, fitA, infoA, loV)
print("A done %.0fs" % (time.time() - t0), flush=True)
# B: lift the final bytes
V2B, infoB = T.crotch_apex_lift(fin["V"].astype(np.float64), loF, floor_z, hybrid["crotch_lift"])
fitB = rep["receipt"]["fit"]
recB = report("B_on_final_bytes", V2B, fitB, infoB, fin["V"].astype(np.float64))
Path(sys.argv[3]).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8", newline="\n")
if len(sys.argv) > 4:
    Path(sys.argv[4]).write_bytes(pickle.dumps({"A": (V2A, loF), "B": (V2B, loF)}, protocol=4))
print("done %.0fs" % (time.time() - t0))
