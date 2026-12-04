"""HOST DIAGNOSTIC (post-fit completion; no writer, nothing saved).  The whole post-fit sequence replayed on the saved cycle3-a2 prefit with every ledger step COLLECTED instead of stopping at the first refusal, so each failing operation, what it moves and the clearance it leaves
are seen in one pass (a collected run is a diagnostic; it is never a passing replay).

python -B docs/r14/evidence/f4/support-trace/post_fit_chain_diag.py [--prefit PATH]      writes post-fit-chain-diag.json beside this file."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_make as MK, s6t_run as T, deformation_integrity as DI, budget_ledger as BLG, surface_distance as SD

PREFIT = sys.argv[sys.argv.index("--prefit") + 1] if "--prefit" in sys.argv else "C:/Users/developer/AppData/Local/Temp/claude/cycle3/a2/trousers.prefit.npz"
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", "x", "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035", "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit",
         "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005", "--layer-cap", "0.007,0.55,0.70", "--budget", "10500"]
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
z = np.load(PREFIT)
loV, loF = z["V"].astype(np.float64), z["F"]
BODY = np.load("C:/s/z1/lod-z2.npz")
BV, BF = BODY["V"].astype(float), BODY["F"]
parts = T.body_parts()
md = SD.MeshDistance(BV, BF)
tri = loV[loF]
area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)
budget = area / BLG.allocation_for("trousers")["delivery_tris"]
T.GUARD.clear(); T.GUARD.update(collapse_budget_m2=budget, collapse_spent_m2=0.0)
rows = []
orig = T.ClothLedger.step


def step(self, name, vertices):
    A, B = self.last, np.asarray(vertices)
    cl = md.distance(B) * 1000
    big = np.flatnonzero(np.linalg.norm(B - A, axis=1) > 0.008)
    row = {"big_moves_gt_8mm": [[[round(float(x) * 1000) for x in A[v]], round(float(np.linalg.norm(B[v] - A[v])) * 1000, 1)] for v in big[:5]], "step": name, "max_move_mm": round(float(np.linalg.norm(B - A, axis=1).max() * 1000), 2), "moved_gt_1mm": int((np.linalg.norm(B - A, axis=1) > 1e-3).sum()), "min_vertex_clearance_mm": round(float(cl.min()), 2),
           "vertices_under_2.2mm": int((cl < 2.2).sum())}
    try:
        DI.require_intact(A, B, self.faces, stage=name, collapse_budget_m2=max(0.0, budget - T.GUARD["collapse_spent_m2"]))
        row["guard"] = "pass"
    except DI.DeformationError as e:
        row["guard"] = e.report["problems"]
        row["max_edge_stretch"] = round(float(e.report["max_edge_stretch"]), 1)
    # keep the ledger moving without raising: advance its state exactly as Ledger.step does
    from tools.phase.displacement import Ledger
    Ledger.step(self, name, vertices)
    print(json.dumps(row), flush=True)
    rows.append(row)


T.ClothLedger.step = step
import copy
base_law = {"rim_window": 9, "rim_radius_m": 0.06, "clear_cell_m": 0.03, "clear_gain": 3.0, "clear_rounds": 30, "target_mm": 2.8, "clear_cell_m": 0.03}
SWEEP = [{}] if "--sweep" not in sys.argv else [{"rim_window": 5}, {"rim_window": 9}, {"rim_window": 15}]
results = []
for over in SWEEP:
    hyb = copy.deepcopy(kw["hybrid"])
    hyb["post_fit_law"] = {**base_law, **over}
    rows.clear(); T.GUARD.update(collapse_spent_m2=0.0)
    print("== law", hyb["post_fit_law"], flush=True)
    V2, fit = T.run_post(loV, loF, BV, BF, parts, hyb, kw["lobes"], kw["shape_cfg"])
    cl = md.distance(V2) * 1000
    results.append({"law": hyb["post_fit_law"], "steps": [dict(r) for r in rows], "final": {"applied_displacement_max_mm": round(fit["applied_displacement_max_mm"], 2), "tail_rim_clearance_final_mm": fit["tail_rim"].get("clearance_final_bytes_mm"), "min_vertex_clearance_mm": round(float(cl.min()), 2), "within_cap": fit["within_cap"]}})
    print("final", json.dumps(results[-1]["final"]), flush=True)
Path(__file__).with_name("post-fit-chain-diag.json").write_text(json.dumps({"kind": "HOST_DIAGNOSTIC_COLLECTED_NOT_A_PASSING_REPLAY", "prefit": PREFIT, "runs": results}, indent=1, default=float) + chr(10), encoding="utf-8", newline=chr(10))
