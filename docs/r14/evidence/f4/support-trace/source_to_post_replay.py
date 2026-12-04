"""HOST DIAGNOSTIC (cycle 3; no writer gate, no ledger row, NOTHING SAVED, never a candidate): the writer's own replay entry points (retopologise and run_post are stage functions 'so a tuning replay from a saved fitted source shell runs
EXACTLY the writer's retopology') applied to attempt 1's saved fitted source shell, to see whether source-fit, the retopology and the post-fit pass the production guards under the corrected source-fit law before attempt 2 is spent.

python -B docs/r14/evidence/f4/support-trace/source_to_post_replay.py <attempt_dir>      writes source-to-post-replay.json beside this file."""
import json, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_make as MK, s6t_run as T, deformation_integrity as DI

d = Path(sys.argv[1])
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", str(d), "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035", "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit",
         "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005", "--layer-cap", "0.007,0.55,0.70", "--budget", "10500"]
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
hybrid, shape_cfg, lobes = kw["hybrid"], kw["shape_cfg"], kw["lobes"]
z = np.load(d / "trousers.source.npz")
W, inv, G = T.weld_map(z["V"].astype(float), z["F"])
used, inv2 = np.unique(G.ravel(), return_inverse=True)
hV, hF = W[used], inv2.reshape(-1, 3)
BODY = np.load("C:/s/z1/lod-z2.npz")
BV, BF = BODY["V"].astype(float), BODY["F"]
parts = T.body_parts()
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE_NOTHING_SAVED", "source_faces": int(len(hF))}
t0 = time.time()
tri = hV[hF]
area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)
from tools.phase import budget_ledger as BLG
budget = area / BLG.allocation_for("trousers")["delivery_tris"]
V1, sf = T.source_fit(hV, hF, BV, BF, parts, law=hybrid.get("source_fit_law"))
try:
    r = DI.require_intact(hV, V1, hF, stage="source-fit", collapse_budget_m2=budget)
    rep["source_fit"] = {"pass": True, "max_edge_stretch": r["max_edge_stretch"], "sub_resolution_faces": r["sub_resolution_collapsed_faces"], "moved_max_mm": sf["moved_max_mm"], "clearance": sf["clearance"], "tail_rim": {k: sf["tail_rim"][k] for k in ("clearance_before_mm", "clearance_after_mm")}}
except DI.DeformationError as e:
    rep["source_fit"] = {"pass": False, "problems": e.report["problems"], "max_edge_stretch": e.report["max_edge_stretch"]}
print(json.dumps(rep["source_fit"], default=float), "%.0fs" % (time.time() - t0), flush=True)
if rep["source_fit"]["pass"]:
    loV, loF, cen0, corr, md_hi, topo = T.retopologise(V1, hF, 10500, BV, BF, parts, t0)
    rep["retopology"] = {"triangles": int(len(loF)), "rim_census": topo.get("rim_census") if isinstance(topo, dict) else None}
    print("retopology", rep["retopology"], "%.0fs" % (time.time() - t0), flush=True)
    loV, loF, nsplit = T.refine_notch_edges(loV, loF, parts, BV, md_hi)
    T.GUARD.clear(); T.GUARD.update(collapse_budget_m2=budget, collapse_spent_m2=0.0)                  # the writer's cumulative one-product-triangle budget also governs the post-fit ledger steps
    try:
        V2, fit = T.checked_post(loV, loF, BV, BF, parts, hybrid, lobes, shape_cfg, d)
        rep["post_fit"] = {"pass": True, "within_cap": fit["within_cap"], "applied_displacement_max_mm": fit["applied_displacement_max_mm"], "tail_rim_clearance_final_mm": fit["tail_rim"].get("clearance_final_bytes_mm"), "violating_vertices_before": fit["violating_vertices_before"]}
        r2 = DI.require_intact(loV, V2, loF, stage="post-fit", collapse_budget_m2=budget)
        rep["post_fit"]["guard"] = {"pass": True, "max_edge_stretch": r2["max_edge_stretch"]}
    except DI.DeformationError as e:
        rep["post_fit"] = {"pass": False, "stage": e.report["stage"], "problems": e.report["problems"], "max_edge_stretch": e.report["max_edge_stretch"]}
    print(json.dumps(rep["post_fit"], default=float), "%.0fs" % (time.time() - t0), flush=True)
Path(__file__).with_name("source-to-post-replay.json").write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
