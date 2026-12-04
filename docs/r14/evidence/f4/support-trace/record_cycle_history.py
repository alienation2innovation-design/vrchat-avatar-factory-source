"""Populate the retained repair history (contracts/pipeline/repair-history.jsonl, tools/phase/repair_step) with the bounded cycle's actual steps, each judged by the production path: the replay's own measurement suite on the candidate's exact bytes
(tools/phase/local_checks), the complete stage-defined gate inventory (T12 included), repair_cycle.decide against the best accepted step, the registry's visual status for those bytes, and the allowance ledger's local_revision record.

c1-c3 are RECONSTRUCTED from the retopologised shells the local chain saved (loV/loF in scratch): the current post-fit is re-run on each and the result is checked against the chain's own saved final shell before it is measured.  They are therefore
local candidates measured AFTER the fact (the cycle itself never measured T12 locally: lesson L-121); their fingerprint and code digest are left empty, so none of them can satisfy a full replay's readiness check.
python -B record_cycle_history.py SCRATCH_CYCLE3"""
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import local_checks as LC, repair_cycle as RC, repair_step as RS, s6t_make as MK, s6t_run as T      # noqa: E402

S = Path(sys.argv[1])
ST = "docs/r14/evidence/f4/support-trace/"
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", str(S / "keep-nowrite"), "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035", "--snap", "0.014", "0.034", "--eps", "0.3",
         "--source-fit", "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005", "--layer-cap", "0.007,0.55,0.70", "--budget", "10500",
         "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]})]
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
hybrid, shape_cfg, lobes = kw["hybrid"], kw["shape_cfg"], kw["lobes"]
b = np.load(kw["body_npz"])
BV, BF, parts = b["V"].astype(float), b["F"].astype(np.int64), T.body_parts()
rep = {t: json.loads(Path(REPO / ST / ("full-replay-%s.json" % t)).read_text(encoding="utf-8")) for t in ("m15", "m16")}
art = {t: pickle.loads((S / ("%s_artifacts.pkl" % t)).read_bytes()) for t in ("m15", "m16")}
regdoc = json.loads((REPO / "contracts/components/lord-z/repair-regions.json").read_text(encoding="utf-8"))
regions = {n: {"centre": r["centre"], "radius_m": r["radius_m"]} for n, r in regdoc["regions"].items()}
TARGETS = sorted(regions)
SOURCE = "976064607a3cbf96e04ebd1f638229a13c43f828d378582a9a6fa4d6592d4bfb"
COMMON = dict(product="lord-z", component="trousers", lineage="lord-z/base-v1/clothing-ready/ship", source_sha256=SOURCE)


def load(tag):
    z = np.load(io.BytesIO(art[tag]["trousers.npz"]))
    return z["V"].astype(float), z["F"]


PENDING = []


def step(**k):
    """Phase 1 measures everything (slow, appends nothing); phase 2 records the steps in order (fast), so a failure while measuring leaves the retained history untouched."""
    for e in k.get("evidence", []):
        assert (REPO / e).is_file(), e
    PENDING.append(k)


V, F = load("m15")
step(label="m15", kind="diagnostic_replay", rec=rep["m15"]["measurements"], regions=RC.evaluate_regions(V, F, regions), targets=TARGETS, defect_kind="CRUMPLE", geometry_changing=True, evidence=[ST + "full-replay-m15.json"],
     authority="Gary, typed directly (memo rev 7)", note="the baseline of the cycle: every required numeric gate passes, visual BLOCKED (hip crease and waviness unchanged)")
CAND = [("c1", "relax_displacement_field", "CRUMPLE", {"lobe_flatten_field_smooth_m": 0.010}, "m15", "chain_c1.pkl", "c1-roughness-vs-m15.json", "lobe-flatten displacement-field relaxation"),
        ("c2", "outlier_relax", "CRUMPLE", {"shard_relax": hybrid.get("shard_relax")}, "c1", "chain_c2.pkl", "c2-roughness-vs-m15.json", "c1 + retopology shard relax"),
        ("c3", "rim_fair", "JAGGED_RIM", {"rim_smooth": hybrid.get("rim_smooth")}, "c2", "chain_c3.pkl", "c3-roughness-vs-m15.json", "c2 + capped waist-rim smoothing (the candidate that became m16)")]
for label, method, kind, plan, parent, pkl, evid, note in CAND:
    d = pickle.loads((S / "trace" / pkl).read_bytes())
    loV, loF = d["loV"], d["loF"]
    V2, fit = T.run_post(loV, loF, BV, BF, parts, hybrid, lobes, shape_cfg)
    drift = float(np.abs(V2 - d["V2"]).max() * 1000.0)
    print(label, "re-run post-fit vs the chain's saved final shell: max diff %.4f mm" % drift, flush=True)
    rec = LC.measure(V2, loF, fit, rep["m16"]["receipt"], art["m16"], kw["body_npz"])
    out = REPO / ST / ("local-%s-measure.json" % label)
    out.write_text(json.dumps({"label": label, "reconstructed_from": "saved retopologised shell; post-fit re-run on current code", "post_fit_rerun_vs_saved_final_max_mm": drift, "numbers": LC.numbers(rec), "gates": LC.gates(rec)[0]}, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
    step(label=label, kind="local_candidate", rec=rec, regions=RC.evaluate_regions(V2, loF, regions), targets=TARGETS, method=method, defect_kind=kind, plan_change=plan, parent=parent, evidence=[ST + evid, ST + "local-%s-measure.json" % label],
         authority="Block D bounded repair cycle (local candidate; T12 reconstructed after the fact)", note=note + "; reconstructed on current code from the saved shell")
V, F = load("m16")
step(label="m16", kind="diagnostic_replay", rec=rep["m16"]["measurements"], regions=RC.evaluate_regions(V, F, regions), targets=TARGETS, defect_kind="CRUMPLE", parent="c3", geometry_changing=True, evidence=[ST + "full-replay-m16.json"],
     authority="Block D: the one full verification replay", note="the replay's own measurement; T12 join 0.8162 fails")
lift = json.loads((REPO / ST / "post-retopology-lift-measure-m16.json").read_text(encoding="utf-8"))
ab = pickle.loads((S / "lift_AB.pkl").read_bytes())
for tag, name in (("A", "A_before_post_fit"), ("B", "B_on_final_bytes")):
    Vx, Fx = ab[tag]
    # re-measure from the saved candidate bytes so the history row carries the full record, not the summary
    fitx = None
    if tag == "A":
        pre = np.load(io.BytesIO(art["m16"]["trousers.prefit.npz"]))
        zc = rep["m16"]["measurements"]["landmarks"]["z_crotch"]
        from tools.phase import trousers_instruments as TI_
        VA, _ = T.crotch_apex_lift(pre["V"].astype(float), pre["F"].astype(np.int64), zc - TI_.HUG_MM / 1000.0 - TI_.BRIDGE_SLACK_M, hybrid["crotch_lift"])
        _, fitx = T.run_post(VA, Fx, BV, BF, parts, hybrid, lobes, shape_cfg)
    else:
        fitx = rep["m16"]["receipt"]["fit"]
    rec = LC.measure(Vx, Fx, fitx, rep["m16"]["receipt"], art["m16"], kw["body_npz"])
    assert LC.candidate_sha(rec) == lift[name]["candidate_sha256"], "re-measured bytes differ from the saved measurement"
    step(label="lift-" + tag, kind="measurement", rec=rec, regions=RC.evaluate_regions(Vx, Fx, regions), targets=TARGETS, method="apex_lift_post_retopology", defect_kind="JOIN_HEIGHT", plan_change={"post_retopology_apex_lift": tag},
         parent="m16", geometry_changing=True, evidence=[ST + "post-retopology-lift-measure-m16.json"], authority="c971: measure the lift before recommending it", note="placement %s; a proposed correction measured on the saved m16 stages, not a replay" % name)
for k in PENDING:
    row = RS.record_step(**COMMON, **k)
    print(row["id"], row["label"], row["decision"], row["numeric_readiness"], row["failed_gates"], row["visual"], row["overall"], row["reasons"], flush=True)
print("history rows:", len(RS.read()))
