"""LOCAL correction candidate (not a replay: no writer gate, no receipt of its own, no candidate file) on the production path of the repair loop: the writer's chain in memory from the shaping preflight through apex lift, source-fit, retopology, notch refine,
the retopology-section corrections and post-fit; then the SAME measurement suite and gate inventory the full replay uses (tools/phase/local_checks, T12 included), the repair decision (repair_cycle.decide against the best accepted step), the retained history
(contracts/pipeline/repair-history.jsonl) and the allowance ledger's local_revision row (tools/phase/repair_step.record_step).  The METHOD comes from the policy and the history (repair_step.choose_method) unless it is named; the plan keys it binds are the
product's own (contracts/components/lord-z/repair-regions.json: method_bindings).

python -B local_candidate_chain.py LABEL --base-report R.json --base-artifacts A.pkl --defect-kind KIND [--method M] [--parent LABEL] [--from-pkl P.pkl] [--out OUT.pkl] [--dry]
  --from-pkl  reuse that candidate's fitted source (hV/hF) and start at the retopology;  --dry  measure and decide but append nothing (no history row, no ledger row)."""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
import sys                                                                                                           # noqa: E402
sys.path.insert(0, str(REPO))
from tools.phase import local_checks as LC, repair_cycle as RC, repair_step as RS, s6t_make as MK, s6t_run as T, trousers_full_replay as FR, trousers_instruments as TI_      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("label")
ap.add_argument("--base-report", required=True)
ap.add_argument("--base-artifacts", required=True)
ap.add_argument("--defect-kind", required=True)
ap.add_argument("--method")
ap.add_argument("--parent")
ap.add_argument("--from-pkl")
ap.add_argument("--out")
ap.add_argument("--dry", action="store_true")
a = ap.parse_args()
S = Path("C:/Users/developer/AppData/Local/Temp/claude/cycle3")
product = json.loads((REPO / "contracts/components/lord-z/repair-regions.json").read_text(encoding="utf-8"))
method = a.method or RS.choose_method(product["component"], product["item_class"], a.defect_kind, product="lord-z", lineage="lord-z/base-v1/clothing-ready/ship")
if a.method and a.method != RS.choose_method(product["component"], product["item_class"], a.defect_kind, product="lord-z", lineage="lord-z/base-v1/clothing-ready/ship"):
    print("NOTE: %s is not the next untried method for %s; the history/policy would choose %s" % (a.method, a.defect_kind, RS.choose_method(product["component"], product["item_class"], a.defect_kind, product="lord-z", lineage="lord-z/base-v1/clothing-ready/ship")), flush=True)
out = S / "trace" / ("chain-" + a.label)
out.mkdir(parents=True, exist_ok=True)
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", str(out), "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035", "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit",
         "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005", "--layer-cap", "0.007,0.55,0.70", "--budget", "10500",
         "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]})]
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
plan_change = product.get("method_bindings", {}).get(method, {})
kw["hybrid"] = {**kw["hybrid"], **plan_change}                                                                        # the method's own plan keys (product file), nothing else changes
hybrid, shape_cfg, lobes = kw["hybrid"], kw["shape_cfg"], kw["lobes"]
t0 = time.time()
if a.from_pkl:
    prev = pickle.loads(Path(a.from_pkl).read_bytes())
    hV, hF, Ws, inv, ch = prev["hV"], prev["hF"], prev["Ws"], prev["inv"], {"G": prev["G"], "keep": prev["keep"], "snaps": prev["snaps"]}
    Fh = prev["Fh"]
    b = np.load(kw["body_npz"])
    BV, BF, parts = b["V"].astype(float), b["F"].astype(np.int64), T.body_parts()
else:
    ch = T.preflight(**kw)
    if ch["refusals"]:
        raise SystemExit("shaping refused: %s" % ch["refusals"][0]["stage"])
    Ws, Fh, inv = ch["Ws"], ch["Fh"], ch["inv"]
    BV, BF, parts, lm = ch["BV"], ch["BF"], T.body_parts(), ch["lm"]
    used, inv2 = np.unique(Fh.reshape(-1), return_inverse=True)
    hV, hF = Ws[used], inv2.reshape(-1, 3)
    hV, _ = T.crotch_apex_lift(hV, hF, lm["z_crotch"] - TI_.HUG_MM / 1000.0 - TI_.BRIDGE_SLACK_M, hybrid["crotch_lift"])
    hV, sf = T.source_fit(hV, hF, BV, BF, parts, law=hybrid.get("source_fit_law"))
print("source fit done %.0fs" % (time.time() - t0), flush=True)
loV, loF, cen0, corr, md_hi, topo = T.retopologise(hV, hF, kw["budget"], BV, BF, parts, t0, refine_limit_mm=float(hybrid.get("refine_limit_mm", 3.6)))
loV, loF, _n = T.refine_notch_edges(loV, loF, parts, BV, md_hi)
if hybrid.get("shard_relax"):
    loV, _sr = T.apply_shard_relax(loV, loF, md_hi, hybrid["shard_relax"])
if hybrid.get("rim_smooth"):
    loV, _rs = T.apply_waist_rim_smooth(loV, loF, BV, parts, hybrid["rim_smooth"])
loV, om = T.apply_outline_match(loV, loF, hV, hF, hybrid["outline_match"], BV, parts)
V2, fit = T.run_post(loV, loF, BV, BF, parts, hybrid, lobes, shape_cfg)
print("post-fit done %.0fs" % (time.time() - t0), flush=True)
if a.out:
    Path(a.out).write_bytes(pickle.dumps({"Ws": Ws, "inv": inv, "G": ch["G"], "keep": ch["keep"], "Fh": Fh, "used": None, "hV": hV, "hF": hF, "loV": loV, "loF": loF, "V2": V2, "corr": {k: corr[k] for k in ("p95_mm", "max_mm")},
                                          "T9": fit["displacement"]["zones"], "T4": fit["required_push_max_mm"], "snaps": ch["snaps"]}, protocol=4))
base_rep = json.loads(Path(a.base_report).read_text(encoding="utf-8"))
art = pickle.loads(Path(a.base_artifacts).read_bytes())
rec = LC.measure(V2, loF, fit, base_rep["receipt"], art, kw["body_npz"], extra_receipt={"correspondence": corr})
evidence = REPO / "docs/r14/evidence/f4/support-trace" / ("local-%s-measure.json" % a.label)
if not a.dry:
    evidence.write_text(json.dumps({"label": a.label, "method": method, "numbers": LC.numbers(rec), "gates": LC.gates(rec)[0]}, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
regions = RC.evaluate_regions(V2, loF, {n: {"centre": r["centre"], "radius_m": r["radius_m"]} for n, r in product["regions"].items()})
row = RS.record_step(product=product["product"], component=product["component"], lineage="lord-z/base-v1/clothing-ready/ship", label=a.label, kind="local_candidate", rec=rec, regions=regions, targets=sorted(product["regions"]), method=method,
                     defect_kind=a.defect_kind, plan_change=plan_change, parent=a.parent, source_sha256=base_rep["receipt"]["source_sha256"], evidence=[str(evidence.relative_to(REPO))] if not a.dry else [], fingerprint=FR.invocation_fingerprint(kw),
                     code_digest=FR.code_digest(), authority="repair loop", note="local candidate", append=not a.dry, ledger=not a.dry)
print(json.dumps({k: row[k] for k in ("label", "method", "decision", "reasons", "numeric_readiness", "failed_gates", "unmeasured_gates", "visual", "overall", "numbers")}, indent=1, default=float))
