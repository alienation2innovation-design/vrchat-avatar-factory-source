"""COMPLETE POST-FIT REPLAY (host; no writer gate, no ledger row, NO geometry file): the authorized attempt's exact code path (`s6t_make --finish-from-prefit ... --dry-run`) on the exact saved cycle3-a2 prefit, followed by the final-candidate
measurements of the in-memory result (`s6t_checks.evaluate`), topology, triangle allocation, and the carried-forward upstream failures.  Records its exact inputs and code version.

python -B docs/r14/evidence/f4/support-trace/postfit_full_replay.py [--label NAME]
writes postfit-full-replay-<label>.json beside this file. Exit 0 only when the
completed replay qualifies on every required geometry measurement. Completion
alone is not qualification. --check-report PATH assesses saved evidence without
running geometry; launch additionally checks its recorded input/code bindings."""
import copy, hashlib, io, json, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import postfit_replay_acceptance as PRA

if "--check-report" in sys.argv:
    report = json.loads(Path(sys.argv[sys.argv.index("--check-report") + 1]).read_text(encoding="utf-8"))
    qualification = PRA.assess(report)
    print(json.dumps({"replay_completed": report.get("replay_completed"), "qualification": qualification}, indent=1))
    sys.exit(0 if qualification["qualified_for_attempt"] else 1)

import numpy as np
from tools.phase import s6t_make as MK, s6t_run as T, s6t_checks as CK, repair_launch_gate as RLG
from tools.phase import s6_shell as SH, budget_ledger as BLG

label = sys.argv[sys.argv.index("--label") + 1] if "--label" in sys.argv else "run"
A2 = Path("C:/Users/developer/AppData/Local/Temp/claude/cycle3/a2")
PREFIT = A2 / "trousers.prefit.npz"
SHA = "b8da715868cc74c7f3260789b3c394a8bde898cf3917d0e0374d0cf601891d0d"
NEW = "C:/Users/developer/AppData/Local/Temp/claude/cycle3/a3-finish"
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", NEW, "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035", "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit",
         "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005", "--layer-cap", "0.007,0.55,0.70", "--budget", "10500",
         "--profile-over", json.dumps({"z_smooth": 2, "th_dilate": 1, "clear_ramp": [[0.45, 0.02], [0.6, 0.01], [0.72, 0.0038]]}),
         "--finish-from-prefit", str(PREFIT), "--expect-prefit-sha", SHA, "--upstream-dir", str(A2)]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()      # noqa: E731
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=REPO).stdout.strip()      # noqa: E731
b = RLG.load_binding()["bindings"][0]
before = RLG.status(b)
rep = {"kind": "POSTFIT_FULL_REPLAY_NO_GEOMETRY_FILE", "label": label,
       "inputs": {"prefit": {"path": str(PREFIT), "sha256": sha(PREFIT)}, "expected_prefit_sha256": SHA, "upstream_source": sha(A2 / "trousers.source.npz"), "upstream_fitted_source": sha(A2 / "trousers.fitted_source.npz"), "albedo": sha(A2 / "trousers_source_albedo.png"),
                  "body": sha("C:/s/z1/lod-z2.npz"), "meshy_glb": sha("C:/Projects/vrchat-avatar-factory/builds/_vault/generation/meshy/01a15d6f-029e-7704-b008-0ffb38f1f7a6/model.glb"), "intent_record": sha(REPO / "contracts/components/lord-z/intent/trousers.json"),
                  "lobe_seeds": sha("C:/s/t3/seeds.npz"), "args": FLAGS},
       "code": {"git_head": git("rev-parse", "HEAD"), "git_dirty_files": [l for l in git("status", "--short").splitlines() if "docs/reviews/CODEX" not in l and "START-HERE" not in l],
                "tools_sha256": {n: sha(REPO / n) for n in PRA.CODE_FILES}}}
rep["authorization"] = {k: b[k] for k in ("product", "component", "lineage")}
rep["authorization"]["disposition"] = {"path": b["disposition"]["path"], "sha256": sha(REPO / b["disposition"]["path"])}
paths = {"prefit": PREFIT, "upstream_source": A2 / "trousers.source.npz", "upstream_fitted_source": A2 / "trousers.fitted_source.npz",
         "albedo": A2 / "trousers_source_albedo.png", "body": "C:/s/z1/lod-z2.npz",
         "meshy_glb": "C:/Projects/vrchat-avatar-factory/builds/_vault/generation/meshy/01a15d6f-029e-7704-b008-0ffb38f1f7a6/model.glb",
         "intent_record": REPO / "contracts/components/lord-z/intent/trousers.json", "lobe_seeds": "C:/s/t3/seeds.npz"}
rep["input_files"] = {k: {"path": str(p), "sha256": sha(p)} for k, p in paths.items()}
assert rep["inputs"]["prefit"]["sha256"] == SHA, "the prefit's bytes are not the authorized ones"
r = MK.main(FLAGS + ["--dry-run"])
rec = r["receipt"]
rep["replay"] = {"reproduction": r["repro"], "triangles": int(len(r["loF"])), "allocation_delivery_tris": BLG.allocation_for("trousers")["delivery_tris"], "stage_integrity": [{"stage": x["stage"], "max_edge_stretch": round(float(x["max_edge_stretch"]), 2), "newly_collapsed_faces": x["newly_collapsed_faces"],
                 "flatten_exempt": x.get("flatten_zone_collapsed_faces"), "sub_resolution_faces": x.get("sub_resolution_collapsed_faces"), "integrity_pass": bool(x.get("pass", False))} for x in r["stage_integrity"]],
                 "post_fit_steps": [{"step": s_["stage"], "max_mm": round(s_["max_mm"], 2), "moved_over_0p1mm": s_["moved_over_0p1mm"], "integrity_pass": bool((s_.get("integrity") or {}).get("pass", False)), "max_edge_stretch": round(float((s_.get("integrity") or {}).get("max_edge_stretch", 0)), 2)} for s_ in r["fit"]["displacement"]["steps"]]}
# measure the in-memory successor with the production final-candidate measurements
V2, F = r["V2"], r["loF"]
buf = io.BytesIO()
np.savez(buf, V=V2.astype(np.float32), F=F.astype(np.int32), UV=np.zeros((len(V2), 2), np.float32))
cand = buf.getvalue()
r2 = copy.deepcopy(rec)
for k, p in (("edited_source", "trousers.source.npz"), ("fitted_source", "trousers.fitted_source.npz"), ("prefit", "trousers.prefit.npz")):
    r2["geometry_sources"][k]["path"] = str((A2 / p).resolve())            # the measurements read the upstream files the receipt will copy (same hashes)
r2["npz_sha256"] = hashlib.sha256(cand).hexdigest()
det = CK.evaluate(A2, r2, cand, derivation_bytes=json.dumps(rec, default=float).encode("utf-8"))
# the SAME measurements on the authorized prefit itself, so every red gate is attributed: inherited from the prefit or made by post-fit
bufp = io.BytesIO()
pz = np.load(PREFIT)
np.savez(bufp, V=pz["V"], F=pz["F"], UV=np.zeros((len(pz["V"]), 2), np.float32))
det0 = CK.evaluate(A2, r2, bufp.getvalue(), derivation_bytes=json.dumps(rec, default=float).encode("utf-8"))
rep["gates_prefit_vs_final"] = {k: {"prefit": det0["gates"][k], "final": det["gates"][k]} for k in det["gates"]}
rep["candidate_in_memory_sha256"] = hashlib.sha256(cand).hexdigest()
rep["measured_candidate"] = det["candidate"]
rep["gates"] = det["gates"]
rep["unmeasured"] = det["unmeasured"]
keep = ("T1_rim_census", "T2_cuff_rings", "T3_tail_rim", "T4_push", "T5_fidelity", "T6_waistband_placement", "T7_fitted_standoff", "T8_outer_envelope", "T9_cumulative_displacement", "T10_silhouette_excess", "T10b_sample_excess", "T11_profile_slope", "T12_crotch_profile", "T13_sash_overlap",
        "T14_billow_sheet_profile", "T15_transition_defects", "T16_tail_opening", "clearance_map", "intent_binding")
rep["measurements"] = {k: det.get(k) for k in keep}
# topology of the in-memory result
W, inv, G = T.weld_map(V2, F)
e = np.sort(np.vstack([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), axis=1)
_, cnt = np.unique(e, axis=0, return_counts=True)
tri = V2[F]
area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
from tools.phase import s2_garment_derive as D_
lab = D_.components(G, len(W))
csz = np.bincount(lab)
rep["component_sizes_faces"] = sorted([int(c) for c in np.bincount(lab[G[:, 0]])[np.unique(lab[G[:, 0]])]], reverse=True)
rep["topology"] = {"triangles": int(len(F)), "boundary_loops": {"loop_sizes": sorted([len(l) for l in SH.boundary_loops(G)], reverse=True)}, "non_manifold_edges": int((cnt > 2).sum()), "degenerate_faces": int((area < 1e-12).sum()),
                   "components": int(len(np.unique(lab))), "within_allocation": bool(len(F) <= BLG.allocation_for("trousers")["delivery_tris"]), "finite": bool(np.isfinite(V2).all())}
# upstream failures carried forward, not reset
fit = r["fit"]
prev = json.load(open(REPO / "docs/r14/evidence/f4/support-trace/cycle3-a2-host-measures.json"))
rep["carried_forward"] = {"T15_prefit_of_this_attempt": {k: prev["T15_transition_defects"].get(k) for k in ("status", "max_abs_slope", "worst_z", "worst_direction", "shelf_heights", "pinches", "ledges")},
                          "T15_final_in_memory": {k: (det["T15_transition_defects"] or {}).get(k) for k in ("status", "max_abs_slope", "worst_z", "worst_direction", "shelf_heights", "pinches", "ledges")},
                          "required_push_max_mm_of_the_prefit": fit["required_push_max_mm"], "push_cap_mm": 8.0, "applied_displacement_max_mm_from_prefit": fit["applied_displacement_max_mm"],
                          "T9_zones": {k: {"max_net_mm": v.get("max_net_mm"), "max_path_mm": v.get("max_path_mm"), "pass": v.get("pass")} for k, v in (fit["displacement"].get("zones") or {}).items()},
                          "upstream_source_fit_moved_max_mm": rec["registration"]["hybrid"]["source_fit"]["moved_max_mm"]}
after = RLG.status(b)
rep["consumed_nothing"] = {"local_used_before_after": [before["local_used"], after["local_used"]], "geometry_files_written": [p.name for p in Path(NEW).glob("*")] if Path(NEW).exists() else []}
rep["replay_completed"] = bool(rep["replay"]["reproduction"]["prefit_reproduced_bit_for_bit"] and all(s_["integrity_pass"] for s_ in rep["replay"]["post_fit_steps"]) and rep["topology"]["non_manifold_edges"] == 0 and rep["topology"]["finite"] and rep["topology"]["within_allocation"])
rep["qualification"] = PRA.assess(rep)
Path(__file__).with_name("postfit-full-replay-%s.json" % label).write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({"replay_completed": rep["replay_completed"], "qualification": rep["qualification"], "reproduction": rep["replay"]["reproduction"], "topology": rep["topology"], "gates": rep["gates"], "consumed_nothing": rep["consumed_nothing"], "carried_forward": rep["carried_forward"]}, indent=1, default=float))
sys.exit(0 if rep["qualification"]["qualified_for_attempt"] else 1)
