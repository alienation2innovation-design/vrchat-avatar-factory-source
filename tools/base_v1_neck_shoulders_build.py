"""Build the neck-shoulders candidate: host construction, then the ONE gated Blender writer (blender_scripts/authoring/base_v1_torso_package.py with region = neck-shoulders).

    python tools/base_v1_neck_shoulders_build.py --iteration v1-ns2 --scratch <dir> [--diagnostic] [--plan-only]

  1. plan      : tools.ns_host_plan (source-bound parameters, head plane by detector, input ring read from the QUEUED torso candidate and pinned by sha, A1)
  2. construct : factory.avatar.neck_build (inner region, planned rings, loft strips) -> the ONE mesh the writer will save (M10: this saved plan is the plan that is gated, built and re-checked)
  3. receipt   : SOURCE_SURFACE_RETOPOLOGY - per-vertex correspondence of the DERIVED interior; ring and strip vertices are declared CONSTRUCTED zones
  4. gate+write: writer_gate profile `neck-shoulders` (diagnostic on a PENDING torso only with the A1 pin), then writer_progress.run_visible_writer -> .blend + report
"""
import argparse
import os
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import neck_build as NB, neck_launch as NL, neck_region as N, region_gates  # noqa: E402
from tools import ns_host_plan as HP  # noqa: E402

OUT_DIR = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/neck-shoulders")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pinned_blender():
    from factory.avatar import torso_board
    return torso_board.pinned_blender(REPO)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--evidence-dir", default=None)
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    a = ap.parse_args(argv)
    it = a.iteration
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    out = Path(a.out_dir) / f"lord-z-neck-shoulders-{it}.blend"
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists (never overwrite a kept build)")
    evidence = Path(a.evidence_dir) if a.evidence_dir else HP.OUT
    plan_result, objs, ctx = HP.plan(evidence)
    rv, rf, loops, named, ring_rows, ring_pts, head_plane, alloc = objs
    prm = ctx["params"]
    margin = 0.012                                    # surface beyond every ring plane to cut on (the decimate-first order)
    big = N.extract_region_planes(ctx["master"][0], ctx["master"][1], girdle_z=prm["girdle_z"], shoulder_planes=prm["shoulder_planes"], head_plane=prm["head_plane"], window_z=(prm["girdle_z"] - 0.15 - margin, None),
                                  window_x=prm["window_x"] + margin, offsets={"input": -margin, "head": -margin, "shoulder": -margin}, trunk_margin_m=margin)
    extract = lambda v_, f_, off: N.extract_region_planes(v_, f_, girdle_z=prm["girdle_z"], shoulder_planes=prm["shoulder_planes"], head_plane=prm["head_plane"], offsets=off, snap_epsilon_m=0.0008)
    h_edge = float(alloc["target_edge_m"])
    inner_offsets = {"input": 0.0025, "shoulder": 0.0025, "head": 0.85 * h_edge}
    # Part D D2: both sides of the input ring share one first-row offset: the torso's own, measured on its export
    tz = np.load(HP.TORSO_JOB / "delivered.npz")
    _pts, t_loop = N.input_ring_from_export(HP.TORSO_JOB / "delivered.npz", plane_z=prm["girdle_z"])
    torso_off = N.first_row_offset(tz["V"].astype(np.float64), tz["F"].reshape(-1, 3).astype(np.int64), t_loop)["offset_m"]
    tries, best = [], None
    for attempt in range(6):
        try:
            cand = NB.build_candidate(rv, rf, loops, big=(big["vertices"], big["faces"]), extract=extract, input_ring_points=ring_pts, allocation=alloc, k_rows=5, inner_offsets=inner_offsets, match_input=True,
                                      protect_features=os.environ.get("AF_PROTECT_FEATURES", "1") == "1", project_strips=os.environ.get("AF_PROJECT_STRIPS", "0") == "1")
        except RuntimeError as exc:                    # an offset that blocks the cut of the decimated mesh: step back toward the last offset that worked
            tries.append({"input_plane_offset_mm": round(inner_offsets["input"] * 1000, 3), "refused": str(exc)[:120]})
            if best is None:
                raise
            inner_offsets["input"] = 0.5 * (inner_offsets["input"] + best[1])
            continue
        achieved = N.first_row_offset(cand["vertices"], cand["faces"], cand["ring_ids"]["input"])["offset_m"]
        ratio = N.join_offset_ratio(achieved, torso_off)
        tries.append({"input_plane_offset_mm": round(inner_offsets["input"] * 1000, 3), "first_row_offset_mm": round(achieved * 1000, 3) if achieved else None, "join_offset_ratio": round(ratio, 3) if ratio else None})
        if best is None or (ratio is not None and ratio < 0.8 * best[2]):                # a larger input offset is kept only when it really closes the gap (it narrows the armpit web: ns7/ns8 left shoulder ratio 13)
            best = (cand, inner_offsets["input"], ratio if ratio is not None else 9.9)
        if ratio is not None and ratio <= 1.08 or os.environ.get("AF_MATCH_OFFSETS", "0") != "1":      # Part E E0: offset matching withdrawn; one build, the ratio is reported only
            break
        inner_offsets["input"] = float(np.clip(inner_offsets["input"] * torso_off / max(achieved or 1e-9, 1e-9), 0.5 * inner_offsets["input"], min(2.0 * inner_offsets["input"], 0.0065)))
    built = best[0]
    V, F, ring_ids = built["vertices"], built["faces"], built["ring_ids"]
    built["report"]["join_offset_tries"] = tries
    metrics = N.neck_metrics(V, F, rv, rf, allocation_window=alloc["window"], input_ring_points=ring_pts, feature_rows=True, pin_offsets={"input": torso_off})
    problems = region_gates.problems("neck-shoulders", metrics)

    # ---- the saved plan (M10), the source region, the parameter set, the receipt ------------------------------------------------------------------------------
    plan_npz = scratch / f"plan-{it}.npz"
    np.savez(plan_npz, V=np.asarray(V, np.float64), F=np.asarray(F, np.int32).ravel(), F_len=np.full(len(F), 3, np.int32))
    region_npz = scratch / f"source-region-{it}.npz"
    np.savez(region_npz, V=np.asarray(rv, np.float64), F=np.asarray(rf, np.int32).ravel(), F_len=np.full(len(rf), 3, np.int32))
    rings_json = scratch / f"rings-{it}.json"
    rings_json.write_text(json.dumps({k: {"loop": v} for k, v in ring_ids.items()}), "utf-8")
    pin = dict(plan_result["input_ring_pin"])
    pin.pop("problems", None)
    pin.pop("invalidation", None)
    params = {"schema": NL.SCHEMA, "product": "lord-z", "component": "neck-shoulders", "source_sha256": plan_result["source"]["glb_sha256"],
              "parameters": {"upper_girdle_z_m": ctx["params"]["girdle_z"], "shoulder_planes": plan_result["shoulder_planes"],
                             "head_plane": {"centre": list(map(float, head_plane[0])), "normal": list(map(float, head_plane[1])), "method": plan_result["head_plane"]["method"], "plateau": plan_result["head_plane"]["plateau"]},
                             "ring_offsets_m": inner_offsets,
                             "armpit_web_constraint": plan_result.get("armpit_web_constraint"),
                             "allocation": {k: alloc[k] for k in ("window", "target_tris", "target_edge_m", "density_per_m2")},
                             "input_ring_pin": pin, "human_decision_holds": plan_result["human_decision_holds"]},
              "origin": "tools/ns_host_plan.py (detectors on the registered source; torso parameter set for the girdle and shoulder planes)"}
    param_path = REPO / NL.PARAMETERS_REL
    param_path.write_text(json.dumps(params, indent=1, default=float), "utf-8")
    ss = built["source_surface"]
    der = np.asarray(built["derived_ids"], np.int64)
    _p, dist, _f = ss.closest(V[der], k=24)
    corr = {"derived_vertices": int(len(der)), "max_mm": float(dist.max() * 1000), "mean_mm": float(dist.mean() * 1000), "tolerance_mm": NL.TOLERANCE_MM}
    receipt = {"schema": "af-source-derivation-receipt/1", "declaration": "SOURCE_SURFACE_RETOPOLOGY", "region": "neck-shoulders", "source": {"sha256": params["source_sha256"], "meshy_task_id": plan_result["source"]["meshy_task_id"]},
               "source_parameters": {"path": str(param_path), "sha256": sha(param_path)}, "source_region": {"path": str(region_npz), "sha256": sha(region_npz), "faces": int(len(rf))},
               "correspondence": corr, "constructed_zones": {"rings": list(ring_ids), "ring_vertices": {k: len(v) for k, v in ring_ids.items()}, "ring_drift_from_raw_cut_mm": {k: built["report"]["ring_drift_from_raw_cut"][k]["max_mm"] for k in ring_ids},
                                                             "strip_triangles": int(len(F) - built["strip_face_start"]), "rows": built["report"]["rows"]},
               "plan_sha256": sha(plan_npz), "construction": built["report"], "gate_problems_at_plan": problems}
    receipt_p = scratch / f"derivation-receipt-{it}.json"
    receipt_p.write_text(json.dumps(receipt, indent=1, default=float), "utf-8")
    (scratch / f"metrics-{it}.json").write_text(json.dumps({"metrics": metrics, "problems": problems}, indent=1, default=float), "utf-8")
    print(json.dumps({"plan_sha256": sha(plan_npz), "faces": int(len(F)), "gate_problems": problems, "correspondence": corr}, indent=1))
    if problems and not a.diagnostic:
        print("COMPAT REFUSED (nothing launched):", problems)
        return 2
    if a.plan_only:
        return 0

    glb = plan_result["source"]
    from factory import source_authority
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    wspec = {"region": "neck-shoulders", "object_name": "Neck_Shoulders", "capture_z": 1.40, "plan_npz": str(plan_npz), "plan_sha256": sha(plan_npz), "rings_json": str(rings_json), "out": str(out),
             "progress_dir": str(scratch / f"progress-{it}"), "task_id": "r15-neck-shoulders", "source_sha256": authority["glb_sha256"],
             "status_label": "DIAGNOSTIC_NOT_PROMOTABLE" if a.diagnostic else "PENDING_GARY_VISUAL_APPROVAL",
             "not_label": ("DIAGNOSTIC build: not a candidate, never queued, promoted or published" if a.diagnostic else "NOT a production-approved body: candidate for Gary's visual review")}
    wspec_p = scratch / f"writer-spec-{it}.json"
    wspec_p.write_text(json.dumps(wspec, indent=1), "utf-8")
    runner = scratch / f"writer-runner-{it}.py"
    runner.write_text("import subprocess,sys\nsys.exit(subprocess.run([%r,'-b','--factory-startup','--python-exit-code','1','--python',%r,'--',%r]).returncode)\n"
                      % (pinned_blender(), str(REPO / "blender_scripts/authoring/base_v1_torso_package.py"), str(wspec_p)))
    launch = {"profile": "neck-shoulders", "task_id": "r15-neck-shoulders", "region": "neck-shoulders", "source_sha256": authority["glb_sha256"],
              "sources": [{"role": "neck_master", "path": str(authority["glb_path"]), "sha256": authority["glb_sha256"]}], "metrics": metrics,
              "derivation": {"declaration": "SOURCE_SURFACE_RETOPOLOGY", "receipt_path": str(receipt_p), "receipt_sha256": sha(receipt_p)},
              "input_pin": pin, "input_pin_plane_z": float(ctx["params"]["girdle_z"])}
    if a.diagnostic:
        launch.update({"diagnostic": True, "label": "DIAGNOSTIC", "diagnostic_problems": problems})
    run_spec = {"repo_root": str(REPO), "product": "lord-z", "candidate_name": f"neck-shoulders {it} ({'DIAGNOSTIC, not promotable' if a.diagnostic else 'PENDING_GARY_VISUAL_APPROVAL'})",
                "writer_cmd": [sys.executable, str(runner)], "progress_dir": str(scratch / f"progress-{it}"), "input_path": str(authority["glb_path"]), "stage": "base_v1_neck_shoulders",
                "operation": f"neck-shoulders-{it}", "output_path": str(out), "log_path": str(scratch / f"writer-{it}.log"), "max_gap_s": 120.0, "start_grace_s": 120.0, "enforce": True, "launch": launch, "preamble": __import__("factory.avatar.writer_progress", fromlist=["gate_lines"]).gate_lines(problems)}
    run_p = scratch / f"run-{it}.json"
    run_p.write_text(json.dumps(run_spec, indent=1, default=str))
    r = subprocess.run([sys.executable, "-m", "factory.avatar.writer_progress", "run", "--spec", str(run_p)], cwd=str(REPO))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
