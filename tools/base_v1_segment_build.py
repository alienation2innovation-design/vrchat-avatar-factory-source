"""Build one Part B base-body region (overnight order): host construction, then the ONE gated Blender writer (blender_scripts/authoring/base_v1_torso_package.py, region parameter).

    python tools/base_v1_segment_build.py --region upper-arms-elbows --iteration v1-upper-arms-elbows1 --scratch <dir> [--evidence-dir DIR] [--plan-only] [--diagnostic]

  1. define    : factory.avatar.region_defs (rings, planes, pins, seeds from detectors and from the neighbours' pinned rings)
  2. cut       : the source surface on the inner side of every ring plane, the pieces holding the seeds (segment_region.segment_cut)
  3. construct : decimate first, cut the rings on the decimated mesh, loft (neck_build.build_candidate, generic ring list)
  4. receipt   : SOURCE_SURFACE_RETOPOLOGY - per-vertex correspondence of the derived interior; ring and strip vertices are declared constructed zones
  5. gate+write: writer_gate profile = the region (diagnostic on pinned neighbours), then writer_progress -> .blend + report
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
from factory import source_authority  # noqa: E402
from factory.avatar import c5_torso, derivation_contract as DC, neck_build as NB, neck_region as N, region_defs as RD, region_gates, region_launch as RL, region_pins as P, segment_region as S  # noqa: E402

TORSO_JOB = RD.BUILDS / "torso-back-pelvis" / "jobs" / RD.TORSO_IT
MARGIN_M = 0.012


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_master():
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    contract = DC.load(repo_root=REPO, authority=authority)
    V, F, C = c5_torso.load_master(authority["glb_path"])
    V, F, C, _reg = DC.register_and_weld_master(V, F, C, repo_root=REPO, authority=authority, contract=contract)
    return authority, np.asarray(V, float), np.asarray(F, np.int64)


def pinned_blender():
    from factory.avatar import torso_board
    return torso_board.pinned_blender(REPO)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", required=True)
    ap.add_argument("--iteration", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--evidence-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--upstream", default="{}", help="JSON {region: iteration} of the neighbours' diagnostic candidates to pin to")
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    a = ap.parse_args(argv)
    region, it = a.region, a.iteration
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    out_dir = Path(a.out_dir) if a.out_dir else RD.BUILDS / region
    out = out_dir / f"lord-z-{region}-{it}.blend"
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists (never overwrite a kept build)")
    evidence = Path(a.evidence_dir) if a.evidence_dir else RD.evidence_dir(region, it) / "host-plan"
    evidence.mkdir(parents=True, exist_ok=True)

    authority, V, F = load_master()
    d = RD.define(region, V, F, upstream=json.loads(a.upstream))
    rings = d["rings"]
    names = d["ring_names"]
    planes = [(np.asarray(r["centre"], float), np.asarray(r["normal"], float)) for r in rings]
    seeds = d["seeds"]
    reg = S.segment_cut_groups(V, F, rings, seeds, face_filter=d["face_filter"])
    rv, rf, loops = reg["vertices"], reg["faces"], reg["loops"]
    classify = S.make_classifier({r["name"]: r["centre"] for r in rings})
    named = classify([N.ring_report(rv, lp, name=str(k)) for k, lp in enumerate(loops)])
    missing = [nm for nm in names if nm not in named]
    if missing or named["unclassified"]:
        raise SystemExit(f"REFUSED: the cut region's rings do not match the declared rings (missing {missing}, unclassified {len(named['unclassified'])}, loops {len(loops)})")
    tz = np.load(TORSO_JOB / "delivered.npz")
    torso_area = N.mesh_area(tz["V"].astype(float), tz["F"].reshape(-1, 3).astype(np.int64))
    alloc = N.allocation_from_neighbour((20000, 35000), torso_area, N.mesh_area(rv, rf))
    h = float(alloc["target_edge_m"])
    off_factor = float(os.environ.get("AF_FIRST_ROW_FACTOR", "0.85"))              # fix revisions move the first interior row further from the ring (longer transition strips); recorded in the build report
    offsets = {nm: off_factor * h for nm in names}
    pin_by_ring = {r["name"]: r["pin"] for r in rings if r["pin"] is not None}
    for kv in filter(None, os.environ.get("AF_RING_FACTORS", "").split(",")):        # Part E experiment: a longer transition strip on named rings (first row further from the ring), e.g. hip-left:5,hip-right:5
        nm_, fac_ = kv.split(":")
        offsets[nm_] = float(fac_) * offsets[nm_]
    match_offsets = os.environ.get("AF_MATCH_OFFSETS", "0") == "1"      # Part E E0: the D2 offset matching is withdrawn (it moved no dihedral and cost ring ratio); the knob stays for the record
    for nm, pn in pin_by_ring.items():
        if match_offsets and pn.get("first_row_offset_m"):
            offsets[nm] = float(pn["first_row_offset_m"])
    big = S.segment_cut_groups(V, F, rings, seeds, offsets={nm: -MARGIN_M for nm in names}, face_filter=d["face_filter"])
    extract = lambda v_, f_, off: S.segment_cut_groups(v_, f_, rings, seeds, offsets=off, snap_epsilon_m=0.0008)
    pins = {r["name"]: P.pin_points(r["pin"]) for r in rings if r["pin"] is not None}
    pin_list = [r["pin"] for r in rings if r["pin"] is not None]
    scale, tries = float(os.environ.get("AF_TARGET_SCALE", "1.0")), []
    for attempt in range(6):                           # the loft rows add a count the plan cannot know before the rows exist: re-aim the decimation until the build lands inside the density window
        built = NB.build_candidate(rv, rf, loops, big=(big["vertices"], big["faces"]), extract=extract, allocation=alloc, k_rows=int(os.environ.get("AF_K_ROWS", "5")), k_rows_pinned=int(os.environ.get("AF_K_ROWS_PINNED", os.environ.get("AF_K_ROWS", "5"))), inner_offsets=offsets, match_input=True,
                                   ring_names=names, pinned=pins, classify=classify, target_scale=scale,
                                   protect_features=os.environ.get("AF_PROTECT_FEATURES", "1") == "1", project_strips=os.environ.get("AF_PROJECT_STRIPS", "0") == "1")
        n_faces = len(built["faces"])
        achieved = {nm: N.first_row_offset(built["vertices"], built["faces"], built["ring_ids"][nm])["offset_m"] for nm in pin_by_ring if pin_by_ring[nm].get("first_row_offset_m")}
        ratios = {nm: N.join_offset_ratio(achieved[nm], pin_by_ring[nm]["first_row_offset_m"]) for nm in achieved}
        tries.append({"scale": scale, "faces": int(n_faces), "first_row_offset_mm": {k: round(v * 1000, 3) for k, v in achieved.items() if v}, "join_offset_ratio": {k: (round(v, 3) if v else None) for k, v in ratios.items()}})
        in_window = alloc["window"][0] <= n_faces <= alloc["window"][1]
        off_bad = [nm for nm, r_ in ratios.items() if r_ is None or r_ > 1.08] if match_offsets else []
        if in_window and not off_bad:
            break
        for nm in off_bad:                             # secant step: scale the plane offset by what the measured first row missed by
            if achieved.get(nm):
                offsets[nm] = float(np.clip(offsets[nm] * pin_by_ring[nm]["first_row_offset_m"] / achieved[nm], 0.5 * offsets[nm], 2.0 * offsets[nm]))
        if not in_window:
            scale *= float(alloc["target_tris"]) / max(n_faces, 1)
    built["report"]["allocation_tries"] = tries
    built["report"]["first_row_factor"] = off_factor
    built["report"]["first_row_offsets_m"] = {k: float(v) for k, v in offsets.items()}
    Vc, Fc, ring_ids = built["vertices"], built["faces"], built["ring_ids"]
    _der = np.asarray(built["derived_ids"], np.int64)
    Vc = np.array(Vc, float)
    Vc[_der], _d, _f = built["source_surface"].closest(Vc[_der], k=96)          # the build projects with k=24 nearest faces; thin feet and toes can hide the true nearest face, so the receipt's receiver is given a wider search
    metrics = N.neck_metrics(Vc, Fc, rv, rf, allocation_window=alloc["window"], classify=classify, declared=names, pins=pins, feature_rows=True, pin_offsets={nm: pn["first_row_offset_m"] for nm, pn in pin_by_ring.items() if pn.get("first_row_offset_m")})
    problems = region_gates.problems(region, metrics)
    metrics["spine_groove"] = None

    plan_npz = scratch / f"plan-{it}.npz"
    np.savez(plan_npz, V=np.asarray(Vc, np.float64), F=np.asarray(Fc, np.int32).ravel(), F_len=np.full(len(Fc), 3, np.int32))
    region_npz = scratch / f"source-region-{it}.npz"
    np.savez(region_npz, V=np.asarray(rv, np.float64), F=np.asarray(rf, np.int32).ravel(), F_len=np.full(len(rf), 3, np.int32))
    rings_json = scratch / f"rings-{it}.json"
    rings_json.write_text(json.dumps({k: {"loop": v} for k, v in ring_ids.items()}), "utf-8")
    pin_records = [{k: v for k, v in p.items()} for p in pin_list]
    params = {"schema": RL.SCHEMA, "product": "lord-z", "component": region, "source_sha256": authority["glb_sha256"],
              "parameters": {"ring_planes": {r["name"]: {"centre": np.asarray(r["centre"], float).tolist(), "normal_outward": np.asarray(r["normal"], float).tolist(), "pinned": r["pin"] is not None,
                                                         "definition": "plane perpendicular to the local limb axis" if r["pin"] is None or region != "tail" else "the neighbour ring's plane"} for r in rings},
                             "ring_offsets_m": offsets, "allocation": {k: alloc[k] for k in ("window", "target_tris", "target_edge_m", "density_per_m2")}, "input_pins": pin_records,
                             "landmarks": d["landmarks"], "components": d["expected_components"]},
              "origin": "tools/base_v1_segment_build.py (detectors on the registered source; neighbours' pinned rings)"}
    param_path = REPO / RL.parameters_rel(region)
    param_path.write_text(json.dumps(params, indent=1, default=float), "utf-8")
    ss = built["source_surface"]
    der = np.asarray(built["derived_ids"], np.int64)
    _pp, dist, _fid = ss.closest(Vc[der], k=96)
    corr = {"derived_vertices": int(len(der)), "max_mm": float(dist.max() * 1000), "mean_mm": float(dist.mean() * 1000), "tolerance_mm": RL.TOLERANCE_MM}
    receipt = {"schema": "af-source-derivation-receipt/1", "declaration": "SOURCE_SURFACE_RETOPOLOGY", "region": region, "source": {"sha256": authority["glb_sha256"], "meshy_task_id": authority["meshy_task_id"]},
               "source_parameters": {"path": str(param_path), "sha256": sha(param_path)}, "source_region": {"path": str(region_npz), "sha256": sha(region_npz), "faces": int(len(rf))},
               "correspondence": corr, "constructed_zones": {"rings": list(ring_ids), "ring_vertices": {k: len(v) for k, v in ring_ids.items()}, "strip_triangles": int(len(Fc) - built["strip_face_start"]), "rows": built["report"]["rows"]},
               "plan_sha256": sha(plan_npz), "construction": built["report"], "gate_problems_at_plan": problems}
    receipt_p = scratch / f"derivation-receipt-{it}.json"
    receipt_p.write_text(json.dumps(receipt, indent=1, default=float), "utf-8")
    (scratch / f"metrics-{it}.json").write_text(json.dumps({"metrics": metrics, "problems": problems}, indent=1, default=float), "utf-8")
    host_plan = {"schema": "af-region-host-plan/1", "region": region, "iteration": it, "source": {"glb_sha256": authority["glb_sha256"]}, "landmarks": d["landmarks"], "source_region": {"faces": int(len(rf)), "area_m2": N.mesh_area(rv, rf),
                 "components": reg["ledger"]["components_kept"], "ledger": reg["ledger"]}, "allocation": alloc, "budget_json_row": "see the declared-deviation chronicle event", "rings": {nm: {k: v for k, v in named[nm].items() if k != "ids"} for nm in names},
                 "pins": [{k: v for k, v in p.items() if k != "ring_ids"} for p in pin_list], "gate_problems": problems, "construction": built["report"]["rows"]}
    (evidence / "HOST-PLAN.json").write_text(json.dumps(host_plan, indent=1, default=float), "utf-8")
    print(json.dumps({"plan_sha256": sha(plan_npz), "faces": int(len(Fc)), "target": alloc["target_tris"], "window": alloc["window"], "gate_problems": problems, "correspondence": corr}, indent=1))
    if a.plan_only:
        return 0
    wspec = {"region": region, "object_name": d["object_name"], "capture_z": d["capture_z"], "plan_npz": str(plan_npz), "plan_sha256": sha(plan_npz), "rings_json": str(rings_json), "out": str(out),
             "progress_dir": str(scratch / f"progress-{it}"), "task_id": d["task_id"], "source_sha256": authority["glb_sha256"],
             "status_label": "DIAGNOSTIC_NOT_PROMOTABLE" if a.diagnostic else "PENDING_GARY_VISUAL_APPROVAL",
             "not_label": "DIAGNOSTIC build: not a candidate, never queued, promoted or published" if a.diagnostic else "NOT a production-approved body: candidate for Gary's visual review"}
    wspec_p = scratch / f"writer-spec-{it}.json"
    wspec_p.write_text(json.dumps(wspec, indent=1), "utf-8")
    runner = scratch / f"writer-runner-{it}.py"
    runner.write_text("import subprocess,sys\nsys.exit(subprocess.run([%r,'-b','--factory-startup','--python-exit-code','1','--python',%r,'--',%r]).returncode)\n"
                      % (pinned_blender(), str(REPO / "blender_scripts/authoring/base_v1_torso_package.py"), str(wspec_p)))
    launch = {"profile": region, "task_id": d["task_id"], "region": region, "source_sha256": authority["glb_sha256"], "sources": [{"role": "region_master", "path": str(authority["glb_path"]), "sha256": authority["glb_sha256"]}],
              "metrics": metrics, "derivation": {"declaration": "SOURCE_SURFACE_RETOPOLOGY", "receipt_path": str(receipt_p), "receipt_sha256": sha(receipt_p)}, "input_pins": pin_list, "pin_tasks": d["upstream_tasks"]}
    if a.diagnostic:
        launch.update({"diagnostic": True, "label": "DIAGNOSTIC", "diagnostic_problems": problems})
    run_spec = {"repo_root": str(REPO), "product": "lord-z", "candidate_name": f"{region} {it} ({'DIAGNOSTIC, not promotable' if a.diagnostic else 'PENDING_GARY_VISUAL_APPROVAL'})",
                "writer_cmd": [sys.executable, str(runner)], "progress_dir": str(scratch / f"progress-{it}"), "input_path": str(authority["glb_path"]), "stage": f"base_v1_{region.replace('-', '_')}",
                "operation": f"{region}-{it}", "output_path": str(out), "log_path": str(scratch / f"writer-{it}.log"), "max_gap_s": 120.0, "start_grace_s": 120.0, "enforce": True, "launch": launch, "preamble": __import__("factory.avatar.writer_progress", fromlist=["gate_lines"]).gate_lines(problems)}
    run_p = scratch / f"run-{it}.json"
    run_p.write_text(json.dumps(run_spec, indent=1, default=str))
    r = subprocess.run([sys.executable, "-m", "factory.avatar.writer_progress", "run", "--spec", str(run_p)], cwd=str(REPO))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
