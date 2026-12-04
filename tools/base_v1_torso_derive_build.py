"""Build the torso-back-pelvis candidate by SOURCE_SURFACE_RETOPOLOGY (Chronicle lord-z seq 47; CHRONICLE RESTORE directive 2026-10-15, section 3) through the enforced, visible writer path.

    python tools/base_v1_torso_derive_build.py --iteration v2-c001 --bones <skeleton.json> --scratch <dir> [--out-dir <dir>] [--target-tris 5500]

  1. carrier : the authored under-garment skin only - c5_torso.build_plan (template retargeted and harmonically fitted to the exposed skin; NOT used for exposed skin)
  2. extract : the exposed-skin faces of the currently resolved pipeline-bound
              Meshy source: contract colour/erosion mask on the welded master,
              regularised, clipped on the belt plane; kept face ids recorded
  3. derive  : rim polylines simplified and only the survivors locked, collapse DECIMATION of the region to the allocation floor (Blender, read-only run), no subdivision, SHRINKWRAP every vertex back onto the extracted source surface
  4. stitch  : the authored skin is lofted out of the derived rim and conformed to it (shared rim vertices); zones recorded as AUTHORED_UNDER_GARMENT
  5. receipt : per-vertex correspondence to the source within the DECLARED tolerance (the run fails otherwise; never widened); source sha, mask definition, kept ids and their hash
  6. gate + writer : c5_compat.torso_problems (frozen) and writer_gate (mission, dependency, sources, seq 47 derivation receipt) run BEFORE any window / Blender; the writer then builds the mesh, UVs and the baked normal map.
Nothing here approves anything; the output is PENDING_GARY_VISUAL_APPROVAL.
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
from factory.blender_locator import locate_blender  # noqa: E402
from factory.avatar import (c5_compat, c5_derive as D, c5_torso, region_derive as R,
                            derivation_contract as DC, torso_board, writer_gate,
                            torso_source_parameters as SP)  # noqa: E402

DATA = Path("C:/Projects/vrchat-avatar-factory")
TPL = DATA / "builds/_work/base-v1/template-muscular"
RIG = DATA / "builds/_work/lord-beeruz/0.4.0-pc-face/lord-beeruz-0.4.0-pc-face.blend"
OUT_DIR = DATA / "builds/_work/base-v1/torso-back-pelvis"
TOLERANCE_MM = 0.05           # declared once; the receipt is refused (and the run fails) when the measured maximum is larger
RIM_TOL_M = 0.0004
SUBDIVISION_LEVELS = 0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def resolve_source(resolver=None):
    resolver = resolver or source_authority.resolve
    authority = resolver("lord-z", repo_root=REPO)
    return Path(authority["glb_path"]), authority["glb_sha256"], authority


def pinned_blender(repo_root=REPO, locator=locate_blender) -> str:
    """Resolve the executable from factory.toml and hard-fail a version mismatch."""
    return str(locator(Path(repo_root) / "config" / "factory.toml").exe)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", required=True)
    ap.add_argument("--bones", required=True, help="skeleton json dumped read-only from the frozen LB-FACE1 blend")
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--target-tris", type=int, default=4800, help="collapse-decimation allocation floor; no subdivision is applied")
    ap.add_argument("--seam-method", choices=("conform", "bridge"), default="bridge")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--out-dir", default=None, help="trial builds go to scratch, never under builds/_work")
    a = ap.parse_args(argv)
    # Authority is the first production precondition.  Refusal must happen
    # before scratch creation, plan output, or any Blender writer state.
    GLB, torso_master_sha, authority = resolve_source()
    contract = DC.load(repo_root=REPO, authority=authority)
    source_params = SP.load(repo_root=REPO, authority=authority)
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    it = a.iteration
    out = Path(a.out_dir or OUT_DIR) / f"lord-z-torso-back-pelvis-{it}.blend"
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists (never overwrite a kept build)")
    target = json.loads(Path(a.bones).read_text("utf-8"))["bones"]
    Vm, Fm, Cm = c5_torso.load_master(str(GLB))
    Vm, Fm, Cm, source_adapter = DC.register_and_weld_master(
        Vm, Fm, Cm, repo_root=REPO, authority=authority, contract=contract,
        )
    # 1. the authored carrier
    params = dict(c5_torso.PLAN_PARAMS)
    params["cloth_top"] = os.environ.get("AF_CARRIER_CLOTH_TOP", "0") == "1"      # the authored skin continues the SKIN: it is not fitted to the garments' outer surface
    params.update(SP.plan_spatial_kwargs(source_params))
    carrier = c5_torso.build_plan(str(TPL) + "/", target, Vm, Fm, Cm, **params)
    # 2. extraction of the exposed skin
    owners = c5_torso.TORSO_OWNERS + ("LeftShoulder", "RightShoulder", "LeftUpperArm", "RightUpperArm")
    def contract_skin_targets(V, C, target_bones, **kwargs):
        # c5_torso.skin_targets supplies topology cleanup and anatomy ownership;
        # the exact texel classifier remains contract-bound here.
        original = c5_torso.skin_mask
        try:
            c5_torso.skin_mask = lambda colours: DC.skin_mask(colours, contract)
            return c5_torso.skin_targets(V, C, target_bones, **kwargs)
        finally:
            c5_torso.skin_mask = original

    midline_box = (*SP.value(source_params, "midline_box", "z_m"),
                   float(SP.value(source_params, "midline_box", "abs_x_max_m")))
    region = D.extract_exposed_region(Vm, Fm, Cm, target, owners,
                                      contract_skin_targets,
                                      lambda vertices: c5_torso.midline_skin_vertices(vertices, midline_box),
                                      morph=(3, 8),
                                      xmax=float(SP.value(source_params, "extraction", "abs_x_max_m")),
                                      z_range=tuple(SP.value(source_params, "extraction", "region_z_m")),
                                      belt_z=float(SP.value(source_params, "cut_planes", "waistband_z_m")))
    region["definition"]["mask"] = (
        "hash-bound bright-purple skin classifier from " + contract["path"] +
        "; union the geometric central strip for the shaded navel pit")
    region["definition"]["derivation_contract_sha256"] = contract["sha256"]
    Vs, Fs = region["V"], region["F"]
    region_npz = scratch / f"exposed-skin-source-{it}.npz"
    np.savez(region_npz, V=Vs.astype(np.float32), F=Fs.astype(np.int32).ravel())
    bake_region = D.expand_source_face_ring(
        Vm, Fm, region["kept_face_ids"], rings=1)
    bake_region_npz = scratch / f"exposed-skin-bake-source-{it}.npz"
    np.savez(bake_region_npz,
             V=bake_region["V"].astype(np.float32),
             F=bake_region["F"].astype(np.int32).ravel(),
             source_face_ids=bake_region["source_face_ids"].astype(np.int32),
             construction_face_ids=bake_region["construction_face_ids"].astype(np.int32),
             expansion_rings=np.asarray(1, np.int32))
    ids_npz = scratch / f"kept-face-ids-{it}.npz"
    np.savez(ids_npz, ids=region["kept_face_ids"])
    # 3. host-planned edge-collapse decimation to the allocation floor, then
    # pin. SUBDIVISION_LEVELS is deliberately zero; no 4x expansion follows.
    # process exists until the complete receipt has passed the writer boundary.
    lock, n_rim = R.rim_lock(Vs, Fs, RIM_TOL_M)
    oblique_band = tuple(SP.value(source_params, "relief_bands_3d", "obliques_front"))
    oz0, oz1, ox0, ox1, oside = oblique_band
    relief_support = 0.014
    oblique_lock = ((Vs[:, 2] >= oz0 - relief_support) & (Vs[:, 2] < oz1 + relief_support) &
                    (np.abs(Vs[:, 0]) >= max(0.0, ox0 - relief_support)) &
                    (np.abs(Vs[:, 0]) < ox1 + relief_support) &
                    ((Vs[:, 1] < 0.02) if oside == "front" else (Vs[:, 1] >= 0.02)))
    lock |= oblique_lock
    SS = D.SourceSurface(Vs, Fs)
    Vdec, Fdec, _lock_dec, dec_stats = R.collapse_decimate(Vs, Fs, lock, a.target_tris)
    Vdec, dec_reproject_d, _dec_reproject_f = SS.closest(Vdec, k=96)
    dec_stats["post_collapse_reproject_max_mm"] = round(float(dec_reproject_d.max()) * 1000, 5)
    ratio = len(Fdec) / len(Fs)
    dec_out = scratch / f"decimate-out-{it}.npz"
    np.savez(dec_out, V=Vdec.astype(np.float32), F=Fdec.astype(np.int32))
    Vpin, Fsub, Vpre, pin_stats = R.pin_to_source(SS, Vdec, Fdec, SUBDIVISION_LEVELS, relax_passes=0)
    Vpin = D.smooth_source_boundaries(Vpin, Fsub, SS)
    # Final fixed-tolerance shrinkwrap: every derived vertex is put on an exact
    # point of the extracted source surface before any authored stitch exists.
    Vpin, final_pin_d, _final_pin_f = SS.closest(Vpin, k=96)
    pin_stats["final_exact_projection_max_mm"] = round(float(final_pin_d.max()) * 1000, 5)
    Vpin, Fsub, Vpre, sliver_stats = R.collapse_sliver_faces(Vpin, Fsub, Vpre)
    pin_stats["sliver_cleanup"] = sliver_stats
    # 4. stitch
    ringv = [v for r in carrier["rings"].values() for v in r["loop"]]
    st = D.stitch_authored(carrier["P"], D.triangulate(carrier["faces"]), ringv,
                           SS, Vs, Fs, Vpin, Fsub, Vder_pre=Vpre,
                           seam_method=a.seam_method, loft_rings=4,
                           smooth_iters=60, transition_width_m=0.008)
    # Blender mesh coordinates and the saved plan are float32.  Canonicalise
    # before every launch gate so the host measures the exact geometry that the
    # writer can deliver, rather than a higher-precision transient surface.
    P = np.asarray(st["V"], np.float32).astype(float)
    P0 = np.asarray(st["P0"], np.float32).astype(float)
    source_surface_V = np.asarray(Vs, np.float32).astype(float)
    F, orientation_fix = D.orient_to_source(
        P, st["F"], st["authored_face"], source_surface_V, Fs)
    new_id = {int(o): i for i, o in enumerate(st["vertex_old_ids"])}
    rings = {k: {"loop": [new_id[int(v)] for v in r["loop"]], "center": r["center"], "normal": r["normal"], "snap_max_mm": 0.0} for k, r in carrier["rings"].items()}
    before_cut_clearance = P.copy()
    P, cut_clearance = D.enforce_authored_cut_clearance(
        P, F, st["authored_face"], rings,
        x_sh=float(carrier["x_sh"]), z_top=float(carrier["z_top"]),
        z_hip=float(carrier["z_hip"]), plane_tolerance_m=0.001,
        derived_vertices=np.where(st["vclass"] == 1)[0])
    # Authored geometry is born in this planned rest form.  Carry the same
    # construction displacement into P0; derived/source vertices never move.
    P0 += P - before_cut_clearance
    tail_socket_vertices = [new_id[int(v)] for v in carrier.get("tail_socket_vertices", [])
                            if int(v) in new_id]
    tail_ring_count = len(rings["tail-root"]["loop"])
    tail_socket_base_loop = tail_socket_vertices[:tail_ring_count]
    faces = [list(map(int, f)) for f in F]
    source_rest = SP.build_source_rest_reference(P, faces, st["vclass"] == 1,
                                                 torso_master_sha)
    stretch_pre = SP.measure_source_rest_stretch(P, faces, source_rest,
                                                 torso_master_sha)
    plan = {"P": P, "P0": P0, "faces": faces, "rings": rings, "skin_idx": carrier["skin_idx"], "relief_idx": carrier["relief_idx"], "authored_face": st["authored_face"], "x_sh": carrier["x_sh"], "z_top": carrier["z_top"], "stretch_pre": stretch_pre,
            "z_hip": carrier["z_hip"], "tail_center": carrier["tail_center"],
            "source_sha256": torso_master_sha, "source_rest_reference": source_rest,
            "source_surface_V": source_surface_V, "source_surface_F": Fs,
            "tail_socket_vertices": tail_socket_vertices,
            "tail_socket_base_loop": tail_socket_base_loop}
    relief_bands = {name: tuple(row["value"]) for name, row in
                    source_params["parameters"]["relief_bands_3d"].items()}
    metrics = c5_torso.torso_metrics(plan, Vm, Fm, relief_bands=relief_bands)
    metrics["cut_plane_planning"] = cut_clearance
    zones = D.zone_report(
        P, F, st["authored_face"],
        waistband_z=float(SP.value(source_params, "cut_planes", "waistband_z_m")),
        tail_center=SP.value(source_params, "ring_heights", "tail_root_center_m"),
        tail_radius=float(SP.value(source_params, "ring_heights", "tail_root_radius_m")),
        tail_socket_vertices=tail_socket_vertices,
        tail_socket_base_loop=tail_socket_base_loop,
        tail_root_loop=rings["tail-root"]["loop"])
    DC.assert_zone_report(zones)
    socket_row = next((row for row in zones["zones"]
                       if row["zone"] == "tail_socket"), None)
    metrics["authored_socket"] = (socket_row or {}).get("socket_gate")
    problems = c5_compat.torso_problems(metrics)
    # 5. the seq 47 receipt: per-vertex correspondence of the DERIVED vertices to the source
    derived_v = np.where(st["vclass"] == 1)[0]
    _p, dist, fidx = SS.closest(P[derived_v], k=48)
    kept = set(int(x) for x in region["kept_face_ids"])
    # region face -> original master face ids: the extraction clipped/merged faces, so ids are tracked per region face
    nearest_ids = region["face_ids"][fidx]
    corr = {"derived_vertices": int(len(derived_v)), "max_mm": round(float(dist.max()) * 1000, 5), "p99_mm": round(float(np.percentile(dist, 99)) * 1000, 5), "mean_mm": round(float(dist.mean()) * 1000, 5),
            "all_nearest_faces_in_kept": bool(all(int(x) in kept for x in nearest_ids)), "authored_vertices": int((st["vclass"] == 0).sum())}
    receipt = {"schema": "af-source-derivation-receipt/1", "declaration": D.DECLARATION, "chronicle_rule": "lord-z seq 47 66e24fb1-381d-59db-8ac7-ce5d58d856e4",
               "method": D.METHOD_DECLARATION,
               "source_master_sha256": torso_master_sha,
               "derivation_contract": {"path": contract["path"], "sha256": contract["sha256"],
                                       "garment_inventory": contract["garment_inventory"],
                                       "authored_under_garment_regions": contract["authored_under_garment_regions"],
                                       "authored_socket_regions": contract["authored_socket_regions"]},
               "source_parameters": {"path": source_params["path"], "sha256": source_params["sha256"],
                                     "source_sha256": source_params["source_sha256"],
                                     "parameters": source_params["parameters"]},
               "extracted_skin_npz_sha256": sha(region_npz),
               "face_ids_sha256": region["kept_face_ids_sha256"],
               "source": {"path": str(GLB).replace("\\", "/"), "sha256": torso_master_sha, "vertices": int(len(Vm)), "faces": int(len(Fm)),
                          "authority_binding_record_id": authority["binding_record_id"],
                          "plate_match_prescreen": authority["prescreen_verdict"],
                          "meshy_task_id": authority["meshy_task_id"],
                          "registration_and_export_seam_weld": source_adapter},
               "mask_definition": region["definition"], "extraction_stats": region["stats"],
               "kept_face_ids": {"count": int(len(region["kept_face_ids"])), "sha256_of_sorted_ids": region["kept_face_ids_sha256"], "ids_file": str(ids_npz), "ids_file_sha256": sha(ids_npz)},
               "exposed_skin_source_surface": {"file": str(region_npz), "sha256": sha(region_npz)},
               "bake_source_surface": {"file": str(bake_region_npz),
                                       "sha256": sha(bake_region_npz),
                                       "expansion_rings": 1,
                                       "authority": "BAKE_ONLY; construction face set unchanged"},
               "derivation_steps": {"rim_simplification": f"Douglas-Peucker {RIM_TOL_M * 1000} mm on every rim loop; source-bound oblique relief vertices retained ({int(oblique_lock.sum())}); total locked {int(lock.sum())} ({n_rim} original rim vertices)", "decimation": {**dec_stats, "ratio": round(ratio, 6)},
                          "subdivision_levels": SUBDIVISION_LEVELS, "shrinkwrap": "every vertex moved to the closest point on the extracted source surface (exact point-to-triangle)", "pin": pin_stats,
                          "orientation": orientation_fix,
                          "authored": {"carrier_faces_replaced": st["carrier_faces_replaced"], "seam_method": a.seam_method, "conform_rings": 4 if a.seam_method == "conform" else 0, "interface_protection_rings": st["interface_protection_rings"], "rounds": st["rounds"], "rim_gaps_mm": st["gaps_mm"], "max_loft_mm": st["max_loft_mm"], "smoothing": "Taubin 60 on authored vertices only", "cut_plane_planning": cut_clearance}},
               "tolerance_mm": TOLERANCE_MM, "correspondence": corr, "zones": zones,
               "template_body": "used ONLY for under-shorts anatomy and narrow component-interface transition bands; NOT used for exposed skin"}
    rcpt = scratch / f"derivation-receipt-{it}.json"
    rcpt.write_text(json.dumps(receipt, indent=1), "utf-8")
    arrs = c5_torso.plan_arrays(plan)
    arrs["vclass"] = st["vclass"].astype(np.int8)
    arrs["authored_face"] = st["authored_face"].astype(np.int8)
    arrs["skin_idx"] = np.asarray(plan["skin_idx"], np.int32)
    arrs["relief_idx"] = np.asarray(plan["relief_idx"], np.int32)
    arrs["tail_socket_vertices"] = np.asarray(tail_socket_vertices, np.int32)
    arrs["tail_socket_base_loop"] = np.asarray(tail_socket_base_loop, np.int32)
    plan_npz = scratch / f"plan-{it}.npz"
    np.savez(plan_npz, **arrs)
    (scratch / f"plan-meta-{it}.json").write_text(json.dumps({
        "x_sh": float(plan["x_sh"]), "z_top": float(plan["z_top"]),
        "z_hip": float(plan["z_hip"]), "stretch_pre": plan["stretch_pre"],
        "tail_center": plan["tail_center"], "source_sha256": torso_master_sha,
        "source_parameters_sha256": source_params["sha256"],
    }, indent=1, default=float), "utf-8")
    (scratch / f"rings-{it}.json").write_text(json.dumps({k: {"loop": [int(i) for i in v["loop"]], "center": v["center"], "normal": v["normal"]} for k, v in rings.items()}))
    (scratch / f"metrics-{it}.json").write_text(json.dumps({"metrics": metrics, "problems": problems, "zones": zones}, indent=1, default=float))
    (scratch / f"zones-{it}.json").write_text(json.dumps(zones, indent=1))
    print("PLAN", json.dumps({k: v for k, v in metrics.items() if k not in ("interfaces", "relief", "stretch_ring_band_over_2")}))
    print("CORRESPONDENCE", json.dumps(corr))
    if corr["max_mm"] > TOLERANCE_MM or not corr["all_nearest_faces_in_kept"]:
        print(f"DERIVATION REFUSED: per-vertex correspondence max {corr['max_mm']} mm exceeds the declared {TOLERANCE_MM} mm (never widened)")
        return 3
    if problems:
        print("COMPAT REFUSED (nothing launched):", problems)
        return 2
    if a.plan_only:
        return 0
    sources = [{"role": "torso_master", "path": str(GLB), "sha256": torso_master_sha},
               {"role": "rig_skeleton", "path": str(RIG), "sha256": writer_gate.HEAD_IDENTITY},
               {"role": "template_topology", "path": str(TPL / "body_a.npz"), "sha256": writer_gate.TEMPLATE_BODY_A},
               {"role": "template_skeleton", "path": str(TPL / "body_a_skeleton.json"), "sha256": writer_gate.TEMPLATE_SKELETON}]
    pdir = scratch / f"progress-{it}"
    derived_faces = [int(i) for i in np.where(~st["authored_face"])[0]]
    wspec = {"plan_npz": str(plan_npz), "plan_sha256": sha(plan_npz), "rings_json": str(scratch / f"rings-{it}.json"), "out": str(out), "progress_dir": str(pdir),
             "task_id": "r15-torso-back-pelvis", "source_sha256": torso_master_sha, "source_authority": authority, "wrap_bound_faces": derived_faces,
             "bake": {"resolution": 4096, "hit_resolution": 2048, "angle_limit_deg": 66.0, "island_margin": 0.002, "feather_px": 8, "cage_extrusion_m": 0.004, "max_ray_distance_m": 0.010, "margin_px": 16,
                      "source_skin_npz": str(bake_region_npz), "source_skin_sha256": sha(bake_region_npz),
                      "source_skin_expansion_rings": 1,
                      "construction_source_skin_npz": str(region_npz),
                      "construction_source_skin_sha256": sha(region_npz)}}
    wspec_p = scratch / f"writer-spec-{it}.json"
    wspec_p.write_text(json.dumps(wspec, indent=1))
    runner = scratch / f"writer-runner-{it}.py"
    blender = pinned_blender()
    runner.write_text("import subprocess,sys\nsys.exit(subprocess.run([%r,'-b','--factory-startup','--python-exit-code','1','--python',%r,'--',%r]).returncode)\n"
                      % (blender, str(REPO / "blender_scripts/authoring/base_v1_torso_package.py"), str(wspec_p)))
    run = {"repo_root": str(REPO), "product": "lord-z", "candidate_name": f"torso-back-pelvis {it} (PENDING_GARY_VISUAL_APPROVAL)", "writer_cmd": [sys.executable, str(runner)],
           "progress_dir": str(pdir), "input_path": str(GLB), "stage": "base_v1_torso_back_pelvis", "operation": f"torso-{it}", "output_path": str(out), "log_path": str(scratch / f"writer-{it}.log"),
           # c001-c003 progress evidence observed at most 8.36 s between
           # captures and 5.08 s from writer start to the first capture.
           # Sixty seconds leaves more than 7x/11x measured margin while
           # still terminating a genuinely silent writer promptly.
           "max_gap_s": 60.0, "start_grace_s": 60.0, "enforce": True,
           "launch": {"profile": "torso", "task_id": "r15-torso-back-pelvis", "source_sha256": torso_master_sha,
                      "sources": sources, "metrics": metrics,
                      "derivation": {"declaration": D.DECLARATION, "receipt_path": str(rcpt), "receipt_sha256": sha(rcpt)}}}
    run_p = scratch / f"run-{it}.json"
    run_p.write_text(json.dumps(run, indent=1))
    r = subprocess.run([sys.executable, "-m", "factory.avatar.writer_progress", "run", "--spec", str(run_p)], cwd=str(REPO))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
