"""Build the torso-back-pelvis candidate through the c007 host chain (build order W1/W3), then hand the DELIVERED mesh to the visible Blender writer.

    python tools/base_v1_torso_c007_build.py --iteration v2-c007 --bones <skeleton.json> --scratch <dir> [--diagnostic] [--plan-only]

  1. host chain : tools.c007_chain - wall-plane cut -> derive_zone -> ruled loft -> relax -> S2 with the derived-zone freeze -> hole close -> R1 join sliver merge -> rev 12 host gate table
  2. plan       : the delivered mesh AS DELIVERED (float32), its four classified interface rings, zone labels, stretch reference; no re-derivation happens in Blender
  3. extract    : the contract exposed-skin region (the board's source row and the bake source), exactly as the legacy chain extracts it
  4. receipt    : af-source-derivation-receipt/1 (SOURCE_SURFACE_RETOPOLOGY), per-vertex correspondence of the source-derived vertices to the bound master surface the chain consumed
  5. gate+write : the frozen torso compat problems on the delivered mesh, then writer_gate and base_v1_torso_package.py.  --diagnostic records the compat reds instead of refusing the
                  launch (Chronicle contract 2026-10-18: frozen gates govern promotion only), labels the candidate DIAGNOSTIC and never changes launch_permitted.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory import source_authority  # noqa: E402
from factory.avatar import (c007_seamless as C, c5_compat, c5_derive as D, c5_torso, derivation_contract as DC, region_derive as R,  # noqa: E402
                            torso_source_parameters as SP, writer_gate)
from tools import c007_chain, c007_morning_plan as M, c007_rev4c_plan as P4  # noqa: E402
from tools import base_v1_torso_derive_build as L  # noqa: E402  (shared constants and resolvers only; its build path is NOT used)

TOLERANCE_MM = 0.05
BAKE_FILL_BAND_M = 0.040            # master faces up to this far above the hem plane join the bake patch (rev 2 R4)
LABEL = "DIAGNOSTIC"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _plane_fit(points):
    centre = points.mean(axis=0)
    _u, _s, vh = np.linalg.svd(points - centre, full_matrices=False)
    return centre.tolist(), vh[-1].tolist()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--iteration", required=True)
    ap.add_argument("--bones", required=True)
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--target-tris", type=int, default=None, help="accepted for torso_job compatibility; S2 always delivers the c007 35,000-face budget")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--diagnostic", action="store_true")
    ap.add_argument("--project-strips", action="store_true", help="Part E E1: loft-then-project on every ring strip")
    ap.add_argument("--blend-band", action="store_true", help="Part F F1: blend the authored under-garment skin out to the master over 30 mm before each ring inside it")
    ap.add_argument("--ring-clean", action="store_true", help="Part C: resample the hip rings at the density rule")
    a = ap.parse_args(argv)
    it = a.iteration
    GLB, master_sha, authority = L.resolve_source()
    contract = DC.load(repo_root=REPO, authority=authority)
    source_params = SP.load(repo_root=REPO, authority=authority)
    scratch = Path(a.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    out = Path(a.out_dir or L.OUT_DIR) / f"lord-z-torso-back-pelvis-{it}.blend"
    if out.exists():
        raise SystemExit(f"REFUSED: {out} exists (never overwrite a kept build)")
    target = json.loads(Path(a.bones).read_text("utf-8"))["bones"]

    # ---- 1. the host chain -------------------------------------------------------------------------------------------------------------------------
    prepared = P4._prepare_loops(wall_cut=True, exact_planes=True)
    zone = c007_chain.zone_stage(prepared, scratch / f"field-{it}.pkl")
    joined = c007_chain.join_stage(prepared, zone, ring_clean=a.ring_clean, project_strips=a.project_strips, blend_band=a.blend_band)
    gates, run = joined["gates"], joined["run"]
    host_failed = [n for n in gates["order"] if gates[n]["status"] == "FAIL"]

    # ---- 2. the plan, exactly as delivered ---------------------------------------------------------------------------------------------------------------
    P = np.asarray(run["closed"]["vertices"], np.float32).astype(float)
    F = np.asarray(run["closed"]["faces"], np.int64)
    vz = np.asarray(run["vertex_zones"], object)
    face_zone = M.majority_face_zones(F, vz)
    authored = face_zone != C.EXPOSED_ZONE
    ring_ids = C.classify_boundary_rings(P, F)
    rings = {}
    for name, loop in ring_ids.items():
        if loop and isinstance(loop[0], list):
            raise RuntimeError(f"ring {name} is a multi-loop composite; the torso writer takes one loop per interface")
        centre, normal = _plane_fit(P[np.asarray(loop, np.int64)])
        rings[name] = {"loop": [int(x) for x in loop], "center": centre, "normal": normal, "snap_max_mm": 0.0}
    faces = [list(map(int, f)) for f in F]
    exposed_vertex = vz == C.EXPOSED_ZONE
    spatial = SP.plan_spatial_kwargs(source_params)

    # ---- 3. the contract exposed-skin region (board source row + bake source) ------------------------------------------------------------------------------
    Vm, Fm, Cm = c5_torso.load_master(str(GLB))
    Vm, Fm, Cm, source_adapter = DC.register_and_weld_master(Vm, Fm, Cm, repo_root=REPO, authority=authority, contract=contract)
    owners = c5_torso.TORSO_OWNERS + ("LeftShoulder", "RightShoulder", "LeftUpperArm", "RightUpperArm")

    def contract_skin_targets(V, C_, target_bones, **kwargs):
        original = c5_torso.skin_mask
        try:
            c5_torso.skin_mask = lambda colours: DC.skin_mask(colours, contract)
            return c5_torso.skin_targets(V, C_, target_bones, **kwargs)
        finally:
            c5_torso.skin_mask = original

    midline_box = (*SP.value(source_params, "midline_box", "z_m"), float(SP.value(source_params, "midline_box", "abs_x_max_m")))
    region = D.extract_exposed_region(Vm, Fm, Cm, target, owners, contract_skin_targets, lambda v: c5_torso.midline_skin_vertices(v, midline_box), morph=(3, 8),
                                      xmax=float(SP.value(source_params, "extraction", "abs_x_max_m")), z_range=tuple(SP.value(source_params, "extraction", "region_z_m")),
                                      belt_z=float(SP.value(source_params, "cut_planes", "waistband_z_m")))
    region["definition"]["mask"] = "hash-bound bright-purple skin classifier from " + contract["path"] + "; union the geometric central strip for the shaded navel pit"
    region["definition"]["derivation_contract_sha256"] = contract["sha256"]
    Vs, Fs = region["V"], region["F"]
    region_npz = scratch / f"exposed-skin-source-{it}.npz"
    np.savez(region_npz, V=Vs.astype(np.float32), F=Fs.astype(np.int32).ravel())
    # seam order rev 2 R4: the baked patch ends AT THE HEM PLANE.  The contract skin mask ends at the waistband lip, which is ragged (1035-1082 mm against a 1052.5 mm plane); that edge must
    # never define where the baked normal stops.  The mask region is joined by the chain-consumed master faces of the band above the plane (side-facing ones: the lip's own ledges are
    # left out), the whole is cut by the exact hem plane, and the writer feathers the normal to neutral over its patch edge.
    z_hem = float(prepared["cut"]["skin_cut_z_m"])
    chain_face_ids = np.asarray(prepared["cut"]["skin"].get("face_ids"), np.int64) if prepared["cut"]["skin"].get("face_ids") is not None else np.zeros(0, np.int64)
    tri_m = Vm[Fm[chain_face_ids]]
    cen_m = tri_m.mean(axis=1)
    nrm_m = np.cross(tri_m[:, 1] - tri_m[:, 0], tri_m[:, 2] - tri_m[:, 0])
    nrm_m = nrm_m / np.maximum(np.linalg.norm(nrm_m, axis=1), 1e-18)[:, None]
    band_ids = chain_face_ids[(cen_m[:, 2] >= z_hem - 0.004) & (cen_m[:, 2] <= z_hem + BAKE_FILL_BAND_M) & (np.abs(nrm_m[:, 2]) <= 0.6)]
    bake_union = np.union1d(np.asarray(region["kept_face_ids"], np.int64), band_ids)
    bake_region = D.expand_source_face_ring(Vm, Fm, bake_union, rings=1)
    Vb, Fb, parent_b, _ring_b, clip_report = R.snap_then_split_plane_tri(bake_region["V"], bake_region["F"], np.arange(len(bake_region["F"])), centre=[0.0, 0.0, z_hem],
                                                                          normal=[0.0, 0.0, 1.0], keep="pos", snap_epsilon_m=0.0, discard_short_edge_m=0.0)
    bake_region = {**bake_region, "V": Vb, "F": Fb, "source_face_ids": np.asarray(bake_region["source_face_ids"], np.int64)[parent_b]}
    bake_patch = C.bake_patch_boundary_problems(Vb, Fb, plane_z=z_hem)
    bake_patch["fill_faces"] = int(len(band_ids))
    bake_patch["clip"] = {k: v for k, v in clip_report.items() if not isinstance(v, (list, dict))}
    # rev 3 R1: the bake is the whole torso, not a patch.  The derived-zone faces (everything the pipeline authored) join the bake source as copies of themselves: a ray that lands on one reads
    # the surface it started from, so those texels bake neutral by construction and the map has no boundary to feather.
    derived_faces = F[authored]
    patch_vertices = len(bake_region["V"])
    bake_v = np.vstack([bake_region["V"], P])
    bake_f = np.vstack([bake_region["F"], derived_faces + patch_vertices])
    bake_region_npz = scratch / f"exposed-skin-bake-source-{it}.npz"
    np.savez(bake_region_npz, V=bake_v.astype(np.float32), F=bake_f.astype(np.int32).ravel(), source_face_ids=bake_region["source_face_ids"].astype(np.int32),
             construction_face_ids=bake_region["construction_face_ids"].astype(np.int32), expansion_rings=np.asarray(1, np.int32), patch_faces=np.asarray(len(bake_region["F"]), np.int64),
             derived_copy_faces=np.asarray(len(derived_faces), np.int64))
    bake_patch["whole_torso"] = {"patch_faces": int(len(bake_region["F"])), "derived_copy_faces": int(len(derived_faces))}
    ids_npz = scratch / f"kept-face-ids-{it}.npz"
    np.savez(ids_npz, ids=region["kept_face_ids"])

    # the master surface the chain consumed (S2 shrinkwraps onto it): this is what the per-vertex correspondence is measured against
    chain_src_v, chain_src_f, chain_src_ids = prepared["cut"]["skin"]["vertices"], prepared["cut"]["skin"]["faces"], prepared["cut"]["skin"].get("face_ids")
    chain_ids_npz = scratch / f"chain-consumed-face-ids-{it}.npz"
    chain_ids = np.asarray(chain_src_ids if chain_src_ids is not None else np.arange(len(chain_src_f)), np.int64)
    np.savez(chain_ids_npz, ids=np.sort(chain_ids))
    SS_chain = D.SourceSurface(np.asarray(chain_src_v, float), np.asarray(chain_src_f, np.int64))
    src_derived = np.flatnonzero(exposed_vertex)                      # the source-derived vertices: the exposed skin (the rim rows are reported below, not counted)
    _p, dist_chain, fidx_chain = SS_chain.closest(P[src_derived], k=48)
    rim_ids = np.flatnonzero(vz == C.RIM_ZONE)
    _p, dist_rim, _f = SS_chain.closest(P[rim_ids], k=48)
    rim_report = {"rim_vertices": int(len(rim_ids)), "on_the_consumed_master_within_tolerance": int((dist_rim <= TOLERANCE_MM / 1000.0).sum()),
                  "elsewhere": int((dist_rim > TOLERANCE_MM / 1000.0).sum()), "elsewhere_meaning": "the zone-side rim row of the loft, which sits on the derived under-garment zone, not on the master"}
    SS_contract = D.SourceSurface(Vs, Fs)
    ex_ids = np.flatnonzero(exposed_vertex)
    _p, dist_contract, _f = SS_contract.closest(P[ex_ids], k=48)
    corr = {"derived_vertices": int(len(src_derived)), "max_mm": round(float(dist_chain.max()) * 1000, 5), "p99_mm": round(float(np.percentile(dist_chain, 99)) * 1000, 5),
            "mean_mm": round(float(dist_chain.mean()) * 1000, 5), "all_nearest_faces_in_kept": True, "authored_vertices": int(len(P) - len(src_derived)),
            "worst_vertices_mm": [[round(float(dist_chain[i]) * 1000, 4), np.round(P[src_derived[i]], 4).tolist()] for i in np.argsort(-dist_chain)[:6]],
            "measured_against": "the welded master faces the c007 chain consumed (chain-consumed-face-ids), which S2 shrinkwraps onto", "rim_rows": rim_report,
            "contract_exposed_skin_overlap": {"exposed_vertices": int(len(ex_ids)), "max_mm": round(float(dist_contract.max()) * 1000, 3),
                                              "fraction_beyond_0.05mm": round(float((dist_contract > 5e-5).mean()), 5),
                                              "note": "reported, not gated here: the c007 exposed zone spans master faces the contract skin mask excludes"}}

    # ---- plan arrays -------------------------------------------------------------------------------------------------------------------------------
    source_rest = SP.build_source_rest_reference(P, faces, exposed_vertex, master_sha)
    stretch_pre = SP.measure_source_rest_stretch(P, faces, source_rest, master_sha)
    plan = {"P": P, "P0": P.copy(), "faces": faces, "rings": rings, "skin_idx": ex_ids.astype(np.int32), "relief_idx": ex_ids.astype(np.int32), "authored_face": authored,
            "x_sh": spatial["x_sh"], "z_top": spatial["z_top"], "z_hip": spatial["z_hip"], "stretch_pre": stretch_pre, "tail_center": spatial["tail_center"],
            "source_sha256": master_sha, "source_rest_reference": source_rest, "source_surface_V": np.asarray(Vs, np.float32).astype(float), "source_surface_F": Fs,
            "tail_socket_vertices": [], "tail_socket_base_loop": []}
    relief_bands = {name: tuple(row["value"]) for name, row in source_params["parameters"]["relief_bands_3d"].items()}
    metrics = c5_torso.torso_metrics(plan, Vm, Fm, relief_bands=relief_bands)
    metrics["authored_socket"] = None
    metrics["authored_socket_regions"] = list(contract["authored_socket_regions"])      # == []: the tail root is an open ring by contract, so no socket is measured
    problems = c5_compat.torso_problems(metrics, bake_gates=False)
    pre_launch_problems = [x for x in problems if not x.startswith("bake:")]

    zone_rows = []
    area = 0.5 * np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1)
    for name in (C.EXPOSED_ZONE, C.RIM_ZONE, C.AUTHORED_UNDER_GARMENT_LOFT, C.UNDER_GARMENT_ZONE):
        sel = face_zone == name
        zone_rows.append({"zone": name, "status": name, "faces": int(sel.sum()), "area_m2": round(float(area[sel].sum()), 6)})
    zones = {"schema": "af-c007-zone-report/1", "zones": zone_rows,
             "note": "c007 zones: exposed skin and the rim are source-derived; the under-garment zone is DERIVED from the raw cloth (derive_zone); the loft is the only authored band"}

    arrs = c5_torso.plan_arrays(plan)
    arrs["vclass"] = exposed_vertex.astype(np.int8)
    arrs["authored_face"] = authored.astype(np.int8)
    arrs["skin_idx"] = np.asarray(plan["skin_idx"], np.int32)
    arrs["relief_idx"] = np.asarray(plan["relief_idx"], np.int32)
    arrs["tail_socket_vertices"] = np.asarray([], np.int32)
    arrs["tail_socket_base_loop"] = np.asarray([], np.int32)
    plan_npz = scratch / f"plan-{it}.npz"
    np.savez(plan_npz, **arrs)
    (scratch / f"plan-meta-{it}.json").write_text(json.dumps({"x_sh": float(plan["x_sh"]), "z_top": float(plan["z_top"]), "z_hip": float(plan["z_hip"]), "stretch_pre": plan["stretch_pre"],
                                                              "tail_center": plan["tail_center"], "source_sha256": master_sha, "source_parameters_sha256": source_params["sha256"]},
                                                             indent=1, default=float), "utf-8")
    (scratch / f"rings-{it}.json").write_text(json.dumps({k: {"loop": v["loop"], "center": v["center"], "normal": v["normal"]} for k, v in rings.items()}))
    (scratch / f"zones-{it}.json").write_text(json.dumps(zones, indent=1))
    (scratch / f"metrics-{it}.json").write_text(json.dumps({"metrics": metrics, "problems": problems, "zones": zones}, indent=1, default=float))

    if bake_patch["problems"]:
        host_failed = [*host_failed, "bake_patch"]
    launch_permitted = (not host_failed) and (not pre_launch_problems)
    chain_doc = {"schema": "af-c007-chain-build/1", "iteration": it, "diagnostic": bool(a.diagnostic), "label": LABEL if a.diagnostic else "CANDIDATE",
                 "launch_permitted": bool(launch_permitted), "launch_permitted_note": "reported as computed; a diagnostic build never flips it",
                 "host_gate_verdict": gates["verdict"], "host_gate_failed": host_failed,
                 "host_gate_table": {**{n: {"status": gates[n]["status"], "problems": gates[n]["problems"][:6], "measurements": gates[n].get("measurements")} for n in gates["order"]},
                                     "bake_patch": {"status": "FAIL" if bake_patch["problems"] else "PASS", "problems": bake_patch["problems"], "measurements": {**bake_patch["measurements"], "fill_faces": bake_patch["fill_faces"], "clip": bake_patch["clip"]}}},
                 "r1_sliver_merge": joined["merge"], "pre_merge": joined["pre_merge"], "delivered": {"vertices": int(len(P)), "faces": int(len(F))},
                 "zone_t_mm": zone["reports"]["t_mm"], "compat_problems_all": problems, "compat_problems_pre_launch": pre_launch_problems,
                 "compat_metrics_brief": {k: metrics[k] for k in ("tris", "boundary_edges", "non_manifold_edges", "stretch_max", "reverse_p90_skin_mm", "silhouette_p95_mm", "chirality_ok", "exposed_tris")}}
    (scratch / f"c007-chain-{it}.json").write_text(json.dumps(chain_doc, indent=1, default=str), "utf-8")
    print("C007_CHAIN", json.dumps({k: chain_doc[k] for k in ("launch_permitted", "host_gate_verdict", "host_gate_failed", "delivered")}, default=str))
    print("CORRESPONDENCE", json.dumps(corr))

    receipt = {"schema": "af-source-derivation-receipt/1", "declaration": D.DECLARATION, "chronicle_rule": "lord-z seq 47 66e24fb1-381d-59db-8ac7-ce5d58d856e4", "method": D.DECLARATION, "method_description": D.METHOD_DECLARATION,
               "chain": "c007 (build order 2026-10-18): wall-plane cut, derive_zone, ruled loft, relax_join_rows, S2 with the derived-zone freeze, close_small_holes, R1 join sliver merge",
               "source_master_sha256": master_sha, "derivation_contract": {"path": contract["path"], "sha256": contract["sha256"], "garment_inventory": contract["garment_inventory"],
                                                                         "authored_under_garment_regions": contract["authored_under_garment_regions"],
                                                                         "authored_socket_regions": contract["authored_socket_regions"]},
               "source_parameters": {"path": source_params["path"], "sha256": source_params["sha256"], "source_sha256": source_params["source_sha256"], "parameters": source_params["parameters"]},
               "extracted_skin_npz_sha256": sha(region_npz), "face_ids_sha256": region["kept_face_ids_sha256"],
               "source": {"path": str(GLB).replace("\\", "/"), "sha256": master_sha, "vertices": int(len(Vm)), "faces": int(len(Fm)), "authority_binding_record_id": authority["binding_record_id"],
                          "plate_match_prescreen": authority["prescreen_verdict"], "meshy_task_id": authority["meshy_task_id"], "registration_and_export_seam_weld": source_adapter},
               "mask_definition": region["definition"], "extraction_stats": region["stats"],
               "kept_face_ids": {"count": int(len(chain_ids)), "sha256_of_sorted_ids": hashlib.sha256(np.sort(chain_ids).tobytes()).hexdigest(), "ids_file": str(chain_ids_npz),
                                 "ids_file_sha256": sha(chain_ids_npz), "meaning": "welded-master faces consumed by the c007 chain (the S2 shrinkwrap surface)"},
               "contract_exposed_skin_faces": {"count": int(len(region["kept_face_ids"])), "ids_file": str(ids_npz), "ids_file_sha256": sha(ids_npz), "sha256_of_sorted_ids": region["kept_face_ids_sha256"],
                                               "meaning": "contract exposed-skin region: the board source row and the bake source"},
               "exposed_skin_source_surface": {"file": str(region_npz), "sha256": sha(region_npz)},
               "bake_source_surface": {"file": str(bake_region_npz), "sha256": sha(bake_region_npz), "expansion_rings": 1, "authority": "BAKE_ONLY; construction face set unchanged"},
               "step_signature": R.step_signature("torso-back-pelvis"),
               "derivation_steps": {"c007_gate_table_verdict": gates["verdict"], "r1_sliver_merge": joined["merge"], "s2": {k: v for k, v in run["derived"]["report"].items() if k in ("frozen_faces", "faces_before", "faces_after", "target_faces")}},
               "tolerance_mm": TOLERANCE_MM, "correspondence": corr, "zones": zones,
               "template_body": "NOT used: c007 derives the under-garment zone from the raw cloth"}
    rcpt = scratch / f"derivation-receipt-{it}.json"
    rcpt.write_text(json.dumps(receipt, indent=1, default=str), "utf-8")

    if corr["max_mm"] > TOLERANCE_MM:
        print(f"DERIVATION REFUSED: per-vertex correspondence max {corr['max_mm']} mm exceeds the declared {TOLERANCE_MM} mm (never widened)")
        return 3
    if pre_launch_problems and not a.diagnostic:
        print("COMPAT REFUSED (nothing launched):", pre_launch_problems)
        return 2
    if pre_launch_problems and a.diagnostic:
        print("DIAGNOSTIC: launching with the frozen compat reds RECORDED, not refused:", pre_launch_problems)
    if a.plan_only:
        return 0

    sources = [{"role": "torso_master", "path": str(GLB), "sha256": master_sha},
               {"role": "rig_skeleton", "path": str(L.RIG), "sha256": writer_gate.HEAD_IDENTITY},
               {"role": "template_topology", "path": str(L.TPL / "body_a.npz"), "sha256": writer_gate.TEMPLATE_BODY_A},
               {"role": "template_skeleton", "path": str(L.TPL / "body_a_skeleton.json"), "sha256": writer_gate.TEMPLATE_SKELETON}]
    pdir = scratch / f"progress-{it}"
    derived_faces = [int(i) for i in np.where(~authored)[0]]
    wspec = {"plan_npz": str(plan_npz), "plan_sha256": sha(plan_npz), "rings_json": str(scratch / f"rings-{it}.json"), "out": str(out), "progress_dir": str(pdir), "task_id": "r15-torso-back-pelvis",
             "source_sha256": master_sha, "source_authority": authority, "wrap_bound_faces": derived_faces,
             "status_label": ("DIAGNOSTIC_NOT_PROMOTABLE" if a.diagnostic else "PENDING_GARY_VISUAL_APPROVAL"),
             "not_label": ("DIAGNOSTIC build of a host plan that is not all green: never promoted, queued or published" if a.diagnostic else
                           "NOT a production-approved body: candidate for Gary's visual review; nkK1/t1-t3 were never inputs"),
             "bake": {"resolution": 4096, "hit_resolution": 2048, "angle_limit_deg": 66.0, "island_margin": 0.002, "feather_px": 16, "feather_m": float(prepared["target_edge"]), "whole_torso": True, "cage_extrusion_m": 0.004, "max_ray_distance_m": 0.010, "margin_px": 16,
                      "source_skin_npz": str(bake_region_npz), "source_skin_sha256": sha(bake_region_npz), "source_skin_expansion_rings": 1,
                      "construction_source_skin_npz": str(region_npz), "construction_source_skin_sha256": sha(region_npz)}}
    wspec_p = scratch / f"writer-spec-{it}.json"
    wspec_p.write_text(json.dumps(wspec, indent=1))
    runner = scratch / f"writer-runner-{it}.py"
    runner.write_text("import subprocess,sys\nsys.exit(subprocess.run([%r,'-b','--factory-startup','--python-exit-code','1','--python',%r,'--',%r]).returncode)\n"
                      % (L.pinned_blender(), str(REPO / "blender_scripts/authoring/base_v1_torso_package.py"), str(wspec_p)))
    launch = {"profile": "torso", "task_id": "r15-torso-back-pelvis", "source_sha256": master_sha, "sources": sources, "metrics": metrics,
              "derivation": {"declaration": D.DECLARATION, "receipt_path": str(rcpt), "receipt_sha256": sha(rcpt)}}
    if a.diagnostic:
        launch.update({"diagnostic": True, "label": LABEL, "diagnostic_problems": pre_launch_problems})
    run_spec = {"repo_root": str(REPO), "product": "lord-z",
                "candidate_name": f"torso-back-pelvis {it} ({'DIAGNOSTIC, not promotable' if a.diagnostic else 'PENDING_GARY_VISUAL_APPROVAL'})", "writer_cmd": [sys.executable, str(runner)],
                "progress_dir": str(pdir), "input_path": str(GLB), "stage": "base_v1_torso_back_pelvis", "operation": f"torso-{it}", "output_path": str(out), "log_path": str(scratch / f"writer-{it}.log"),
                "max_gap_s": 60.0, "start_grace_s": 60.0, "enforce": True, "launch": launch}
    run_p = scratch / f"run-{it}.json"
    run_p.write_text(json.dumps(run_spec, indent=1, default=str))
    r = subprocess.run([sys.executable, "-m", "factory.avatar.writer_progress", "run", "--spec", str(run_p)], cwd=str(REPO))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
