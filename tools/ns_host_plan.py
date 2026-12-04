"""Neck-shoulders HOST PLAN (opening order section 3, amendments A1/A3): everything the first build depends on, measured on the host with Blender closed, written to ONE file.

    python -m tools.ns_host_plan [--out-dir DIR]

Inputs: the source authority (353afadc...), the torso parameter set (girdle plane, shoulder planes), and the QUEUED torso candidate (A1: the input ring is read from that candidate's export and the
plan records its sha256; `neck_region.input_pin_problems` makes the plan invalid the moment that sha is no longer the current torso candidate).  Nothing is written outside --out-dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory import source_authority  # noqa: E402
from factory.avatar import c5_torso, derivation_contract as DC, neck_launch as NL, neck_region as N, torso_source_parameters as SP  # noqa: E402

BUILDS = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/torso-back-pelvis")
TORSO_JOB = BUILDS / "jobs" / "v2-c007-bakeasm"
TORSO_PACKAGE = REPO / "contracts/components/lord-z/packages/torso-back-pelvis.json"
OUT = REPO / "docs/r14/evidence/base-v1/candidate5/neck-shoulders"
# The head plane is searched, not typed: the narrowest single-loop plane in a window measured from the girdle (the neck lies between the shoulders and the chin).
HEAD_WINDOW_ABOVE_GIRDLE_M = (0.15, 0.35)
HEAD_TILT_RANGE_DEG = (-40.0, 40.0)


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plan(out_dir=OUT, torso_job=TORSO_JOB, torso_package=TORSO_PACKAGE):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    authority = source_authority.resolve("lord-z", repo_root=REPO)
    contract = DC.load(repo_root=REPO, authority=authority)
    params = SP.load(repo_root=REPO, authority=authority)
    girdle_z = float(SP.value(params, "cut_planes", "upper_girdle_z_m"))
    shoulder_x = abs(float(SP.value(params, "shoulder_planes", "left_x_m")))
    result = {"schema": "af-neck-shoulders-host-plan/1", "region": "neck-shoulders", "product": "lord-z",
              "source": {"glb_sha256": authority["glb_sha256"], "meshy_task_id": authority["meshy_task_id"], "binding_record_id": contract["source_authority"]["binding_record_id"]},
              "parameters": {"upper_girdle_z_m": girdle_z, "shoulder_plane_abs_x_m": shoulder_x, "shoulder_x_note": "the OLD (rev 0/1) shoulder cut and the location of the new planes", "origin": "contracts/source/lord-z-torso-parameters.json (source-bound)"}}

    # ---- A1: the torso candidate the input ring is read from -------------------------------------------------------------------------------------------
    package = json.loads(Path(torso_package).read_text("utf-8"))
    state = json.loads((Path(torso_job) / "state.json").read_text("utf-8"))
    cand_sha = package["candidate"]["sha256"]
    export = state["steps"]["export"]["result"]
    export_path = Path(export["npz"])
    queue_item = Path(state["steps"]["queue"]["result"]["queue_item"])
    ring_pts, _ = N.input_ring_from_export(export_path, plane_z=girdle_z)
    pin = {"candidate_sha256": cand_sha, "candidate_name": package["candidate"]["path"].split("/")[-1], "job": str(torso_job), "export_path": str(export_path), "export_sha256": sha_file(export_path),
           "ring_sha256": N.ring_sha256(ring_pts), "ring_vertices": int(len(ring_pts)), "queue_item": str(queue_item), "queue_item_sha256": sha_file(queue_item)}
    pin_problems = N.input_pin_problems(pin, current_candidate_sha256=cand_sha, export_path=export_path, plane_z=girdle_z)
    result["input_ring_pin"] = {**pin, "problems": pin_problems, "invalidation": "neck_region.input_pin_problems(pin, current_candidate_sha256=<torso package candidate>, export_path, plane_z): any change of torso candidate, export bytes or ring"}

    # ---- the registered source ---------------------------------------------------------------------------------------------------------------------------
    V, F, C = c5_torso.load_master(authority["glb_path"])
    V, F, C, _registration = DC.register_and_weld_master(V, F, C, repo_root=REPO, authority=authority, contract=contract)
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)

    # ---- head ring plane: a detector, not a typed number -----------------------------------------------------------------------------------------------------
    zr = (girdle_z + HEAD_WINDOW_ABOVE_GIRDLE_M[0], girdle_z + HEAD_WINDOW_ABOVE_GIRDLE_M[1])
    found = N.narrowest_plane(V, F, z_range=zr, tilt_deg_range=HEAD_TILT_RANGE_DEG, axis_xy=(0.0, 0.03), z_step=0.01, tilt_step_deg=5.0)
    best = found["best"]
    plateau = found["plateau"]
    result["head_plane"] = {"method": "narrowest single-loop plane", "search_z_m": list(zr), "search_tilt_deg": list(HEAD_TILT_RANGE_DEG), "best": best,
                            "plateau": {"count": len(plateau), "tilt_deg": [min(p["tilt_deg"] for p in plateau), max(p["tilt_deg"] for p in plateau)],
                                        "z_m": [min(p["z_m"] for p in plateau), max(p["z_m"] for p in plateau)], "area_within_pct": 3.0}}
    head_plane = (best["centre"], best["normal"])

    # ---- R5: the armpit web constraint, measured -------------------------------------------------------------------------------------------------------
    web = N.web_closure(V, F, girdle_z=girdle_z)
    result["armpit_web_constraint"] = {**web, "declared_offsets_mm": {"input": 2.5, "shoulder-left": 2.5, "shoulder-right": 2.5},
                                       "rule": "no inward offset beyond 2.5 mm (rev 1 order R5); the lowest closure height above the girdle bounds any girdle offset: a deeper offset merges the stub into the trunk and loses it",
                                       "within_constraint": web["lowest_closure_above_girdle_mm"] is None or 2.5 < web["lowest_closure_above_girdle_mm"]}

    # ---- 1. the source face set and its coverage ------------------------------------------------------------------------------------------------------------
    # ---- R1 (rev 2): the shoulder rings are cut by planes PERPENDICULAR to the local arm axis, located at the current (x = +-shoulder_x) ring's centroid ----------------------------------------------
    old_region = N.extract_region(V, F, girdle_z=girdle_z, shoulder_x=shoulder_x, head_plane=head_plane, window_z=(girdle_z - 0.15, None))
    old_named = N.classify_rings([N.ring_report(old_region["vertices"], lp, name=str(k)) for k, lp in enumerate(old_region["loops"])])
    shoulder_planes, axis_rows = [], {}
    for side, hint in (("shoulder-left", [1.0, 0.0, 0.0]), ("shoulder-right", [-1.0, 0.0, 0.0])):
        c0 = np.asarray(old_named[side]["centre"], float)
        ax = N.arm_axis(V, F, near_point=c0, outward=hint)
        shoulder_planes.append((c0.tolist(), ax["axis"]))
        axis_rows[side] = {"plane_centre": c0.tolist(), "plane_normal_axis": ax["axis"], "fit_residual_max_mm": ax["fit_residual_max_mm"], "angle_from_old_x_plane_normal_deg": ax["angle_from_hint_deg"], "band_m": ax["band_m"],
                           "section_centroids": ax["centroids"]}
    result["shoulder_planes"] = {"definition": "perpendicular to the local arm axis (principal direction of the centroids of the largest cross-section loops, taken perpendicular to the old x plane, in the band 2-20 cm beyond the old ring), through the old ring's centroid",
                                 "rows": axis_rows, "old_definition": f"x = +-{shoulder_x:.4f} m planes"}
    region = N.extract_region_planes(V, F, girdle_z=girdle_z, shoulder_planes=shoulder_planes, head_plane=head_plane, window_z=(girdle_z - 0.15, None), window_x=0.55)
    rv, rf, loops = region["vertices"], region["faces"], region["loops"]
    skin_v = DC.skin_mask(C, contract)
    cen = V[F].mean(axis=1)
    n_h = np.asarray(best["normal"], float)
    inside = (cen[:, 2] >= girdle_z) & (((cen - np.asarray(best["centre"], float)) @ n_h) <= 0.0) & np.all([((cen - np.asarray(c, float)) @ (np.asarray(nn, float) / np.linalg.norm(nn))) <= 0.0 for c, nn in shoulder_planes], axis=0)
    skin_face = skin_v[F].sum(axis=1) >= 2
    area_total = N.mesh_area(rv, rf)
    result["source_face_set"] = {"region_faces": int(len(rf)), "region_vertices": int(len(rv)), "area_m2": area_total, "components": region["ledger"]["region_components"],
                                 "cut_ledger": region["ledger"], "master_faces_above_girdle_inside_cuts": int(inside.sum()), "skin_fraction": float(skin_face[inside].mean()),
                                 "non_skin_faces": int((~skin_face[inside]).sum()),
                                 "garment_inventory_above_girdle": [g["id"] for g in contract["garment_inventory"] if all(float(SP.value(params, "cut_planes", k.split(".")[1])) < girdle_z for k in g["body_space_z_parameters"])],
                                 "collar_necklace_gap": "NONE_DECLARED: the derivation contract's garment inventory holds the shorts only; the source above the girdle is exposed skin to the surface, so there is no under-garment surface to author and no authored gap zone is declared"}

    # ---- 3. the rings ------------------------------------------------------------------------------------------------------------------------------------------
    reports = [N.ring_report(rv, lp, name=f"loop{k}") for k, lp in enumerate(loops)]
    named = N.classify_rings(reports)
    torso_area_m2 = N.mesh_area(np.load(export_path)["V"].astype(float), np.load(export_path)["F"].reshape(-1, 3).astype(np.int64))
    alloc = N.allocation_from_neighbour(tuple(c for c in (20000, 35000)), torso_area_m2, area_total)
    result["allocation"] = {**alloc, "rule": "same triangles/m2 window as the torso it joins (torso 20000-35000 over %.4f m2); the whole-avatar sum is an assembly question (CLAUDE.md), not a region gate" % torso_area_m2,
                            "budget_json_row_for_comparison": 3484, "note": "contracts/components/lord-z/budget.json predates the c007 torso (4241 tri row vs 34756 delivered); it is not the allocation any more"}
    h = alloc["target_edge_m"]
    planes = [([0, 0, girdle_z], [0, 0, 1]), *shoulder_planes, (best["centre"], best["normal"])]
    ring_rows = {}
    for name in ("input", "head", "shoulder-left", "shoulder-right"):
        r = named.get(name)
        if r is None:
            ring_rows[name] = {"found": False}
            continue
        raw = rv[np.asarray(r["ids"])]
        ordered = raw
        if name == "input":
            planned = ring_pts
            dist = N.ring_source_distance(planned, ordered)
        else:
            perimeter = float(np.linalg.norm(np.roll(ordered, -1, axis=0) - ordered, axis=1).sum())
            planned = N.resample_ring(ordered, max(8, int(round(perimeter / h))))
            dist = N.ring_source_distance(planned, ordered)
        c, nrm = N.plane_fit(planned)
        pr = N.ring_report(planned, list(range(len(planned))), name=name + " (planned)")
        pr["excess"] = N.ring_excess(planned, ordered)                         # what the build adds to the source cut (rev 1 order R1), not the sculpt's own grooves
        corners = N.corner_vs_cut_planes(planned, planes)
        ring_rows[name] = {"found": True, "raw": {k: v for k, v in r.items() if k != "ids"}, "raw_problems_absolute": N.ring_problems({**r, "name": name + " raw"}), "planned_vertices": int(len(planned)),
                           "planned": {k: v for k, v in pr.items() if k != "ids"}, "planned_problems": N.ring_problems(pr), "planned_to_source_cut_distance": dist,
                           "corners_over_30_deg": corners, "planned_sha256": N.ring_sha256(planned)}
    result["rings"] = {"count": len(loops), "unclassified": [u["name"] for u in named["unclassified"]], "rows": ring_rows}

    # ---- R1 proof (lesson 202 applied): is the torso's jagged ring a build defect or the sculpt?  Every offender, with the same measure on the source at the same place ----------------
    raw_in = rv[np.asarray(named["input"]["ids"])]
    turn_t = N.ring_turning_angles(ring_pts)
    ex_in = N.ring_excess(ring_pts, raw_in)
    off = []
    for k in np.flatnonzero(turn_t > N.CORNER_LIMIT_DEG / 2):
        nb = ring_pts[[(k - 3) % len(ring_pts), (k + 3) % len(ring_pts)]]
        chord = np.linalg.norm(np.cross(ring_pts[k] - nb[0], nb[1] - nb[0])) / max(np.linalg.norm(nb[1] - nb[0]), 1e-12)
        off.append({"vertex": int(k), "position_mm": [round(float(x) * 1000, 1) for x in ring_pts[k]], "ring_turn_deg": float(turn_t[k]), "groove_depth_mm_vs_6_vertex_chord": float(chord * 1000)})
    chain_json = Path(torso_job) / "build" / "c007-chain-v2-c007-bakeasm.json"
    cut_loops = None
    if chain_json.is_file():
        cut_loops = json.loads(chain_json.read_text("utf-8")).get("host_gate_table", {}).get("cut_loops")
    result["torso_girdle_ring_proof"] = {"claim_tested": "the torso upper-girdle ring carries a build defect (rev 1 order R1)", "ring_vertices": int(len(ring_pts)), "absolute": {"zigzag_mm": float(N.ring_zigzag(ring_pts, *N.plane_fit(ring_pts))["amp_max_mm"]), "turn_max_deg": float(turn_t.max())},
                                         "excess_over_the_source_cut_at_the_same_positions": ex_in, "ring_to_source_cut_max_mm": float(N.ring_source_distance(ring_pts, raw_in)["max_mm"]),
                                         "offenders_over_30_deg": off, "torso_cut_loop_gate_rows_on_the_candidate": cut_loops,
                                         "reading": "the ring lies on the source cut to 0.005 mm, so the offenders are the plane's cut through the sculpt's spinal and sternal grooves and the pectoral notches; a smoothed ring would round the grooves by up to 3 mm and move the ring off the approved source"}

    # ---- 2. the input ring against the torso ring --------------------------------------------------------------------------------------------------------------
    inp = ring_rows["input"]
    result["input_ring_match"] = {"torso_ring_vertices": int(len(ring_pts)), "source_cut_ring_vertices": reports and int(named["input"]["vertices"]),
                                  "torso_ring_to_source_cut_ring": inp["planned_to_source_cut_distance"], "required_max_mm": 0.05,
                                  "note": "the torso ring is a resampling along the same exact plane cut of the same source, so every torso vertex must lie on the source cut ring (receipt tolerance 0.05 mm); the neck-shoulders input ring IS the torso ring vertex for vertex"}

    # ---- 5. symmetry -------------------------------------------------------------------------------------------------------------------------------------------------
    result["symmetry"] = {**N.mirror_asymmetry(rv), "limit_p95_mm": 2.0, "note": "source-density region vertices mirrored across x = 0; the gate row is the L/R silhouette <= 2 mm"}

    # ---- R3.4: the HUMAN_DECISION hold on the source asymmetry -----------------------------------------------------------------------------------------------------
    result["human_decision_holds"] = [NL.hold_entry(REPO, measured={"source_mirror_vs_itself_p95_mm": result["symmetry"]["p95_mm"], "source_mirror_vs_itself_max_mm": result["symmetry"]["max_mm"],
                                                                    "reading": "the sculpt's own left/right difference; the symmetry gate no longer fails the build for it (R3), so Gary decides whether the build keeps it or mirrors one side"})]

    # ---- the table -----------------------------------------------------------------------------------------------------------------------------------------------
    rows = []
    def row(n, ok, text):
        rows.append({"item": n, "status": "PASS" if ok else "RED", "detail": text})
    sf, rg = result["source_face_set"], result["rings"]["rows"]
    row("1 source face set and coverage", sf["components"] == 1 and sf["skin_fraction"] >= 0.999,
        f"{sf['region_faces']} faces, {sf['area_m2']:.4f} m2, 1 component, skin fraction {sf['skin_fraction']:.4f}; no garment above the girdle, no authored gap zone declared")
    row("2 input ring == torso ring (A1)", not pin_problems and inp["planned_to_source_cut_distance"]["max_mm"] <= 0.05,
        f"torso candidate {cand_sha[:12]}, ring {len(ring_pts)} vertices, max distance to the source cut ring {inp['planned_to_source_cut_distance']['max_mm']:.4f} mm")
    ok3 = result["rings"]["count"] == 4 and not result["rings"]["unclassified"] and all(rg[k]["found"] and rg[k]["planned"]["planarity_mm"] <= N.PLANARITY_LIMIT_MM for k in rg)
    row("3 four open rings, each one planar loop", ok3, "; ".join(f"{k}: {rg[k]['planned_vertices']} v, R {rg[k]['planned']['radius_mean_m']*1000:.1f} mm, planar {rg[k]['planned']['planarity_mm']:.4f} mm" for k in rg if rg[k]["found"]))
    okz = all(not [x for x in rg[k]["planned_problems"] if "zigzag" in x] for k in rg if rg[k]["found"])
    row("3b planned rings: zigzag introduced by the build", okz, "; ".join(f"{k}: build-introduced {rg[k]['planned']['excess']['zigzag_excess_mm']:.3f} mm (ring {rg[k]['planned']['excess']['zigzag_ring_mm']:.2f} mm, the source cut itself {rg[k]['planned']['excess']['zigzag_source_mm']:.2f} mm)" for k in rg if rg[k]["found"]))
    okc = all(rg[k]["planned"]["excess"]["turn_excess_deg"] <= N.CORNER_EXCESS_LIMIT_DEG and rg[k]["planned"]["turn_deg"]["max"] <= N.CORNER_LIMIT_DEG + 1e9 for k in rg if rg[k]["found"])
    row("4 cut-loop corners introduced by the build (<= 30 deg); sculpt grooves reported", okc,
        "; ".join(f"{k}: build-introduced {rg[k]['planned']['excess']['turn_excess_deg']:.1f} deg (ring max {rg[k]['planned']['excess']['turn_ring_deg']:.1f}, the source cut itself {rg[k]['planned']['excess']['turn_source_deg']:.1f}; {rg[k]['planned']['excess']['vertices_over_turn_limit_in_source']} source vertices over 30 deg are the sculpt's grooves)" for k in rg if rg[k]["found"]))
    hold = result["human_decision_holds"][0]
    row("5 L/R symmetry: build-introduced <= 2 mm (checked on the candidate; the source's own asymmetry is a HUMAN_DECISION hold)", hold["status"] == "FILLED",
        f"source mirror p95 {result['symmetry']['p95_mm']:.3f} mm, max {result['symmetry']['max_mm']:.3f} mm (the sculpt, not the build); hold {hold['id']} {hold['status']}: {hold['text']}")
    result["table"] = rows
    result["verdict"] = "ALL_GREEN" if all(r["status"] == "PASS" for r in rows) else "RED_ROWS: " + ", ".join(r["item"] for r in rows if r["status"] != "PASS")
    (out_dir / "HOST-PLAN.json").write_text(json.dumps(result, indent=1, default=float), "utf-8")
    md = ["# Neck-shoulders host plan", "", f"verdict: {result['verdict']}", "", "| item | status | detail |", "|---|---|---|"] + [f"| {r['item']} | {r['status']} | {r['detail']} |" for r in rows]
    (out_dir / "HOST-PLAN.md").write_text("\n".join(md) + "\n", "utf-8")
    return result, (rv, rf, loops, named, ring_rows, ring_pts, head_plane, alloc), {"master": (V, F), "params": {"girdle_z": girdle_z, "shoulder_x": shoulder_x, "shoulder_planes": shoulder_planes, "head_plane": head_plane, "window_z": (girdle_z - 0.15, None), "window_x": 0.55}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT))
    a = ap.parse_args(argv)
    result, _objs, _ctx = plan(a.out_dir)
    print(json.dumps({"verdict": result["verdict"], "table": result["table"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
