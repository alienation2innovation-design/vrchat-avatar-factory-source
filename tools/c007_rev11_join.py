"""c007 rev 11 Z12 (host plan, read-only): join the derived zone to the skin by the rev 4c/4d/4f loft and run the full gate table.

The rev 10/11 `derive_zone` surface replaces the offset cloth sheet: the hem loop of the zone is the planar boundary at the cloth
cut plane, the loft/S2/hole-close chain is unchanged (`tools.c007_rev5_diagnose.build`).  Bounds and relief are measured against the
raw cloth exactly as in rev 7; the three evaluators that live in the torso job (stretch, tris, correspondence) stay host-side
substitutes, and the correspondence gate is told the under-garment zone is exempt (rev 9 D7).
argv: 1 = zone pickle from tools.c007_rev11_zone.
"""
from __future__ import annotations

import copy
import json
import pickle
import sys

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R
from tools import c007_rev4f_plan as E
from tools.c007_rev7_gates import master_source, table
from tools.c007_rev7_orientation import jwrite

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev11"


def build_zone(prepared, zone_vertices, label):
    """tools.c007_rev5_diagnose.build with the cloth side already at the loft density: four rows at the target count give the join
    relaxation its B / relaxed / anchor rows (the old 321-vertex cloth rim needed an 8-row transition strip instead)."""
    assembled = C.assemble_ruled_pocket_surface(prepared["cut"], zone_vertices, target_edge_length_m=prepared["target_edge"], cloth_target_density_rows=4)
    contract = assembled["join_relaxation_contract"]
    relaxed = C.relax_join_rows(assembled["vertices"], zone=contract["zone"], above_row=contract["above_row"], join_rows=contract["join_rows"],
                                reference_vertices=zone_vertices, reference_faces=prepared["cut"]["cloth"]["faces"], rows=2, iterations=10)
    derived = C.derive_whole_surface(relaxed["vertices"], assembled["faces"], target_faces=E.TARGET_FACES)
    vertex_zones = np.asarray(assembled["face_zone"], object)[np.asarray(derived["source_face_ids"], np.int64)]
    closed = C.close_small_holes(derived["vertices"], derived["faces"], max_vertices=6, declared_interface_count=4, vertex_zones=vertex_zones)
    return {"label": label, "assembled": assembled, "relaxed": relaxed, "derived": derived, "closed": closed, "vertex_zones": vertex_zones, "contract": contract}


def main() -> int:
    prepared = R._prepare_loops()
    z = pickle.load(open(sys.argv[1], "rb"))
    zv, zf, plane_z = np.asarray(z["vertices"], float), np.asarray(z["faces"], np.int64), float(z["plane_z"])
    loops = D.boundary_loops_tri(zf)
    on_plane = [int((np.abs(zv[np.asarray(lp), 2] - plane_z) < 1e-6).sum()) for lp in loops]
    hem = [loops[int(np.argmax(on_plane))]]
    dz = (plane_z - zv[np.asarray(hem[0]), 2]) * 1000.0
    hem_planarity = {"vertices": int(len(dz)), "on_plane": int((dz < 1e-3).sum()), "below_plane_over_1mm": int((dz > 1.0).sum()), "max_below_plane_mm": float(dz.max())}
    hem_problems = C.hem_loop_planarity_problems(zv, hem[0], plane_z)
    prepared2 = copy.copy(prepared)
    prepared2["cut"] = {**prepared["cut"], "cloth": {**prepared["cut"]["cloth"], "vertices": zv, "faces": zf, "hem_loop": list(map(int, hem[0]))}}
    report = {"schema": "af-c007-rev11-join/1", "zone_faces": int(len(zf)), "hem_loop_vertices": int(len(hem[0])), "hem_loop_planarity": hem_planarity, "hem_loop_planarity_problems": hem_problems,
              "zone_boundary_loops": sorted((len(lp) for lp in D.boundary_loops_tri(zf)), reverse=True)}
    run = build_zone(prepared2, zv, "derive_zone sigma 1.5")
    asm = run["assembled"]
    report["loft"] = {k: asm["report"][k] for k in ("N", "K", "hem_bridge_faces", "connected_components", "boundary_loop_vertex_counts")}
    after = C.sheet_orientation_report(zv, zf, source=master_source())
    m8 = {"report": {"raw_wrinkle_amplitude_p95_mm": 0.0, "t_mean_mm": float(prepared["gap"]["signed_mean_mm"]), "t_zone_mm": float(prepared["gap"]["signed_mean_mm"]),
                     "fold_back_edges_before": 0, "fold_back_edges_after": C.fold_back_edge_count(zv, zf)}}
    gates = table(prepared, run, m8, after, "derive_zone sigma 1.5 (rev 11)")
    report["gates"] = gates
    report["delivered"] = {"vertices": int(len(run["closed"]["vertices"])), "faces": int(len(run["closed"]["faces"]))}
    jwrite(OUT / "Z12-join-gate-table.json", report)
    pickle.dump({"closed": run["closed"], "vertex_zones": run["vertex_zones"]}, open(sys.argv[1] + ".join", "wb"))
    brief = {n: {"status": gates[n]["status"], "problems": gates[n]["problems"][:3]} for n in gates["order"]}
    print(json.dumps({"loft": report["loft"], "zone_boundary_loops": report["zone_boundary_loops"], "delivered": report["delivered"],
                      "gates": brief, "verdict": gates["verdict"], "first_red": gates["first_red"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
