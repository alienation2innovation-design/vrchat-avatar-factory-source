"""c007 rev 12 C2 (host plan, read-only): join the wall-plane zone to the skin (K from span, S2 leaves the derived faces alone) and run the rev 12 gate table.
argv: 1 = zone pickle from tools.c007_rev12_zone, 2 = field cache.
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
from tools.c007_rev7_gates import master_source
from tools.c007_rev7_orientation import jwrite
from tools.c007_rev12_gates import table

OUT = R.ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev12"


def build_zone(prepared, zone_vertices, label):
    cut = prepared["cut"]
    skin_pts = np.asarray(cut["skin"]["vertices"], float)[np.asarray(cut["skin"]["hem_loop"], np.int64)]
    cloth_pts = np.asarray(zone_vertices, float)[np.asarray(cut["cloth"]["hem_loop"], np.int64)]
    span = C.loft_row_count_from_span(skin_pts, cloth_pts, target_edge_length_m=prepared["target_edge"])
    assembled = C.assemble_ruled_pocket_surface(cut, zone_vertices, target_edge_length_m=prepared["target_edge"], cloth_target_density_rows=4, k_count=span["K"])
    contract = assembled["join_relaxation_contract"]
    relaxed = C.relax_join_rows(assembled["vertices"], zone=contract["zone"], above_row=contract["above_row"], join_rows=contract["join_rows"],
                                reference_vertices=zone_vertices, reference_faces=cut["cloth"]["faces"], rows=2, iterations=10)
    frozen = np.asarray(assembled["face_zone"], object) == C.UNDER_GARMENT_ZONE
    derived = C.derive_whole_surface(relaxed["vertices"], assembled["faces"], target_faces=E.TARGET_FACES, frozen_face_mask=frozen)
    vertex_zones = np.asarray(assembled["face_zone"], object)[np.asarray(derived["source_face_ids"], np.int64)]
    closed = C.close_small_holes(derived["vertices"], derived["faces"], max_vertices=6, declared_interface_count=4, vertex_zones=vertex_zones)
    return {"label": label, "assembled": assembled, "relaxed": relaxed, "derived": derived, "closed": closed, "vertex_zones": vertex_zones, "contract": contract,
            "span": span, "frozen_faces": int(frozen.sum())}


def main() -> int:
    prepared = R._prepare_loops(wall_cut=True)
    z = pickle.load(open(sys.argv[1], "rb"))
    field = pickle.load(open(sys.argv[2], "rb"))
    zv, zf, plane_z = np.asarray(z["vertices"], float), np.asarray(z["faces"], np.int64), float(z["plane_z"])
    loops = D.boundary_loops_tri(zf)
    on_plane = [int((np.abs(zv[np.asarray(lp), 2] - plane_z) < 1e-6).sum()) for lp in loops]
    hem = [loops[int(np.argmax(on_plane))]]
    prepared2 = copy.copy(prepared)
    prepared2["cut"] = {**prepared["cut"], "cloth": {**prepared["cut"]["cloth"], "vertices": zv, "faces": zf, "hem_loop": list(map(int, hem[0]))}}
    cv = np.asarray(prepared["cut"]["cloth"]["vertices"], float)
    cf = np.asarray(prepared["cut"]["cloth"]["faces"], np.int64)
    movable = np.ones(len(cv), bool)
    movable[list({x for lp in D.boundary_loops_tri(cf) for x in lp})] = False
    wrinkle_p95 = float(np.percentile(C._normal_highpass_mm(cv, cf)[movable], 95)) / 1000.0
    run = build_zone(prepared2, zv, "derive_zone on the wall plane (rev 12)")
    asm = run["assembled"]
    after = C.sheet_orientation_report(zv, zf, source=master_source())
    gates = table(prepared, run, field, wrinkle_p95, after, "rev 12: wall-plane zone, K from span, S2 frozen zone")
    report = {"schema": "af-c007-rev12-join/1", "w1_plane_moved_mm": prepared["wall_cut"]["moved_mm"], "t_mm": float(prepared["gap"]["signed_mean_mm"]),
              "loft": {k: asm["report"][k] for k in ("N", "K", "hem_bridge_faces", "connected_components", "boundary_loop_vertex_counts")},
              "W2_span": run["span"], "S2": {k: v for k, v in run["derived"]["report"].items() if k in ("frozen_faces", "faces_before", "faces_after", "target_faces")},
              "frozen_faces_input": run["frozen_faces"], "gates": gates,
              "delivered": {"vertices": int(len(run["closed"]["vertices"])), "faces": int(len(run["closed"]["faces"]))}}
    jwrite(OUT / "C2-join-gate-table.json", report)
    pickle.dump({"closed": run["closed"], "vertex_zones": run["vertex_zones"]}, open(sys.argv[1] + ".join", "wb"))
    brief = {n: {"status": gates[n]["status"], "problems": gates[n]["problems"][:3]} for n in gates["order"]}
    print(json.dumps({"loft": report["loft"], "K_per_sector": run["span"]["K_per_sector"], "delivered": report["delivered"], "S2": report["S2"],
                      "gates": brief, "verdict": gates["verdict"], "first_red": gates["first_red"]}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
