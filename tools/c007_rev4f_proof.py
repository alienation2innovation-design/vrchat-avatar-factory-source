"""Continue rev-4f experiment 1 through the frozen proof order.

This is deliberately separate from the experiment ledger writer: experiment 1
is immutable once measured.  The proof reconstructs it deterministically and
updates only the plan table.  It stops at the first red gate and never starts
Blender itself.
"""
from __future__ import annotations

import json

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R
from tools import c007_rev4f_plan as E


def _construct():
    prepared = R._prepare_loops()
    assembled = C.assemble_ruled_pocket_surface(
        prepared["cut"], prepared["offset"]["vertices"],
        target_edge_length_m=prepared["target_edge"])
    contract = assembled["join_relaxation_contract"]
    relaxed = C.relax_join_rows(
        assembled["vertices"], zone=contract["zone"],
        above_row=contract["above_row"], join_rows=contract["join_rows"],
        reference_vertices=prepared["offset"]["vertices"],
        reference_faces=prepared["cut"]["cloth"]["faces"],
        rows=2, iterations=10)
    derived = C.derive_whole_surface(
        relaxed["vertices"], assembled["faces"],
        target_faces=E.TARGET_FACES)
    return prepared, assembled, relaxed, derived


def main():
    ledger = json.loads(E.LEDGER.read_text("utf-8"))
    rows = [row for row in ledger.get("experiments", [])
            if row.get("id") == E.EXPERIMENT_ID]
    if len(rows) != 1 or rows[0].get("status") != "E1_KEEP_LOCAL_GREEN":
        raise RuntimeError("rev4f experiment 1 is not a retained local-green result")
    prepared, assembled, relaxed, derived = _construct()
    faces = np.asarray(derived["faces"], np.int64)
    faults = D.directed_edge_faults(faces)
    components, _labels = D.components(faces)
    loops = D.boundary_loops_tri(faces)
    g4_problems = []
    if components != 1:
        g4_problems.append(f"delivered surface has {components} components")
    if faults["same_direction_twice"]:
        g4_problems.append("delivered surface has same-direction edges")
    if faults["non_manifold_edges"]:
        g4_problems.append("delivered surface has non-manifold edges")
    delivered_band = E._delivered_zone_faces(
        derived, assembled["face_zone"],
        (C.AUTHORED_UNDER_GARMENT_LOFT,))
    post_s2 = C.band_quality(
        derived["vertices"], derived["faces"], delivered_band)
    g2_problems = C.source_band_row_problems(
        "authored-under-garment-loft", post_s2)

    rings = None
    g3_problems = []
    if not g4_problems and not g2_problems:
        try:
            rings = C.classify_boundary_rings(
                derived["vertices"], derived["faces"])
        except (RuntimeError, ValueError) as exc:
            g3_problems.append(str(exc))

    order = ["G4", "G2_POST_S2", "G3", "relief_smoothness",
             "stretch", "tris", "correspondence"]
    table = {
        "order": order,
        "G4": {
            "status": "PASS" if not g4_problems else "FAIL",
            "measurements": {
                "connected_components": int(components),
                "same_direction_twice": int(faults["same_direction_twice"]),
                "non_manifold_edges": int(faults["non_manifold_edges"]),
                "boundary_loop_count": len(loops),
                "boundary_loop_vertex_counts": sorted(
                    map(len, loops), reverse=True),
                "s2": derived["report"],
            },
            "problems": g4_problems,
        },
        "G2_POST_S2": {
            "status": "PASS" if not g2_problems else "FAIL",
            "measurements": post_s2,
            "problems": g2_problems,
        },
        "G3": {
            "status": "PASS" if not g3_problems else "FAIL",
            "measurements": {
                "classified_rings": rings,
                "boundary_loop_count": len(loops),
                "boundary_loop_vertex_counts": sorted(
                    map(len, loops), reverse=True),
            },
            "problems": g3_problems,
        },
    }
    stopped = bool(g4_problems or g2_problems or g3_problems)
    stop_name = next((name for name in ("G4", "G2_POST_S2", "G3")
                      if table[name]["status"] == "FAIL"), None)
    for name in order[3:]:
        table[name] = {
            "status": (f"NOT_RUN_AFTER_{stop_name}" if stopped else
                       "PENDING_AFTER_G3_GREEN"),
            "problems": [],
        }
    table["all_green"] = False
    table["c007_launch"] = "REFUSED_NOT_ALL_GREEN"
    if stopped:
        blocker = table[stop_name]["problems"][0]
    else:
        blocker = "G4/G2/G3 green; remaining frozen proof stages are pending."
    ledger.update({
        "source_sha256": prepared["authority"]["glb_sha256"],
        "parameters_sha256": prepared["parameters"]["sha256"],
        "plan_table": table,
        "all_green_host_plan": False,
        "blocker": blocker,
        "blender_started": False,
        "c007": "NOT_STARTED",
        "proof_reconstruction": {
            "construction": "rev4d-cosine-loft-plus-rev4f-E1",
            "join_relaxation": relaxed["report"],
            "s2": derived["report"],
        },
    })
    E._write(ledger)
    print(json.dumps({
        "plan_table": table,
        "blocker": blocker,
        "blender_started": False,
    }, indent=2))
    return 1 if stopped else 2


if __name__ == "__main__":
    raise SystemExit(main())
