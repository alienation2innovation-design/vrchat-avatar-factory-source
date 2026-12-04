"""Run rev-4c's second/final experiment through the frozen post-S2 stop."""
from __future__ import annotations

import json

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R


EXPERIMENT_ID = "REV4C_RULED_ASSEMBLY_POST_S2"
TARGET_FACES = 35000


def _delivered_zone_faces(derived, source_face_zone, zone):
    vertex_zone = np.asarray(source_face_zone, object)[
        np.asarray(derived["source_face_ids"], np.int64)]
    face_zone = vertex_zone[np.asarray(derived["faces"], np.int64)]
    return np.flatnonzero((face_zone == zone).sum(axis=1) >= 2)


def main():
    ledger = json.loads(R.LEDGER.read_text("utf-8"))
    existing = [index for index, row in enumerate(ledger["experiments"])
                if row.get("id") == EXPERIMENT_ID]
    if existing:
        row_index = existing[0]
        if ledger["experiments"][row_index].get("status") != "RUNNING":
            raise RuntimeError(f"experiment already recorded: {EXPERIMENT_ID}")
    else:
        if sum(row.get("id", "").startswith("REV4C_")
               for row in ledger["experiments"]) >= 2:
            raise RuntimeError("rev4c two-experiment limit reached")
        ledger["experiments"].append(
            {"id": EXPERIMENT_ID, "status": "RUNNING"})
        row_index = len(ledger["experiments"]) - 1
        R._write(ledger)

    prepared = R._prepare_loops()
    assembled = C.assemble_ruled_pocket_surface(
        prepared["cut"], prepared["offset"]["vertices"],
        target_edge_length_m=prepared["target_edge"], _legacy_count=393)
    pre_s2 = C.band_quality(
        assembled["vertices"], assembled["faces"],
        assembled["bridge_face_ids"])
    derived = C.derive_whole_surface(
        assembled["vertices"], assembled["faces"],
        target_faces=TARGET_FACES)
    delivered_loft = _delivered_zone_faces(
        derived, assembled["face_zone"], C.AUTHORED_UNDER_GARMENT_LOFT)
    post_s2 = C.band_quality(
        derived["vertices"], derived["faces"], delivered_loft)

    faults = D.directed_edge_faults(np.asarray(derived["faces"], np.int64))
    components, _labels = D.components(np.asarray(derived["faces"], np.int64))
    loops = D.boundary_loops_tri(np.asarray(derived["faces"], np.int64))
    g4_problems = []
    if components != 1:
        g4_problems.append(f"delivered surface has {components} components")
    if faults["same_direction_twice"]:
        g4_problems.append("delivered surface has same-direction edges")
    if faults["non_manifold_edges"]:
        g4_problems.append("delivered surface has non-manifold edges")
    g2_problems = C.source_band_row_problems(
        "authored-under-garment-loft", post_s2)
    stopped = bool(g4_problems or g2_problems)
    order = ["L5", "G4", "G2_POST_S2", "G3", "relief_smoothness",
             "stretch", "tris", "correspondence"]
    table = {
        "order": order,
        "L5": {"status": "PASS", "measurements": {
            "N": assembled["report"]["N"],
            "K": assembled["report"]["K"],
            "first_crossing": assembled["report"]["first_crossing"],
        }, "problems": []},
        "G4": {"status": "PASS" if not g4_problems else "FAIL",
               "measurements": {
                   "connected_components": int(components),
                   "same_direction_twice": int(faults["same_direction_twice"]),
                   "non_manifold_edges": int(faults["non_manifold_edges"]),
                   "boundary_loop_count": len(loops),
                   "boundary_loop_vertex_counts": sorted(
                       map(len, loops), reverse=True),
                   "s2": derived["report"],
               }, "problems": g4_problems},
        "G2_POST_S2": {
            "status": "PASS" if not g2_problems else "FAIL",
            "measurements": post_s2, "problems": g2_problems},
    }
    for name in order[3:]:
        table[name] = {
            "status": "NOT_RUN_AFTER_FROZEN_RED" if stopped
                      else "NOT_IMPLEMENTED_AFTER_LOCAL_GREEN",
            "problems": [],
        }
    table["all_green"] = False
    table["c007_launch"] = "REFUSED_NOT_ALL_GREEN"
    blocker = ((g4_problems + g2_problems)[0] if stopped else
               "rev4c local post-S2 gates passed; remaining proof stages unavailable")

    ledger.update({
        "source_sha256": prepared["authority"]["glb_sha256"],
        "source_task_id": prepared["authority"]["meshy_task_id"],
        "registration": prepared["registration"],
        "parameters_sha256": prepared["parameters"]["sha256"],
        "garment_component": prepared["garment_component"],
        "component_cleanup": prepared["cleanup"],
        "allocation_edge_derivation": prepared["edge_derivation"],
        "plan_table": table,
        "all_green_host_plan": False,
        "blocker": blocker,
        "blender_started": False,
        "c007": "NOT_STARTED",
    })
    ledger["experiments"][row_index] = {
        "id": EXPERIMENT_ID,
        "status": "REJECT_POST_S2_G4_G2" if stopped else "KEEP_LOCAL_GREEN",
        "loft": assembled["report"],
        "pre_s2_g2_diagnostic": pre_s2,
        "s2": derived["report"],
        "post_s2_loft_face_count": int(len(delivered_loft)),
        "post_s2_g2": post_s2,
    }
    R._write(ledger)
    print(json.dumps({
        "status": ledger["experiments"][row_index]["status"],
        "pre_s2_g2": pre_s2,
        "post_s2_g2": post_s2,
        "G4": table["G4"],
        "blocker": blocker,
        "blender_started": False,
    }, indent=2))
    return 1 if stopped else 2


if __name__ == "__main__":
    raise SystemExit(main())
