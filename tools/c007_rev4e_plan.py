"""Run c007 rev-4e's selected C1 Hermite endpoint branch through G4/G2."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev4e"
LEDGER = OUT / "EXPERIMENT-LEDGER.json"
DIRECTIVE = "docs/handoffs/2026-10-16-c007-rev4e-last-degree.md"
TARGET_FACES = 35000
EXPERIMENT_ID = "E1B_C1_HERMITE_WITH_EQUAL_COUNT_CLOTH_NEIGHBOUR"


def _write(document):
    OUT.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(document, indent=2) + "\n", "utf-8")


def _start():
    if LEDGER.exists():
        document = json.loads(LEDGER.read_text("utf-8"))
    else:
        document = {
            "schema": "af-c007-rev4e-ledger/1",
            "directive": DIRECTIVE,
            "experiments": [],
            "experiment_limit": 2,
            "blender_started": False,
            "c007": "NOT_STARTED",
        }
    if any(row.get("id") == EXPERIMENT_ID for row in document["experiments"]):
        raise RuntimeError(f"experiment already recorded: {EXPERIMENT_ID}")
    if len(document["experiments"]) >= int(document["experiment_limit"]):
        raise RuntimeError("rev4d experiment limit reached")
    document["experiments"].append({"id": EXPERIMENT_ID, "status": "RUNNING"})
    _write(document)
    return document, len(document["experiments"]) - 1


def _delivered_zone_faces(derived, source_face_zone, zones):
    vertex_zone = np.asarray(source_face_zone, object)[
        np.asarray(derived["source_face_ids"], np.int64)]
    face_zone = vertex_zone[np.asarray(derived["faces"], np.int64)]
    return np.flatnonzero(np.isin(face_zone, tuple(zones)).sum(axis=1) >= 2)


def main():
    ledger, row_index = _start()
    prepared = R._prepare_loops()
    assembled = C.assemble_ruled_pocket_surface(
        prepared["cut"], prepared["offset"]["vertices"],
        target_edge_length_m=prepared["target_edge"],
        c1_endpoint_tangents=True)
    # Keep the frozen rev-4c G2 measured region exactly: authored loft faces.
    # The first rev-4d diagnostic widened this to all rim adapters and is kept
    # in the ledger as a refused, non-comparable measurement.
    pre_faces = np.flatnonzero(
        assembled["face_zone"] == C.AUTHORED_UNDER_GARMENT_LOFT)
    pre_s2 = C.band_quality(
        assembled["vertices"], assembled["faces"], pre_faces)
    derived = C.derive_whole_surface(
        assembled["vertices"], assembled["faces"],
        target_faces=TARGET_FACES)
    delivered_band = _delivered_zone_faces(
        derived, assembled["face_zone"],
        (C.AUTHORED_UNDER_GARMENT_LOFT,))
    post_s2 = C.band_quality(
        derived["vertices"], derived["faces"], delivered_band)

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
            "skin_target_density_rows": assembled["report"]
                ["skin_boundary_retopology"]["target_density_rows"],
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
            "status": "NOT_RUN_AFTER_FROZEN_RED" if stopped else
                      "PENDING_AFTER_LOCAL_GREEN",
            "problems": [],
        }
    table["all_green"] = False
    table["c007_launch"] = "REFUSED_NOT_ALL_GREEN"
    blocker = ((g4_problems + g2_problems)[0] if stopped else
               "rev4e E1 local post-S2 gates passed; continue frozen proof order")

    ledger.update({
        "source_sha256": prepared["authority"]["glb_sha256"],
        "source_task_id": prepared["authority"]["meshy_task_id"],
        "registration": prepared["registration"],
        "parameters_sha256": prepared["parameters"]["sha256"],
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
        "pre_s2_g2": pre_s2,
        "s2": derived["report"],
        "post_s2_scored_face_count": int(len(delivered_band)),
        "post_s2_g2": post_s2,
    }
    _write(ledger)
    print(json.dumps({
        "status": ledger["experiments"][row_index]["status"],
        "N": assembled["report"]["N"],
        "K": assembled["report"]["K"],
        "skin_adapter_schedule": assembled["report"]
            ["skin_boundary_retopology"]["adapter_schedule"],
        "per_row": assembled["report"]["per_row"],
        "pre_s2_g2": pre_s2,
        "post_s2_g2": post_s2,
        "G4": table["G4"],
        "blocker": blocker,
        "blender_started": False,
    }, indent=2))
    return 1 if stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
