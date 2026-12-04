"""Run c007 rev-4f experiment 1 from the rev-4d cosine baseline.

The receipt is written before any host geometry work.  This tool never starts
Blender; it either leaves a local G4/G2 green plan for the remaining frozen
proof order or records the exact blocker that authorizes experiment 2.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tools import c007_rev4c_plan as R


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev4f"
LEDGER = OUT / "EXPERIMENT-LEDGER.json"
DIRECTIVE = "docs/handoffs/2026-10-16-c007-rev4f-spread-the-bend.md"
TARGET_FACES = 35000
EXPERIMENT_ID = "REV4F_E1_SPREAD_CLOTH_JOIN_TWO_ROWS"


def _write(document):
    OUT.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(document, indent=2) + "\n", "utf-8")


def _start():
    if LEDGER.exists():
        document = json.loads(LEDGER.read_text("utf-8"))
    else:
        document = {
            "schema": "af-c007-rev4f-ledger/1",
            "directive": DIRECTIVE,
            "baseline": {
                "construction": "rev4d-cosine-loft",
                "post_s2_g2_max_dihedral_deg": 61.41411258368715,
                "rejected_method_not_revisited": "rev4e-hermite",
            },
            "experiments": [],
            "experiment_limit": 2,
            "blender_started": False,
            "c007": "NOT_STARTED",
        }
    for index, row in enumerate(document["experiments"]):
        if row.get("id") != EXPERIMENT_ID:
            continue
        if row.get("status") == "RUNNING":
            return document, index
        raise RuntimeError(f"experiment already recorded: {EXPERIMENT_ID}")
    if len(document["experiments"]) >= int(document["experiment_limit"]):
        raise RuntimeError("rev4f experiment limit reached")
    document["experiments"].append({"id": EXPERIMENT_ID, "status": "RUNNING"})
    _write(document)
    return document, len(document["experiments"]) - 1


def _delivered_zone_faces(derived, source_face_zone, zones):
    vertex_zone = np.asarray(source_face_zone, object)[
        np.asarray(derived["source_face_ids"], np.int64)]
    face_zone = vertex_zone[np.asarray(derived["faces"], np.int64)]
    return np.flatnonzero(np.isin(face_zone, tuple(zones)).sum(axis=1) >= 2)


def _g4(derived):
    faces = np.asarray(derived["faces"], np.int64)
    faults = D.directed_edge_faults(faces)
    components, _labels = D.components(faces)
    loops = D.boundary_loops_tri(faces)
    problems = []
    if components != 1:
        problems.append(f"delivered surface has {components} components")
    if faults["same_direction_twice"]:
        problems.append("delivered surface has same-direction edges")
    if faults["non_manifold_edges"]:
        problems.append("delivered surface has non-manifold edges")
    return problems, {
        "connected_components": int(components),
        "same_direction_twice": int(faults["same_direction_twice"]),
        "non_manifold_edges": int(faults["non_manifold_edges"]),
        "boundary_loop_count": len(loops),
        "boundary_loop_vertex_counts": sorted(map(len, loops), reverse=True),
        "s2": derived["report"],
    }


def main():
    ledger, row_index = _start()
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
    vertices = relaxed["vertices"]
    authored_faces = np.flatnonzero(
        assembled["face_zone"] == C.AUTHORED_UNDER_GARMENT_LOFT)
    pre_s2 = C.band_quality(vertices, assembled["faces"], authored_faces)
    derived = C.derive_whole_surface(
        vertices, assembled["faces"], target_faces=TARGET_FACES)
    delivered_band = _delivered_zone_faces(
        derived, assembled["face_zone"],
        (C.AUTHORED_UNDER_GARMENT_LOFT,))
    post_s2 = C.band_quality(
        derived["vertices"], derived["faces"], delivered_band)
    g4_problems, g4_measurements = _g4(derived)
    g2_problems = C.source_band_row_problems(
        "authored-under-garment-loft", post_s2)
    local_red = bool(g4_problems or g2_problems)
    experiment_2_required = bool(
        float(post_s2["dihedral_max_deg"]) > 60.0)
    order = ["G4", "G2_POST_S2", "G3", "relief_smoothness",
             "stretch", "tris", "correspondence"]
    table = {
        "order": order,
        "G4": {"status": "PASS" if not g4_problems else "FAIL",
               "measurements": g4_measurements, "problems": g4_problems},
        "G2_POST_S2": {
            "status": "PASS" if not g2_problems else "FAIL",
            "measurements": post_s2, "problems": g2_problems},
    }
    for name in order[2:]:
        table[name] = {
            "status": ("PENDING_AFTER_LOCAL_GREEN" if not local_red else
                       "NOT_RUN_AFTER_FROZEN_RED"),
            "problems": [],
        }
    table["all_green"] = False
    table["c007_launch"] = "REFUSED_NOT_ALL_GREEN"
    if experiment_2_required:
        blocker = (
            f"Experiment 1 leaves G2 max {post_s2['dihedral_max_deg']:.6f}° "
            "above the frozen 60° limit; experiment 2 is required.")
        status = "E1_REJECT_MAX_OVER_60_RUN_E2"
    elif local_red:
        blocker = (g4_problems + g2_problems)[0]
        status = "E1_REJECT_LOCAL_GATE"
    else:
        blocker = "Experiment 1 local G4/G2 green; continue frozen proof order."
        status = "E1_KEEP_LOCAL_GREEN"

    ledger.update({
        "source_sha256": prepared["authority"]["glb_sha256"],
        "source_task_id": prepared["authority"]["meshy_task_id"],
        "registration": prepared["registration"],
        "parameters_sha256": prepared["parameters"]["sha256"],
        "allocation_edge_derivation": prepared["edge_derivation"],
        "plan_table": table,
        "all_green_host_plan": False,
        "blocker": blocker,
        "experiment_2_required": experiment_2_required,
        "blender_started": False,
        "c007": "NOT_STARTED",
    })
    ledger["experiments"][row_index] = {
        "id": EXPERIMENT_ID,
        "status": status,
        "construction": "rev4d-cosine-loft-plus-rev4f-join-relaxation",
        "loft": assembled["report"],
        "join_relaxation": relaxed["report"],
        "pre_s2_g2": pre_s2,
        "s2": derived["report"],
        "post_s2_scored_face_count": int(len(delivered_band)),
        "post_s2_g2": post_s2,
    }
    _write(ledger)
    print(json.dumps({
        "status": status,
        "experiment_2_required": experiment_2_required,
        "join_rows": relaxed["report"]["per_row"],
        "pre_s2_g2": pre_s2,
        "post_s2_g2": post_s2,
        "G4": table["G4"],
        "blocker": blocker,
        "blender_started": False,
    }, indent=2))
    return 1 if local_red else 0


if __name__ == "__main__":
    raise SystemExit(main())
