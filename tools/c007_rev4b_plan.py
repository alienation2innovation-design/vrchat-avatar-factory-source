"""Run c007 rev 4b through S2 before scoring the frozen loft gates.

This is a host-only experiment.  It writes the ledger before construction and
never launches Blender.  The raw loft score is retained as a diagnostic; the
delivered-plan decision is made only on the S2 collapse-decimated and exactly
shrinkwrapped surface.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory import source_authority
from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from factory.avatar import c5_torso
from factory.avatar import derivation_contract as DC
from factory.avatar import torso_source_parameters as SP
from tools import c007_tall_loft_plan as T


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev4"
LEDGER = OUT / "EXPERIMENT-LEDGER.json"
EXPERIMENT_ID = "REV4B_SAGITTAL_BACK_SEAM_POST_S2"
TARGET_FACES = 35000


def _write(ledger):
    OUT.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", "utf-8")


def _start():
    ledger = json.loads(LEDGER.read_text("utf-8"))
    if any(row.get("id") == EXPERIMENT_ID for row in ledger["experiments"]):
        raise RuntimeError(f"experiment already recorded: {EXPERIMENT_ID}")
    ledger["directive"] = (
        "docs/handoffs/2026-10-16-c007-rev4b-loft-order-and-direction.md")
    ledger["experiments"].append({"id": EXPERIMENT_ID, "status": "RUNNING"})
    _write(ledger)
    return ledger, len(ledger["experiments"]) - 1


def _delivered_loft_faces(derived, source_face_zone):
    vertex_zone = np.asarray(source_face_zone, object)[
        np.asarray(derived["source_face_ids"], np.int64)]
    face_zone = vertex_zone[np.asarray(derived["faces"], np.int64)]
    return np.flatnonzero(
        (face_zone == C.AUTHORED_UNDER_GARMENT_LOFT).sum(axis=1) >= 2)


def main():
    ledger, row_index = _start()
    authority = source_authority.resolve("lord-z", repo_root=ROOT)
    contract = DC.load(repo_root=ROOT, authority=authority)
    parameters = SP.load(repo_root=ROOT, authority=authority)
    vertices, faces, colours = c5_torso.load_master(authority["glb_path"])
    vertices, faces, colours, registration = DC.register_and_weld_master(
        vertices, faces, colours, repo_root=ROOT, authority=authority,
        contract=contract)
    skin_vertex = DC.skin_mask(colours, contract)
    face_skin = skin_vertex[faces].sum(axis=1) >= 2
    garment_zone, garment_component = T._shorts_component(faces, face_skin)
    pocket = C.detect_hem_pocket(
        {"vertices": vertices, "faces": faces}, garment_zone)
    if not pocket["present"]:
        raise RuntimeError("source hem-pocket detector did not fire")

    z_min = float(SP.value(parameters, "cut_planes", "lower_shorts_z_m"))
    z_max = float(SP.value(parameters, "cut_planes", "upper_girdle_z_m"))
    x_max = abs(float(SP.value(
        parameters, "shoulder_planes", "left_x_m")))
    tail_center = np.asarray(SP.value(
        parameters, "ring_heights", "tail_root_center_m"), float)
    tail_radius = float(SP.value(
        parameters, "ring_heights", "tail_root_radius_m"))
    centres = vertices[faces].mean(axis=1)
    spatial = ((centres[:, 2] >= z_min) & (centres[:, 2] <= z_max) &
               (np.abs(centres[:, 0]) <= x_max))
    tail_drop = (spatial & (centres[:, 1] > 0.12) &
                 (np.abs(centres[:, 0]) < max(0.05, tail_radius * 1.4)) &
                 (centres[:, 2] < tail_center[2]))
    base_ids, cleanup = T._largest(
        np.flatnonzero(spatial & ~tail_drop), faces)
    local_v, local_f, local_ids = T._compact(vertices, faces, base_ids)

    z_hem = float(pocket["hem_z_m"])
    depth_m = float(pocket["depth_mm"]) / 1000.0
    cut = C.cut_hem_pocket(
        local_v, local_f, local_ids, z_hem=z_hem,
        skin_offset_m=0.0015, cloth_depth_m=depth_m)
    cloth_v = cut["cloth"]["vertices"]
    cloth_f = cut["cloth"]["faces"]
    cloth_loop = cut["cloth"]["hem_loop"]
    skin_loop = cut["skin"]["hem_loop"]
    skin_points = cut["skin"]["vertices"][np.asarray(skin_loop, np.int64)]
    cloth_points = cloth_v[np.asarray(cloth_loop, np.int64)]
    gap = C.contour_radial_gap(skin_points, cloth_points)
    t_mean = float(gap["signed_mean_mm"])
    remaining = [loop for loop in D.boundary_loops_tri(cloth_f)
                 if set(loop) != set(cloth_loop)]
    hip_loops = sorted(
        remaining,
        key=lambda loop: float(cloth_v[np.asarray(loop), 2].mean()))[:2]
    offset = C.offset_cloth_sheet(
        cloth_v, cloth_f, hem_loop=cloth_loop, hip_loops=hip_loops,
        t_mm=t_mean, iterations=0, feather_rings=3, radial_only=True)
    target_edge, edge_derivation = T._allocation_edge_length(local_v, local_f)
    assembled = C.assemble_pocket_surface(
        cut, offset["vertices"],
        loft_kwargs={"target_edge_length_m": target_edge,
                     "max_step_ratio": 1.10})

    pre_s2 = C.band_quality(
        assembled["vertices"], assembled["faces"],
        assembled["bridge_face_ids"])
    derived = C.derive_whole_surface(
        assembled["vertices"], assembled["faces"],
        target_faces=TARGET_FACES)
    delivered_loft = _delivered_loft_faces(derived, assembled["face_zone"])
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
    table = {
        "order": ["G4", "G2_POST_S2", "G3", "relief_smoothness",
                  "stretch", "tris", "correspondence"],
        "G4": {
            "status": "PASS" if not g4_problems else "FAIL",
            "measurements": {
                "connected_components": int(components),
                "same_direction_twice": int(faults["same_direction_twice"]),
                "non_manifold_edges": int(faults["non_manifold_edges"]),
                "boundary_loop_count": len(loops),
                "boundary_loop_vertex_counts": sorted(map(len, loops), reverse=True),
                "s2": derived["report"],
            },
            "problems": g4_problems,
        },
        "G2_POST_S2": {
            "status": "PASS" if not g2_problems else "FAIL",
            "measurements": post_s2,
            "problems": g2_problems,
        },
    }
    stopped = bool(g4_problems or g2_problems)
    for name in table["order"][2:]:
        table[name] = {
            "status": "NOT_RUN_AFTER_FROZEN_RED" if stopped else "NOT_IMPLEMENTED",
            "problems": [],
        }
    table["all_green"] = False
    table["c007_launch"] = "REFUSED_NOT_ALL_GREEN"
    blocker = ((g4_problems + g2_problems)[0] if stopped else
               "post-S2 local gates passed; S3/S5 proof integration remains")

    ledger.update({
        "source_sha256": authority["glb_sha256"],
        "source_task_id": authority["meshy_task_id"],
        "registration": registration,
        "parameters_sha256": parameters["sha256"],
        "garment_component": garment_component,
        "component_cleanup": cleanup,
        "allocation_edge_derivation": edge_derivation,
        "plan_table": table,
        "all_green_host_plan": False,
        "blocker": blocker,
        "blender_started": False,
        "c007": "NOT_STARTED",
    })
    ledger["experiments"][row_index] = {
        "id": EXPERIMENT_ID,
        "status": "REJECT_POST_S2_G4_G2" if stopped else "KEEP_POST_S2_LOCAL",
        "detector": pocket,
        "cuts": {
            "skin_cut_z_m": cut["skin_cut_z_m"],
            "cloth_cut_z_m": cut["cloth_cut_z_m"],
            "height_mm": cut["vertical_gap_mm"],
        },
        "uniform_offset": {
            "t_mean_mm": t_mean,
            "pre_offset_gap": gap,
            "report": offset["report"],
        },
        "loft": assembled["report"],
        "pre_s2_g2_diagnostic": pre_s2,
        "s2": derived["report"],
        "post_s2_loft_face_count": int(len(delivered_loft)),
        "post_s2_g2": post_s2,
    }
    _write(ledger)
    print(json.dumps(ledger, indent=2))
    return 1 if stopped else 2


if __name__ == "__main__":
    raise SystemExit(main())
