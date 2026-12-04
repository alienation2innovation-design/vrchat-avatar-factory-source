"""Run c007 rev 4's detector-bound tall-loft host experiment.

The command writes its RUNNING ledger row before geometry work and stops at
the first red frozen gate.  It never launches Blender.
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


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev4"
LEDGER = OUT / "EXPERIMENT-LEDGER.json"
EXPERIMENT_ID = "TALL_LOFT_2_PRODUCTION_EDGE_RADIAL"
FROZEN_TORSO_TRIANGLE_CEILING = 35000


def _write(row):
    OUT.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(row, indent=2) + "\n", "utf-8")


def _open_ledger():
    if LEDGER.exists():
        ledger = json.loads(LEDGER.read_text("utf-8"))
    else:
        ledger = {
            "schema": "af-c007-tall-loft-ledger/1",
            "directive": "docs/handoffs/2026-10-16-codex-resume-work-order.md#1",
            "experiments": [], "blender_started": False,
            "c007": "NOT_STARTED",
        }
    if any(row.get("id") == EXPERIMENT_ID for row in ledger["experiments"]):
        raise RuntimeError(f"experiment already recorded: {EXPERIMENT_ID}")
    ledger["experiments"].append({"id": EXPERIMENT_ID, "status": "RUNNING"})
    _write(ledger)
    return ledger, len(ledger["experiments"]) - 1


def _allocation_edge_length(vertices, faces):
    tri = np.asarray(vertices, float)[np.asarray(faces, np.int64)]
    area = float((np.linalg.norm(np.cross(
        tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * .5).sum())
    edge = float(np.sqrt(4.0 * area /
                         (np.sqrt(3.0) * FROZEN_TORSO_TRIANGLE_CEILING)))
    return edge, {"source_surface_area_m2": area,
                  "frozen_triangle_ceiling": FROZEN_TORSO_TRIANGLE_CEILING,
                  "equilateral_target_edge_mm": edge * 1000.0}


def _largest(face_ids, faces):
    ids = np.asarray(face_ids, np.int64)
    count, labels = D.components(np.asarray(faces, np.int64)[ids])
    sizes = np.bincount(labels, minlength=count)
    keep = int(np.argmax(sizes))
    return ids[labels == keep], {
        "components_before": int(count),
        "component_face_counts": sorted(map(int, sizes), reverse=True),
        "faces_removed": int(len(ids) - sizes[keep]),
    }


def _compact(vertices, faces, face_ids):
    ids = np.asarray(face_ids, np.int64)
    used = np.unique(faces[ids].ravel())
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return vertices[used], remap[faces[ids]], ids


def _shorts_component(faces, face_skin):
    ids = np.flatnonzero(~np.asarray(face_skin, bool))
    count, labels = D.components(np.asarray(faces, np.int64)[ids])
    sizes = np.bincount(labels, minlength=count)
    keep = int(np.argmax(sizes))
    mask = np.zeros(len(faces), bool)
    mask[ids[labels == keep]] = True
    return mask, {"component_count": int(count),
                  "selected_faces": int(sizes[keep])}


def main():
    ledger, experiment_index = _open_ledger()

    authority = source_authority.resolve("lord-z", repo_root=ROOT)
    contract = DC.load(repo_root=ROOT, authority=authority)
    parameters = SP.load(repo_root=ROOT, authority=authority)
    vertices, faces, colours = c5_torso.load_master(authority["glb_path"])
    vertices, faces, colours, registration = DC.register_and_weld_master(
        vertices, faces, colours, repo_root=ROOT, authority=authority,
        contract=contract)
    skin_vertex = DC.skin_mask(colours, contract)
    face_skin = skin_vertex[faces].sum(axis=1) >= 2
    garment_zone, garment_component = _shorts_component(faces, face_skin)
    pocket_measure = C.detect_hem_pocket(
        {"vertices": vertices, "faces": faces}, garment_zone)
    if not pocket_measure["present"]:
        ledger["experiments"][experiment_index] = {
            "id": EXPERIMENT_ID, "status": "REJECT_NO_HEM_POCKET",
            "detector": pocket_measure}
        ledger["blocker"] = "The source hem-pocket detector did not fire."
        _write(ledger); print(json.dumps(ledger, indent=2)); return 1

    z_min = float(SP.value(parameters, "cut_planes", "lower_shorts_z_m"))
    z_max = float(SP.value(parameters, "cut_planes", "upper_girdle_z_m"))
    x_max = abs(float(SP.value(parameters, "shoulder_planes", "left_x_m")))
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
    base_ids, cleanup = _largest(np.flatnonzero(spatial & ~tail_drop), faces)
    local_v, local_f, local_ids = _compact(vertices, faces, base_ids)

    z_hem = float(pocket_measure["hem_z_m"])
    depth_m = float(pocket_measure["depth_mm"]) / 1000.0
    cut = C.cut_hem_pocket(
        local_v, local_f, local_ids, z_hem=z_hem,
        skin_offset_m=0.0015, cloth_depth_m=depth_m)
    cloth_v, cloth_f = cut["cloth"]["vertices"], cut["cloth"]["faces"]
    cloth_loop = cut["cloth"]["hem_loop"]
    skin_loop = cut["skin"]["hem_loop"]
    skin_points = cut["skin"]["vertices"][np.asarray(skin_loop, np.int64)]
    cloth_points = cloth_v[np.asarray(cloth_loop, np.int64)]
    gap = C.contour_radial_gap(skin_points, cloth_points)
    t_mean = float(gap["signed_mean_mm"])
    remaining = [loop for loop in D.boundary_loops_tri(cloth_f)
                 if set(loop) != set(cloth_loop)]
    hip_loops = sorted(remaining,
        key=lambda loop: float(cloth_v[np.asarray(loop), 2].mean()))[:2]
    offset = C.offset_cloth_sheet(
        cloth_v, cloth_f, hem_loop=cloth_loop, hip_loops=hip_loops,
        t_mm=t_mean, iterations=0, feather_rings=3, radial_only=True)
    target_edge, edge_derivation = _allocation_edge_length(local_v, local_f)
    assembled = C.assemble_pocket_surface(
        cut, offset["vertices"],
        loft_kwargs={"target_edge_length_m": target_edge,
                     "max_step_ratio": 1.10})
    loft_band = C.band_quality(
        assembled["vertices"], assembled["faces"],
        assembled["bridge_face_ids"])
    g4 = []
    if assembled["report"]["connected_components"] != 1:
        g4.append("assembled surface is not one connected component")
    if assembled["report"]["same_direction_twice"]:
        g4.append("assembled surface has same-direction edges")
    if assembled["report"]["non_manifold_edges"]:
        g4.append("assembled surface has non-manifold edges")
    g2 = C.source_band_row_problems("authored-under-garment-loft", loft_band)
    table = {
        "order": ["G4", "G2", "G3", "relief_smoothness", "stretch",
                  "tris", "correspondence"],
        "G4": {"status": "PASS" if not g4 else "FAIL",
               "measurements": assembled["report"], "problems": g4},
        "G2": {"status": "PASS" if not g2 else "FAIL",
               "measurements": loft_band, "problems": g2},
    }
    stopped = bool(g4 or g2)
    for name in table["order"][2:]:
        table[name] = {"status": ("NOT_RUN_AFTER_G2" if stopped
                                   else "NOT_IMPLEMENTED"), "problems": []}
    table["all_green"] = False
    table["c007_launch"] = "REFUSED_NOT_ALL_GREEN"
    blocker = (g4 + g2)[0] if stopped else (
        "The tall loft passed its local construction gates, but the remaining "
        "S2/S3/S5 host-plan integration is not yet implemented.")
    ledger.update({
        "source_sha256": authority["glb_sha256"],
        "source_task_id": authority["meshy_task_id"],
        "registration": registration,
        "parameters_sha256": parameters["sha256"],
        "garment_component": garment_component,
        "component_cleanup": cleanup,
        "allocation_edge_derivation": edge_derivation,
    })
    ledger["experiments"][experiment_index] = {
            "id": EXPERIMENT_ID,
            "status": "REJECT_G4_G2" if stopped else "KEEP_LOCAL_GATES",
            "detector": pocket_measure,
            "cuts": {"skin_cut_z_m": cut["skin_cut_z_m"],
                     "cloth_cut_z_m": cut["cloth_cut_z_m"],
                     "height_mm": cut["vertical_gap_mm"]},
            "uniform_offset": {"t_mean_mm": t_mean,
                               "pre_offset_gap": gap,
                               "report": offset["report"]},
            "loft": assembled["report"], "loft_quality": loft_band,
        }
    ledger.update({
        "plan_table": table, "all_green_host_plan": False,
        "blocker": blocker,
    })
    _write(ledger)
    (OUT / "EXPERIMENT-LEDGER.md").write_text(
        "# c007 rev 4 tall-loft ledger\n\n"
        f"- Detector: `{pocket_measure}`\n"
        f"- Uniform t_mean: `{t_mean:.6f} mm`\n"
        f"- Loft: `{assembled['report']}`\n"
        f"- G2: `{loft_band}`\n"
        f"- Blocker: {blocker}\n", "utf-8")
    print(json.dumps(ledger, indent=2))
    return 1 if stopped else 2


if __name__ == "__main__":
    raise SystemExit(main())
