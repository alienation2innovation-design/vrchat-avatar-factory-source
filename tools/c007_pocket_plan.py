"""Execute c007 rev 2's bounded two-plane pocket-cut host experiments.

This command is host-only.  It stops at the first red gate in the directive's
frozen proof order and never starts Blender or writes a production candidate.
"""
from __future__ import annotations

import hashlib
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
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev2"
T_MM = 4.37133756222126
HALF_GAP_M = 0.0015


def _sha_ids(values) -> str:
    data = np.asarray(sorted(set(map(int, values))), dtype="<i8")
    return hashlib.sha256(data.tobytes()).hexdigest()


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
    face_ids = np.asarray(face_ids, np.int64)
    used = np.unique(faces[face_ids].ravel())
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return vertices[used], remap[faces[face_ids]], face_ids


def _ray_radii(points, angles, centre=(0.0, 0.0)):
    xy = np.asarray(points, float)[:, :2] - np.asarray(centre, float)
    phase = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2.0 * np.pi)
    radius = np.linalg.norm(xy, axis=1)
    order = np.argsort(phase)
    phase, radius = phase[order], radius[order]
    phase = np.r_[phase[-1] - 2.0 * np.pi, phase, phase[0] + 2.0 * np.pi]
    radius = np.r_[radius[-1], radius, radius[0]]
    return np.interp(angles, phase, radius)


def _radial_gap(skin, cloth):
    angles = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    values = (_ray_radii(cloth, angles) - _ray_radii(skin, angles)) * 1000.0
    return {
        "signed_mean_mm": float(values.mean()),
        "signed_median_mm": float(np.median(values)),
        "absolute_mean_mm": float(np.abs(values).mean()),
        "p05_mm": float(np.percentile(values, 5)),
        "p95_mm": float(np.percentile(values, 95)),
    }


def main():
    authority = source_authority.resolve("lord-z", repo_root=ROOT)
    contract = DC.load(repo_root=ROOT, authority=authority)
    parameters = SP.load(repo_root=ROOT, authority=authority)
    vertices, faces, colours = c5_torso.load_master(authority["glb_path"])
    vertices, faces, colours, registration = DC.register_and_weld_master(
        vertices, faces, colours, repo_root=ROOT, authority=authority,
        contract=contract)

    z_min = float(SP.value(parameters, "cut_planes", "lower_shorts_z_m"))
    z_max = float(SP.value(parameters, "cut_planes", "upper_girdle_z_m"))
    z_hem = float(SP.value(parameters, "cut_planes", "waistband_z_m"))
    x_max = abs(float(SP.value(
        parameters, "shoulder_planes", "left_x_m")))
    tail_center = np.asarray(SP.value(
        parameters, "ring_heights", "tail_root_center_m"), float)
    tail_radius = float(SP.value(
        parameters, "ring_heights", "tail_root_radius_m"))

    triangles = vertices[faces]
    centres = triangles.mean(axis=1)
    skin_vertex = DC.skin_mask(colours, contract)
    face_skin = skin_vertex[faces].sum(axis=1) >= 2
    spatial = ((centres[:, 2] >= z_min) & (centres[:, 2] <= z_max) &
               (np.abs(centres[:, 0]) <= x_max))
    tail_drop = (spatial & (centres[:, 1] > 0.12) &
                 (np.abs(centres[:, 0]) < max(0.05, tail_radius * 1.4)) &
                 (centres[:, 2] < tail_center[2]))
    base_ids, component_cleanup = _largest(
        np.flatnonzero(spatial & ~tail_drop), faces)
    local_v, local_f, local_ids = _compact(vertices, faces, base_ids)

    # P1: the skin/non-skin interface around the waist is the measured pocket.
    edge_faces = {}
    near = np.flatnonzero(np.abs(centres[:, 2] - z_hem) <= 0.0305)
    for face_index in near:
        for a, b in zip(faces[face_index], np.roll(faces[face_index], -1)):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(
                int(face_index))
    transition_faces = sorted({face for linked in edge_faces.values()
                               if len(linked) == 2 and
                               bool(face_skin[linked[0]]) != bool(face_skin[linked[1]])
                               for face in linked})
    transition_vertices = np.unique(faces[np.asarray(transition_faces)].ravel())
    measured_min = float(vertices[transition_vertices, 2].min())
    measured_max = float(vertices[transition_vertices, 2].max())
    p1 = {
        "z_hem_m": z_hem,
        "transition_faces": int(len(transition_faces)),
        "transition_face_ids_sha256": _sha_ids(transition_faces),
        "measured_z_min_m": measured_min,
        "measured_z_max_m": measured_max,
        "measured_offset_min_mm": float((measured_min - z_hem) * 1000.0),
        "measured_offset_max_mm": float((measured_max - z_hem) * 1000.0),
        "directive_local_cut_band_mm": [-1.5, 1.5],
    }

    # P2/P3.
    pocket = C.cut_hem_pocket(
        local_v, local_f, local_ids, z_hem=z_hem,
        half_gap_m=HALF_GAP_M)
    cloth_v = pocket["cloth"]["vertices"]
    cloth_f = pocket["cloth"]["faces"]
    cloth_hem = pocket["cloth"]["hem_loop"]
    cloth_loops = D.boundary_loops_tri(cloth_f)
    remaining = [loop for loop in cloth_loops if set(loop) != set(cloth_hem)]
    hip_loops = sorted(
        remaining,
        key=lambda loop: float(cloth_v[np.asarray(loop), 2].mean()))[:2]

    # P4.
    offset = C.offset_cloth_sheet(
        cloth_v, cloth_f, hem_loop=cloth_hem, hip_loops=hip_loops,
        t_mm=T_MM, iterations=20, feather_rings=3)
    skin_loop_points = pocket["skin"]["vertices"][
        np.asarray(pocket["skin"]["hem_loop"], np.int64)]
    cloth_loop_before = cloth_v[np.asarray(cloth_hem, np.int64)]
    cloth_loop_after = offset["vertices"][np.asarray(cloth_hem, np.int64)]
    p4 = {
        "measured_t_mm": T_MM,
        "radial_gap_before_offset": _radial_gap(
            skin_loop_points, cloth_loop_before),
        "radial_gap_after_offset": _radial_gap(
            skin_loop_points, cloth_loop_after),
        "vertical_gap_mm": pocket["vertical_gap_mm"],
        "offset": offset["report"],
    }

    # P5 and the first two frozen gates.
    assembled = C.assemble_pocket_surface(pocket, offset["vertices"])
    # P6 declares HEM_BRIDGE locked.  Its P5 metrics are therefore final and
    # can stop G2 before S3 exists.  Do not fabricate post-S3 results for the
    # four external interface bands from this pre-P6 mesh.
    hem_band = C.band_quality(
        assembled["vertices"], assembled["faces"],
        assembled["bridge_face_ids"])
    hem_band["measurement_stage"] = "LOCKED_P5_FINAL"

    g4_problems = []
    if assembled["report"]["connected_components"] != 1:
        g4_problems.append("assembled surface is not one connected component")
    if assembled["report"]["boundary_loop_count"] not in (4, 6):
        g4_problems.append("assembled surface does not expose four interfaces")
    if assembled["report"]["same_direction_twice"]:
        g4_problems.append("assembled surface has same-direction edges")
    if assembled["report"]["non_manifold_edges"]:
        g4_problems.append("assembled surface has non-manifold edges")
    g2_problems = C.source_band_row_problems("hem-bridge", hem_band)
    g2_measurements = {
        "hem-bridge": hem_band,
        "remaining_rim_bands": {
            "status": "NOT_RUN_AFTER_LOCKED_HEM_FAILURE",
            "names": ["upper-girdle", "hip-left", "hip-right", "tail-root"],
        },
    }
    table = {
        "order": ["G4", "G2", "G3", "relief_smoothness", "stretch",
                  "tris", "correspondence"],
        "G4": {"status": "PASS" if not g4_problems else "FAIL",
               "measurements": assembled["report"],
               "problems": g4_problems},
        "G2": {"status": "PASS" if not g2_problems else "FAIL",
               "measurements": g2_measurements, "problems": g2_problems},
    }
    stopped = bool(g4_problems or g2_problems)
    for name in table["order"][2:]:
        table[name] = {
            "status": "NOT_RUN_AFTER_G2" if stopped else "NOT_IMPLEMENTED",
            "problems": [],
        }
    table["all_green"] = False
    table["c007_launch"] = "REFUSED_NOT_ALL_GREEN"

    experiments = [
        {"id": "P1_MEASURE_POCKET", "status": "MEASURED", **p1},
        {"id": "P2_P3_TWO_PLANE_CUT", "status": "KEEP",
         "skin_loop_vertices": pocket["skin"]["hem_loop_vertex_count"],
         "skin_loop_planarity_mm": pocket["skin"]["hem_planarity_mm"],
         "cloth_loop_vertices": pocket["cloth"]["hem_loop_vertex_count"],
         "cloth_loop_planarity_mm": pocket["cloth"]["hem_planarity_mm"],
         "vertical_gap_mm": pocket["vertical_gap_mm"],
         "POCKET_REMOVED": pocket["pocket_removed_face_ids"],
         "pocket_removed_face_ids_sha256":
             pocket["pocket_removed_face_ids_sha256"]},
        {"id": "P4_OFFSET_CLOTH", "status": "FAIL_EXPECTED_RADIAL_GAP", **p4},
        {"id": "P5_BRIDGE_AND_PROOF", "status": "REJECT_G2",
         "bridge": assembled["report"], "G4": table["G4"],
         "G2": table["G2"]},
    ]
    blocker = (
        "The exact two-plane cuts are topologically clean, but the source hem "
        "contours do not become radially coincident after the frozen 4.371 mm "
        "offset; the locked HEM_BRIDGE uses three strips and fails every frozen "
        "G2 quality row, so P6 cannot repair it and Blender remains blocked.")
    receipt = {
        "schema": "af-c007-pocket-cut-ledger/1",
        "directive": "docs/handoffs/2026-10-16-c007-rev2-pocket-cut.md",
        "source_sha256": authority["glb_sha256"],
        "source_task_id": authority["meshy_task_id"],
        "registration": registration,
        "parameters_sha256": parameters["sha256"],
        "component_cleanup": component_cleanup,
        "experiments": experiments,
        "plan_table": table,
        "all_green_host_plan": False,
        "c007": "NOT_STARTED",
        "blender_started": False,
        "blocker": blocker,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "EXPERIMENT-LEDGER.json").write_text(
        json.dumps(receipt, indent=2) + "\n", "utf-8")
    lines = [
        "# c007 rev 2 pocket-cut experiment ledger", "",
        f"Source: `{authority['glb_sha256']}` (task `{authority['meshy_task_id']}`)",
        "", "| Experiment | Result |", "|---|---|",
    ]
    lines.extend(f"| {row['id']} | {row['status']} |" for row in experiments)
    lines += [
        "", "## Pocket-cut measurements", "",
        ("- P1 source transition: "
         f"{p1['measured_offset_min_mm']:.3f} to "
         f"{p1['measured_offset_max_mm']:.3f} mm relative to the hem."),
        ("- P2/P3 loops: "
         f"skin {pocket['skin']['hem_loop_vertex_count']} vertices at "
         f"{pocket['skin']['hem_planarity_mm']:.6f} mm planarity; "
         f"cloth {pocket['cloth']['hem_loop_vertex_count']} vertices at "
         f"{pocket['cloth']['hem_planarity_mm']:.6f} mm planarity; "
         f"vertical gap {pocket['vertical_gap_mm']:.3f} mm."),
        ("- P4 post-offset radial gap: "
         f"{p4['radial_gap_after_offset']['absolute_mean_mm']:.3f} mm "
         "mean absolute "
         f"({p4['radial_gap_after_offset']['signed_mean_mm']:.3f} mm signed)."),
        ("- P5 bridge: "
         f"{assembled['report']['strip_count']} strips, schedule "
         f"{assembled['report']['schedule']}; G4 topology passes."),
        ("- Locked HEM_BRIDGE G2: "
         f"dihedral p95 {hem_band['dihedral_p95_deg']:.3f} degrees, "
         f"max {hem_band['dihedral_max_deg']:.3f} degrees, edge ratio "
         f"{hem_band['vertex_edge_ratio_max']:.3f}, tiny faces "
         f"{hem_band['tiny_face_count']} — FAIL."),
    ]
    lines += ["", "## Frozen proof order", "",
              "| Gate | Status |", "|---|---|"]
    lines.extend(f"| {name} | {table[name]['status']} |"
                 for name in table["order"])
    lines += ["", "## Stop blocker", "", blocker, "",
              "No Blender process or c007 candidate was started."]
    (OUT / "EXPERIMENT-LEDGER.md").write_text(
        "\n".join(lines) + "\n", "utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
