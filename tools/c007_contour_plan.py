"""Execute c007 rev 3's contour-following hem-offset host experiments.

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
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev3"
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

    # C1-C4: shared-s contour offset and its mandatory early acceptance.
    skin_loop_points = pocket["skin"]["vertices"][
        np.asarray(pocket["skin"]["hem_loop"], np.int64)]
    cloth_loop_before = cloth_v[np.asarray(cloth_hem, np.int64)]
    offset = C.contour_following_offset(
        cloth_v, cloth_f, hem_loop=cloth_hem,
        skin_loop_points=skin_loop_points, feather_height_m=0.040)
    cloth_loop_after = offset["vertices"][
        np.asarray(cloth_hem, np.int64)]
    gap_before = C.contour_radial_gap(
        skin_loop_points, cloth_loop_before)
    gap_after = C.contour_radial_gap(
        skin_loop_points, cloth_loop_after)
    s_offset = C.contour_s_offset(
        skin_loop_points, cloth_loop_after)
    c1_c4 = {
        "status": ("PASS" if gap_after["absolute_mean_mm"] < 0.3
                   else "FAIL_POST_OFFSET_RADIAL_GAP"),
        "parameterization": {
            "coordinate": "normalized arc length from back midline",
            "axis_xy": [0.0, 0.0],
        },
        "t_of_s_stats_mm": offset["report"]["t_of_s_stats_mm"],
        "t_of_s": offset["report"]["t_of_s"],
        "feather_height_mm": offset["report"]["feather_height_mm"],
        "skin_displacement_mm": offset["report"]["skin_displacement_mm"],
        "gap_before": gap_before,
        "gap_after": gap_after,
        "s_offset": s_offset,
        "acceptance_absolute_mean_mm_lt": 0.3,
    }
    experiments = [
        {"id": "C1_C4_CONTOUR_OFFSET", **c1_c4},
    ]
    passed = c1_c4["status"] == "PASS"
    blocker = (
        None if passed else
        "C1-C4 contour alignment failed: the post-offset mean absolute "
        f"radial gap is {gap_after['absolute_mean_mm']:.6f} mm, not below "
        "the frozen 0.3 mm acceptance; C5, P6, Blender and c007 remain blocked.")
    proof_order = {
        "order": ["C1-C4", "C5", "P6", "G4", "G2", "G3",
                  "relief_smoothness", "stretch", "tris",
                  "correspondence"],
        "C1-C4": c1_c4["status"],
        "C5": "READY" if passed else "NOT_RUN_AFTER_C4",
        "P6": "PENDING" if passed else "NOT_RUN_AFTER_C4",
        "G4": "PENDING" if passed else "NOT_RUN_AFTER_C4",
        "G2": "PENDING" if passed else "NOT_RUN_AFTER_C4",
        "G3": "PENDING" if passed else "NOT_RUN_AFTER_C4",
        "relief_smoothness": "PENDING" if passed else "NOT_RUN_AFTER_C4",
        "stretch": "PENDING" if passed else "NOT_RUN_AFTER_C4",
        "tris": "PENDING" if passed else "NOT_RUN_AFTER_C4",
        "correspondence": "PENDING" if passed else "NOT_RUN_AFTER_C4",
        "all_green": False,
        "c007_launch": "REFUSED_NOT_ALL_GREEN",
    }
    receipt = {
        "schema": "af-c007-contour-offset-ledger/1",
        "directive":
            "docs/handoffs/2026-10-16-c007-rev3-contour-offset.md",
        "source_sha256": authority["glb_sha256"],
        "source_task_id": authority["meshy_task_id"],
        "registration": registration,
        "parameters_sha256": parameters["sha256"],
        "component_cleanup": component_cleanup,
        "carried_forward": {
            "P1": p1,
            "P2_P3": {
                "skin_loop_vertices":
                    pocket["skin"]["hem_loop_vertex_count"],
                "cloth_loop_vertices":
                    pocket["cloth"]["hem_loop_vertex_count"],
                "vertical_gap_mm": pocket["vertical_gap_mm"],
                "pocket_removed_face_ids_sha256":
                    pocket["pocket_removed_face_ids_sha256"],
            },
        },
        "experiments": experiments,
        "strip_metrics": {"status": (
            "READY" if passed else "NOT_RUN_AFTER_C4")},
        "proof_order": proof_order,
        "all_green_host_plan": False,
        "c007": "NOT_STARTED",
        "blender_started": False,
        "blocker": blocker,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "EXPERIMENT-LEDGER.json").write_text(
        json.dumps(receipt, indent=2) + "\n", "utf-8")
    lines = [
        "# c007 rev 3 contour-offset experiment ledger", "",
        f"Source: `{authority['glb_sha256']}` "
        f"(task `{authority['meshy_task_id']}`)", "",
        "| Experiment | Result |", "|---|---|",
        f"| C1_C4_CONTOUR_OFFSET | {c1_c4['status']} |", "",
        "## C1-C4 measurements", "",
        (f"- t(s) min / mean / max: "
         f"{c1_c4['t_of_s_stats_mm']['min']:.6f} / "
         f"{c1_c4['t_of_s_stats_mm']['mean']:.6f} / "
         f"{c1_c4['t_of_s_stats_mm']['max']:.6f} mm."),
        (f"- Pre-offset radial gap: "
         f"{gap_before['absolute_mean_mm']:.6f} mm mean absolute."),
        (f"- Post-offset radial gap: "
         f"{gap_after['absolute_mean_mm']:.6f} mm mean absolute "
         "(must be < 0.3 mm)."),
        (f"- Best diagnostic s-offset: {s_offset['s_offset']:.6f} "
         f"({s_offset['s_offset_degrees']:.3f} degrees); residual "
         f"{s_offset['best_absolute_mean_mm']:.6f} mm mean absolute."),
        f"- Feather height: {offset['report']['feather_height_mm']:.3f} mm.",
        f"- Exposed-skin movement: {offset['report']['skin_displacement_mm']:.3f} mm.",
    ]
    if blocker:
        lines += ["", "## Stop blocker", "", blocker, "",
                  "No C5 bridge, P6 plan, Blender process or c007 candidate "
                  "was started."]
    lines += ["", "## Plan table", "", "| Stage | Status |", "|---|---|"]
    lines.extend(
        f"| {name} | {proof_order[name]} |"
        for name in proof_order["order"])
    (OUT / "EXPERIMENT-LEDGER.md").write_text(
        "\n".join(lines) + "\n", "utf-8")
    print(json.dumps(receipt, indent=2))
    if passed:
        raise RuntimeError("C4 passed; C5 must be implemented before continuing")


if __name__ == "__main__":
    main()
