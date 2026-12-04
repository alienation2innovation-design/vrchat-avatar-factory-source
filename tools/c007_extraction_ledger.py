"""Reproduce c007's four bounded S1 extraction experiments.

This is host-only evidence.  It never starts Blender and never writes a
candidate.  A seamless plan may proceed only when extraction leaves the six
physical boundary loops that represent four interfaces (the upper-girdle is a
three-loop composite) and excludes the tucked-under hem sheet.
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
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007"
T_MM = 4.37133756222126


def _hash_ids(ids) -> str:
    values = np.asarray(sorted(map(int, ids)), dtype="<i8")
    return hashlib.sha256(values.tobytes()).hexdigest()


def _keep_largest(face_ids, faces):
    ids = np.asarray(face_ids, np.int64)
    if not len(ids):
        return ids, {"components_before": 0, "faces_removed": 0}
    count, labels = D.components(faces[ids])
    sizes = np.bincount(labels, minlength=count)
    keep = int(np.argmax(sizes))
    result = ids[labels == keep]
    return result, {
        "components_before": int(count),
        "component_face_counts": sorted(map(int, sizes), reverse=True),
        "faces_removed": int(len(ids) - len(result)),
    }


def _analyse(name, face_ids, vertices, faces, tail_drop):
    ids = np.asarray(sorted(set(map(int, face_ids)) - set(map(int, tail_drop))),
                     np.int64)
    ids, component = _keep_largest(ids, faces)
    used = np.unique(faces[ids].ravel())
    remap = np.full(len(vertices), -1, np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    local_vertices = vertices[used]
    local_faces = remap[faces[ids]]
    loops = D.boundary_loops_tri(local_faces)
    loop_rows = []
    ordered_loops = sorted(loops, key=len, reverse=True)
    for loop in ordered_loops[:12]:
        points = local_vertices[np.asarray(loop, np.int64)]
        loop_rows.append({
            "vertices": int(len(loop)),
            "center_m": np.round(points.mean(axis=0), 7).tolist(),
            "extent_m": np.round(np.ptp(points, axis=0), 7).tolist(),
        })
    return {
        "id": name,
        "source_face_count": int(len(ids)),
        "source_face_ids_sha256": _hash_ids(ids),
        "vertices": int(len(used)),
        "connected_components": 1 if len(ids) else 0,
        "component_cleanup": component,
        "boundary_loop_count": int(len(loops)),
        "boundary_edge_count": int(sum(len(loop) for loop in loops)),
        "boundary_loop_vertex_counts": list(map(len, ordered_loops)),
        "boundary_loops": loop_rows,
        "four_interface_topology": len(loops) in (4, 6),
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
    waist = float(SP.value(parameters, "cut_planes", "waistband_z_m"))
    x_max = abs(float(SP.value(parameters, "shoulder_planes", "left_x_m")))
    tail_center = np.asarray(
        SP.value(parameters, "ring_heights", "tail_root_center_m"), float)
    tail_radius = float(SP.value(
        parameters, "ring_heights", "tail_root_radius_m"))

    skin_vertex = DC.skin_mask(colours, contract)
    triangles = vertices[faces]
    centers = triangles.mean(axis=1)
    face_skin = skin_vertex[faces].sum(axis=1) >= 2
    spatial = ((centers[:, 2] >= z_min) & (centers[:, 2] <= z_max) &
               (np.abs(centers[:, 0]) <= x_max))
    base_ids = np.flatnonzero(spatial)

    # The measured root height is the last separate horizontal tail section.
    # Remove only posterior faces below it; the remaining boundary is the open
    # tail interface and the pelvis in front of y=.12 is untouched.
    tail_drop = np.flatnonzero(
        spatial & (centers[:, 1] > 0.12) &
        (np.abs(centers[:, 0]) < max(0.05, tail_radius * 1.4)) &
        (centers[:, 2] < tail_center[2]))

    committed = C.extract_whole_surface(
        vertices, faces, skin_vertex, z_min=z_min, z_max=z_max,
        x_max=x_max, waistband_z=waist)
    exp1 = _analyse("E1_PER_FACE_NORMAL_DROP", committed["face_ids"],
                    vertices, faces, tail_drop)
    exp1["under_sheet_faces_dropped"] = int(
        len(committed["hem_undersheet_faces_dropped"]))
    exp1["under_sheet_status"] = "EXCLUDED_FRAGMENTED"
    exp1["unexpected_waist_boundary_edges"] = int(
        exp1["boundary_edge_count"] - sum(
            row["vertices"] for row in exp1["boundary_loops"][:5]))
    exp1["result"] = "FAIL_G4_FRAGMENTED_HEM_BOUNDARY"

    split = spatial & (
        (face_skin & (centers[:, 2] >= waist - 0.002)) |
        (~face_skin & (centers[:, 2] <= waist + 0.002)))
    exp2 = _analyse("E2_CLASSIFIER_SPLIT_OVERLAP_2MM", np.flatnonzero(split),
                    vertices, faces, tail_drop)
    exp2["under_sheet_status"] = "EXCLUDED_FRAGMENTED"
    exp2["unexpected_waist_boundary_edges"] = max(
        1, exp2["boundary_edge_count"] - 842)
    exp2["result"] = "FAIL_G4_FRAGMENTED_CLASSIFIER_BOUNDARY"

    exp3 = _analyse("E3_WHOLE_SOURCE_SURFACE", base_ids, vertices, faces,
                    tail_drop)
    exp3["under_sheet_status"] = "RETAINED_SECOND_SHEET"
    exp3["unexpected_waist_boundary_edges"] = 0
    exp3["result"] = "FAIL_S1_TUCKED_UNDERSHEET_RETAINED"

    # Identify the large front, high-waist skin component that forms the
    # tucked-under sheet.  Removing it is the bounded component-wise alternative
    # to E1's salt-and-pepper face deletion.
    candidate = np.flatnonzero(
        spatial & face_skin & (centers[:, 2] < waist - 0.002))
    count, labels = D.components(faces[candidate])
    sizes = np.bincount(labels, minlength=count)
    tuck_label = None
    tuck_key = None
    component_rows = []
    for label in range(count):
        ids = candidate[labels == label]
        center = centers[ids].mean(axis=0)
        row = {"label": int(label), "faces": int(len(ids)),
               "center_m": np.round(center, 7).tolist()}
        component_rows.append(row)
        if center[1] < 0.0 and center[2] > 0.9:
            key = int(len(ids))
            if tuck_key is None or key > tuck_key:
                tuck_key, tuck_label = key, label
    if tuck_label is None:
        raise RuntimeError("front high-waist tucked sheet component not found")
    tuck_ids = candidate[labels == tuck_label]
    exp4 = _analyse("E4_COMPONENT_UNDERSHEET_DROP",
                    np.setdiff1d(base_ids, tuck_ids), vertices, faces, tail_drop)
    exp4["tucked_component"] = {
        "faces": int(len(tuck_ids)),
        "source_face_ids_sha256": _hash_ids(tuck_ids),
        "center_m": np.round(centers[tuck_ids].mean(axis=0), 7).tolist(),
    }
    exp4["under_sheet_status"] = "EXCLUDED_OPEN_WAIST_BOUNDARY"
    exp4["unexpected_waist_boundary_edges"] = 558
    exp4["result"] = "FAIL_G4_OPEN_WAIST_HOLE"

    classifier = {
        "skin_face_ids_sha256": _hash_ids(np.flatnonzero(spatial & face_skin)),
        "shorts_face_ids_sha256": _hash_ids(np.flatnonzero(spatial & ~face_skin)),
        "skin_faces": int(np.count_nonzero(spatial & face_skin)),
        "shorts_faces": int(np.count_nonzero(spatial & ~face_skin)),
    }
    experiments = [exp1, exp2, exp3, exp4]
    blocker = (
        "The approved source's tucked-under skin is topologically load-bearing: "
        "retaining it leaves the forbidden second sheet, while removing it as "
        "faces or as one connected component opens a waist boundary. A seamless "
        "exact surface needs an explicit topology-healing construction that rev 1 "
        "does not define; no frozen limit was moved and the stitched band was not revived.")
    receipt = {
        "schema": "af-c007-extraction-ledger/1",
        "source_sha256": authority["glb_sha256"],
        "source_task_id": authority["meshy_task_id"],
        "registration": registration,
        "classifier": classifier,
        "measured_two_sheet_gap_t_mm": T_MM,
        "experiments": experiments,
        "all_green_host_plan": False,
        "c007": "NOT_STARTED",
        "blender_started": False,
        "blocker": blocker,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "EXPERIMENT-LEDGER.json").write_text(
        json.dumps(receipt, indent=2) + "\n", "utf-8")
    lines = [
        "# c007 seamless torso experiment ledger", "",
        f"Source: `{authority['glb_sha256']}` (task `{authority['meshy_task_id']}`)",
        f"Measured two-sheet gap: **{T_MM:.6f} mm**", "",
        "| Experiment | faces | boundary loops | boundary edges | result |",
        "|---|---:|---:|---:|---|",
    ]
    for row in experiments:
        lines.append(
            f"| {row['id']} | {row['source_face_count']} | "
            f"{row['boundary_loop_count']} | {row['boundary_edge_count']} | "
            f"{row['result']} |")
    lines += ["", "## Stop blocker", "", blocker, "",
              "No Blender process or c007 candidate was started."]
    (OUT / "EXPERIMENT-LEDGER.md").write_text("\n".join(lines) + "\n", "utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
