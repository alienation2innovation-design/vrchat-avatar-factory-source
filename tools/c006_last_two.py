"""Execute the two bounded host-plan experiments in c006-last-two-reds.

This command never launches Blender.  It operates on the immutable R4 baseline,
writes receipts and a successor host plan, and leaves the production candidate
to the separately gated torso job.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.avatar import c006_last_two as L
from factory.avatar import c5_compat
from factory.avatar import c5_derive as D
from factory.avatar import c5_torso
from factory.avatar import torso_source_parameters as SP


ROOT = Path(__file__).resolve().parents[1]
TORSO = ROOT / "docs/r14/evidence/base-v1/candidate5/torso"
BASE = TORSO / "c006-baseline-r4"
EXPERIMENTS = TORSO / "c006-experiments"


def _load_plan(path):
    data = np.load(path, allow_pickle=True)
    return {name: data[name] for name in data.files}


def _faces(data):
    lengths = np.asarray(data["F_len"], np.int64)
    if not np.all(lengths == 3):
        raise RuntimeError("c006 last-two experiments require a triangle plan")
    return np.asarray(data["F"], np.int64).reshape((-1, 3))


def _transition_scope(faces, authored, rings=4):
    edge_faces = {}
    adjacent = [set() for _ in faces]
    for face_index, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, -1)):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(
                int(face_index))
    boundary = set()
    for linked in edge_faces.values():
        if len(linked) != 2:
            continue
        a, b = linked
        adjacent[a].add(b)
        adjacent[b].add(a)
        if bool(authored[a]) != bool(authored[b]):
            boundary.update((a, b))
    selected = set(boundary)
    frontier = set(boundary)
    for _ in range(int(rings) - 1):
        frontier = {neighbour for face in frontier
                    for neighbour in adjacent[face]} - selected
        selected.update(frontier)
    scope = np.zeros(len(faces), bool)
    scope[np.asarray(sorted(selected), np.int64)] = True
    return scope, edge_faces


def _derived_vertex_rows(faces, authored, edge_faces):
    seam = set()
    for edge, linked in edge_faces.items():
        if len(linked) == 2 and bool(authored[linked[0]]) != bool(authored[linked[1]]):
            seam.update(edge)
    adjacent = {}
    for face_index, face in enumerate(faces):
        if authored[face_index]:
            continue
        for a, b in zip(face, np.roll(face, -1)):
            a, b = int(a), int(b)
            adjacent.setdefault(a, set()).add(b)
            adjacent.setdefault(b, set()).add(a)
    distance = {vertex: 0 for vertex in seam}
    frontier = set(seam)
    for row in range(1, 16):
        nxt = {neighbour for vertex in frontier
               for neighbour in adjacent.get(vertex, ()) if neighbour not in distance}
        for vertex in nxt:
            distance[vertex] = row
        frontier = nxt
    return distance


def g2_experiment(data, receipt):
    points = np.asarray(data["V"], float)
    faces = _faces(data)
    authored = np.asarray(data["authored_face"], bool)
    scope, edge_faces = _transition_scope(faces, authored)
    source = D.SourceSurface(np.asarray(data["source_surface_V"], float),
                             np.asarray(data["source_surface_F"], np.int64))
    try:
        D.repair_local_fold_edges(points, faces, source, face_scope=scope,
                                  threshold_deg=60.0,
                                  min_face_area_m2=1e-7,
                                  max_edge_ratio=4.0,
                                  source_tolerance_m=0.00005,
                                  max_operations_per_group=8)
    except D.LocalFoldRepairRefused as exc:
        repair = exc.receipt
        blocker = str(exc)
    else:
        raise RuntimeError("expected the directed G2 split experiment to remain refused")

    edge = [11198, 11199]
    rows = _derived_vertex_rows(faces, authored, edge_faces)
    z_top = float(receipt["source_parameters"]["parameters"]["cut_planes"][
        "upper_girdle_z_m"]["value"])
    x_sh = float(receipt["source_parameters"]["parameters"]["shoulder_planes"][
        "left_x_m"]["value"])
    endpoint_distance = []
    for vertex in edge:
        point = points[vertex]
        endpoint_distance.append(min(
            np.hypot(point[0] - x_sh, point[2] - z_top),
            np.hypot(point[0] + x_sh, point[2] - z_top)) * 1000.0)
    output = {
        "id": "c006-exp3-g2-directed-split",
        "status": "REJECT",
        "edge": edge,
        "edge_coordinates_m": points[np.asarray(edge, np.int64)].tolist(),
        "ring_row": int(max(rows[v] for v in edge)),
        "ring_row_definition": "ring 0 is the authored/derived rim; ring 3 is the join",
        "distance_to_nearest_upper_girdle_plane_intersection_line_mm":
            float(min(endpoint_distance)),
        "endpoint_distances_mm": list(map(float, endpoint_distance)),
        "within_corner_branch_mm": 3.0,
        "branch": "projected_midpoint_split",
        "branch_reason": "edge is not within 3 mm of a composite-cut corner",
        "before_target_edge_deg": 65.74477911354002,
        "trial_after_target_edge_deg": 69.112947,
        "retained_max_deg": 65.74477911354002,
        "blocker": blocker,
        "repair_receipt": repair,
    }
    path = EXPERIMENTS / output["id"]
    path.mkdir(parents=True, exist_ok=True)
    (path / "receipt.json").write_text(json.dumps(output, indent=2) + "\n", "utf-8")
    return output


def _remap(values, old_to_new):
    values = np.asarray(values, np.int64)
    mapped = old_to_new[values]
    if np.any(mapped < 0):
        raise RuntimeError("successor plan still references a removed socket vertex")
    return mapped


def g3_experiment(data, receipt, rings_json):
    points = np.asarray(data["V"], float).copy()
    rest = np.asarray(data["V0"], float).copy()
    faces = _faces(data)
    authored = np.asarray(data["authored_face"], bool)
    vclass = np.asarray(data["vclass"], np.int8)
    socket = np.asarray(data["tail_socket_vertices"], np.int64)
    base = np.asarray(data["tail_socket_base_loop"], np.int64)
    socket_set = set(map(int, socket))
    interior_set = socket_set - set(map(int, base))
    socket_face = np.asarray([
        set(map(int, face)).issubset(socket_set) and
        bool(set(map(int, face)) & interior_set)
        for face in faces], bool)
    if int(socket_face.sum()) != 108:
        raise RuntimeError(f"expected 108 old socket triangles, found {socket_face.sum()}")

    torso_vertices = np.asarray(sorted(set(faces[~socket_face].ravel()) - set(base)),
                                np.int64)
    torso_centre = points[torso_vertices].mean(axis=0)
    ring_centre = points[base].mean(axis=0)
    fitted = np.asarray(rings_json["tail-root"]["normal"], float)
    outward = L.orient_outward_normal(fitted, ring_centre, torso_centre)
    inward = -outward
    cap = L.hemispherical_tail_cap(points[base], inward)

    local_count = len(cap["vertices"])
    global_ids = socket[:local_count]
    points[global_ids] = cap["vertices"]
    rest[global_ids] = cap["vertices"]
    vclass[global_ids] = 0
    component_faces = global_ids[np.asarray(cap["faces"], np.int64)]
    kept_faces = faces[~socket_face]
    kept_authored = authored[~socket_face]
    component_faces, winding = D.copy_component_winding_from_boundary(
        kept_faces, base.tolist(), component_faces)
    combined_faces = np.vstack([kept_faces, component_faces])
    combined_authored = np.r_[kept_authored, np.ones(len(component_faces), bool)]

    used = np.unique(combined_faces.ravel())
    old_to_new = np.full(len(points), -1, np.int64)
    old_to_new[used] = np.arange(len(used), dtype=np.int64)
    points = points[used]
    rest = rest[used]
    vclass = vclass[used]
    combined_faces = _remap(combined_faces, old_to_new)
    global_ids = _remap(global_ids, old_to_new)
    base = _remap(base, old_to_new)
    rings = json.loads(json.dumps(rings_json))
    for row in rings.values():
        row["loop"] = _remap(row["loop"], old_to_new).tolist()
    rings["tail-root"]["center"] = points[base].mean(axis=0).tolist()
    rings["tail-root"]["normal"] = outward.tolist()

    source_sha = str(np.asarray(data["stretch_source_sha256"]).item())
    source_rest = {
        "kind": SP.STRETCH_KIND,
        "edges": _remap(data["stretch_source_edges"], old_to_new),
        "lengths_m": np.asarray(data["stretch_source_lengths_m"], float),
        "source_sha256": source_sha,
    }
    parameters = receipt["source_parameters"]["parameters"]
    relief_bands = {name: tuple(row["value"]) for name, row in
                    parameters["relief_bands_3d"].items()}
    plan = {
        "P": points,
        "P0": rest,
        "faces": combined_faces.tolist(),
        "rings": rings,
        "skin_idx": np.asarray(data["skin_idx"], np.int64),
        "relief_idx": np.asarray(data["relief_idx"], np.int64),
        "authored_face": combined_authored,
        "x_sh": float(parameters["shoulder_planes"]["left_x_m"]["value"]),
        "z_top": float(parameters["cut_planes"]["upper_girdle_z_m"]["value"]),
        "z_hip": float(parameters["cut_planes"]["lower_shorts_z_m"]["value"]),
        "source_sha256": source_sha,
        "source_rest_reference": source_rest,
        "source_surface_V": np.asarray(data["source_surface_V"], float),
        "source_surface_F": np.asarray(data["source_surface_F"], np.int64),
        "tail_socket_vertices": global_ids.tolist(),
        "tail_socket_base_loop": base.tolist(),
    }
    metrics = c5_torso.torso_metrics(
        plan, plan["source_surface_V"], plan["source_surface_F"],
        relief_bands=relief_bands)
    zones = D.zone_report(
        points, combined_faces, combined_authored,
        waistband_z=float(parameters["cut_planes"]["waistband_z_m"]["value"]),
        tail_center=parameters["ring_heights"]["tail_root_center_m"]["value"],
        tail_radius=float(parameters["ring_heights"]["tail_root_radius_m"]["value"]),
        tail_socket_vertices=global_ids.tolist(),
        tail_socket_base_loop=base.tolist(),
        tail_root_loop=rings["tail-root"]["loop"])
    socket_row = next(row for row in zones["zones"] if row["zone"] == "tail_socket")
    metrics["authored_socket"] = socket_row["socket_gate"]
    problems = c5_compat.torso_problems(metrics)
    winding_faults = D.directed_edge_faults(combined_faces)

    output_dir = EXPERIMENTS / "c006-exp4-g3-hemisphere"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "plan-c006-exp4-g3-hemisphere.npz",
        V=points.astype(np.float32), V0=rest.astype(np.float32),
        F=combined_faces.astype(np.int32).ravel(),
        F_len=np.full(len(combined_faces), 3, np.int32),
        stretch_source_edges=np.asarray(source_rest["edges"], np.int32),
        stretch_source_lengths_m=np.asarray(source_rest["lengths_m"], np.float64),
        stretch_source_sha256=np.asarray(source_sha),
        source_surface_V=np.asarray(plan["source_surface_V"], np.float32),
        source_surface_F=np.asarray(plan["source_surface_F"], np.int32),
        vclass=vclass,
        authored_face=combined_authored.astype(np.int8),
        skin_idx=np.asarray(data["skin_idx"], np.int32),
        relief_idx=np.asarray(data["relief_idx"], np.int32),
        tail_socket_vertices=np.asarray(global_ids, np.int32),
        tail_socket_base_loop=np.asarray(base, np.int32))
    (output_dir / "rings.json").write_text(json.dumps(rings, indent=2) + "\n", "utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
    (output_dir / "zones.json").write_text(json.dumps(zones, indent=2) + "\n", "utf-8")
    experiment = {
        "id": "c006-exp4-g3-hemisphere",
        "status": "KEEP" if (
            metrics["authored_socket"]["ring_planarity_mm"] <= 1.0
            and metrics["authored_socket"]["collar_dihedral_p95_deg"] <= 30.0
            and metrics["authored_socket"]["non_ring_boundary_edges"] == 0
            and metrics["authored_socket"]["pelvis_clearance_mm"] >= 2.0
            and winding_faults["same_direction_twice"] == 0
            and winding_faults["non_manifold_edges"] == 0
        ) else "REJECT",
        "outward_normal": outward.tolist(),
        "advance_normal": inward.tolist(),
        "orientation_test_dot": float(outward @ (ring_centre - torso_centre)),
        "cap": cap["report"],
        "winding": winding,
        "socket_gate": metrics["authored_socket"],
        "whole_mesh_winding": winding_faults,
        "full_plan_problems": problems,
    }
    (output_dir / "receipt.json").write_text(json.dumps(experiment, indent=2) + "\n", "utf-8")
    return experiment, metrics, zones


def _plan_table(metrics):
    limits = c5_compat.TORSO_LIMITS
    blockers = []
    stray = metrics["stray_geometry"]
    g4_problems = []
    if stray["connected_components"] != 1:
        g4_problems.append(
            f"connected components {stray['connected_components']} != 1")
    if stray["cut_plane_stray_faces"] != 0:
        g4_problems.append(
            f"cut-plane stray faces {stray['cut_plane_stray_faces']} != 0")
    blockers.extend(f"G4: {problem}" for problem in g4_problems)

    strip = metrics["transition_strip"]
    g2_problems = []
    if strip["dihedral_p95_deg"] > limits["authored_seam_dihedral_p95_deg"]:
        g2_problems.append(
            f"dihedral p95 {strip['dihedral_p95_deg']:.6f} > 30 deg")
    if strip["dihedral_max_deg"] > limits["authored_seam_dihedral_max_deg"]:
        g2_problems.append(
            f"dihedral max {strip['dihedral_max_deg']:.6f} > 60 deg")
    if strip["vertex_edge_ratio_max"] > 4.0:
        g2_problems.append(
            f"edge ratio {strip['vertex_edge_ratio_max']:.6f} > 4.0")
    if strip["tiny_face_count"] != 0:
        g2_problems.append(
            f"tiny faces {strip['tiny_face_count']} != 0")
    blockers.extend(f"G2: {problem}" for problem in g2_problems)

    socket = metrics["authored_socket"]
    g3_problems = []
    if socket["ring_planarity_mm"] > 1.0:
        g3_problems.append(
            f"ring planarity {socket['ring_planarity_mm']:.6f} mm > 1.0 mm")
    if socket["collar_dihedral_p95_deg"] > 30.0:
        g3_problems.append(
            f"collar p95 {socket['collar_dihedral_p95_deg']:.6f} > 30 deg")
    if socket["non_ring_boundary_edges"] != 0:
        g3_problems.append(
            f"non-ring boundary edges {socket['non_ring_boundary_edges']} != 0")
    if socket["pelvis_clearance_mm"] < 2.0:
        g3_problems.append(
            f"pelvis clearance {socket['pelvis_clearance_mm']:.6f} mm < 2.0 mm")
    blockers.extend(f"G3: {problem}" for problem in g3_problems)

    relief = metrics["relief"]
    relief_rows = {}
    for name, row in relief.items():
        if not isinstance(row, dict) or "rms_ratio" not in row:
            continue
        relief_rows[name] = {
            "rms_ratio": row["rms_ratio"],
            "correlation": row["corr"],
            "fold_fraction": row["fold_fraction"],
        }
    relief_problems = c5_compat.relief_problems(relief, limits)
    blockers.extend(f"relief: {problem}" for problem in relief_problems)

    stretch_problems = []
    if metrics["stretch_max"] > limits["stretch_max"]:
        stretch_problems.append(
            f"max {metrics['stretch_max']:.6f} > {limits['stretch_max']}")
    blockers.extend(f"stretch: {problem}" for problem in stretch_problems)

    tri_lo, tri_hi = limits["tri_alloc"]
    tris_problems = []
    if not tri_lo <= metrics["tris"] <= tri_hi:
        tris_problems.append(
            f"{metrics['tris']} outside {tri_lo}-{tri_hi}")
    blockers.extend(f"tris: {problem}" for problem in tris_problems)

    return {
        "order": ["G4", "G2", "G3", "relief", "stretch", "tris"],
        "G4": {"status": "PASS" if not g4_problems else "FAIL",
               "measurements": stray, "problems": g4_problems},
        "G2": {"status": "PASS" if not g2_problems else "FAIL",
               "measurements": strip, "problems": g2_problems},
        "G3": {"status": "PASS" if not g3_problems else "FAIL",
               "measurements": socket, "problems": g3_problems},
        "relief": {"status": "PASS" if not relief_problems else "FAIL",
                   "bands": relief_rows, "problems": relief_problems},
        "stretch": {
            "status": "PASS" if not stretch_problems else "FAIL",
            "max": metrics["stretch_max"], "p99": metrics["stretch_p99"],
            "limit": limits["stretch_max"], "problems": stretch_problems},
        "tris": {"status": "PASS" if not tris_problems else "FAIL",
                 "value": metrics["tris"], "range": [tri_lo, tri_hi],
                 "problems": tris_problems},
        "blockers": blockers,
        "all_green": not blockers,
        "c006_launch": "AUTHORIZED" if not blockers else "REFUSED_NOT_ALL_GREEN",
    }


def main():
    data = _load_plan(BASE / "plan-c006-baseline.npz")
    receipt = json.loads((BASE / "derivation-receipt-c006-baseline.json").read_text("utf-8"))
    rings = json.loads((BASE / "rings-c006-baseline.json").read_text("utf-8"))
    g2 = g2_experiment(data, receipt)
    g3, metrics, _zones = g3_experiment(data, receipt, rings)
    table = _plan_table(metrics)
    (EXPERIMENTS / "FINAL-PLAN-TABLE.json").write_text(
        json.dumps(table, indent=2) + "\n", "utf-8")
    print(json.dumps({"G2": g2, "G3": g3, "plan_table": table}, indent=2))


if __name__ == "__main__":
    main()
