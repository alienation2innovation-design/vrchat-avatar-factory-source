"""Run c006's outward dome followed by the bounded two-sheet experiment."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.avatar import c006_last_two as C
from factory.avatar import c006_two_sheets as T
from factory.avatar import c5_derive as D
from factory.avatar import c5_torso
from factory.avatar import torso_source_parameters as SP
from tools import c006_last_two as P


ROOT = Path(__file__).resolve().parents[1]
TORSO = ROOT / "docs/r14/evidence/base-v1/candidate5/torso"
BASE = TORSO / "c006-baseline-r4"
OUT = TORSO / "c006-experiments/c006-two-sheets"
TARGET_FACES = (33407, 33842)


def _band_reference_normals(vertices, faces, authored, source):
    scope, edge_faces = P._transition_scope(faces, authored)
    rows = P._derived_vertex_rows(faces, authored, edge_faces)
    band = sorted(vertex for vertex, row in rows.items() if row <= 2)
    band_set = set(band)
    adjacent = {vertex: set() for vertex in band}
    for face in faces[scope]:
        values = list(map(int, face))
        for vertex in values:
            if vertex in adjacent:
                adjacent[vertex].update(
                    other for other in values if other in band_set and other != vertex)
    reference = {}
    reference_face = {}
    for row in (2, 1, 0):
        vertices_at_row = [vertex for vertex in band if rows[vertex] == row]
        if row == 2:
            _points, _distance, face_ids = source.closest(vertices[vertices_at_row])
            for vertex, face_id in zip(vertices_at_row, face_ids):
                reference[vertex] = source.N[face_id]
                reference_face[vertex] = int(face_id)
            continue
        for vertex in vertices_at_row:
            candidates = [other for other in adjacent[vertex]
                          if rows.get(other) == row + 1 and other in reference]
            if not candidates:
                continue
            parent = min(candidates, key=lambda other: float(
                np.linalg.norm(vertices[other] - vertices[vertex])))
            reference[vertex] = reference[parent]
            reference_face[vertex] = reference_face[parent]
    selected = np.asarray([vertex for vertex in band if vertex in reference], np.int64)
    normals = np.asarray([reference[int(vertex)] for vertex in selected], float)
    return scope, rows, selected, normals, reference_face


def _outward_dome(data, receipt, rings_json, vertices_override=None):
    points = (np.asarray(data["V"], float).copy() if vertices_override is None
              else np.asarray(vertices_override, float).copy())
    rest = np.asarray(data["V0"], float).copy()
    faces = P._faces(data)
    authored = np.asarray(data["authored_face"], bool)
    vclass = np.asarray(data["vclass"], np.int8).copy()
    socket = np.asarray(data["tail_socket_vertices"], np.int64)
    base = np.asarray(data["tail_socket_base_loop"], np.int64)
    socket_set = set(map(int, socket))
    interior_set = socket_set - set(map(int, base))
    socket_face = np.asarray([
        set(map(int, face)).issubset(socket_set)
        and bool(set(map(int, face)) & interior_set)
        for face in faces], bool)
    if int(socket_face.sum()) != 108:
        raise RuntimeError(f"expected 108 old socket triangles, found {socket_face.sum()}")

    torso_vertices = np.asarray(sorted(set(faces[~socket_face].ravel()) - set(base)),
                                np.int64)
    torso_centre = points[torso_vertices].mean(axis=0)
    ring_centre = points[base].mean(axis=0)
    fitted = np.asarray(rings_json["tail-root"]["normal"], float)
    outward = C.orient_outward_normal(fitted, ring_centre, torso_centre)
    cap = C.hemispherical_tail_cap(points[base], outward)

    global_ids = socket[:len(cap["vertices"])]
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
    combined_faces = P._remap(combined_faces, old_to_new)
    global_ids = P._remap(global_ids, old_to_new)
    base = P._remap(base, old_to_new)
    rings = json.loads(json.dumps(rings_json))
    for row in rings.values():
        row["loop"] = P._remap(row["loop"], old_to_new).tolist()
    rings["tail-root"]["center"] = points[base].mean(axis=0).tolist()
    rings["tail-root"]["normal"] = outward.tolist()

    source_sha = str(np.asarray(data["stretch_source_sha256"]).item())
    source_rest = {
        "kind": SP.STRETCH_KIND,
        "edges": P._remap(data["stretch_source_edges"], old_to_new),
        "lengths_m": np.asarray(data["stretch_source_lengths_m"], float),
        "source_sha256": source_sha,
    }
    parameters = receipt["source_parameters"]["parameters"]
    relief_bands = {name: tuple(row["value"]) for name, row in
                    parameters["relief_bands_3d"].items()}
    # These arrays bind derived vertices to source-face indices; they are not
    # candidate vertex ids and therefore must not be remapped with the mesh.
    skin_idx = np.asarray(data["skin_idx"], np.int64)
    relief_idx = np.asarray(data["relief_idx"], np.int64)
    plan = {
        "P": points,
        "P0": rest,
        "faces": combined_faces.tolist(),
        "rings": rings,
        "skin_idx": skin_idx,
        "relief_idx": relief_idx,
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
    dome = {
        "id": "c006-exp6-g3-outward-dome",
        "advance_normal": outward.tolist(),
        "orientation_test_dot": float(outward @ (ring_centre - torso_centre)),
        "cap": cap["report"],
        "winding": winding,
        "socket_gate": metrics["authored_socket"],
        "whole_mesh_winding": D.directed_edge_faults(combined_faces),
    }
    packed = {
        "V": points.astype(np.float32), "V0": rest.astype(np.float32),
        "F": combined_faces.astype(np.int32).ravel(),
        "F_len": np.full(len(combined_faces), 3, np.int32),
        "stretch_source_edges": np.asarray(source_rest["edges"], np.int32),
        "stretch_source_lengths_m": np.asarray(source_rest["lengths_m"], np.float64),
        "stretch_source_sha256": np.asarray(source_sha),
        "source_surface_V": np.asarray(plan["source_surface_V"], np.float32),
        "source_surface_F": np.asarray(plan["source_surface_F"], np.int32),
        "vclass": vclass, "authored_face": combined_authored.astype(np.int8),
        "skin_idx": skin_idx.astype(np.int32), "relief_idx": relief_idx.astype(np.int32),
        "tail_socket_vertices": np.asarray(global_ids, np.int32),
        "tail_socket_base_loop": np.asarray(base, np.int32),
    }
    return packed, rings, metrics, zones, dome


def main():
    data = P._load_plan(BASE / "plan-c006-baseline.npz")
    receipt = json.loads((BASE / "derivation-receipt-c006-baseline.json").read_text("utf-8"))
    rings = json.loads((BASE / "rings-c006-baseline.json").read_text("utf-8"))
    vertices = np.asarray(data["V"], float)
    faces = P._faces(data)
    authored = np.asarray(data["authored_face"], bool)
    source = D.SourceSurface(np.asarray(data["source_surface_V"], float),
                             np.asarray(data["source_surface_F"], np.int64))

    # §2 is completed first and its measurements remain independent of T1/T2.
    _dome_plan, _dome_rings, _dome_metrics, _dome_zones, dome = _outward_dome(
        data, receipt, rings)

    scope, rows, band_vertices, rim_normals, reference_faces = (
        _band_reference_normals(vertices, faces, authored, source))
    normal_by_vertex = {int(vertex): normal for vertex, normal in
                        zip(band_vertices, rim_normals)}
    target_vertices = np.unique(faces[np.asarray(TARGET_FACES)].ravel())
    target_normals = np.asarray([normal_by_vertex[int(vertex)]
                                 for vertex in target_vertices], float)
    t1 = T.measure_faces(vertices, faces, TARGET_FACES, source,
                         rim_normals=target_normals)
    t1["reference_source_faces"] = {
        str(int(vertex)): int(reference_faces[int(vertex)])
        for vertex in target_vertices}

    take_t2 = (t1["band_centroid_max_mm"] >= 0.5
               or bool(t1["band_sheet_violations"]))
    corrected = vertices.copy()
    t2 = None
    if take_t2:
        corrected, t2 = T.reproject_sheet_violators(
            vertices, band_vertices, source, rim_normals=rim_normals,
            min_dot=0.5)
        before = c5_torso.transition_strip_metrics(vertices, faces, authored, rings=4)
        after = c5_torso.transition_strip_metrics(corrected, faces, authored, rings=4)
        derived_faces = np.flatnonzero(scope & ~authored)
        centroid = corrected[faces[derived_faces]].mean(axis=1)
        _projected, centroid_distance, _face_ids = source.closest(centroid)
        t2.update({
            "G2_before": before,
            "G2_after": after,
            "band_centroid_max_mm": float(centroid_distance.max() * 1000.0),
            "band_centroid_over_0_05_count": int(np.count_nonzero(
                centroid_distance > 0.00005)),
        })

    packed, final_rings, metrics, zones, final_dome = _outward_dome(
        data, receipt, rings, vertices_override=corrected)
    table = P._plan_table(metrics)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "plan-c006-two-sheets.npz", **packed)
    (OUT / "rings.json").write_text(json.dumps(final_rings, indent=2) + "\n", "utf-8")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
    (OUT / "zones.json").write_text(json.dumps(zones, indent=2) + "\n", "utf-8")
    (OUT / "plan-table.json").write_text(json.dumps(table, indent=2) + "\n", "utf-8")
    result = {
        "dome": final_dome,
        "T1": t1,
        "branch": "T2_NORMAL_RESTRICTED_REPROJECTION" if take_t2 else "T3_STOP",
        "T2": t2,
        "plan_table": table,
        "c006": "NOT_STARTED" if not table["all_green"] else "AUTHORIZED",
    }
    (OUT / "receipt.json").write_text(json.dumps(result, indent=2) + "\n", "utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
