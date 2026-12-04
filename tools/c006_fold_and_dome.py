"""Execute the measured F1/F3 branch of c006 one-fold-one-dome.

The selected F3 branch requires stopping when connected re-projection leaves
the fold red, so this command deliberately does not construct the outward dome
or launch Blender.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.avatar import c5_derive
from factory.avatar import c5_torso


ROOT = Path(__file__).resolve().parents[1]
TORSO = ROOT / "docs/r14/evidence/base-v1/candidate5/torso"
BASE = TORSO / "c006-baseline-r4"
OUTPUT = TORSO / "c006-experiments/c006-exp5-f3-connected-reprojection"
FACE_IDS = (33407, 33842)
EDGE = (11198, 11199)
ROW0_SEEDS = (10979, 10981)
ROW_NEIGHBOURS = {11198: (11197, 11199), 11199: (11198, 11200)}
ROW0_COUNTERPARTS = {11198: (10979, 10980), 11199: (10980, 10981)}
ROW2_COUNTERPARTS = {11198: (11415, 11416), 11199: (11416, 11417)}


def _face_shape(vertices, face):
    points = vertices[np.asarray(face, np.int64)]
    edges = []
    angles = []
    for index in range(3):
        a = points[(index + 1) % 3] - points[index]
        b = points[(index + 2) % 3] - points[index]
        angles.append(float(np.degrees(np.arccos(np.clip(
            float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)),
            -1.0, 1.0)))))
        va = int(face[index])
        vb = int(face[(index + 1) % 3])
        edges.append({"vertices": [va, vb],
                      "length_mm": float(np.linalg.norm(vertices[va] - vertices[vb]) * 1000.0)})
    area = float(0.5 * np.linalg.norm(np.cross(
        points[1] - points[0], points[2] - points[0])))
    longest = max(row["length_mm"] for row in edges) / 1000.0
    shortest = min(edges, key=lambda row: row["length_mm"])
    return {
        "vertices": list(map(int, face)),
        "interior_angles_deg": angles,
        "min_interior_angle_deg": min(angles),
        "area_m2": area,
        "height_mm": 2.0 * area / longest * 1000.0,
        "shortest_edge": shortest,
    }


def _edge_dihedral(vertices, faces, edge):
    linked = [index for index, face in enumerate(faces)
              if set(edge).issubset(set(map(int, face)))]
    if len(linked) != 2:
        raise RuntimeError(f"edge {edge} has {len(linked)} linked faces, need 2")
    normals = []
    for index in linked:
        points = vertices[faces[index]]
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        normal /= np.linalg.norm(normal)
        normals.append(normal)
    return float(np.degrees(np.arccos(np.clip(normals[0] @ normals[1], -1.0, 1.0))))


def _distance_rows(vertices, vertex):
    groups = {
        "row_neighbours": ROW_NEIGHBOURS[vertex],
        "row0_counterparts": ROW0_COUNTERPARTS[vertex],
        "row2_counterparts": ROW2_COUNTERPARTS[vertex],
    }
    result = {}
    for name, candidates in groups.items():
        rows = [{"vertex": int(other),
                 "distance_mm": float(np.linalg.norm(
                     vertices[vertex] - vertices[other]) * 1000.0)}
                for other in candidates]
        result[name] = rows
        result[f"{name}_within_0_3_mm"] = any(
            row["distance_mm"] <= 0.3 for row in rows)
    return result


def run():
    data = np.load(BASE / "plan-c006-baseline.npz", allow_pickle=True)
    arrays = {name: data[name] for name in data.files}
    vertices = np.asarray(data["V"], float)
    faces = np.asarray(data["F"], np.int64).reshape((-1, 3))
    authored = np.asarray(data["authored_face"], bool)
    f1 = {str(face_id): _face_shape(vertices, faces[face_id])
          for face_id in FACE_IDS}
    f1["vertex_proximity"] = {
        str(vertex): _distance_rows(vertices, vertex) for vertex in EDGE}
    branch = "F2_COLLAPSE" if any(
        row["min_interior_angle_deg"] < 15.0 or row["height_mm"] < 0.3
        for name, row in f1.items() if name != "vertex_proximity") else "F3_CONNECTED_REPROJECTION"
    if branch != "F3_CONNECTED_REPROJECTION":
        raise RuntimeError(f"expected measured F3 branch, got {branch}")

    source = c5_derive.SourceSurface(
        np.asarray(data["source_surface_V"], float),
        np.asarray(data["source_surface_F"], np.int64))
    targets = np.asarray(EDGE, np.int64)
    seeds = np.asarray(ROW0_SEEDS, np.int64)
    _seed_points, _seed_distance, seed_faces = source.closest(vertices[seeds])
    projected, projection_distance, projected_faces = source.closest_connected(
        vertices[targets], seed_faces, hops=8)
    successor = vertices.copy()
    successor[targets] = projected

    target_before = _edge_dihedral(vertices, faces, EDGE)
    target_after = _edge_dihedral(successor, faces, EDGE)
    g2_before = c5_torso.transition_strip_metrics(vertices, faces, authored, rings=4)
    g2_after = c5_torso.transition_strip_metrics(successor, faces, authored, rings=4)
    receipt = {
        "id": "c006-exp5-f3-connected-reprojection",
        "status": "REJECT",
        "F1": f1,
        "selected_branch": branch,
        "F3": {
            "vertices": list(EDGE),
            "row0_seed_vertices": list(ROW0_SEEDS),
            "row0_seed_source_faces": seed_faces.tolist(),
            "connected_projection_source_faces": projected_faces.tolist(),
            "connected_projection_points_m": projected.tolist(),
            "moves_mm": (projection_distance * 1000.0).tolist(),
            "target_edge_dihedral_before_deg": target_before,
            "target_edge_dihedral_after_deg": target_after,
            "G2_before": g2_before,
            "G2_after": g2_after,
        },
        "band_min_angle_deg": min(
            row["min_interior_angle_deg"] for name, row in f1.items()
            if name != "vertex_proximity"),
        "outward_dome": "NOT_RUN_F3_REMAINED_RED",
        "c006": "NOT_STARTED",
        "stop_reason": (
            f"connected re-projection left G2 max {g2_after['dihedral_max_deg']:.6f} "
            "deg above the frozen 60 deg limit; F3 requires stopping with the ledger"),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    arrays["V"] = successor.astype(np.float32)
    np.savez_compressed(OUTPUT / "plan-c006-exp5-f3-connected-reprojection.npz", **arrays)
    (OUTPUT / "receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    run()
