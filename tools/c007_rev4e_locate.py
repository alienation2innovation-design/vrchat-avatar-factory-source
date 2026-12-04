"""Locate rev-4e's frozen post-S2 maximum edge without changing construction."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import numpy as np

from factory.avatar import c007_seamless as C
from factory.avatar import torso_source_parameters as SP
from tools import c007_rev4c_plan as R


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/r14/evidence/base-v1/candidate5/torso/c007-rev4e"
LEDGER = OUT / "EXPERIMENT-LEDGER.json"
DIRECTIVE = "docs/handoffs/2026-10-16-c007-rev4e-last-degree.md"
TARGET_FACES = 35000


def _face_origin(derived_face, source_face_ids, assembled, n):
    ids = np.asarray(source_face_ids, np.int64)[np.asarray(derived_face, np.int64)]
    votes = Counter(str(assembled["face_zone"][int(item)]) for item in ids)
    zone = votes.most_common(1)[0][0]
    rows = []
    bridge_start = int(assembled["bridge_face_ids"][0])
    for item in ids:
        local = int(item) - bridge_start
        if local >= 0:
            rows.append(local // (2 * int(n)))
    row = Counter(rows).most_common(1)[0][0] if rows else None
    label = zone
    if zone == C.AUTHORED_UNDER_GARMENT_LOFT:
        label = f"{zone} row {row}"
    return {
        "zone": zone,
        "label": label,
        "loft_row_k": row,
        "source_face_ids": list(map(int, ids)),
        "zone_votes": dict(votes),
    }


def main():
    prepared = R._prepare_loops()
    assembled = C.assemble_ruled_pocket_surface(
        prepared["cut"], prepared["offset"]["vertices"],
        target_edge_length_m=prepared["target_edge"])
    derived = C.derive_whole_surface(
        assembled["vertices"], assembled["faces"],
        target_faces=TARGET_FACES)
    points = np.asarray(derived["vertices"], float)
    faces = np.asarray(derived["faces"], np.int64)
    source_ids = np.asarray(derived["source_face_ids"], np.int64)
    source_vertex_zone = np.asarray(assembled["face_zone"], object)[source_ids]
    delivered_zone = source_vertex_zone[faces]
    selected = set(map(int, np.flatnonzero(
        (delivered_zone == C.AUTHORED_UNDER_GARMENT_LOFT).sum(axis=1) >= 2)))

    tri = points[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals = cross / np.maximum(np.linalg.norm(cross, axis=1)[:, None], 1e-18)
    edge_faces = {}
    for face_index, face in enumerate(faces):
        for a, b in zip(face, np.roll(face, -1)):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(
                int(face_index))
    rows = []
    for edge, linked in edge_faces.items():
        if len(linked) != 2 or not selected.intersection(linked):
            continue
        angle = float(np.degrees(np.arccos(np.clip(
            normals[linked[0]] @ normals[linked[1]], -1.0, 1.0))))
        rows.append((angle, edge, linked))
    angle, edge, linked = max(rows, key=lambda item: item[0])
    edge_points = points[np.asarray(edge, np.int64)]
    midpoint = edge_points.mean(axis=0)
    z_top = float(SP.value(
        prepared["parameters"], "cut_planes", "upper_girdle_z_m"))
    x_sh = abs(float(SP.value(
        prepared["parameters"], "shoulder_planes", "left_x_m")))
    endpoint_distances = [min(
        np.hypot(point[0] - x_sh, point[2] - z_top),
        np.hypot(point[0] + x_sh, point[2] - z_top)) * 1000.0
        for point in edge_points]
    adjacent = [
        {"face_id": int(face_id), **_face_origin(
            faces[face_id], source_ids, assembled, assembled["report"]["N"])}
        for face_id in linked
    ]
    rows_at_edge = {item["loft_row_k"] for item in adjacent
                    if item["loft_row_k"] is not None}
    zones = {item["zone"] for item in adjacent}
    k = int(assembled["report"]["K"])
    if C.AUTHORED_UNDER_GARMENT_LOFT in zones and (
            0 in rows_at_edge or k - 1 in rows_at_edge):
        branch = "E1"
        reason = "maximum edge is at a ruled-loft endpoint join"
    elif min(endpoint_distances) <= 3.0:
        branch = "E2"
        reason = "maximum edge is within 3 mm of an upper-girdle plane intersection"
    else:
        branch = "E3"
        reason = "maximum edge is neither a loft endpoint join nor an upper-girdle corner"
    location = {
        "schema": "af-c007-rev4e-edge-location/1",
        "source_sha256": prepared["authority"]["glb_sha256"],
        "parameters_sha256": prepared["parameters"]["sha256"],
        "target_edge_length_mm": prepared["target_edge"] * 1000.0,
        "N": assembled["report"]["N"],
        "K": k,
        "edge": list(map(int, edge)),
        "edge_coordinates_m": edge_points.tolist(),
        "midpoint_m": midpoint.tolist(),
        "z_m": float(midpoint[2]),
        "abs_x_m": float(abs(midpoint[0])),
        "dihedral_deg": angle,
        "adjacent_faces": adjacent,
        "distance_to_nearest_upper_girdle_plane_intersection_line_mm":
            float(min(endpoint_distances)),
        "endpoint_distances_mm": list(map(float, endpoint_distances)),
        "upper_girdle_z_m": z_top,
        "shoulder_plane_abs_x_m": x_sh,
        "branch": branch,
        "branch_reason": reason,
    }
    ledger = {
        "schema": "af-c007-rev4e-ledger/1",
        "directive": DIRECTIVE,
        "experiment_limit": 2,
        "experiments": [],
        "edge_location": location,
        "plan_table": None,
        "all_green_host_plan": False,
        "blender_started": False,
        "c007": "NOT_STARTED",
        "blocker": f"edge localized; execute branch {branch}",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", "utf-8")
    print(json.dumps(location, indent=2))


if __name__ == "__main__":
    main()
