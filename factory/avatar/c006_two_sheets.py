"""Measurements and bounded repair for a transition band spanning source sheets."""
from __future__ import annotations

import numpy as np


def _rim_normals_for_vertices(rim_normals, vertex_ids, vertex_count):
    normals = np.asarray(rim_normals, float)
    vertex_ids = np.asarray(vertex_ids, np.int64)
    if normals.shape == (vertex_count, 3):
        return normals[vertex_ids]
    if normals.shape == (len(vertex_ids), 3):
        return normals
    raise ValueError("rim_normals must have one 3D normal per mesh or selected vertex")


def measure_faces(vertices, faces, face_ids, source, *, rim_normals):
    """Measure centroid correspondence and per-vertex source-sheet agreement."""
    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    selected_faces = np.asarray(face_ids, np.int64)
    selected_vertices = np.unique(triangles[selected_faces].ravel())
    reference = _rim_normals_for_vertices(
        rim_normals, selected_vertices, len(points))

    _projected, vertex_distance, vertex_face = source.closest(
        points[selected_vertices])
    dots = np.einsum("ij,ij->i", source.N[vertex_face], reference)
    centroid = points[triangles[selected_faces]].mean(axis=1)
    _centroid_projected, centroid_distance, centroid_face = source.closest(centroid)

    face_report = {}
    for local, face_id in enumerate(selected_faces):
        face_report[str(int(face_id))] = {
            "vertices": triangles[face_id].astype(int).tolist(),
            "centroid_distance_mm": float(centroid_distance[local] * 1000.0),
            "centroid_source_face": int(centroid_face[local]),
        }
    vertex_report = {}
    for local, vertex in enumerate(selected_vertices):
        vertex_report[str(int(vertex))] = {
            "source_distance_mm": float(vertex_distance[local] * 1000.0),
            "source_face": int(vertex_face[local]),
            "source_normal_dot": float(dots[local]),
        }
    return {
        "faces": face_report,
        "vertices": vertex_report,
        "band_centroid_max_mm": float(centroid_distance.max() * 1000.0),
        "band_sheet_violations": selected_vertices[dots < 0.5].astype(int).tolist(),
    }


def reproject_sheet_violators(vertices, vertex_ids, source, *, rim_normals,
                               min_dot=0.5):
    """Reproject only vertices whose current source face is on another sheet."""
    points = np.asarray(vertices, float)
    selected = np.asarray(vertex_ids, np.int64)
    reference = _rim_normals_for_vertices(rim_normals, selected, len(points))
    _before_points, before_distance, before_face = source.closest(points[selected])
    before_dot = np.einsum("ij,ij->i", source.N[before_face], reference)
    violating_local = np.flatnonzero(before_dot < float(min_dot))
    violating_vertices = selected[violating_local]

    corrected = points.copy()
    after_faces = before_face.copy()
    moves = np.zeros(len(selected), float)
    if len(violating_local):
        projected, _distance, projected_faces = source.closest(
            points[violating_vertices], normals=reference[violating_local],
            min_dot=float(min_dot))
        corrected[violating_vertices] = projected
        after_faces[violating_local] = projected_faces
        moves[violating_local] = np.linalg.norm(
            projected - points[violating_vertices], axis=1)
    after_dot = np.einsum("ij,ij->i", source.N[after_faces], reference)
    return corrected, {
        "band_sheet_violations": violating_vertices.astype(int).tolist(),
        "reprojected_count": int(len(violating_vertices)),
        "before_source_distance_max_mm": float(before_distance.max() * 1000.0),
        "before_source_normal_dot_min": float(before_dot.min()),
        "after_source_normal_dot_min": float(after_dot.min()),
        "move_max_mm": float(moves.max() * 1000.0),
    }
