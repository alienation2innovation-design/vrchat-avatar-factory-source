"""Bounded constructions for the final c006 host-plan experiments.

This module is intentionally small.  It contains only the two measurements and
the hemispherical tail-socket construction authorized by the 2026-10-16
last-two-reds directive.  It does not launch Blender or relax a frozen gate.
"""
from __future__ import annotations

import numpy as np

from factory.avatar import c5_derive


POLAR_ANGLES_DEG = (22.5, 45.0, 67.5)


def orient_outward_normal(normal, ring_centre, torso_centre):
    """Orient a fitted plane normal from the torso centroid toward the rim."""
    value = np.asarray(normal, dtype=float)
    magnitude = float(np.linalg.norm(value))
    if magnitude <= 1e-12:
        raise ValueError("tail fitted-plane normal must be non-zero")
    value /= magnitude
    outward = np.asarray(ring_centre, float) - np.asarray(torso_centre, float)
    if float(value @ outward) <= 0.0:
        value = -value
    if float(value @ outward) <= 0.0:
        raise RuntimeError("tail normal could not be oriented out of the torso")
    return value


def _edge_dihedral(vertices, faces):
    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    tri = points[triangles]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-18)
    edge_faces = {}
    for face_index, face in enumerate(triangles):
        for a, b in zip(face, np.roll(face, -1)):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(
                int(face_index))
    result = {}
    for edge, linked in edge_faces.items():
        if len(linked) != 2:
            continue
        result[edge] = float(np.degrees(np.arccos(np.clip(
            normal[linked[0]] @ normal[linked[1]], -1.0, 1.0))))
    return result


def hemispherical_tail_cap(tail_root_ring, inward_normal):
    """Build the prescribed radius-deep hemispherical hidden socket.

    Row zero is the immutable authority rim.  Interior rows lie at polar
    angles 22.5, 45 and 67.5 degrees.  A single fan pole lies at 90 degrees.
    Every row retains the rim's seam parameter and vertex count.
    """
    ring = np.asarray(tail_root_ring, dtype=float)
    if ring.ndim != 2 or ring.shape[1] != 3 or len(ring) < 3:
        raise ValueError("tail-root ring requires at least three 3D points")
    inward = np.asarray(inward_normal, dtype=float)
    if inward.shape != (3,):
        raise ValueError("tail inward normal must be one 3D vector")
    magnitude = float(np.linalg.norm(inward))
    if magnitude <= 1e-12:
        raise ValueError("tail inward normal must be non-zero")
    inward /= magnitude

    centre = ring.mean(axis=0)
    offset = ring - centre
    planar = offset - np.outer(offset @ inward, inward)
    radial_length = np.linalg.norm(planar, axis=1)
    if float(radial_length.min()) <= 1e-12:
        raise ValueError("tail-root ring contains a point on its fitted axis")
    radial_direction = planar / radial_length[:, None]
    radius = float(radial_length.mean())

    rows = [ring]
    for degrees in POLAR_ANGLES_DEG:
        angle = np.radians(degrees)
        rows.append(centre + radial_direction * (radius * np.cos(angle)) +
                    inward * (radius * np.sin(angle)))
    rows = np.asarray(rows, dtype=float)
    pole = centre + inward * radius
    vertices = np.vstack([rows.reshape((-1, 3)), pole])

    count = len(ring)
    faces = []
    for row_index in range(3):
        lower = row_index * count
        upper = (row_index + 1) * count
        for index in range(count):
            nxt = (index + 1) % count
            faces.extend((
                [lower + index, lower + nxt, upper + nxt],
                [lower + index, upper + nxt, upper + index],
            ))
    pole_index = len(vertices) - 1
    final = 3 * count
    for index in range(count):
        nxt = (index + 1) % count
        faces.append([final + index, final + nxt, pole_index])
    faces = c5_derive.orient_faces(np.asarray(faces, np.int64))

    dihedral = _edge_dihedral(vertices, faces)
    per_ring = []
    for row_index, degrees in enumerate(POLAR_ANGLES_DEG, start=1):
        start = row_index * count
        edges = [tuple(sorted((start + i, start + (i + 1) % count)))
                 for i in range(count)]
        values = [dihedral[edge] for edge in edges if edge in dihedral]
        per_ring.append({
            "polar_angle_deg": float(degrees),
            "p95_dihedral_deg": float(np.percentile(values, 95)),
            "max_dihedral_deg": float(max(values)),
        })
    pole_edges = [tuple(sorted((pole_index, 3 * count + i)))
                  for i in range(count)]
    pole_values = [dihedral[edge] for edge in pole_edges if edge in dihedral]

    return {
        "vertices": vertices,
        "faces": faces,
        "tail_root_loop": list(range(count)),
        "interior_vertices": list(range(count, len(vertices))),
        "status": "AUTHORED_SOCKET",
        "construction": "radius-deep hemispherical cap",
        "report": {
            "status": "AUTHORED_SOCKET",
            "radius_mm": radius * 1000.0,
            "depth_mm": radius * 1000.0,
            "polar_angles_deg": [22.5, 45.0, 67.5, 90.0],
            "count_per_ring": int(count),
            "per_ring_dihedral": per_ring,
            "pole_dihedral_p95_deg": float(np.percentile(pole_values, 95)),
            "pole_dihedral_max_deg": float(max(pole_values)),
            "triangles": int(len(faces)),
            "source_contact": "none",
            "smoothing": "none",
            "projection": "none",
        },
    }
