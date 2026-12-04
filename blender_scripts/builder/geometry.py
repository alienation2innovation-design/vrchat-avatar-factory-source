"""Deterministic primitive-box geometry helpers. Pure math, no bpy."""

from __future__ import annotations

import math


def _normalize(v):
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length == 0.0:
        raise ValueError("zero-length bone segment")
    return (v[0] / length, v[1] / length, v[2] / length)


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def box(head, tail, half_a, half_b):
    """Oriented box along the segment head->tail.

    Returns (verts, faces): 8 vertices, 6 quad faces, in a fixed
    deterministic order.
    """
    axis = _normalize((tail[0] - head[0], tail[1] - head[1], tail[2] - head[2]))
    ref = (0.0, 0.0, 1.0) if abs(axis[2]) < 0.9 else (0.0, -1.0, 0.0)
    side_a = _normalize(_cross(axis, ref))
    side_b = _cross(axis, side_a)
    verts = []
    for end in (head, tail):
        for sa in (-1.0, 1.0):
            for sb in (-1.0, 1.0):
                verts.append(
                    (
                        end[0] + sa * half_a * side_a[0] + sb * half_b * side_b[0],
                        end[1] + sa * half_a * side_a[1] + sb * half_b * side_b[1],
                        end[2] + sa * half_a * side_a[2] + sb * half_b * side_b[2],
                    )
                )
    faces = [
        (0, 1, 3, 2),  # head cap
        (4, 6, 7, 5),  # tail cap
        (0, 4, 5, 1),
        (1, 5, 7, 3),
        (3, 7, 6, 2),
        (2, 6, 4, 0),
    ]
    return verts, faces


def merge(pieces):
    """Merge (verts, faces) pieces into one mesh, offsetting indices."""
    verts, faces = [], []
    for piece_verts, piece_faces in pieces:
        offset = len(verts)
        verts.extend(piece_verts)
        faces.extend(tuple(i + offset for i in face) for face in piece_faces)
    return verts, faces
