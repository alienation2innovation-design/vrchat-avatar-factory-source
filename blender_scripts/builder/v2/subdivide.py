"""Deterministic pure-math Catmull-Clark subdivision (closed manifold).

No bpy, no randomness: fixed iteration orders make the output vertex
and face ordering a pure function of the input. Vertex attributes
(skin-weight dicts) are interpolated with the same topological stencils
as positions, so subdivided weights blend exactly like the surface.

Only closed manifold quad/ngon meshes are supported (the body cage is
validated closed before subdivision); boundary rules are deliberately
absent — hitting one is a hard error, never a guess.
"""

from __future__ import annotations


def _avg_points(points):
    n = len(points)
    sx = sum(p[0] for p in points)
    sy = sum(p[1] for p in points)
    sz = sum(p[2] for p in points)
    return (sx / n, sy / n, sz / n)


def _avg_attrs(attr_dicts):
    n = len(attr_dicts)
    merged: dict[str, float] = {}
    for attrs in attr_dicts:
        for key, value in attrs.items():
            merged[key] = merged.get(key, 0.0) + value
    return {key: value / n for key, value in merged.items()}


def subdivide_once(verts, faces, attrs=None, face_tags=None):
    """One Catmull-Clark step. Returns (verts, faces, attrs, face_tags)."""
    vert_count = len(verts)

    # Edge map: undirected edge -> [face indices]; deterministic first-
    # encounter ordering for edge-point index assignment.
    edge_faces: dict[tuple[int, int], list[int]] = {}
    edge_order: list[tuple[int, int]] = []
    for face_index, face in enumerate(faces):
        for corner in range(len(face)):
            a, b = face[corner], face[(corner + 1) % len(face)]
            key = (a, b) if a < b else (b, a)
            slot = edge_faces.get(key)
            if slot is None:
                edge_faces[key] = [face_index]
                edge_order.append(key)
            else:
                slot.append(face_index)

    for key, incident in edge_faces.items():
        if len(incident) != 2:
            raise ValueError(
                f"subdivide requires a closed manifold mesh; edge {key} has "
                f"{len(incident)} incident face(s)"
            )

    # Face points.
    face_points = [_avg_points([verts[i] for i in face]) for face in faces]
    face_attr_points = (
        [_avg_attrs([attrs[i] for i in face]) for face in faces] if attrs is not None else None
    )

    # Edge points: average of endpoints and the two adjacent face points.
    edge_point_index: dict[tuple[int, int], int] = {}
    edge_points = []
    edge_attr_points = [] if attrs is not None else None
    for key in edge_order:
        a, b = key
        f0, f1 = edge_faces[key]
        edge_points.append(
            _avg_points([verts[a], verts[b], face_points[f0], face_points[f1]])
        )
        if attrs is not None:
            edge_attr_points.append(
                _avg_attrs([attrs[a], attrs[b], face_attr_points[f0], face_attr_points[f1]])
            )
        edge_point_index[key] = len(edge_points) - 1

    # Original-vertex update: P' = (Q + 2R + (n-3)P) / n.
    vert_edges: list[list[tuple[int, int]]] = [[] for _ in range(vert_count)]
    vert_faces: list[list[int]] = [[] for _ in range(vert_count)]
    for key in edge_order:
        vert_edges[key[0]].append(key)
        vert_edges[key[1]].append(key)
    for face_index, face in enumerate(faces):
        for vert in face:
            vert_faces[vert].append(face_index)

    new_verts = []
    new_attrs = [] if attrs is not None else None
    for vi in range(vert_count):
        n = len(vert_edges[vi])
        if n != len(vert_faces[vi]):
            raise ValueError(f"vertex {vi} is not closed-manifold (edges {n}, faces {len(vert_faces[vi])})")
        q = _avg_points([face_points[fi] for fi in vert_faces[vi]])
        r = _avg_points([_avg_points([verts[a], verts[b]]) for a, b in vert_edges[vi]])
        p = verts[vi]
        new_verts.append(
            (
                (q[0] + 2.0 * r[0] + (n - 3.0) * p[0]) / n,
                (q[1] + 2.0 * r[1] + (n - 3.0) * p[1]) / n,
                (q[2] + 2.0 * r[2] + (n - 3.0) * p[2]) / n,
            )
        )
        if attrs is not None:
            qa = _avg_attrs([face_attr_points[fi] for fi in vert_faces[vi]])
            ra = _avg_attrs([_avg_attrs([attrs[a], attrs[b]]) for a, b in vert_edges[vi]])
            pa = attrs[vi]
            keys = set(qa) | set(ra) | set(pa)
            new_attrs.append(
                {
                    key: (qa.get(key, 0.0) + 2.0 * ra.get(key, 0.0) + (n - 3.0) * pa.get(key, 0.0)) / n
                    for key in keys
                }
            )

    # Assemble: [updated originals] + [face points] + [edge points].
    face_base = vert_count
    edge_base = vert_count + len(faces)
    out_verts = new_verts + face_points + edge_points
    out_attrs = None
    if attrs is not None:
        out_attrs = new_attrs + face_attr_points + edge_attr_points

    out_faces = []
    out_tags = [] if face_tags is not None else None
    for face_index, face in enumerate(faces):
        n = len(face)
        for corner in range(n):
            v = face[corner]
            nxt = face[(corner + 1) % n]
            prv = face[(corner - 1) % n]
            e_next = (v, nxt) if v < nxt else (nxt, v)
            e_prev = (prv, v) if prv < v else (v, prv)
            out_faces.append(
                (
                    v,
                    edge_base + edge_point_index[e_next],
                    face_base + face_index,
                    edge_base + edge_point_index[e_prev],
                )
            )
            if face_tags is not None:
                out_tags.append(face_tags[face_index])

    return out_verts, out_faces, out_attrs, out_tags


def subdivide(verts, faces, attrs=None, face_tags=None, levels=1):
    for _ in range(levels):
        verts, faces, attrs, face_tags = subdivide_once(verts, faces, attrs, face_tags)
    return verts, faces, attrs, face_tags
