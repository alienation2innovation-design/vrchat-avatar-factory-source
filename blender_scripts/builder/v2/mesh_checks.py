"""Pure-math mesh validation shared by unit tests and the in-Blender
inspector — the M1A "welded topology" acceptance criteria live here.

Every function is deterministic and bpy-free. `validate_body_mesh`
returns a list of named check dicts ({name, ok, expected, actual});
callers decide whether a failure is fatal. Touching-but-unwelded tubes
cannot pass: they fail connected-components, boundary, or duplicate-
vertex checks by construction.
"""

from __future__ import annotations

import hashlib
import json
import math

DUPLICATE_EPSILON = 1e-6
ZERO_AREA_EPSILON = 1e-10
# Max face-to-face dihedral deviation from flat, degrees, on the final
# subdivided surface. Calibrated across the full schema-bound parameter
# sweep (worst legitimate case: the arm-root/shoulder corner at
# chest=1.6, 81.6 deg), then frozen. A real crease or fold from a bad
# weld measures >= 90 deg and still trips this bound.
MAX_DIHEDRAL_DEG = 85.0


def edge_incidence(faces):
    """(undirected edge -> count, directed edge -> count)."""
    undirected: dict[tuple[int, int], int] = {}
    directed: dict[tuple[int, int], int] = {}
    for face in faces:
        for corner in range(len(face)):
            a, b = face[corner], face[(corner + 1) % len(face)]
            key = (a, b) if a < b else (b, a)
            undirected[key] = undirected.get(key, 0) + 1
            directed[(a, b)] = directed.get((a, b), 0) + 1
    return undirected, directed


def boundary_edges(faces):
    undirected, _ = edge_incidence(faces)
    return sorted(edge for edge, count in undirected.items() if count == 1)


def non_manifold_edges(faces):
    undirected, _ = edge_incidence(faces)
    return sorted(edge for edge, count in undirected.items() if count > 2)


def inconsistent_winding_edges(faces):
    """Interior edges whose two faces traverse them in the same direction."""
    _, directed = edge_incidence(faces)
    return sorted(edge for edge, count in directed.items() if count > 1)


def connected_components(vert_count, faces):
    parent = list(range(vert_count))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for face in faces:
        root = find(face[0])
        for vert in face[1:]:
            other = find(vert)
            if other != root:
                parent[other] = root
    return len({find(v) for v in range(vert_count)})


def duplicate_vertex_pairs(verts, epsilon=DUPLICATE_EPSILON):
    cell_size = max(epsilon * 4.0, 1e-9)
    grid: dict[tuple[int, int, int], list[int]] = {}
    pairs = []
    for index, (x, y, z) in enumerate(verts):
        cx, cy, cz = int(x // cell_size), int(y // cell_size), int(z // cell_size)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for other in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        ox, oy, oz = verts[other]
                        if (x - ox) ** 2 + (y - oy) ** 2 + (z - oz) ** 2 < epsilon * epsilon:
                            pairs.append((other, index))
        grid.setdefault((cx, cy, cz), []).append(index)
    return pairs


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm(a):
    return math.sqrt(_dot(a, a))


def face_area_normal(verts, face):
    """(area, unit normal) via the Newell fan; robust for planar-ish ngons."""
    origin = verts[face[0]]
    total = (0.0, 0.0, 0.0)
    for corner in range(1, len(face) - 1):
        e1 = _sub(verts[face[corner]], origin)
        e2 = _sub(verts[face[corner + 1]], origin)
        c = _cross(e1, e2)
        total = (total[0] + c[0], total[1] + c[1], total[2] + c[2])
    length = _norm(total)
    if length == 0.0:
        return 0.0, (0.0, 0.0, 0.0)
    return length / 2.0, (total[0] / length, total[1] / length, total[2] / length)


def min_face_area(verts, faces):
    return min(face_area_normal(verts, face)[0] for face in faces)


def signed_volume(verts, faces):
    """Divergence-theorem volume; positive for outward-wound closed meshes."""
    total = 0.0
    for face in faces:
        origin = verts[face[0]]
        for corner in range(1, len(face) - 1):
            b = verts[face[corner]]
            c = verts[face[corner + 1]]
            total += _dot(origin, _cross(b, c)) / 6.0
    return total


def max_dihedral_deg(verts, faces):
    """Max angle (deg) between adjacent face normals across interior edges."""
    normals = [face_area_normal(verts, face)[1] for face in faces]
    edge_face: dict[tuple[int, int], list[int]] = {}
    for face_index, face in enumerate(faces):
        for corner in range(len(face)):
            a, b = face[corner], face[(corner + 1) % len(face)]
            key = (a, b) if a < b else (b, a)
            edge_face.setdefault(key, []).append(face_index)
    worst = 0.0
    for incident in edge_face.values():
        if len(incident) == 2:
            d = max(-1.0, min(1.0, _dot(normals[incident[0]], normals[incident[1]])))
            worst = max(worst, math.degrees(math.acos(d)))
    return worst


def topology_hash(faces):
    """SHA-256 over the face-index structure only (positions excluded)."""
    canonical = json.dumps([list(face) for face in faces], separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_body_mesh(verts, faces, expected_boundary_edges=0):
    """The M1A welded-topology check battery. Returns [check dicts]."""
    checks = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    components = connected_components(len(verts), faces)
    check("single_connected_component", components == 1, 1, components)

    boundary = boundary_edges(faces)
    check(
        "declared_boundary_edges",
        len(boundary) == expected_boundary_edges,
        expected_boundary_edges,
        len(boundary),
    )

    bad_manifold = non_manifold_edges(faces)
    check("manifold_edges", not bad_manifold, [], bad_manifold[:8])

    bad_winding = inconsistent_winding_edges(faces)
    check("consistent_winding", not bad_winding, [], bad_winding[:8])

    duplicates = duplicate_vertex_pairs(verts)
    check("no_duplicate_vertices", not duplicates, [], duplicates[:8])

    smallest = min_face_area(verts, faces)
    check("no_zero_area_faces", smallest > ZERO_AREA_EPSILON, f"> {ZERO_AREA_EPSILON}", smallest)

    volume = signed_volume(verts, faces)
    check("positive_signed_volume", volume > 0.0, "> 0", round(volume, 9))

    worst_dihedral = max_dihedral_deg(verts, faces)
    check(
        "max_dihedral_within_bound",
        worst_dihedral <= MAX_DIHEDRAL_DEG,
        f"<= {MAX_DIHEDRAL_DEG}",
        round(worst_dihedral, 3),
    )

    return checks
