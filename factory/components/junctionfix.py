"""The smallest face-membership change that makes a rim orderable.

THE PROBLEM, measured. Removing mask v1 left the head's boundary meeting
itself at one vertex, [-0.10465, 0.014217, 1.680253] at the Right ear
base. A boundary vertex carrying three or more boundary edges is a PINCH:
the rim crosses itself there, no walk can order it, and "the loop is
open" is the symptom rather than the fault. Every other clause of the
removal gate was clean -- 148 of 148 deleted, zero unselected
coordinates moved, zero unselected faces lost, one component, no loose
ends.

THE RULE. A removal boundary is orderable exactly when every boundary
vertex has degree two. So this searches for the SMALLEST set of
additional faces whose inclusion makes that true, and it searches by
size: all single faces first, then pairs. First fit wins, ties broken by
sorted index, so the answer is deterministic and the same input always
gives the same mask.

WHAT IT MAY NOT DO. It never moves a vertex. It never touches a face
outside the candidate neighbourhood it is given -- the caller supplies
that, and the caller is the one that knows what "the Right ear ornament
attachment neighbourhood" means. If no addition within that
neighbourhood clears the pinch, it RETURNS NOTHING rather than reaching
further: consuming healthy ear blade to satisfy a boundary rule would be
repairing the measurement instead of the geometry.

Pure. No `bpy`, no I/O, no avatar name.
"""
from __future__ import annotations

from itertools import combinations

SCHEMA = "af-junction-fix/1"

#: How far the search will go. Two faces is already generous for a pinch
#: at a single vertex; beyond that the selection is being redesigned, not
#: repaired, and that is a decision for a person looking at a render.
MAX_ADDED_FACES = 2


class JunctionError(ValueError):
    """A rim that cannot be made orderable without taking healthy surface."""


def boundary_edges(faces, mask) -> set:
    """The edges between the masked region and everything else.

    `faces` is {face index: (vertex index, ...)}; `mask` is the set of
    face indices to be removed. The boundary is the edge set the removal
    would leave behind.
    """
    counts: dict = {}
    for index in mask:
        verts = faces[index]
        for i in range(len(verts)):
            edge = frozenset((verts[i], verts[(i + 1) % len(verts)]))
            counts[edge] = counts.get(edge, 0) + 1
    out = set()
    for edge, times in counts.items():
        # An edge interior to the mask is used twice by masked faces and
        # vanishes with them. One that is used once survives as rim.
        if times == 1:
            out.add(edge)
    return out


def vertex_degrees(edges) -> dict:
    degrees: dict = {}
    for edge in edges:
        for vertex in edge:
            degrees[vertex] = degrees.get(vertex, 0) + 1
    return degrees


def junctions(faces, mask) -> list:
    """Boundary vertices carrying three or more boundary edges."""
    degrees = vertex_degrees(boundary_edges(faces, mask))
    return sorted(v for v, n in degrees.items() if n > 2)


def loose_ends(faces, mask) -> list:
    degrees = vertex_degrees(boundary_edges(faces, mask))
    return sorted(v for v, n in degrees.items() if n < 2)


def is_orderable(faces, mask) -> bool:
    """Every boundary vertex has degree exactly two."""
    degrees = vertex_degrees(boundary_edges(faces, mask))
    return bool(degrees) and all(n == 2 for n in degrees.values())


def incident_faces(faces, vertex, *, within=None) -> list:
    """Faces touching a vertex, optionally restricted to a neighbourhood."""
    pool = faces if within is None else {i: faces[i] for i in within
                                         if i in faces}
    return sorted(i for i, verts in pool.items() if vertex in verts)


def smallest_fix(faces, mask, *, neighbourhood, max_added=MAX_ADDED_FACES):
    """The smallest addition that makes every boundary degree two.

    Returns `{"added": [...], "tried": n, "size": k}`, or None when no
    addition within `neighbourhood` works. None is a real answer: it
    means the rim cannot be cleared without taking surface the caller did
    not offer, and that is a refusal rather than a licence to reach
    further.
    """
    mask = set(mask)
    if is_orderable(faces, mask):
        return {"added": [], "tried": 0, "size": 0,
                "why": "the rim was already orderable"}

    pool = sorted(set(neighbourhood) - mask)
    tried = 0
    for size in range(1, int(max_added) + 1):
        for combination in combinations(pool, size):
            tried += 1
            if is_orderable(faces, mask | set(combination)):
                return {"added": sorted(combination), "tried": tried,
                        "size": size,
                        "why": (f"the smallest addition of {size} face(s) "
                                f"from the offered neighbourhood that "
                                f"leaves every boundary vertex at degree "
                                f"two")}
    return None


def describe(faces, mask, added, *, junction_vertices) -> dict:
    """Why each added face is required, in terms of the junction."""
    rows = []
    for index in sorted(added):
        verts = set(faces[index])
        touches = sorted(verts & set(junction_vertices))
        rows.append({
            "face": index,
            "vertices": list(faces[index]),
            "touches_junction_vertices": touches,
            "why": ("it carries the pinch vertex, so removing it with the "
                    "mask opens the rim there"
                    if touches else
                    "it closes the rim left by the faces that carry the "
                    "pinch vertex"),
        })
    before = junctions(faces, mask)
    after = junctions(faces, set(mask) | set(added))
    return {
        "schema": SCHEMA,
        "added_faces": rows,
        "removed_faces": [],
        "junctions_before": before,
        "junctions_after": after,
        "loose_ends_after": loose_ends(faces, set(mask) | set(added)),
        "orderable_after": is_orderable(faces, set(mask) | set(added)),
        "moves_vertices": False,
        "changes_uvs_materials_or_normals": False,
    }
