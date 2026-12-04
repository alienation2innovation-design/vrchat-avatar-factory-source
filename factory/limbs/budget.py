"""The triangle budget of a WHOLE file against a platform ceiling.

A subdivision adds triangles to one mesh, but the ceiling a platform
enforces is over the complete exported avatar: every mesh object, not the
subject alone. The rest-form plan once carried a "spare" figure derived
from the body mesh by itself, and the complete export counted more. So
the budget here takes the per-object counts a driver MEASURED on the
evaluated meshes of the file it has open, sums them, and reports the
spare against the ceiling it was given; it never reads a count from a
plan or a document.

`projected_triangles` is the arithmetic of a ONE-cut edge subdivision
over a face set whose every edge is cut (grid fill, no smoothing): a
triangle becomes four (+3), a quad becomes four quads (+6, one interior
vertex), and a face outside the set that shares k cut edges gains k
corners and so k triangles. A face set with larger polygons has no
closed-form count here and is refused; the driver measures after the
cut in every case and the projection only decides whether to START.
"""
from __future__ import annotations

ONE_CUT_EXTRA_TRIANGLES = {3: 3, 4: 6}


class BudgetError(ValueError):
    """The counts cannot yield a budget; nothing is assumed in their place."""


def triangle_budget(objects, ceiling) -> dict:
    """Sum measured per-object triangle counts against a ceiling.

    `objects` is a sequence of `{"name": str, "triangles": int}` (extra
    keys are carried through into `by_object`). Names must be unique --
    a duplicate means two counts for one object, which is a measurement
    error, not something to add up. Returns `total`, `ceiling`, `spare`
    (negative when over), `within` and `by_object` in the order given.
    """
    try:
        ceiling = int(ceiling)
    except (TypeError, ValueError):
        raise BudgetError(f"ceiling must be an integer, got {ceiling!r}")
    if ceiling <= 0:
        raise BudgetError(f"ceiling must be positive, got {ceiling}")
    by_object: dict = {}
    total = 0
    for item in objects:
        try:
            name = str(item["name"])
            tris = int(item["triangles"])
        except (KeyError, TypeError, ValueError) as e:
            raise BudgetError(f"object record lacks name/triangles: {item!r} ({e})")
        if tris < 0:
            raise BudgetError(f"{name}: negative triangle count {tris}")
        if name in by_object:
            raise BudgetError(f"object {name!r} is counted twice")
        by_object[name] = {k: v for k, v in item.items() if k != "name"}
        by_object[name]["triangles"] = tris
        total += tris
    return {"total": total, "ceiling": ceiling, "spare": ceiling - total,
            "within": total <= ceiling, "objects": len(by_object), "by_object": by_object}


def projected_triangles(current_total, core_faces_by_size, adjacent_cut_edges, cuts=1) -> dict:
    """Triangles after a one-cut subdivision of a face set, before it is made.

    `core_faces_by_size` maps polygon size -> count of faces in the set
    (every edge of every such face is cut); `adjacent_cut_edges` is the
    number of (face, edge) incidences where a face OUTSIDE the set shares
    a cut edge -- each adds one corner, hence one triangle, to that face.
    Only `cuts=1` has a closed form here; sizes other than 3 and 4 are
    refused rather than estimated.
    """
    if int(cuts) != 1:
        raise BudgetError(f"only a one-cut subdivision is projected here, got cuts={cuts}")
    current_total = int(current_total)
    adjacent_cut_edges = int(adjacent_cut_edges)
    if current_total < 0 or adjacent_cut_edges < 0:
        raise BudgetError("counts must be non-negative")
    added = 0
    faces = 0
    for size, count in dict(core_faces_by_size).items():
        size, count = int(size), int(count)
        if count < 0:
            raise BudgetError(f"negative face count for size {size}")
        if count == 0:
            continue
        if size not in ONE_CUT_EXTRA_TRIANGLES:
            raise BudgetError(f"{count} core faces have {size} corners; a one-cut projection "
                              f"is stated for sizes {sorted(ONE_CUT_EXTRA_TRIANGLES)} only")
        added += ONE_CUT_EXTRA_TRIANGLES[size] * count
        faces += count
    added += adjacent_cut_edges
    return {"current_total": current_total, "core_faces": faces,
            "core_faces_by_size": {int(k): int(v) for k, v in dict(core_faces_by_size).items()},
            "adjacent_cut_edges": adjacent_cut_edges, "added": added,
            "projected_total": current_total + added, "cuts": 1,
            "rule": "tri +3, quad +6 (grid fill), +1 per cut edge on a face outside the set"}
