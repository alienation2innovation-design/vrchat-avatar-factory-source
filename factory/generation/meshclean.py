"""AF-NEURAL lane C — measure the tearing, then remove only what is
provably loose.

    .glb  ->  components  ->  boundary loops  ->  wall thickness
          ->  ONE conservative cull  ->  before/after .glb

WHAT THIS MODULE IS FOR
    A neural candidate arrives shredded around the ears. Before anyone
    spends a wave repairing that, somebody has to answer which kind of
    damage it is:

      LOOSE   a shell that touches nothing. Deleting it is free and
              changes no surface anybody is judging.
      ATTACHED a flange that is part of the main surface. No cull can
              remove it; only better conditioning can stop it being
              generated.

    The split decides where the next wave spends. This module measures
    it and states the method; the cull is deliberately one small rule.

WHAT IT IS NOT
    It does not weld, remesh, decimate, smooth, fill holes, re-project
    or re-topologise, and it never moves a vertex. A culled mesh is a
    DIAGNOSTIC ARTIFACT: not a repaired mesh, not a candidate, not
    eligible for anything. Nothing here promotes or approves.

TWO CONNECTIVITY DEFINITIONS, AND WHY BOTH ARE REPORTED
    "How many components?" has two different answers and this project
    has already been bitten by the gap between them.

      VERTEX connectivity (`afgen_candidate_render._components`)
          faces joined when they share a vertex. Two shells pinched
          together at a single point are ONE component.
      MANIFOLD-EDGE adjacency (`manifold_shells` below)
          faces joined only across an edge shared by EXACTLY two
          faces. A non-manifold edge joins nothing, so the same
          pinched pair is TWO pieces.

    Neither is wrong. But a count quoted without its definition is not
    a measurement, and a cull rule that removes "components" must say
    which kind, because the two can differ by an order of magnitude on
    the same file.

    Only the VERTEX definition governs the cull here. A piece attached
    to the main surface by even one vertex is NOT loose, and deleting
    it would be a repair decision this lane is forbidden to make.

WATERTIGHT IS NOT "ONE SOLID"
    Inherited verbatim from the importer, because the tracked fixture
    is built to catch exactly this: it is FOUR components while every
    edge is shared by exactly two faces, so `is_watertight` is True.
    Component count and watertightness are two different questions.

WALL THICKNESS, AND THE CONFOUND IT CANNOT REMOVE
    An attached flange on a marching-cubes surface has NO boundary
    loop -- the surface is closed, it simply doubles back on itself.
    So `boundary_loops` alone will report zero flange area on a closed
    candidate, which reads as "all the damage is loose" and is wrong.
    `wall_thickness` covers that case: it finds, for each face, the
    nearest oppositely-facing surface behind it, which is the local
    wall thickness.

    It CANNOT distinguish a ragged membrane from legitimately thin
    anatomy -- an ear pinna is also a thin wall. Thin-sheet area is
    therefore reported as an UPPER BOUND on attached flange area, and
    every number derived from it inherits that bound. Stating this is
    not a hedge; a number without its method is not a measurement.

UNITS
    Every length in the report is metres or mm in the factory world
    frame, reached through `afgen_candidate_render.normalize`. For a
    head-only candidate that frame's SCALE is an assumption (the
    procedural head datum), never a measurement of the candidate, and
    the report says so on every record. Area FRACTIONS are
    scale-invariant and carry no such assumption, which is why the
    headline split is stated as a fraction.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT),
           str(REPO_ROOT / "blender_scripts" / "authoring")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import afgen_candidate_render as acr  # noqa: E402

MESHCLEAN_VERSION = "afgen-meshclean-0.1.0"

APPROVES = ("NOTHING. A culled mesh is a DIAGNOSTIC ARTIFACT: not a "
            "repaired mesh, not a candidate, not eligible for "
            "promotion or for a visual gate.")

# ---------------------------------------------------------------------
# Thresholds. Every one of them is stated, with the reason for its
# value, because a threshold whose value is not justified is a guess
# wearing a constant's name.
# ---------------------------------------------------------------------

#: A component is culled when its surface area is below this fraction
#: of the LARGEST component's surface area.
#:
#: Why 0.005. The tracked fixture's smallest legitimate part -- an ear
#: plate that must never be culled -- is 8.9% of its largest component
#: by area. Real debris measured on a neural candidate tops out at
#: 0.056%. Those two populations are separated by a factor of ~160, and
#: 0.5% sits inside that gap: ~18x below the smallest thing known to be
#: anatomy and ~9x above the largest thing known to be debris. It is
#: chosen to be WRONG-SAFE, not tight: widening it toward the fixture's
#: ears is how a cull quietly deletes an ear tip.
DEFAULT_CULL_AREA_FRACTION = 0.005

#: A component that passes the area test is STILL KEPT, and flagged
#: AMBIGUOUS, if its longest bounding-box extent exceeds this fraction
#: of the whole mesh's longest extent. A large, thin, low-area part is
#: exactly what a torn ear looks like, and the instruction when the
#: rule reaches something that is not obviously debris is to report the
#: ambiguity, never to widen the rule.
DEFAULT_AMBIGUITY_EXTENT_FRACTION = 0.05

#: A wall thinner than this fraction of the mesh's longest bounding-box
#: extent counts as a THIN SHEET. Expressed as a fraction so it is
#: scale-invariant and provider-neutral: on a head roughly 0.46 m tall
#: it is ~4.6 mm, which is a membrane rather than a face.
DEFAULT_WALL_FRACTION = 0.01

#: Two faces are "back to back" when their normals are at least this
#: antiparallel, and the partner lies at least this far along the
#: query's own inward normal. Both guard against calling a merely
#: NEARBY face -- a fold, a neighbouring ridge -- the other side of a
#: wall.
WALL_ANTIPARALLEL = -0.7
WALL_ALONG_NORMAL = 0.7

#: Faces per chunk in the thickness search. Bounds peak memory; it
#: changes runtime only, never a result.
WALL_CHUNK = 8192

#: The z-bands of the head frame, as FRACTIONS of the candidate's own
#: height above its lowest point. This is a STATED PARTITION OF A
#: BOUNDING BOX, not measured anatomy: no landmark is detected, and the
#: names are a reading aid so a report can say "near the ear root"
#: instead of "at z=0.62". They are named as such everywhere.
REGION_BANDS = (
    ("neck_cut", 0.00, 0.12),
    ("lower_head", 0.12, 0.30),
    ("mid_head", 0.30, 0.55),
    ("upper_head", 0.55, 0.78),
    ("crown", 0.78, 1.01),
)

#: Overlapping TAGS, deliberately not a partition, layered over the
#: bands above.
EAR_BAND_LATERAL_SHARE = 0.60
EAR_BAND_MIN_HEIGHT = 0.45


class MeshCleanError(RuntimeError):
    """Refused rather than limped through."""


# =====================================================================
# 1. Primitive measurements
# =====================================================================


def face_areas(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Triangle areas. A degenerate triangle is exactly 0.0, not NaN."""
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def face_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit face normals from winding; a degenerate face gets zeros."""
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cross = np.cross(b - a, c - a)
    length = np.linalg.norm(cross, axis=1)
    out = np.zeros_like(cross)
    live = length > 0
    out[live] = cross[live] / length[live][:, None]
    return out


def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """Divergence-theorem volume.

    Meaningful only for a closed, coherently wound surface -- which is
    why `mesh_shape_report` reports the winding coherence beside it
    rather than leaving a reader to assume it.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _undirected_edges(faces: np.ndarray):
    """Sorted unique edges, plus the owning face of every half-edge."""
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    half = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                           faces[:, [2, 0]]], axis=0)
    owner = np.tile(np.arange(len(faces), dtype=np.int64), 3)
    flipped = half[:, 0] > half[:, 1]
    key = np.where(flipped[:, None], half[:, ::-1], half)
    uniq, inverse, counts = np.unique(key, axis=0, return_inverse=True,
                                      return_counts=True)
    return uniq, inverse.ravel(), counts, owner, flipped


def manifold_shells(faces: np.ndarray) -> dict:
    """Face components under MANIFOLD-EDGE adjacency, plus a degenerate
    census.

    This is the OTHER answer to "how many components", and it exists to
    be compared with the vertex-connectivity answer rather than to
    replace it. A generator's own record may quote either; when the two
    disagree the difference is itself the finding, and on real neural
    output the entire difference has been degenerate triangles hanging
    off non-manifold pinch points -- pieces with exactly zero area,
    which are not shells at all.
    """
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    count = len(faces)
    if not count:
        return {"shell_count": 0, "labels": np.zeros(0, dtype=np.int64)}
    _uniq, inverse, counts, owner, _flipped = _undirected_edges(faces)
    order = np.argsort(inverse, kind="stable")
    inverse_sorted, owner_sorted = inverse[order], owner[order]
    starts = np.searchsorted(inverse_sorted, np.arange(len(counts)))
    manifold = counts == 2
    pairs = np.stack([owner_sorted[starts[manifold]],
                      owner_sorted[starts[manifold] + 1]], axis=1)

    parent = np.arange(count, dtype=np.int64)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    for left, right in pairs:
        a, b = find(int(left)), find(int(right))
        if a != b:
            parent[b] = a
    labels = np.array([find(i) for i in range(count)], dtype=np.int64)
    ids = np.unique(labels)
    return {"shell_count": int(len(ids)), "labels": labels}


def degenerate_faces(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Indices of faces with exactly zero area."""
    return np.where(face_areas(verts, faces) == 0.0)[0]


# =====================================================================
# 2. Components, in the definition that governs the cull
# =====================================================================


def component_labels(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Vertex-connectivity labels, from the importer's own union-find.

    Deliberately delegated rather than re-derived: the importer already
    refuses non-mesh nodes, non-finite coordinates and mirrored
    transforms, and a second, subtly different implementation of the
    same idea is how two numbers start disagreeing in two reports.
    """
    return acr._components(len(np.asarray(verts)),
                           np.asarray(faces, dtype=np.int64).reshape(-1, 3))


def component_report(verts: np.ndarray, faces: np.ndarray, *,
                     labels: np.ndarray | None = None) -> list[dict]:
    """Per-component face/vertex count, AREA, bbox, centroid, closed.

    Ordered by surface area, descending, so index 0 is always the
    component the cull is forbidden to touch.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if labels is None:
        labels = component_labels(verts, faces)
    labels = np.asarray(labels, dtype=np.int64)
    if not len(faces):
        return []

    areas = face_areas(verts, faces)
    face_label = labels[faces[:, 0]]
    ids = np.unique(face_label)

    records = []
    for cid in ids:
        picked = face_label == cid
        sub = faces[picked]
        used = np.unique(sub)
        points = verts[used]
        _u, _i, counts, _o, _f = _undirected_edges(sub)
        boundary = int((counts == 1).sum())
        non_manifold = int((counts > 2).sum())
        records.append({
            "component_id": int(cid),
            "faces": int(picked.sum()),
            "vertices": int(len(used)),
            "surface_area": float(areas[picked].sum()),
            "bounds": [points.min(axis=0).tolist(),
                       points.max(axis=0).tolist()],
            "extents": (points.max(axis=0) - points.min(axis=0)).tolist(),
            "centroid": points.mean(axis=0).tolist(),
            "boundary_edges": boundary,
            "non_manifold_edges": non_manifold,
            "is_closed": bool(boundary == 0 and non_manifold == 0),
            "_face_mask": picked,
        })
    records.sort(key=lambda r: -r["surface_area"])
    for rank, record in enumerate(records):
        record["area_rank"] = rank
    return records


# =====================================================================
# 3. Boundary loops -- the flange signature the brief asked for, and
#    the reason it is not sufficient on its own
# =====================================================================


def boundary_loops(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Chains of boundary edges, with lengths and where they sit.

    A hole, or an attached flange with an open rim, appears here. A
    flange on a CLOSED surface does not appear here at all -- see
    `wall_thickness`. Reporting zero loops therefore means "no open
    rim", never "no flange", and the report says so.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if not len(faces):
        return {"loop_count": 0, "boundary_edges": 0, "loops": []}
    uniq, _inverse, counts, _owner, _flipped = _undirected_edges(faces)
    edges = uniq[counts == 1]
    if not len(edges):
        return {"loop_count": 0, "boundary_edges": 0, "loops": [],
                "note": "no boundary edge exists, so this mesh has no "
                        "OPEN rim. That is not the same as having no "
                        "attached flange: a flange on a closed surface "
                        "carries no boundary and is invisible here."}

    adjacency: dict[int, list[int]] = {}
    for a, b in edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))

    remaining = {(int(min(a, b)), int(max(a, b))) for a, b in edges}
    loops = []
    while remaining:
        start, node = next(iter(remaining))
        chain = [start, node]
        remaining.discard((min(start, node), max(start, node)))
        simple = True
        while True:
            options = [n for n in adjacency[chain[-1]]
                       if (min(chain[-1], n), max(chain[-1], n))
                       in remaining]
            if not options:
                break
            if len(options) > 1:
                simple = False
            nxt = min(options)
            remaining.discard((min(chain[-1], nxt), max(chain[-1], nxt)))
            chain.append(nxt)
            if nxt == start:
                break
        points = verts[np.array(chain, dtype=np.int64)]
        length = float(np.linalg.norm(np.diff(points, axis=0),
                                      axis=1).sum())
        loops.append({
            "edges": len(chain) - 1,
            "length": length,
            "closed": bool(chain[0] == chain[-1]),
            "simple": bool(simple),
            "centroid": points.mean(axis=0).tolist(),
            "bounds": [points.min(axis=0).tolist(),
                       points.max(axis=0).tolist()],
        })
    loops.sort(key=lambda r: -r["length"])
    return {"loop_count": len(loops),
            "boundary_edges": int(len(edges)),
            "total_length": float(sum(r["length"] for r in loops)),
            "loops": loops}


# =====================================================================
# 4. Wall thickness -- the flange signature that survives a closed
#    surface
# =====================================================================


def wall_thickness(verts: np.ndarray, faces: np.ndarray, *,
                   max_thickness: float,
                   antiparallel: float = WALL_ANTIPARALLEL,
                   along_normal: float = WALL_ALONG_NORMAL,
                   chunk: int = WALL_CHUNK) -> np.ndarray:
    """Per-face distance to the nearest surface directly BEHIND it.

    For face `f` with outward normal `n`, searches for a face `g` whose
    normal is antiparallel to `n` and whose centroid lies behind `f`
    along `-n`, within `max_thickness`. The smallest such distance is
    the local wall thickness. `inf` where no partner exists, which is
    the honest value for "thicker than we looked", never a filled-in
    guess.

    Deterministic: a uniform grid and an exact minimum, no sampling and
    no random draw. `chunk` bounds memory and changes nothing else.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if max_thickness <= 0:
        raise MeshCleanError(
            f"max_thickness must be positive, got {max_thickness!r}")
    out = np.full(len(faces), np.inf, dtype=np.float64)
    if not len(faces):
        return out

    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    centroids = ((a + b + c) / 3.0)
    normals = face_normals(verts, faces)

    cell = np.floor(centroids / max_thickness).astype(np.int64)
    base = cell.min(axis=0)
    span = (cell.max(axis=0) - base + 3).astype(np.int64)
    key = ((cell[:, 0] - base[0]) * span[1] * span[2]
           + (cell[:, 1] - base[1]) * span[2]
           + (cell[:, 2] - base[2]))
    order = np.argsort(key, kind="stable")
    unique_key, start, count = np.unique(key[order], return_index=True,
                                         return_counts=True)

    offsets = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1)
                        for k in (-1, 0, 1)], dtype=np.int64)
    offset_key = (offsets[:, 0] * span[1] * span[2]
                  + offsets[:, 1] * span[2] + offsets[:, 2])

    for low in range(0, len(faces), max(int(chunk), 1)):
        high = min(low + max(int(chunk), 1), len(faces))
        query = np.arange(low, high)
        wanted = key[query][:, None] + offset_key[None, :]
        position = np.clip(np.searchsorted(unique_key, wanted),
                           0, len(unique_key) - 1)
        found = unique_key[position] == wanted
        bucket = np.where(found, count[position], 0).ravel()
        total = int(bucket.sum())
        if not total:
            continue
        source = np.repeat(np.repeat(query, len(offsets)), bucket)
        offset_in = (np.arange(total)
                     - np.repeat(np.cumsum(bucket) - bucket, bucket))
        target = order[np.repeat(start[position].ravel(), bucket)
                       + offset_in]

        keep = target != source
        source, target = source[keep], target[keep]
        delta = centroids[target] - centroids[source]
        distance = np.linalg.norm(delta, axis=1)
        keep = (distance > 0) & (distance <= max_thickness)
        source, target = source[keep], target[keep]
        delta, distance = delta[keep], distance[keep]
        facing = np.einsum("ij,ij->i", normals[source], normals[target])
        behind = -np.einsum("ij,ij->i", delta, normals[source]) / distance
        keep = (facing < antiparallel) & (behind >= along_normal)
        if keep.any():
            np.minimum.at(out, source[keep], distance[keep])
    return out


def thin_sheet_report(verts: np.ndarray, faces: np.ndarray, *,
                      max_thickness: float,
                      chunk: int = WALL_CHUNK) -> dict:
    """Thin-sheet area, and the global proxy that corroborates it.

    `mean_wall_from_volume` is `2V/A`, which for a closed thin shell IS
    its mean wall thickness and needs no neighbour search at all. It is
    computed independently of the per-face measurement precisely so the
    two can disagree in public: agreement is evidence, and a silent
    single method is not.
    """
    areas = face_areas(verts, faces)
    total = float(areas.sum())
    thickness = wall_thickness(verts, faces, max_thickness=max_thickness,
                               chunk=chunk)
    thin = np.isfinite(thickness)
    volume = signed_volume(verts, faces)
    proxy = (2.0 * volume / total) if total > 0 else float("nan")
    measured = thickness[thin]
    return {
        "max_thickness_searched": float(max_thickness),
        "total_area": total,
        "thin_area": float(areas[thin].sum()),
        "thin_area_fraction": (float(areas[thin].sum() / total)
                               if total > 0 else None),
        "thin_faces": int(thin.sum()),
        "face_count": int(len(faces)),
        "median_thickness": (float(np.median(measured))
                             if measured.size else None),
        "min_thickness": float(measured.min()) if measured.size else None,
        "signed_volume": volume,
        "mean_wall_from_volume": float(proxy),
        "corroboration":
            "`mean_wall_from_volume` is 2V/A, an INDEPENDENT global "
            "estimate of mean wall thickness that uses no neighbour "
            "search. It is valid only for a closed, coherently wound "
            "surface; compare it with `median_thickness` before "
            "trusting either.",
        "upper_bound_note":
            "THIN IS NOT THE SAME AS TORN. This measure cannot "
            "distinguish a ragged membrane from legitimately thin "
            "anatomy -- an ear pinna is also a thin wall -- so "
            "`thin_area` is an UPPER BOUND on attached flange area, "
            "and every figure derived from it inherits that bound.",
        "_thickness": thickness,
        "_thin": thin,
    }


# =====================================================================
# 5. Where a thing sits, in the head's own frame
# =====================================================================


def place_in_head_frame(verts: np.ndarray, faces: np.ndarray, *,
                        labels: np.ndarray | None = None,
                        stated_front: str | None = None,
                        stated_up: str | None = None) -> dict:
    """The candidate carried into the factory world frame.

    Delegates entirely to the importer's `normalize`. When that refuses
    -- and on real neural output it does refuse without operator-stated
    axes -- this returns `world=None` and the refusal, and every
    downstream region name becomes UNKNOWN rather than a guess.
    """
    placement = acr.normalize(verts, faces, labels=labels,
                              stated_front=stated_front,
                              stated_up=stated_up)
    if placement.get("matrix") is None:
        return {"world": None, "placement": placement,
                "refused": placement.get("refused",
                                         "orientation unresolved")}
    world = acr.apply_transform(verts, placement["matrix"])
    return {"world": world, "placement": placement, "refused": None}


def region_of(world_points: np.ndarray, world_verts: np.ndarray) -> dict:
    """Stated bounding-box bands of the head frame, as boolean masks.

    NOT measured anatomy. No landmark is detected here; these are
    fractions of the candidate's own height and half-width, named so a
    report can say "in the ear band" instead of "at z = 0.62". The
    z-bands partition; `ear_band` and `anterior` are OVERLAPPING TAGS
    laid over them.
    """
    world_points = np.asarray(world_points, dtype=np.float64)
    world_verts = np.asarray(world_verts, dtype=np.float64)
    low = world_verts.min(axis=0)
    high = world_verts.max(axis=0)
    height = float(high[2] - low[2]) or 1.0
    half_width = max(float(np.abs(world_verts[:, 0]).max()), 1e-12)
    share = (world_points[:, 2] - low[2]) / height

    masks = {}
    for name, lo, hi in REGION_BANDS:
        masks[name] = (share >= lo) & (share < hi)
    lateral = np.abs(world_points[:, 0]) / half_width
    masks["ear_band"] = ((lateral > EAR_BAND_LATERAL_SHARE)
                         & (share > EAR_BAND_MIN_HEIGHT))
    masks["anterior"] = world_points[:, 1] < 0.5 * (low[1] + high[1])
    return masks


# =====================================================================
# 6. The cull -- one rule, stated, conservative, reversible
# =====================================================================


def cull_loose_shells(verts: np.ndarray, faces: np.ndarray, *,
                      labels: np.ndarray | None = None,
                      area_fraction: float = DEFAULT_CULL_AREA_FRACTION,
                      ambiguity_extent_fraction: float =
                      DEFAULT_AMBIGUITY_EXTENT_FRACTION) -> dict:
    """Drop VERTEX-connectivity components below `area_fraction` of the
    largest component's surface area.

    THE WHOLE RULE, in one sentence, so it can be argued with:

        a component is removed only if it shares no vertex with any
        other component, its surface area is under 0.5% of the largest
        component's, and its longest extent is under 5% of the mesh's.

    Properties this guarantees, each of which has a test:

      * the largest component is never touched;
      * a component that is small in AREA but large in EXTENT is KEPT
        and flagged AMBIGUOUS -- a torn ear is small in area, and
        widening the rule to catch it is how a cull deletes an ear tip;
      * it is idempotent, because the surviving largest component's
        area is unchanged by the removal, so the threshold is the same
        on the second pass;
      * no vertex moves, so before and after differ only by whole
        removed components.

    Vertices unreferenced after removal are dropped, which is what
    makes the operation a fixed point rather than merely stable.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if labels is None:
        labels = component_labels(verts, faces)
    records = component_report(verts, faces, labels=labels)
    if not records:
        raise MeshCleanError("cannot cull a mesh with no faces")

    largest = records[0]
    threshold = area_fraction * largest["surface_area"]
    mesh_extent = float((verts.max(axis=0) - verts.min(axis=0)).max())
    extent_limit = ambiguity_extent_fraction * mesh_extent

    removed, kept, ambiguous = [], [], []
    drop = np.zeros(len(faces), dtype=bool)
    for record in records:
        summary = {k: v for k, v in record.items()
                   if not k.startswith("_")}
        if record["area_rank"] == 0:
            summary["decision"] = "KEPT: largest component, never culled"
            kept.append(summary)
            continue
        if record["surface_area"] >= threshold:
            summary["decision"] = (
                f"KEPT: surface area {record['surface_area']:.9g} is at "
                f"or above the threshold {threshold:.9g}")
            kept.append(summary)
            continue
        longest = float(max(record["extents"]))
        if longest > extent_limit:
            summary["decision"] = (
                f"KEPT and flagged AMBIGUOUS: area {record['surface_area']:.9g} "
                f"is below the threshold, but its longest extent "
                f"{longest:.9g} exceeds {extent_limit:.9g} "
                f"({ambiguity_extent_fraction:.1%} of the mesh's "
                f"{mesh_extent:.9g}). Large and thin is what a torn ear "
                f"looks like. The rule is NOT widened; the ambiguity is "
                f"reported and the component is retained.")
            summary["ambiguous"] = True
            ambiguous.append(summary)
            kept.append(summary)
            continue
        summary["decision"] = (
            f"REMOVED: surface area {record['surface_area']:.9g} is "
            f"{record['surface_area'] / largest['surface_area']:.3e} of "
            f"the largest component's, below {area_fraction:.4g}, and "
            f"its longest extent {longest:.9g} is within "
            f"{extent_limit:.9g}")
        removed.append(summary)
        drop |= record["_face_mask"]

    keep_faces = faces[~drop]
    used = np.unique(keep_faces) if len(keep_faces) else np.array([], int)
    remap = np.full(len(verts), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    out_verts = verts[used]
    out_faces = remap[keep_faces] if len(keep_faces) else keep_faces

    removed_area = float(sum(r["surface_area"] for r in removed))
    return {
        "rule": (
            "remove a VERTEX-CONNECTIVITY component whose surface area "
            f"is below {area_fraction:.4g} of the largest component's, "
            f"unless its longest extent exceeds "
            f"{ambiguity_extent_fraction:.4g} of the mesh's longest "
            f"extent, in which case it is KEPT and flagged AMBIGUOUS."),
        "area_fraction": float(area_fraction),
        "ambiguity_extent_fraction": float(ambiguity_extent_fraction),
        "largest_component_area": float(largest["surface_area"]),
        "area_threshold": float(threshold),
        "extent_limit": float(extent_limit),
        "components_before": len(records),
        "components_removed": len(removed),
        "components_kept": len(kept),
        "removed_area": removed_area,
        "removed_area_fraction": (
            removed_area / float(face_areas(verts, faces).sum())
            if len(faces) else 0.0),
        "removed_vertices": int(len(verts) - len(used)),
        "removed_faces": int(len(faces) - len(keep_faces)),
        "removed": removed,
        "ambiguous": ambiguous,
        "kept": kept,
        "verts": out_verts,
        "faces": out_faces,
        "approves": APPROVES,
    }


# =====================================================================
# 7. GLB out -- so the cull is reversible by inspection, not by trust
# =====================================================================

_COMPONENT_FLOAT = 5126
_COMPONENT_UINT = 5125
_MODE_TRIANGLES = 4


def write_glb(path, verts: np.ndarray, faces: np.ndarray, *,
              axis_convention: str = "BLENDER",
              name: str = "mesh") -> Path:
    """A minimal, deterministic GLB that `read_glb` reads back exactly.

    Positions are float32, which is glTF's own POSITION type, so a mesh
    that came from a glTF round-trips bit-exactly rather than
    approximately. `axis_convention` mirrors the reader's: "BLENDER"
    means the verts handed in are in Blender's +Z-up frame and will be
    converted back on the way out.
    """
    if axis_convention not in ("BLENDER", "RAW"):
        raise MeshCleanError(
            f"unknown axis_convention {axis_convention!r}")
    path = Path(path)
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if not len(verts):
        raise MeshCleanError("refusing to write a GLB with no vertices")
    if faces.size and (faces.max() >= len(verts) or faces.min() < 0):
        raise MeshCleanError("an index points outside the vertex array")

    out = verts
    if axis_convention == "BLENDER":
        out = verts @ np.linalg.inv(acr.GLTF_TO_BLENDER[:3, :3]).T
    positions = np.ascontiguousarray(out, dtype=np.float32)
    indices = np.ascontiguousarray(faces.ravel(), dtype=np.uint32)

    pos_bytes = positions.tobytes()
    idx_bytes = indices.tobytes()
    pos_pad = (-len(pos_bytes)) % 4
    buffer = pos_bytes + b"\x00" * pos_pad + idx_bytes
    buffer += b"\x00" * ((-len(buffer)) % 4)

    document = {
        "asset": {"version": "2.0", "generator": MESHCLEAN_VERSION},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": name}],
        "meshes": [{"name": name, "primitives": [
            {"attributes": {"POSITION": 0}, "indices": 1,
             "mode": _MODE_TRIANGLES}]}],
        "buffers": [{"byteLength": len(buffer)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0,
             "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes) + pos_pad,
             "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": _COMPONENT_FLOAT,
             "count": int(len(positions)), "type": "VEC3",
             "min": positions.min(axis=0).astype(float).tolist(),
             "max": positions.max(axis=0).astype(float).tolist()},
            {"bufferView": 1, "componentType": _COMPONENT_UINT,
             "count": int(indices.size), "type": "SCALAR"},
        ],
    }
    json_bytes = json.dumps(document, separators=(",", ":"),
                            sort_keys=True).encode("utf-8")
    json_bytes += b" " * ((-len(json_bytes)) % 4)

    chunks = (struct.pack("<I", len(json_bytes)) + b"JSON" + json_bytes
              + struct.pack("<I", len(buffer)) + b"BIN\x00" + buffer)
    header = struct.pack("<4sII", b"glTF", 2, 12 + len(chunks))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + chunks)
    return path


# =====================================================================
# 8. The whole measurement for one mesh
# =====================================================================


def analyse(glb_path, *, stated_front: str | None = None,
            stated_up: str | None = None,
            wall_fraction: float = DEFAULT_WALL_FRACTION,
            area_fraction: float = DEFAULT_CULL_AREA_FRACTION,
            ambiguity_extent_fraction: float =
            DEFAULT_AMBIGUITY_EXTENT_FRACTION,
            chunk: int = WALL_CHUNK,
            measure_thickness: bool = True) -> dict:
    """Measure one candidate, then cull it. Measurement first, always.

    `stated_front` / `stated_up` are OPERATOR STATEMENTS passed through
    to the importer, recorded as such, and they downgrade the frame's
    confidence to ESTIMATED. They are not measurements and the report
    never presents them as any.
    """
    from factory.rc1.contracts import file_digest

    glb_path = Path(glb_path)
    loaded = acr.load_candidate(glb_path)
    verts, faces = loaded["verts"], loaded["faces"]
    labels = loaded["component_labels"]

    inspection = dict(loaded["inspection"])
    inspection.pop("labels", None)
    components = component_report(verts, faces, labels=labels)
    shells = manifold_shells(faces)
    degenerate = degenerate_faces(verts, faces)

    shell_labels = shells["labels"]
    if len(shell_labels):
        ids, inverse = np.unique(shell_labels, return_inverse=True)
        biggest = ids[np.argmax(np.bincount(inverse))]
        outside = np.where(shell_labels != biggest)[0]
    else:
        outside = np.array([], dtype=np.int64)
    areas = face_areas(verts, faces)

    largest_mask = components[0]["_face_mask"]
    loops = boundary_loops(verts, faces[largest_mask])

    extent = float((verts.max(axis=0) - verts.min(axis=0)).max())
    thin = None
    if measure_thickness:
        thin = thin_sheet_report(verts, faces,
                                 max_thickness=wall_fraction * extent,
                                 chunk=chunk)

    frame = place_in_head_frame(verts, faces, labels=labels,
                                stated_front=stated_front,
                                stated_up=stated_up)
    regions = None
    if frame["world"] is not None:
        world = frame["world"]
        a, b, c = (world[faces[:, 0]], world[faces[:, 1]],
                   world[faces[:, 2]])
        centroids = (a + b + c) / 3.0
        world_areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        masks = region_of(centroids, world)
        thin_mask = thin["_thin"] if thin is not None else None
        regions = {"units": "mm^2 in the factory world frame",
                   "scale_is_an_assumption":
                       frame["placement"].get("scale_basis"),
                   "bands_are": "a STATED partition of the bounding "
                                "box, NOT measured anatomy",
                   "bands": {}}
        for name, mask in masks.items():
            entry = {"area_mm2": float(world_areas[mask].sum() * 1e6),
                     "faces": int(mask.sum())}
            if thin_mask is not None:
                sel = mask & thin_mask
                entry["thin_area_mm2"] = float(
                    world_areas[sel].sum() * 1e6)
                entry["thin_share"] = (
                    float(world_areas[sel].sum()
                          / world_areas[mask].sum())
                    if world_areas[mask].sum() > 0 else None)
            regions["bands"][name] = entry

    cull = cull_loose_shells(
        verts, faces, labels=labels, area_fraction=area_fraction,
        ambiguity_extent_fraction=ambiguity_extent_fraction)

    loose_area = cull["removed_area"]
    flange_area = float(loops.get("total_length", 0.0))
    record = {
        "meshclean_version": MESHCLEAN_VERSION,
        "source": str(glb_path),
        "source_sha256": file_digest(glb_path),
        "source_bytes": glb_path.stat().st_size,
        "generator_string": loaded["generator"],
        "axis_convention": loaded["axis_convention"],
        "dropped_primitives": loaded["dropped"],
        "non_mesh_nodes": loaded["non_mesh_nodes"],
        "inspection": inspection,
        "connectivity": {
            "vertex_components": len(components),
            "manifold_edge_shells": shells["shell_count"],
            "definitions_differ": bool(
                len(components) != shells["shell_count"]),
            "faces_outside_largest_manifold_shell": int(len(outside)),
            "area_outside_largest_manifold_shell": float(
                areas[outside].sum()),
            "degenerate_faces": int(len(degenerate)),
            "degenerate_face_indices": degenerate.tolist()[:64],
            "note":
                "When these two counts differ, read the area and the "
                "degenerate count before believing either. A pile of "
                "zero-area triangles at a non-manifold pinch point "
                "raises the MANIFOLD-EDGE count without there being "
                "any additional shell.",
        },
        "components": [{k: v for k, v in r.items()
                        if not k.startswith("_")} for r in components],
        "largest_component_boundary_loops": loops,
        "thin_sheet": ({k: v for k, v in thin.items()
                        if not k.startswith("_")}
                       if thin is not None else None),
        "head_frame": {
            "resolved": frame["world"] is not None,
            "refused": frame["refused"],
            "stated_front": stated_front,
            "stated_up": stated_up,
            "operator_statement_note":
                "stated_front/stated_up are OPERATOR STATEMENTS, not "
                "measurements. They downgrade the frame to ESTIMATED "
                "and the report says so rather than presenting the "
                "resulting coordinates as measured.",
            "confidence": frame["placement"].get(
                "normalization_confidence"),
            "scale": frame["placement"].get("scale"),
            "scale_basis": frame["placement"].get("scale_basis"),
            "world_bounds": frame["placement"].get("world_bounds"),
            "source_axes": frame["placement"].get("source_axes"),
        },
        "regions": regions,
        "cull": {k: v for k, v in cull.items()
                 if k not in ("verts", "faces")},
        "loose_vs_attached": _split(loose_area, loops, thin, areas),
        "approves": APPROVES,
    }
    return {"record": record, "verts": verts, "faces": faces,
            "cull_verts": cull["verts"], "cull_faces": cull["faces"],
            "flange_length": flange_area}


def _split(loose_area: float, loops: dict, thin: dict | None,
           areas: np.ndarray) -> dict:
    """The headline number, stated with its method and its uncertainty.

    Refuses to produce a fraction out of 0/0. When neither signature
    fires the answer is UNDEFINED and says why -- a lane that returns
    1.0 there has reported "all the damage is loose" on the strength of
    having measured nothing.
    """
    total = float(areas.sum())
    attached_upper = (float(thin["thin_area"]) if thin is not None
                      else None)
    out = {
        "loose_shell_area": loose_area,
        "loose_shell_area_fraction_of_surface": (loose_area / total
                                                 if total else None),
        "open_rim_loops_on_main_shell": loops.get("loop_count", 0),
        "open_rim_total_length": loops.get("total_length", 0.0),
        "attached_thin_sheet_area_UPPER_BOUND": attached_upper,
        "method": (
            "LOOSE = the surface area the cull rule removes, i.e. "
            "vertex-connectivity components sharing no vertex with the "
            "rest of the mesh. This is EXACT: connectivity is a "
            "topological fact, not an estimate.\n"
            "ATTACHED was to be measured as boundary loops on the main "
            "shell. On a closed marching-cubes surface that signature "
            "returns ZERO, because a flange there has no open rim -- so "
            "loop count alone would report 'all the damage is loose' "
            "having measured none of it. Thin-sheet area is used "
            "instead, and it is an UPPER BOUND: it cannot separate a "
            "ragged membrane from a legitimately thin ear."),
        "uncertainty": (
            "LOOSE is exact. ATTACHED is an upper bound, so the loose "
            "FRACTION below is a LOWER BOUND on the true loose share. "
            "That direction is the useful one: if the lower bound is "
            "already near zero, culling cannot be the answer no matter "
            "how the upper bound is tightened."),
    }
    if attached_upper is None:
        out["loose_fraction_lower_bound"] = None
        out["verdict"] = "UNKNOWN: thickness was not measured"
        return out
    denominator = loose_area + attached_upper
    if denominator <= 0:
        out["loose_fraction_lower_bound"] = None
        out["verdict"] = (
            "UNDEFINED: neither signature fired. Both the loose area "
            "and the attached upper bound are zero, so there is no "
            "shredding to attribute and no fraction to state. This is "
            "reported as UNDEFINED rather than as 1.0 or 0.0, either "
            "of which would be a number invented to fill a slot.")
        return out
    out["loose_fraction_lower_bound"] = loose_area / denominator
    return out


# =====================================================================
# 8b. The generation-time solidity gate
# =====================================================================
#
# N3 exists because this measurement arrived AFTER five candidates had
# been generated, boarded and looked at. `analyse` above is the full
# post-hoc study: it culls, it writes meshes, it takes ~80 s on a
# 1.09 M-triangle candidate. Nothing below changes any number it
# produces -- `solidity_gate` calls the SAME primitives -- but it is
# shaped to be called by a sweep the moment a `.glb` is written, and it
# can be called in a mode that does no neighbour search at all.
#
# THE FREE SEPARATOR
#     `2V/A` needs no neighbour search, no cull and no frame. Over the
#     seven meshes this project has produced it separates the one solid
#     (38.5 mm) from every membrane (2.68-3.20 mm) by a factor of 12.
#     It is FREE, so there is no excuse for a sweep not to carry it.
#
# WHY `median_thickness` IS STILL RETURNED BESIDE IT
#     `2V/A` is a volume identity. It is meaningful ONLY for a closed,
#     coherently wound surface, and it is silently wrong -- not absent,
#     WRONG -- when the surface is open or inconsistently wound. The
#     per-face measurement is independent and does not need closure, so
#     the two are reported together and their disagreement is a
#     result. A single number here, trusted alone, is how a sweep
#     reports a solid that is not one.

SOLIDITY_GATE_VERSION = "afgen-solidity-gate-0.1.0"

#: The two connectivity definitions, spelled out so a count can never
#: travel without the definition that produced it. N2 quoted "11
#: components" without one and it read as ten loose shells that do not
#: exist.
CONNECTIVITY_DEFINITIONS = {
    "VERTEX_CONNECTIVITY":
        "faces are joined when they SHARE A VERTEX. Two shells pinched "
        "together at a single point are ONE component. This is the "
        "definition -- and the only definition -- that governs the "
        "cull, because a piece attached by even one vertex is not "
        "loose.",
    "MANIFOLD_EDGE_ADJACENCY":
        "faces are joined only across an edge shared by EXACTLY two "
        "faces. A non-manifold edge joins nothing, so the same pinched "
        "pair is TWO pieces. On real neural output the entire gap "
        "between the two counts has been degenerate triangles hanging "
        "off non-manifold pinch points -- pieces of exactly zero area, "
        "which are not shells at all.",
}

FREE_MEASURES = ("mean_wall_from_volume", "signed_volume", "total_area",
                 "vertex_components", "manifold_edge_shells",
                 "boundary_edges", "non_manifold_edges",
                 "is_watertight", "degenerate_faces")

NEIGHBOUR_SEARCH_MEASURES = ("thin_area_fraction", "thin_area",
                             "median_thickness", "min_thickness")


def solidity_gate(source=None, *, verts: np.ndarray | None = None,
                  faces: np.ndarray | None = None,
                  labels: np.ndarray | None = None,
                  wall_fraction: float = DEFAULT_WALL_FRACTION,
                  measure_thickness: bool = True,
                  chunk: int = WALL_CHUNK,
                  stated_front: str | None = None,
                  stated_up: str | None = None,
                  thin_report: dict | None = None) -> dict:
    """The cheap classifier a sweep can run on a freshly written `.glb`.

    `source` may be a path (it is hashed and recorded) or omitted in
    favour of `verts`/`faces` already in memory. With
    `measure_thickness=False` NOTHING here performs a neighbour search
    and the whole call is a handful of vectorised passes; the
    per-face figures then come back as `None` WITH A REASON, never as
    zero, because a slot filled with a convenient number is the exact
    failure this milestone is built to avoid.

    `thin_report` lets a caller that has ALREADY run
    `thin_sheet_report` on this exact mesh hand it in rather than pay
    for a second neighbour search. It is checked against the face
    count and refused on a mismatch: sharing a measurement is a saving,
    sharing the WRONG measurement is a corrupted report.

    Approves nothing, culls nothing, moves no vertex, writes no file.
    """
    from factory.rc1.contracts import file_digest

    record: dict = {
        "solidity_gate_version": SOLIDITY_GATE_VERSION,
        "meshclean_version": MESHCLEAN_VERSION,
        "approves": APPROVES,
    }
    if source is not None:
        source = Path(source)
        loaded = acr.load_candidate(source)
        verts, faces = loaded["verts"], loaded["faces"]
        labels = loaded["component_labels"]
        inspection = dict(loaded["inspection"])
        record.update({
            "source": str(source),
            "source_sha256": file_digest(source),
            "source_bytes": source.stat().st_size,
            "generator_string": loaded["generator"],
            "axis_convention": loaded["axis_convention"],
        })
    else:
        if verts is None or faces is None:
            raise MeshCleanError(
                "solidity_gate needs either a source path or both "
                "verts and faces")
        verts = np.asarray(verts, dtype=np.float64)
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        inspection = acr.inspect_mesh(verts, faces)
        labels = inspection.pop("labels")
        record["source"] = None
        record["source_sha256"] = None

    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    inspection.pop("labels", None)
    if not len(faces):
        raise MeshCleanError("refusing to gate a mesh with no faces")

    areas = face_areas(verts, faces)
    total_area = float(areas.sum())
    volume = signed_volume(verts, faces)
    shells = manifold_shells(faces)
    degenerate = degenerate_faces(verts, faces)
    extent = float((verts.max(axis=0) - verts.min(axis=0)).max())
    vertex_components = int(inspection["component_count"])

    proxy = (2.0 * volume / total_area) if total_area > 0 else None
    record["vertices"] = int(len(verts))
    record["faces"] = int(len(faces))
    record["longest_extent"] = extent
    record["total_area"] = total_area
    record["signed_volume"] = volume
    record["mean_wall_from_volume"] = proxy
    record["mean_wall_from_volume_is"] = (
        "2V/A, in the SOURCE file's own units. For a closed thin "
        "shell this IS the mean wall thickness, and it costs one pass "
        "over the faces -- no neighbour search, no cull, no frame.")
    record["mean_wall_from_volume_validity"] = {
        "requires": "a CLOSED, coherently wound surface",
        "is_watertight": bool(inspection["is_watertight"]),
        "boundary_edges": int(inspection["boundary_edges"]),
        "non_manifold_edges": int(inspection["non_manifold_edges"]),
        "note":
            "when the surface is not closed this identity is not "
            "absent, it is WRONG, and quietly so. Read it beside "
            "`median_thickness`, which needs no closure, before "
            "trusting either.",
    }

    record["connectivity"] = {
        "VERTEX_CONNECTIVITY": {
            "count": vertex_components,
            "definition": CONNECTIVITY_DEFINITIONS[
                "VERTEX_CONNECTIVITY"],
            "governs_the_cull": True,
        },
        "MANIFOLD_EDGE_ADJACENCY": {
            "count": int(shells["shell_count"]),
            "definition": CONNECTIVITY_DEFINITIONS[
                "MANIFOLD_EDGE_ADJACENCY"],
            "governs_the_cull": False,
        },
        "definitions_differ": bool(
            vertex_components != shells["shell_count"]),
        "component_vertex_counts":
            list(inspection["component_vertex_counts"]),
        "note":
            "a component count without its definition is not a "
            "measurement. Both are returned, each carrying its own "
            "definition, so neither can be quoted bare.",
    }
    record["boundary_edges"] = int(inspection["boundary_edges"])
    record["non_manifold_edges"] = int(inspection["non_manifold_edges"])
    record["is_watertight"] = bool(inspection["is_watertight"])
    record["watertight_note"] = inspection["watertight_note"]
    record["degenerate_faces"] = int(len(degenerate))
    record["edge_multiplicity_histogram"] = {
        str(k): int(v)
        for k, v in inspection["edge_multiplicity_histogram"].items()}

    record["wall_fraction"] = float(wall_fraction)
    record["wall_threshold"] = float(wall_fraction) * extent
    if measure_thickness:
        if thin_report is None:
            thin = thin_sheet_report(verts, faces,
                                     max_thickness=wall_fraction * extent,
                                     chunk=chunk)
        else:
            thin = thin_report
            if int(thin.get("face_count", -1)) != len(faces):
                raise MeshCleanError(
                    "the supplied thin_report was measured on "
                    f"{thin.get('face_count')} faces, not {len(faces)}. "
                    "Refusing to attach another mesh's thickness to "
                    "this record.")
            record["thin_report_supplied_by_caller"] = True
        record["thin_area"] = thin["thin_area"]
        record["thin_area_fraction"] = thin["thin_area_fraction"]
        record["thin_faces"] = thin["thin_faces"]
        record["median_thickness"] = thin["median_thickness"]
        record["min_thickness"] = thin["min_thickness"]
        record["neighbour_search_ran"] = True
    else:
        for key in NEIGHBOUR_SEARCH_MEASURES:
            record[key] = None
        record["thin_faces"] = None
        record["neighbour_search_ran"] = False
        record["thickness_not_measured_because"] = (
            "solidity_gate was called with measure_thickness=False, so "
            "no neighbour search ran. These fields are None, not 0.0: "
            "the thin area of a mesh nobody measured is UNKNOWN.")

    record["agreement"] = _gate_agreement(
        proxy, record.get("median_thickness"),
        record.get("thin_area_fraction"))
    record["free_measures"] = list(FREE_MEASURES)
    record["neighbour_search_measures"] = list(
        NEIGHBOUR_SEARCH_MEASURES)
    record["upper_bound_note"] = (
        "THIN IS NOT TORN. `thin_area_fraction` cannot separate a "
        "ragged membrane from a legitimately thin ear pinna, so "
        "attached area derived from it is an UPPER BOUND and any loose "
        "fraction derived beside it is a LOWER BOUND.")

    frame = place_in_head_frame(verts, faces, labels=labels,
                               stated_front=stated_front,
                               stated_up=stated_up)
    placement = frame["placement"]
    scale = placement.get("scale")
    record["world_frame"] = {
        "resolved": frame["world"] is not None,
        "refused": frame["refused"],
        "stated_front": stated_front,
        "stated_up": stated_up,
        "confidence": placement.get("normalization_confidence"),
        "scale": scale,
        "scale_basis": placement.get("scale_basis"),
        "operator_statement_note":
            "stated_front/stated_up are OPERATOR STATEMENTS. They "
            "downgrade the frame to ESTIMATED and are never presented "
            "as measurements of the candidate.",
    }
    if frame["world"] is not None and scale:
        record["mean_wall_from_volume_mm"] = (
            proxy * float(scale) * 1000.0 if proxy is not None else None)
        record["median_thickness_mm"] = (
            record["median_thickness"] * float(scale) * 1000.0
            if record.get("median_thickness") is not None else None)
        record["mm_are"] = (
            "SOURCE units multiplied by the frame's scale, whose basis "
            "is quoted above. For a head-only candidate that scale is "
            "a STATED ASSUMPTION (the procedural head datum), never a "
            "measurement of the candidate, so every mm figure inherits "
            "it. Area FRACTIONS carry no such assumption.")
    else:
        record["mean_wall_from_volume_mm"] = None
        record["median_thickness_mm"] = None
        record["mm_are"] = (
            "UNKNOWN: no world frame resolved, so there is no scale to "
            "convert with. The source-unit figures above stand on "
            "their own; a mm number is not invented to fill the slot.")
    return record


#: Below this thin-area fraction the two wall estimates are NOT
#: measuring the same population, and their ratio must not be read as
#: agreement or disagreement -- see `_gate_agreement`. Half is the
#: point at which the per-face median stops describing most of the
#: surface it is being compared against.
AGREEMENT_REQUIRES_THIN_FRACTION = 0.5


def _gate_agreement(proxy: float | None, median: float | None,
                    thin_fraction: float | None = None) -> dict:
    """How far apart the two independent wall estimates landed.

    Reported as a RATIO with both inputs beside it. Agreement is
    evidence that neither method is carrying the result alone;
    disagreement is a finding, not something to average away.

    WHEN THE RATIO MEANS NOTHING, AND WHY SAYING SO IS NOT A HEDGE
        `median_thickness` is the median over the faces that FOUND a
        partner inside the search radius -- one wall fraction of the
        longest extent. It is a CONDITIONAL median over the thin
        subset, and by construction it can never exceed that radius.

        On a membrane nearly every face qualifies, the subset IS the
        surface, and the two estimates are comparable. On a SOLID only
        the genuinely thin patches qualify, so the median describes
        those patches rather than the wall, and a large ratio is then
        EXPECTED rather than a conflict.

        This is not hypothetical. N1-B, the only solid this project has
        produced, measures 2V/A = 38.50 mm against a median of
        2.84 mm -- a ratio of 13.5 -- at a thin area fraction of 0.159.
        Reporting that as "the two methods disagree, so distrust the
        solid" would be exactly backwards. The verdict below is
        NOT_COMPARABLE, and it says why.
    """
    if proxy is None or median is None or median <= 0 or proxy <= 0:
        return {
            "ratio": None,
            "verdict": "UNKNOWN",
            "mean_wall_from_volume": proxy,
            "median_thickness": median,
            "thin_area_fraction": thin_fraction,
            "why": "one of the two estimates is missing or "
                   "non-positive, so there is nothing to compare. No "
                   "ratio is invented.",
            "not_an_aggregate":
                "there is no blended solidity number here and no PASS, "
                "in this branch or any other.",
        }
    ratio = float(proxy) / float(median)
    if (thin_fraction is not None
            and thin_fraction < AGREEMENT_REQUIRES_THIN_FRACTION):
        return {
            "ratio": ratio,
            "verdict": "NOT_COMPARABLE",
            "mean_wall_from_volume": float(proxy),
            "median_thickness": float(median),
            "thin_area_fraction": float(thin_fraction),
            "requires_thin_fraction": AGREEMENT_REQUIRES_THIN_FRACTION,
            "why":
                f"only {thin_fraction:.4f} of the surface was thin "
                f"enough to be measured per face, below the "
                f"{AGREEMENT_REQUIRES_THIN_FRACTION:.2f} at which the "
                f"two estimates describe the same population. "
                f"`median_thickness` is a CONDITIONAL median over the "
                f"thin subset and cannot exceed the search radius, so "
                f"the ratio {ratio:.4g} is the expected consequence of "
                f"a mostly SOLID mesh. It is neither agreement nor "
                f"disagreement and must not be read as either.",
            "median_is_conditional":
                "median_thickness is the median over the faces that "
                "found a partner within the search radius, not over "
                "the whole surface.",
            "not_an_aggregate":
                "this ratio is a comparison, not a blended score. "
                "There is no combined solidity number here and no "
                "PASS.",
        }
    return {
        "thin_area_fraction": thin_fraction,
        "median_is_conditional":
            "median_thickness is the median over the faces that found "
            "a partner within the search radius. Most of this surface "
            "is thin, so that subset is effectively the whole surface "
            "and the comparison below is meaningful.",
        "mean_wall_from_volume": float(proxy),
        "median_thickness": float(median),
        "ratio": ratio,
        "verdict": "AGREE" if 0.5 <= ratio <= 2.0 else "DISAGREE",
        "why": ("the two estimates are within a factor of two of each "
                "other, so neither is carrying the result alone"
                if 0.5 <= ratio <= 2.0 else
                "the two estimates differ by more than a factor of "
                "two. Read the closure record before believing "
                "either; 2V/A is silently wrong on an open surface."),
        "not_an_aggregate":
            "this ratio is a comparison, not a blended score. There "
            "is no combined solidity number here and no PASS.",
    }


# =====================================================================
# 9. CLI -- so the measurement is reproducible from tracked code
# =====================================================================


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AF-NEURAL lane C: measure loose vs attached, then "
                    "cull only what is provably loose. Approves "
                    "nothing.")
    parser.add_argument("glb", nargs="+",
                        help="candidate .glb path(s); paths are "
                             "arguments so no candidate location is "
                             "baked into tracked code")
    parser.add_argument("--label", action="append", default=None,
                        help="report label per input, in order")
    parser.add_argument("--out-dir", required=True)
    # Per input, because a stated axis that CONTRADICTS a measured one
    # is refused by the importer -- correctly. One mesh may need a
    # stated frame while another measures its own, so a single global
    # value cannot serve both. Use the `--stated-front=-y` form: a bare
    # `-y` is read by argparse as a flag. `none` means "state nothing".
    parser.add_argument("--stated-front", action="append", default=None)
    parser.add_argument("--stated-up", action="append", default=None)
    parser.add_argument("--wall-fraction", type=float,
                        default=DEFAULT_WALL_FRACTION)
    parser.add_argument("--area-fraction", type=float,
                        default=DEFAULT_CULL_AREA_FRACTION)
    parser.add_argument("--chunk", type=int, default=WALL_CHUNK,
                        help="thickness search chunk; bounds memory, "
                             "changes no result")
    parser.add_argument("--no-thickness", action="store_true")
    parser.add_argument("--no-meshes", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    mesh_dir = out_dir / "meshes"
    labels = args.label or [Path(p).stem for p in args.glb]
    if len(labels) != len(args.glb):
        parser.error("--label must be given once per input .glb")

    def _axes(values, flag):
        if values is None:
            return [None] * len(args.glb)
        if len(values) != len(args.glb):
            parser.error(f"{flag} must be given once per input .glb")
        return [None if v.lower() == "none" else v for v in values]

    fronts = _axes(args.stated_front, "--stated-front")
    ups = _axes(args.stated_up, "--stated-up")

    results = {}
    for label, path, front, up in zip(labels, args.glb, fronts, ups):
        outcome = analyse(path, stated_front=front, stated_up=up,
                          wall_fraction=args.wall_fraction,
                          area_fraction=args.area_fraction,
                          chunk=args.chunk,
                          measure_thickness=not args.no_thickness)
        if not args.no_meshes:
            from factory.rc1.contracts import file_digest
            # Both carry the SAME embedded mesh name, so identical
            # digests mean identical GEOMETRY. Naming them apart would
            # make every pair differ and quietly destroy the one signal
            # the pair exists to carry.
            before = write_glb(mesh_dir / f"{label}_before.glb",
                               outcome["verts"], outcome["faces"],
                               name=label)
            after = write_glb(mesh_dir / f"{label}_after.glb",
                              outcome["cull_verts"],
                              outcome["cull_faces"], name=label)
            outcome["record"]["meshes"] = {
                "before": str(before), "after": str(after),
                "before_sha256": file_digest(before),
                "after_sha256": file_digest(after),
                "identical": file_digest(before) == file_digest(after),
                "reversible":
                    "before and after are BOTH emitted and neither "
                    "overwrites an input. Identical digests mean the "
                    "cull removed nothing, which is a result.",
            }
        results[label] = outcome["record"]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "shell_report.json").write_text(
        json.dumps({"meshclean_version": MESHCLEAN_VERSION,
                    "approves": APPROVES,
                    "meshes": results}, indent=2, sort_keys=True),
        encoding="utf-8")
    return 0


if __name__ == "__main__":   # pragma: no cover - CLI
    raise SystemExit(main())
