"""Source-only detectors for Lord Z region parameter contracts.

The detectors return measurements, never candidate geometry.  Every reported
position is calculated from the currently resolved and registered source.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np


DETECTOR_VERSION = "lord-z-source-regions/1"
REGIONS = ("neck-shoulders", "head", "arms", "hands", "legs", "feet", "tail")


class RegionDetectionRefused(RuntimeError):
    pass


def _hash_array(value) -> str:
    array = np.ascontiguousarray(value)
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def _normalised_frame(vertices):
    points = np.asarray(vertices, float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 8:
        raise RegionDetectionRefused("source needs at least eight 3D vertices")
    low, high = points.min(0), points.max(0)
    span = high - low
    if np.any(span < 1e-4):
        raise RegionDetectionRefused("source has a degenerate spatial extent")
    centre = (low + high) * .5
    q = (points - low) / span
    radial_x = np.abs(points[:, 0] - centre[0]) / (span[0] * .5)
    return low, high, span, centre, q, radial_x


def region_vertex_mask(vertices, region: str):
    """Classify one anatomical region in a scale-independent source frame."""
    if region not in REGIONS:
        raise RegionDetectionRefused(f"unsupported region {region!r}")
    points = np.asarray(vertices, float)
    _low, _high, _span, _centre, q, rx = _normalised_frame(points)
    if region == "head":
        mask = q[:, 2] >= .79
    elif region == "neck-shoulders":
        mask = (q[:, 2] >= .64) & (q[:, 2] <= .84) & (rx <= .62)
    elif region == "arms":
        mask = (q[:, 2] >= .43) & (q[:, 2] <= .77) & (rx >= .34) & (rx <= .82)
    elif region == "hands":
        mask = (q[:, 2] >= .31) & (q[:, 2] <= .68) & (rx >= .72)
    elif region == "legs":
        mask = (q[:, 2] >= .12) & (q[:, 2] <= .48) & (rx <= .48)
    elif region == "feet":
        mask = (q[:, 2] <= .15) & (rx <= .62)
    else:  # tail, posterior centreline appendage
        mask = ((q[:, 1] >= .60) & (q[:, 2] <= .50) & (rx <= .60))
    if int(mask.sum()) < 8:
        raise RegionDetectionRefused(
            f"{region} detector found only {int(mask.sum())} vertices")
    return mask


def detect_region(vertices, faces, region: str, *, skin_vertex_mask=None) -> dict:
    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    mask = region_vertex_mask(points, region)
    if skin_vertex_mask is not None:
        skin = np.asarray(skin_vertex_mask, bool)
        if len(skin) != len(points):
            raise RegionDetectionRefused("skin mask length differs from source")
        constrained = mask & skin
        if constrained.sum() >= 8:
            mask = constrained
    selected_faces = mask[triangles].sum(axis=1) >= 2
    ids = np.flatnonzero(selected_faces)
    if not len(ids):
        raise RegionDetectionRefused(f"{region} detector found no source faces")
    used = np.unique(triangles[ids].ravel())
    sample = points[used]
    low, high = sample.min(0), sample.max(0)
    centre = (low + high) * .5

    # Interface vertices are the exact source edge endpoints where this region
    # meets its neighbour.  Their hash is the shared-ring evidence.
    edge_faces = {}
    for fi, face in enumerate(triangles):
        for a, b in zip(face, np.roll(face, -1)):
            edge_faces.setdefault(tuple(sorted((int(a), int(b)))), []).append(fi)
    boundary = sorted({v for edge, linked in edge_faces.items()
                       if any(selected_faces[i] for i in linked) and
                       any(not selected_faces[i] for i in linked)
                       for v in edge})
    if not boundary:
        # A closed selected component still receives deterministic source cuts.
        boundary = used[np.argsort(np.abs(points[used, 2] - low[2]))[:8]].tolist()
    boundary_points = points[np.asarray(boundary, np.int64)]

    local_edges = sorted({tuple(sorted((int(a), int(b))))
                          for face in triangles[ids]
                          for a, b in zip(face, np.roll(face, -1))
                          if mask[int(a)] and mask[int(b)]})
    edge_array = np.asarray(local_edges, np.int64).reshape((-1, 2))
    lengths = (np.linalg.norm(points[edge_array[:, 0]] - points[edge_array[:, 1]], axis=1)
               if len(edge_array) else np.empty(0))
    if not len(lengths):
        raise RegionDetectionRefused(f"{region} detector found no rest edges")

    # Relief bounds come from the most locally displaced quarter of vertices.
    adjacency = [set() for _ in points]
    for face in triangles[ids]:
        for a, b in zip(face, np.roll(face, -1)):
            adjacency[int(a)].add(int(b)); adjacency[int(b)].add(int(a))
    curvature = []
    for vertex in used:
        neighbours = sorted(adjacency[int(vertex)])
        value = (np.linalg.norm(points[int(vertex)] - points[neighbours].mean(0))
                 if neighbours else 0.0)
        curvature.append(value)
    curvature = np.asarray(curvature)
    relief_used = used[curvature >= np.percentile(curvature, 75)]
    relief_low = points[relief_used].min(0)
    relief_high = points[relief_used].max(0)
    return {
        "detector_version": DETECTOR_VERSION,
        "region": region,
        "vertex_count": int(len(used)), "face_count": int(len(ids)),
        "vertex_ids_sha256": _hash_array(used.astype("<i8")),
        "face_ids_sha256": _hash_array(ids.astype("<i8")),
        "extraction_bounds_m": [low.tolist(), high.tolist()],
        "centre_m": centre.tolist(),
        "cut_planes_z_m": [float(low[2]), float(high[2])],
        "shared_interface": {
            "vertex_count": int(len(boundary)),
            "vertex_ids_sha256": _hash_array(np.asarray(boundary, dtype="<i8")),
            "bounds_m": [boundary_points.min(0).tolist(), boundary_points.max(0).tolist()],
        },
        "relief_bounds_m": [relief_low.tolist(), relief_high.tolist()],
        "review_camera": {
            "target_m": centre.tolist(),
            "orthographic_scale_m": float(np.max(high - low) * 1.2),
        },
        "stretch_reference": {
            "kind": "EXTRACTED_SOURCE_SURFACE_REST_EDGES",
            "edge_count": int(len(edge_array)),
            "edge_ids_sha256": _hash_array(edge_array.astype("<i8")),
            "edge_lengths_sha256": _hash_array(lengths.astype("<f8")),
            "edge_length_min_m": float(lengths.min()),
            "edge_length_median_m": float(np.median(lengths)),
            "edge_length_max_m": float(lengths.max()),
        },
    }


def detect_garments(vertices, faces, skin_vertex_mask) -> dict:
    from factory.avatar import c5_derive as D

    points = np.asarray(vertices, float)
    triangles = np.asarray(faces, np.int64)
    skin = np.asarray(skin_vertex_mask, bool)
    if len(skin) != len(points):
        raise RegionDetectionRefused("skin mask length differs from source")
    ids = np.flatnonzero(skin[triangles].sum(axis=1) < 2)
    if not len(ids):
        raise RegionDetectionRefused("garment detector found no non-skin faces")
    count, labels = D.components(triangles[ids])
    components = []
    for label in range(count):
        selected = ids[labels == label]
        if len(selected) < 25:
            continue
        used = np.unique(triangles[selected].ravel())
        components.append({
            "face_count": int(len(selected)), "vertex_count": int(len(used)),
            "face_ids_sha256": _hash_array(selected.astype("<i8")),
            "bounds_m": [points[used].min(0).tolist(), points[used].max(0).tolist()],
            "centre_m": points[used].mean(0).tolist(),
        })
    components.sort(key=lambda row: row["face_count"], reverse=True)
    if not components:
        raise RegionDetectionRefused("garment detector found no substantial component")
    all_used = np.unique(triangles[ids].ravel())
    garment_edges = np.asarray(sorted({tuple(sorted((int(a), int(b))))
                                       for face in triangles[ids]
                                       for a, b in zip(face, np.roll(face, -1))}),
                               dtype=np.int64).reshape((-1, 2))
    lengths = np.linalg.norm(points[garment_edges[:, 0]] -
                             points[garment_edges[:, 1]], axis=1)
    return {"detector_version": DETECTOR_VERSION + "/garments",
            "component_count": len(components), "components": components,
            "extraction_bounds_m": [points[all_used].min(0).tolist(),
                                     points[all_used].max(0).tolist()],
            "centre_m": points[all_used].mean(0).tolist(),
            "stretch_reference": {
                "kind": "EXTRACTED_SOURCE_SURFACE_REST_EDGES",
                "edge_count": int(len(garment_edges)),
                "edge_ids_sha256": _hash_array(garment_edges.astype("<i8")),
                "edge_lengths_sha256": _hash_array(lengths.astype("<f8")),
                "edge_length_min_m": float(lengths.min()),
                "edge_length_median_m": float(np.median(lengths)),
                "edge_length_max_m": float(lengths.max()),
            },
            "all_component_receipt_sha256": hashlib.sha256(json.dumps(
                components, sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
