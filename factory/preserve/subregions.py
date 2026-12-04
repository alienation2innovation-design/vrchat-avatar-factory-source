# factory/preserve/subregions.py
"""Hash-bound sub-regions on the SOURCE (spec 6.2)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve import mesh
from factory.preserve.refusals import refuse

SUBREGIONS_SCHEMA = "af-preserve-subregions/1"
SIDES = ("left", "right", "centre")


@dataclass(frozen=True, slots=True)
class SubRegion:
    region_id: str
    side: str
    faces: np.ndarray
    area_m2: float
    digest: str


@dataclass(frozen=True, slots=True)
class SubRegionSet:
    source_sha256: str
    regions: tuple
    digest: str


def _select(rule: dict, centroids: np.ndarray) -> np.ndarray:
    if rule.get("kind") == "faces":
        return np.asarray(rule["face_ids"], dtype=np.int64)
    if rule.get("kind") == "box":
        lo = np.asarray(rule["min"], dtype=np.float64); hi = np.asarray(rule["max"], dtype=np.float64)
        return np.flatnonzero(np.all((centroids >= lo) & (centroids < hi), axis=1)).astype(np.int64)
    refuse("SURFACE_CLASS_UNRESOLVED", f"unknown sub-region rule kind {rule.get('kind')!r}")


def resolve(declaration: dict, V, F) -> SubRegionSet:
    if declaration.get("schema") != SUBREGIONS_SCHEMA:
        refuse("SURFACE_CLASS_UNRESOLVED", f"sub-region schema is {declaration.get('schema')!r}")
    centroids = mesh.face_centroids(V, F)
    areas = mesh.face_areas(V, F)
    regions = []
    by_side: dict[str, set] = {s: set() for s in SIDES}
    for row in declaration.get("regions", []):
        if row.get("side") not in SIDES:
            refuse("SURFACE_CLASS_UNRESOLVED", f"region {row.get('id')!r} side {row.get('side')!r}")
        faces = np.unique(_select(row["rule"], centroids))
        if faces.size == 0:
            refuse("SURFACE_CLASS_UNRESOLVED", f"sub-region {row['id']!r} selects no faces",
                   region=row["id"])
        overlap = by_side[row["side"]] & set(faces.tolist())
        if overlap:
            refuse("SURFACE_CLASS_UNRESOLVED",
                   f"sub-region {row['id']!r} overlaps another {row['side']} region",
                   region=row["id"], overlapping_faces=len(overlap))
        by_side[row["side"]].update(faces.tolist())
        digest = sealed.digest_of({"region_id": row["id"], "side": row["side"],
                                   "faces_sha256": hashlib.sha256(faces.tobytes()).hexdigest(),
                                   "source_sha256": declaration["source_sha256"]})
        regions.append(SubRegion(row["id"], row["side"], faces, float(areas[faces].sum()), digest))
    digest = sealed.digest_of({"schema": SUBREGIONS_SCHEMA, "source_sha256": declaration["source_sha256"],
                               "regions": [r.digest for r in regions]})
    return SubRegionSet(declaration["source_sha256"], tuple(regions), digest)


def normaliser(region: SubRegion) -> float:
    return float(np.sqrt(region.area_m2))


def region_of_candidate_faces(subregions: SubRegionSet, candidate_origin_face) -> np.ndarray:
    origin = np.asarray(candidate_origin_face, dtype=np.int64)
    lookup = {}
    for k, r in enumerate(subregions.regions):
        for f in r.faces.tolist():
            lookup.setdefault(f, k)
    return np.array([lookup.get(int(f), -1) for f in origin], dtype=np.int64)
