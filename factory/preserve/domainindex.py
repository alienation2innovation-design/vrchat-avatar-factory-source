# factory/preserve/domainindex.py
"""Per-domain nearest-surface queries and the admissibility rule (spec 3.5)."""
from __future__ import annotations

import numpy as np

from factory.preserve import mesh
from factory.preserve.distance import TriangleIndex
from factory.preserve.partition import DomainPartition, faces_of


class DomainIndex:
    def __init__(self, V, F, partition: DomainPartition):
        self.V = np.asarray(V, dtype=np.float64)
        self.F = np.asarray(F, dtype=np.int64)
        self.partition = partition
        self.owner = np.asarray(partition.owner_domain, dtype=np.int64)
        self.normals = mesh.face_normals(self.V, self.F)
        self.centroids = mesh.face_centroids(self.V, self.F)
        self.indptr, self.indices = mesh.face_adjacency(self.F)
        self._index = TriangleIndex(self.V, self.F)
        self._faces = {d: faces_of(partition, d) for d in range(len(partition.domain_names))}

    def closest_in_domain(self, points, domain: int, candidate_faces=None):
        faces = self._faces[int(domain)] if candidate_faces is None else \
            np.intersect1d(np.asarray(candidate_faces, dtype=np.int64), self._faces[int(domain)])
        if faces.size == 0:
            raise ValueError(f"domain {domain} has no faces to project against")
        return self._index.closest(points, candidate_faces=faces)

    def nearest_other_domain(self, points, domain: int, max_m=None):
        """Distance to the nearest face of ANY other domain; with `max_m` (a
        scalar or one bound per point) a point with nothing nearer than its
        bound reports inf -- evidence that no other domain competes there."""
        others = np.flatnonzero(self.owner != int(domain))
        if others.size == 0:
            return np.full(len(np.atleast_2d(points)), np.inf)
        return self._index.closest(points, candidate_faces=others, max_m=max_m)[0]

    def admissible(self, hit_face, origin_face, *, radius_m: float, min_normal_dot: float):
        hit = np.atleast_1d(np.asarray(hit_face, dtype=np.int64))
        org = np.atleast_1d(np.asarray(origin_face, dtype=np.int64))
        out = np.zeros(len(hit), dtype=bool)
        cache: dict[int, np.ndarray] = {}
        for i, (h, o) in enumerate(zip(hit.tolist(), org.tolist())):
            if self.owner[h] != self.owner[o]:
                continue
            if float(np.dot(self.normals[h], self.normals[o])) < min_normal_dot:
                continue
            if o not in cache:
                cache[o] = mesh.geodesic_faces(self.indptr, self.indices, self.centroids, o, radius_m)
            out[i] = bool(np.isin(h, cache[o]))
        return out
