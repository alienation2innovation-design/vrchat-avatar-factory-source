# factory/preserve/controls.py
"""Instrument controls: what the instrument reports when nothing changed."""
from __future__ import annotations

import numpy as np

from factory.fidelity import sealed
from factory.preserve import domainindex, mesh


def area_weighted_points(V, F, count: int, seed: int):
    rng = np.random.default_rng(seed)
    areas = mesh.face_areas(V, F)
    faces = rng.choice(len(F), size=count, p=areas / areas.sum())
    r1, r2 = rng.random(count), rng.random(count)
    a, b, c = V[F[faces, 0]], V[F[faces, 1]], V[F[faces, 2]]
    s = np.sqrt(r1)
    pts = (1 - s)[:, None] * a + (s * (1 - r2))[:, None] * b + (s * r2)[:, None] * c
    return pts, faces


def projection_round_trip(V, F, partition, *, seed: int = 0, samples: int = 20000) -> dict:
    V = np.asarray(V, dtype=np.float64); F = np.asarray(F, dtype=np.int64)
    index = domainindex.DomainIndex(V, F, partition)
    pts, faces = area_weighted_points(V, F, samples, seed)
    hop = np.empty(samples)
    for d in range(len(partition.domain_names)):
        sel = np.flatnonzero(partition.owner_domain[faces] == d)
        if sel.size == 0:
            continue
        _, _, _, c1 = index.closest_in_domain(pts[sel], d)
        _, _, _, c2 = index.closest_in_domain(c1, d)
        hop[sel] = np.linalg.norm(c2 - c1, axis=1)
    return sealed.seal({"schema": "af-preserve-projection-control/1", "samples": int(samples), "seed": seed,
                        "max_m": float(hop.max()), "p100_m": float(hop.max()), "median_m": float(np.median(hop)),
                        "partition_digest": partition.digest})
