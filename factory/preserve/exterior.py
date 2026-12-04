# factory/preserve/exterior.py
"""Phase 1: classify ONLY what the generated source contains.

Spec 2.3 phase 1. Protected = externally reachable, decided by the
Blender probe's ray cast and handed in as a boolean per face; this module
never looks at a camera, a pose or a garment state. Absence regions are
where the source has no surface: the garment/body edges from the
partition and the source's own open boundaries.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve import mesh
from factory.preserve.partition import DomainPartition
from factory.preserve.refusals import refuse


@dataclass(frozen=True, slots=True)
class AbsenceRegion:
    region_id: str
    kind: str
    loop_id: str
    vertices: np.ndarray
    digest: str


@dataclass(frozen=True, slots=True)
class ExteriorClassification:
    source_sha256: str
    partition_digest: str
    protected: np.ndarray
    owner_domain: np.ndarray
    unresolved_faces: np.ndarray
    absence_regions: tuple[AbsenceRegion, ...]
    classifier_version: str
    digest: str


def _open_boundary_chains(F):
    """Ordered chains of the source's open boundary edges (each boundary
    edge belongs to exactly one face, so the chains are walked directly)."""
    edges = mesh.boundary_edges(F)
    if not len(edges):
        return []
    adj: dict[int, list[int]] = {}
    for u, v in edges.tolist():
        adj.setdefault(u, []).append(v); adj.setdefault(v, []).append(u)
    remaining = {tuple(sorted(e)) for e in edges.tolist()}
    chains = []
    while remaining:
        ends = sorted(v for v, nb in adj.items() if len(nb) == 1
                      and any(tuple(sorted((v, n))) in remaining for n in nb))
        start = ends[0] if ends else min(min(e) for e in remaining)
        chain, cur, closed = [start], start, False
        while True:
            nxt = next((n for n in adj[cur] if tuple(sorted((cur, n))) in remaining), None)
            if nxt is None:
                break
            remaining.discard(tuple(sorted((cur, nxt))))
            if nxt == start:
                closed = True
                break
            chain.append(nxt); cur = nxt
        chains.append({"vertices": np.asarray(chain, dtype=np.int64), "closed": closed})
    return chains


def classify_source_exterior(source_sha256: str, V, F, partition: DomainPartition,
                             reachable, *, classifier_version: str = "1"
                             ) -> ExteriorClassification:
    F = np.asarray(F, dtype=np.int64)
    reachable = np.asarray(reachable, dtype=bool)
    if reachable.shape != (len(F),):
        refuse("SURFACE_CLASS_UNRESOLVED",
               f"reachability has {reachable.shape} entries for {len(F)} faces")
    if partition.source_sha256 != source_sha256:
        refuse("SURFACE_CLASS_UNRESOLVED", "the partition is for another source",
               partition_source=partition.source_sha256)
    owner = np.asarray(partition.owner_domain, dtype=np.int64)
    unresolved = np.flatnonzero(owner < 0).astype(np.int64)
    if unresolved.size:
        refuse("SURFACE_CLASS_UNRESOLVED",
               f"{unresolved.size} face(s) have no owner domain",
               faces=unresolved.tolist())
    regions = []
    for loop in partition.loops:
        kinds = {partition.domain_kinds[loop.domain_a], partition.domain_kinds[loop.domain_b]}
        if "body" in kinds and kinds != {"body"}:
            body = {"kind": "garment_edge", "loop_id": loop.loop_id,
                    "vertices": loop.vertices.tolist(), "source_sha256": source_sha256}
            regions.append(AbsenceRegion(f"absence:{loop.loop_id}", "garment_edge",
                                         loop.loop_id, loop.vertices,
                                         sealed.digest_of(body)))
    for k, chain in enumerate(_open_boundary_chains(F)):
        verts = np.asarray(chain["vertices"], dtype=np.int64)
        body = {"kind": "open_boundary", "index": k, "vertices": verts.tolist(),
                "source_sha256": source_sha256}
        regions.append(AbsenceRegion(f"absence:open|{k}", "open_boundary",
                                     f"open|{k}", verts, sealed.digest_of(body)))
    digest = sealed.digest_of({
        "schema": "af-preserve-exterior-classification/1",
        "source_sha256": source_sha256, "partition_digest": partition.digest,
        "protected_sha256": hashlib.sha256(reachable.tobytes()).hexdigest(),
        "owner_sha256": hashlib.sha256(owner.tobytes()).hexdigest(),
        "absence_regions": [r.digest for r in regions],
        "classifier_version": classifier_version})
    return ExteriorClassification(source_sha256, partition.digest, reachable, owner,
                                  unresolved, tuple(regions), classifier_version,
                                  digest)
