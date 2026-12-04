# factory/preserve/partition.py
"""Retopo CARRIER domains BEFORE remeshing, with hash-bound boundary loops,
beside the per-face SEMANTIC class the partition never changes.

Spec 3.4 (domain-partitioned remeshing, Amendment 4): ownership is
established by construction, never by a nearest-surface search afterwards.
This module is the construction: every source face gets exactly one
carrier (a continuous geometric sheet) from the rules, and the chains
between carriers are extracted and hashed so the remesher and the stitcher
speak about the SAME loops. A semantic class with `"carrier": "host"` (a
gold strand fused into skin) is remeshed inside the carrier it is fused
to; its class is kept per face for provenance and is never relabelled.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve import mesh
from factory.preserve.refusals import refuse

OWNERSHIP_RULES_SCHEMA = "af-preserve-ownership-rules/2"
OWNERSHIP_RULES_SCHEMAS = ("af-preserve-ownership-rules/1", OWNERSHIP_RULES_SCHEMA)
KINDS = ("body", "garment", "item")


@dataclass(frozen=True, slots=True)
class BoundaryLoop:
    loop_id: str
    domain_a: int
    domain_b: int
    vertices: np.ndarray
    closed: bool
    digest: str


@dataclass(frozen=True, slots=True)
class DomainPartition:
    source_sha256: str
    domain_names: tuple[str, ...]
    domain_kinds: tuple[str, ...]
    owner_domain: np.ndarray            # the retopo CARRIER per face (index into domain_names)
    loops: tuple[BoundaryLoop, ...]
    rules_sha256: str
    digest: str
    semantic_class: np.ndarray          # the source's class per face (index into semantic_names; -1 unresolved)
    semantic_names: tuple[str, ...]


def _unresolved_fill(owner: np.ndarray, indptr, indices, max_passes: int) -> np.ndarray:
    """Recorded rule `unresolved_fill`: an unresolved face adopts the majority
    owner of its resolved edge-adjacent neighbours, iterated to a fixed point
    or `max_passes`; a face with no resolved neighbour stays unresolved."""
    owner = owner.copy()
    for _ in range(max_passes):
        todo = np.flatnonzero(owner < 0)
        if todo.size == 0:
            break
        new = owner.copy()
        changed = False
        for fi in todo.tolist():
            nb = owner[indices[indptr[fi]:indptr[fi + 1]]]
            nb = nb[nb >= 0]
            if nb.size:
                new[fi] = int(np.bincount(nb).argmax()); changed = True
        owner = new
        if not changed:
            break
    return owner


def _island_absorb(owner: np.ndarray, indptr, indices, max_faces: int) -> np.ndarray:
    """Recorded rule `island_absorb`: a connected component of one domain with
    fewer than `max_faces` faces adopts the domain it shares the most boundary
    edges with (texture speckle is not a surface). Iterated until stable."""
    owner = owner.copy()
    n = len(owner)
    for _ in range(8):
        seen = np.zeros(n, dtype=bool)
        changed = False
        for start in range(n):
            if seen[start] or owner[start] < 0:
                continue
            d = owner[start]
            stack, members = [start], []
            seen[start] = True
            while stack:
                x = stack.pop(); members.append(x)
                for j in indices[indptr[x]:indptr[x + 1]].tolist():
                    if not seen[j] and owner[j] == d:
                        seen[j] = True; stack.append(j)
            if len(members) >= max_faces:
                continue
            votes: dict[int, int] = {}
            for x in members:
                for j in indices[indptr[x]:indptr[x + 1]].tolist():
                    if owner[j] != d and owner[j] >= 0:
                        votes[int(owner[j])] = votes.get(int(owner[j]), 0) + 1
            if votes:
                owner[np.asarray(members)] = max(votes, key=votes.get); changed = True
        if not changed:
            break
    return owner


def _host_carrier(owner: np.ndarray, is_item: np.ndarray, indptr, indices) -> np.ndarray:
    """Recorded rule `"carrier": "host"`: every face of a fused item adopts
    the carrier of the NEAREST non-item face through the item region (a
    multi-source breadth-first flood over face adjacency from the item's rim,
    ties to the majority of adjacent carriers). A strand that crosses from
    the vest onto skin is therefore skin-carried where it lies on skin and
    cloth-carried where it lies on cloth, and both sheets stay continuous
    (MEASURED, B0 run 7: one carrier per component grew a 5 mm strip across
    the other sheet that QuadriFlow could not remesh). An item face reached
    by no carrier stays unowned (-1) and is refused downstream."""
    owner = owner.copy()
    todo = np.flatnonzero(is_item & (owner < 0))
    if not todo.size:
        return owner
    from collections import deque
    frontier = deque()
    for f in todo.tolist():
        votes: dict[int, int] = {}
        for j in indices[indptr[f]:indptr[f + 1]].tolist():
            if owner[j] >= 0 and not is_item[j]:
                votes[int(owner[j])] = votes.get(int(owner[j]), 0) + 1
        if votes:
            owner[f] = max(votes, key=votes.get); frontier.append(f)
    while frontier:
        f = frontier.popleft()
        for j in indices[indptr[f]:indptr[f + 1]].tolist():
            if is_item[j] and owner[j] < 0:
                owner[j] = owner[f]; frontier.append(j)
    return owner


def _carrier_opening(owner: np.ndarray, indptr, indices, V: np.ndarray, F: np.ndarray, centroids: np.ndarray,
                     width_m: float) -> np.ndarray:
    """Recorded rule `carrier_min_width`: a carrier region narrower than
    `width_m` is not a geometric sheet at the recorded remesh density (a
    sliver island, a bay cut into an edge, a protrusion one or two samples
    wide) and takes the carrier around it. Morphological OPENING of every
    carrier by width/2 over face adjacency (geodesic distance between face
    centroids): faces farther than width/2 from the carrier's boundary are
    seeds; the carrier is grown back from them by width/2; faces not reached
    are relabelled to the carrier they touch, flooding inwards. Never touches
    the semantic class. MEASURED (B0 run 8, 2026-09-12): skin islands of
    1.4-6 cm^2 but 2-5 mm wide and skin bays 2-12 mm deep in the cloth
    carrier at a 4 mm edge left loops no ring could reach and cloth vertices
    over skin."""
    import heapq
    original = owner.copy()
    owner = owner.copy()
    n = len(owner)
    r = 0.5 * float(width_m)
    # one face step of slack: at a concave corner the discrete erosion front
    # sits a fraction of a face beyond r
    step = float(np.median(np.linalg.norm(centroids[indices] - np.repeat(centroids, np.diff(indptr), axis=0), axis=1))) if len(indices) else 0.0

    def dijkstra(seeds, allowed, limit):
        dist = np.full(n, np.inf)
        heap = []
        for s_ in seeds:
            dist[s_] = 0.0; heap.append((0.0, int(s_)))
        heapq.heapify(heap)
        while heap:
            d0, x = heapq.heappop(heap)
            if d0 > dist[x] or d0 > limit:
                continue
            for j in indices[indptr[x]:indptr[x + 1]].tolist():
                if not allowed[j]:
                    continue
                nd = d0 + float(np.linalg.norm(centroids[j] - centroids[x]))
                if nd < dist[j] and nd <= limit:
                    dist[j] = nd; heapq.heappush(heap, (nd, j))
        return dist
    for d in np.unique(owner[owner >= 0]).tolist():
        inside = owner == d
        rim = np.flatnonzero(inside & np.array([(owner[indices[indptr[f]:indptr[f + 1]]] != d).any()
                                                 or (indptr[f + 1] - indptr[f]) < 3 for f in range(n)]))
        depth = dijkstra(rim, inside, r + 1e-12)        # distance to the carrier's boundary, capped at r
        seeds = np.flatnonzero(inside & np.isinf(depth))  # deeper than r: survives the erosion
        if not seeds.size:
            owner[inside] = -1
            continue
        # grown back: an eroded face whose centroid lies within r of the
        # surviving faces' SURFACE (point-to-triangle, not centroid hops, so
        # a straight edge and a convex corner come back whole) is kept
        eroded = np.flatnonzero(inside & ~np.isinf(depth))
        if eroded.size:
            from factory.preserve import distance as _distance
            seed_index = _distance.TriangleIndex(V, F[seeds])
            back = seed_index.closest(centroids[eroded])[0]
            owner[eroded[back > r + step]] = -1            # eroded and not grown back: thin
    # thin faces take the OTHER carrier they touch (a bay or protrusion is
    # absorbed by what surrounds it), flooding inwards from that rim; a thin
    # region touching no other carrier (a fragment at the outer cut) keeps
    # its own carrier -- there is nothing to absorb it
    from collections import deque
    frontier = deque()
    thin = (owner < 0) & (original >= 0)
    for f in np.flatnonzero(thin).tolist():
        votes: dict[int, int] = {}
        for j in indices[indptr[f]:indptr[f + 1]].tolist():
            if owner[j] >= 0 and owner[j] != original[f]:
                votes[int(owner[j])] = votes.get(int(owner[j]), 0) + 1
        if votes:
            owner[f] = max(votes, key=votes.get); frontier.append(f)
    while frontier:
        f = frontier.popleft()
        for j in indices[indptr[f]:indptr[f + 1]].tolist():
            if thin[j] and owner[j] < 0:
                owner[j] = owner[f]; frontier.append(j)
    left = thin & (owner < 0)
    owner[left] = original[left]
    return owner


def _rules_digest(rules: dict) -> str:
    return hashlib.sha256(sealed.canonical(rules).encode("utf-8")).hexdigest()


def partition_domains(source_sha256: str, V, F, face_class, rules: dict
                      ) -> DomainPartition:
    if rules.get("schema") not in OWNERSHIP_RULES_SCHEMAS:
        refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS",
               f"ownership rules schema is {rules.get('schema')!r}")
    names = tuple(sorted(rules.get("domains", {})))
    if not names:
        refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS", "the rules declare no domains")
    # semantic classes: every carrier domain, then every fused item class;
    # the carrier of a fused item is decided by its recorded rule
    semantic = rules.get("semantic", {})
    sem_names = names + tuple(sorted(semantic))
    if len(set(sem_names)) != len(sem_names):
        refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS", "a name is both a carrier domain and a semantic class",
               names=sorted(set(names) & set(semantic)))
    kinds = []
    class_to_domain: dict[int, int] = {}
    class_to_semantic: dict[int, int] = {}
    host_classes: set[int] = set()
    for si, name in enumerate(sem_names):
        spec = rules["domains"][name] if name in rules.get("domains", {}) else semantic[name]
        if spec.get("kind") not in KINDS:
            refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS",
                   f"domain {name!r} kind {spec.get('kind')!r} is not one of {KINDS}")
        if si < len(names):
            kinds.append(spec["kind"])
        elif spec.get("carrier") != "host":
            refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS",
                   f"semantic class {name!r} names no carrier rule (only \"host\" is defined)", name=name)
        for cls in spec.get("classes", []):
            if int(cls) in class_to_semantic:
                refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS",
                       f"class {cls} is listed under two domains",
                       cls=int(cls), domains=[sem_names[class_to_semantic[int(cls)]], name])
            class_to_semantic[int(cls)] = si
            if si < len(names):
                class_to_domain[int(cls)] = si
            else:
                host_classes.add(int(cls))
    face_class = np.asarray(face_class, dtype=np.int64)
    unresolved = {int(c) for c in rules.get("unresolved_classes", [])}
    if unresolved & set(class_to_semantic):
        refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS", "a class is both owned and unresolved",
               classes=sorted(unresolved & set(class_to_semantic)))
    unlisted = sorted(set(face_class.tolist()) - set(class_to_semantic) - unresolved)
    if unlisted:
        refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS",
               f"{len(unlisted)} face class(es) are listed under no domain",
               unlisted_classes=unlisted,
               faces=int(np.isin(face_class, unlisted).sum()))
    semantic_class = np.array([class_to_semantic.get(int(c), -1) for c in face_class], dtype=np.int64)
    owner = np.array([class_to_domain.get(int(c), -1) for c in face_class], dtype=np.int64)
    F = np.asarray(F, dtype=np.int64)
    is_item = np.isin(face_class, sorted(host_classes))
    fill = rules.get("unresolved_fill")
    absorb = rules.get("island_absorb")
    min_width = rules.get("carrier_min_width")
    if fill or absorb or min_width or is_item.any():
        indptr, indices = mesh.face_adjacency(F)
        if is_item.any():
            owner = _host_carrier(owner, is_item, indptr, indices)
        if fill:
            owner = _unresolved_fill(owner, indptr, indices, int(fill.get("max_passes", 8)))
            if is_item.any():                       # an item touching only unresolved faces waits for the fill
                owner = _host_carrier(owner, is_item, indptr, indices)
        if absorb:
            owner = _island_absorb(owner, indptr, indices, int(absorb["max_faces"]))
        if min_width:
            unresolved_before = owner < 0
            owner = _carrier_opening(owner, indptr, indices, np.asarray(V, dtype=np.float64), F,
                                     mesh.face_centroids(V, F), float(min_width["width_m"]))
            owner[unresolved_before & (owner < 0)] = -1   # unresolved faces stay unresolved
    try:
        chains = mesh.boundary_loops_between(F, owner)
    except ValueError as exc:
        refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS", str(exc))
    # a boundary against an UNRESOLVED face is not an interface loop: the
    # unresolved faces are a refusal downstream (SURFACE_CLASS_UNRESOLVED)
    chains = [c for c in chains if c["domain_a"] >= 0 and c["domain_b"] >= 0]
    loops = []
    counters: dict[tuple[int, int], int] = {}
    for chain in chains:
        pair = (chain["domain_a"], chain["domain_b"])
        k = counters.get(pair, 0); counters[pair] = k + 1
        loop_id = f"{names[pair[0]]}|{names[pair[1]]}|{k}"
        body = {"loop_id": loop_id, "vertices": chain["vertices"].tolist(),
                "closed": bool(chain["closed"]), "source_sha256": source_sha256}
        loops.append(BoundaryLoop(loop_id, pair[0], pair[1], chain["vertices"],
                                  bool(chain["closed"]), sealed.digest_of(body)))
    rules_sha = _rules_digest(rules)
    digest = sealed.digest_of({
        "schema": "af-preserve-domain-partition/1", "source_sha256": source_sha256,
        "rules_sha256": rules_sha, "domain_names": list(names), "domain_kinds": kinds,
        "owner_domain_sha256": hashlib.sha256(owner.tobytes()).hexdigest(),
        "semantic_class_sha256": hashlib.sha256(semantic_class.tobytes()).hexdigest(),
        "semantic_names": list(sem_names),
        "loops": [l.digest for l in loops]})
    return DomainPartition(source_sha256, names, tuple(kinds), owner,
                           tuple(loops), rules_sha, digest, semantic_class, sem_names)


def faces_of(partition: DomainPartition, domain: int) -> np.ndarray:
    return np.flatnonzero(partition.owner_domain == int(domain)).astype(np.int64)
