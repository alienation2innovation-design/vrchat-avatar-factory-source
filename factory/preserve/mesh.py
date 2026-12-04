# factory/preserve/mesh.py
"""Triangle-mesh topology in numpy. No bpy, no scipy."""
from __future__ import annotations

import heapq
from collections import defaultdict

import numpy as np


def face_normals(V, F):
    V = np.asarray(V, dtype=np.float64); F = np.asarray(F, dtype=np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    length = np.linalg.norm(n, axis=1)
    length[length == 0] = 1.0
    return n / length[:, None]


def face_areas(V, F):
    V = np.asarray(V, dtype=np.float64); F = np.asarray(F, dtype=np.int64)
    return 0.5 * np.linalg.norm(
        np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def face_centroids(V, F):
    V = np.asarray(V, dtype=np.float64); F = np.asarray(F, dtype=np.int64)
    return V[F].mean(axis=1)


def _edge_table(F):
    """{(lo, hi): [face, ...]} for every triangle edge."""
    F = np.asarray(F, dtype=np.int64)
    table: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, (a, b, c) in enumerate(F.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            table[(u, v) if u < v else (v, u)].append(fi)
    return table


def face_adjacency(F):
    table = _edge_table(F)
    nbrs = [[] for _ in range(len(F))]
    for faces in table.values():
        if len(faces) == 2:
            a, b = faces
            nbrs[a].append(b); nbrs[b].append(a)
    indptr = np.zeros(len(F) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(n) for n in nbrs])
    indices = np.array([j for n in nbrs for j in n], dtype=np.int64)
    return indptr, indices


def boundary_edges(F):
    table = _edge_table(F)
    return np.array([e for e, faces in table.items() if len(faces) == 1],
                    dtype=np.int64).reshape(-1, 2)


def domain_edges(F, owner):
    owner = np.asarray(owner)
    rows = []
    for (u, v), faces in _edge_table(F).items():
        if len(faces) == 2 and owner[faces[0]] != owner[faces[1]]:
            rows.append((u, v, faces[0], faces[1]))
    return np.array(rows, dtype=np.int64).reshape(-1, 4)


def boundary_loops_between(F, owner):
    """Ordered vertex chains along every two-domain boundary.

    Each boundary edge is walked by ROTATING THROUGH THE FACE FAN on the
    `domain_a` side: from the edge's a-side face, turn around the shared
    end vertex through a-side faces until the next edge whose other face
    is on the b side. Two regions touching at one vertex (a bow-tie) are
    therefore two chains, not a branch. Raises ValueError only when the
    fan cannot be followed (a non-manifold fan), which the caller turns
    into its own refusal.
    """
    F = np.asarray(F, dtype=np.int64)
    owner = np.asarray(owner)
    table = _edge_table(F)
    by_pair: dict[tuple[int, int], list[tuple[int, int, int, int]]] = defaultdict(list)
    for (u, v), faces in table.items():
        if len(faces) == 2 and owner[faces[0]] != owner[faces[1]]:
            fa, fb = faces
            if owner[fa] > owner[fb]:
                fa, fb = fb, fa
            by_pair[(int(owner[fa]), int(owner[fb]))].append((u, v, fa, fb))

    def other_face(u, v, f):
        faces = table[(u, v) if u < v else (v, u)]
        if len(faces) != 2:
            return None
        return faces[1] if faces[0] == f else faces[0]

    loops = []
    for (da, db), edges in sorted(by_pair.items()):
        # directed: walk each edge from its a-side face; key by (edge, a-face)
        remaining = {(u, v, fa): fb for u, v, fa, fb in edges}
        by_edge: dict[tuple[int, int], list] = defaultdict(list)
        for u, v, fa in remaining:
            by_edge[(u, v) if u < v else (v, u)].append(fa)

        def next_edge(vert, face, entry):
            """From a-side `face` at `vert`, entered along the edge (vert, entry),
            rotate through a-side faces to the next boundary edge of this pair
            at `vert`: each triangle has one other edge at `vert`; if it is a
            pair boundary it is the answer, else cross it to the a-side
            neighbour and continue."""
            f, came = face, entry
            for _ in range(256):
                others = [x for x in F[f].tolist() if x != vert]
                exits = [x for x in others if x != came]
                if not exits:
                    return None, None
                x = exits[0]
                key = (vert, x) if vert < x else (x, vert)
                if key in by_edge and f in by_edge[key]:
                    return key, f
                g = other_face(vert, x, f)
                if g is None or owner[g] != da:
                    return None, None
                f, came = g, x
            raise ValueError(f"non-manifold fan at vertex {vert} between domains {da} and {db}")

        def walk(start_v, start_f, prev_v, remaining, chain, stop_at):
            cur_v, cur_f, came = start_v, start_f, prev_v
            while True:
                key, f = next_edge(cur_v, cur_f, came)
                if key is None:
                    return False
                x = key[0] if key[1] == cur_v else key[1]
                k = next((cand for cand in ((cur_v, x, f), (x, cur_v, f)) if cand in remaining), None)
                if k is None:
                    return False
                del remaining[k]
                if x == stop_at:
                    return True
                chain.append(x)
                cur_v, cur_f, came = x, f, cur_v

        while remaining:
            u, v, fa = min(remaining)
            del remaining[(u, v, fa)]
            # orient (u, v) along the fan: walking forward from v must leave
            # through v's other edges, so the entry at v is u
            chain = [u, v]
            closed = walk(v, fa, u, remaining, chain, stop_at=u)
            if not closed:
                head: list[int] = []
                walk(u, fa, v, remaining, head, stop_at=None)
                chain = head[::-1] + chain
            loops.append({"domain_a": da, "domain_b": db,
                          "vertices": np.array(chain, dtype=np.int64),
                          "closed": closed})
    return loops


def geodesic_faces(indptr, indices, centroids, seed_face: int, radius_m: float):
    """Faces within `radius_m` of `seed_face` along centroid-to-centroid paths."""
    centroids = np.asarray(centroids, dtype=np.float64)
    dist = {int(seed_face): 0.0}
    heap = [(0.0, int(seed_face))]
    while heap:
        d, f = heapq.heappop(heap)
        if d > dist.get(f, np.inf):
            continue
        for g in indices[indptr[f]:indptr[f + 1]].tolist():
            nd = d + float(np.linalg.norm(centroids[g] - centroids[f]))
            if nd <= radius_m and nd < dist.get(g, np.inf):
                dist[g] = nd
                heapq.heappush(heap, (nd, g))
    return np.array(sorted(dist), dtype=np.int64)


def split_nonmanifold(V, F):
    """Make a triangle set manifold by SPLITTING, never by moving: an edge
    shared by more than two faces keeps its first two faces and gives every
    further face its own copy of both endpoints; then, at every vertex, the
    incident faces are grouped into fans connected through manifold edges
    and each fan beyond the first gets a duplicate of the vertex. Returns
    `(V2, F2, origin)` with `origin[i]` the source vertex of `V2[i]`;
    coordinates are copied, not changed. A manifold input returns copies
    with `origin == arange(len(V))`."""
    V = np.asarray(V, dtype=np.float64); F = np.asarray(F, dtype=np.int64).copy()
    origin = list(range(len(V)))
    # 1. over-shared edges
    table = _edge_table(F)
    for (u, v), faces in table.items():
        for fi in faces[2:]:
            for corner in range(3):
                x = int(F[fi, corner])
                if x in (u, v):
                    origin.append(origin[x]); F[fi, corner] = len(origin) - 1
    # 2. fans per vertex
    table = _edge_table(F)
    n_verts = len(origin)
    incident: list[list[int]] = [[] for _ in range(n_verts)]
    for fi, tri in enumerate(F.tolist()):
        for x in tri:
            incident[x].append(fi)
    for vert in range(n_verts):
        faces = incident[vert]
        if len(faces) <= 1:
            continue
        # union-find over the faces at this vertex via manifold edges (vert, x)
        parent = {f: f for f in faces}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for f in faces:
            for x in F[f].tolist():
                if x == vert:
                    continue
                key = (vert, x) if vert < x else (x, vert)
                pair = table[key]
                if len(pair) == 2 and pair[0] in parent and pair[1] in parent:
                    parent[find(pair[0])] = find(pair[1])
        fans: dict[int, list[int]] = {}
        for f in faces:
            fans.setdefault(find(f), []).append(f)
        for k, (_, members) in enumerate(sorted(fans.items(), key=lambda kv: min(kv[1]))):
            if k == 0:
                continue
            origin.append(origin[vert]); new = len(origin) - 1
            for f in members:
                F[f][F[f] == vert] = new
    origin = np.asarray(origin, dtype=np.int64)
    return V[origin].copy(), F, origin
