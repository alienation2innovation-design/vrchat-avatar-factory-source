"""Protection maps: what a simplification must preserve, built by the
FACTORY from the input mesh and verified on the output, post hoc.

gltfpack cannot be told about any of it. Its only protection switch is
`-slb`, which locks border vertices per mesh; per-vertex locks,
priorities, protect flags, attribute weights, Regularize / Prune and the
library's `result_error` are meshoptimizer LIBRARY features with no
command-line switch. So nothing about a frozen wrist interface, a piece
of jewellery, a garment border, a material seam or a fold reaches the
tool. This module makes the factory's own map of those things from an
indexed triangle mesh BEFORE the run and judges the tool's output
against it AFTER the run; the tool never sees the map and the map
never trusts the tool.

THE CLASSES, strongest first (a vertex has the strongest that applies):

    LOCKED    a frozen interface: an open-boundary ring vertex (when
              `lock_boundaries`, the default, which mirrors `-slb`), or
              a vertex of a named frozen region (identity regions,
              jewellery, cuffs, garment borders)
    BORDER    a topological boundary vertex not locked
    SEAM      a vertex whose incident faces differ in material, or one
              flagged as a UV seam by the caller
    PRIORITY  a vertex of a named feature region that should survive
              but may move a little
    FREE      everything else: the broad surface a simplifier reclaims

THE WALLS `verify_protection` returns, each independently tested:

    [protected-moved]         a LOCKED vertex has no output vertex within
                              `locked_tolerance`
    [crack]                   an input boundary ring vertex has no OUTPUT
                              BOUNDARY vertex within tolerance, an output
                              boundary edge appeared where the input had
                              none (a closed shell opened, or an open
                              component tore inside), or the ring count
                              changed
    [owner-merged]            an owner's shell count fell, an owner
                              vanished or appeared, or an output face
                              whose vertices lie on two owners or on an
                              owner other than its own label
    [material-changed]        the set of (owner, material) pairs changed,
                              or a material's face share moved by more
                              than `material_share_tolerance`
    [intersections-increased] more triangle-triangle self-intersections
                              than the input had
    [priority-lost]           a PRIORITY vertex has no output vertex
                              within `priority_tolerance`
    [fold-flattened]          a declared fold region whose maximum
                              dihedral angle fell below its threshold

WHAT THE MEASUREMENTS ARE, exactly. Distances are VERTEX-TO-VERTEX
(nearest output vertex to an input vertex, or the reverse), never a
true point-to-surface distance: cheap and honest at fixture scale, and
an OVERESTIMATE for a tool that moves vertices to new optimal positions,
which is why `accumulated_error` is reported and never a wall. Owners of
output vertices are inferred by the nearest input vertex. The
self-intersection count is a bounding-box-pruned Moller triangle-
triangle test; faces that share a vertex are adjacency, not
intersection, and COPLANAR overlaps are not counted. A dihedral angle is
the unsigned angle between the unit normals of the two faces on an edge.

Host-side only: numpy and nothing else; no process, no lease, no Blender
Python module.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

from factory.dcc.model import DccContractError

# ----------------------------------------------------------- vocabulary

LOCKED, BORDER, SEAM, PRIORITY, FREE = "LOCKED", "BORDER", "SEAM", "PRIORITY", "FREE"
CLASSES: tuple[str, ...] = (LOCKED, BORDER, SEAM, PRIORITY, FREE)

PROTECTION_SCHEMA = "af-protection-map/1"
DEFAULT_FOLD_MIN_DIHEDRAL_DEG = 60.0
DEFAULT_MATERIAL_SHARE_TOLERANCE = 0.10
#: How far around an input fold region the output is inspected, as a
#: multiple of the region's median input edge length.
FOLD_RADIUS_FACTOR = 1.5

_CHUNK = 512


# --------------------------------------------------------------- mesh


@dataclass(frozen=True)
class IndexedMesh:
    """An indexed TRIANGLE mesh with a per-face owner and material.

    `positions` (n, 3) float64, `faces` (m, 3) int, `face_owner` and
    `face_material` one non-empty string per face, and optional
    `uv_seam_vertices`. Validated on construction; positions must be
    finite and every index in range."""

    positions: np.ndarray
    faces: np.ndarray
    face_owner: tuple[str, ...]
    face_material: tuple[str, ...]
    uv_seam_vertices: frozenset = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions, dtype=np.float64)
        faces = np.asarray(self.faces)
        if positions.ndim != 2 or positions.shape[1] != 3:
            raise DccContractError(
                f"positions must be (n, 3), not {positions.shape}")
        if not np.all(np.isfinite(positions)):
            raise DccContractError("positions must be finite")
        if faces.size == 0:
            faces = np.zeros((0, 3), dtype=np.int64)
        if faces.ndim != 2 or faces.shape[1] != 3 \
                or not np.issubdtype(faces.dtype, np.integer):
            raise DccContractError(
                f"faces must be (m, 3) integer triangles, not {faces.shape} "
                f"{faces.dtype}")
        faces = faces.astype(np.int64)
        if faces.size and (faces.min() < 0 or faces.max() >= len(positions)):
            raise DccContractError(
                f"faces index outside 0..{len(positions) - 1}")
        owners = tuple(self.face_owner)
        materials = tuple(self.face_material)
        if len(owners) != len(faces) or len(materials) != len(faces):
            raise DccContractError(
                f"{len(faces)} faces need {len(faces)} owners and materials, "
                f"not {len(owners)} and {len(materials)}")
        for label in owners + materials:
            if not isinstance(label, str) or not label:
                raise DccContractError(
                    "every face owner and material is a non-empty string")
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "face_owner", owners)
        object.__setattr__(self, "face_material", materials)
        object.__setattr__(self, "uv_seam_vertices",
                           frozenset(int(v) for v in self.uv_seam_vertices))

    def __eq__(self, other) -> bool:
        if not isinstance(other, IndexedMesh):
            return NotImplemented
        return (np.array_equal(self.positions, other.positions)
                and np.array_equal(self.faces, other.faces)
                and self.face_owner == other.face_owner
                and self.face_material == other.face_material
                and self.uv_seam_vertices == other.uv_seam_vertices)

    __hash__ = None  # type: ignore[assignment]

    @property
    def vertex_count(self) -> int:
        return int(len(self.positions))

    @property
    def face_count(self) -> int:
        return int(len(self.faces))

    @property
    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        if not len(self.positions):
            zero = np.zeros(3)
            return zero, zero
        return self.positions.min(axis=0), self.positions.max(axis=0)

    @property
    def bbox_diagonal(self) -> float:
        low, high = self.bbox
        return float(np.linalg.norm(high - low))


# ------------------------------------------------------------ topology


def _edge_keys(faces: np.ndarray) -> np.ndarray:
    """(3m, 2) sorted vertex pairs, one row per face edge."""
    if not len(faces):
        return np.zeros((0, 2), dtype=np.int64)
    a = faces[:, [0, 1, 2]].reshape(-1)
    b = faces[:, [1, 2, 0]].reshape(-1)
    return np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1)


def _edge_use(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique edges and how many faces use each."""
    keys = _edge_keys(faces)
    if not len(keys):
        return keys, np.zeros(0, dtype=np.int64)
    unique, counts = np.unique(keys, axis=0, return_counts=True)
    return unique, counts


def boundary_edges(mesh: IndexedMesh) -> list[tuple[int, int]]:
    """Edges used by exactly one face."""
    unique, counts = _edge_use(mesh.faces)
    return [tuple(int(x) for x in row) for row in unique[counts == 1]]


def boundary_vertices(mesh: IndexedMesh) -> set[int]:
    return {v for edge in boundary_edges(mesh) for v in edge}


def boundary_loops(mesh: IndexedMesh) -> list[list[int]]:
    """The open-boundary rings as vertex-index lists, in a canonical
    order (each started at its lowest index, walked towards the smaller
    neighbour, rings sorted by first vertex). A boundary vertex with
    other than two boundary neighbours is a pinch or a T-junction and
    is refused: a ring that cannot be walked is not one anyone can
    preserve."""
    neighbours: dict[int, set[int]] = {}
    for a, b in boundary_edges(mesh):
        neighbours.setdefault(a, set()).add(b)
        neighbours.setdefault(b, set()).add(a)
    bad = sorted(v for v, ns in neighbours.items() if len(ns) != 2)
    if bad:
        raise DccContractError(
            f"boundary vertices {bad[:8]} have other than two boundary "
            f"neighbours; the open boundary is not a set of simple rings")
    rings: list[list[int]] = []
    seen: set[int] = set()
    for start in sorted(neighbours):
        if start in seen:
            continue
        ring = [start]
        seen.add(start)
        previous, current = start, min(neighbours[start])
        while current != start:
            ring.append(current)
            seen.add(current)
            previous, current = current, next(iter(neighbours[current] - {previous}))
        rings.append(ring)
    return rings


def _components(mesh: IndexedMesh) -> np.ndarray:
    """Component label per vertex (union-find over face edges);
    unreferenced vertices get their own label."""
    n = mesh.vertex_count
    parent = np.arange(n)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in _edge_keys(mesh.faces).tolist():
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.asarray([find(v) for v in range(n)])


def component_count(mesh: IndexedMesh) -> int:
    """Connected components among REFERENCED vertices."""
    if not mesh.face_count:
        return 0
    labels = _components(mesh)
    referenced = np.unique(mesh.faces)
    return int(len(np.unique(labels[referenced])))


def owners(mesh: IndexedMesh) -> list[str]:
    return sorted(set(mesh.face_owner))


def owner_of_vertex(mesh: IndexedMesh) -> list[str | None]:
    """The owner of every vertex, from its faces. A vertex used by faces
    of two owners is a MERGE and is refused: an owner boundary is not a
    shared vertex. Unreferenced vertices are None."""
    seen: list[str | None] = [None] * mesh.vertex_count
    for face, owner in zip(mesh.faces.tolist(), mesh.face_owner):
        for v in face:
            if seen[v] is None:
                seen[v] = owner
            elif seen[v] != owner:
                raise DccContractError(
                    f"vertex {v} is shared by owner {seen[v]!r} and owner "
                    f"{owner!r}; two owners meeting at a vertex is a merge, "
                    f"and a merge is never a simplification's to make")
    return seen


def components_by_owner(mesh: IndexedMesh) -> dict[str, int]:
    """Connected shells per owner."""
    out: dict[str, set[int]] = {}
    if not mesh.face_count:
        return {}
    labels = _components(mesh)
    for face, owner in zip(mesh.faces.tolist(), mesh.face_owner):
        out.setdefault(owner, set()).add(int(labels[face[0]]))
    return {owner: len(shells) for owner, shells in sorted(out.items())}


def seam_vertices(mesh: IndexedMesh) -> set[int]:
    """Vertices whose incident faces do not agree on material, plus the
    caller's UV seam flags."""
    seen: dict[int, str] = {}
    seams: set[int] = set(mesh.uv_seam_vertices)
    for face, material in zip(mesh.faces.tolist(), mesh.face_material):
        for v in face:
            if v in seams:
                continue
            if v not in seen:
                seen[v] = material
            elif seen[v] != material:
                seams.add(v)
    return seams


def _face_normals(mesh: IndexedMesh) -> np.ndarray:
    p = mesh.positions
    f = mesh.faces
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    length = np.linalg.norm(n, axis=1, keepdims=True)
    length[length == 0] = 1.0
    return n / length


def _edge_dihedrals(mesh: IndexedMesh) -> dict[tuple[int, int], float]:
    """Unsigned dihedral angle in degrees for every edge shared by
    exactly two faces."""
    normals = _face_normals(mesh)
    faces_on: dict[tuple[int, int], list[int]] = {}
    keys = _edge_keys(mesh.faces)
    for row, (a, b) in enumerate(keys.tolist()):
        faces_on.setdefault((a, b), []).append(row // 3)
    out: dict[tuple[int, int], float] = {}
    for edge, rows in faces_on.items():
        if len(rows) != 2:
            continue
        cosine = float(np.clip(abs(normals[rows[0]] @ normals[rows[1]]), -1.0, 1.0))
        out[edge] = math.degrees(math.acos(cosine))
    return out


def max_dihedral_deg(mesh: IndexedMesh, vertices: Iterable[int]) -> float:
    """The largest dihedral angle over edges with BOTH ends in
    `vertices`; 0.0 when there is no such edge."""
    region = {int(v) for v in vertices}
    if len(region) < 2:
        return 0.0
    best = 0.0
    for (a, b), angle in _edge_dihedrals(mesh).items():
        if a in region and b in region and angle > best:
            best = angle
    return best


# ------------------------------------------------------- intersections


def _tri_tri_intersects(v0, v1, v2, U0, U1, U2, eps: float) -> np.ndarray:
    """Moller's triangle-triangle test, one triangle against many.
    Returns a boolean per candidate; coplanar pairs are False."""
    n2 = np.cross(U1 - U0, U2 - U0)
    d2 = -np.einsum("ij,ij->i", n2, U0)
    dv = np.stack([n2 @ v0 + d2, n2 @ v1 + d2, n2 @ v2 + d2], axis=1)
    dv[np.abs(dv) < eps] = 0.0
    alive = ~((dv > 0).all(axis=1) | (dv < 0).all(axis=1))
    n1 = np.cross(v1 - v0, v2 - v0)
    d1 = -float(n1 @ v0)
    du = np.stack([U0 @ n1 + d1, U1 @ n1 + d1, U2 @ n1 + d1], axis=1)
    du[np.abs(du) < eps] = 0.0
    alive &= ~((du > 0).all(axis=1) | (du < 0).all(axis=1))
    coplanar = (dv == 0).all(axis=1) & (du == 0).all(axis=1)
    alive &= ~coplanar
    if not alive.any():
        return alive
    D = np.cross(n1[None, :], n2)
    axis = np.argmax(np.abs(D), axis=1)
    rows = np.arange(len(U0))
    V = np.stack([np.broadcast_to(v0, U0.shape), np.broadcast_to(v1, U0.shape),
                  np.broadcast_to(v2, U0.shape)], axis=1)        # (k, 3, 3)
    U = np.stack([U0, U1, U2], axis=1)
    vp = V[rows, :, axis]                                        # (k, 3)
    up = U[rows, :, axis]

    def interval(pp, d):
        d0, d1, d2_ = d[:, 0], d[:, 1], d[:, 2]
        c1 = d0 * d1 > 0
        c2 = d0 * d2_ > 0
        c3 = (d1 * d2_ > 0) | (d0 != 0)
        c4 = d1 != 0
        o = np.select([c1, c2, c3, c4], [2, 1, 0, 1], default=2)
        p_ = (o + 1) % 3
        q = (o + 2) % 3
        do, dp, dq = d[rows, o], d[rows, p_], d[rows, q]
        vo, vpp, vq = pp[rows, o], pp[rows, p_], pp[rows, q]
        with np.errstate(divide="ignore", invalid="ignore"):
            a = vo + (vpp - vo) * np.where(do - dp != 0, do / (do - dp), 0.0)
            b = vo + (vq - vo) * np.where(do - dq != 0, do / (do - dq), 0.0)
        return np.minimum(a, b), np.maximum(a, b)

    lo1, hi1 = interval(vp, dv)
    lo2, hi2 = interval(up, du)
    overlap = (np.maximum(lo1, lo2) < np.minimum(hi1, hi2) - eps)
    return alive & overlap


def self_intersection_count(mesh: IndexedMesh) -> int:
    """Triangle pairs that cross, bounding-box pruned. Pairs sharing a
    vertex index are skipped (adjacency); coplanar overlaps are not
    counted; a degenerate (zero-area) triangle intersects nothing."""
    faces = mesh.faces
    m = len(faces)
    if m < 2:
        return 0
    P = mesh.positions
    tri = P[faces]                                       # (m, 3, 3)
    lo = tri.min(axis=1)
    hi = tri.max(axis=1)
    eps = 1e-9 * max(mesh.bbox_diagonal, 1e-12)
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    count = 0
    for i in range(m - 1):
        if area[i] <= eps:
            continue
        j = np.arange(i + 1, m)
        box = ((lo[j] <= hi[i] + eps).all(axis=1) & (hi[j] >= lo[i] - eps).all(axis=1))
        j = j[box]
        if not len(j):
            continue
        shared = ((faces[j][:, :, None] == faces[i][None, None, :]).any(axis=(1, 2)))
        j = j[~shared & (area[j] > eps)]
        if not len(j):
            continue
        hits = _tri_tri_intersects(tri[i, 0], tri[i, 1], tri[i, 2],
                                   tri[j, 0], tri[j, 1], tri[j, 2], eps)
        count += int(hits.sum())
    return count


# -------------------------------------------------------- distances


def nearest_vertices(points: np.ndarray, targets: np.ndarray
                     ) -> tuple[np.ndarray, np.ndarray]:
    """For every point, the index of the nearest target and the
    distance. Chunked brute force in numpy; fine at fixture scale and
    exact, which a grid keyed on one tolerance is not."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    if not len(targets):
        return (np.full(len(points), -1, dtype=np.int64),
                np.full(len(points), np.inf))
    index = np.empty(len(points), dtype=np.int64)
    distance = np.empty(len(points))
    for start in range(0, len(points), _CHUNK):
        block = points[start:start + _CHUNK]
        d = np.sqrt(((block[:, None, :] - targets[None, :, :]) ** 2).sum(axis=2))
        index[start:start + _CHUNK] = d.argmin(axis=1)
        distance[start:start + _CHUNK] = d.min(axis=1)
    return index, distance


def accumulated_error(before: IndexedMesh, after: IndexedMesh) -> dict:
    """One-sided nearest-VERTEX distance from every output vertex to the
    input's vertices: max, mean, and max relative to the input's box
    diagonal. Not a surface distance; see the module docstring."""
    if not after.vertex_count:
        return {"kind": "nearest-vertex", "max": 0.0, "mean": 0.0,
                "bbox_diagonal": before.bbox_diagonal, "relative_max": 0.0,
                "vertices_measured": 0}
    _idx, distance = nearest_vertices(after.positions, before.positions)
    diagonal = before.bbox_diagonal
    return {"kind": "nearest-vertex",
            "max": float(distance.max()), "mean": float(distance.mean()),
            "bbox_diagonal": diagonal,
            "relative_max": float(distance.max() / diagonal) if diagonal else 0.0,
            "vertices_measured": int(len(distance))}


# ------------------------------------------------------------- the map


def _region_indices(name: str, rows, vertex_count: int, kind: str) -> tuple[int, ...]:
    if not isinstance(name, str) or not name.strip():
        raise DccContractError(f"a {kind} region needs a name, not {name!r}")
    try:
        indices = sorted({int(v) for v in rows})
    except (TypeError, ValueError):
        raise DccContractError(
            f"{kind} region {name!r} must be a set of vertex indices") from None
    if not indices:
        raise DccContractError(f"{kind} region {name!r} is empty")
    if indices[0] < 0 or indices[-1] >= vertex_count:
        raise DccContractError(
            f"{kind} region {name!r} names vertex {indices[-1] if indices[-1] >= vertex_count else indices[0]}, "
            f"out of range for {vertex_count} vertices")
    return tuple(indices)


@dataclass(frozen=True)
class ProtectionMap:
    """One class per input vertex plus the regions, rings and seams it
    was built from. `fold_regions` maps a name to `vertices`,
    `min_dihedral_deg` and the `input_max_dihedral_deg` measured when
    the map was built."""

    classes: tuple[str, ...]
    frozen_regions: dict[str, tuple[int, ...]]
    priority_regions: dict[str, tuple[int, ...]]
    fold_regions: dict[str, dict]
    boundary_loops: tuple[tuple[int, ...], ...]
    seam_vertices: tuple[int, ...]
    lock_boundaries: bool = True

    def __post_init__(self) -> None:
        for cls in self.classes:
            if cls not in CLASSES:
                raise DccContractError(f"unknown protection class {cls!r}")
        object.__setattr__(self, "classes", tuple(self.classes))
        object.__setattr__(self, "frozen_regions",
                           {k: tuple(v) for k, v in self.frozen_regions.items()})
        object.__setattr__(self, "priority_regions",
                           {k: tuple(v) for k, v in self.priority_regions.items()})
        object.__setattr__(self, "fold_regions", {
            k: {"vertices": tuple(int(x) for x in v["vertices"]),
                "min_dihedral_deg": float(v["min_dihedral_deg"]),
                "input_max_dihedral_deg": float(v["input_max_dihedral_deg"])}
            for k, v in self.fold_regions.items()})
        object.__setattr__(self, "boundary_loops",
                           tuple(tuple(int(x) for x in ring)
                                 for ring in self.boundary_loops))
        object.__setattr__(self, "seam_vertices",
                           tuple(int(x) for x in self.seam_vertices))

    @property
    def vertex_count(self) -> int:
        return len(self.classes)

    def vertices_of(self, cls: str) -> list[int]:
        return [i for i, c in enumerate(self.classes) if c == cls]

    def counts(self) -> dict[str, int]:
        return {cls: sum(1 for c in self.classes if c == cls) for cls in CLASSES}

    def to_document(self) -> dict:
        # classes run-length encoded: the map is per vertex and long
        runs: list[list] = []
        for cls in self.classes:
            if runs and runs[-1][0] == cls:
                runs[-1][1] += 1
            else:
                runs.append([cls, 1])
        return {
            "schema": PROTECTION_SCHEMA,
            "vertex_count": self.vertex_count,
            "class_runs": runs,
            "counts": self.counts(),
            "frozen_regions": {k: list(v) for k, v in self.frozen_regions.items()},
            "priority_regions": {k: list(v) for k, v in self.priority_regions.items()},
            "fold_regions": {k: {"vertices": list(v["vertices"]),
                                 "min_dihedral_deg": v["min_dihedral_deg"],
                                 "input_max_dihedral_deg": v["input_max_dihedral_deg"]}
                             for k, v in self.fold_regions.items()},
            "boundary_loops": [list(ring) for ring in self.boundary_loops],
            "seam_vertices": list(self.seam_vertices),
            "lock_boundaries": self.lock_boundaries,
        }

    @classmethod
    def from_document(cls, document) -> "ProtectionMap":
        if not isinstance(document, dict) or document.get("schema") != PROTECTION_SCHEMA:
            raise DccContractError(
                f"not an {PROTECTION_SCHEMA} document: "
                f"{document.get('schema') if isinstance(document, dict) else document!r}")
        try:
            classes: list[str] = []
            for name, count in document["class_runs"]:
                classes += [name] * int(count)
            if len(classes) != int(document["vertex_count"]):
                raise DccContractError("class_runs do not cover vertex_count")
            return cls(
                classes=tuple(classes),
                frozen_regions={k: tuple(v) for k, v in document["frozen_regions"].items()},
                priority_regions={k: tuple(v) for k, v in document["priority_regions"].items()},
                fold_regions=dict(document.get("fold_regions", {})),
                boundary_loops=tuple(tuple(r) for r in document["boundary_loops"]),
                seam_vertices=tuple(document["seam_vertices"]),
                lock_boundaries=bool(document.get("lock_boundaries", True)))
        except (KeyError, TypeError, ValueError) as problem:
            raise DccContractError(
                f"unreadable protection map: {type(problem).__name__}: {problem}"
            ) from None


def build_protection(mesh: IndexedMesh, *, frozen_regions: Mapping[str, Iterable[int]],
                     priority_regions: Mapping[str, Iterable[int]],
                     fold_regions: Mapping[str, Iterable[int]] | None = None,
                     fold_min_dihedral_deg: float = DEFAULT_FOLD_MIN_DIHEDRAL_DEG,
                     lock_boundaries: bool = True) -> ProtectionMap:
    """Build the map from the INPUT mesh. Refuses a vertex shared by two
    owners, a region out of range or empty, and a declared fold whose
    input dihedral is already below the threshold (nothing to preserve)."""
    if not isinstance(mesh, IndexedMesh):
        raise DccContractError(
            f"build_protection takes an IndexedMesh, not {type(mesh).__name__}")
    owner_of_vertex(mesh)                     # refuses a shared vertex
    n = mesh.vertex_count
    frozen = {name: _region_indices(name, rows, n, "frozen")
              for name, rows in dict(frozen_regions).items()}
    priority = {name: _region_indices(name, rows, n, "priority")
                for name, rows in dict(priority_regions).items()}
    if isinstance(fold_min_dihedral_deg, bool) or not isinstance(
            fold_min_dihedral_deg, (int, float)) or not 0 < fold_min_dihedral_deg <= 180:
        raise DccContractError(
            f"fold_min_dihedral_deg must be in (0, 180], not {fold_min_dihedral_deg!r}")
    folds: dict[str, dict] = {}
    for name, rows in dict(fold_regions or {}).items():
        indices = _region_indices(name, rows, n, "fold")
        measured = max_dihedral_deg(mesh, indices)
        if measured < fold_min_dihedral_deg:
            raise DccContractError(
                f"fold region {name!r} has a maximum input dihedral of "
                f"{measured:.2f} degrees, below the {fold_min_dihedral_deg} "
                f"degree threshold; a fold that is not folded in the input "
                f"cannot be preserved, so it is not one")
        folds[name] = {"vertices": indices,
                       "min_dihedral_deg": float(fold_min_dihedral_deg),
                       "input_max_dihedral_deg": measured}
    loops = boundary_loops(mesh)
    boundary = {v for ring in loops for v in ring}
    seams = seam_vertices(mesh)
    classes = [FREE] * n
    for name, rows in priority.items():
        for v in rows:
            classes[v] = PRIORITY
    for v in seams:
        classes[v] = SEAM
    for v in boundary:
        classes[v] = LOCKED if lock_boundaries else BORDER
    for name, rows in frozen.items():
        for v in rows:
            classes[v] = LOCKED
    return ProtectionMap(classes=tuple(classes), frozen_regions=frozen,
                         priority_regions=priority, fold_regions=folds,
                         boundary_loops=tuple(tuple(r) for r in loops),
                         seam_vertices=tuple(sorted(seams)),
                         lock_boundaries=bool(lock_boundaries))


# ------------------------------------------------------------ the walls


@dataclass(frozen=True)
class PreservationReport:
    walls: list[str]
    measurements: dict


def _tolerance(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value) or value < 0:
        raise DccContractError(
            f"{name} must be a finite non-negative number, not {value!r}")
    return float(value)


def _lost(points: np.ndarray, targets: np.ndarray, tolerance: float) -> np.ndarray:
    """Boolean per point: no target within tolerance."""
    if not len(points):
        return np.zeros(0, dtype=bool)
    _idx, distance = nearest_vertices(points, targets)
    return distance > tolerance


def _shares(mesh: IndexedMesh) -> dict[tuple[str, str], float]:
    counts: dict[tuple[str, str], int] = {}
    for owner, material in zip(mesh.face_owner, mesh.face_material):
        counts[(owner, material)] = counts.get((owner, material), 0) + 1
    total = mesh.face_count or 1
    return {k: v / total for k, v in counts.items()}


def measure_preservation(before: ProtectionMap, before_mesh: IndexedMesh,
                         after_mesh: IndexedMesh, *, locked_tolerance: float,
                         priority_tolerance: float,
                         material_share_tolerance: float = DEFAULT_MATERIAL_SHARE_TOLERANCE
                         ) -> PreservationReport:
    """Every wall, collected, plus the measurements behind them."""
    if not isinstance(before, ProtectionMap):
        raise DccContractError(
            f"measure_preservation takes a ProtectionMap, not {type(before).__name__}")
    for mesh in (before_mesh, after_mesh):
        if not isinstance(mesh, IndexedMesh):
            raise DccContractError(
                f"meshes must be IndexedMesh, not {type(mesh).__name__}")
    if before.vertex_count != before_mesh.vertex_count:
        raise DccContractError(
            f"the protection map covers {before.vertex_count} vertices and "
            f"the input mesh has {before_mesh.vertex_count}; the map was "
            f"built for another mesh")
    locked_tolerance = _tolerance("locked_tolerance", locked_tolerance)
    priority_tolerance = _tolerance("priority_tolerance", priority_tolerance)
    share_tolerance = _tolerance("material_share_tolerance", material_share_tolerance)
    walls: list[str] = []
    P_in, P_out = before_mesh.positions, after_mesh.positions
    measurements: dict = {}

    # ---- [protected-moved]
    locked = before.vertices_of(LOCKED)
    measurements["locked_checked"] = len(locked)
    if locked:
        lost = _lost(P_in[locked], P_out, locked_tolerance)
        measurements["locked_lost"] = int(lost.sum())
        if lost.any():
            lost_set = {locked[i] for i in np.nonzero(lost)[0]}
            named = []
            for name, rows in before.frozen_regions.items():
                hit = lost_set & set(rows)
                if hit:
                    named.append(f"{name} ({len(hit)} of {len(rows)})")
            ring_hits = sum(1 for ring in before.boundary_loops
                            if lost_set & set(ring))
            if ring_hits:
                named.append(f"{ring_hits} boundary ring(s)")
            walls.append(
                f"[protected-moved] {len(lost_set)} of {len(locked)} LOCKED "
                f"vertices have no output vertex within {locked_tolerance!r}: "
                f"{', '.join(named) or 'unnamed'}; a frozen interface moved")
    else:
        measurements["locked_lost"] = 0

    # ---- [crack]
    in_boundary = sorted({v for ring in before.boundary_loops for v in ring})
    out_boundary = sorted(boundary_vertices(after_mesh))
    measurements["boundary_vertices"] = (len(in_boundary), len(out_boundary))
    crack: list[str] = []
    if in_boundary:
        if out_boundary:
            missing = _lost(P_in[in_boundary], P_out[out_boundary], locked_tolerance)
        else:
            missing = np.ones(len(in_boundary), dtype=bool)
        if missing.any():
            missing_set = {in_boundary[i] for i in np.nonzero(missing)[0]}
            per_ring = [len(missing_set & set(ring)) for ring in before.boundary_loops]
            crack.append(
                f"{int(missing.sum())} of {len(in_boundary)} input boundary ring "
                f"vertices have no output BOUNDARY vertex within "
                f"{locked_tolerance!r} (per ring: {per_ring})")
    if out_boundary:
        if in_boundary:
            new = _lost(P_out[out_boundary], P_in[in_boundary], locked_tolerance)
        else:
            new = np.ones(len(out_boundary), dtype=bool)
        if new.any():
            new_set = {out_boundary[i] for i in np.nonzero(new)[0]}
            new_edges = sum(1 for a, b in boundary_edges(after_mesh)
                            if a in new_set or b in new_set)
            where = "closed input" if not in_boundary else "an open component's interior"
            crack.append(
                f"{new_edges} new boundary edge(s) on {int(new.sum())} vertices "
                f"the input had no boundary at ({where}); a {'closed' if not in_boundary else 'sealed'} "
                f"surface opened")
    try:
        out_rings = len(boundary_loops(after_mesh))
        if out_rings != len(before.boundary_loops) and not crack:
            crack.append(f"{out_rings} output boundary ring(s) for "
                         f"{len(before.boundary_loops)} input ring(s)")
    except DccContractError as problem:
        crack.append(f"the output boundary cannot be walked as rings ({problem})")
    if crack:
        walls.append("[crack] " + "; ".join(crack))

    # ---- [owner-merged]
    in_owners = components_by_owner(before_mesh)
    out_owners = components_by_owner(after_mesh)
    measurements["owner_components"] = out_owners
    merged: list[str] = []
    for owner, shells in in_owners.items():
        got = out_owners.get(owner, 0)
        if got < shells:
            merged.append(f"owner {owner!r} has {got} shell(s) for {shells} in the input")
    extra = sorted(set(out_owners) - set(in_owners))
    if extra:
        merged.append(f"owners {extra} appeared that the input did not have")
    if after_mesh.face_count and before_mesh.face_count:
        try:
            in_owner_of = owner_of_vertex(before_mesh)
            nearest, _d = nearest_vertices(P_out, P_in)
            mapped = np.asarray([in_owner_of[i] or "" for i in nearest], dtype=object)
            face_owners = mapped[after_mesh.faces]                    # (m, 3)
            two = (face_owners[:, 0] != face_owners[:, 1]) | (face_owners[:, 0] != face_owners[:, 2])
            labels = np.asarray(after_mesh.face_owner, dtype=object)
            wrong = (~two) & (face_owners[:, 0] != labels)
            if two.any():
                merged.append(
                    f"{int(two.sum())} output face(s) span two owners' vertices")
            if wrong.any():
                pairs = sorted({(str(labels[i]), str(face_owners[i, 0]))
                                for i in np.nonzero(wrong)[0]})
                merged.append(
                    f"{int(wrong.sum())} output face(s) labelled {pairs[0][0]!r} lie on "
                    f"owner {pairs[0][1]!r}'s surface"
                    + (f" (and {len(pairs) - 1} more pairing(s))" if len(pairs) > 1 else ""))
        except DccContractError as problem:
            merged.append(str(problem))
    if merged:
        walls.append("[owner-merged] " + "; ".join(merged)
                     + "; separate owners came back joined, which is ownership "
                       "merging and is never a simplification's to decide")

    # ---- [material-changed]
    in_shares = _shares(before_mesh)
    out_shares = _shares(after_mesh)
    measurements["material_shares"] = {f"{o}/{m}": s for (o, m), s in sorted(out_shares.items())}
    changed: list[str] = []
    if set(in_shares) != set(out_shares):
        lost_pairs = sorted(set(in_shares) - set(out_shares))
        new_pairs = sorted(set(out_shares) - set(in_shares))
        changed.append(
            f"(owner, material) pairs changed: lost {lost_pairs}, new {new_pairs}")
    for pair, share in in_shares.items():
        drift = abs(out_shares.get(pair, 0.0) - share)
        if drift > share_tolerance and pair in out_shares:
            changed.append(
                f"{pair[0]}/{pair[1]} face share moved {share:.3f} -> "
                f"{out_shares[pair]:.3f} (drift {drift:.3f} > {share_tolerance!r})")
    if changed:
        walls.append("[material-changed] " + "; ".join(changed)
                     + "; a material boundary is an authored decision")

    # ---- [intersections-increased]
    before_hits = self_intersection_count(before_mesh)
    after_hits = self_intersection_count(after_mesh)
    measurements["self_intersections"] = (before_hits, after_hits)
    if after_hits > before_hits:
        walls.append(
            f"[intersections-increased] {after_hits} > {before_hits} self-"
            f"intersecting triangle pairs; the simplification folded the "
            f"surface through itself")

    # ---- [priority-lost]
    priority = before.vertices_of(PRIORITY)
    measurements["priority_checked"] = len(priority)
    if priority:
        lost = _lost(P_in[priority], P_out, priority_tolerance)
        measurements["priority_lost"] = int(lost.sum())
        if lost.any():
            lost_set = {priority[i] for i in np.nonzero(lost)[0]}
            named = [f"{name} ({len(lost_set & set(rows))} of {len(rows)})"
                     for name, rows in before.priority_regions.items()
                     if lost_set & set(rows)]
            walls.append(
                f"[priority-lost] {len(lost_set)} of {len(priority)} PRIORITY "
                f"vertices have no output vertex within {priority_tolerance!r}: "
                f"{', '.join(named)}; a feature that should survive did not")
    else:
        measurements["priority_lost"] = 0

    # ---- [fold-flattened]
    folds: dict[str, dict] = {}
    for name, fold in before.fold_regions.items():
        rows = list(fold["vertices"])
        region = set(rows)
        edges = [(a, b) for a, b in _edge_keys(before_mesh.faces).tolist()
                 if a in region and b in region]
        lengths = [float(np.linalg.norm(P_in[a] - P_in[b])) for a, b in edges]
        radius = FOLD_RADIUS_FACTOR * (float(np.median(lengths)) if lengths else 0.0)
        radius = max(radius, priority_tolerance)
        near = np.zeros(after_mesh.vertex_count, dtype=bool)
        if after_mesh.vertex_count:
            _idx, distance = nearest_vertices(P_out, P_in[rows])
            near = distance <= radius
        measured = max_dihedral_deg(after_mesh, np.nonzero(near)[0].tolist())
        folds[name] = {"input_max_dihedral_deg": fold["input_max_dihedral_deg"],
                       "output_max_dihedral_deg": measured,
                       "min_dihedral_deg": fold["min_dihedral_deg"],
                       "output_vertices_inspected": int(near.sum()),
                       "radius": radius}
        if measured < fold["min_dihedral_deg"]:
            walls.append(
                f"[fold-flattened] fold {name!r}: output max dihedral "
                f"{measured:.2f} degrees over {int(near.sum())} vertices within "
                f"{radius:.4g} of the region, below the {fold['min_dihedral_deg']:g} "
                f"degree threshold (input {fold['input_max_dihedral_deg']:.2f}); "
                f"the fold was smoothed away")
    measurements["folds"] = folds
    measurements["accumulated_error"] = accumulated_error(before_mesh, after_mesh)
    measurements["seam_vertices"] = len(before.seam_vertices)
    return PreservationReport(walls=walls, measurements=measurements)


def verify_protection(before: ProtectionMap, before_mesh: IndexedMesh,
                      after_mesh: IndexedMesh, *, locked_tolerance: float,
                      priority_tolerance: float,
                      material_share_tolerance: float = DEFAULT_MATERIAL_SHARE_TOLERANCE
                      ) -> list[str]:
    """The walls alone; see `measure_preservation`."""
    return measure_preservation(
        before, before_mesh, after_mesh, locked_tolerance=locked_tolerance,
        priority_tolerance=priority_tolerance,
        material_share_tolerance=material_share_tolerance).walls
