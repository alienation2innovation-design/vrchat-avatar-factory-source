"""The Lord Z hand sources and the measurements each side makes on its own.

Host-side numpy; `bpy` is never imported here. The Blender author
(`hands_digits.py`) hands this module points, triangles, weights and
frames and consumes what comes back.

THE BINDINGS. hand4-a (`meshy-hand4a-right/model.glb`, digest
4dfb9985...) is the RIGHT appearance source; there is no left source.
The left derivative is the recorded reflection of the right source
about its own x-centre with face winding reversed, and it grants no
anatomy: `left_anatomy_status` is UNMEASURED until the reflected
surface is measured like any other. P-8k left (7f17bd...) and right
(d2b008...) are the five-digit topology candidates, each carrying
exactly 7,999 hand triangles before the wrist adapter.

WHAT IS NEVER DONE HERE. No landmark is mirrored from the other side,
no length is a fraction of another digit, nothing is substituted:
`measure_side` is `factory.handmap.landmark_record.produce_side`, whose
every failure RAISES with its measurement. The old part-side attachment
records (`contracts/attachment/hand4a-*.json`) and the old body collar
are not sources of anything and are refused by name in the author.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from factory.handmap import landmark_record as lr
from factory.handmap import ringchain as rc

HAND4A_SHA256 = "4dfb9985181c00bc8fd10c04b56407b0a777f6167ad9fd283d261e9765805aa0"
P8K_LEFT_SHA256 = "7f17bd6a49b5c01be8762153a3f473b3e8c8166f28cc5ca167138a5ee95d27f9"
P8K_RIGHT_SHA256 = "d2b008d50254111be3a74e97e0253407933a1dbc1ba4ab427529b994955296c7"

#: P-8k hand triangles per side before the adapter. Measured on the
#: candidates in Blender (tests/integration/test_lord_z_hands_blender.py).
P8K_HAND_TRIANGLES = 7999

CUFF_ROLE = "REMOVABLE_GARMENT"

HAND_BONE_PREFIXES = {
    "Left": ("LeftHand", "LeftThumb", "LeftIndex", "LeftMiddle", "LeftRing",
             "LeftLittle"),
    "Right": ("RightHand", "RightThumb", "RightIndex", "RightMiddle",
              "RightRing", "RightLittle"),
}


class HandSourceError(ValueError):
    """A source, side or surface this pipeline refuses."""


@dataclass(frozen=True, slots=True)
class SourceBinding:
    source_id: str
    sha256: str
    side: str
    role: str


RIGHT_SOURCE = SourceBinding("meshy-hand4a-right/model.glb", HAND4A_SHA256,
                             "Right", "APPEARANCE")
P8K_SOURCES = {
    "Left": SourceBinding("p1-ladder-v4-p-8k/left/candidate.blend",
                          P8K_LEFT_SHA256, "Left", "TOPOLOGY"),
    "Right": SourceBinding("p1-ladder-v4-p-8k/right/candidate.blend",
                           P8K_RIGHT_SHA256, "Right", "TOPOLOGY"),
}
_BY_ID = {b.source_id: b for b in (RIGHT_SOURCE, *P8K_SOURCES.values())}


def bind_snapshot(row) -> SourceBinding:
    """The binding a snapshot row satisfies, at its exact digest only."""
    binding = _BY_ID.get(row.get("source_id"))
    if binding is None:
        raise HandSourceError(f"{row.get('source_id')!r} is not a hand source")
    if row.get("sha256") != binding.sha256:
        raise HandSourceError(
            f"{binding.source_id} arrives at digest {row.get('sha256')}, not "
            f"the bound {binding.sha256}")
    return binding


# --- meshes and the reflection ----------------------------------------------------------

@dataclass(frozen=True)
class HandSourceMesh:
    source_id: str
    sha256: str
    side: str
    derivation: str                     # SOURCE | REFLECTED
    points: np.ndarray
    triangles: np.ndarray
    anatomy_status: str = "UNMEASURED"

    @property
    def center_x(self) -> float:
        """The x-centre of the bounding box: the reflection plane."""
        x = np.asarray(self.points, dtype=np.float64)[:, 0]
        return float((x.min() + x.max()) / 2.0)


@dataclass(frozen=True)
class ReflectionResult:
    matrix: np.ndarray
    face_winding_reversed: bool
    source_sha256: str
    left_anatomy_status: str
    mesh: HandSourceMesh


def _translation(tx: float) -> np.ndarray:
    m = np.eye(4)
    m[0, 3] = tx
    return m


def reflect_right_source_to_left(mesh: HandSourceMesh) -> ReflectionResult:
    """The recorded reflection: T(cx) @ diag(-1, 1, 1, 1) @ T(-cx), applied
    to the RIGHT hand4-a source only, with face winding reversed so the
    result faces outward. Anatomy is not granted by the transform."""
    if mesh.side != "Right" or mesh.derivation != "SOURCE":
        raise HandSourceError(
            f"only the Right SOURCE mesh is reflected; got side={mesh.side} "
            f"derivation={mesh.derivation}")
    if mesh.sha256 != HAND4A_SHA256:
        raise HandSourceError(
            f"the right source must be hand4-a ({HAND4A_SHA256}); got {mesh.sha256}")
    cx = mesh.center_x
    matrix = _translation(cx) @ np.diag([-1.0, 1.0, 1.0, 1.0]) @ _translation(-cx)
    pts = np.asarray(mesh.points, dtype=np.float64)
    homogeneous = np.c_[pts, np.ones(pts.shape[0])]
    reflected = (matrix @ homogeneous.T).T[:, :3]
    tris = np.asarray(mesh.triangles, dtype=np.int64)[:, [0, 2, 1]]
    left = HandSourceMesh(mesh.source_id, mesh.sha256, "Left", "REFLECTED",
                          reflected, tris, anatomy_status="UNMEASURED")
    return ReflectionResult(matrix, True, mesh.sha256, "UNMEASURED", left)


def require_measurable(mesh: HandSourceMesh) -> HandSourceMesh:
    """A Right SOURCE, or a Left REFLECTED derivative. Nothing else."""
    if mesh.side == "Right" and mesh.derivation == "SOURCE":
        return mesh
    if mesh.side == "Left" and mesh.derivation == "REFLECTED":
        return mesh
    raise HandSourceError(
        f"a {mesh.side} mesh with derivation {mesh.derivation} is not "
        f"measurable: no left source is bound, so a Left mesh must be the "
        f"recorded reflected derivative, and a Right mesh must be the source")


# --- measurement -----------------------------------------------------------------------------

def measure_side(points, triangles, edges, frame, wrist_ring, *, side,
                 mesh_sha256, unit_to_m=1.0, wrist_source_kind="ANATOMY"):
    """One side's landmark block, measured on THIS mesh. Raises on every
    landmark it cannot extract; there is no argument that would ask it
    to mirror, borrow or take a fraction."""
    return lr.produce_side(points, triangles, edges, frame, wrist_ring,
                           side=side, mesh_sha256=mesh_sha256,
                           wrist_source_kind=wrist_source_kind,
                           unit_to_m=unit_to_m)


def digit_bones(record, contract) -> list:
    """All thirty digit bones, both sides, from a VALIDATED record only:
    fifteen per side, head and tail on consecutive measured landmarks.
    An invalid record raises before a single bone exists."""
    bones = []
    for side in ("Left", "Right"):
        bones.extend(rc.digit_bones_from_record(record, side, contract=contract))
    if len(bones) != 30:
        raise HandSourceError(f"{len(bones)} digit bones from the record, not 30")
    return bones


# --- the P-8k hand region ------------------------------------------------------------

@dataclass(frozen=True)
class HandRegion:
    side: str
    vertices: np.ndarray                # bool: dominant weight is a hand bone
    boundary: np.ndarray                # region vertices with an edge out
    part: np.ndarray                    # bool: weight ENTIRELY on hand bones
    part_boundary: np.ndarray           # part vertices with an edge out: the seam ring
    label_rule: str = "region: dominant weight, no floor; part: hand weight sums to 1"


def _boundary_of(mask, edges):
    e0, e1 = mask[edges[:, 0]], mask[edges[:, 1]]
    crossing = e0 != e1
    return np.unique(np.where(e0[crossing], edges[crossing, 0], edges[crossing, 1]))


def hand_region(weights, names, *, side, edges, part_tolerance=1e-6) -> HandRegion:
    """Two sets, both from the weights the candidate ships.

    REGION: every vertex whose DOMINANT weight is a hand-side bone (the
    foundation probe's rule) -- the influence the hand's weights carry.

    PART: every vertex whose weight lies ENTIRELY on hand-side bones.
    Measured 2026-09-11 on both P-8k candidates: the part is exactly
    the welded hand -- 4,031 / 4,028 vertices, 7,999 triangles, one
    boundary loop of 61 / 55 vertices -- while the dominant region also
    takes the first collar rows (4,201 / 4,179 vertices, 8,329 / 8,289
    triangles), because a collar row blends Hand with the arm and Hand
    still dominates. The part's boundary is the seam ring; the region's
    boundary is a collar row that merely has the same vertex count.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 2 or weights.shape[1] != len(names):
        raise HandSourceError("weights must be (vertices, bones) matching names")
    prefixes = HAND_BONE_PREFIXES[side]
    is_hand_bone = np.array([str(n).startswith(prefixes) for n in names])
    dominant = weights.argmax(axis=1)
    has_weight = weights.max(axis=1) > 0.0
    mask = is_hand_bone[dominant] & has_weight
    hand_sum = weights[:, is_hand_bone].sum(axis=1) if is_hand_bone.any() else np.zeros(weights.shape[0])
    part = np.abs(hand_sum - 1.0) <= part_tolerance
    edges = np.asarray(edges, dtype=np.int64)
    return HandRegion(side, mask, _boundary_of(mask, edges), part,
                      _boundary_of(part, edges))


def hand_triangle_count(triangles, vertex_mask) -> int:
    tris = np.asarray(triangles, dtype=np.int64)
    mask = np.asarray(vertex_mask, dtype=bool)
    return int(np.count_nonzero(mask[tris].all(axis=1)))


def require_hand_triangles(count: int, *, side: str) -> int:
    if int(count) != P8K_HAND_TRIANGLES:
        raise HandSourceError(
            f"{side} P-8k carries {count} hand triangles before the adapter, "
            f"not the {P8K_HAND_TRIANGLES} the selected candidate has; this "
            f"is not the selected topology")
    return int(count)


# --- local frames and preservation ------------------------------------------------

@dataclass(frozen=True)
class LocalFrame:
    origin: np.ndarray
    axes: np.ndarray                    # rows: local x, y, z in world


def place(points_local, frame: LocalFrame) -> np.ndarray:
    return np.asarray(frame.origin, dtype=np.float64) + \
        np.asarray(points_local, dtype=np.float64) @ np.asarray(frame.axes, dtype=np.float64)


def to_local(points_world, frame: LocalFrame) -> np.ndarray:
    return (np.asarray(points_world, dtype=np.float64)
            - np.asarray(frame.origin, dtype=np.float64)) @ \
        np.asarray(frame.axes, dtype=np.float64).T


def preservation_report(before_local, after_local, adapter_mask,
                        frame: LocalFrame) -> dict:
    """Per-vertex delta in the part's local frame, split by the declared
    adapter mask. The author edits local coordinates and places the part
    once, so outside the mask the delta is exactly zero or it is a move."""
    before = np.asarray(before_local, dtype=np.float64)
    after = np.asarray(after_local, dtype=np.float64)
    mask = np.asarray(adapter_mask, dtype=bool)
    if before.shape != after.shape or mask.shape[0] != before.shape[0]:
        raise HandSourceError("before, after and adapter mask must agree in size")
    delta = np.linalg.norm(after - before, axis=1)
    outside = delta[~mask]
    inside = delta[mask]
    return {
        "frame": {"origin_m": [float(v) for v in frame.origin],
                  "axes": [[float(v) for v in row] for row in frame.axes]},
        "vertices_outside_adapter": int((~mask).sum()),
        "vertices_inside_adapter": int(mask.sum()),
        "max_delta_outside_adapter_m": float(outside.max()) if outside.size else 0.0,
        "moved_outside_adapter": int(np.count_nonzero(outside > 0.0)),
        "max_delta_inside_adapter_m": float(inside.max()) if inside.size else 0.0,
    }


def require_preserved(report: dict) -> dict:
    if report["max_delta_outside_adapter_m"] != 0.0:
        raise HandSourceError(
            f"{report['moved_outside_adapter']} vertices moved outside the "
            f"adapter mask (max {report['max_delta_outside_adapter_m']:.3e} m); "
            f"the distal P-8k surface is preserved exactly or the candidate "
            f"is refused")
    return report


# --- the cuff and the wrist -----------------------------------------------------------

def cuff_is_part_of_wrist() -> bool:
    return False


def remove_cuff(triangles, cuff_face_mask) -> np.ndarray:
    tris = np.asarray(triangles, dtype=np.int64)
    mask = np.asarray(cuff_face_mask, dtype=bool)
    if mask.shape[0] != tris.shape[0]:
        raise HandSourceError("cuff face mask must cover every triangle")
    return tris[~mask]


def _boundary_loops(boundary_edges) -> list[list[int]]:
    """Closed cycles through undirected edges each vertex sees twice."""
    adjacency: dict[int, list[int]] = {}
    for a, b in boundary_edges:
        adjacency.setdefault(int(a), []).append(int(b))
        adjacency.setdefault(int(b), []).append(int(a))
    seen = set()
    loops = []
    for start in sorted(adjacency):
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        prev, cur = None, start
        while True:
            nxt = [v for v in adjacency[cur] if v != prev]
            if not nxt:
                break
            cur, prev = nxt[0], cur
            if cur == start:
                break
            if cur in seen:
                break
            seen.add(cur)
            loop.append(cur)
        loops.append(loop)
    return loops


def wrist_boundary_report(triangles, vertex_count: int) -> dict:
    """Boundary edges (one face), non-manifold edges (more than two) and
    the boundary loops of a triangle set."""
    tris = np.asarray(triangles, dtype=np.int64)
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    keys = edges[:, 0] * int(vertex_count) + edges[:, 1]
    uniq, counts = np.unique(keys, return_counts=True)
    boundary_keys = uniq[counts == 1]
    boundary_edges = np.c_[boundary_keys // int(vertex_count),
                           boundary_keys % int(vertex_count)]
    loops = _boundary_loops(boundary_edges)
    longest = max(loops, key=len) if loops else []
    return {
        "boundary_edges": int(boundary_edges.shape[0]),
        "non_manifold_edges": int(np.count_nonzero(counts > 2)),
        "boundary_loops": len(loops),
        "boundary_vertices": len(longest),
        "loop": [int(v) for v in longest],
    }


def require_welded_wrist(report: dict, *, expected_ring) -> dict:
    ring = {int(v) for v in np.asarray(expected_ring).tolist()}
    if report["non_manifold_edges"]:
        raise HandSourceError(
            f"{report['non_manifold_edges']} non-manifold edges at the wrist")
    if report["boundary_loops"] != 1:
        raise HandSourceError(
            f"the wrist leaves {report['boundary_loops']} boundary loops, not one")
    if set(report["loop"]) != ring:
        raise HandSourceError(
            "the wrist boundary is not the wrist ring: a cuff face or an "
            "unwelded edge was left behind")
    return report
