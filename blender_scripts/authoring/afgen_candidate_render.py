"""AF-NEURAL lane C — an arbitrary .glb becomes four pictures.

    arbitrary .glb  ->  import  ->  normalize  ->  render 4 views  ->  boards

This is the lane that makes AFGEN visible. Every other lane in wave N1
produces JSON; this one produces the images that are the wave's entire
acceptance criterion, and it reaches done against the Lead-owned
fixture `tests/fixtures/afgen/fixture_head.glb` so that it does not
wait on a GPU, a weight download or a neural mesh.

WHAT IT REFUSES, LOUDLY
    a non-mesh-only file, zero meshes, a non-finite coordinate, a
    vertex or face count above a stated ceiling, and a glTF node whose
    transform has a NEGATIVE determinant (a mirrored node is a mirrored
    character, and it is silent unless someone looks).

WHAT IT REPORTS RATHER THAN ASSUMES
    component count and watertightness are two different questions.
    The fixture is FOUR components while every edge is shared by
    exactly two faces, so `is_watertight` is True; an importer that
    reads watertight as "one solid" is wrong here, deliberately,
    because real neural output arrives with holes and loose parts.

NORMALIZATION IS THE REAL ENGINEERING
    Neural output arrives in an arbitrary normalized box. The accepted
    cameras live in the factory's world frame (+Z up, -Y front,
    +X = CHARACTER LEFT). Bridging those two decides whether tier-2
    scoring is possible at all in a later wave, so the exact 4x4 is
    recorded: it is measurement input and must be replayable.

    The transform is restricted to the 24 PROPER axis permutations.
    That is a deliberate limit, stated rather than hidden: generators
    emit axis-aligned output in a declared convention, and fitting a
    continuous residual pose here would be refitting a camera by
    another name, which this lane is forbidden to do. The continuous
    symmetry normal is still measured and its deviation from the chosen
    axis is REPORTED, so a later wave knows exactly how much residual
    pose it inherited.

    Because the rotation is proper by construction, the LEFT/RIGHT
    assignment is DEFINED by handedness (left = up x front) and is
    never measured. That is why chirality is reported separately: a
    mirrored candidate is geometrically a valid head and will satisfy
    every symmetric metric, so the only defence is to measure which
    side carries the unmatched mass and say so out loud.

THE RENDER RECIPE IS WAVE C / WAVE F's, VERBATIM
    Workbench, `film_transparent = True`, an RGBA read, silhouette from
    the ALPHA channel. The measured reason, so nobody rediscovers it:
    the Workbench background is NOT `world.color`; it renders a
    vertical GRADIENT (0.377 luma at the top, 0.427 at the bottom), so
    luma thresholding cannot extract a silhouette from it. Nothing is
    beautified: no materials beyond a flat grey, no lighting design, no
    retouching.

WHY BLENDER ONLY RASTERISES
    The child process receives plain verts and faces and a camera. It
    never imports the procedural head, never resolves a region set and
    never reads a landmark. Everything else -- validation,
    normalization, the alpha-versus-analytic check and the boards --
    happens in the parent and is therefore testable with no Blender at
    all.

WHAT THIS MODULE DOES NOT DO, DELIBERATELY
    It does not refit, adjust or select a camera; it consumes the
    ACCEPTED `factory/rc1g/data/pose_cameras.json` and nothing else.
    It produces NO similarity number, NO IoU against the reference and
    NO ranking. Tier-1 is a picture and a picture only. It approves
    nothing.

The layout idiom (`_panel`, `_row`) is taken from
`rc1g_challenger_render.py` and DELIBERATELY NOT CALLED: that module is
hard-wired to the procedural head through `AF_RC1_FELINE_REGION_DIR`,
which a GLB has no concept of, and its `build_boards` carries a known
live defect -- an unconditional `out.parent` / `out.parent.parent` join
that blocks every Wave-G lane's boards. Nothing here inherits it; every
path below is absolute or resolved against an explicit root.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts"),
           str(REPO_ROOT / "blender_scripts" / "authoring")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

AFGEN_RENDER_VERSION = "afgen-candidate-render-0.1.0"

# =====================================================================
# 0. Constants, pins and the rights record
# =====================================================================

#: Ceilings. A neural mesh above these is refused rather than limped
#: through: a 40-million-vertex import is a mistake somewhere upstream,
#: and finding out during a render is the worst time to find out.
MAX_VERTICES = 2_000_000
MAX_FACES = 4_000_000

#: The one image this wave may never read. Proved absent by hash.
EXCLUDED_REFERENCE_SHA256 = (
    "9eac8bfff422355f8a9bb8c599680ac5e9b60a18632679d4142985cf732cdf2c")

#: `assets/reference/lord-beeruz/`, relative to the repo root.
REFERENCE_DIR = Path("assets") / "reference" / "lord-beeruz"
REFERENCE_RECORD_PATHS = ("assets/REGISTRY.json",
                          "assets/reference/lord-beeruz/MANIFEST.json")
REFERENCE_REGISTRY_ASSET = "lord-beeruz-references"
CAMPAIGN = "afgen-n1-first-light"

#: Verbatim, and NOT compressed into one gate. Authorisation to run a
#: generator on our own source art says nothing about whether the
#: produced character may be sold.
RIGHTS = {
    "reference_ownership": "OWNED_ORIGINAL",
    "exact_reproduction": False,
    "neural_reconstruction_authorization":
        "allowed from owned project reference",
    "commercial_clearance":
        "PENDING - Beeruz protected-character + naming review (LB-17)",
    "commercial_use_cleared": False,
    "originality_note":
        "a higher similarity score never overrides an originality "
        "constraint, and this module produces no similarity score at "
        "all",
}

#: The world-frame head datum, MEASURED once from the current
#: procedural champion and pinned here so a render does not have to
#: build the procedural head to place a candidate.
#:
#: Provenance: `factory.rc1g.refcamera.candidate_mesh()`, candidate
#: `feline-head-2.0.0`, mesh digest below, `head_verts` (2667 points).
#: `tests/unit/generation_render/test_normalize.py` re-derives every
#: number here and fails if the champion moves, so the pin cannot rot
#: silently.
WORLD_HEAD_DATUM = {
    "source": "factory.rc1g.refcamera.candidate_mesh()['head_verts']",
    "candidate": "feline-head-2.0.0",
    "mesh_digest":
        "8e34c4345c90daac54b05e1cabe9479b8de0c43e45811284b2e9e200e8f626a0",
    "neck_plane_z": 1.450455,
    "crown_z": 1.911609,
    "head_height_m": 0.461154,
    "sagittal_centroid_y": -0.05377159992500938,
    "lateral_centre_x": 0.0,
}

#: The concept sheet states a ~2.1 m figure. Used only when the
#: candidate is measured to BE a full figure.
REFERENCE_FIGURE_HEIGHT_M = 2.1

#: Wave C's proven values, unchanged.
RENDER_ZOOM = 4
RENDER_DISTANCE = 5.0

VIEW_ORDER = ("sheet_front", "sheet_closeup", "sheet_profile",
              "sheet_three_quarter")

#: The one view whose authority is RESTRICTED, exactly as in every
#: other pack in this project.
RESTRICTED_VIEW = "sheet_three_quarter"

#: glTF is +Y up / -Z forward; Blender is +Z up. Blender's own importer
#: applies this conversion, so the pure reader applies it too and a
#: `blender`-marked test asserts the two agree to the float.
GLTF_TO_BLENDER = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)

AXIS_NAMES = ("x", "y", "z")

# Board palette. Green is avoided throughout for the reason RC1G
# recorded: the eyes, the tiara gems, the necklace pendant and the
# smoke in the reference are all saturated green, so a green marker
# over a green eye is unreadable exactly where a reader needs to look.
_BG = (14, 14, 18)
_INK = (232, 232, 232)
_DIM = (150, 150, 150)
_AMBER = (255, 196, 60)
_RULE = (70, 70, 82)
PAD = 18
PANEL_HEIGHT = 760
GLYPH_SCALE = 2
_LINE_H = 7 * GLYPH_SCALE + 6

#: Borrowed from a frozen module rather than reimplemented, and named
#: here for the same reason `pose_cameras.json` names its own borrowed
#: private helpers: a private name used across a module boundary is a
#: dependency and should be visible as one.
BORROWED_PRIVATE_NAMES = ("landmarks._draw_text",)


class CandidateImportError(RuntimeError):
    """A candidate mesh could not be read."""


class CandidateRefused(CandidateImportError):
    """A candidate mesh was read and then refused on a stated rule."""


class NormalizationRefused(RuntimeError):
    """The candidate's world frame could not be determined."""


class MirroredCandidate(RuntimeError):
    """The candidate's chirality contradicts the stated expectation."""


class BoardError(RuntimeError):
    """A comparison board could not be composed."""


class RenderRefused(RuntimeError):
    """A render could not be produced, or did not reproduce itself."""


# =====================================================================
# 1. Reading a GLB without Blender
# =====================================================================
#
# A pure reader exists so that every rule below -- the refusals, the
# component count, the whole normalization -- is testable with no
# Blender executable present. It reads glTF 2.0 binary only, which is
# what every provider in scope emits.

_GLB_MAGIC = 0x46546C67
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942

_COMPONENT_DTYPE = {
    5120: "<i1", 5121: "<u1", 5122: "<i2",
    5123: "<u2", 5125: "<u4", 5126: "<f4",
}
_TYPE_COUNT = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
               "MAT4": 16}

#: glTF primitive mode 4 is TRIANGLES. Anything else is not a surface
#: this lane can rasterise, and pretending otherwise would put points
#: or lines into a silhouette.
_MODE_TRIANGLES = 4


def _parse_glb(raw: bytes) -> tuple:
    if len(raw) < 12:
        raise CandidateImportError("not a GLB: shorter than a header")
    magic, version, length = struct.unpack_from("<III", raw, 0)
    if magic != _GLB_MAGIC:
        raise CandidateImportError(
            f"not a GLB: magic {magic:#x}, expected {_GLB_MAGIC:#x}")
    if version != 2:
        raise CandidateImportError(
            f"GLB version {version}; only glTF 2.0 is supported")
    if length > len(raw):
        raise CandidateImportError(
            f"GLB header claims {length} bytes, file holds {len(raw)}")
    offset, document, binary = 12, None, b""
    while offset + 8 <= length:
        chunk_length, chunk_type = struct.unpack_from("<II", raw, offset)
        payload = raw[offset + 8:offset + 8 + chunk_length]
        if len(payload) != chunk_length:
            raise CandidateImportError("truncated GLB chunk")
        if chunk_type == _CHUNK_JSON and document is None:
            document = json.loads(payload.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN and not binary:
            binary = payload
        offset += 8 + chunk_length
    if document is None:
        raise CandidateImportError("GLB carries no JSON chunk")
    return document, binary


def _accessor(document: dict, binary: bytes, index: int) -> np.ndarray:
    accessor = document["accessors"][index]
    if "sparse" in accessor:
        raise CandidateImportError(
            "sparse accessors are not supported; a partially described "
            "mesh would be silently wrong rather than obviously wrong")
    dtype = _COMPONENT_DTYPE.get(accessor["componentType"])
    if dtype is None:
        raise CandidateImportError(
            f"unknown componentType {accessor['componentType']}")
    per = _TYPE_COUNT.get(accessor["type"])
    if per is None:
        raise CandidateImportError(
            f"unsupported accessor type {accessor['type']!r}")
    count = accessor["count"] * per
    view = document["bufferViews"][accessor["bufferView"]]
    if view.get("byteStride") not in (None, 0,
                                      per * np.dtype(dtype).itemsize):
        raise CandidateImportError(
            "interleaved bufferViews are not supported")
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    need = start + count * np.dtype(dtype).itemsize
    if need > len(binary):
        raise CandidateImportError(
            "accessor reads past the end of the binary chunk")
    flat = np.frombuffer(binary, dtype=dtype, count=count, offset=start)
    return flat.reshape(-1, per) if per > 1 else flat


def _node_matrix(node: dict) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"],
                          dtype=np.float64).reshape(4, 4).T
    matrix = np.eye(4)
    if "scale" in node:
        matrix = np.diag(list(node["scale"]) + [1.0]) @ matrix
    if "rotation" in node:
        x, y, z, w = (float(v) for v in node["rotation"])
        rotation = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
             2 * (x * z + y * w), 0.0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
             2 * (y * z - x * w), 0.0],
            [2 * (x * z - y * w), 2 * (y * z + x * w),
             1 - 2 * (x * x + y * y), 0.0],
            [0.0, 0.0, 0.0, 1.0]])
        matrix = rotation @ matrix
    if "translation" in node:
        translation = np.eye(4)
        translation[:3, 3] = node["translation"]
        matrix = translation @ matrix
    return matrix


def read_glb(path, *, axis_convention: str = "BLENDER") -> dict:
    """Every triangle in a GLB, flattened into one vert/face pair.

    `axis_convention="BLENDER"` applies the same +Y-up to +Z-up
    conversion Blender's own glTF importer applies, so this reader and
    a real import agree. `"RAW"` leaves the file's own frame alone.

    Refuses rather than limps: a non-triangle primitive, a mesh with no
    POSITION, a non-finite coordinate, a node whose transform mirrors,
    or a count above the ceiling. Everything dropped is reported.
    """
    if axis_convention not in ("BLENDER", "RAW"):
        raise CandidateImportError(
            f"unknown axis_convention {axis_convention!r}")
    path = Path(path)
    document, binary = _parse_glb(path.read_bytes())

    nodes = document.get("nodes", [])
    scenes = document.get("scenes", [])
    scene = document.get("scene", 0)
    roots = (scenes[scene].get("nodes", [])
             if 0 <= scene < len(scenes) else list(range(len(nodes))))

    dropped: list[dict] = []
    chunks: list[tuple] = []
    total_verts = 0
    mirrored_nodes: list[str] = []
    non_mesh: list[str] = []

    stack = [(int(index), np.eye(4)) for index in reversed(roots)]
    while stack:
        index, parent = stack.pop()
        node = nodes[index]
        world = parent @ _node_matrix(node)
        for child in reversed(node.get("children", [])):
            stack.append((int(child), world))
        name = node.get("name", f"node[{index}]")
        if "mesh" not in node:
            if not node.get("children"):
                non_mesh.append(name)
            if "camera" in node or "skin" in node:
                non_mesh.append(name)
            continue
        if float(np.linalg.det(world[:3, :3])) <= 0.0:
            mirrored_nodes.append(name)
            continue
        mesh = document["meshes"][node["mesh"]]
        for order, primitive in enumerate(mesh.get("primitives", [])):
            label = f"{mesh.get('name', node['mesh'])}[{order}]"
            mode = primitive.get("mode", _MODE_TRIANGLES)
            if mode != _MODE_TRIANGLES:
                dropped.append({"primitive": label,
                                "why": f"glTF mode {mode} is not "
                                       f"TRIANGLES"})
                continue
            if "POSITION" not in primitive.get("attributes", {}):
                dropped.append({"primitive": label,
                                "why": "no POSITION attribute"})
                continue
            points = np.asarray(
                _accessor(document, binary,
                          primitive["attributes"]["POSITION"]),
                dtype=np.float64)
            if points.ndim != 2 or points.shape[1] != 3:
                dropped.append({"primitive": label,
                                "why": "POSITION is not VEC3"})
                continue
            if "indices" in primitive:
                indices = np.asarray(
                    _accessor(document, binary, primitive["indices"]),
                    dtype=np.int64).ravel()
            else:
                indices = np.arange(len(points), dtype=np.int64)
            if indices.size % 3:
                dropped.append({"primitive": label,
                                "why": "index count is not a multiple "
                                       "of three"})
                continue
            triangles = indices.reshape(-1, 3)
            if triangles.size and (triangles.max() >= len(points)
                                   or triangles.min() < 0):
                raise CandidateImportError(
                    f"{label}: an index points outside its own "
                    f"vertex array")
            world_points = (points @ world[:3, :3].T) + world[:3, 3]
            total_verts += len(world_points)
            if total_verts > MAX_VERTICES:
                raise CandidateRefused(
                    f"vertex ceiling exceeded: more than "
                    f"{MAX_VERTICES} vertices")
            chunks.append((world_points, triangles + 0, label))

    if mirrored_nodes:
        raise CandidateRefused(
            f"node transform(s) {mirrored_nodes} have a NEGATIVE "
            f"determinant. A mirrored node is a mirrored character and "
            f"it is silent unless someone looks, so it is refused here "
            f"rather than normalized away.")
    if not chunks:
        raise CandidateRefused(
            f"{path.name} contains no triangle mesh"
            + (f"; non-mesh nodes present: {sorted(set(non_mesh))}"
               if non_mesh else ""))

    verts_parts, faces_parts, base = [], [], 0
    for points, triangles, _label in chunks:
        verts_parts.append(points)
        faces_parts.append(triangles + base)
        base += len(points)
    verts = np.concatenate(verts_parts, axis=0)
    faces = (np.concatenate(faces_parts, axis=0).astype(np.int64)
             if faces_parts else np.zeros((0, 3), dtype=np.int64))

    if len(faces) > MAX_FACES:
        raise CandidateRefused(
            f"face ceiling exceeded: {len(faces)} > {MAX_FACES}")
    if not np.isfinite(verts).all():
        bad = int((~np.isfinite(verts).all(axis=1)).sum())
        raise CandidateRefused(
            f"{bad} vertex/vertices carry a non-finite coordinate; a "
            f"NaN silently poisons every bound, centroid and camera "
            f"below")

    if axis_convention == "BLENDER":
        verts = verts @ GLTF_TO_BLENDER[:3, :3].T

    return {
        "path": str(path),
        "axis_convention": axis_convention,
        "verts": verts,
        "faces": faces,
        "primitives": [label for _p, _t, label in chunks],
        "dropped": dropped,
        "non_mesh_nodes": sorted(set(non_mesh)),
        "generator": document.get("asset", {}).get("generator"),
    }


# =====================================================================
# 2. What the mesh actually is -- reported, never assumed
# =====================================================================


def _components(count: int, faces: np.ndarray) -> np.ndarray:
    """Connected-component label per vertex, over face connectivity."""
    parent = np.arange(count, dtype=np.int64)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    for triangle in faces:
        first = find(int(triangle[0]))
        for other in triangle[1:]:
            root = find(int(other))
            if root != first:
                parent[root] = first
    return np.array([find(i) for i in range(count)], dtype=np.int64)


def _edge_multiplicity(faces: np.ndarray) -> dict:
    if not len(faces):
        return {}
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                            faces[:, [2, 0]]], axis=0)
    edges = np.sort(edges, axis=1)
    _unique, counts = np.unique(edges, axis=0, return_counts=True)
    histogram: dict = {}
    for value, times in zip(*np.unique(counts, return_counts=True)):
        histogram[int(value)] = int(times)
    return histogram


def inspect_mesh(verts: np.ndarray, faces: np.ndarray) -> dict:
    """Component count and watertightness as SEPARATE facts.

    The fixture is four components while every edge is shared by
    exactly two faces. Both statements are true at once, which is
    precisely why one must never be inferred from the other.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if not len(verts):
        raise CandidateRefused("mesh carries zero vertices")
    used = np.unique(faces) if len(faces) else np.array([], dtype=int)
    labels = _components(len(verts), faces)
    referenced = labels[used] if len(used) else np.array([], dtype=int)
    component_ids = np.unique(referenced)
    histogram = _edge_multiplicity(faces)
    boundary = histogram.get(1, 0)
    non_manifold = sum(times for edges, times in histogram.items()
                       if edges > 2)
    sizes = sorted((int((labels == cid).sum())
                    for cid in component_ids), reverse=True)
    return {
        "vertices": int(len(verts)),
        "faces": int(len(faces)),
        "component_count": int(len(component_ids)),
        "component_vertex_counts": sizes,
        "edge_multiplicity_histogram": histogram,
        "boundary_edges": int(boundary),
        "non_manifold_edges": int(non_manifold),
        "is_watertight": bool(len(faces) > 0 and boundary == 0
                              and non_manifold == 0),
        "watertight_note":
            "is_watertight means every edge is shared by exactly two "
            "faces. It says NOTHING about how many components there "
            "are; the fixture is watertight AND four components.",
        "unreferenced_vertices": int(len(verts) - len(used)),
        "bounds": [verts.min(axis=0).tolist(),
                   verts.max(axis=0).tolist()],
        "extents": (verts.max(axis=0) - verts.min(axis=0)).tolist(),
        "labels": labels,
    }


def load_candidate(path, *, axis_convention: str = "BLENDER") -> dict:
    """Read and inspect a candidate GLB in one call."""
    mesh = read_glb(path, axis_convention=axis_convention)
    report = inspect_mesh(mesh["verts"], mesh["faces"])
    labels = report.pop("labels")
    return {**mesh, "inspection": report, "component_labels": labels}


# =====================================================================
# 3. Normalization -- the part that decides whether N3 is possible
# =====================================================================
#
# Evidence, then a vote, then a transform. Every signal below records
# what it saw and how hard it voted; a signal with no evidence says so
# and contributes nothing, because absence of evidence is not success.

#: A candidate axis wins the symmetry test only if the runner-up is
#: this much worse. A sphere scores near-equal on all three and is
#: therefore reported UNRESOLVED rather than assigned a lateral axis.
SYMMETRY_MARGIN = 2.0
#: A residual this small is indistinguishable from exact symmetry. If
#: the RUNNER-UP is also below it, the shape is symmetric about more
#: than one axis and therefore special about none of them -- a ratio of
#: two near-zeros would otherwise read as a huge, meaningless margin.
SYMMETRY_NOISE_FLOOR = 1e-5
#: Above this, the chosen axis is materially off the measured plane and
#: the answer is ESTIMATED rather than MEASURED.
SYMMETRY_DEVIATION_MEASURED_DEG = 5.0
#: A role needs this much total vote weight, and this much margin over
#: its runner-up, to resolve.
VOTE_FLOOR = 1.0
AXIS_MARGIN = 1.5
SIGN_MARGIN = 2.0
#: Elongation at which the long axis is taken to be vertical.
FIGURE_ELONGATION = 2.2
#: Head-like when the vertical extent is no more than this multiple of
#: the widest horizontal extent.
HEAD_ELONGATION = 1.6
#: A slab this deep, as a fraction of the extent, is "the cap".
CAP_DEPTH_FRACTION = 0.02
#: A cap needs at least this share of the vertices to count as flat.
CAP_MIN_SHARE = 0.01
#: Clusters whose lateral offset is under this share of the lateral
#: half-extent are MEDIAN (on the symmetry plane).
MEDIAN_LATERAL_FRACTION = 0.2
#: Chirality needs this much separation, as a share of the vertical
#: extent, before it will name a side.
CHIRALITY_MIN_MARGIN = 0.02
#: Vertices further out than this share of the lateral half-extent take
#: part in the chirality read.
CHIRALITY_LATERAL_GATE = 0.55


def _sample(verts: np.ndarray, limit: int = 2000) -> np.ndarray:
    """A deterministic, order-independent subsample.

    Stride sampling, never a random draw: a normalization that changes
    when it is rerun is not measurement.
    """
    if len(verts) <= limit:
        return verts
    stride = int(math.ceil(len(verts) / limit))
    return verts[::stride]


def _nearest_distances(query: np.ndarray, cloud: np.ndarray,
                       chunk: int = 512) -> np.ndarray:
    out = np.empty(len(query), dtype=np.float64)
    for start in range(0, len(query), chunk):
        block = query[start:start + chunk]
        delta = block[:, None, :] - cloud[None, :, :]
        out[start:start + len(block)] = np.sqrt(
            (delta * delta).sum(axis=2)).min(axis=1)
    return out


def mirror_residual(points: np.ndarray, normal: np.ndarray,
                    offset: float) -> float:
    """Mean nearest-neighbour distance after mirroring, normalised by
    the cloud's RMS radius. Zero is perfect bilateral symmetry."""
    points = np.asarray(points, dtype=np.float64)
    normal = np.asarray(normal, dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    signed = points @ normal - offset
    mirrored = points - 2.0 * signed[:, None] * normal[None, :]
    centre = points.mean(axis=0)
    radius = math.sqrt(float(((points - centre) ** 2).sum(axis=1).mean()))
    if radius <= 0.0:
        return 0.0
    return float(_nearest_distances(mirrored, points).mean() / radius)


def _best_offset(points: np.ndarray, normal: np.ndarray) -> tuple:
    """The mirror plane's position along `normal`, refined.

    The object need not be centred on its own symmetry plane, so the
    offset is searched rather than assumed; the normal is not, because
    a free normal would let a bad axis buy its way to a low residual.
    """
    projected = points @ normal
    span = float(projected.max() - projected.min())
    centre = float(projected.mean())
    best = (mirror_residual(points, normal, centre), centre)
    step = 0.1 * span
    while step > 1e-3 * max(span, 1e-9):
        moved = False
        for candidate in (best[1] - step, best[1] + step):
            score = mirror_residual(points, normal, candidate)
            if score < best[0]:
                best = (score, candidate)
                moved = True
        if not moved:
            step *= 0.5
    return best


def _refine_normal(points: np.ndarray, normal: np.ndarray,
                   offset: float) -> tuple:
    """A joint local search for the true symmetry plane.

    REPORTING ONLY. The transform snaps to an axis; this number exists
    so a later wave knows how much residual pose it inherited instead
    of discovering it in a metric. Normal and offset descend together
    rather than nesting one search inside the other -- the nested form
    costs an order of magnitude more residual evaluations for the same
    answer.
    """
    normal = normal / np.linalg.norm(normal)
    helper = np.eye(3)[int(np.argmin(np.abs(normal)))]
    tangent_a = np.cross(normal, helper)
    tangent_a /= np.linalg.norm(tangent_a)
    tangent_b = np.cross(normal, tangent_a)
    span = float((points @ normal).max() - (points @ normal).min())

    best_normal, best_offset = normal, float(offset)
    best = mirror_residual(points, normal, offset)
    angle_step, offset_step = 0.08, 0.02 * span
    while angle_step > 0.002:
        moved = False
        trials = []
        for tangent in (tangent_a, tangent_b):
            for sign in (1.0, -1.0):
                trial = best_normal + sign * angle_step * tangent
                trials.append((trial / np.linalg.norm(trial),
                               best_offset))
        for sign in (1.0, -1.0):
            trials.append((best_normal, best_offset
                           + sign * offset_step))
        for trial_normal, trial_offset in trials:
            score = mirror_residual(points, trial_normal, trial_offset)
            if score < best - 1e-12:
                best, best_normal, best_offset = (
                    score, trial_normal, trial_offset)
                moved = True
        if not moved:
            angle_step *= 0.5
            offset_step *= 0.5
    return best_normal, float(best_offset), float(best)


def symmetry_evidence(verts: np.ndarray) -> dict:
    """Which coordinate axis is the character's LEFT-RIGHT axis."""
    points = _sample(np.asarray(verts, dtype=np.float64))
    per_axis = {}
    for index in range(3):
        normal = np.eye(3)[index]
        score, offset = _best_offset(points, normal)
        per_axis[AXIS_NAMES[index]] = {"residual": round(score, 8),
                                       "plane_offset": round(offset, 8)}
    ordered = sorted(range(3),
                     key=lambda i: per_axis[AXIS_NAMES[i]]["residual"])
    best, runner = ordered[0], ordered[1]
    best_residual = per_axis[AXIS_NAMES[best]]["residual"]
    runner_residual = per_axis[AXIS_NAMES[runner]]["residual"]
    degenerate = runner_residual < SYMMETRY_NOISE_FLOOR
    margin = (runner_residual / best_residual
              if best_residual > SYMMETRY_NOISE_FLOOR else float("inf"))
    resolved = (not degenerate) and margin >= SYMMETRY_MARGIN

    evidence = {
        "signal": "bilateral_symmetry",
        "per_axis": per_axis,
        "lateral_axis": AXIS_NAMES[best] if resolved else None,
        "lateral_axis_index": int(best) if resolved else None,
        "margin_over_runner_up": (round(margin, 4)
                                  if math.isfinite(margin) else None),
        "required_margin": SYMMETRY_MARGIN,
        "noise_floor": SYMMETRY_NOISE_FLOOR,
        "multiply_symmetric": bool(degenerate),
        "resolved": bool(resolved),
        "method": "mirror the cloud about a plane through a refined "
                  "offset on each coordinate axis; score the mean "
                  "nearest-neighbour distance normalised by RMS radius",
    }
    if not resolved:
        evidence["why_unresolved"] = (
            "the shape is symmetric about more than one axis, so no "
            "axis is the left-right one"
            if degenerate else
            "no axis is bilaterally special enough to be the "
            "left-right axis") + (
            "; a shape with no measurable handedness is reported "
            "UNKNOWN rather than guessed")
        return evidence

    normal, offset, residual = _refine_normal(
        points, np.eye(3)[best],
        per_axis[AXIS_NAMES[best]]["plane_offset"])
    deviation = math.degrees(
        math.acos(min(1.0, abs(float(np.dot(normal, np.eye(3)[best]))))))
    evidence.update({
        "refined_normal": [round(float(v), 8) for v in normal],
        "refined_plane_offset": round(offset, 8),
        "refined_residual": round(residual, 8),
        "axis_deviation_deg": round(deviation, 4),
        "axis_deviation_note":
            "the transform SNAPS to the coordinate axis. This angle is "
            "the residual pose that snapping leaves behind; it is "
            "reported, never silently corrected, and it is not a "
            "camera adjustment.",
    })
    return evidence


def _taper_clusters(points: np.ndarray, members: np.ndarray,
                    axis: int, bins: int = 24) -> list:
    """Long narrow extremities of one component, per axis and sign.

    A protrusion is an extremal run whose cross-sectional spread stays
    below half the component's widest. An ellipsoid's own poles taper
    over about 3% of its extent; anything past 12% is an appendage.
    """
    local = points[members]
    coordinate = local[:, axis]
    low, high = float(coordinate.min()), float(coordinate.max())
    span = high - low
    if span <= 0.0:
        return []
    others = [i for i in range(3) if i != axis]
    edges = np.linspace(low, high, bins + 1)
    slot = np.clip(np.digitize(coordinate, edges[1:-1]), 0, bins - 1)
    spread = np.zeros(bins)
    populated = np.zeros(bins, dtype=bool)
    for index in range(bins):
        band = local[slot == index]
        if len(band) < 3:
            continue
        populated[index] = True
        centre = band[:, others].mean(axis=0)
        spread[index] = math.sqrt(
            float(((band[:, others] - centre) ** 2).sum(axis=1).mean()))
    if not populated.any():
        return []
    widest = float(spread.max())
    if widest <= 0.0:
        return []
    narrow = populated & (spread < 0.5 * widest)

    found = []
    for sign in (-1, 1):
        order = range(bins) if sign < 0 else range(bins - 1, -1, -1)
        run = 0
        for index in order:
            if not populated[index]:
                if run:
                    break
                continue
            if not narrow[index]:
                break
            run += 1
        fraction = run / bins
        if fraction < 0.12:
            continue
        if sign < 0:
            limit = edges[run]
            picked = members[coordinate <= limit]
        else:
            limit = edges[bins - run]
            picked = members[coordinate >= limit]
        if len(picked) < 3:
            continue
        found.append({"members": picked,
                      "why": f"narrow extremal run over "
                             f"{fraction:.0%} of the {AXIS_NAMES[axis]} "
                             f"extent",
                      "taper_fraction": round(fraction, 4)})
    return found


def protrusion_clusters(verts: np.ndarray, faces: np.ndarray,
                        labels: np.ndarray | None = None) -> list:
    """Appendages: loose components, and narrow extremities of the bulk.

    Loose components come first because that is how real neural output
    arrives -- holes and detached parts -- and because the fixture is
    built that way on purpose.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if labels is None:
        labels = _components(len(verts), faces)
    sizes = defaultdict(int)
    for label in labels:
        sizes[int(label)] += 1
    bulk = max(sizes, key=lambda key: sizes[key])
    clusters = []
    for label, size in sorted(sizes.items(),
                              key=lambda kv: (-kv[1], kv[0])):
        members = np.where(labels == label)[0]
        if label == bulk:
            continue
        if size < 3:
            continue
        clusters.append({"members": members,
                         "why": f"detached component of {size} vertices",
                         "kind": "LOOSE_COMPONENT"})
    bulk_members = np.where(labels == bulk)[0]
    seen: list[tuple] = []
    for axis in range(3):
        for found in _taper_clusters(verts, bulk_members, axis):
            key = tuple(found["members"][:8].tolist())
            if key in seen:
                continue
            seen.append(key)
            clusters.append({**found, "kind": "TAPERED_EXTREMITY"})
    return clusters


def _classify_clusters(verts: np.ndarray, clusters: list,
                       lateral: int) -> dict:
    centre = verts.mean(axis=0)
    half = float(np.abs(verts[:, lateral] - centre[lateral]).max())
    median, sided = [], []
    for cluster in clusters:
        points = verts[cluster["members"]]
        centroid = points.mean(axis=0)
        offset = centroid - centre
        lateral_share = (abs(float(offset[lateral])) / half
                         if half > 0 else 0.0)
        record = {
            "why": cluster["why"],
            "kind": cluster.get("kind", "TAPERED_EXTREMITY"),
            "vertices": int(len(cluster["members"])),
            "centroid_offset": [round(float(v), 6) for v in offset],
            "lateral_share": round(lateral_share, 4),
        }
        if lateral_share < MEDIAN_LATERAL_FRACTION:
            record["class"] = "MEDIAN"
            median.append((record, offset, cluster["members"]))
        else:
            record["class"] = "LATERAL"
            sided.append((record, offset, cluster["members"]))

    pairs = []
    used = set()
    for i, (record_a, offset_a, _n) in enumerate(sided):
        if i in used:
            continue
        for j in range(i + 1, len(sided)):
            if j in used:
                continue
            record_b, offset_b, _m = sided[j]
            if offset_a[lateral] * offset_b[lateral] >= 0:
                continue
            mirrored = offset_b.copy()
            mirrored[lateral] *= -1.0
            scale = max(float(np.linalg.norm(offset_a)), 1e-9)
            if float(np.linalg.norm(offset_a - mirrored)) / scale > 0.5:
                continue
            used.update({i, j})
            mean = 0.5 * (offset_a + offset_b)
            record_a["class"] = record_b["class"] = "LATERAL_PAIR"
            pairs.append({"mean_offset": [round(float(v), 6)
                                          for v in mean],
                          "members": [record_a, record_b]})
            break
    return {
        "median": [record for record, _o, _m in median],
        "median_offsets": [offset for _r, offset, _m in median],
        "median_members": [members for _r, _o, members in median],
        "lateral": [record for record, _o, _m in sided],
        "pairs": pairs,
        "pair_offsets": [np.asarray(p["mean_offset"], dtype=np.float64)
                         for p in pairs],
    }


def _cap_evidence(verts: np.ndarray, lateral: int) -> list:
    """A flat termination: a foot plane, or a head cut at the neck."""
    centre = verts.mean(axis=0)
    found = []
    for axis in range(3):
        if axis == lateral:
            continue
        others = [i for i in range(3) if i != axis]
        coordinate = verts[:, axis]
        span = float(coordinate.max() - coordinate.min())
        if span <= 0.0:
            continue
        widest = 0.0
        for start in np.linspace(coordinate.min(), coordinate.max(), 12,
                                 endpoint=False):
            band = verts[(coordinate >= start)
                         & (coordinate < start + span / 12.0)]
            if len(band) < 3:
                continue
            middle = band[:, others].mean(axis=0)
            widest = max(widest, math.sqrt(float(
                ((band[:, others] - middle) ** 2).sum(axis=1).mean())))
        if widest <= 0.0:
            continue
        for sign in (-1, 1):
            if sign < 0:
                band = verts[coordinate
                             <= coordinate.min()
                             + CAP_DEPTH_FRACTION * span]
            else:
                band = verts[coordinate
                             >= coordinate.max()
                             - CAP_DEPTH_FRACTION * span]
            share = len(band) / len(verts)
            if share < CAP_MIN_SHARE or len(band) < 3:
                continue
            middle = band[:, others].mean(axis=0)
            spread = math.sqrt(float(
                ((band[:, others] - middle) ** 2).sum(axis=1).mean()))
            found.append({
                "axis": AXIS_NAMES[axis], "axis_index": axis,
                "sign": sign,
                "vertex_share": round(share, 5),
                "spread_ratio": round(spread / widest, 4),
                "offset_from_centre":
                    round(float(sign * (coordinate.max() if sign > 0
                                        else -coordinate.min())
                                - sign * centre[axis]), 6),
            })
    return found


def _resolve(votes: list, allowed: set) -> dict:
    axis_score: dict = defaultdict(float)
    sign_score: dict = defaultdict(float)
    for vote in votes:
        if vote["axis"] not in allowed:
            continue
        axis_score[vote["axis"]] += vote["weight"]
        if vote["sign"]:
            sign_score[(vote["axis"], vote["sign"])] += vote["weight"]
    if not axis_score:
        return {"resolved": False,
                "why": "no signal produced evidence for this axis"}
    ranked = sorted(axis_score.items(), key=lambda kv: (-kv[1], kv[0]))
    axis, score = ranked[0]
    runner = ranked[1][1] if len(ranked) > 1 else 0.0
    axis_margin = score / runner if runner > 0 else float("inf")
    if score < VOTE_FLOOR or axis_margin < AXIS_MARGIN:
        return {"resolved": False, "axis_index": int(axis),
                "axis_score": round(score, 4),
                "axis_margin": (round(axis_margin, 4)
                                if math.isfinite(axis_margin) else None),
                "why": "the evidence does not separate this axis from "
                       "its runner-up by the required margin"}
    positive = sign_score.get((axis, 1), 0.0)
    negative = sign_score.get((axis, -1), 0.0)
    if positive == negative == 0.0:
        return {"resolved": False, "axis_index": int(axis),
                "why": "the axis is evidenced but its DIRECTION is not"}
    sign = 1 if positive > negative else -1
    winner, loser = max(positive, negative), min(positive, negative)
    sign_margin = winner / loser if loser > 0 else float("inf")
    if sign_margin < SIGN_MARGIN:
        return {"resolved": False, "axis_index": int(axis),
                "sign_margin": round(sign_margin, 4),
                "why": "two signals disagree about which way this axis "
                       "points; a coin-flip here mirrors the character"}
    return {"resolved": True, "axis_index": int(axis), "sign": int(sign),
            "axis": AXIS_NAMES[axis],
            "axis_score": round(score, 4),
            "axis_margin": (round(axis_margin, 4)
                            if math.isfinite(axis_margin) else None),
            "sign_margin": (round(sign_margin, 4)
                            if math.isfinite(sign_margin) else None)}


def _rotation_from_axes(left: np.ndarray, front: np.ndarray,
                        up: np.ndarray) -> np.ndarray:
    """Source axes to world (+X left, -Y front, +Z up), det == +1.

    The rotation is PROPER by construction, which is the whole point: a
    normalizer that is allowed to mirror will quietly repair a mirrored
    candidate and nobody will ever see it happen.
    """
    source = np.stack([left, front, up], axis=1)
    world = np.array([[1.0, 0.0, 0.0],
                      [0.0, -1.0, 0.0],
                      [0.0, 0.0, 1.0]])
    rotation = world @ source.T
    determinant = float(np.linalg.det(rotation))
    if abs(determinant - 1.0) > 1e-9:
        raise NormalizationRefused(
            f"the derived rotation has determinant {determinant:+.6f}; "
            f"only a PROPER rotation may be applied, because an "
            f"improper one silently un-mirrors a mirrored candidate")
    return rotation


def normalize(verts: np.ndarray, faces: np.ndarray, *,
              labels: np.ndarray | None = None,
              subject_kind: str | None = None,
              stated_front: str | None = None,
              stated_up: str | None = None) -> dict:
    """The 4x4 that carries a candidate into the factory's world frame.

    Returns the transform, the evidence behind every axis, and a
    `normalization_confidence` of MEASURED, ESTIMATED or UNKNOWN. When
    it is UNKNOWN the matrix is `None`: a candidate whose front/back or
    up/down could not be determined is reported as such, and this
    module will not offer a confident wrong answer in its place.
    """
    verts = np.asarray(verts, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    sample = _sample(verts)

    symmetry = symmetry_evidence(verts)
    signals = [symmetry]
    base = {
        "normalize_version": AFGEN_RENDER_VERSION,
        "signals": signals,
        "world_frame": "+Z up, -Y front, +X = CHARACTER LEFT",
        "transform_family":
            "the 24 PROPER axis permutations. A continuous residual "
            "pose is NOT fitted here -- fitting one would be refitting "
            "a camera by another name, which this lane is forbidden to "
            "do -- and the residual is reported instead.",
        "matrix": None,
        "normalization_confidence": "UNKNOWN",
    }
    if not symmetry["resolved"]:
        return {**base, "refused": "the left-right axis is not "
                                   "determinable from this geometry"}

    lateral = symmetry["lateral_axis_index"]
    remaining = {i for i in range(3) if i != lateral}
    clusters = protrusion_clusters(verts, faces, labels)
    classified = _classify_clusters(verts, clusters, lateral)
    caps = _cap_evidence(sample, lateral)

    extents = verts.max(axis=0) - verts.min(axis=0)
    ranked_extent = sorted(remaining, key=lambda i: -extents[i])
    long_axis = ranked_extent[0]
    short_axis = ranked_extent[1]
    elongation = (float(extents[long_axis] / extents[short_axis])
                  if extents[short_axis] > 0 else float("inf"))

    front_votes: list = []
    up_votes: list = []
    figure_like = elongation >= FIGURE_ELONGATION

    median_signal = {
        "signal": "median_protrusion",
        "what": "an appendage on the symmetry plane that sticks out of "
                "the rest of the silhouette. On a head that is the "
                "muzzle or nose, and it points FRONT.",
        "rule": "the direction in which the appendage EXTENDS the "
                "mesh's own bounding box, not its offset from the "
                "centroid -- on a standing figure the nose is far "
                "above the centroid, and an offset rule would read "
                "that elevation as 'front'.",
        "clusters": classified["median"],
    }
    for members in classified["median_members"]:
        inside = np.zeros(len(verts), dtype=bool)
        inside[members] = True
        cluster = verts[inside]
        rest = verts[~inside]
        if not len(rest):
            continue
        reach = {}
        for axis in remaining:
            span = float(extents[axis]) or 1.0
            forward = (float(cluster[:, axis].max())
                       - float(rest[:, axis].max())) / span
            backward = (float(rest[:, axis].min())
                        - float(cluster[:, axis].min())) / span
            if forward > 0:
                reach[(axis, 1)] = forward
            if backward > 0:
                reach[(axis, -1)] = backward
        if not reach:
            median_signal.setdefault("ignored", []).append(
                {"why": "the appendage does not extend the mesh's "
                        "bounding box in any non-lateral direction, so "
                        "it names no facing"})
            continue
        ranked = sorted(reach.items(), key=lambda kv: -kv[1])
        (axis, sign), best = ranked[0]
        rival = max((value for (other, _s), value in ranked[1:]
                     if other != axis), default=0.0)
        if best < 0.05 or (rival and best / rival < 1.5):
            median_signal.setdefault("ignored", []).append(
                {"why": "the appendage does not stick out along one "
                        "axis clearly enough to name a direction",
                 "reach": round(best, 4), "rival": round(rival, 4)})
            continue
        front_votes.append({
            "signal": "median_protrusion", "axis": axis,
            "sign": sign, "weight": 2.0,
            "why": f"a {len(members)}-vertex appendage on the symmetry "
                   f"plane reaches {best:.0%} of the "
                   f"{AXIS_NAMES[axis]} extent past the rest of the "
                   f"mesh, toward {'+' if sign > 0 else '-'}"
                   f"{AXIS_NAMES[axis]}"})
    if not classified["median_members"]:
        median_signal["evidence"] = "NONE"
    signals.append(median_signal)

    elevation_signal = {
        "signal": "median_protrusion_elevation",
        "what": "on a STANDING FIGURE the face sits near the top, so a "
                "median appendage above the centre puts UP on that "
                "side of the long axis. This is a humanoid assumption "
                "and it is stated rather than hidden; it is silent on "
                "anything that is not figure-like.",
        "figure_like": bool(figure_like),
    }
    if figure_like:
        for offset, members in zip(classified["median_offsets"],
                                   classified["median_members"]):
            size = len(members)
            elevation = float(offset[long_axis])
            share = abs(elevation) / float(extents[long_axis])
            if share < 0.1:
                elevation_signal.setdefault("ignored", []).append(
                    {"why": "the median appendage sits too near the "
                            "middle of the long axis to name an end",
                     "share": round(share, 4)})
                continue
            up_votes.append({
                "signal": "median_protrusion_elevation",
                "axis": long_axis,
                "sign": 1 if elevation > 0 else -1, "weight": 1.5,
                "why": f"a {size}-vertex median appendage sits "
                       f"{share:.0%} of the long axis away from the "
                       f"centre, toward "
                       f"{'+' if elevation > 0 else '-'}"
                       f"{AXIS_NAMES[long_axis]}"})
    if not figure_like or not classified["median_offsets"]:
        elevation_signal["evidence"] = "NONE"
    signals.append(elevation_signal)

    pair_signal = {
        "signal": "lateral_pair",
        "what": "a mirrored pair of appendages. On a HEAD that is the "
                "ears and their mean offset points UP. On a standing "
                "FIGURE the mirrored pair is arms or legs and points "
                "DOWN, so this signal is suppressed there rather than "
                "inverted on a guess.",
        "pairs": classified["pairs"],
        "suppressed_because_figure_like": bool(figure_like),
    }
    for offset in ([] if figure_like else classified["pair_offsets"]):
        sagittal = {i: abs(float(offset[i])) for i in remaining}
        axis = max(sagittal, key=lambda i: sagittal[i])
        other = (remaining - {axis}).pop()
        dominance = (sagittal[axis] / sagittal[other]
                     if sagittal[other] > 1e-12 else float("inf"))
        if dominance < 1.5:
            pair_signal.setdefault("ignored", []).append(
                {"why": "the pair's mean offset does not point along "
                        "one axis clearly enough",
                 "dominance": round(dominance, 4)})
            continue
        up_votes.append({
            "signal": "lateral_pair", "axis": axis,
            "sign": 1 if offset[axis] > 0 else -1, "weight": 1.5,
            "why": f"the mirrored pair's mean offset is "
                   f"{offset[axis]:+.4f} along {AXIS_NAMES[axis]}"})
    if figure_like or not classified["pair_offsets"]:
        pair_signal["evidence"] = "NONE"
    signals.append(pair_signal)

    cap_signal = {
        "signal": "flat_cap",
        "what": "a flat termination -- feet on the ground, or a head "
                "cut at the neck interface. It points DOWN.",
        "caps": caps,
    }
    #: Only the dominant cap on an axis may vote. A box-shaped subject
    #: is flat at both ends, and letting both vote would decide up/down
    #: on a coin flip between two near-equal numbers.
    dominant: dict = {}
    for cap in caps:
        if cap["spread_ratio"] < 0.35:
            continue
        current = dominant.get(cap["axis_index"])
        if current is None or cap["spread_ratio"] > current[
                "spread_ratio"]:
            dominant[cap["axis_index"]] = cap
    for axis, cap in sorted(dominant.items()):
        rival = max((other["spread_ratio"] for other in caps
                     if other["axis_index"] == axis
                     and other["sign"] != cap["sign"]), default=0.0)
        if rival and cap["spread_ratio"] / rival < 1.3:
            cap_signal.setdefault("suppressed", []).append(
                {"axis": cap["axis"],
                 "why": "both ends of this axis are equally flat, so "
                        "the cap says nothing about which end is down",
                 "spread_ratios": [cap["spread_ratio"], rival]})
            continue
        up_votes.append({
            "signal": "flat_cap", "axis": cap["axis_index"],
            "sign": -cap["sign"],
            "weight": 1.0 * min(1.0, cap["spread_ratio"]),
            "why": f"a flat cap at the {'+' if cap['sign'] > 0 else '-'}"
                   f"{cap['axis']} extremum holds "
                   f"{cap['vertex_share']:.1%} of the vertices at "
                   f"{cap['spread_ratio']:.2f} of the widest section"})
    if not caps:
        cap_signal["evidence"] = "NONE"
    signals.append(cap_signal)

    elongation_signal = {
        "signal": "elongation",
        "what": "a standing figure is far taller than it is wide, so "
                "its long axis is vertical. Silent on a head.",
        "elongation": (round(elongation, 4)
                       if math.isfinite(elongation) else None),
        "threshold": FIGURE_ELONGATION,
    }
    if figure_like:
        up_votes.append({
            "signal": "elongation", "axis": long_axis, "sign": 0,
            "weight": 0.75,
            "why": f"the {AXIS_NAMES[long_axis]} extent is "
                   f"{elongation:.2f}x the other non-lateral extent, "
                   f"so the long axis is vertical. This votes for the "
                   f"AXIS only; it says nothing about which end is up."})
    else:
        elongation_signal["evidence"] = "NONE"
    signals.append(elongation_signal)

    front = _resolve(front_votes, remaining)
    if front["resolved"]:
        up = _resolve(up_votes, remaining - {front["axis_index"]})
    else:
        up = _resolve(up_votes, remaining)
        if up["resolved"]:
            front = _resolve(front_votes,
                             remaining - {up["axis_index"]})

    base["front_resolution"] = front
    base["up_resolution"] = up
    base["votes"] = {"front": front_votes, "up": up_votes}

    # An operator may STATE an axis that measurement could not resolve.
    # It fills a GAP and never overrules a measurement: where the two
    # disagree this refuses and shows both, because silently preferring
    # a human's guess over the instrument is how a wrong frame becomes
    # permanent. Anything stated is recorded as STATED, downgrades the
    # confidence to ESTIMATED, and is printed on the board.
    stated = {"front": stated_front, "up": stated_up}
    conflicts = []
    for name, record in (("front", front), ("up", up)):
        want = stated[name]
        if not want:
            continue
        axis_index = AXIS_NAMES.index(want[1].lower())
        sign = -1 if want[0] == "-" else 1
        if record["resolved"]:
            if (record["axis_index"], record["sign"]) != (axis_index,
                                                          sign):
                conflicts.append(
                    f"{name}: measured "
                    f"{'+' if record['sign'] > 0 else '-'}"
                    f"{record['axis']}, stated {want}")
            continue
        if axis_index not in remaining:
            conflicts.append(
                f"{name}: stated {want}, but {AXIS_NAMES[axis_index]} "
                f"is the measured LATERAL axis and cannot also be "
                f"{name}")
            continue
        record.update({"resolved": True, "axis_index": axis_index,
                       "sign": sign, "axis": AXIS_NAMES[axis_index],
                       "source": "STATED_BY_OPERATOR",
                       "why": "measurement was inconclusive and the "
                              "operator stated this axis; it is an "
                              "assumption carried into the render, and "
                              "the render is the evidence for or "
                              "against it"})
    if conflicts:
        return {**base,
                "refused": "stated frame conflicts with measurement: "
                           + "; ".join(conflicts),
                "refusal_note":
                    "a stated axis fills a GAP in measurement and never "
                    "overrules one. Re-measure or drop the claim."}

    if not (front["resolved"] and up["resolved"]):
        missing = [name for name, record in (("front", front),
                                             ("up", up))
                   if not record["resolved"]]
        return {**base,
                "refused": f"{' and '.join(missing)} could not be "
                           f"determined by measurement",
                "refusal_note":
                    "reported as UNKNOWN rather than guessed. A "
                    "confident wrong frame produces a plausible "
                    "picture of the wrong character. Pass "
                    "--assume-front/--assume-up to state an axis "
                    "deliberately; it will be recorded as STATED."}

    front_axis = np.eye(3)[front["axis_index"]] * front["sign"]
    up_axis = np.eye(3)[up["axis_index"]] * up["sign"]
    left_axis = np.cross(up_axis, front_axis)
    rotation = _rotation_from_axes(left_axis, front_axis, up_axis)

    rotated = verts @ rotation.T
    low, high = rotated.min(axis=0), rotated.max(axis=0)
    size = high - low
    vertical = float(size[2])
    horizontal = float(max(size[0], size[1]))
    ratio = vertical / horizontal if horizontal > 0 else float("inf")
    measured_kind = ("FULL_FIGURE" if ratio >= FIGURE_ELONGATION
                     else "HEAD_LIKE" if ratio <= HEAD_ELONGATION
                     else "UNKNOWN")
    kind = subject_kind or measured_kind

    if kind == "FULL_FIGURE":
        scale = REFERENCE_FIGURE_HEIGHT_M / vertical
        scale_basis = ("FIGURE_HEIGHT: the concept sheet states a "
                       "~2.1 m figure, and the candidate is measured "
                       "to be a full figure")
        datum_z = 0.0
        datum_y = WORLD_HEAD_DATUM["sagittal_centroid_y"]
        align_sagittal = False
    else:
        scale = WORLD_HEAD_DATUM["head_height_m"] / vertical
        scale_basis = (
            "HEAD_HEIGHT: a head-only candidate carries no stature "
            "evidence, so it is scaled to the procedural champion's "
            "measured head height "
            f"({WORLD_HEAD_DATUM['head_height_m']} m, neck plane to "
            f"crown). This is a STATED ASSUMPTION, not a measurement "
            f"of the candidate.")
        datum_z = WORLD_HEAD_DATUM["neck_plane_z"]
        datum_y = WORLD_HEAD_DATUM["sagittal_centroid_y"]
        align_sagittal = True

    scaled = rotated * scale
    translation = np.zeros(3)
    translation[0] = WORLD_HEAD_DATUM["lateral_centre_x"] - 0.5 * (
        float(scaled[:, 0].min()) + float(scaled[:, 0].max()))
    translation[1] = (datum_y - float(scaled[:, 1].mean())
                      if align_sagittal
                      else datum_y - 0.5 * (float(scaled[:, 1].min())
                                            + float(scaled[:, 1].max())))
    translation[2] = datum_z - float(scaled[:, 2].min())

    matrix = np.eye(4)
    matrix[:3, :3] = rotation * scale
    matrix[:3, 3] = translation

    world = apply_transform(verts, matrix)
    chirality = chirality_evidence(world)

    confidence = "MEASURED"
    reasons = []
    if symmetry["axis_deviation_deg"] > SYMMETRY_DEVIATION_MEASURED_DEG:
        confidence = "ESTIMATED"
        reasons.append(
            f"the measured symmetry plane sits "
            f"{symmetry['axis_deviation_deg']:.2f} deg off the chosen "
            f"axis, so a residual pose is carried into the render")
    for name, record in (("front", front), ("up", up)):
        if record.get("source") == "STATED_BY_OPERATOR":
            confidence = "ESTIMATED"
            reasons.append(
                f"{name} was STATED BY THE OPERATOR, not measured "
                f"({'+' if record['sign'] > 0 else '-'}{record['axis']})"
                f"; the render is the evidence for or against it")
    if kind == "UNKNOWN" or (subject_kind
                             and subject_kind != measured_kind):
        confidence = "ESTIMATED"
        reasons.append(
            f"subject kind measured {measured_kind}"
            + (f" but stated {subject_kind}" if subject_kind else "")
            + "; the scale basis is an assumption, not a measurement")
    if kind == "HEAD_LIKE":
        confidence = "ESTIMATED" if confidence == "MEASURED" \
            else confidence
        reasons.append(
            "a head-only candidate has no stature evidence, so SCALE "
            "is derived from the procedural head datum by assumption; "
            "the ORIENTATION above is still MEASURED")

    return {
        **base,
        "matrix": [[round(float(v), 12) for v in row] for row in matrix],
        "rotation": [[round(float(v), 12) for v in row]
                     for row in rotation],
        "determinant": round(float(np.linalg.det(rotation)), 12),
        "scale": float(scale),
        "scale_basis": scale_basis,
        "translation": [round(float(v), 12) for v in translation],
        "source_axes": {
            "lateral": AXIS_NAMES[lateral],
            "front": f"{'+' if front['sign'] > 0 else '-'}"
                     f"{front['axis']}",
            "up": f"{'+' if up['sign'] > 0 else '-'}{up['axis']}",
            "left": "DEFINED as up x front. The left-right SIGN is "
                    "never measured, which is exactly why chirality is "
                    "reported separately below.",
        },
        "subject_kind": kind,
        "subject_kind_measured": measured_kind,
        "vertical_to_horizontal_ratio": round(ratio, 4),
        "world_bounds": [apply_transform(verts, matrix).min(axis=0)
                         .round(6).tolist(),
                         apply_transform(verts, matrix).max(axis=0)
                         .round(6).tolist()],
        "chirality": chirality,
        "normalization_confidence": confidence,
        "confidence_reasons": reasons,
    }


def apply_transform(verts: np.ndarray, matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64)
    verts = np.asarray(verts, dtype=np.float64)
    return (verts @ matrix[:3, :3].T) + matrix[:3, 3]


def chirality_evidence(world_verts: np.ndarray) -> dict:
    """Which side of the character carries the unmatched mass.

    A mirrored candidate is geometrically a valid head. It satisfies
    every symmetric metric, it renders beautifully, and it will never
    announce itself -- this project has been bitten before. So the
    asymmetry is measured explicitly and reported with an ANATOMICAL
    side name, on the standing convention that +X is CHARACTER LEFT and
    therefore appears on the VIEWER'S RIGHT in a frontal view.
    """
    verts = np.asarray(world_verts, dtype=np.float64)
    centre = verts.mean(axis=0)
    lateral = verts[:, 0] - centre[0]
    gate = CHIRALITY_LATERAL_GATE * float(np.abs(lateral).max())
    vertical_extent = float(verts[:, 2].max() - verts[:, 2].min())

    left = verts[lateral > gate]
    right = verts[lateral < -gate]
    record = {
        "convention": "+X is CHARACTER LEFT; in a frontal view the "
                      "character's left appears on the VIEWER'S RIGHT",
        "lateral_gate_m": round(gate, 6),
        "vertical_extent_m": round(vertical_extent, 6),
        "left_vertices": int(len(left)),
        "right_vertices": int(len(right)),
    }
    if not len(left) or not len(right) or vertical_extent <= 0:
        return {**record, "heavier_lateral_side": "UNKNOWN",
                "why": "one side carries no gated geometry, so there "
                       "is nothing to compare"}

    left_top = float(left[:, 2].max())
    right_top = float(right[:, 2].max())
    delta = (left_top - right_top) / vertical_extent

    sample = _sample(verts)
    mirrored = sample.copy()
    mirrored[:, 0] = 2.0 * centre[0] - mirrored[:, 0]
    residual = _nearest_distances(mirrored, sample)
    side = sample[:, 0] - centre[0]
    left_residual = float(residual[side > gate].mean()
                          if (side > gate).any() else 0.0)
    right_residual = float(residual[side < -gate].mean()
                           if (side < -gate).any() else 0.0)

    record.update({
        "left_lateral_top_z": round(left_top, 6),
        "right_lateral_top_z": round(right_top, 6),
        "top_delta_share": round(delta, 6),
        "left_mirror_residual_m": round(left_residual, 8),
        "right_mirror_residual_m": round(right_residual, 8),
        "required_margin": CHIRALITY_MIN_MARGIN,
    })
    if abs(delta) < CHIRALITY_MIN_MARGIN:
        return {**record, "heavier_lateral_side": "UNKNOWN",
                "why": "the two sides differ by less than the required "
                       "margin; naming a side here would be a guess"}
    by_height = "LEFT" if delta > 0 else "RIGHT"
    by_residual = ("LEFT" if left_residual > right_residual
                   else "RIGHT")
    if by_height != by_residual:
        return {**record, "heavier_lateral_side": "UNKNOWN",
                "by_height": by_height, "by_residual": by_residual,
                "why": "the height read and the mirror-residual read "
                       "disagree about which side carries the "
                       "unmatched mass"}
    return {**record, "heavier_lateral_side": by_height,
            "by_height": by_height, "by_residual": by_residual}


def assert_expected_chirality(evidence: dict, expected: str) -> None:
    """Raise unless the measured heavier side is the expected one.

    This is the check a mirrored candidate fails. It exists as a
    separate call because chirality cannot be derived -- only a stated
    expectation about the SOURCE can catch a source that was mirrored
    before it ever reached this module.
    """
    measured = evidence.get("heavier_lateral_side")
    if measured != expected:
        raise MirroredCandidate(
            f"chirality check FAILED: the unmatched lateral mass is on "
            f"the character's {measured}, and {expected} was expected. "
            f"A mirrored candidate is a plausible picture of the wrong "
            f"character, so this is a refusal, not a warning.")


# =====================================================================
# 4. The reference gate
# =====================================================================


def reference_gate(root: Path | None = None) -> dict:
    """Clear the concept sheet's bytes before reading one pixel.

    There is exactly one door: `build_package_from_manifest()` then
    `design_target_views()`. The gate is not reimplemented here and
    `assets/` is never globbed; the only thing this adds is the proof
    by hash that the EXCLUDED graffiti image was not an input.
    """
    from factory.rc1 import reference as REF
    from factory.rc1g import views

    root = REPO_ROOT if root is None else Path(root)
    registry = json.loads(
        (root / "assets" / "REGISTRY.json").read_text(encoding="utf-8"))
    rights = REF.derive_rights_from_registry(
        registry, REFERENCE_REGISTRY_ASSET, list(REFERENCE_RECORD_PATHS))
    package = REF.build_package_from_manifest(
        root / REFERENCE_DIR / "MANIFEST.json", rights,
        campaign=CAMPAIGN)
    targets = REF.design_target_views(package)
    hashes = sorted({entry["sha256"] for entry in targets})
    if EXCLUDED_REFERENCE_SHA256 in hashes:
        raise BoardError(
            "the EXCLUDED_FROM_DESIGN_TARGET image reached the design "
            "targets; refusing to read a pixel")
    sheet = views.verify_sheet()
    if sheet["sha256"] not in hashes:
        raise BoardError(
            f"the concept sheet {sheet['sha256'][:12]} is not a "
            f"cleared design target")
    return {
        "campaign": CAMPAIGN,
        "door": "factory.rc1.reference.build_package_from_manifest() "
                "-> design_target_views()",
        "design_target_sha256": hashes,
        "sheet": sheet,
        "excluded_sha256": EXCLUDED_REFERENCE_SHA256,
        "excluded_was_an_input": False,
        "excluded_proof":
            "the EXCLUDED hash does not appear in design_target_sha256, "
            "which is the complete list of images this run was "
            "permitted to read, and no other image path is opened",
        "rights": rights,
    }


def reference_crop(view: str, root: Path | None = None) -> np.ndarray:
    """The concept sheet's crop for one view, undimmed, uint8 RGB."""
    from factory.rc1g import silhouettes
    from factory.rc1g.contracts import ViewId

    reference_gate(root)
    rgb = silhouettes.crop_rgb(ViewId(view))
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


# =====================================================================
# 5. Board layout
# =====================================================================
#
# The idiom is Wave G's `_panel` / `_row`: a caption ABOVE the picture,
# never over it, so nothing covers the geometry a reader is judging.
# The code is this lane's own -- see the module docstring for why -- and
# every path below is absolute or resolved against an explicit root.


#: What the frozen glyph set can actually draw. Anything else renders
#: as a literal "?", which turns a disclaimer into a typo, so the
#: substitutions are explicit and `drawable_text()` is asserted over
#: every header line by the test suite.
DRAWABLE = frozenset(" %'()+,-./0123456789:=?"
                     "ABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_SUBSTITUTIONS = {";": ",", '"': "'", "[": "(", "]": ")", "{": "(",
                  "}": ")", "&": "+", "*": "+", "|": "/", "\\": "/",
                  "!": ".", "~": "-", "`": "'", "<": "-", ">": "-"}


def drawable_text(text) -> str:
    """The frozen glyph set draws upper case and a short punctuation
    list. Everything else is substituted here, in the open."""
    return "".join(_SUBSTITUTIONS.get(character, character)
                   for character in str(text).upper())


def _draw_text(canvas, x, y, text, colour, scale=GLYPH_SCALE):
    from factory.rc1g.landmarks import _draw_text as draw
    return draw(canvas, x, y, drawable_text(text), colour, scale)


def _scale_to_height(image: np.ndarray, height: int) -> np.ndarray:
    """Nearest-neighbour only. An interpolated pixel is an invented
    pixel, and this board exists to show what was actually rendered."""
    image = np.asarray(image)
    source_h, source_w = image.shape[:2]
    if source_h == height:
        return image
    width = max(1, int(round(source_w * height / source_h)))
    rows = np.minimum((np.arange(height) * source_h) // height,
                      source_h - 1)
    cols = np.minimum((np.arange(width) * source_w) // width,
                      source_w - 1)
    return image[rows][:, cols]


def _to_rgb(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            image = np.rint(np.clip(image, 0.0, 1.0) * 255.0)
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 2:
        image = np.dstack([image] * 3)
    return image[:, :, :3]


def _panel(image: np.ndarray, title: str, subtitle: str,
           colour=_INK) -> np.ndarray:
    """One labelled column, caption above the picture."""
    image = _to_rgb(image)
    head = 2 * _LINE_H + 8
    panel = np.zeros((image.shape[0] + head, image.shape[1], 3),
                     dtype=np.uint8)
    panel[:, :] = _BG
    _draw_text(panel, 4, 4, title, colour)
    _draw_text(panel, 4, 4 + _LINE_H, subtitle, _DIM)
    panel[head:, :] = image
    return panel


def _row(panels: list, gap: int = PAD) -> np.ndarray:
    if not panels:
        raise BoardError("a board row needs at least one panel")
    height = max(panel.shape[0] for panel in panels)
    width = (sum(panel.shape[1] for panel in panels)
             + gap * (len(panels) - 1))
    row = np.zeros((height, width, 3), dtype=np.uint8)
    row[:, :] = _BG
    x = 0
    for panel in panels:
        row[:panel.shape[0], x:x + panel.shape[1]] = panel
        x += panel.shape[1] + gap
    return row


def board_header_lines(view: str, *, model_id: str,
                       weights_digest: str, seed,
                       normalization_confidence: str,
                       extra: list | None = None) -> list:
    """(colour, text) for the board header.

    Pure, so a test can assert on the words without composing an image.
    The three standing disclaimers are unconditional.
    """
    restricted = view == RESTRICTED_VIEW
    lines = [
        (_AMBER if restricted else _INK,
         f"AFGEN CANDIDATE BOARD  {view.upper()}"),
        (_DIM, f"MODEL {model_id}  WEIGHTS {weights_digest}  "
               f"SEED {seed}"),
        (_DIM, f"NORMALIZATION_CONFIDENCE {normalization_confidence}"),
    ]
    for line in (extra or []):
        lines.append((_DIM, line))
    if restricted:
        lines.append(
            (_AMBER, "RESTRICTED_DIAGNOSTIC - REPORTED, NEVER "
                     "AUTHORITATIVE. NOT A BASIS FOR JUDGING ANYTHING."))
    lines.append(
        (_AMBER, "NOTHING HERE APPROVES ANYTHING. A CANDIDATE IS A "
                 "CANDIDATE. COMMERCIAL_USE_CLEARED = FALSE."))
    lines.append(
        (_DIM, "NOTHING BEAUTIFIED - FLAT GREY WORKBENCH, NO MATERIALS, "
               "NO LIGHTING DESIGN, NO RETOUCHING."))
    lines.append(
        (_DIM, "NO SIMILARITY SCORE IS PRODUCED HERE. TIER 1 IS A "
               "PICTURE, AND EVERY LANDMARK FAMILY IS UNKNOWN."))
    return lines


def compose_board(view: str, columns: list, *, model_id: str,
                  weights_digest: str, seed,
                  normalization_confidence: str,
                  extra: list | None = None,
                  panel_height: int = PANEL_HEIGHT) -> np.ndarray:
    """One board: REFERENCE | CURRENT PROCEDURAL BEERUZ | CANDIDATE...

    `columns` is a list of {"title", "subtitle", "image", "colour"},
    and there may be ANY number of candidate columns. Two columns would
    force a multi-candidate comparison to happen in someone's head.
    """
    if not columns:
        raise BoardError(f"{view}: a board needs at least one column")
    panels = [_panel(_scale_to_height(column["image"], panel_height),
                     column["title"], column["subtitle"],
                     column.get("colour", _INK))
              for column in columns]
    body = _row(panels)
    lines = board_header_lines(
        view, model_id=model_id, weights_digest=weights_digest,
        seed=seed, normalization_confidence=normalization_confidence,
        extra=extra)
    header_h = len(lines) * _LINE_H + 10
    board = np.zeros((header_h + 3 + body.shape[0], body.shape[1], 3),
                     dtype=np.uint8)
    board[:, :] = _BG
    y = 5
    for colour, line in lines:
        _draw_text(board, PAD, y, line, colour)
        y += _LINE_H
    board[header_h:header_h + 3, :] = _RULE
    board[header_h + 3:, :body.shape[1]] = body
    return board


# =====================================================================
# 6. The analytic projection, and checking a render against it
# =====================================================================


def analytic_mask(record: dict, verts: np.ndarray,
                  faces: np.ndarray) -> np.ndarray:
    """The candidate's silhouette through an ACCEPTED camera.

    Plain verts and faces in, a mask out: this is the seam that lets an
    imported neural mesh be measured with zero coupling to the
    procedural parameter space.
    """
    from factory.rc1.camera import project
    from factory.rc1g.refcamera import fill_triangles

    grid_h, grid_w = record["frame"]["grid"]
    projected = project(record["camera"],
                        np.asarray(verts, dtype=np.float64))
    return fill_triangles(projected[:, 0] * grid_w,
                          projected[:, 1] * grid_w,
                          np.asarray(faces, dtype=np.int64),
                          grid_h, grid_w)


def framing_report(record: dict, verts: np.ndarray) -> dict:
    """How much of a candidate the ACCEPTED camera's frame actually holds.

    A candidate is placed by a stated datum, never squeezed to fit, so
    one that is genuinely bigger than the reference head will overflow
    the frame. That is a true statement about the candidate and it
    belongs in the manifest as a number, not as a surprise a reader has
    to notice in a picture.
    """
    from factory.rc1.camera import project

    aspect = record["frame"]["aspect"]
    projected = project(record["camera"],
                        np.asarray(verts, dtype=np.float64))
    u, v = projected[:, 0], projected[:, 1]
    inside = (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (v <= aspect)
    return {
        "u_range": [round(float(u.min()), 5), round(float(u.max()), 5)],
        "v_range": [round(float(v.min()), 5), round(float(v.max()), 5)],
        "frame_v_limit": round(float(aspect), 5),
        "vertices_in_frame_fraction": round(float(inside.mean()), 5),
        "fits_in_frame": bool(inside.all()),
        "note": "the candidate is placed by its stated datum and is "
                "never scaled to fit; overflow is reported, not fixed",
    }


def _downsample(mask: np.ndarray, grid_h: int,
                grid_w: int) -> np.ndarray:
    """Exact area-fraction downsample, thresholded at half coverage.

    Same rule as `refcamera._downsample`; written out here so the
    render check does not depend on a private name it does not need.
    """
    height, width = mask.shape
    rows = (np.arange(height) * grid_h) // height
    cols = (np.arange(width) * grid_w) // width
    index = (rows[:, None] * grid_w + cols[None, :]).ravel()
    total = np.bincount(index, minlength=grid_h * grid_w)
    covered = np.bincount(index,
                          weights=mask.ravel().astype(np.float64),
                          minlength=grid_h * grid_w)
    fraction = np.divide(covered, np.maximum(total, 1))
    return (fraction >= 0.5).reshape(grid_h, grid_w)


def render_agreement(png_path, record: dict, verts: np.ndarray,
                     faces: np.ndarray) -> dict:
    """Does the render's ALPHA reproduce the projection we measured?

    The silhouette comes from ALPHA and never from luma: the Workbench
    background is not `world.color`, it is a vertical GRADIENT (0.377
    luma at the top, 0.427 at the bottom), so a luma threshold cannot
    cut a silhouette out of it. That cost this project real time once
    already.
    """
    from factory.rc1 import pngio

    image = pngio.read_png(png_path)
    alpha = pngio.alpha_channel(image)
    if alpha is None:
        raise RenderRefused(
            f"{png_path} decoded without an alpha channel; the "
            f"silhouette is taken from ALPHA, so an RGB render is "
            f"unusable evidence")
    grid_h, grid_w = record["frame"]["grid"]
    rendered = _downsample(alpha >= 0.5, grid_h, grid_w)
    analytic = analytic_mask(record, verts, faces)
    union = int((rendered | analytic).sum())
    intersection = int((rendered & analytic).sum())
    return {
        "iou_vs_analytic": round(intersection / union, 6) if union
        else 0.0,
        "rendered_pixels": int(rendered.sum()),
        "analytic_pixels": int(analytic.sum()),
        "what_it_means":
            "agreement between the picture and the projection this "
            "module computed for the SAME mesh and camera. It is a "
            "self-check on the renderer, NOT a similarity score "
            "against the reference and NOT a quality judgement.",
    }


# =====================================================================
# 7. Blender: rasterise plain verts and faces, and nothing else
# =====================================================================


def _blender_exe(root: Path | None = None) -> str:
    import tomllib
    root = REPO_ROOT if root is None else Path(root)
    config = tomllib.loads(
        (root / "config" / "factory.toml").read_text(encoding="utf-8"))
    return config["blender"]["exe"]


def blender_available(root: Path | None = None) -> bool:
    try:
        return Path(_blender_exe(root)).exists()
    except Exception:                       # pragma: no cover - config
        return False


def _render_in_blender(job_path: Path) -> dict:   # pragma: no cover
    """Inside Blender. Wave C / Wave F's recipe, verbatim."""
    import bpy
    from mathutils import Matrix, Vector

    from factory.rc1.camera import basis

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    out_dir = Path(job["render_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    cameras = json.loads(
        Path(job["pose_cameras"]).read_text(encoding="utf-8"))["views"]

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.render_aa = "8"
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True

    material = bpy.data.materials.new("afgen_flat")
    material.diffuse_color = (0.62, 0.62, 0.62, 1.0)

    cam_data = bpy.data.cameras.new("afgen_camera")
    cam_data.type = "ORTHO"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.01
    cam_data.clip_end = RENDER_DISTANCE * 4.0
    cam_obj = bpy.data.objects.new("afgen_camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    written: dict = {}
    for column in job["columns"]:
        payload = np.load(column["npz"])
        verts = payload["verts"].astype(np.float64)
        faces = payload["faces"].astype(np.int64)
        mesh = bpy.data.meshes.new(column["key"])
        mesh.from_pydata([tuple(float(c) for c in v) for v in verts], [],
                         [tuple(int(i) for i in f) for f in faces])
        mesh.update()
        mesh.materials.append(material)
        obj = bpy.data.objects.new(column["key"], mesh)
        bpy.context.collection.objects.link(obj)

        written[column["key"]] = {}
        for view in job["views"]:
            record = cameras[view]
            cam = record["camera"]
            grid_h, grid_w = record["frame"]["grid"]
            width, height = grid_w * RENDER_ZOOM, grid_h * RENDER_ZOOM
            aspect = height / width

            right, up, forward = basis(cam["yaw_deg"], cam["pitch_deg"],
                                       cam["roll_deg"])
            cam_data.ortho_scale = 1.0 / cam["subject_scale"]
            cam_data.shift_x = 0.5 - cam["centre_u"]
            cam_data.shift_y = cam["centre_v"] - aspect / 2.0
            rotation = Matrix(((right[0], up[0], -forward[0]),
                               (right[1], up[1], -forward[1]),
                               (right[2], up[2], -forward[2]))).to_4x4()
            location = (np.asarray(cam["target"], dtype=np.float64)
                        - forward * RENDER_DISTANCE)
            cam_obj.matrix_world = (
                Matrix.Translation(Vector(tuple(location))) @ rotation)

            scene.render.resolution_x = width
            scene.render.resolution_y = height
            path = out_dir / f"{column['key']}_{view}.png"
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            # Relative to `render_dir`, which the caller already
            # knows. An absolute path here would make the manifest's
            # own digest depend on WHERE it was written, and this lane
            # exists to produce replayable evidence.
            written[column["key"]][view] = {
                "path": path.name,
                "resolution": [width, height],
                "camera_digest": record["camera_digest"],
            }
            print(f"{column['key']} {view}: {width}x{height}")

        bpy.data.objects.remove(obj, do_unlink=True)

    meta = {
        "afgen_render_version": AFGEN_RENDER_VERSION,
        "blender": bpy.app.version_string,
        "engine": "BLENDER_WORKBENCH",
        "render_paths_are": "file names inside the renders/ directory "
                            "beside this file, never absolute -- a "
                            "manifest whose digest depends on where it "
                            "was written is not replayable evidence",
        "film": "film_transparent=True, RGBA. The Workbench background "
                "is NOT world.color -- it paints a vertical GRADIENT "
                "(0.377 luma top, 0.427 bottom) -- so ALPHA is the only "
                "exact silhouette source.",
        "beautified": False,
        "renders": written,
    }
    (out_dir / "render_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    return meta


def render_columns(columns: list, views: list, out_dir: Path, *,
                   root: Path | None = None,
                   timeout: int = 1800) -> dict:
    """Rasterise each column's mesh through each ACCEPTED camera.

    Blender is handed plain verts and faces and a camera. It never
    imports the procedural head, never resolves a region set and never
    reads a landmark, so nothing here can be hard-wired to the
    procedural pipeline the way Wave G's renderer was.
    """
    root = REPO_ROOT if root is None else Path(root)
    out_dir = Path(out_dir).resolve()
    render_dir = out_dir / "renders"
    render_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    for column in columns:
        npz = render_dir / f"{column['key']}.npz"
        np.savez(npz, verts=np.asarray(column["verts"],
                                       dtype=np.float64),
                 faces=np.asarray(column["faces"], dtype=np.int64))
        entries.append({"key": column["key"], "npz": str(npz)})

    job = {
        "render_dir": str(render_dir),
        "pose_cameras": str((root / "factory" / "rc1g" / "data"
                             / "pose_cameras.json").resolve()),
        "views": list(views),
        "columns": entries,
    }
    job_path = render_dir / "render_job.json"
    job_path.write_text(json.dumps(job, indent=2, sort_keys=True),
                        encoding="utf-8")

    script = Path(__file__).resolve()
    proc = subprocess.run(
        [_blender_exe(root), "--background", "--factory-startup",
         "--python-exit-code", "1", "--python", str(script), "--", "--render", "--job",
         str(job_path)],
        capture_output=True, text=True, timeout=timeout)
    meta_path = render_dir / "render_meta.json"
    if proc.returncode or not meta_path.exists():
        raise RenderRefused(
            f"the Blender render failed (rc={proc.returncode}). "
            f"stderr tail: {proc.stderr[-1200:]}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


# =====================================================================
# 8. The whole job
# =====================================================================


def procedural_baseline() -> dict:
    """The CURRENT PROCEDURAL BEERUZ column, as plain verts and faces.

    Read here, in the parent, so the Blender child never has to know
    the procedural pipeline exists.
    """
    from factory.rc1g import refcamera

    mesh = refcamera.candidate_mesh()
    return {
        "key": "procedural",
        "verts": np.asarray(mesh["verts"], dtype=np.float64),
        "faces": np.asarray(mesh["silhouette_tris"], dtype=np.int64),
        "title": "CURRENT PROCEDURAL BEERUZ",
        "subtitle": f"{mesh['candidate']}  {mesh['digest'][:12]}",
        "note": "the SILHOUETTE triangles only, 1.20 m and above, so "
                "the flat cut at the foot of the frame is the metric's "
                "floor and not a modelling decision",
        "digest": mesh["digest"],
        "candidate": mesh["candidate"],
    }


def render_candidates(candidates: list, out_dir, *,
                      prefix: str = "",
                      model_id: str = "UNKNOWN",
                      weights_digest: str = "UNKNOWN",
                      seed="UNKNOWN",
                      usable_as_training_data=None,
                      include_reference: bool = True,
                      include_procedural: bool = True,
                      views: list | None = None,
                      root: Path | None = None) -> dict:
    """Boards for N candidates, plus the manifest that explains them.

    `candidates` is a list of {"key", "title", "subtitle", "verts",
    "faces", "normalization", ...}. There may be any number.
    """
    root = REPO_ROOT if root is None else Path(root)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    views = list(views or VIEW_ORDER)

    from factory.rc1 import pngio
    from factory.rc1.contracts import file_digest
    from factory.rc1g import posecamera

    cameras = posecamera.load_pose_cameras()
    columns = []
    if include_procedural:
        columns.append(procedural_baseline())
    for candidate in candidates:
        columns.append({**candidate,
                        "verts": np.asarray(candidate["verts"],
                                            dtype=np.float64),
                        "faces": np.asarray(candidate["faces"],
                                            dtype=np.int64)})

    meta = render_columns(columns, views, out_dir, root=root)
    render_dir = out_dir / "renders"

    reference_proof = reference_gate(root) if include_reference else None
    agreement: dict = {}
    framing: dict = {}
    boards: dict = {}
    for view in views:
        record = cameras["views"][view]
        panels = []
        if include_reference:
            panels.append({
                "title": "REFERENCE",
                "subtitle": f"concept sheet "
                            f"{reference_proof['sheet']['sha256'][:12]}",
                "image": reference_crop(view, root)})
        for column in columns:
            png = render_dir / meta["renders"][column["key"]][view][
                "path"]
            check = render_agreement(png, record, column["verts"],
                                     column["faces"])
            agreement.setdefault(column["key"], {})[view] = check
            framing.setdefault(column["key"], {})[view] = (
                framing_report(record, column["verts"]))
            panels.append({
                "title": column.get("title", column["key"].upper()),
                "subtitle": column.get("subtitle", ""),
                "image": pngio.read_png(png),
                "colour": _AMBER if view == RESTRICTED_VIEW else _INK})
        extra = [column["note"] for column in columns
                 if column.get("note")]
        confidences = sorted({
            candidate.get("normalization", {})
            .get("normalization_confidence", "UNKNOWN")
            for candidate in candidates}) or ["N/A"]
        board = compose_board(
            view, panels, model_id=model_id,
            weights_digest=weights_digest, seed=seed,
            normalization_confidence="/".join(confidences),
            extra=extra)
        path = out_dir / f"{prefix}{view}.png"
        pngio.write_png(path, board)
        boards[view] = {
            "path": path.name,
            "digest": file_digest(path),
            "size": [int(board.shape[1]), int(board.shape[0])],
            "columns": [panel["title"] for panel in panels],
            "authority": ("RESTRICTED_DIAGNOSTIC"
                          if view == RESTRICTED_VIEW
                          else "PRIMARY_OR_SUPPORTING"),
        }

    manifest = {
        "afgen_render_version": AFGEN_RENDER_VERSION,
        "paths_are": "file names relative to the directory holding "
                     "this manifest. NOTHING here is an absolute path: "
                     "a manifest whose digest changes because someone "
                     "chose a different --out is not replayable "
                     "evidence, and this lane's whole job is evidence.",
        "borrowed_private_names": list(BORROWED_PRIVATE_NAMES),
        "camera_source": "factory/rc1g/data/pose_cameras.json "
                         "(ACCEPTED). No camera was fitted, adjusted or "
                         "selected by this module.",
        "camera_file_digest": posecamera.verify_file_digest(),
        "cameras_used": {view: cameras["views"][view]["camera_digest"]
                         for view in views},
        "refitted_cameras_used": False,
        "rejected_cameras_used": False,
        "generator": {
            "model_id": model_id,
            "weights_digest": weights_digest,
            "seed": seed,
            "usable_as_training_data": usable_as_training_data,
            "determinism":
                "NEURAL OUTPUT IS NOT DETERMINISTIC and is never "
                "described as such. A candidate is pinned by artifact "
                "hash + seed + model digest. Everything downstream of "
                "the frozen .glb -- this normalization, this render, "
                "these boards -- is deterministic in the ordinary way.",
        },
        # `usable_as_training_data` is stamped on EVERY candidate, not
        # only on the run: it is recorded at generation time because it
        # cannot be reconstructed later, and a candidate that outlives
        # this manifest must still carry it.
        "candidates": [
            {"usable_as_training_data": usable_as_training_data,
             **{k: v for k, v in candidate.items()
                if k not in ("verts", "faces")}}
            for candidate in candidates],
        "procedural_baseline": (
            {k: v for k, v in columns[0].items()
             if k not in ("verts", "faces")}
            if include_procedural else None),
        "boards": boards,
        "render_meta": meta,
        "render_agreement": agreement,
        "framing": framing,
        "scoring_tier": "T1 VISUAL ONLY. No similarity number, no IoU "
                        "against the reference, no ranking and no "
                        "PASS is produced here; every landmark family "
                        "is UNKNOWN at this tier.",
        "reference": reference_proof,
        "rights": RIGHTS,
        "beautified": False,
        "approves": "NOTHING. Gary is the visual gate.",
    }
    (out_dir / "render_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str),
        encoding="utf-8")
    return manifest


def prepare_candidate(glb_path, *, key: str, title: str,
                      subtitle: str | None = None,
                      expect_heavier_side: str | None = None,
                      subject_kind: str | None = None,
                      stated_front: str | None = None,
                      stated_up: str | None = None) -> dict:
    """Import, inspect, normalize -- everything before the render."""
    from factory.rc1.contracts import file_digest

    glb_path = Path(glb_path)
    loaded = load_candidate(glb_path)
    placement = normalize(loaded["verts"], loaded["faces"],
                          labels=loaded["component_labels"],
                          subject_kind=subject_kind,
                          stated_front=stated_front,
                          stated_up=stated_up)
    if placement["matrix"] is None:
        raise NormalizationRefused(
            f"{glb_path.name}: {placement.get('refused')}")
    world = apply_transform(loaded["verts"], placement["matrix"])
    if expect_heavier_side:
        assert_expected_chirality(placement["chirality"],
                                  expect_heavier_side)
    digest = file_digest(glb_path)
    return {
        "key": key,
        "title": title,
        "subtitle": subtitle or f"{glb_path.name}  {digest[:12]}",
        "verts": world,
        "faces": loaded["faces"],
        "source": str(glb_path),
        "source_sha256": digest,
        "axis_convention": loaded["axis_convention"],
        "generator_string": loaded["generator"],
        "dropped": loaded["dropped"],
        "non_mesh_nodes": loaded["non_mesh_nodes"],
        "inspection": loaded["inspection"],
        "normalization": placement,
        "expected_heavier_lateral_side": expect_heavier_side,
    }


# =====================================================================
# 9. CLI
# =====================================================================


def _parse_args(argv: list) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AFGEN lane C: a .glb becomes four boards.")
    parser.add_argument("--render", action="store_true",
                        help="internal: run inside Blender")
    parser.add_argument("--job")
    parser.add_argument("--glb", action="append", default=[],
                        help="candidate GLB; repeatable")
    parser.add_argument("--title", action="append", default=[],
                        help="column title, paired with --glb by order")
    parser.add_argument("--out")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--model-id", default="UNKNOWN")
    parser.add_argument("--weights-digest", default="UNKNOWN")
    parser.add_argument("--seed", default="UNKNOWN")
    parser.add_argument("--usable-as-training-data",
                        choices=("true", "false", "unknown"),
                        default="unknown",
                        help="recorded at generation time because it "
                             "cannot be reconstructed later")
    parser.add_argument("--expect-heavier-side", default=None)
    parser.add_argument("--assume-front", default=None,
                        choices=("+X", "-X", "+Y", "-Y", "+Z", "-Z"),
                        help="state the FRONT axis when measurement "
                             "cannot resolve it. Recorded as STATED, "
                             "never as measured, and refused if it "
                             "contradicts a resolved measurement.")
    parser.add_argument("--assume-up", default=None,
                        choices=("+X", "-X", "+Y", "-Y", "+Z", "-Z"),
                        help="state the UP axis; same rules as "
                             "--assume-front.")
    parser.add_argument("--subject-kind", default=None,
                        choices=("HEAD_LIKE", "FULL_FIGURE"))
    parser.add_argument("--no-procedural", action="store_true")
    parser.add_argument("--no-reference", action="store_true")
    return parser.parse_args(argv)


def main(argv: list | None = None) -> int:    # pragma: no cover - CLI
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    args = _parse_args(argv)
    if args.render:
        _render_in_blender(Path(args.job))
        return 0
    if not args.glb or not args.out:
        raise SystemExit("--glb and --out are required")
    candidates = []
    for order, glb in enumerate(args.glb):
        letter = chr(ord("A") + order)
        title = (args.title[order] if order < len(args.title)
                 else f"CANDIDATE {letter}")
        candidates.append(prepare_candidate(
            glb, key=f"candidate_{letter.lower()}", title=title,
            expect_heavier_side=args.expect_heavier_side,
            subject_kind=args.subject_kind,
            stated_front=args.assume_front,
            stated_up=args.assume_up))
    usable = {"true": True, "false": False,
              "unknown": None}[args.usable_as_training_data]
    render_candidates(
        candidates, args.out, prefix=args.prefix,
        model_id=args.model_id, weights_digest=args.weights_digest,
        seed=args.seed, usable_as_training_data=usable,
        include_procedural=not args.no_procedural,
        include_reference=not args.no_reference)
    return 0


if __name__ == "__main__":                    # pragma: no cover
    raise SystemExit(main())
