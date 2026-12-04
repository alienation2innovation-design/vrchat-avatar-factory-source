"""Shared scaffolding for the AFGEN lane-C render tests.

Everything here is pure Python: the whole import/normalize/board path
is exercised with no Blender executable present, so this suite is green
on a machine that has never installed one. The handful of tests that
genuinely need the pinned executable are marked `blender` and SKIP when
it is absent -- never faked, never forced.

WHY THIS IS NOT `conftest.py`. Several test directories in this repo
each have one, and `from conftest import ...` resolves to whichever was
imported first when more than one directory is collected in the same
run. That is invisible while `pytest tests/unit/generation_render`
passes and breaks the moment the whole suite runs, so the helpers live
under a name nothing else can claim and `conftest.py` next door holds
only the fixtures.
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
AUTHORING = REPO_ROOT / "blender_scripts" / "authoring"
for _p in (str(REPO_ROOT), str(AUTHORING)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import afgen_candidate_render as AR      # noqa: E402

FIXTURE_GLB = REPO_ROOT / "tests" / "fixtures" / "afgen" / \
    "fixture_head.glb"
FIXTURE_JSON = REPO_ROOT / "tests" / "fixtures" / "afgen" / \
    "fixture_head.json"


def fixture_facts() -> dict:
    return json.loads(FIXTURE_JSON.read_text(encoding="utf-8"))


def load_fixture() -> dict:
    """The fixture as Blender's own importer would deliver it."""
    return AR.load_candidate(FIXTURE_GLB)


def place_fixture(mesh: dict) -> dict:
    return AR.normalize(mesh["verts"], mesh["faces"],
                        labels=mesh["component_labels"])


def mirrored(mesh: dict) -> dict:
    """The fixture, reflected across its own lateral axis.

    The winding is reversed with the reflection so the result is a
    valid closed surface rather than an inside-out one: the point of
    the test is that a MIRRORED CHARACTER is caught, not that a broken
    mesh is caught.
    """
    verts = np.asarray(mesh["verts"], dtype=np.float64).copy()
    verts[:, 0] *= -1.0
    faces = np.asarray(mesh["faces"], dtype=np.int64)[:, ::-1].copy()
    return {"verts": verts, "faces": faces}


# ---------------------------------------------------------------------
# Synthetic meshes, built here so the suite never needs a second binary
# fixture and never writes one into a Lead-owned directory.
# ---------------------------------------------------------------------


def uv_sphere(radius: float = 1.0, rings: int = 18,
              segments: int = 24, centre=(0.0, 0.0, 0.0)) -> tuple:
    """A closed UV sphere from explicit arrays.

    Built with `from_pydata`-style explicit vertices and faces, never a
    `bpy.ops` primitive: the sphere operator's face order is
    process-dependent, which the clean-room QA lane measured the hard
    way.
    """
    verts = [(0.0, 0.0, radius)]
    for ring in range(1, rings):
        theta = math.pi * ring / rings
        for segment in range(segments):
            phi = 2.0 * math.pi * segment / segments
            verts.append((radius * math.sin(theta) * math.cos(phi),
                          radius * math.sin(theta) * math.sin(phi),
                          radius * math.cos(theta)))
    verts.append((0.0, 0.0, -radius))
    bottom = len(verts) - 1

    faces = []
    for segment in range(segments):
        nxt = (segment + 1) % segments
        faces.append((0, 1 + segment, 1 + nxt))
    for ring in range(rings - 2):
        base = 1 + ring * segments
        below = base + segments
        for segment in range(segments):
            nxt = (segment + 1) % segments
            faces.append((base + segment, below + segment,
                          below + nxt))
            faces.append((base + segment, below + nxt, base + nxt))
    base = 1 + (rings - 2) * segments
    for segment in range(segments):
        nxt = (segment + 1) % segments
        faces.append((bottom, base + nxt, base + segment))

    offset = np.asarray(centre, dtype=np.float64)
    return (np.asarray(verts, dtype=np.float64) + offset,
            np.asarray(faces, dtype=np.int64))


def box(low, high) -> tuple:
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    verts = np.array([
        [low[0], low[1], low[2]], [high[0], low[1], low[2]],
        [high[0], high[1], low[2]], [low[0], high[1], low[2]],
        [low[0], low[1], high[2]], [high[0], low[1], high[2]],
        [high[0], high[1], high[2]], [low[0], high[1], high[2]]])
    faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
        dtype=np.int64)
    return verts, faces


def join(*meshes) -> tuple:
    verts, faces, base = [], [], 0
    for mesh_verts, mesh_faces in meshes:
        verts.append(np.asarray(mesh_verts, dtype=np.float64))
        faces.append(np.asarray(mesh_faces, dtype=np.int64) + base)
        base += len(mesh_verts)
    return np.concatenate(verts), np.concatenate(faces)


# ---------------------------------------------------------------------
# A minimal GLB writer, so the refusal tests can hand the reader a file
# that is deliberately wrong.
# ---------------------------------------------------------------------


def write_glb(path: Path, document: dict, binary: bytes) -> Path:
    import json as _json

    text = _json.dumps(document, separators=(",", ":")).encode("utf-8")
    text += b" " * ((4 - len(text) % 4) % 4)
    blob = binary + b"\0" * ((4 - len(binary) % 4) % 4)
    body = (struct.pack("<II", len(text), 0x4E4F534A) + text
            + struct.pack("<II", len(blob), 0x004E4942) + blob)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body))
                     + body)
    return path


def simple_glb(path: Path, verts: np.ndarray, faces: np.ndarray, *,
               node_extra: dict | None = None,
               mode: int = 4,
               drop_position: bool = False) -> Path:
    """A one-primitive GLB from explicit arrays."""
    verts = np.asarray(verts, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.uint32)
    index_bytes = faces.tobytes()
    index_bytes += b"\0" * ((4 - len(index_bytes) % 4) % 4)
    position_bytes = verts.tobytes()
    binary = index_bytes + position_bytes

    attributes = {} if drop_position else {"POSITION": 1}
    node = {"name": "candidate", "mesh": 0}
    node.update(node_extra or {})
    document = {
        "asset": {"version": "2.0", "generator": "afgen tests"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node],
        "meshes": [{"name": "candidate",
                    "primitives": [{"attributes": attributes,
                                    "indices": 0, "mode": mode}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5125, "type": "SCALAR",
             "count": int(faces.size)},
            {"bufferView": 1, "componentType": 5126, "type": "VEC3",
             "count": int(len(verts))}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0,
             "byteLength": int(faces.nbytes)},
            {"buffer": 0, "byteOffset": len(index_bytes),
             "byteLength": int(verts.nbytes)}],
        "buffers": [{"byteLength": len(binary)}],
    }
    return write_glb(path, document, binary)


def grey(height: int, width: int, value: int = 90) -> np.ndarray:
    return np.full((height, width, 3), value, dtype=np.uint8)


# ---------------------------------------------------------------------
# Reading the module as code rather than as text.
#
# A substring search over the source cannot tell a call from a comment
# explaining why the call is not made, and this module's docstring
# names the very things it must not do.
# ---------------------------------------------------------------------


def _parsed(module):
    import ast
    return ast.parse(Path(module.__file__).read_text(encoding="utf-8"))


def imported_modules(module) -> set:
    import ast
    names = set()
    for node in ast.walk(_parsed(module)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{alias.name}"
                         for alias in node.names)
    return names


def code_strings(module) -> list:
    """Every string literal that is NOT a docstring."""
    import ast

    tree = _parsed(module)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef,
                             ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                docstrings.add(id(body[0].value))
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings]


def attribute_chains(module) -> set:
    """Dotted attribute expressions such as `out.parent.parent`."""
    import ast

    found = set()
    for node in ast.walk(_parsed(module)):
        if not isinstance(node, ast.Attribute):
            continue
        parts, current = [], node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
            found.add(".".join(reversed(parts)))
    return found
