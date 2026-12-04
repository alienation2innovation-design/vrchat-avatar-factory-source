"""A dependency-free reader for the few facts a GLB must declare.

Deliberately tiny. This is not a mesh library and must never become
one — real analysis (watertightness, component count, manifoldness)
belongs to the QA layer with its pinned ``trimesh``. What can be read
straight out of a glTF container without importing anything is read
here; everything else stays UNKNOWN rather than being guessed.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GLB_MAGIC = 0x46546C67          # 'glTF'
CHUNK_JSON = 0x4E4F534A         # 'JSON'
CHUNK_BIN = 0x004E4942          # 'BIN\0'
MODE_TRIANGLES = 4


class GlbError(RuntimeError):
    """The file is not a GLB this reader understands."""


@dataclass(frozen=True)
class GlbFacts:
    vert_count: int
    face_count: int
    has_uv: bool
    has_pbr: bool
    primitive_count: int
    non_triangle_primitives: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "vert_count": self.vert_count,
            "face_count": self.face_count,
            "has_uv": self.has_uv,
            "has_pbr": self.has_pbr,
            "primitive_count": self.primitive_count,
            "non_triangle_primitives": self.non_triangle_primitives,
        }


def read_gltf_json(path: Path | str) -> dict[str, Any]:
    """The JSON chunk of a binary glTF."""
    data = Path(path).read_bytes()
    if len(data) < 12:
        raise GlbError(f"{path}: too short to be a GLB")
    magic, _version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise GlbError(f"{path}: not a GLB (magic {magic:#x})")
    if length != len(data):
        raise GlbError(f"{path}: header length {length} != file size "
                       f"{len(data)}")
    offset = 12
    while offset + 8 <= len(data):
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        body = data[offset + 8: offset + 8 + chunk_length]
        if chunk_type == CHUNK_JSON:
            return json.loads(body.decode("utf-8"))
        offset += 8 + chunk_length + (-chunk_length % 4)
    raise GlbError(f"{path}: no JSON chunk")


def read_facts(path: Path | str) -> GlbFacts:
    """Vertex/face counts and material presence, straight from the file.

    Face count is only meaningful for triangle primitives; anything
    else is counted separately rather than folded in, because a
    silently-included quad strip would make a downstream face-count
    comparison quietly wrong.
    """
    gltf = read_gltf_json(path)
    accessors = gltf.get("accessors", [])
    verts = 0
    faces = 0
    has_uv = False
    primitives = 0
    non_triangles = 0
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            primitives += 1
            mode = prim.get("mode", MODE_TRIANGLES)
            attributes = prim.get("attributes", {})
            position = attributes.get("POSITION")
            if position is not None and 0 <= position < len(accessors):
                verts += int(accessors[position].get("count", 0))
            if any(key.startswith("TEXCOORD_") for key in attributes):
                has_uv = True
            if mode != MODE_TRIANGLES:
                non_triangles += 1
                continue
            indices = prim.get("indices")
            if indices is not None and 0 <= indices < len(accessors):
                faces += int(accessors[indices].get("count", 0)) // 3
            elif position is not None and 0 <= position < len(accessors):
                faces += int(accessors[position].get("count", 0)) // 3
    has_pbr = any("pbrMetallicRoughness" in m
                  for m in gltf.get("materials", []))
    return GlbFacts(vert_count=verts, face_count=faces, has_uv=has_uv,
                    has_pbr=has_pbr, primitive_count=primitives,
                    non_triangle_primitives=non_triangles)
