"""A minimal glTF 2.0 reader, and a small `.glb` writer for the tests.

gltfpack (the only released meshoptimizer executable) writes glTF ONLY:
`.gltf` with a sibling `.bin`, or a single `.glb`. The meshoptimizer
adapter therefore has to READ glTF to judge what came back, and this
module is exactly as much glTF as that judgement needs and no more:

    read_gltf(path) -> GltfScene

handles `.glb` (12-byte header, a JSON chunk, a BIN chunk) and `.gltf`
with an external buffer beside it or a data-URI buffer; accessors of
componentType FLOAT / VEC3 for POSITION (and NORMAL / TEXCOORD_0 when
present), indices of UNSIGNED_BYTE / SHORT / INT, `byteStride`,
`byteOffset`, non-indexed triangle lists, node transforms (applied, and
reported as `transformed`), and primitive `mode` 4 only.

It REFUSES everything else rather than guessing: any other primitive
mode, any `extensionsRequired` entry at all, KHR_mesh_quantization /
EXT_meshopt_compression / KHR_draco_mesh_compression anywhere they can
appear (top level, a bufferView, a primitive), sparse accessors,
non-FLOAT positions, a primitive without a material, a material or a
node-owned mesh without an identity. The plan the adapter binds runs
gltfpack with `-noq`, so quantized or compressed data in the output
means the plan was not honoured, and a reader that decoded it anyway
would hand positions that are not the tool's to the protection checks.

`write_gltf(scene, path)` writes a `.glb` the reader round-trips
byte-for-byte on the arrays. It exists for the unit suite and the fake
tool; nothing in the factory ships a glTF it wrote here.

No third-party glTF library: `struct`, `json`, `base64` and numpy.
Host-side only: nothing here starts a process or touches Blender.
"""
from __future__ import annotations

import base64
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from factory.dcc.model import DccContractError

# ----------------------------------------------------------- vocabulary

GLB_MAGIC = 0x46546C67          # 'glTF'
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A         # 'JSON'
CHUNK_BIN = 0x004E4942          # 'BIN\0'
HEADER_BYTES = 12
CHUNK_HEADER_BYTES = 8

BYTE, UNSIGNED_BYTE, SHORT, UNSIGNED_SHORT, UNSIGNED_INT, FLOAT = (
    5120, 5121, 5122, 5123, 5125, 5126)
TRIANGLES = 4
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963

_COMPONENT_DTYPE = {
    BYTE: np.int8, UNSIGNED_BYTE: np.uint8, SHORT: np.int16,
    UNSIGNED_SHORT: np.uint16, UNSIGNED_INT: np.uint32, FLOAT: np.float32}
_TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
               "MAT2": 4, "MAT3": 9, "MAT4": 16}
_INDEX_TYPES = (UNSIGNED_BYTE, UNSIGNED_SHORT, UNSIGNED_INT)

#: Extensions whose presence ANYWHERE means the positions in the file
#: are not plain float32 the way `-noq` promises. Refused on sight.
REFUSED_EXTENSIONS: tuple[str, ...] = (
    "KHR_mesh_quantization", "EXT_meshopt_compression",
    "KHR_draco_mesh_compression")

SUFFIXES = (".glb", ".gltf")
_DATA_URI_PREFIX = "data:"


class GltfRefused(DccContractError):
    """The file is not glTF 2.0 this reader will vouch for."""


class GltfExtensionsRefused(GltfRefused):
    """The file carries an extension the plan (`-noq`) rules out. Kept
    distinct so a verifier can name `[extensions-present]` rather than
    `[malformed-scene]`."""


# --------------------------------------------------------------- values


def _array(value, what: str, dtype, width: int) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise DccContractError(
            f"{what} must be a numpy array, not {type(value).__name__}")
    if value.dtype != dtype:
        raise DccContractError(
            f"{what} must have dtype {np.dtype(dtype).name}, not "
            f"{value.dtype.name}; glTF stores exactly that and the round "
            f"trip is byte-for-byte")
    if value.ndim != 2 or value.shape[1] != width:
        raise DccContractError(
            f"{what} must have shape (n, {width}), not {value.shape}")
    return value


@dataclass(frozen=True)
class GltfPrimitive:
    """One triangle primitive: its owning node's name, its material's
    name, float32 positions in WORLD space (node transforms applied),
    uint32 triangles, and normals / texcoords when the file had them."""

    node: str
    material: str
    positions: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray | None = None
    texcoords: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.node, str) or not isinstance(self.material, str):
            raise DccContractError("node and material names are strings")
        _array(self.positions, "positions", np.float32, 3)
        _array(self.triangles, "triangles", np.uint32, 3)
        if self.triangles.size and int(self.triangles.max()) >= len(self.positions):
            raise DccContractError(
                f"triangles index up to {int(self.triangles.max())} and there "
                f"are {len(self.positions)} positions")
        if self.normals is not None:
            _array(self.normals, "normals", np.float32, 3)
            if len(self.normals) != len(self.positions):
                raise DccContractError("normals and positions differ in count")
        if self.texcoords is not None:
            _array(self.texcoords, "texcoords", np.float32, 2)
            if len(self.texcoords) != len(self.positions):
                raise DccContractError("texcoords and positions differ in count")

    def __eq__(self, other) -> bool:   # arrays need array comparison
        if not isinstance(other, GltfPrimitive):
            return NotImplemented
        return (self.node == other.node and self.material == other.material
                and np.array_equal(self.positions, other.positions)
                and np.array_equal(self.triangles, other.triangles)
                and _same_optional(self.normals, other.normals)
                and _same_optional(self.texcoords, other.texcoords))

    __hash__ = None  # type: ignore[assignment]


def _same_optional(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return np.array_equal(a, b)


@dataclass(frozen=True)
class GltfScene:
    """What was read: every primitive, every node name in file order
    (an unnamed node is ""), every material name in file order, the
    asset generator string, the extension lists exactly as declared,
    and whether any node carried a non-identity transform."""

    primitives: tuple[GltfPrimitive, ...]
    node_names: tuple[str, ...]
    material_names: tuple[str, ...]
    generator: str = ""
    extensions_used: tuple[str, ...] = ()
    extensions_required: tuple[str, ...] = ()
    transformed: bool = False
    node_transforms: tuple = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "primitives", tuple(self.primitives))
        object.__setattr__(self, "node_names", tuple(self.node_names))
        object.__setattr__(self, "material_names", tuple(self.material_names))
        object.__setattr__(self, "extensions_used", tuple(self.extensions_used))
        object.__setattr__(self, "extensions_required",
                           tuple(self.extensions_required))
        for primitive in self.primitives:
            if not isinstance(primitive, GltfPrimitive):
                raise DccContractError(
                    f"primitives are GltfPrimitive, not {type(primitive).__name__}")
            if primitive.node not in self.node_names:
                raise DccContractError(
                    f"primitive names node {primitive.node!r}, which is not "
                    f"one of {list(self.node_names)}")
            if primitive.material not in self.material_names:
                raise DccContractError(
                    f"primitive names material {primitive.material!r}, which "
                    f"is not one of {list(self.material_names)}")

    @property
    def triangle_count(self) -> int:
        return int(sum(len(p.triangles) for p in self.primitives))

    @property
    def vertex_count(self) -> int:
        return int(sum(len(p.positions) for p in self.primitives))

    @property
    def mesh_count(self) -> int:
        """One mesh per node that owns primitives (how the writer lays
        them out; the reader reports the file's own count separately)."""
        return len({p.node for p in self.primitives})


# ------------------------------------------------------------ reading


def _need(mapping, key, what: str, kind=None):
    if not isinstance(mapping, dict) or key not in mapping:
        raise GltfRefused(f"{what} has no {key!r}")
    value = mapping[key]
    if kind is not None and (isinstance(value, bool) or not isinstance(value, kind)):
        raise GltfRefused(
            f"{what}.{key} is {value!r}, not {getattr(kind, '__name__', kind)}")
    return value


def _index(value, what: str, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < upper:
        raise GltfRefused(f"{what} {value!r} is not an index below {upper}")
    return value


def _refuse_extensions(document: dict) -> None:
    """Every place an extension can be named, checked BEFORE any
    accessor is decoded."""
    required = document.get("extensionsRequired") or []
    used = document.get("extensionsUsed") or []
    if not isinstance(required, list) or not isinstance(used, list):
        raise GltfRefused("extensionsRequired / extensionsUsed must be lists")
    if required:
        raise GltfExtensionsRefused(
            f"the file requires extensions {required}; the plan ran with "
            f"-noq and this reader decodes plain float32 glTF only, so a "
            f"required extension means the plan was not honoured")
    hit = sorted(set(used) & set(REFUSED_EXTENSIONS))
    if hit:
        raise GltfExtensionsRefused(
            f"the file uses {hit}; the plan ran with -noq and none of "
            f"{list(REFUSED_EXTENSIONS)} may appear")
    for view in document.get("bufferViews") or []:
        found = sorted(set((view.get("extensions") or {})) & set(REFUSED_EXTENSIONS))
        if found:
            raise GltfExtensionsRefused(
                f"a bufferView carries {found}; its bytes are not plain data")
    for mesh in document.get("meshes") or []:
        for primitive in mesh.get("primitives") or []:
            found = sorted(set((primitive.get("extensions") or {}))
                           & set(REFUSED_EXTENSIONS))
            if found:
                raise GltfExtensionsRefused(
                    f"a primitive carries {found}; its geometry is not plain data")


def _read_container(path: Path) -> tuple[dict, bytes | None]:
    """The JSON document and, for a .glb, its BIN chunk."""
    if not path.is_file():
        raise GltfRefused(f"glTF file does not exist: {path}")
    if path.suffix.lower() not in SUFFIXES:
        raise GltfRefused(
            f"{path} is neither .glb nor .gltf; gltfpack writes .glb or "
            f".gltf and this reader reads nothing else")
    data = path.read_bytes()
    if not data:
        raise GltfRefused(f"{path} is empty")
    if path.suffix.lower() == ".gltf":
        try:
            document = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as problem:
            raise GltfRefused(f"{path} is not a JSON document: {problem}") from None
        if not isinstance(document, dict):
            raise GltfRefused(f"{path} is not a JSON object")
        return document, None

    if len(data) < HEADER_BYTES + CHUNK_HEADER_BYTES:
        raise GltfRefused(f"{path} is {len(data)} bytes; too short for a GLB header")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise GltfRefused(f"{path} does not start with the GLB magic 'glTF'")
    if version != GLB_VERSION:
        raise GltfRefused(f"{path} is GLB version {version}, not 2")
    if length != len(data):
        raise GltfRefused(
            f"{path} declares length {length} and is {len(data)} bytes; a "
            f"truncated or padded container is refused")
    offset = HEADER_BYTES
    json_bytes: bytes | None = None
    bin_bytes: bytes | None = None
    first = True
    while offset < len(data):
        if offset + CHUNK_HEADER_BYTES > len(data):
            raise GltfRefused(f"{path}: chunk header overruns the file")
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        start = offset + CHUNK_HEADER_BYTES
        end = start + chunk_length
        if end > len(data):
            raise GltfRefused(f"{path}: chunk overruns the file")
        if first and chunk_type != CHUNK_JSON:
            raise GltfRefused(f"{path}: the first chunk must be JSON")
        first = False
        if chunk_type == CHUNK_JSON:
            if json_bytes is not None:
                raise GltfRefused(f"{path}: two JSON chunks")
            json_bytes = data[start:end]
        elif chunk_type == CHUNK_BIN:
            if bin_bytes is not None:
                raise GltfRefused(f"{path}: two BIN chunks")
            bin_bytes = data[start:end]
        # unknown chunk types are skipped per the specification
        if chunk_length % 4:
            raise GltfRefused(f"{path}: chunk length {chunk_length} is not 4-aligned")
        offset = end
    if json_bytes is None:
        raise GltfRefused(f"{path}: no JSON chunk")
    try:
        document = json.loads(json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as problem:
        raise GltfRefused(f"{path}: the JSON chunk is not JSON: {problem}") from None
    if not isinstance(document, dict):
        raise GltfRefused(f"{path}: the JSON chunk is not an object")
    return document, bin_bytes


def _load_buffers(document: dict, path: Path, bin_chunk: bytes | None) -> list[bytes]:
    buffers = document.get("buffers") or []
    if not isinstance(buffers, list):
        raise GltfRefused("buffers must be a list")
    loaded: list[bytes] = []
    for number, buffer in enumerate(buffers):
        length = _need(buffer, "byteLength", f"buffer {number}", int)
        uri = buffer.get("uri")
        if uri is None:
            if number != 0 or bin_chunk is None:
                raise GltfRefused(
                    f"buffer {number} has no uri and there is no BIN chunk for it")
            data = bin_chunk
        elif not isinstance(uri, str):
            raise GltfRefused(f"buffer {number} uri is not a string")
        elif uri.startswith(_DATA_URI_PREFIX):
            head, comma, payload = uri.partition(",")
            if not comma or not head.endswith(";base64"):
                raise GltfRefused(f"buffer {number} data uri is not base64")
            try:
                data = base64.b64decode(payload, validate=True)
            except (ValueError, TypeError) as problem:
                raise GltfRefused(
                    f"buffer {number} data uri does not decode: {problem}") from None
        else:
            if "://" in uri or uri.startswith(("/", "\\")) or ".." in Path(uri).parts \
                    or Path(uri).is_absolute() or ":" in uri:
                raise GltfRefused(
                    f"buffer {number} uri {uri!r} is not a plain file name "
                    f"beside the .gltf; a buffer is read from the same "
                    f"directory only, never from a scheme, a parent or an "
                    f"absolute path")
            target = (path.parent / uri)
            if target.resolve().parent != path.parent.resolve():
                raise GltfRefused(
                    f"buffer {number} uri {uri!r} leaves the .gltf directory")
            if not target.is_file():
                raise GltfRefused(f"buffer {number} uri {uri!r} does not exist")
            data = target.read_bytes()
        if len(data) < length:
            raise GltfRefused(
                f"buffer {number} declares {length} bytes and {len(data)} "
                f"were found")
        loaded.append(data[:length])
    return loaded


def _view_bytes(document: dict, buffers: list[bytes], view_index: int
                ) -> tuple[bytes, int]:
    views = document.get("bufferViews") or []
    _index(view_index, "bufferView", len(views))
    view = views[view_index]
    buffer_index = _need(view, "buffer", f"bufferView {view_index}", int)
    _index(buffer_index, "buffer", len(buffers))
    length = _need(view, "byteLength", f"bufferView {view_index}", int)
    offset = view.get("byteOffset", 0)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise GltfRefused(f"bufferView {view_index} byteOffset {offset!r}")
    data = buffers[buffer_index]
    if offset + length > len(data):
        raise GltfRefused(
            f"bufferView {view_index} spans bytes {offset}..{offset + length} "
            f"of a {len(data)}-byte buffer; it overruns the buffer")
    stride = view.get("byteStride", 0)
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 0:
        raise GltfRefused(f"bufferView {view_index} byteStride {stride!r}")
    return data[offset:offset + length], stride


def _accessor(document: dict, buffers: list[bytes], accessor_index: int,
              what: str, *, component_types, type_names) -> np.ndarray:
    accessors = document.get("accessors") or []
    _index(accessor_index, f"{what} accessor", len(accessors))
    accessor = accessors[accessor_index]
    if "sparse" in accessor:
        raise GltfRefused(f"{what} accessor {accessor_index} is sparse; refused")
    component = _need(accessor, "componentType", f"{what} accessor", int)
    kind = _need(accessor, "type", f"{what} accessor", str)
    count = _need(accessor, "count", f"{what} accessor", int)
    if component not in component_types:
        raise GltfRefused(
            f"{what} accessor {accessor_index} has componentType {component}; "
            f"{what} must be one of {list(component_types)}"
            + (" (FLOAT)" if component_types == (FLOAT,) else ""))
    if kind not in type_names:
        raise GltfRefused(
            f"{what} accessor {accessor_index} has type {kind!r}; {what} must "
            f"be {'/'.join(type_names)}")
    if accessor.get("normalized"):
        raise GltfRefused(f"{what} accessor {accessor_index} is normalized; refused")
    if count < 0:
        raise GltfRefused(f"{what} accessor {accessor_index} count {count}")
    width = _TYPE_WIDTH[kind]
    dtype = np.dtype(_COMPONENT_DTYPE[component])
    element = width * dtype.itemsize
    if "bufferView" not in accessor:
        return np.zeros((count, width), dtype=dtype)   # all zeros per spec
    data, stride = _view_bytes(document, buffers, accessor["bufferView"])
    offset = accessor.get("byteOffset", 0)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise GltfRefused(f"{what} accessor {accessor_index} byteOffset {offset!r}")
    step = stride or element
    if step < element:
        raise GltfRefused(
            f"{what} accessor {accessor_index}: byteStride {stride} is smaller "
            f"than the {element}-byte element")
    needed = offset + (count - 1) * step + element if count else offset
    if needed > len(data):
        raise GltfRefused(
            f"{what} accessor {accessor_index} needs {needed} bytes of a "
            f"{len(data)}-byte bufferView; it overruns the view")
    if count == 0:
        return np.zeros((0, width), dtype=dtype)
    array = np.ndarray(shape=(count, width), dtype=dtype, buffer=data,
                       offset=offset, strides=(step, dtype.itemsize))
    return np.ascontiguousarray(array)


def _trs_matrix(node: dict, what: str) -> np.ndarray:
    matrix = np.eye(4)
    if "matrix" in node:
        values = node["matrix"]
        if not isinstance(values, list) or len(values) != 16:
            raise GltfRefused(f"{what} matrix is not 16 numbers")
        matrix = np.asarray(values, dtype=np.float64).reshape(4, 4).T   # column-major
        return matrix
    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    for name, value, width in (("translation", t, 3), ("rotation", r, 4), ("scale", s, 3)):
        if not isinstance(value, list) or len(value) != width \
                or not all(isinstance(c, (int, float)) and math.isfinite(c) for c in value):
            raise GltfRefused(f"{what} {name} is not {width} finite numbers")
    x, y, z, w = (float(c) for c in r)
    rotation = np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    matrix[:3, :3] = rotation @ np.diag([float(c) for c in s])
    matrix[:3, 3] = [float(c) for c in t]
    return matrix


def read_gltf(path) -> GltfScene:
    """Read a `.glb` or `.gltf`, or refuse. See the module docstring for
    what is decoded and what is refused; extensions are checked before
    any accessor is touched, so a quantized file is refused as an
    EXTENSION problem and not as a decoding one."""
    file = Path(path)
    document, bin_chunk = _read_container(file)
    asset = document.get("asset")
    version = asset.get("version") if isinstance(asset, dict) else None
    if not isinstance(version, str) or not version.startswith("2."):
        raise GltfRefused(
            f"{file}: asset.version is {version!r}; this reader reads glTF 2.0")
    generator = asset.get("generator", "")
    if not isinstance(generator, str):
        raise GltfRefused(f"{file}: asset.generator is not a string")
    _refuse_extensions(document)
    buffers = _load_buffers(document, file, bin_chunk)

    materials = document.get("materials") or []
    material_names: list[str] = []
    for number, material in enumerate(materials):
        name = material.get("name") if isinstance(material, dict) else None
        if not isinstance(name, str) or not name:
            raise GltfRefused(
                f"{file}: material {number} has no name; -km keeps named "
                f"materials and an unnamed one has no identity to compare")
        material_names.append(name)

    nodes = document.get("nodes") or []
    meshes = document.get("meshes") or []
    if not isinstance(nodes, list) or not isinstance(meshes, list):
        raise GltfRefused(f"{file}: nodes and meshes must be lists")
    node_names: list[str] = []
    for number, node in enumerate(nodes):
        if not isinstance(node, dict):
            raise GltfRefused(f"{file}: node {number} is not an object")
        name = node.get("name", "")
        if not isinstance(name, str):
            raise GltfRefused(f"{file}: node {number} name is not a string")
        node_names.append(name)

    # parents, world transforms, and the nearest named ancestor
    parent: dict[int, int] = {}
    for number, node in enumerate(nodes):
        for child in node.get("children") or []:
            child = _index(child, f"node {number} child", len(nodes))
            if child in parent:
                raise GltfRefused(f"{file}: node {child} has two parents")
            parent[child] = number
    world: dict[int, np.ndarray] = {}
    label: dict[int, str] = {}

    def resolve(index: int, depth: int = 0) -> None:
        if index in world:
            return
        if depth > len(nodes):
            raise GltfRefused(f"{file}: node hierarchy is cyclic")
        local = _trs_matrix(nodes[index], f"node {index}")
        own = node_names[index]
        if index in parent:
            resolve(parent[index], depth + 1)
            world[index] = world[parent[index]] @ local
            label[index] = own or label[parent[index]]
        else:
            world[index] = local
            label[index] = own

    for number in range(len(nodes)):
        resolve(number)

    transformed = any(not np.allclose(m, np.eye(4), atol=0.0) for m in world.values())
    mesh_nodes: dict[int, list[int]] = {}
    for number, node in enumerate(nodes):
        if "mesh" in node:
            mesh_nodes.setdefault(_index(node["mesh"], f"node {number} mesh",
                                         len(meshes)), []).append(number)
    for number in range(len(meshes)):
        if number not in mesh_nodes:
            raise GltfRefused(
                f"{file}: mesh {number} is referenced by no node; a mesh with "
                f"no node has no owner name")

    primitives: list[GltfPrimitive] = []
    for mesh_index, mesh in enumerate(meshes):
        rows = mesh.get("primitives") if isinstance(mesh, dict) else None
        if not isinstance(rows, list):
            raise GltfRefused(f"{file}: mesh {mesh_index} has no primitives list")
        for node_index in mesh_nodes[mesh_index]:
            matrix = world[node_index]
            for p_index, primitive in enumerate(rows):
                what = f"mesh {mesh_index} primitive {p_index}"
                mode = primitive.get("mode", TRIANGLES)
                if mode != TRIANGLES:
                    raise GltfRefused(
                        f"{file}: {what} has mode {mode}; only mode 4 "
                        f"(triangles) is read")
                attributes = _need(primitive, "attributes", what, dict)
                if "POSITION" not in attributes:
                    raise GltfRefused(f"{file}: {what} has no POSITION")
                if "material" not in primitive:
                    raise GltfRefused(
                        f"{file}: {what} has no material; -km keeps named "
                        f"materials and a primitive without one has no "
                        f"material identity")
                material_index = _index(primitive["material"], f"{what} material",
                                        len(material_names))
                positions = _accessor(document, buffers, attributes["POSITION"],
                                      "POSITION", component_types=(FLOAT,),
                                      type_names=("VEC3",))
                normals = texcoords = None
                if "NORMAL" in attributes:
                    normals = _accessor(document, buffers, attributes["NORMAL"],
                                        "NORMAL", component_types=(FLOAT,),
                                        type_names=("VEC3",))
                    if len(normals) != len(positions):
                        raise GltfRefused(f"{file}: {what} NORMAL count differs")
                if "TEXCOORD_0" in attributes:
                    texcoords = _accessor(document, buffers, attributes["TEXCOORD_0"],
                                          "TEXCOORD_0", component_types=(FLOAT,),
                                          type_names=("VEC2",))
                    if len(texcoords) != len(positions):
                        raise GltfRefused(f"{file}: {what} TEXCOORD_0 count differs")
                if "indices" in primitive:
                    flat = _accessor(document, buffers, primitive["indices"],
                                     "indices", component_types=_INDEX_TYPES,
                                     type_names=("SCALAR",)).reshape(-1)
                else:
                    flat = np.arange(len(positions), dtype=np.uint32)
                if len(flat) % 3:
                    raise GltfRefused(
                        f"{file}: {what} has {len(flat)} indices, not a "
                        f"multiple of 3")
                triangles = flat.astype(np.uint32).reshape(-1, 3)
                if triangles.size and int(triangles.max()) >= len(positions):
                    raise GltfRefused(
                        f"{file}: {what} indexes vertex {int(triangles.max())} "
                        f"and has {len(positions)} positions")
                if not np.all(np.isfinite(positions)):
                    raise GltfRefused(f"{file}: {what} has non-finite positions")
                if not np.allclose(matrix, np.eye(4), atol=0.0):
                    homogeneous = np.hstack([positions.astype(np.float64),
                                             np.ones((len(positions), 1))])
                    positions = (homogeneous @ matrix.T)[:, :3].astype(np.float32)
                    if normals is not None:
                        linear = np.linalg.inv(matrix[:3, :3]).T
                        rotated = normals.astype(np.float64) @ linear.T
                        norms = np.linalg.norm(rotated, axis=1, keepdims=True)
                        norms[norms == 0] = 1.0
                        normals = (rotated / norms).astype(np.float32)
                primitives.append(GltfPrimitive(
                    node=label[node_index], material=material_names[material_index],
                    positions=positions, triangles=triangles,
                    normals=normals, texcoords=texcoords))

    used = document.get("extensionsUsed") or []
    return GltfScene(
        primitives=tuple(primitives), node_names=tuple(node_names),
        material_names=tuple(material_names), generator=generator,
        extensions_used=tuple(str(x) for x in used),
        extensions_required=tuple(str(x) for x in
                                  (document.get("extensionsRequired") or [])),
        transformed=bool(transformed),
        node_transforms=tuple(world[i].tolist() for i in range(len(nodes))))


# ------------------------------------------------------------ writing


def _pad(data: bytes, fill: bytes) -> bytes:
    return data + fill * (-len(data) % 4)


def write_gltf(scene: GltfScene, path) -> Path:
    """Write `scene` as a single `.glb`: one buffer, one bufferView and
    one accessor per array, one mesh per node that owns primitives, a
    material per name, `asset.generator` from the scene, the extension
    lists only when non-empty. `read_gltf` reads it back with the same
    arrays byte for byte."""
    if not isinstance(scene, GltfScene):
        raise DccContractError(
            f"write_gltf takes a GltfScene, not {type(scene).__name__}")
    chunks: list[bytes] = []
    views: list[dict] = []
    accessors: list[dict] = []
    offset = 0

    def push(array: np.ndarray, target: int, component: int, kind: str,
             extrema: bool) -> int:
        nonlocal offset
        data = _pad(np.ascontiguousarray(array).tobytes(), b"\x00")
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data),
                      "target": target})
        offset += len(data)
        chunks.append(data)
        row = {"bufferView": len(views) - 1, "componentType": component,
               "count": int(len(array)), "type": kind}
        if extrema and len(array):
            row["min"] = [float(v) for v in array.min(axis=0)]
            row["max"] = [float(v) for v in array.max(axis=0)]
        accessors.append(row)
        return len(accessors) - 1

    material_index = {name: i for i, name in enumerate(scene.material_names)}
    by_node: dict[str, list[GltfPrimitive]] = {}
    for primitive in scene.primitives:
        by_node.setdefault(primitive.node, []).append(primitive)
    meshes: list[dict] = []
    nodes: list[dict] = []
    for name in scene.node_names:
        node = {"name": name}
        if name in by_node:
            rows = []
            for primitive in by_node[name]:
                attributes = {"POSITION": push(primitive.positions, ARRAY_BUFFER,
                                               FLOAT, "VEC3", True)}
                if primitive.normals is not None:
                    attributes["NORMAL"] = push(primitive.normals, ARRAY_BUFFER,
                                                FLOAT, "VEC3", False)
                if primitive.texcoords is not None:
                    attributes["TEXCOORD_0"] = push(primitive.texcoords, ARRAY_BUFFER,
                                                    FLOAT, "VEC2", False)
                # 16-bit unless the primitive needs 32 (gltfpack's own
                # practice; the reader accepts 8-bit indices from others)
                count = len(primitive.positions)
                if count <= 0xFFFF:
                    component, dtype = UNSIGNED_SHORT, np.uint16
                else:
                    component, dtype = UNSIGNED_INT, np.uint32
                flat = primitive.triangles.reshape(-1).astype(dtype).reshape(-1, 1)
                indices = push(flat, ELEMENT_ARRAY_BUFFER, component, "SCALAR", False)
                rows.append({"attributes": attributes, "indices": indices,
                             "material": material_index[primitive.material],
                             "mode": TRIANGLES})
            meshes.append({"name": name, "primitives": rows})
            node["mesh"] = len(meshes) - 1
        nodes.append(node)

    document: dict = {
        "asset": {"version": "2.0", "generator": scene.generator},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "materials": [{"name": name} for name in scene.material_names],
        "meshes": meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": offset}],
    }
    if scene.extensions_used:
        document["extensionsUsed"] = list(scene.extensions_used)
    if scene.extensions_required:
        document["extensionsRequired"] = list(scene.extensions_required)
    text = _pad(json.dumps(document, separators=(",", ":")).encode("utf-8"), b" ")
    binary = b"".join(chunks)
    body = (struct.pack("<II", len(text), CHUNK_JSON) + text
            + struct.pack("<II", len(binary), CHUNK_BIN) + binary)
    target = Path(path)
    target.write_bytes(struct.pack("<III", GLB_MAGIC, GLB_VERSION,
                                   HEADER_BYTES + len(body)) + body)
    return target
