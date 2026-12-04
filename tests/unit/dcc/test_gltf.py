"""`factory.dcc.gltf`: the minimal glTF 2.0 reader the meshoptimizer
adapter judges gltfpack's output with, and the small `.glb` writer the
tests and the fake tool use.

gltfpack writes glTF ONLY (no OBJ output), so the factory needs to read
what it wrote. The reader handles `.glb` (12-byte header, JSON chunk,
BIN chunk) and `.gltf` with an external or data-URI buffer; FLOAT VEC3
POSITION (NORMAL / TEXCOORD_0 when present), UNSIGNED_BYTE / SHORT /
INT indices, byteStride, byteOffset, `mode` 4 only. It REFUSES
everything else: any `extensionsRequired`, KHR_mesh_quantization or
EXT_meshopt_compression anywhere (the plan runs with `-noq`, so their
presence means the plan was not honoured), sparse accessors, other
primitive modes, non-FLOAT positions.

The negative fixtures are the point: a reader that tolerates what it
does not understand would pass a quantized or compressed file to the
protection checks as if its positions were the tool's.
"""
from __future__ import annotations

import base64
import dataclasses
import inspect
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import gltf
from factory.dcc.model import DccContractError

FIXTURES_DIR = (Path(__file__).resolve().parents[2] / "fixtures" / "dcc"
                / "meshoptimizer")
FIXTURES = json.loads((FIXTURES_DIR / "fixtures.json").read_text(
    encoding="utf-8"))["fixtures"]


# ------------------------------------------------------------ helpers
# An OBJ parse INDEPENDENT of the adapter's reader: v / g / usemtl / f,
# one primitive per (group, material) run, float32 positions.


def _scene_from_obj(path: Path, generator: str = "gltfpack 1.2") -> gltf.GltfScene:
    vertices: list[tuple[float, float, float]] = []
    runs: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    nodes: list[str] = []
    materials: list[str] = []
    group = material = None
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append(tuple(float(t) for t in parts[1:4]))
        elif parts[0] == "g":
            group = parts[1]
            if group not in nodes:
                nodes.append(group)
        elif parts[0] == "usemtl":
            material = parts[1]
            if material not in materials:
                materials.append(material)
        elif parts[0] == "f":
            idx = [int(t.split("/")[0]) - 1 for t in parts[1:]]
            for i in range(1, len(idx) - 1):
                runs.setdefault((group, material), []).append(
                    (idx[0], idx[i], idx[i + 1]))
    all_positions = np.asarray(vertices, dtype=np.float32)
    primitives = []
    for (node, mat), faces in runs.items():
        tri = np.asarray(faces, dtype=np.int64)
        used = np.unique(tri)
        remap = np.full(len(vertices), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        primitives.append(gltf.GltfPrimitive(
            node=node, material=mat, positions=all_positions[used],
            triangles=remap[tri].astype(np.uint32)))
    return gltf.GltfScene(primitives=tuple(primitives), node_names=tuple(nodes),
                          material_names=tuple(materials), generator=generator)


def _tetra(node: str = "thing", material: str = "mat") -> gltf.GltfScene:
    positions = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
                           dtype=np.float32)
    triangles = np.asarray([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
                           dtype=np.uint32)
    primitive = gltf.GltfPrimitive(node=node, material=material,
                                   positions=positions, triangles=triangles)
    return gltf.GltfScene(primitives=(primitive,), node_names=(node,),
                          material_names=(material,), generator="test")


def _split_glb(data: bytes) -> tuple[dict, bytes]:
    magic, version, length = struct.unpack_from("<III", data, 0)
    assert magic == gltf.GLB_MAGIC and version == 2 and length == len(data)
    json_length, json_type = struct.unpack_from("<II", data, 12)
    assert json_type == gltf.CHUNK_JSON
    document = json.loads(data[20:20 + json_length].decode("utf-8"))
    offset = 20 + json_length
    bin_length, bin_type = struct.unpack_from("<II", data, offset)
    assert bin_type == gltf.CHUNK_BIN
    return document, data[offset + 8: offset + 8 + bin_length]


def _write_glb(document: dict, binary: bytes, path: Path) -> Path:
    """A hand-rolled GLB from a JSON document and a BIN chunk, so the
    reader is proven on files the writer did not make."""
    text = json.dumps(document, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 4)
    binary = binary + b"\x00" * (-len(binary) % 4)
    body = (struct.pack("<II", len(text), gltf.CHUNK_JSON) + text
            + struct.pack("<II", len(binary), gltf.CHUNK_BIN) + binary)
    path.write_bytes(struct.pack("<III", gltf.GLB_MAGIC, 2, 12 + len(body)) + body)
    return path


def _minimal_document(index_component_type: int = gltf.UNSIGNED_SHORT,
                      **over) -> tuple[dict, bytes]:
    """One triangle, one node, one material, positions then indices."""
    positions = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    dtype = {gltf.UNSIGNED_BYTE: np.uint8, gltf.UNSIGNED_SHORT: np.uint16,
             gltf.UNSIGNED_INT: np.uint32}[index_component_type]
    indices = np.asarray([0, 1, 2], dtype=dtype)
    pos_bytes = positions.tobytes()
    idx_bytes = indices.tobytes()
    idx_bytes += b"\x00" * (-len(idx_bytes) % 4)
    document = {
        "asset": {"version": "2.0", "generator": "hand"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "one", "mesh": 0}],
        "materials": [{"name": "m"}],
        "meshes": [{"name": "one", "primitives": [
            {"attributes": {"POSITION": 0}, "indices": 1, "material": 0,
             "mode": 4}]}],
        "buffers": [{"byteLength": len(pos_bytes) + len(idx_bytes)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes),
             "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes),
             "byteLength": len(idx_bytes), "target": 34963}],
        "accessors": [
            {"bufferView": 0, "componentType": gltf.FLOAT, "count": 3,
             "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": index_component_type,
             "count": 3, "type": "SCALAR"}],
    }
    document.update(over)
    return document, pos_bytes + idx_bytes


# ========================================================== vocabulary

def test_the_constants_are_the_gltf_2_0_values():
    assert gltf.GLB_MAGIC == 0x46546C67           # 'glTF'
    assert gltf.CHUNK_JSON == 0x4E4F534A           # 'JSON'
    assert gltf.CHUNK_BIN == 0x004E4942            # 'BIN\0'
    assert gltf.FLOAT == 5126
    assert (gltf.UNSIGNED_BYTE, gltf.UNSIGNED_SHORT, gltf.UNSIGNED_INT) == (
        5121, 5123, 5125)
    assert gltf.TRIANGLES == 4
    assert {"KHR_mesh_quantization", "EXT_meshopt_compression",
            "KHR_draco_mesh_compression"} <= set(gltf.REFUSED_EXTENSIONS)
    assert issubclass(gltf.GltfRefused, DccContractError)
    assert issubclass(gltf.GltfExtensionsRefused, gltf.GltfRefused)


# =========================================================== round trip

@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_write_then_read_round_trips_every_fixture_byte_for_byte(fixture, tmp_path: Path):
    scene = _scene_from_obj(FIXTURES_DIR / FIXTURES[fixture]["file"])
    written = gltf.write_gltf(scene, tmp_path / "out.glb")
    assert written == tmp_path / "out.glb"
    back = gltf.read_gltf(written)
    assert back.node_names == scene.node_names
    assert back.material_names == scene.material_names
    assert back.generator == "gltfpack 1.2"
    assert back.extensions_used == () and back.extensions_required == ()
    assert len(back.primitives) == len(scene.primitives)
    for got, want in zip(back.primitives, scene.primitives):
        assert (got.node, got.material) == (want.node, want.material)
        assert got.positions.dtype == np.float32
        assert got.triangles.dtype == np.uint32
        assert got.positions.tobytes() == want.positions.tobytes()
        assert got.triangles.tobytes() == want.triangles.tobytes()
        assert got.normals is None and got.texcoords is None
    assert back.triangle_count == scene.triangle_count == FIXTURES[fixture]["triangles"]
    assert back.vertex_count == scene.vertex_count
    # a second write of what was read is the same bytes
    again = gltf.write_gltf(back, tmp_path / "again.glb")
    assert again.read_bytes() == written.read_bytes()


def test_the_glb_layout_is_header_json_chunk_bin_chunk(tmp_path: Path):
    scene = _tetra()
    data = gltf.write_gltf(scene, tmp_path / "t.glb").read_bytes()
    document, binary = _split_glb(data)
    assert len(data) % 4 == 0
    assert document["asset"]["version"] == "2.0"
    assert document["asset"]["generator"] == "test"
    assert document["nodes"] == [{"name": "thing", "mesh": 0}]
    assert document["materials"] == [{"name": "mat"}]
    assert document["meshes"][0]["primitives"][0]["mode"] == 4
    assert "extensionsUsed" not in document and "extensionsRequired" not in document
    accessor = document["accessors"][document["meshes"][0]["primitives"][0]
                                     ["attributes"]["POSITION"]]
    assert accessor["componentType"] == gltf.FLOAT and accessor["type"] == "VEC3"
    assert accessor["min"] == [0.0, 0.0, 0.0] and accessor["max"] == [1.0, 1.0, 1.0]
    assert document["buffers"] == [{"byteLength": len(binary)}]


def test_normals_and_texcoords_round_trip_when_present(tmp_path: Path):
    base = _tetra().primitives[0]
    normals = np.asarray([[0, 0, 1], [1, 0, 0], [0, 1, 0], [0.6, 0.8, 0]],
                         dtype=np.float32)
    texcoords = np.asarray([[0, 0], [1, 0], [0, 1], [0.5, 0.5]], dtype=np.float32)
    primitive = dataclasses.replace(base, normals=normals, texcoords=texcoords)
    scene = gltf.GltfScene(primitives=(primitive,), node_names=("thing",),
                           material_names=("mat",))
    back = gltf.read_gltf(gltf.write_gltf(scene, tmp_path / "nt.glb"))
    assert back.primitives[0].normals.tobytes() == normals.tobytes()
    assert back.primitives[0].texcoords.tobytes() == texcoords.tobytes()


def test_a_scene_with_nodes_and_no_primitives_round_trips_as_empty(tmp_path: Path):
    scene = gltf.GltfScene(primitives=(), node_names=("empty",),
                           material_names=("m",), generator="test")
    assert scene.triangle_count == 0 and scene.vertex_count == 0
    back = gltf.read_gltf(gltf.write_gltf(scene, tmp_path / "e.glb"))
    assert back.primitives == () and back.node_names == ("empty",)
    assert back.triangle_count == 0


def test_two_materials_in_one_node_are_two_primitives_of_one_mesh(tmp_path: Path):
    scene = _scene_from_obj(FIXTURES_DIR / "seamed_body.obj")
    assert len(scene.primitives) == 2 and scene.node_names == ("body",)
    data = gltf.write_gltf(scene, tmp_path / "s.glb").read_bytes()
    document, _binary = _split_glb(data)
    assert len(document["nodes"]) == 1 and len(document["meshes"]) == 1
    assert len(document["meshes"][0]["primitives"]) == 2
    back = gltf.read_gltf(tmp_path / "s.glb")
    assert [(p.node, p.material) for p in back.primitives] == [
        ("body", "skin"), ("body", "cloth")]
    assert back.mesh_count == 1


@pytest.mark.parametrize("component_type, dtype", [
    (gltf.UNSIGNED_BYTE, np.uint8), (gltf.UNSIGNED_SHORT, np.uint16),
    (gltf.UNSIGNED_INT, np.uint32)])
def test_every_index_component_type_is_read(component_type, dtype, tmp_path: Path):
    document, binary = _minimal_document(component_type)
    scene = gltf.read_gltf(_write_glb(document, binary, tmp_path / "i.glb"))
    assert scene.primitives[0].triangles.tolist() == [[0, 1, 2]]
    assert scene.primitives[0].triangles.dtype == np.uint32


def test_the_writer_uses_16_bit_indices_unless_the_primitive_needs_32(tmp_path: Path):
    small = _tetra()
    document, _b = _split_glb(gltf.write_gltf(small, tmp_path / "s.glb").read_bytes())
    indices = document["meshes"][0]["primitives"][0]["indices"]
    assert document["accessors"][indices]["componentType"] == gltf.UNSIGNED_SHORT
    big = _scene_from_obj(FIXTURES_DIR / "folded_cuff.obj")   # 1,271 vertices
    document, _b = _split_glb(gltf.write_gltf(big, tmp_path / "b.glb").read_bytes())
    indices = document["meshes"][0]["primitives"][0]["indices"]
    assert document["accessors"][indices]["componentType"] == gltf.UNSIGNED_SHORT
    positions = np.zeros((70000, 3), dtype=np.float32)
    triangles = np.asarray([[0, 1, 69999]], dtype=np.uint32)
    huge = gltf.GltfScene(primitives=(gltf.GltfPrimitive(
        node="n", material="m", positions=positions, triangles=triangles),),
        node_names=("n",), material_names=("m",))
    document, _b = _split_glb(gltf.write_gltf(huge, tmp_path / "h.glb").read_bytes())
    indices = document["meshes"][0]["primitives"][0]["indices"]
    assert document["accessors"][indices]["componentType"] == gltf.UNSIGNED_INT


# ================================================= .gltf with a buffer

def _as_gltf(glb_path: Path, gltf_path: Path, *, data_uri: bool) -> Path:
    document, binary = _split_glb(glb_path.read_bytes())
    if data_uri:
        document["buffers"][0]["uri"] = (
            "data:application/octet-stream;base64,"
            + base64.b64encode(binary).decode("ascii"))
    else:
        (gltf_path.parent / "scene.bin").write_bytes(binary)
        document["buffers"][0]["uri"] = "scene.bin"
    gltf_path.write_text(json.dumps(document), encoding="utf-8")
    return gltf_path


@pytest.mark.parametrize("data_uri", [False, True])
def test_a_gltf_with_an_external_or_data_uri_buffer_reads_the_same(data_uri, tmp_path: Path):
    scene = _scene_from_obj(FIXTURES_DIR / "two_owners.obj")
    glb = gltf.write_gltf(scene, tmp_path / "t.glb")
    text = _as_gltf(glb, tmp_path / "t.gltf", data_uri=data_uri)
    back = gltf.read_gltf(text)
    assert back.node_names == ("left", "right")
    for got, want in zip(back.primitives, scene.primitives):
        assert got.positions.tobytes() == want.positions.tobytes()
        assert got.triangles.tobytes() == want.triangles.tobytes()


def test_an_external_buffer_outside_the_gltf_directory_is_refused(tmp_path: Path):
    scene = _tetra()
    glb = gltf.write_gltf(scene, tmp_path / "t.glb")
    document, binary = _split_glb(glb.read_bytes())
    (tmp_path / "scene.bin").write_bytes(binary)
    sub = tmp_path / "sub"
    sub.mkdir()
    for uri in ("../scene.bin", str((tmp_path / "scene.bin").resolve()),
                "file:///" + (tmp_path / "scene.bin").resolve().as_posix(),
                "https://example.invalid/scene.bin"):
        document["buffers"][0]["uri"] = uri
        (sub / "t.gltf").write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(gltf.GltfRefused) as caught:
            gltf.read_gltf(sub / "t.gltf")
        assert "uri" in str(caught.value).lower()


# =========================================================== layouts

def test_byte_stride_interleaved_positions_and_normals_are_read(tmp_path: Path):
    positions = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    normals = np.asarray([[0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=np.float32)
    interleaved = np.hstack([positions, normals]).astype(np.float32)   # stride 24
    indices = np.asarray([0, 1, 2], dtype=np.uint16).tobytes() + b"\x00\x00"
    binary = interleaved.tobytes() + indices
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "n", "mesh": 0}], "materials": [{"name": "m"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1},
                                    "indices": 2, "material": 0}]}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(interleaved.tobytes()),
             "byteStride": 24},
            {"buffer": 0, "byteOffset": len(interleaved.tobytes()), "byteLength": 8}],
        "accessors": [
            {"bufferView": 0, "byteOffset": 0, "componentType": gltf.FLOAT,
             "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 0, "byteOffset": 12, "componentType": gltf.FLOAT,
             "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": gltf.UNSIGNED_SHORT, "count": 3,
             "type": "SCALAR"}],
    }
    scene = gltf.read_gltf(_write_glb(document, binary, tmp_path / "s.glb"))
    primitive = scene.primitives[0]
    assert primitive.positions.tobytes() == positions.tobytes()
    assert primitive.normals.tobytes() == normals.tobytes()
    # the omitted `mode` defaults to 4 (triangles) per the specification
    assert primitive.triangles.tolist() == [[0, 1, 2]]


def test_a_non_indexed_triangle_list_is_accepted(tmp_path: Path):
    document, binary = _minimal_document()
    del document["meshes"][0]["primitives"][0]["indices"]
    scene = gltf.read_gltf(_write_glb(document, binary, tmp_path / "n.glb"))
    assert scene.primitives[0].triangles.tolist() == [[0, 1, 2]]


def test_node_transforms_are_applied_to_positions(tmp_path: Path):
    document, binary = _minimal_document()
    document["nodes"][0]["translation"] = [10.0, 0.0, 0.0]
    document["nodes"][0]["scale"] = [2.0, 2.0, 2.0]
    scene = gltf.read_gltf(_write_glb(document, binary, tmp_path / "t.glb"))
    assert scene.primitives[0].positions.tolist() == [
        [10, 0, 0], [12, 0, 0], [10, 2, 0]]
    assert scene.transformed is True
    plain = gltf.read_gltf(_write_glb(*_minimal_document(), tmp_path / "p.glb"))
    assert plain.transformed is False


def test_a_child_node_inherits_its_parent_transform_and_nearest_name(tmp_path: Path):
    document, binary = _minimal_document()
    document["nodes"] = [
        {"name": "parent", "translation": [0.0, 5.0, 0.0], "children": [1]},
        {"mesh": 0, "translation": [1.0, 0.0, 0.0]}]
    document["scenes"] = [{"nodes": [0]}]
    scene = gltf.read_gltf(_write_glb(document, binary, tmp_path / "c.glb"))
    assert scene.primitives[0].node == "parent"
    assert scene.primitives[0].positions.tolist() == [
        [1, 5, 0], [2, 5, 0], [1, 6, 0]]
    assert scene.node_names == ("parent", "")


# ============================================================ refusals

def _refused(document: dict, binary: bytes, tmp_path: Path, name: str = "bad.glb"):
    with pytest.raises(gltf.GltfRefused) as caught:
        gltf.read_gltf(_write_glb(document, binary, tmp_path / name))
    return caught


@pytest.mark.parametrize("mode", [0, 1, 2, 3, 5, 6])
def test_every_primitive_mode_but_triangles_is_refused(mode, tmp_path: Path):
    document, binary = _minimal_document()
    document["meshes"][0]["primitives"][0]["mode"] = mode
    caught = _refused(document, binary, tmp_path)
    assert "mode" in str(caught.value) and str(mode) in str(caught.value)


def test_extensions_required_is_refused_as_an_extension_refusal(tmp_path: Path):
    document, binary = _minimal_document()
    document["extensionsRequired"] = ["KHR_mesh_quantization"]
    document["extensionsUsed"] = ["KHR_mesh_quantization"]
    with pytest.raises(gltf.GltfExtensionsRefused) as caught:
        gltf.read_gltf(_write_glb(document, binary, tmp_path / "q.glb"))
    assert "KHR_mesh_quantization" in str(caught.value)
    assert "-noq" in str(caught.value)


def test_any_extensions_required_entry_is_refused_even_an_unknown_one(tmp_path: Path):
    document, binary = _minimal_document()
    document["extensionsRequired"] = ["VENDOR_something"]
    with pytest.raises(gltf.GltfExtensionsRefused):
        gltf.read_gltf(_write_glb(document, binary, tmp_path / "v.glb"))


def test_a_refused_extension_only_in_extensions_used_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    document["extensionsUsed"] = ["EXT_meshopt_compression"]
    with pytest.raises(gltf.GltfExtensionsRefused) as caught:
        gltf.read_gltf(_write_glb(document, binary, tmp_path / "u.glb"))
    assert "EXT_meshopt_compression" in str(caught.value)


def test_meshopt_compression_on_a_buffer_view_is_refused_even_undeclared(tmp_path: Path):
    """A file that forgot to declare the extension still cannot be read
    as plain data: the bufferView says its bytes are compressed."""
    document, binary = _minimal_document()
    document["bufferViews"][0]["extensions"] = {
        "EXT_meshopt_compression": {"buffer": 0, "byteLength": 1, "mode": "ATTRIBUTES"}}
    with pytest.raises(gltf.GltfExtensionsRefused) as caught:
        gltf.read_gltf(_write_glb(document, binary, tmp_path / "bv.glb"))
    assert "EXT_meshopt_compression" in str(caught.value)


def test_a_primitive_extension_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    document["meshes"][0]["primitives"][0]["extensions"] = {
        "KHR_draco_mesh_compression": {"bufferView": 0, "attributes": {}}}
    with pytest.raises(gltf.GltfExtensionsRefused):
        gltf.read_gltf(_write_glb(document, binary, tmp_path / "d.glb"))


def test_a_sparse_accessor_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    document["accessors"][0]["sparse"] = {"count": 1, "indices": {}, "values": {}}
    caught = _refused(document, binary, tmp_path)
    assert "sparse" in str(caught.value)


def test_non_float_positions_are_refused(tmp_path: Path):
    """Quantized positions (SHORT, normalized or not) are what `-noq`
    turns off; a file carrying them did not run the plan."""
    document, binary = _minimal_document()
    document["accessors"][0]["componentType"] = 5122     # SHORT
    document["accessors"][0]["normalized"] = True
    caught = _refused(document, binary, tmp_path)
    assert "POSITION" in str(caught.value) and "FLOAT" in str(caught.value)


def test_non_vec3_positions_are_refused(tmp_path: Path):
    document, binary = _minimal_document()
    document["accessors"][0]["type"] = "VEC2"
    caught = _refused(document, binary, tmp_path)
    assert "VEC3" in str(caught.value)


@pytest.mark.parametrize("component_type", [5120, 5122, 5126])
def test_signed_or_float_indices_are_refused(component_type, tmp_path: Path):
    document, binary = _minimal_document()
    document["accessors"][1]["componentType"] = component_type
    caught = _refused(document, binary, tmp_path)
    assert "indices" in str(caught.value)


def test_an_index_out_of_range_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    binary = binary[:36] + np.asarray([0, 1, 7], dtype=np.uint16).tobytes() + b"\x00\x00"
    caught = _refused(document, binary, tmp_path)
    assert "7" in str(caught.value) and "3" in str(caught.value)


def test_an_index_count_that_is_not_a_multiple_of_three_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    document["accessors"][1]["count"] = 2
    caught = _refused(document, binary, tmp_path)
    assert "multiple of 3" in str(caught.value)


def test_an_accessor_that_overruns_its_buffer_view_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    document["accessors"][0]["count"] = 4
    caught = _refused(document, binary, tmp_path)
    assert "overrun" in str(caught.value) or "beyond" in str(caught.value)


def test_a_buffer_view_that_overruns_its_buffer_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    document["bufferViews"][1]["byteLength"] = 4096
    caught = _refused(document, binary, tmp_path)
    assert "buffer" in str(caught.value)


def test_a_mesh_no_node_references_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    del document["nodes"][0]["mesh"]
    caught = _refused(document, binary, tmp_path)
    assert "node" in str(caught.value)


def test_a_primitive_without_a_material_is_refused(tmp_path: Path):
    """`-km` keeps named materials; a primitive with none has no material
    identity to compare with the input's `usemtl`."""
    document, binary = _minimal_document()
    del document["meshes"][0]["primitives"][0]["material"]
    caught = _refused(document, binary, tmp_path)
    assert "material" in str(caught.value)


def test_a_material_without_a_name_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    document["materials"] = [{}]
    caught = _refused(document, binary, tmp_path)
    assert "name" in str(caught.value)


@pytest.mark.parametrize("mutate, fragment", [
    (lambda d: d[:4].replace(b"glTF", b"FAKE") + d[4:], "magic"),
    (lambda d: d[:4] + struct.pack("<I", 1) + d[8:], "version"),
    (lambda d: d[:-9], "length"),
    (lambda d: d[:20] + b"{not json" + d[29:], "JSON"),
    (lambda d: b"", "empty"),
])
def test_a_malformed_glb_container_is_refused(mutate, fragment, tmp_path: Path):
    good = gltf.write_gltf(_tetra(), tmp_path / "g.glb").read_bytes()
    bad = tmp_path / "bad.glb"
    bad.write_bytes(mutate(good))
    with pytest.raises(gltf.GltfRefused) as caught:
        gltf.read_gltf(bad)
    assert fragment.lower() in str(caught.value).lower()


def test_a_glb_whose_json_chunk_is_not_first_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    text = json.dumps(document).encode("utf-8")
    text += b" " * (-len(text) % 4)
    body = (struct.pack("<II", len(binary), gltf.CHUNK_BIN) + binary
            + struct.pack("<II", len(text), gltf.CHUNK_JSON) + text)
    path = tmp_path / "swapped.glb"
    path.write_bytes(struct.pack("<III", gltf.GLB_MAGIC, 2, 12 + len(body)) + body)
    with pytest.raises(gltf.GltfRefused):
        gltf.read_gltf(path)


def test_a_gltf_that_is_not_version_2_is_refused(tmp_path: Path):
    document, binary = _minimal_document()
    document["asset"]["version"] = "1.0"
    caught = _refused(document, binary, tmp_path)
    assert "2.0" in str(caught.value)


def test_a_missing_file_and_a_wrong_suffix_are_refused(tmp_path: Path):
    with pytest.raises(gltf.GltfRefused):
        gltf.read_gltf(tmp_path / "absent.glb")
    other = tmp_path / "mesh.obj"
    other.write_text("v 0 0 0\n", encoding="utf-8")
    with pytest.raises(gltf.GltfRefused) as caught:
        gltf.read_gltf(other)
    assert ".glb" in str(caught.value) and ".gltf" in str(caught.value)


def test_the_writer_validates_its_input():
    good = _tetra().primitives[0]
    with pytest.raises(DccContractError):
        gltf.GltfPrimitive(node="n", material="m",
                           positions=good.positions.astype(np.float64),
                           triangles=good.triangles)
    with pytest.raises(DccContractError):
        gltf.GltfPrimitive(node="n", material="m", positions=good.positions,
                           triangles=np.asarray([[0, 1, 9]], dtype=np.uint32))
    with pytest.raises(DccContractError):
        gltf.GltfPrimitive(node="n", material="m", positions=good.positions,
                           triangles=np.asarray([[0, 1, 2, 3]], dtype=np.uint32))
    with pytest.raises(DccContractError):
        gltf.GltfScene(primitives=(good,), node_names=("other",),
                       material_names=("m",))
    with pytest.raises(DccContractError):
        gltf.GltfScene(primitives=(good,), node_names=("thing",),
                       material_names=("other",))
    with pytest.raises(DccContractError):
        gltf.write_gltf("not a scene", "x.glb")  # type: ignore[arg-type]


def test_the_module_never_launches_and_never_touches_blender():
    source = inspect.getsource(gltf)
    for forbidden in ("subprocess", "Popen", "os.system", "import bpy",
                      "from bpy", "shutil.which", "urllib", "requests"):
        assert forbidden not in source, forbidden
    assert not re.search(r"\bbpy\b", source)
    assert "bpy" not in sys.modules
    text = (gltf.__doc__ or "").lower()
    assert "-noq" in text and "refuse" in text
