"""The scene-inventory checks: every loss the simplifier must not cause,
fixtured one at a time on a synthetic rigged glTF.

A clean comparison is empty. Each adversarial mutation is caught by the
wall named for it and by nothing surprising. None of this measures how
the surface looks; it measures what the output still carries.
"""
from __future__ import annotations

import importlib.util
import base64
import copy
import json
from pathlib import Path

import pytest

from factory.dcc import gltf, gltfcheck
from factory.dcc.model import DccContractError

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "dcc" / "meshoptimizer"


@pytest.fixture(scope="module")
def rigged():
    spec = importlib.util.spec_from_file_location("make_rigged_fixture",
                                                  FIXTURES / "make_rigged_fixture.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def base_inventory(rigged):
    return gltfcheck.inventory(rigged.OUTPUT)


def test_the_rigged_fixture_regenerates_byte_identically(rigged, tmp_path: Path):
    document, binary = rigged.build()
    assert rigged.encode_glb(document, binary) == rigged.OUTPUT.read_bytes()


def test_the_inventory_sees_everything_the_fixture_carries(base_inventory):
    inv = base_inventory
    assert set(inv["nodes"]) == {"arm_root", "hand_owner", "j_tip", "j_root"}
    assert inv["nodes"]["hand_owner"]["parent"] == "arm_root"
    assert inv["nodes"]["hand_owner"]["world_matrix"][3] == pytest.approx(0.5)     # x translation
    assert inv["materials"] == ["cuff_mat", "skin_mat"]
    rows = inv["primitives_by_node"]["hand_owner"]
    assert [r["material"] for r in rows] == ["skin_mat", "cuff_mat"]
    assert rows[0]["families"] == {
        "COLOR": ["COLOR_0"], "JOINTS": ["JOINTS_0"], "NORMAL": ["NORMAL"],
        "POSITION": ["POSITION"], "TANGENT": ["TANGENT"],
        "TEXCOORD": ["TEXCOORD_0", "TEXCOORD_1"], "WEIGHTS": ["WEIGHTS_0"]}
    assert [t["name"] for t in rows[0]["targets"]] == ["bulge", "twist"]
    assert rows[0]["targets"][0]["delta"]["POSITION"]["max_abs"] == pytest.approx(0.2, abs=1e-6)
    assert inv["skins"][0]["joints"] == ["j_root", "j_tip"]
    assert inv["skins"][0]["skeleton"] == "j_root"
    assert len(inv["skins"][0]["inverse_bind_matrices"]) == 2
    assert inv["animations"][0]["channels"] == [
        {"node": "j_tip", "path": "rotation", "interpolation": "LINEAR", "keyframes": 3}]
    assert inv["asset"]["copyright"].startswith("synthetic")
    assert inv["asset"]["extras_keys"] == ["af_fixture", "seed"]
    assert rows[0]["attribute_checks"]["normals_mean_unit_error"] == pytest.approx(0.0)
    assert rows[0]["attribute_checks"]["weight_rows_not_normalised_fraction"] == 0.0


def test_a_scene_compared_with_itself_breaks_no_wall(base_inventory):
    assert gltfcheck.compare(base_inventory, base_inventory) == []
    assert gltfcheck.compare(base_inventory, base_inventory, extras_expected_kept=True) == []


def test_the_inventory_digest_is_stable_and_content_bound(rigged, base_inventory, tmp_path):
    again = gltfcheck.inventory(rigged.OUTPUT)
    assert gltfcheck.inventory_digest(again) == gltfcheck.inventory_digest(base_inventory)
    document, binary = rigged.mutate("move-node", *rigged.build())
    moved = tmp_path / "moved.glb"
    moved.write_bytes(rigged.encode_glb(document, binary))
    assert gltfcheck.inventory_digest(gltfcheck.inventory(moved)) != \
        gltfcheck.inventory_digest(base_inventory)


EXPECTED_WALLS = {
    "drop-tangents": {"[attribute-lost]"},
    "drop-uv-set-1": {"[uv-set-lost]"},
    "drop-colours": {"[colour-lost]"},
    "drop-weights": {"[weights-lost]"},
    "denormalise-weights": {"[weights-invalid]"},
    "bad-normals": {"[normals-invalid]"},
    "bad-tangent-w": {"[tangents-invalid]"},
    "move-node": {"[transform-changed]"},
    "reparent-node": {"[hierarchy-changed]", "[transform-changed]"},
    "rename-node": {"[hierarchy-changed]", "[owner-merged]"},
    "swap-material": {"[material-assignment-changed]"},
    "merge-owners": {"[owner-merged]"},
    "drop-morph-target": {"[morph-inventory-changed]"},
    "collapse-morph-deltas": {"[morph-deltas-collapsed]"},
    "drop-animation": {"[animation-lost]"},
    "change-ibm": {"[skin-changed]"},
    "drop-skin": {"[skin-changed]"},
    "drop-copyright": {"[metadata-lost]"},
    "require-extension": {"[extensions-present]"},
}


@pytest.mark.parametrize("mutation", sorted(EXPECTED_WALLS))
def test_each_loss_is_caught_by_its_own_wall_and_no_other(rigged, base_inventory, tmp_path,
                                                          mutation):
    document, binary = rigged.mutate(mutation, *rigged.build())
    target = tmp_path / f"{mutation}.glb"
    target.write_bytes(rigged.encode_glb(document, binary))
    walls = gltfcheck.compare(base_inventory, gltfcheck.inventory(target))
    assert {w.split("]")[0] + "]" for w in walls} == EXPECTED_WALLS[mutation], walls


def test_dropped_extras_are_a_wall_only_when_the_run_promised_to_keep_them(
        rigged, base_inventory, tmp_path):
    """gltfpack drops extras unless -ke; this adapter does not pass -ke,
    so their loss is documented, not refused -- and refused the moment a
    run claims it kept them."""
    document, binary = rigged.mutate("drop-extras", *rigged.build())
    target = tmp_path / "extras.glb"
    target.write_bytes(rigged.encode_glb(document, binary))
    after = gltfcheck.inventory(target)
    assert gltfcheck.compare(base_inventory, after) == []
    kept = gltfcheck.compare(base_inventory, after, extras_expected_kept=True)
    assert {w.split("]")[0] + "]" for w in kept} == {"[metadata-lost]"}
    notes = gltfcheck.expected_losses(base_inventory)
    assert notes and "-ke" in notes[0]
    assert gltfcheck.expected_losses(base_inventory, extras_expected_kept=True) == []


def test_every_mutation_name_is_fixtured(rigged):
    assert set(rigged.MUTATIONS) == set(EXPECTED_WALLS) | {"drop-extras"}


def test_the_triangle_reader_and_the_inventory_agree_on_the_fixture(rigged, base_inventory):
    scene = gltf.read_gltf(rigged.OUTPUT)
    assert scene.triangle_count == 64
    assert set(scene.node_names) == set(base_inventory["nodes"])
    assert {p.material for p in scene.primitives} == set(base_inventory["materials"])


def test_read_accessor_denormalises_integer_data(rigged, tmp_path):
    document, binary = rigged.build()
    import numpy as np
    # rewrite COLOR_0 as normalized UNSIGNED_BYTE and prove it reads back in [0, 1]
    prim = document["meshes"][0]["primitives"][0]
    colours = gltfcheck.read_accessor(document, [binary], prim["attributes"]["COLOR_0"], "c")
    bytes_ = (np.clip(colours, 0, 1) * 255).round().astype(np.uint8).tobytes()
    document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(bytes_)})
    document["accessors"].append({"bufferView": len(document["bufferViews"]) - 1,
                                  "componentType": 5121, "count": len(colours), "type": "VEC4",
                                  "normalized": True})
    document["buffers"][0]["byteLength"] = len(binary) + len(bytes_)
    back = gltfcheck.read_accessor(document, [binary + bytes_], len(document["accessors"]) - 1, "c")
    assert back.shape == colours.shape
    assert np.max(np.abs(back - np.clip(colours, 0, 1))) < 1 / 255 + 1e-6


def test_a_cyclic_hierarchy_and_duplicate_names_are_refused(rigged, tmp_path):
    document, binary = rigged.build()
    document["nodes"][1]["children"] = [0]
    target = tmp_path / "cycle.glb"
    target.write_bytes(rigged.encode_glb(document, binary))
    with pytest.raises(DccContractError):
        gltfcheck.inventory(target)
    document, binary = rigged.build()
    document["nodes"][2]["name"] = "arm_root"
    target = tmp_path / "dup.glb"
    target.write_bytes(rigged.encode_glb(document, binary))
    with pytest.raises(DccContractError, match="two nodes are named"):
        gltfcheck.inventory(target)


def test_the_module_starts_nothing_and_touches_no_blender():
    import inspect

    source = inspect.getsource(gltfcheck)
    for forbidden in ("subprocess", "Popen", "os.system", "WriterLease", "BlendWriter",
                      "import bpy", "from bpy"):
        assert forbidden not in source, forbidden


def _write_inventory(rigged, tmp_path, name, document, binary):
    path = tmp_path / name
    path.write_bytes(rigged.encode_glb(document, binary))
    return gltfcheck.inventory(path)


@pytest.mark.parametrize("loss", [None, "drop-tangents", "drop-uv-set-1"])
def test_unnamed_primitive_owner_never_silently_passes(rigged, tmp_path, loss):
    document, binary = rigged.build()
    document["nodes"][1].pop("name")
    before = _write_inventory(rigged, tmp_path, "before.glb", document, binary)
    if loss:
        document, binary = rigged.mutate(loss, document, binary)
    after = _write_inventory(rigged, tmp_path, "after.glb", document, binary)
    walls = gltfcheck.compare(before, after)
    assert any("[correspondence-unverified]" in w and "unnamed" in w for w in walls), walls


def test_added_unnamed_output_owner_never_silently_passes(rigged, tmp_path):
    document, binary = rigged.build()
    before = _write_inventory(rigged, tmp_path, "before.glb", document, binary)
    document["nodes"].append({"mesh": 0})
    document["scenes"][0]["nodes"].append(len(document["nodes"]) - 1)
    after = _write_inventory(rigged, tmp_path, "after.glb", document, binary)
    walls = gltfcheck.compare(before, after)
    assert any("[correspondence-unverified] output" in w for w in walls), walls


def _textured_scene(rigged, *, data_uri=False):
    document, binary = rigged.build()
    # Valid 1x1 PNG. The test inventories encoded bytes, not decoded pixels.
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aFOcAAAAASUVORK5CYII=")
    if data_uri:
        document["images"] = [{"uri": "data:image/png;base64," + base64.b64encode(png).decode()}]
    else:
        document["bufferViews"].append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(png)})
        document["images"] = [{"bufferView": len(document["bufferViews"]) - 1, "mimeType": "image/png"}]
        binary += png
        document["buffers"][0]["byteLength"] = len(binary)
    document["textures"] = [{"source": 0}]
    document["materials"][0]["normalTexture"] = {"index": 0, "texCoord": 0}
    document["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0}
    return document, binary


@pytest.mark.parametrize("data_uri", [False, True])
def test_identical_named_textured_scene_passes_with_measured_image_identity(rigged, tmp_path, data_uri):
    document, binary = _textured_scene(rigged, data_uri=data_uri)
    before = _write_inventory(rigged, tmp_path, "before.glb", document, binary)
    after = _write_inventory(rigged, tmp_path, "after.glb", document, binary)
    assert before["texture_inventory"]["images"][0]["sha256"]
    assert gltfcheck.compare(before, after) == []
    assert "base64," not in json.dumps(before)


@pytest.mark.parametrize("unnamed", [False, True])
def test_removed_normal_texture_is_reported_even_when_image_and_material_counts_match(rigged, tmp_path, unnamed):
    document, binary = _textured_scene(rigged)
    if unnamed:
        document["nodes"][1].pop("name")
        document["materials"][0].pop("name")
    before = _write_inventory(rigged, tmp_path, "before.glb", document, binary)
    document["materials"][0].pop("normalTexture")
    after = _write_inventory(rigged, tmp_path, "after.glb", document, binary)
    assert before["counts"] == after["counts"]
    assert any("[texture-role-lost]" in w and "normalTexture" in w
               for w in gltfcheck.compare(before, after))


def test_replaced_embedded_image_bytes_change_digest_and_break_preservation(rigged, tmp_path):
    document, binary = _textured_scene(rigged)
    before = _write_inventory(rigged, tmp_path, "before.glb", document, binary)
    # Same JSON, names, counts, lengths and bindings; only image bytes differ.
    changed = binary[:-1] + bytes([binary[-1] ^ 1])
    after = _write_inventory(rigged, tmp_path, "after.glb", document, changed)
    assert gltfcheck.inventory_digest(before) != gltfcheck.inventory_digest(after)
    assert any("[texture-image-changed]" in w for w in gltfcheck.compare(before, after))


def test_normal_map_uv_binding_change_is_reported(rigged, tmp_path):
    document, binary = _textured_scene(rigged)
    before = _write_inventory(rigged, tmp_path, "before.glb", document, binary)
    document["materials"][0]["normalTexture"]["texCoord"] = 1
    after = _write_inventory(rigged, tmp_path, "after.glb", document, binary)
    assert any("[texture-binding-changed]" in w for w in gltfcheck.compare(before, after))


def test_image_and_texture_reindexing_preserves_content_based_bindings(rigged, tmp_path):
    document, binary = _textured_scene(rigged, data_uri=True)
    other = copy.deepcopy(document["images"][0])
    prefix, encoded = other["uri"].split(",", 1)
    other["uri"] = prefix + "," + base64.b64encode(base64.b64decode(encoded) + b"\0").decode()
    document["images"].append(other)
    document["textures"].append({"source": 1})
    document["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"]["index"] = 1
    before = _write_inventory(rigged, tmp_path, "before.glb", document, binary)
    document["images"].reverse()
    document["textures"].reverse()
    for texture in document["textures"]:
        texture["source"] = 1 - texture["source"]
    document["materials"][0]["normalTexture"]["index"] = 1
    document["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"]["index"] = 0
    after = _write_inventory(rigged, tmp_path, "after.glb", document, binary)
    assert gltfcheck.compare(before, after) == []


@pytest.mark.parametrize("uri", ["https://invalid.example/never-fetch.png", "never-read.png"])
def test_external_image_is_unverified_without_fetching_it(rigged, tmp_path, monkeypatch, uri):
    document, binary = _textured_scene(rigged)
    document["images"] = [{"uri": uri}]
    reads = []
    original_read = Path.read_bytes

    def read_container_only(path):
        reads.append(path)
        assert path == tmp_path / "external.glb", "must not read external images"
        return original_read(path)

    monkeypatch.setattr(Path, "read_bytes", read_container_only)
    inv = _write_inventory(rigged, tmp_path, "external.glb", document, binary)
    assert reads == [tmp_path / "external.glb"]
    assert any("[texture-inventory-unverified]" in w for w in gltfcheck.compare(inv, inv))


def test_supported_local_buffer_images_bind_loaded_bytes_not_only_container(rigged, tmp_path):
    document, binary = _textured_scene(rigged)
    document["buffers"][0]["uri"] = "scene.bin"
    container = tmp_path / "scene.gltf"
    buffer = tmp_path / "scene.bin"
    container.write_text(json.dumps(document), encoding="utf-8")
    buffer.write_bytes(binary)
    before = gltfcheck.inventory(container)
    assert gltfcheck.compare(before, gltfcheck.inventory(container)) == []
    container_bytes = container.read_bytes()
    buffer.write_bytes(binary[:-1] + bytes([binary[-1] ^ 1]))
    after = gltfcheck.inventory(container)
    assert container.read_bytes() == container_bytes
    assert gltfcheck.inventory_digest(before) != gltfcheck.inventory_digest(after)
    assert any("[texture-image-changed]" in w for w in gltfcheck.compare(before, after))


def test_missing_texture_inventory_cannot_certify_a_legacy_textured_record(rigged, tmp_path):
    document, binary = _textured_scene(rigged)
    inv = _write_inventory(rigged, tmp_path, "before.glb", document, binary)
    old = dict(inv)
    old.pop("texture_inventory", None)
    assert any("[texture-inventory-unverified]" in w for w in gltfcheck.compare(old, inv))


@pytest.mark.parametrize("bad_index", [-1, 99, True])
def test_invalid_texture_binding_index_is_refused(rigged, tmp_path, bad_index):
    document, binary = _textured_scene(rigged)
    document["materials"][0]["normalTexture"]["index"] = bad_index
    with pytest.raises(DccContractError, match="texture"):
        _write_inventory(rigged, tmp_path, "invalid.glb", document, binary)


def test_primitive_consolidation_without_textures_is_not_a_texture_failure(base_inventory):
    after = copy.deepcopy(base_inventory)
    after["primitives_by_node"]["hand_owner"].pop()
    # Existing material/morph checks still report their own findings. The
    # added texture check must not report changes to textures that never existed.
    assert not any("[texture-binding-changed]" in w
                   for w in gltfcheck.compare(base_inventory, after))
