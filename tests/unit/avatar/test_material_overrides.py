"""`unity.material_overrides` + `unity.texture_import.max_texture_size`, and the skin-lift bake that feeds them.

Opt-in declarations (default off) for a factory-compatible material pass: a baked skin albedo, a packed Standard
metallic/smoothness map, a 4096 importer cap, and the eyes left on the original material. These tests pin the contract
and the arithmetic; what Unity then renders is runtime evidence and nothing here pretends otherwise. No appearance
approval is asserted by any of it.
"""
import copy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

jsonschema = pytest.importorskip("jsonschema")

from tools.af import skin_lift_bake as bake  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
SCHEMA = json.loads((REPO / "schema" / "avatar-build-manifest-0.1.0.schema.json").read_text(encoding="utf-8"))
SKIN = REPO / "manifests" / "lord-z-arm-v4-skin.json"
NORMALMAP = REPO / "manifests" / "lord-z-arm-v4-normalmap.json"
BRIDGE = REPO / "unity" / "bridge"
ALLOWED = {"lord-z-arm-v4-skin"}
IMMUTABLE = {"lord-z-arm-v4", "lord-z-arm-v4-audit", "lord-z-arm-v4-b", "lord-z-arm-v4-c", "lord-z-arm-v4-d",
             "lord-z-arm-v4-fist", "lord-z-arm-v4-gesture", "lord-z-arm-v4-normalmap", "lord-z-replay-r1"}


def _load():
    if not SKIN.exists():
        pytest.skip("skin experiment manifest absent")
    return json.loads(SKIN.read_text(encoding="utf-8"))


def _errors(m):
    return sorted(e.message for e in jsonschema.Draft202012Validator(SCHEMA).iter_errors(m))


# ---- the declaration -----------------------------------------------------------------------------------------------

def test_the_skin_manifest_is_schema_valid_and_opts_in_to_all_three_declarations():
    m = _load()
    assert _errors(m) == []
    ti = m["unity"]["texture_import"]
    assert ti["normal_maps"] is True and ti["max_texture_size"] == 4096
    assert [o["source_material"] for o in m["unity"]["material_overrides"]] == ["LB_Beeruz_Body", "Material_0", "Material_0.001"]


def test_the_eyes_keep_the_original_material_and_every_override_textures_are_listed():
    m = _load()
    listed = {Path(t).name for t in m["source_assets"]["textures"]}
    for o in m["unity"]["material_overrides"]:
        assert set(o["exclude_renderers"]) == {"LeftEyeMesh", "RightEyeMesh"}, "eyes share the skin material; they keep the original"
        for f in (o["main_texture"], o["metallic_smoothness_map"]):
            assert f in listed, f"{f} is not in source_assets.textures, so it would not be imported"
        assert o["main_texture"].endswith("_skinlift.png") and o["metallic_smoothness_map"].endswith("_metalgloss.png")
    assert len({o["name"] for o in m["unity"]["material_overrides"]}) == 3


def test_the_lineage_is_isolated_and_the_mesh_bytes_are_the_current_candidates():
    m, n = _load(), json.loads(NORMALMAP.read_text(encoding="utf-8"))
    assert m["unity"]["project"] == "builds/_work/arm-v4-lanes/unity-audit/project"
    for k in ("scene", "prefab", "import_root"):
        assert "lord-z-arm-v4-skin" in m["unity"][k]
    assert m["source_assets"]["fbx"] == n["source_assets"]["fbx"], "same FBX bytes as the normal-map lineage"
    assert m["rig"] == n["rig"], "rig untouched"
    assert not (m["rig"].get("human_limits") or [])
    assert m["avatar"]["blend_source"] == n["avatar"]["blend_source"]
    assert m["arm_mechanics"]["path"].endswith("arm-process-skin.json")
    rec = REPO / m["arm_mechanics"]["path"]
    if rec.exists():
        assert hashlib.sha256(rec.read_bytes()).hexdigest() == m["arm_mechanics"]["sha256"]


def test_only_the_skin_manifest_declares_overrides_or_a_cap():
    offenders = []
    for p in sorted((REPO / "manifests").glob("*.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        aid = m.get("avatar", {}).get("id")
        u = m.get("unity") or {}
        has = bool(u.get("material_overrides")) or bool((u.get("texture_import") or {}).get("max_texture_size"))
        if has and aid not in ALLOWED:
            offenders.append(aid)
        if aid in IMMUTABLE:
            assert not has, f"{aid} is approved/immutable and must not declare material overrides"
    assert not offenders, offenders


@pytest.mark.parametrize("size", [0, 3000, 16384, "4096", 4096.5])
def test_the_schema_refuses_a_bad_cap(size):
    m = copy.deepcopy(_load())
    m["unity"]["texture_import"]["max_texture_size"] = size
    assert _errors(m), size


def test_the_schema_refuses_unknown_and_incomplete_override_entries():
    m = copy.deepcopy(_load())
    m["unity"]["material_overrides"][0]["shader"] = "Custom/Anything"
    assert any("Additional properties" in e for e in _errors(m)), _errors(m)
    m = copy.deepcopy(_load())
    del m["unity"]["material_overrides"][0]["source_material"]
    assert any("'source_material' is a required property" in e for e in _errors(m)), _errors(m)


def test_the_bridge_reads_exactly_the_keys_the_schema_declares():
    src = (BRIDGE / "Manifest.cs").read_text(encoding="utf-8")
    body = re.search(r"class MMaterialOverride\s*\{(.*?)\n    \}", src, re.S)
    assert body
    props = SCHEMA["properties"]["unity"]["properties"]["material_overrides"]["items"]["properties"]
    assert set(re.findall(r"public [\w\[\]]+ (\w+);", body.group(1))) == set(props)
    assert "public MMaterialOverride[] material_overrides;" in src


# ---- the bridge ------------------------------------------------------------------------------------------------------

def test_the_bridge_change_is_material_only_and_runs_before_the_texture_pass():
    src = (BRIDGE / "MaterialOverrides.cs").read_text(encoding="utf-8")
    for forbidden in ("sharedMesh", "bones", "SetBlendShapeWeight", "rootBone", "Animator"):
        assert forbidden not in src, f"material overrides must not touch {forbidden}"
    assert "return facts.Set(\"declared\", false);" in src, "undeclared -> nothing happens"
    assert "importer.sRGBTexture = false;" in src, "the packed metallic/smoothness map is data, not colour"
    assert "excluded.Contains(renderer.name)" in src and '"kept_original"' in src
    for key in ('"main_texture_sha256"', '"metallic_smoothness_sha256"', '"applied_to"', '"normal_keyword"'):
        assert key in src, f"report must carry {key}"
    asm = (BRIDGE / "Assemble.cs").read_text(encoding="utf-8")
    assert asm.index("ApplyMaterialOverrides(root, manifest)") < asm.index("ConfigureTextures(root, manifest)")
    fn = asm[asm.index("private static JsonObj ConfigureTextures"):]
    assert fn.index("ConfigureNormalMaps(") < fn.index("ConfigureMaxTextureSize(") < fn.index("foreach (var texture in textures)")


def test_an_absent_cap_leaves_importers_alone():
    src = (BRIDGE / "MaterialOverrides.cs").read_text(encoding="utf-8")
    assert "if (wanted.max_texture_size <= 0) return changes;" in src


# ---- the bake arithmetic ---------------------------------------------------------------------------------------------

def _img(rgb):
    return np.array([[rgb]], np.uint8)


def test_black_green_and_gold_are_outside_the_selector():
    for rgb in ([0, 0, 0], [10, 10, 12], [30, 160, 40], [214, 170, 60], [255, 255, 255], [120, 120, 120]):
        _, mask = bake.lift_albedo(_img(rgb))
        assert float(mask[0, 0]) == 0.0, rgb


def test_purple_skin_is_selected_and_gains_the_stated_ev_in_linear_light():
    rgb = [110, 60, 120]
    out, mask = bake.lift_albedo(_img(rgb))
    assert float(mask[0, 0]) == pytest.approx(1.0)
    before = bake.srgb_to_linear(np.array(rgb, np.float32) / 255)
    after = bake.srgb_to_linear(out[0, 0, :3].astype(np.float32) / 255)
    assert (after / before) == pytest.approx(2 ** 0.75, rel=0.03)


def test_unselected_pixels_are_byte_identical_and_alpha_is_kept():
    rgba = np.zeros((2, 2, 4), np.uint8)
    rgba[0, 0] = [0, 0, 0, 200]
    rgba[0, 1] = [30, 160, 40, 17]
    rgba[1, 0] = [110, 60, 120, 99]
    rgba[1, 1] = [214, 170, 60, 255]
    out, mask = bake.lift_albedo(rgba)
    for yx in ((0, 0), (0, 1), (1, 1)):
        assert (out[yx] == rgba[yx]).all()
    assert out[1, 0, 3] == 99 and (out[1, 0, :3] > rgba[1, 0, :3]).all()


def test_the_lift_saturates_instead_of_wrapping():
    out, _ = bake.lift_albedo(_img([250, 120, 255]))
    assert out.dtype == np.uint8 and (out[0, 0, :3] >= np.array([250, 120, 255])[:3]).all()


def test_smoothness_is_one_minus_roughness_in_alpha_and_metallic_stays_in_red():
    metal = np.zeros((1, 3, 3), np.uint8)
    metal[..., 0] = metal[..., 1] = metal[..., 2] = [[0, 100, 255]]
    rough = np.zeros((1, 3, 3), np.uint8)
    rough[..., 0] = rough[..., 1] = rough[..., 2] = [[255, 200, 0]]
    packed = bake.pack_metal_smoothness(metal, rough)
    assert packed[0, :, 0].tolist() == [0, 100, 255]
    assert packed[0, :, 3].tolist() == [0, 55, 255]


def test_the_bake_refuses_an_existing_run_directory(tmp_path):
    assert bake.main(["--src", str(tmp_path), "--out", str(tmp_path)]) == 2


def test_the_recorded_bake_matches_the_files_the_manifest_names():
    m = _load()
    runs = {Path(t).parent.parent for t in m["source_assets"]["textures"] if "skin-candidate" in t}
    assert len(runs) == 1
    run = REPO / runs.pop()
    rec = run / "bake-record.json"
    if not rec.exists():
        pytest.skip("bake record absent")
    record = json.loads(rec.read_text(encoding="utf-8"))
    assert record["params"]["ev"] == 0.75
    for t in m["source_assets"]["textures"]:
        if "skin-candidate" in t:
            name = Path(t).name
            assert hashlib.sha256((REPO / t).read_bytes()).hexdigest() == record["outputs"][name], name
