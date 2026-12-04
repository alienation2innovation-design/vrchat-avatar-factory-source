"""`unity.texture_import.normal_maps`: a texture a material binds as `_BumpMap` is imported as a Normal map, declared, never improvised.

Measured on lord-z-arm-v4 in the live review: beeruz_normal.png was imported Default/sRGB while the Standard material bound it
as _BumpMap. In a linear project that decodes a flat 0.5 as 0.21 and the DXT1 result shatters into rectangular patches under
Lit. These tests pin the contract (opt-in, `_BumpMap` only, never a texture shared with a non-normal slot, reported) and that
approved lineages never opt in. What Unity then renders is runtime evidence and nothing here pretends otherwise.
"""
import copy
import json
import re
from pathlib import Path

import pytest

jsonschema = pytest.importorskip("jsonschema")

REPO = Path(__file__).resolve().parents[3]
SCHEMA = json.loads((REPO / "schema" / "avatar-build-manifest-0.1.0.schema.json").read_text(encoding="utf-8"))
EXPERIMENT = REPO / "manifests" / "lord-z-arm-v4-normalmap.json"
BRIDGE = REPO / "unity" / "bridge"
ALLOWED = {"lord-z-arm-v4-normalmap", "lord-z-arm-v4-skin", "lord-z-arm-v4-face"}  # the skin lineage adds material declarations on top; the face successor carries the same import setting
IMMUTABLE = {"lord-z-arm-v4", "lord-z-arm-v4-audit", "lord-z-arm-v4-b", "lord-z-arm-v4-c", "lord-z-arm-v4-d",
             "lord-z-arm-v4-fist", "lord-z-arm-v4-gesture", "lord-z-replay-r1"}


def _load():
    if not EXPERIMENT.exists():
        pytest.skip("normal-map experiment manifest absent")
    return json.loads(EXPERIMENT.read_text(encoding="utf-8"))


def _errors(m):
    return sorted(e.message for e in jsonschema.Draft202012Validator(SCHEMA).iter_errors(m))


def test_the_experiment_manifest_is_schema_valid_and_opts_in():
    m = _load()
    assert _errors(m) == []
    assert m["unity"]["texture_import"]["normal_maps"] is True


def test_the_experiment_lives_only_in_the_audit_project_with_its_own_paths():
    m = _load()
    assert m["unity"]["project"] == "builds/_work/arm-v4-lanes/unity-audit/project"
    for k in ("scene", "prefab", "import_root"):
        assert "lord-z-arm-v4-normalmap" in m["unity"][k]
    assert m["source_assets"]["fbx_as"] == "lord-z-arm-v4-normalmap.fbx"
    assert not (m["rig"].get("human_limits") or []), "no limit change: this lineage changes texture import only"


def test_only_the_declared_manifest_opts_in_and_immutable_lineages_never_do():
    offenders = []
    for p in sorted((REPO / "manifests").glob("*.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        aid = m.get("avatar", {}).get("id")
        has = bool(((m.get("unity") or {}).get("texture_import") or {}).get("normal_maps"))
        if has and aid not in ALLOWED:
            offenders.append(aid)
        if aid in IMMUTABLE:
            assert not has, f"{aid} is approved/immutable and must not opt in"
    assert not offenders, offenders


@pytest.mark.parametrize("value", ["yes", 1, None, {}])
def test_the_schema_refuses_a_non_boolean_flag(value):
    m = copy.deepcopy(_load())
    m["unity"]["texture_import"]["normal_maps"] = value
    assert any("is not of type 'boolean'" in e for e in _errors(m)), _errors(m)


def test_the_schema_offers_no_y_flip():
    """The Blender-baked map is OpenGL (Y+), which is what Unity expects: measured, so no flip field exists."""
    props = SCHEMA["properties"]["unity"]["properties"]["texture_import"]["properties"]
    assert set(props) == {"streaming_mipmaps", "streaming_mipmaps_priority", "mipmap_filter", "normal_maps", "max_texture_size"}


def test_the_bridge_reads_exactly_the_keys_the_schema_declares():
    src = (BRIDGE / "Manifest.cs").read_text(encoding="utf-8")
    props = set(SCHEMA["properties"]["unity"]["properties"]["texture_import"]["properties"])
    body = re.search(r"class MTextureImport\s*\{(.*?)\n    \}", src, re.S)
    assert body
    assert set(re.findall(r"public [\w\[\]]+ (\w+);", body.group(1))) == props


def test_the_importer_change_is_narrow_and_reported():
    src = (BRIDGE / "Assemble.cs").read_text(encoding="utf-8")
    body = src[src.index("private static List<JsonObj> ConfigureNormalMaps"):]
    body = body[:body.index("\n        }\n") + 1]
    assert "if (!wanted.normal_maps) return changes;" in body, "undeclared -> nothing happens"
    assert "importer.textureType = TextureImporterType.NormalMap;" in body
    assert "otherUse.Contains(texture)" in body and "left alone" in body, "a texture shared with a non-normal slot is never converted"
    for key in ('"type_was"', '"srgb_was"', '"type"', '"srgb"', '"changed"'):
        assert key in body, f"report must carry {key}"
    # the set is built from the property NAME, not from a guess about textures
    assert 'propName == "_BumpMap"' in src
    assert '.Set("normal_map_changes"' in src.replace("SetObjects", "Set") or "SetObjects(\"normal_map_changes\"" in src


def test_the_normal_pass_runs_before_the_mip_pass_and_only_when_texture_import_is_declared():
    src = (BRIDGE / "Assemble.cs").read_text(encoding="utf-8")
    fn = src[src.index("private static JsonObj ConfigureTextures"):]
    i_decl = fn.index("if (wanted == null)")
    i_norm = fn.index("ConfigureNormalMaps(")
    i_mip = fn.index("foreach (var texture in textures)")
    assert i_decl < i_norm < i_mip
