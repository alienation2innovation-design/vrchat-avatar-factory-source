"""Material parity: the Unity readback must match the exporter's facts and the route's expected bindings; lost maps, accidental maps, wrong sRGB/normal type, a default material, a changed slot count, mismatched triangles per
slot and a changed blend-shape-normal policy are each caught; missing evidence is a problem, not a pass."""
import copy

from tools.phase import material_parity as MP

EXPORT = {"object_facts": {"Armature": None, "Body": {"material_slots": ["Lord_Z_Body"], "triangles_per_slot": [100], "triangles": 100, "uv_layers": ["UVMap"], "custom_normals": True},
                           "Garm": {"material_slots": ["g", "k"], "triangles_per_slot": [30, 20], "triangles": 50, "uv_layers": ["UVMap"], "custom_normals": False}}}
READ = {"model_importer": {"importBlendShapeNormals": "None", "importNormals": "Import"},
        "renderers": [
            {"name": "Body", "mesh": {"triangles_per_submesh": [100], "has_uv0": True, "has_normals": True},
             "slots": [{"slot": 0, "material": "LordZ_Body", "shader": "Standard", "textures": {"_MainTex": {"asset": "a.png", "sRGB": True, "type": "Default"}, "_BumpMap": {"asset": "n.png", "sRGB": False, "type": "NormalMap"}}}]},
            {"name": "Garm", "mesh": {"triangles_per_submesh": [30, 20], "has_uv0": True, "has_normals": True},
             "slots": [{"slot": 0, "material": "LordZ_ClothGreen", "shader": "Standard", "textures": {"_MainTex": {"asset": "t.png", "sRGB": True}}}, {"slot": 1, "material": "LordZ_ClothBlack", "shader": "Standard", "textures": {}}]}]}
EXPECT = {"model_importer": {"importBlendShapeNormals": "None"},
          "renderers": {"Body": {"0": {"material": "LordZ_Body", "shader": "Standard", "textures": {"_MainTex": {"sRGB": True}, "_BumpMap": {"type": "NormalMap", "sRGB": False}}}},
                        "Garm": {"0": {"material": "LordZ_ClothGreen", "textures": {"_MainTex": {"sRGB": True}}}, "1": {"material": "LordZ_ClothBlack", "textures": {}}}}}


def test_a_matching_import_passes():
    r = MP.compare(EXPORT, READ, EXPECT)
    assert r["ok"] and not r["problems"]


def _bad(mutate):
    rb = copy.deepcopy(READ)
    mutate(rb)
    return MP.compare(EXPORT, rb, EXPECT)


def test_a_lost_expected_map_is_caught():
    assert any("expected map missing" in p for p in _bad(lambda r: r["renderers"][0]["slots"][0]["textures"].pop("_BumpMap"))["problems"])


def test_an_accidental_extra_map_is_caught():
    r = _bad(lambda rb: rb["renderers"][1]["slots"][1]["textures"].update({"_MetallicGlossMap": {"asset": "m.png"}}))
    assert any("unexpected maps bound" in p for p in r["problems"])


def test_a_wrong_colour_space_or_normal_type_is_caught():
    assert not _bad(lambda r: r["renderers"][0]["slots"][0]["textures"]["_BumpMap"].update({"sRGB": True}))["ok"]
    assert not _bad(lambda r: r["renderers"][0]["slots"][0]["textures"]["_BumpMap"].update({"type": "Default"}))["ok"]


def test_a_default_material_a_changed_slot_count_and_mismatched_triangles_are_caught():
    assert not _bad(lambda r: r["renderers"][0]["slots"][0].update({"material": "Default-Material"}))["ok"]
    assert any("slots.Garm" in p for p in _bad(lambda r: r["renderers"][1]["slots"].pop())["problems"])
    assert any("triangles_per_slot.Body" in p for p in _bad(lambda r: r["renderers"][0]["mesh"].update({"triangles_per_submesh": [99]}))["problems"])


def test_the_established_blendshape_normal_policy_is_an_expectation_not_a_default():
    r = _bad(lambda rb: rb["model_importer"].update({"importBlendShapeNormals": "Import"}))
    assert not r["ok"] and any("importBlendShapeNormals" in p for p in r["problems"])


def test_a_scalar_float_expectation_is_checked_with_tolerance():
    exp = copy.deepcopy(EXPECT)
    exp["renderers"]["Garm"]["1"]["floats"] = {"_Glossiness": 0.42, "_Metallic": 1.0}
    rb = copy.deepcopy(READ)
    rb["renderers"][1]["slots"][1]["floats"] = {"_Glossiness": 0.421, "_Metallic": 1.0}
    assert MP.compare(EXPORT, rb, exp)["ok"]                       # within ±0.005
    rb["renderers"][1]["slots"][1]["floats"]["_Glossiness"] = 0.7  # the drifted mirror-gloss value
    r = MP.compare(EXPORT, rb, exp)
    assert not r["ok"] and any("float.Garm.1._Glossiness" in p for p in r["problems"])
    rb["renderers"][1]["slots"][1].pop("floats")                   # missing evidence is a problem, not a pass
    assert not MP.compare(EXPORT, rb, exp)["ok"]


def test_missing_evidence_is_a_problem_not_a_pass():
    assert not MP.compare({}, READ, EXPECT)["ok"]
    assert not MP.compare(EXPORT, {}, EXPECT)["ok"]
    missing_renderer = copy.deepcopy(READ)
    missing_renderer["renderers"].pop()
    assert any("no skinned renderer" in p for p in MP.compare(EXPORT, missing_renderer, EXPECT)["problems"])
