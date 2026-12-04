"""Human-test scopes for the face: `speech` (new) and `eyes` (now ENFORCED) must refuse unless the machine evidence says the feature is WIRED.

The gate never says a feature WORKS: a person judges that. These tests pin the refusals: a feature the manifest does not declare, a bundle whose
assembled prefab does not carry it (disabled / unbound / missing companion controller), stale or missing evidence, and that no other scope
(floor, hands, motion, release) changed. Evidence is the test report's `descriptor_validation` read-back (Test.cs), the assemble report's facts,
and the manifest's declaration; the existing bundle/report hash chain stays the freshness authority.
"""
import copy
import json
from pathlib import Path

import pytest

from factory.avatar import facial, humantest

REPO = Path(__file__).resolve().parents[3]
FACE = json.loads((REPO / "manifests" / "lord-z-arm-v4-face.json").read_text(encoding="utf-8"))
PREVIEW = json.loads((REPO / "manifests" / "lord-z-arm-v4-normalmap.json").read_text(encoding="utf-8"))
DESC = FACE["descriptor"]
SHAPES = DESC["lip_sync"]["viseme_blend_shapes"]
COMPANIONS = DESC["lip_sync"]["companion_meshes"]
CONTROLLER = DESC["lip_sync"]["companion_controller"]


def dv():
    """A faithful read-back of the assembled face prefab, as Test.cs writes it."""
    return {
        "lip_sync": "VisemeBlendShape", "visemes": 15, "eye_look": True, "viseme_renderer": "Beeruz_Body",
        "viseme_names": list(SHAPES), "viseme_indices": list(range(20, 35)),
        "eye_left": "LeftEye", "eye_right": "RightEye", "eye_bones_distinct": True, "eye_bones_bound": True,
        "eyelid_type": "Blendshapes", "eyelid_renderer": "Beeruz_Body", "eyelid_indices": [46, 47, 48], "eyelid_indices_valid": True, "eyelids_bound": True,
        "fx_layer_enabled": True, "fx_layer_default": False, "fx_controller": CONTROLLER, "fx_viseme_parameter": True, "fx_face_layer": True,
        "fx_companion_meshes": list(COMPANIONS), "face_verified": False,
    }


def assembled():
    shapes = SHAPES
    return {"present": True,
            "descriptor": {"lip_sync": {"mode": "VisemeBlendShape", "mesh": "Beeruz_Body", "configured": True, "functional_binding": True, "viseme_count": 15,
                                        "visemes": [{"viseme": s, "blend_shape_index": 20 + i} for i, s in enumerate(shapes)]},
                           "eye_look": {"enabled": True, "configured": True, "left_eye_bone": "LeftEye", "right_eye_bone": "RightEye", "limits": DESC["eye_look"]["limits"],
                                        "eyelids": {"configured": True, "blend_shapes": [{"index": 46}, {"index": 47}, {"index": 48}]}}},
            "face_fx": {"declared": True, "fx_layer_set": True, "controller": CONTROLLER, "viseme_parameter": "Viseme",
                        "states": [{"viseme_value": i, "shape": s} for i, s in enumerate(shapes)],
                        "companions": [{"mesh": m, "visemes": [{"viseme": s, "blend_shape_index": (-1 if i < 2 else i)} for i, s in enumerate(shapes)]} for m in COMPANIONS]}}


def receipt(manifest_descriptor_validation=None, assembly=None):
    return {"assembly": assembled() if assembly is None else assembly, "candidate": {"descriptor_validation": dv() if manifest_descriptor_validation is None else manifest_descriptor_validation}}


def refusals(scope, manifest=FACE, rec=None):
    return humantest._face_refusals(manifest, "Windows", rec or receipt(), humantest.FEATURES[scope])


# ------------------------------------------------------------------------------------------------------------------- scope definitions

def test_speech_is_a_declared_scope_and_the_cli_choice_follows_it():
    assert "speech" in humantest.feature_names()
    spec = humantest.FEATURES["speech"]
    assert spec["requires_face"] == ("lip_sync",) and humantest.FEATURES["eyes"]["requires_face"] == ("eye_look",)
    assert spec["requires_motion_green"] is False and spec["requires_sdk_clean"] is True and spec["requires_placement"] is True


def test_speech_waives_nothing_about_teeth_and_tongue_synchronisation():
    spec = humantest.FEATURES["speech"]
    assert spec["ignore"] == ()
    text = (spec["fails_when"] + spec["passes_when"]).lower()
    assert "lag" in text and "poke" in text and "latch" in text and "teeth" in text and "tongue" in text


@pytest.mark.parametrize("scope", ["floor", "hands", "motion", "release"])
def test_other_scopes_are_untouched_by_the_face_requirement(scope):
    assert not humantest.FEATURES[scope].get("requires_face")
    assert refusals(scope, manifest=PREVIEW, rec=receipt({}, {"present": False})) == [], "no face evidence is demanded of a scope that is not about the face"
    assert humantest.FEATURES["floor"]["requires_motion_green"] is False and humantest.FEATURES["motion"]["requires_motion_green"] is True
    assert humantest.FEATURES["release"]["requires_motion_green"] is True


# ------------------------------------------------------------------------------------------------------------ faithful evidence passes

@pytest.mark.parametrize("scope", ["speech", "eyes"])
def test_faithful_declaration_assembly_and_readback_raise_no_face_refusal(scope):
    assert refusals(scope) == []


# ------------------------------------------------------------------------------------------------- negative fixtures: declaration

@pytest.mark.parametrize("scope,mutate", [
    ("speech", lambda m: m["descriptor"]["lip_sync"].update(mode="Default")),
    ("speech", lambda m: m["descriptor"].pop("lip_sync")),
    ("eyes", lambda m: m["descriptor"]["eye_look"].update(enabled=False)),
    ("eyes", lambda m: m["descriptor"].pop("eye_look")),
    ("eyes", lambda m: m["descriptor"]["eye_look"].pop("limits")),
])
def test_a_scope_about_a_feature_the_manifest_does_not_declare_is_refused(scope, mutate):
    m = copy.deepcopy(FACE)
    mutate(m)
    found = refusals(scope, manifest=m)
    assert found and "not declared functional" in found[0], found


def test_the_preview_manifest_cannot_be_put_in_front_of_a_person_for_either_feature():
    assert refusals("speech", manifest=PREVIEW) and refusals("eyes", manifest=PREVIEW)


# ---------------------------------------------------------------------------------- negative fixtures: the assembled prefab's read-back

SPEECH_READBACK = [
    ("disabled: Default built", lambda d: d.update(lip_sync="Default")),
    ("no viseme shapes", lambda d: d.update(visemes=0)),
    ("renderer unbound", lambda d: d.update(viseme_renderer="")),
    ("renderer is another mesh", lambda d: d.update(viseme_renderer="Beeruz_Tongue")),
    ("names not the declared 15", lambda d: d.update(viseme_names=list(reversed(SHAPES)))),
    ("a name missing", lambda d: d.update(viseme_names=SHAPES[:14])),
    ("an index < 0", lambda d: d.update(viseme_indices=[-1] + list(range(21, 35)))),
    ("duplicate indices", lambda d: d.update(viseme_indices=[20] * 15)),
    ("indices short", lambda d: d.update(viseme_indices=list(range(20, 34)))),
    ("FX layer default", lambda d: d.update(fx_layer_default=True)),
    ("FX layer disabled", lambda d: d.update(fx_layer_enabled=False)),
    ("FX controller missing", lambda d: d.update(fx_controller="")),
    ("FX controller another asset", lambda d: d.update(fx_controller="Assets/Other/LZ_Correctives.controller")),
    ("no Viseme parameter", lambda d: d.update(fx_viseme_parameter=False)),
    ("no face layer / transitions", lambda d: d.update(fx_face_layer=False)),
    ("companions not driven", lambda d: d.update(fx_companion_meshes=["Beeruz_Tongue"])),
    ("companions none", lambda d: d.update(fx_companion_meshes=[])),
]
EYES_READBACK = [
    ("Eye Look disabled", lambda d: d.update(eye_look=False)),
    ("eye bones unbound", lambda d: d.update(eye_bones_bound=False)),
    ("eye bones the same", lambda d: d.update(eye_bones_distinct=False)),
    ("eye bones wrong", lambda d: d.update(eye_left="Head")),
    ("eyelids unbound", lambda d: d.update(eyelids_bound=False)),
    ("eyelid indices invalid", lambda d: d.update(eyelid_indices_valid=False)),
    ("eyelid index negative", lambda d: d.update(eyelid_indices=[-1, 47, 48])),
    ("eyelid indices duplicate", lambda d: d.update(eyelid_indices=[46, 46, 48])),
    ("eyelid indices short", lambda d: d.update(eyelid_indices=[46, 47])),
    ("eyelid type not blendshapes", lambda d: d.update(eyelid_type="None")),
    ("eyelid renderer wrong", lambda d: d.update(eyelid_renderer="Beeruz_Tongue")),
]


@pytest.mark.parametrize("label,mutate", SPEECH_READBACK, ids=[x[0] for x in SPEECH_READBACK])
def test_speech_is_refused_when_the_built_prefab_does_not_carry_it(label, mutate):
    d = dv()
    mutate(d)
    found = refusals("speech", rec=receipt(d))
    assert found and all(f.startswith("speech (lip sync):") for f in found), (label, found)


@pytest.mark.parametrize("label,mutate", EYES_READBACK, ids=[x[0] for x in EYES_READBACK])
def test_eyes_are_refused_when_the_built_prefab_does_not_carry_them(label, mutate):
    d = dv()
    mutate(d)
    found = refusals("eyes", rec=receipt(d))
    assert found and all(f.startswith("automatic Eye Look:") for f in found), (label, found)


@pytest.mark.parametrize("scope,drop", [("speech", k) for k in ("viseme_names", "viseme_indices", "fx_layer_enabled", "fx_controller", "fx_face_layer", "fx_companion_meshes")]
                         + [("eyes", k) for k in ("eye_left", "eye_bones_distinct", "eyelid_indices", "eyelid_indices_valid", "eyelid_renderer")])
def test_stale_evidence_missing_a_new_fact_is_refused_not_passed(scope, drop):
    """An older bridge's test report carries the three thin facts only; it must not authorise a face test."""
    d = dv()
    d.pop(drop)
    assert refusals(scope, rec=receipt(d))


def test_an_old_thin_report_and_a_missing_report_are_refused():
    thin = {"lip_sync": "VisemeBlendShape", "visemes": 15, "eye_look": True, "viseme_renderer": "Beeruz_Body", "eye_bones_bound": True, "eyelids_bound": True}
    assert len(refusals("speech", rec=receipt(thin))) >= 4 and len(refusals("eyes", rec=receipt(thin))) >= 3
    assert refusals("speech", rec=receipt(None)) == [], "control: the default fixture is the faithful one"
    assert refusals("speech", rec={"assembly": assembled(), "candidate": {}}) and refusals("eyes", rec={"assembly": assembled(), "candidate": {"descriptor_validation": None}})


@pytest.mark.parametrize("label,mutate", [
    ("assemble report absent", lambda a: a.clear() or a.update(present=False)),
    ("Default built", lambda a: a["descriptor"]["lip_sync"].update(mode="Default")),
    ("no face_fx facts", lambda a: a.pop("face_fx")),
    ("FX layer not set", lambda a: a["face_fx"].update(fx_layer_set=False)),
    ("companion controller another", lambda a: a["face_fx"].update(controller="Assets/Other.controller")),
    ("an active companion shape missing", lambda a: a["face_fx"]["companions"][0]["visemes"][4].update(blend_shape_index=-1)),
])
def test_speech_is_refused_when_the_assemble_report_contradicts_the_declaration(label, mutate):
    a = assembled()
    mutate(a)
    assert refusals("speech", rec=receipt(assembly=a)), label


def test_eyes_are_refused_when_the_assemble_report_shows_no_positive_binding():
    a = assembled()
    a["descriptor"]["eye_look"] = {"enabled": True}
    assert refusals("eyes", rec=receipt(assembly=a)), "enabled:true alone is a request, not evidence"


def test_sil_and_pp_may_be_absent_on_companions_in_both_reports_but_slot_two_may_not():
    assert refusals("speech") == []
    a = assembled()
    a["face_fx"]["companions"][1]["visemes"][2]["blend_shape_index"] = -1
    assert refusals("speech", rec=receipt(assembly=a))


@pytest.mark.record_not_live
def test_the_read_back_not_the_manifest_decides_what_is_built():
    """record_not_live: a manifest that DECLARES a face over a prefab that was BUILT with Default must refuse; the declaration is a record, the read-back is the state."""
    built_default = dv()
    built_default.update(lip_sync="Default", visemes=0, viseme_renderer="", viseme_names=[], viseme_indices=[])
    assert refusals("speech", manifest=FACE, rec=receipt(built_default))
    assert facial.built_evidence_problems(DESC, built_default, only=("lip_sync",))


def test_certify_calls_the_face_refusals_for_face_scopes_only():
    src = (REPO / "factory" / "avatar" / "humantest.py").read_text(encoding="utf-8")
    body = src.split("def certify(")[1]
    assert "refusals += _face_refusals(manifest, advertised, receipt, spec)" in body
    assert body.index("_placement_refusals(receipt)") < body.index("_face_refusals(") < body.index("humanoid = (receipt")


def test_advertised_names_resolve_through_the_real_manifest_resolver():
    """certify passes the ADVERTISED platform (Windows); manifest.for_platform takes the BUILD name (pc). No mock: the real resolver, both directions."""
    from factory.avatar import manifest as manifest_mod, parity
    assert parity.build_platform("Windows") == "pc" and parity.build_platform("Android") == "android"
    assert manifest_mod.for_platform(FACE, parity.build_platform("Windows")) is FACE
    with pytest.raises(manifest_mod.ManifestError):
        manifest_mod.for_platform(FACE, "Windows")            # the bug: the advertised name is not a build name
    assert refusals("speech") == [] and refusals("eyes") == []     # Windows, through _face_refusals


def test_android_uses_its_own_platform_builds_override_not_the_pc_descriptor():
    m = copy.deepcopy(FACE)
    m["platform_builds"] = {"android": {"descriptor": {"eye_look": {"enabled": False}}}}
    assert humantest._face_refusals(m, "Windows", receipt(), humantest.FEATURES["eyes"]) == [], "PC still declares Eye Look"
    android = humantest._face_refusals(m, "Android", receipt(), humantest.FEATURES["eyes"])
    assert android and "not declared functional" in android[0], android
    assert humantest._face_refusals(m, "Android", receipt(), humantest.FEATURES["speech"]) == [], "Android inherits the speech declaration"
    with pytest.raises(ValueError):
        humantest._face_refusals(m, "pc", receipt(), humantest.FEATURES["eyes"])      # a build name is not an advertised platform
