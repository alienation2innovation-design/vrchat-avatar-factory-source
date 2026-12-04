"""Facial runtime: the successor `lord-z-arm-v4-face` must REQUEST speech and automatic Eye Look, and nothing may read a field as a function.

Cause, measured 2026-09-30: `lord-z-arm-v4-normalmap` shipped `lip_sync: Default` (the bridge reports `configured: true`, a binding of
nothing) and `eye_look: {enabled: false}`; the FBX carried every shape and bone. These tests pin (1) the successor's declaration and that
the predecessor is untouched, (2) negative regressions that fail if the request is silently dropped, (3) the host-side validators and
the built-vs-declared comparison, and (4) static guarantees about the Unity sources that cannot be compiled on the host. What VRChat then
does with Viseme/Voice and Eye Look is runtime-only, and a passing test here says nothing about it: `verified` is false everywhere.
"""
import copy
import json
import re
from pathlib import Path

import pytest

from factory.avatar import facial

jsonschema = pytest.importorskip("jsonschema")

REPO = Path(__file__).resolve().parents[3]
SCHEMA = json.loads((REPO / "schema" / "avatar-build-manifest-0.1.0.schema.json").read_text(encoding="utf-8"))
FACE = REPO / "manifests" / "lord-z-arm-v4-face.json"
PREDECESSOR = REPO / "manifests" / "lord-z-arm-v4-normalmap.json"
HISTORIC = REPO / "manifests" / "lord-z.json"
BRIDGE = REPO / "unity" / "bridge"
REVIEW = REPO / "unity" / "review" / "AFReview" / "Runtime"

#: THIS manifest's names for the SDK's 15 slots (pinned here, not in the generic validator: the SDK's contract is slot order)
LORD_Z_SHAPES = ("vrc.v_sil", "vrc.v_pp", "vrc.v_ff", "vrc.v_th", "vrc.v_dd", "vrc.v_kk", "vrc.v_ch", "vrc.v_ss",
                 "vrc.v_nn", "vrc.v_rr", "vrc.v_aa", "vrc.v_e", "vrc.v_ih", "vrc.v_oh", "vrc.v_ou")

#: manifests whose face request is explicit: dropping it must fail here. NOT a rule that every avatar has a face.
REQUIRES_FACE = {"lord-z-arm-v4-face": {"lip_sync": True, "eye_look": True}}


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _errors(m):
    return sorted(e.message for e in jsonschema.Draft202012Validator(SCHEMA).iter_errors(m))


def _face():
    return _load(FACE)


# ----------------------------------------------------------------------------------------------------- the successor manifest

def test_the_successor_is_schema_valid_and_requests_speech_and_eye_look():
    m = _face()
    assert _errors(m) == []
    d = m["descriptor"]
    assert d["lip_sync"]["mode"] == "VisemeBlendShape" and d["lip_sync"]["mesh"] == "Beeruz_Body"
    assert tuple(d["lip_sync"]["viseme_blend_shapes"]) == LORD_Z_SHAPES and len(LORD_Z_SHAPES) == 15
    assert d["lip_sync"]["companion_meshes"] == ["Beeruz_TeethLower", "Beeruz_Tongue"]
    assert d["lip_sync"]["companion_controller"].startswith("Assets/AvatarFactory/lord-z-arm-v4-face/")
    eye = d["eye_look"]
    assert eye["enabled"] is True and (eye["left_eye_bone"], eye["right_eye_bone"]) == ("LeftEye", "RightEye")
    assert (eye["eyelid_type"], eye["eyelids_mesh"]) == ("Blendshapes", "Beeruz_Body")
    assert (eye["blink_blend_shape"], eye["looking_up_blend_shape"], eye["looking_down_blend_shape"]) == ("Blink", "LookUp", "LookDown")
    assert facial.problems(d) == []
    assert facial.omissions(d, **REQUIRES_FACE["lord-z-arm-v4-face"]) == []


def test_the_eye_limits_are_the_authored_ones_not_new_numbers():
    """'Existing authored limits': the historic Lord Z manifest's 15/12/15/16 degrees."""
    assert _face()["descriptor"]["eye_look"]["limits"] == _load(HISTORIC)["descriptor"]["eye_look"]["limits"] == {
        "up": 15.0, "down": 12.0, "inner": 15.0, "outer": 16.0}


def test_the_successor_changes_only_identity_paths_and_the_two_face_blocks():
    """Source blend, FBX, textures, normal-map import, arm mechanics, test-master pointers and viewpoint are carried over byte-for-byte in meaning."""
    new, old = _face(), _load(PREDECESSOR)
    for key in ("manifest_version", "platforms", "rig", "publish", "provenance"):
        assert new[key] == old[key], key
    assert new["arm_mechanics"] == {"path": "builds/_work/arm-v4-lanes/facial-runtime/run1/arm-process-face.json",
                                    "sha256": "8421cd1bdccb34ee4708e6ef17d8b18af2fe9cc2b8c8ebc46183e272d630fbb7"},         "the face id needs its own arm-process record (bind-hinge, relation lord-z-arm-v4-face:experiment_lineage_of:lord-z-arm-v4); the old record would refuse"
    assert new["unity"]["project"] == old["unity"]["project"]
    assert new["unity"]["model_import"] == old["unity"]["model_import"]
    assert new["unity"]["texture_import"] == old["unity"]["texture_import"]
    assert new["avatar"]["blend_source"] == old["avatar"]["blend_source"]
    assert {k: v for k, v in new["source_assets"].items() if k != "fbx_as"} == {k: v for k, v in old["source_assets"].items() if k != "fbx_as"}
    assert new["descriptor"]["view_position"] == old["descriptor"]["view_position"]
    assert new["descriptor"]["view_position_space"] == old["descriptor"]["view_position_space"]
    for k in ("scene", "prefab", "import_root"):
        assert new["unity"][k] == old["unity"][k].replace("lord-z-arm-v4-normalmap", "lord-z-arm-v4-face")
    assert new["avatar"]["id"] == "lord-z-arm-v4-face" and old["avatar"]["id"] == "lord-z-arm-v4-normalmap"
    assert not (new["rig"].get("human_limits") or []) and not (new["rig"].get("correctives") or {}).get("driver"), "no second FX owner"


def test_the_predecessor_preview_manifest_is_left_exactly_as_it_was():
    d = _load(PREDECESSOR)["descriptor"]
    assert d["lip_sync"] == {"mode": "Default"} and d["eye_look"] == {"enabled": False}


# ------------------------------------------------------------------------- negative regressions: a dropped request must fail HERE

@pytest.mark.parametrize("mutate,expect", [
    (lambda d: d["lip_sync"].update(mode="Default"), "lip sync was requested"),
    (lambda d: d.pop("lip_sync"), "lip sync was requested"),
    (lambda d: d["lip_sync"].update(viseme_blend_shapes=d["lip_sync"]["viseme_blend_shapes"][:14]), "lip sync was requested"),
    (lambda d: d["lip_sync"].update(viseme_blend_shapes=["vrc.v_pp"] + d["lip_sync"]["viseme_blend_shapes"][1:]), "lip sync was requested"),
    (lambda d: d["lip_sync"].pop("mesh"), "lip sync was requested"),
    (lambda d: d["eye_look"].update(enabled=False), "Eye Look was requested"),
    (lambda d: d.pop("eye_look"), "Eye Look was requested"),
    (lambda d: d["eye_look"].pop("limits"), "Eye Look was requested"),
    (lambda d: d["eye_look"].update(left_eye_bone=""), "Eye Look was requested"),
    (lambda d: d["eye_look"].pop("blink_blend_shape"), "Eye Look was requested"),
])
def test_silently_omitting_a_requested_feature_is_detected(mutate, expect):
    d = copy.deepcopy(_face()["descriptor"])
    assert facial.omissions(d, lip_sync=True, eye_look=True) == [], "control: the unmutated successor passes"
    mutate(d)
    found = facial.omissions(d, lip_sync=True, eye_look=True)
    assert found and any(expect in f for f in found), found


def test_every_manifest_that_requests_a_face_still_carries_it():
    seen = set()
    for p in sorted((REPO / "manifests").glob("*.json")):
        m = _load(p)
        wanted = REQUIRES_FACE.get(m["avatar"]["id"])
        if wanted:
            seen.add(m["avatar"]["id"])
            assert facial.omissions(m["descriptor"], **wanted) == [], p.name
    assert seen == set(REQUIRES_FACE), "a requesting manifest vanished: the regression would pass vacuously"


def test_an_avatar_that_did_not_ask_for_a_face_is_not_required_to_have_one():
    d = _load(PREDECESSOR)["descriptor"]
    assert facial.omissions(d, lip_sync=False, eye_look=False) == []
    assert facial.problems(d) == [], "Default / disabled is a consistent declaration, just not a functional one"
    assert facial.problems(None) == [] and facial.omissions({}, lip_sync=False, eye_look=False) == []


def test_custom_viseme_shape_names_are_legal():
    """The SDK maps 15 slots in order; nothing requires conventional vrc.v_* names."""
    d = copy.deepcopy(_face()["descriptor"])
    d["lip_sync"]["viseme_blend_shapes"] = ["Mouth_%02d" % i for i in range(15)]
    assert facial.problems(d) == [] and facial.lip_sync_functional(d)
    assert facial.omissions(d, lip_sync=True, eye_look=True) == []


@pytest.mark.parametrize("mutate", [
    lambda d: d["lip_sync"].update(companion_meshes=[]),
    lambda d: d["lip_sync"].update(companion_meshes=["Beeruz_Body"]),
    lambda d: d["lip_sync"].update(companion_meshes=["Beeruz_Tongue", "Beeruz_Tongue"]),
    lambda d: d["lip_sync"].pop("companion_controller"),
    lambda d: d["lip_sync"].update(mode="Default"),
    lambda d: d["lip_sync"].update(viseme_blend_shapes=["vrc.v_pp"] + d["lip_sync"]["viseme_blend_shapes"][1:]),
    lambda d: d["lip_sync"].update(viseme_blend_shapes=[""] + d["lip_sync"]["viseme_blend_shapes"][1:]),
    lambda d: d["eye_look"]["limits"].update(up=0),
    lambda d: d["eye_look"].pop("eyelids_mesh"),
])
def test_an_inconsistent_face_declaration_is_a_problem(mutate):
    d = copy.deepcopy(_face()["descriptor"])
    mutate(d)
    assert facial.problems(d)


# ------------------------------------------------------------------ capability reporting: enabled / configured / verified are separate

def test_default_lip_sync_is_not_reported_as_functional_speech():
    cap = facial.declared_capability(_load(PREDECESSOR)["descriptor"])
    assert cap["lip_sync"]["requested_mode"] == "Default" and cap["lip_sync"]["enabled"] is False
    assert cap["lip_sync"]["configured"] is False and cap["lip_sync"]["status"] == "not_configured"
    assert cap["eye_look"]["enabled"] is False and cap["eye_look"]["status"] == "disabled" and cap["eye_look"]["configured"] is False
    assert cap["lip_sync"]["verified"] is False and cap["eye_look"]["verified"] is False


def test_a_declared_face_is_configured_but_never_verified():
    cap = facial.declared_capability(_face()["descriptor"])
    assert cap["lip_sync"]["status"] == "declared" and cap["lip_sync"]["configured"] is True and cap["lip_sync"]["viseme_count"] == 15
    assert cap["lip_sync"]["companion_meshes"] == ["Beeruz_TeethLower", "Beeruz_Tongue"]
    assert cap["eye_look"]["status"] == "declared" and cap["eye_look"]["configured"] is True
    for feature in ("lip_sync", "eye_look"):
        assert cap[feature]["verified"] is False and cap[feature]["verification"].startswith("UNVERIFIED")


def test_the_historic_default_report_reads_as_configured_true_but_not_functional():
    """The bridge has always written configured:true for ANY enum. That fact is kept (compatibility) and is no longer read as speech."""
    historic = {"descriptor": {"lip_sync": {"mode": "Default", "configured": True}, "eye_look": {"enabled": False}}}
    cap = facial.assembled_capability(historic)
    assert cap["lip_sync"]["configured"] is True and cap["lip_sync"]["functional_binding"] is False and cap["lip_sync"]["enabled"] is False
    assert cap["lip_sync"]["companion_fx"] == "not_declared" and cap["eye_look"]["enabled"] is False
    assert cap["lip_sync"]["verified"] is False
    assert facial.assembled_capability(None)["lip_sync"]["functional_binding"] is False


# ------------------------------------------------------------------- built-vs-declared: a report must SUPPORT the declaration

def _faithful_report(descriptor):
    lip, eye = descriptor["lip_sync"], descriptor["eye_look"]
    shapes = lip["viseme_blend_shapes"]
    visemes = [{"viseme": s, "blend_shape_index": 20 + i} for i, s in enumerate(shapes)]
    return {
        "descriptor": {
            "lip_sync": {"mode": "VisemeBlendShape", "mesh": lip["mesh"], "visemes": visemes, "viseme_count": 15,
                         "functional_binding": True, "configured": True, "verified": False},
            "eye_look": {"enabled": True, "configured": True, "verified": False, "left_eye_bone": eye["left_eye_bone"],
                         "right_eye_bone": eye["right_eye_bone"], "limits": eye["limits"],
                         "eyelids": {"type": "Blendshapes", "configured": True, "mesh": eye["eyelids_mesh"],
                                     "blend_shapes": [{"slot": s, "blend_shape": n, "index": i} for i, (s, n) in enumerate(
                                         (("blink", "Blink"), ("looking_up", "LookUp"), ("looking_down", "LookDown")))]}},
        },
        "face_fx": {
            "declared": True, "controller": lip["companion_controller"], "layer": "LZ_FaceVisemes", "fx_layer_set": True,
            "viseme_parameter": "Viseme",
            "states": [{"viseme_value": i, "label": facial.VISEME_LABELS[i], "shape": s} for i, s in enumerate(shapes)],
            # the real anatomy: companions carry 13 active visemes; sil and PP are absent (index -1) and reset by explicit zero states
            "companions": [{"mesh": m, "visemes": [{"viseme": s, "blend_shape_index": (-1 if i < 2 else i)} for i, s in enumerate(shapes)]}
                           for m in lip["companion_meshes"]],
        },
    }


def test_a_faithful_report_supports_the_declaration():
    d = _face()["descriptor"]
    assert facial.assembled_problems(d, _faithful_report(d)) == []
    cap = facial.assembled_capability(_faithful_report(d))
    assert cap["lip_sync"]["functional_binding"] is True and cap["lip_sync"]["companion_fx"] == "built" and cap["lip_sync"]["verified"] is False


def test_companions_may_lack_sil_and_pp_but_nothing_else():
    d = _face()["descriptor"]
    r = _faithful_report(d)
    assert [v["blend_shape_index"] for v in r["face_fx"]["companions"][0]["visemes"][:3]] == [-1, -1, 2]
    assert facial.assembled_problems(d, r) == []


def test_enabled_alone_is_not_positive_eye_evidence():
    only_flag = {"descriptor": {"lip_sync": {"mode": "Default"}, "eye_look": {"enabled": True}}}
    cap = facial.assembled_capability(only_flag)
    assert cap["eye_look"]["enabled"] is True and cap["eye_look"]["configured"] is False and cap["eye_look"]["status"] == "unknown"
    assert facial.assembled_capability(_faithful_report(_face()["descriptor"]))["eye_look"]["status"] == "configured"
    assert facial.assembled_capability({"descriptor": {"eye_look": {"enabled": False}}})["eye_look"]["status"] == "disabled"


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: r["descriptor"]["lip_sync"].update(mode="Default"), "lip_sync is 'Default'"),
    (lambda r: r["descriptor"]["lip_sync"].update(viseme_count=0, visemes=[]), "visemes bound"),
    (lambda r: r["descriptor"]["lip_sync"]["visemes"][3].update(blend_shape_index=-1), "index < 0"),
    (lambda r: r["descriptor"]["lip_sync"].update(mesh="Beeruz_TeethLower"), "viseme renderer"),
    (lambda r: r.pop("face_fx"), "no face_fx facts"),
    (lambda r: r["face_fx"].update(declared=False), "no face_fx facts"),
    (lambda r: r["face_fx"].update(fx_layer_set=False), "fx_layer_set"),
    (lambda r: r["face_fx"].update(controller="Assets/Other.controller"), "face_fx.controller"),
    (lambda r: r["face_fx"]["states"].pop(), "15 declared visemes"),
    (lambda r: r["face_fx"].update(viseme_parameter="Gesture"), "Viseme int parameter alone"),
    (lambda r: r["face_fx"].update(voice_parameter="Voice"), "Viseme int parameter alone"),
    (lambda r: r["face_fx"]["companions"][1]["visemes"][2].update(blend_shape_index=-1), "ACTIVE viseme"),
    (lambda r: r["face_fx"]["companions"].pop(), "companions built"),
    (lambda r: r["face_fx"]["companions"][0]["visemes"][5].update(blend_shape_index=-1), "ACTIVE viseme shape"),
    (lambda r: r["descriptor"]["eye_look"].update(enabled=False), "eye_look enabled=False"),
    (lambda r: r["descriptor"]["eye_look"].update(left_eye_bone="Head"), "eye bones"),
    (lambda r: r["descriptor"]["eye_look"].update(limits={"up": 1.0, "down": 1.0, "inner": 1.0, "outer": 1.0}), "eye limits"),
    (lambda r: r["descriptor"]["eye_look"]["eyelids"].update(configured=False), "eyelid blend shapes"),
    (lambda r: r["descriptor"]["eye_look"]["eyelids"]["blend_shapes"][0].update(index=-1), "eyelid blend shape is missing"),
])
def test_a_report_that_contradicts_the_declaration_is_rejected(mutate, needle):
    d = _face()["descriptor"]
    r = _faithful_report(d)
    mutate(r)
    found = facial.assembled_problems(d, r)
    assert found and any(needle in f for f in found), found


def test_a_historic_default_report_cannot_support_a_face_declaration():
    historic = {"descriptor": {"lip_sync": {"mode": "Default", "configured": True}, "eye_look": {"enabled": False}}}
    assert len(facial.assembled_problems(_face()["descriptor"], historic)) >= 3
    assert facial.assembled_problems(_load(PREDECESSOR)["descriptor"], historic) == [], "Default declared + Default built is consistent"


def test_the_cli_exits_nonzero_for_a_dropped_request_and_zero_for_the_successor(capsys):
    assert facial.main([str(FACE), "--require-lip-sync", "--require-eye-look"]) == 0
    assert facial.main([str(PREDECESSOR), "--require-lip-sync", "--require-eye-look"]) == 1
    assert facial.main([str(PREDECESSOR)]) == 0
    out = capsys.readouterr().out
    assert '"verified": false' in out


# ----------------------------------------------------------------------- the Unity sources (cannot be compiled on the host)

def _cs(path):
    return path.read_text(encoding="utf-8")


def _labels(text, anchor):
    block = text[text.index(anchor):]
    return re.findall(r'"([A-Za-z]{1,3})"', block[: block.index("}")])


def test_both_unity_sides_use_the_sdk_viseme_order():
    fx, rev = _cs(BRIDGE / "FaceFx.cs"), _cs(REVIEW / "AFReviewFace.cs")
    assert _labels(fx, "FaceVisemeLabels") == list(facial.VISEME_LABELS)
    assert _labels(rev, "VisemeLabels") == list(facial.VISEME_LABELS)
    assert [("vrc.v_" + lab.lower()) for lab in facial.VISEME_LABELS] == list(LORD_Z_SHAPES)


def test_the_fx_builder_uses_the_real_sdk_parameters_and_conditions():
    fx = _cs(BRIDGE / "FaceFx.cs")
    assert 'FaceVisemeParameter = "Viseme"' in fx and "FaceVoiceParameter" not in fx
    assert "AnimatorControllerParameterType.Int" in fx and "AnimatorControllerParameterType.Float" not in fx
    assert "AddAnyStateTransition" in fx and "AnimatorConditionMode.Equals" in fx
    assert "for (var i = 0; i < 15; i++)" in fx
    assert "BlendTree" not in fx.split("// WHAT THIS DOES NOT CLAIM")[1] and "AddParameter(FaceVoiceParameter" not in fx, "no Voice scaling is established"
    assert "if (!present[c][i]) continue;" in fx, "curves only for shapes the companion has"
    assert "index < 0 && i >= 2" in fx, "only sil/PP may be absent"
    assert 'clip.name = name' in fx and '"LZ_Face_Viseme_"' in fx and '"LZ_FaceVisemes"' in fx
    assert not re.search(r"MonoBehaviour|\[RuntimeInitializeOnLoadMethod\]|ScriptableObject", fx), "no script pretending to run in VRChat"


def test_the_fx_builder_rejects_instead_of_omitting():
    fx = _cs(BRIDGE / "FaceFx.cs")
    for refusal in ("lip sync companion mesh not found", "has no blend shape", "companion_controller (an", "needs mode",
                    "both need the FX layer", "already carries a", "no FX base animation layer"):
        assert refusal in fx, refusal
    assert fx.count("Errors.Add(") >= 7
    assert 'facts.Set("declared", false)' in fx, "an undeclared avatar is reported as such, not as an error"


def test_assembly_builds_the_face_layer_after_the_descriptor_and_correctives():
    asm = _cs(BRIDGE / "Assemble.cs")
    d, c, f, g = (asm.index(s) for s in ("ConfigureDescriptor(descriptor, root, manifest)", "BuildCorrectives(root", "BuildFaceFx(root, manifest, descriptor)", "BuildGestureLayer(root"))
    assert d < c < f < g
    assert 'report.Set("face_fx"' in asm


def test_the_bridge_keeps_configured_and_adds_functional_and_verified():
    desc, test, manifest = _cs(BRIDGE / "Descriptor.cs"), _cs(BRIDGE / "Test.cs"), _cs(BRIDGE / "Manifest.cs")
    assert 'facts.Set("functional_binding", false).Set("verified", false)' in desc and '.Set("functional_binding", true)' in desc
    assert "not a functional" in desc and "the eyes will not track" in desc
    for field in ("companion_meshes", "companion_controller"):
        assert field in manifest
    assert "FaceReadback(descriptor, facts);" in test and 'face_verified", false' in test
    readback = _cs(BRIDGE / "FaceFx.cs").split("private static void FaceReadback")[1]
    for fact in ("viseme_renderer", "viseme_names", "viseme_indices", "eye_left", "eye_right", "eye_bones_distinct", "eye_bones_bound", "eyelid_indices",
                 "eyelid_indices_valid", "eyelids_bound", "fx_layer_enabled", "fx_layer_default", "fx_controller", "fx_viseme_parameter", "fx_face_layer",
                 "fx_companion_meshes"):
        assert '"%s"' % fact in readback, fact


def test_the_review_face_op_is_emulation_refuses_unbound_features_and_restores():
    rev, cmd, rig, lc = _cs(REVIEW / "AFReviewFace.cs"), _cs(REVIEW / "AFReviewCommands.cs"), _cs(REVIEW / "AFReviewRig.cs"), _cs(REVIEW / "AFReviewLifecycle.cs")
    assert "EDITOR EMULATION" in rev and "NOT the VRChat runtime" in rev
    assert "cannot speak" in rev and "no usable automatic Eye Look" in rev and "no valid eyelid blend shapes" in rev
    assert 'case "face": FaceOp(op, res);' in cmd
    for field in ("viseme", "gaze", "amount", "blink"):
        assert re.search(r"\b%s\b" % field, cmd.split("public class CmdOp")[1].split("CmdFile")[0]), field
    assert "FaceLateUpdate();" in rig and rig.index("ApplyToggles();") < rig.index("FaceLateUpdate();") < rig.index("PollVariants();")
    assert lc.count("FaceLifecycleClear();") == 2, "dropped on teardown and on reset; RestoreNeutral restores the authored weights/eye bones"
    assert "restoredOk" in rev and "ResetBlendshapes(n)" in rev
    for cam in ('"Face close"', '"Eyes close"', '"Mouth close"'):
        assert cam in rig
    assert '"LZ_FaceVisemes"' in rev and "LZ_FaceVisemes" in _cs(BRIDGE / "FaceFx.cs"), "the review evaluates the controller the bridge generates"
    assert "LZ_Face_Viseme_" not in rev, "no clip is looked up by name"
    assert "n.AllMatch" in rev and "PrefabAssetOf" in rev, "bound to the exact identity and prefab"
    assert "faceVoice" not in rev and "voice" not in rev.split("using System;")[1].replace("Voice is microphone amplitude", ""), "no Voice amplitude is applied"


def test_the_face_bookmarks_do_not_replace_the_original_renderers():
    rev = _cs(REVIEW / "AFReviewFace.cs")
    assert "SetBlendShapeWeight" in rev and "localRotation" in rev
    assert not re.search(r"BakeMesh|new Mesh\(|sharedMesh\s*=(?!=)|Instantiate\(", rev), "weights and bones only; no diagnostic mesh"


# ----------------------------------------------------- the prefab itself (face_identity), from ACTUAL Unity serialization

GUID = "0123456789abcdef0123456789abcdef"


def _prefab(**over):
    """A serialized-prefab fixture in the shapes Unity really writes: YAML documents with m_GameObject owners, `{fileID: n}` references,
    packed little-endian int32 hex for eyelidsBlendshapes (copied from lord-beeruz.prefab: `2e0000002f00000030000000`), and a
    baseAnimationLayers list whose FX entry (type 5, as measured in lord-z.prefab) wraps its controller reference over two lines."""
    o = dict(lip="3", viseme_ref="300", left_ref="101", right_ref="102", lid_ref="300", eye_on="1", lid_type="2", lids="2e0000002f00000030000000",
             custom="1", fx_enabled="1", fx_default="0", fx_guid=GUID, names=LORD_Z_SHAPES, comment="")
    o.update(over)
    docs = [("1", "10", "m_Name: LeftEye"), ("4", "101", "m_GameObject: {fileID: 10}"),
            ("1", "11", "m_Name: RightEye"), ("4", "102", "m_GameObject: {fileID: 11}"),
            ("1", "12", "m_Name: Beeruz_Body"), ("137", "300", "m_GameObject: {fileID: 12}"),
            ("1", "13", "m_Name: Beeruz_Tongue"), ("137", "301", "m_GameObject: {fileID: 13}")]
    text = "".join("--- !u!%s &%s\n%s\n" % d for d in docs)
    text += "--- !u!114 &900\nMonoBehaviour:\n  lipSync: %s\n  VisemeSkinnedMesh: {fileID: %s}\n  enableEyeLook: %s\n  customEyeLookSettings:\n" % (o["lip"], o["viseme_ref"], o["eye_on"])
    text += "    leftEye: {fileID: %s}\n    rightEye: {fileID: %s}\n    eyelidType: %s\n    eyelidsSkinnedMesh: {fileID: %s}\n    eyelidsBlendshapes: %s\n" % (
        o["left_ref"], o["right_ref"], o["lid_type"], o["lid_ref"], o["lids"])
    text += "  customizeAnimationLayers: %s\n  baseAnimationLayers:\n" % o["custom"]
    for typ in (0, 2, 3, 4):
        text += "  - isEnabled: 1\n    type: %d\n    animatorController: {fileID: 0}\n    mask: {fileID: 0}\n    isDefault: 1\n" % typ
    text += "  - isEnabled: %s\n    type: 5\n    animatorController: {fileID: 9100000, guid: %s,\n      type: 2}\n    mask: {fileID: 0}\n    isDefault: %s\n" % (
        o["fx_enabled"], o["fx_guid"], o["fx_default"])
    text += "  specialAnimationLayers:\n  - isEnabled: 1\n    type: 6\n    animatorController: {fileID: 0}\n"
    text += "  VisemeBlendShapes:\n" + "".join("  - %s\n" % n for n in o["names"]) + "  unityVersion: \n" + o["comment"]
    return text


SERIALIZED = _prefab()


def _fi():
    import importlib
    return importlib.import_module("tools.af.unity_review.face_identity")


def test_packed_int_array_decodes_the_real_serialization_and_rejects_bad_ones():
    fi = _fi()
    assert fi.decode_int_array("2e0000002f00000030000000") == [46, 47, 48]
    assert fi.decode_int_array("") == []
    assert fi.decode_int_array("ffffffff2f00000030000000")[0] == -1
    for bad in ("2e00000", "zz000000", "2e0000002f000000300000"):
        with pytest.raises(ValueError):
            fi.decode_int_array(bad)


def test_the_real_serialized_prefab_text_verifies_and_each_defect_is_caught():
    fi = _fi()
    d = _face()["descriptor"]
    assert fi.verify_prefab_text(SERIALIZED, d, GUID) == []
    mutations = {
        "lipSync": _prefab(lip="0"),
        "VisemeBlendShapes": _prefab(names=LORD_Z_SHAPES[:10] + LORD_Z_SHAPES[11:]),
        "viseme renderer unbound": _prefab(viseme_ref="0"),
        "viseme renderer forged id": _prefab(viseme_ref="999"),
        "viseme renderer wrong target": _prefab(viseme_ref="301"),
        "enableEyeLook": _prefab(eye_on="0"),
        "leftEye unbound": _prefab(left_ref="0"),
        "leftEye forged id": _prefab(left_ref="999"),
        "eyes the same object": _prefab(right_ref="101"),
        "eyes swapped": _prefab(left_ref="102", right_ref="101"),
        "eyelid renderer forged": _prefab(lid_ref="999"),
        "eyelidType": _prefab(lid_type="0"),
        "eyelid array short": _prefab(lids="2e0000002f000000"),
        "eyelid negative": _prefab(lids="ffffffff2f00000030000000"),
        "eyelid duplicate": _prefab(lids="2e0000002e00000030000000"),
        "eyelid malformed": _prefab(lids="not-hex"),
        "FX other controller": _prefab(fx_guid="f" * 32),
        "FX default": _prefab(fx_default="1"),
        "FX disabled": _prefab(fx_enabled="0"),
        "customize": _prefab(custom="0"),
    }
    for key, text in mutations.items():
        assert fi.verify_prefab_text(text, d, GUID), key
    assert fi.verify_prefab_text(SERIALIZED, d, None), "a controller with no GUID on disk cannot be verified"


def test_a_guid_that_appears_only_in_a_comment_is_not_an_fx_binding():
    """The earlier text scan accepted the controller GUID anywhere in the file."""
    fi = _fi()
    d = _face()["descriptor"]
    forged = _prefab(fx_guid="e" * 32, comment="# controller: %s\n" % GUID)
    assert GUID in forged
    assert any("FX layer controller GUID" in p for p in fi.verify_prefab_text(forged, d, GUID))


def test_the_stripped_preview_prefab_is_refused_by_the_face_verifier():
    stripped = "  lipSync: 0\n  VisemeSkinnedMesh: {fileID: 0}\n  VisemeBlendShapes: []\n  enableEyeLook: 0\n    leftEye: {fileID: 0}\n    rightEye: {fileID: 0}\n    eyelidsBlendshapes: \n  customizeAnimationLayers: 0\n"
    assert len(_fi().verify_prefab_text(stripped, _face()["descriptor"], "0" * 32)) >= 6, "the preview prefab fails the preflight"


def test_the_review_is_parameterized_by_ONE_identity_not_independent_values():
    editor = _cs(REVIEW.parent / "Editor" / "AFReviewEditor.cs")
    insp = _cs(REVIEW.parent / "Editor" / "AFReviewInspect.cs")
    assert "-afReviewIdentity" in editor
    for gone in ("-afReviewPrefab", "-afReviewScene"):
        assert gone not in editor and gone not in insp, "a second argument could disagree with the identity"
    assert "const string PrefabPath" not in editor and "const string PrefabPath" not in insp
    assert "public static string PrefabPath { get { return Config.prefab; } }" in editor
    assert "Builder.PrefabPath" in insp and "Builder.Config.imported_fbx" in insp
    assert editor.count("Builder.IdentityPath") + editor.count("IdentityPath)") >= 3
    assert 'AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/AFReview/Data/identity.json")' not in editor
    launch = (REPO / "tools" / "af" / "unity_review" / "open_gui.py").read_text(encoding="utf-8")
    assert "AF_REVIEW_IDENTITY" in launch and "AF_REVIEW_PREFAB" not in launch and "AF_REVIEW_SCENE" not in launch
    out = _fi()
    assert "-afReviewPrefab" not in open(out.__file__, encoding="utf-8").read().split("launch_args")[1].split("}")[0]


@pytest.mark.record_not_live
def test_a_green_identity_beside_a_different_displayed_prefab_is_refused():
    """record_not_live: a MATCH row (hashes of the bound files) says nothing about which prefab the scene instance came from."""
    rev = _cs(REVIEW / "AFReviewFace.cs")
    guard = rev.split("string FaceGuard(Inst n)")[1].split("Inst FaceTarget")[0]
    assert "AllMatch" in guard and "AFReviewProvenance.Check(n.go, want" in guard and "AFIdentity.Data.prefab" in guard
    op = rev.split("void FaceOp(CmdOp op, CmdResult res)")[1]
    assert op.index("FaceGuard(n)") < op.index("new FaceRequest()") < op.index("// ---- commit"), "refused before any state is parsed or committed"
    # and the record-side reader refuses the same lie: identityMatch true, prefab not the expected one
    import importlib
    fo = importlib.import_module("tools.af.unity_review.face_ops")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        rec = {"schema": "af-review-face/1", "kind": "EDITOR EMULATION ...", "request": "viseme=aa", "prefabAsset": "Assets/AvatarFactory/lord-z-arm-v4/lord-z-arm-v4.prefab",
               "identityMatch": True, "problems": [], "lipSyncBound": True}
        (Path(tmp) / "a.json").write_text(json.dumps(rec), encoding="utf-8")
        found = fo.check_records(tmp, "Assets/AvatarFactory/lord-z-arm-v4-face/lord-z-arm-v4-face.prefab")
        assert found and "is not the expected" in found[0]
        rec["prefabAsset"] = "Assets/AvatarFactory/lord-z-arm-v4-face/lord-z-arm-v4-face.prefab"
        (Path(tmp) / "a.json").write_text(json.dumps(rec), encoding="utf-8")
        assert fo.check_records(tmp, rec["prefabAsset"]) == []


def test_the_face_request_is_atomic_and_reset_is_cross_target():
    rev = _cs(REVIEW / "AFReviewFace.cs")
    op = rev.split("void FaceOp(CmdOp op, CmdResult res)")[1].split("void WriteFace")[0]
    validate, commit = op.split("// ---- commit")
    for state in ("faceViseme", "faceActive", "faceGaze", "faceBlink", "faceInstId", "faceBind"):
        assert not re.search(r"%s = " % state, validate), "state assigned before the whole request validated: " + state
    assert "unknown gaze" in validate and "no valid eyelid blend shapes" in validate and "cannot speak" in validate
    assert "FaceResetActive(res)" in validate and "FaceResetActive(res)" in commit, "the previously posed target is restored for a reset AND for a target switch"
    assert "FaceReset(n, faceBind)" in commit, "a failed graph start restores instead of leaving a half-applied request"


def test_the_companions_come_from_a_real_animator_evaluation_not_assigned_weights():
    rev = _cs(REVIEW / "AFReviewFace.cs")
    for needle in ("PlayableGraph.Create", "AnimatorControllerPlayable.Create", "SetInteger(\"Viseme\"", "faceGraph.Evaluate", "IsInTransition",
                   "GetCurrentAnimatorClipInfo", "GetBlendShapeWeight(idx)", "FxUsable", "faceGraph.Destroy()"):
        assert needle in rev, needle
    assert "anyStateTransitions" not in rev and "AnimationUtility" not in rev and "GetCurveBindings" not in rev, "no hand-walk of the controller graph"
    companion_apply = rev.split("void ApplyManual")[1].split("FaceReport NewReport")[0]
    assert "Companions(" not in companion_apply and "companion" not in companion_apply.lower().replace("companions are not touched", ""), "companions are never assigned by hand"
    assert "FaceEvaluate();" in _cs(REVIEW / "AFReviewRig.cs") and "FaceDrop" in rev and "FaceGraphStop" in rev.split("void FaceDrop")[1].split("\n")[0]
    assert "animatorUntouched" in rev
    for honest in ("NOT the VRChat runtime", "MANUAL emulation", "Unity's Animator, not"):
        assert honest in rev or honest in rev.replace("Unity's Animator, not\n//     VRChat", "Unity's Animator, not"), honest


def test_the_face_bookmarks_do_not_replace_the_original_renderers_():
    rev = _cs(REVIEW / "AFReviewFace.cs")
    assert "SetBlendShapeWeight" in rev and "localRotation" in rev
    assert not re.search(r"BakeMesh|new Mesh\(|sharedMesh\s*=(?!=)|Instantiate\(", rev), "weights and bones only; no diagnostic mesh"


def test_a_failed_live_readback_keeps_its_record_resets_and_still_errors():
    rev = _cs(REVIEW / "AFReviewFace.cs")
    op = rev.split("void FaceOp(CmdOp op, CmdResult res)")[1].split("void WriteFace")[0]
    fail = op.split("if (rep.problems.Count > 0)")[1].split("res.notes.Add")[0]
    assert fail.index("REQUEST FAILED - state was reset") < fail.index("WriteFace(op, rep, res)") < fail.index("FaceReset(n, faceBind)") < fail.index("FaceDrop()") < fail.index("throw new Exception")
    assert "not a pass" in fail and "-reset-after-failure" in fail and "RESTORE ALSO FAILED" in fail


def test_identity_statement_calls_the_scan_a_preflight_and_review_cmd_has_no_voice():
    fi = (REPO / "tools" / "af" / "unity_review" / "face_identity.py").read_text(encoding="utf-8")
    stmt = [ln for ln in fi.splitlines() if '"statement"' in ln][0]
    assert "PREFLIGHT" in stmt and "descriptor + FX verified" not in stmt
    assert "voice" not in (REPO / "tools" / "af" / "unity_review" / "review_cmd.py").read_text(encoding="utf-8").lower()


# ------------------------------------------------- instance provenance that survives Play Mode (AFReviewProvenance.cs)

def test_the_guard_does_not_rest_on_the_play_mode_prefab_connection():
    rev = _cs(REVIEW / "AFReviewFace.cs")
    guard = rev.split("string FaceGuard(Inst n)")[1].split("Inst FaceTarget")[0]
    assert "AFReviewProvenance.Check(n.go" in guard and "AllMatch" in guard
    assert "PrefabAssetOf(n)" not in guard, "GetCorrespondingObjectFromSource is null in Play Mode and is not the proof"


def test_provenance_is_captured_in_edit_mode_and_compared_live_against_the_asset_fail_closed():
    prov = _cs(REVIEW / "AFReviewProvenance.cs")
    editor = _cs(REVIEW.parent / "Editor" / "AFReviewEditor.cs")
    assert "AFReviewProvenance.Capture(inst, PrefabPath" in editor and editor.index("InstantiatePrefab") < editor.index("AFReviewProvenance.Capture")
    check = prov.split("public static string Check(")[1]
    for refusal in ("no edit-mode provenance record", "was built from '", "bound prefab file is now", "live prefab connection", "cannot be loaded",
                    "differs structurally", "no longer matches the fingerprint captured in edit mode", "names no prefab"):
        assert refusal in check, refusal
    assert "LoadAssetAtPath<GameObject>(want)" in check and "Describe(instance)" in check and "Describe(asset)" in check, "live vs the bound asset, not a path assertion"
    assert "return null;" in check and check.count("return null;") == 1, "one success path"
    describe = prov.split("public static string Describe(")[1].split("public static string Hash")[0]
    for part in ("SkinnedMeshRenderer", "sharedMesh", "sharedMaterials", "an.avatar", "VisemeSkinnedMesh", "VisemeBlendShapes", "leftEye", "rightEye", "eyelidsSkinnedMesh",
                 "eyelidsBlendshapes", "baseAnimationLayers", "animatorController", "isEnabled", "isDefault", "RelPath(root"):
        assert part in describe, part
    assert not re.search(r"\.(position|rotation|localPosition|localRotation|eulerAngles|lossyScale)", describe), "structural only: a posed instance must still match"


@pytest.mark.record_not_live
def test_a_serialized_path_assertion_alone_never_proves_the_instance():
    """record_not_live: a provenance component naming the right prefab is a record; the live structure must still equal the bound asset's."""
    prov = _cs(REVIEW / "AFReviewProvenance.cs")
    check = prov.split("public static string Check(")[1]
    assert check.index("was built from '") < check.index("Describe(instance)") < check.index("differs structurally") < check.index("return null;")


def test_the_current_label_names_the_successor_candidate_not_a_historical_reference():
    rig = _cs(REVIEW / "AFReviewRig.cs")
    assert 'AFIdentity.Data.lineage != "lord-z-arm-v4"' in rig and '"current (assembled candidate "' in rig


def test_records_report_the_source_path_only_after_the_proof_and_keep_the_connection_fact():
    rev = _cs(REVIEW / "AFReviewFace.cs")
    rep = rev.split("FaceReport NewReport(")[1].split("return rep;")[0]
    assert rep.index("AFReviewProvenance.Check(") < rep.index('rep.prefabAsset = proof == null ? bound : "(UNPROVEN:')
    assert "provenanceMethod" in rep and "prefabConnection = AFReviewProvenance.ConnectionFact" in rep and "PrefabAssetOf" not in rep
    assert "Unity drops the prefab connection in Play Mode" in _cs(REVIEW / "AFReviewProvenance.cs")


def test_the_fingerprint_binds_bones_gaze_and_refuses_foreign_references_and_missing_hashes():
    prov = _cs(REVIEW / "AFReviewProvenance.cs")
    describe = prov.split("public static string Describe(")[1].split("public static string Hash")[0]
    for part in ("rootBone=", "s.bones.Select(b => RelPath(root, b))", "eyesLookingStraight", "eyesLookingUp", "eyesLookingDown", "eyesLookingLeft", "eyesLookingRight",
                 "eyeMovement", "confidence", "excitement"):
        assert part in describe, part
    assert "lies outside the candidate root" in prov and "throw new InvalidOperationException" in prov
    check = prov.split("public static string Check(")[1]
    assert "the comparison cannot be skipped" in check and "structure cannot be described" in check
    assert check.index("the comparison cannot be skipped") < check.index("differs structurally")
    assert "unavailable; refusing to capture" in prov
    assert "position" not in describe.lower() and "localRotation" not in describe, "pose transforms stay excluded"


# ------------------------------------------------------------ review view-state transitions (static; root proves live in Unity)

def test_view_mode_transitions_clear_stale_material_slot_property_blocks():
    """STATIC source check only: Unity is not run on the host. The live proof is: Lit + bump OFF -> Flat/Smooth -> original Lit must show the
    flat clay / original textured state (root runs it)."""
    views = _cs(REVIEW / "AFReviewViews.cs")
    apply = views.split("void ApplyViewState(Inst n)")[1].split("// ------------------------------------------------------------ BUMP")[0]
    clear = views.split("static void ClearSlotBlocks(SkinnedMeshRenderer s)")[1].split("}")[0]
    assert "SetPropertyBlock(null, i)" in clear and "sharedMaterials.Length" in clear
    loop = apply.split("foreach (var s in n.smrs)")[1]
    # the slot blocks are cleared BEFORE either branch (lit restoration or the mode block), on every transition
    assert loop.index("ClearSlotBlocks(s);") < loop.index("if (n.mode == 0 && !n.texOff && !n.wire)") < loop.index("s.SetPropertyBlock(mpb);")
    # lit path: renderer block cleared, then bump applied afresh from n.bump (bump 0 = original lit: ApplyBump clears every slot and returns)
    assert "s.SetPropertyBlock(null); ApplyBump(n, s); continue;" in loop
    bump = views.split("void ApplyBump(Inst n, SkinnedMeshRenderer s)")[1].split("public string BumpReport")[0]
    assert bump.index("s.SetPropertyBlock(null, i);") < bump.index("if (n.bump == 0 || m == null) continue;")
    # authored materials/assets are not written
    assert not re.search(r"\.sharedMaterial(s)?\s*=|SetTexture\(.*\bm\.|AssetDatabase\.(Create|Save|Import|Delete)", apply + bump)
