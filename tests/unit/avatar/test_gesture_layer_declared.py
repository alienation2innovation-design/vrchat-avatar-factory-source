"""`rig.gesture_layer`: a custom Gesture playable layer is DECLARED in the manifest, never improvised.

The SDK Fist gesture (proxy_hands_fist) is a partial curl on any Humanoid. The standard-avatar alternative to widening
Humanoid finger limits is an avatar-level Gesture layer carrying this model's own Fist muscle values against the DEFAULT
limits. The bridge (`unity/bridge/GestureLayer.cs`) copies the SDK controller, swaps ONE named state's clip for an authored
copy, and points the descriptor's Gesture slot at the copy. These tests pin the declaration contract; what VRChat does with
the layer is runtime-only and nothing here pretends otherwise.
"""
import copy
import json
import re
from pathlib import Path

import pytest

jsonschema = pytest.importorskip("jsonschema")

REPO = Path(__file__).resolve().parents[3]
SCHEMA = json.loads((REPO / "schema" / "avatar-build-manifest-0.1.0.schema.json").read_text(encoding="utf-8"))
GESTURE = REPO / "manifests" / "lord-z-arm-v4-gesture.json"
BRIDGE = REPO / "unity" / "bridge"
FINGER_MUSCLE = re.compile(r"^(Left|Right) (Index|Middle|Ring|Little) [123] Stretched$")

#: lineages whose bytes are immutable: they must never declare a custom gesture layer
MUST_HAVE_NO_GESTURE_LAYER = {"lord-z-arm-v4", "lord-z-arm-v4-audit", "lord-z-arm-v4-b", "lord-z-arm-v4-c", "lord-z-arm-v4-d"}
ALLOWED = {"lord-z-arm-v4-gesture"}


def _load():
    if not GESTURE.exists():
        pytest.skip("gesture experiment manifest absent")
    return json.loads(GESTURE.read_text(encoding="utf-8"))


def _errors(m):
    return sorted(e.message for e in jsonschema.Draft202012Validator(SCHEMA).iter_errors(m))


def test_the_gesture_manifest_is_schema_valid():
    assert _errors(_load()) == []


def test_only_declared_manifests_carry_a_gesture_layer_and_approved_lineages_never_do():
    offenders = []
    for p in sorted((REPO / "manifests").glob("*.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        aid = m["avatar"]["id"]
        has = bool((m.get("rig") or {}).get("gesture_layer"))
        if has and aid not in ALLOWED:
            offenders.append(aid)
        if aid in MUST_HAVE_NO_GESTURE_LAYER:
            assert not has, f"{aid} is approved/immutable and must not declare a gesture layer"
    assert not offenders, offenders


def test_the_experiment_keeps_default_humanoid_limits():
    """The point of the layer is to NOT widen limits: tracking, Idle and Rock keep the default behaviour."""
    m = _load()
    assert not (m["rig"].get("human_limits") or []), "gesture lineage must ship Unity's default limits"


def test_the_override_is_fist_only_finger_stretched_only_and_finite():
    gl = _load()["rig"]["gesture_layer"]
    assert [o["state"] for o in gl["overrides"]] == ["Fist"]
    ov = gl["overrides"][0]
    assert not ov["clip_name"].lower().startswith("proxy_"), "an authored clip never borrows a proxy_* name"
    names = [x["name"] for x in ov["muscles"]]
    assert len(names) == len(set(names)), "a muscle is authored once"
    for x in ov["muscles"]:
        assert FINGER_MUSCLE.match(x["name"]), f"{x['name']}: only Index..Little Stretched (Spread and Thumb stay the SDK's)"
        assert -3.0 <= x["value"] <= 3.0
    # both hands, four fingers, three joints
    assert len(names) == 2 * 4 * 3
    assert (ov.get("why") or "").strip() and (gl.get("why") or "").strip()


def test_proximal_and_intermediate_flex_at_least_as_much_as_the_sdk_fist():
    """Negative Stretched = flexion. Joints 1 and 2 (the ones the SDK Fist under-curls) may only CURL more than the SDK Fist.
    The distal joint is authored to the measured pad contact and may sit either side of the SDK value."""
    sdk = REPO / "builds/_work/arm-v4-lanes/unity-audit/project/Packages/com.vrchat.avatars/Samples/AV3 Demo Assets/Animation/ProxyAnim/proxy_hands_fist.anim"
    if not sdk.exists():
        pytest.skip("SDK sample clip not present in this checkout")
    text = sdk.read_text(encoding="utf-8")
    sdk_vals = {}
    for block in re.split(r"\n  - curve:", text)[1:]:
        a = re.search(r"attribute: (.+)", block)
        v = re.search(r"value: ([-0-9.eE]+)", block)
        if a and v:
            sdk_vals[a.group(1).strip()] = float(v.group(1))
    for x in _load()["rig"]["gesture_layer"]["overrides"][0]["muscles"]:
        side, finger, j, _ = x["name"].split()
        key = f"{side}Hand.{finger}.{j} Stretched"
        assert key in sdk_vals, f"{key} is not a curve of proxy_hands_fist (only existing curves are rewritten)"
        if j in ("1", "2"):
            assert x["value"] <= sdk_vals[key] + 1e-6, f"{x['name']} {x['value']} extends past the SDK Fist {sdk_vals[key]}"


@pytest.mark.parametrize("mutate,needle", [
    (lambda g: g["overrides"][0]["muscles"][0].update(name="Left Hand Down-Up"), "does not match"),
    (lambda g: g["overrides"][0]["muscles"][0].update(name="Left Index 4 Stretched"), "does not match"),
    (lambda g: g["overrides"][0]["muscles"][0].update(value=9), "greater than the maximum"),
    (lambda g: g["overrides"][0].update(clip_name="1bad"), "does not match"),
    (lambda g: g["overrides"].clear(), "should be non-empty"),
    (lambda g: g.update(extra=1), "Additional properties"),
    (lambda g: g.pop("output_folder"), "required property"),
    (lambda g: g.update(output_folder="Packages/x"), "does not match"),
])
def test_the_schema_refuses_a_malformed_declaration(mutate, needle):
    m = copy.deepcopy(_load())
    mutate(m["rig"]["gesture_layer"])
    errs = _errors(m)
    assert errs and any(needle in e for e in errs), errs


def test_the_bridge_reads_exactly_the_keys_the_schema_declares():
    """Manifest.cs (JsonUtility) drops an unknown key silently; the C# class fields must equal the schema properties."""
    src = (BRIDGE / "Manifest.cs").read_text(encoding="utf-8")
    props = SCHEMA["properties"]["rig"]["properties"]["gesture_layer"]["properties"]
    for cls, keys in (("MGestureLayer", set(props)),
                      ("MGestureOverride", set(props["overrides"]["items"]["properties"])),
                      ("MGestureMuscle", set(props["overrides"]["items"]["properties"]["muscles"]["items"]["properties"]))):
        body = re.search(r"class %s\s*\{(.*?)\n    \}" % cls, src, re.S)
        assert body, cls
        fields = set(re.findall(r"public [\w\[\]]+ (\w+);", body.group(1)))
        assert fields == keys, (cls, fields ^ keys)
    assert re.search(r"public MGestureLayer gesture_layer;", src)


def test_assemble_calls_the_gesture_builder_after_the_descriptor_and_before_the_pipeline_manager():
    asm = (BRIDGE / "Assemble.cs").read_text(encoding="utf-8")
    i_desc = asm.index("ConfigureDescriptor(descriptor, root, manifest)")
    i_gest = asm.index("BuildGestureLayer(root, manifest, descriptor)")
    i_pipe = asm.index("var pipeline = root.GetComponent<PipelineManager>()")
    assert i_desc < i_gest < i_pipe


def test_the_builder_is_narrow():
    """Static contract of GestureLayer.cs: declared-only, copy-not-edit, Gesture slot only, no FX, no proxy names."""
    src = (BRIDGE / "GestureLayer.cs").read_text(encoding="utf-8")
    assert "if (spec == null) return facts.Set(\"declared\", false);" in src, "not declared -> nothing happens"
    assert "AssetDatabase.CopyAsset(spec.base_controller" in src, "the SDK controller is COPIED, never edited in place"
    assert "AnimLayerType.Gesture" in src and "AnimLayerType.FX" not in src.split("EnsureDescriptorLayerArrays(VRCAvatarDescriptor")[0].split("private static JsonObj BuildGestureLayer")[1], \
        "only the Gesture slot is pointed at the copy"
    assert "proxy_" in src
    assert "only existing curves are rewritten" in src
    assert "Object.Instantiate(source)" in src, "the authored clip is a copy of the SDK clip"


def test_the_assemble_record_reports_the_layer_it_built():
    rep = REPO / "builds" / "_avatar" / "lord-z-arm-v4-gesture" / "assemble-report.json"
    if not rep.exists():
        pytest.skip("no assemble record in this checkout (builds/ is not committed)")
    r = json.loads(rep.read_text(encoding="utf-8"))
    g = r["gesture_layer"]
    assert g["declared"] is True and g["gesture_layer_set"] is True and g["customize_animation_layers"] is True
    declared = _load()["rig"]["gesture_layer"]
    assert g["base_controller"] == declared["base_controller"]
    assert g["controller"].endswith("_Gesture.controller")
    assert any(o["state"] == "Fist" for o in g["overrides"])
    import hashlib
    proj = REPO / "builds/_work/arm-v4-lanes/unity-audit/project"
    for f in g["files"]:
        p = proj / f["asset"]
        if p.exists():
            assert hashlib.sha256(p.read_bytes()).hexdigest() == f["sha256"], f["asset"]
