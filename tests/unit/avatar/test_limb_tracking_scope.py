"""The DIAGNOSTIC `limb_tracking` scope (2026-11-20, Codex review R2): the wrist / controller and crouch / stand questions get a scope that can ask them.

It observes; it accepts nothing.  `motion` and `release` stay refused under a diagnostic local-test exception and keep needing PASSING limb evidence.  Through the real
gate on its own miniature tree: the scope refuses without a declaration, with a custom body layer, with unreadable layers, and with missing or stale limb measurements; a
measured FAIL is disclosed as a known defect instead (observing a failing limb is what the scope is for).  None of this is a runtime verdict."""
import json

import pytest

from factory.avatar import humantest
from factory.avatar import local_test_exception as L
from tests.unit.avatar.test_human_test_gate import _bind_reports, _certify, _refusal_text, _write, tree  # noqa: F401
from tests.unit.avatar.test_limb_reference_gate import _leg_record, _measured_stance, _set_meta, _show_record  # noqa: F401
from tests.unit.limbs.test_reference_pose_audit import _meta, _world

PREFAB = "Assets/AvatarFactory/av/av.prefab"
BASE_GUID = "1" * 32
CTRL_GUID = "2" * 32


def _override(path, value="", ref="fileID: 0"):
    return "    - target: {fileID: 1, guid: %s, type: 3}\n      propertyPath: %s\n      value: %s\n      objectReference: {%s}\n" % (BASE_GUID, path, value, ref)


def _prefabs(tree, *, base_default=1, gesture_controller=False, inline=False, descriptor=True):  # noqa: F811
    """a runtime prefab that is a variant of an authored prefab, as the ship chain writes them: the layer settings are overrides in the variant"""
    d = tree["project"] / "Assets" / "AvatarFactory" / "av"
    inner = "%YAML 1.1\n--- !u!114 &1\nMonoBehaviour:\n"
    if descriptor:
        inner += "  customizeAnimationLayers: 0\n" + ("  baseAnimationLayers:\n  - isEnabled: 0\n    type: 0\n" if inline else "  baseAnimationLayers: []\n") + "  specialAnimationLayers: []\n"
    _write(d / "base.prefab", inner.encode("utf-8"))
    _write(d / "base.prefab.meta", ("fileFormatVersion: 2\nguid: %s\n" % BASE_GUID).encode("utf-8"))
    mods = _override("customizeAnimationLayers", "1") + _override("baseAnimationLayers.Array.size", "5")
    for i, t in enumerate((0, 2, 3, 4, 5)):
        if i:
            mods += _override("baseAnimationLayers.Array.data[%d].type" % i, str(t))
        if t != 5:
            mods += _override("baseAnimationLayers.Array.data[%d].isDefault" % i, str(base_default if t == 0 else 1))
    mods += _override("baseAnimationLayers.Array.data[4].animatorController", "", "fileID: 9100000, guid: %s, type: 2" % CTRL_GUID)        # FX: custom, and allowed
    if gesture_controller:
        mods += _override("baseAnimationLayers.Array.data[2].animatorController", "", "fileID: 9100000, guid: %s, type: 2" % CTRL_GUID)
    text = "%YAML 1.1\n--- !u!1001 &2\nPrefabInstance:\n  m_Modification:\n    m_Modifications:\n" + mods + "  m_SourcePrefab: {fileID: 100100000, guid: " + BASE_GUID + ", type: 3}\n"
    _write(tree["project"] / PREFAB, text.encode("utf-8"))
    _write(tree["project"] / (PREFAB + ".meta"), b"fileFormatVersion: 2\nguid: 33333333333333333333333333333333\n")


def _declare(tree, decl=None):  # noqa: F811
    _write(tree["root"] / humantest.RUNTIME_DIAGNOSTICS_DIR / "av.json",
           {"schema": "af-runtime-diagnostics/1", "avatar_id": "av", "diagnostics": {"limb_tracking": decl if decl is not None else {"owner": "vrchat_default_body_layers"}}})


def _ready_tree(tree):  # noqa: F811
    _prefabs(tree)
    _declare(tree)
    _leg_record(tree, ok=True)
    return tree


def _scope(v):
    return [r for r in v["refusals"] if "limb_tracking" in r or "UNVERIFIED for this import" in r or "knee" in r or "reference pose" in r]


def test_the_scope_is_diagnostic_observes_only_and_says_so():
    spec = humantest.FEATURES["limb_tracking"]
    assert spec["diagnostic"] is True and spec["requires_motion_green"] is False and spec["requires_runtime"] == ("limb_tracking",)
    assert spec["requires_limb_measured"] == ("reference_pose", "leg_direction", "leg_reference", "leg_stance", "skin_showthrough") and "requires_limb_reference" not in spec
    assert "nothing about the wrists, the crouch or the body's motion is accepted or certified" in spec["question"]
    assert "NOT a fail" in spec["fails_when"]
    joined = " ".join(spec["collect"]).lower()
    assert "limb_tracking_session.py" in joined and "questbridge" in joined and "video, not screenshots" in joined and "palms down" in joined and "crouch" in joined and "quit vrchat" in joined
    for strict in ("motion", "release"):                                   # the judging scopes are untouched
        assert humantest.FEATURES[strict]["requires_limb_reference"] == ("reference_pose", "leg_direction", "leg_reference", "leg_stance", "skin_showthrough") and humantest.FEATURES[strict]["requires_motion_green"] is True


def test_a_declared_default_layer_candidate_with_current_measurements_has_no_scope_refusal(tree):  # noqa: F811
    v = _certify(_ready_tree(tree), feature="limb_tracking")
    assert not _scope(v), v["refusals"]
    assert v["receipt"]["limb_reference"]["reference_pose"]["state"] == "PASS" and v["receipt"]["limb_reference"]["leg_direction"]["state"] == "PASS"
    text = humantest.instruction(v["receipt"])
    assert "DIAGNOSTIC" in text["scope"] and "not motion acceptance" in text["scope"]


def test_without_a_declaration_for_this_candidate_it_refuses(tree):  # noqa: F811
    _prefabs(tree)
    _leg_record(tree, ok=True)
    assert "no runtime-diagnostics declaration" in _refusal_text(_certify(tree, feature="limb_tracking"))
    _declare(tree, {})
    assert "names nothing to verify" in _refusal_text(_certify(tree, feature="limb_tracking"))


def test_a_custom_body_layer_refuses_and_a_custom_fx_layer_does_not(tree):  # noqa: F811
    _ready_tree(tree)
    assert not _scope(_certify(tree, feature="limb_tracking"))            # FX is custom in every case here
    _prefabs(tree, base_default=0)
    assert "the Base layer (base[0]) is not VRChat's default" in _refusal_text(_certify(tree, feature="limb_tracking"))
    _prefabs(tree, gesture_controller=True)
    assert "the Gesture layer (base[2]) is not VRChat's default" in _refusal_text(_certify(tree, feature="limb_tracking"))


def test_layers_that_cannot_be_read_are_unverified_and_refuse(tree):  # noqa: F811
    _ready_tree(tree)
    _prefabs(tree, inline=True)
    assert "could not be read" in _refusal_text(_certify(tree, feature="limb_tracking"))
    _prefabs(tree, descriptor=False)
    v = _certify(tree, feature="limb_tracking")
    assert "could not be read" in _refusal_text(v) and "UNVERIFIED" in _refusal_text(v)
    (tree["project"] / PREFAB).unlink()
    assert "could not be read" in _refusal_text(_certify(tree, feature="limb_tracking"))


def test_missing_stale_and_unbound_knee_measurements_refuse(tree):  # noqa: F811
    _prefabs(tree)
    _declare(tree)
    v = _certify(tree, feature="limb_tracking")                             # no record at all
    assert v["result"] == humantest.NOT_READY and "signed knee direction is UNVERIFIED for this import" in _refusal_text(v)
    _leg_record(tree, ok=True, bound=False)
    assert "does not name the import" in _refusal_text(_certify(tree, feature="limb_tracking"))
    _leg_record(tree, ok=True)
    assert not _scope(_certify(tree, feature="limb_tracking"))
    _write(tree["assets"] / "Source" / "av.fbx.meta", _meta(_world(knee_z=0.03)).encode("utf-8"))      # the reference changed after the record was made
    _bind_reports(tree["root"], tree["manifest"], tree["evidence"])
    assert "another import" in _refusal_text(_certify(tree, feature="limb_tracking"))


def test_an_unreadable_reference_pose_refuses(tree):  # noqa: F811
    _ready_tree(tree)
    _set_meta(tree, "fileFormatVersion: 2\nguid: 00000000000000000000000000000000\n")
    _leg_record(tree, ok=True)
    v = _certify(tree, feature="limb_tracking")
    assert v["result"] == humantest.NOT_READY and "Humanoid reference pose is UNVERIFIED for this import" in _refusal_text(v)


def test_a_measured_failure_is_disclosed_not_refused_here_and_still_refuses_motion(tree):  # noqa: F811
    _ready_tree(tree)
    _leg_record(tree, ok=False, problems=["pose lsit: Left knee points backward (-41 mm) at 62 degrees of flexion"])
    v = _certify(tree, feature="limb_tracking")
    assert not _scope(v), v["refusals"]
    assert [d for d in v["receipt"]["known_defects"] if d["defect"] == "limb_reference:leg_direction" and d["state"] == "FAIL" and "knee points backward" in d["why"]]
    for strict in ("motion", "release"):
        assert "signed knee direction failed" in _refusal_text(_certify(tree, feature=strict))


def test_under_a_diagnostic_exception_motion_and_release_stay_refused_and_this_scope_is_not_named(tree, monkeypatch):  # noqa: F811
    _ready_tree(tree)
    monkeypatch.setattr(L, "active_for", lambda repo_root, avatar_id: True)
    monkeypatch.setattr(L, "check", lambda *a, **k: None)
    for strict in ("motion", "release"):
        assert "can never support release acceptance or a motion judgement" in _refusal_text(_certify(tree, feature=strict))
    v = _certify(tree, feature="limb_tracking")
    assert "motion judgement" not in _refusal_text(v) and v["receipt"]["diagnostic_exception"]["active"] is True
    assert "LIVE_SERVER" in _refusal_text(_certify(tree, feature="limb_tracking", environment=humantest.LIVE_SERVER))


def test_the_real_candidates_declare_the_scope_for_themselves():
    from pathlib import Path
    root = Path(__file__).resolve().parents[3]
    for tag in ("z4p", "z4q"):
        doc = json.loads((root / humantest.RUNTIME_DIAGNOSTICS_DIR / ("lord-z-ship-%s.json" % tag)).read_text(encoding="utf-8"))
        assert doc["avatar_id"] == "lord-z-ship-" + tag and doc["diagnostics"]["limb_tracking"]["owner"] == "vrchat_default_body_layers"


def test_a_backward_reference_knee_is_disclosed_to_the_observer_and_refuses_motion_and_release(tree):  # noqa: F811
    """2026-11-20: z4q's stored reference pose had both knees 24.7 mm BEHIND the hip-ankle line, recorded as a REVIEW note nothing judged, while the wearer reported bowed
    legs, a splayed crouch and sideways ankles.  VRChat documents a forward knee bend as a requirement of its solver: the gate now judges it (sign and dominance only)."""
    _ready_tree(tree)
    assert _certify(tree, feature="limb_tracking")["receipt"]["limb_reference"]["leg_reference"]["state"] == "PASS"          # passing control: the fixture's knee is forward
    for strict in ("motion", "release"):
        assert "rig guidance for the legs" not in _refusal_text(_certify(tree, feature=strict))
    _set_meta(tree, _meta(_world(knee_z=-0.02)))                                                                             # the same rig with the knee behind the line
    _leg_record(tree, ok=True)
    v = _certify(tree, feature="limb_tracking")
    assert not _scope(v), v["refusals"]                                                                                      # observing it is what the scope is for
    assert [d for d in v["receipt"]["known_defects"] if d["defect"] == "limb_reference:leg_reference" and d["state"] == "FAIL" and "BACKWARD" in d["why"]]
    for strict in ("motion", "release"):
        text = _refusal_text(_certify(tree, feature=strict))
        assert "departs from VRChat's rig guidance for the legs as the factory reads it" in text and "BACKWARD" in text and "not a demonstrated cause" in text


def test_measured_skin_through_cloth_is_disclosed_to_the_observer_and_a_missing_measurement_refuses(tree):  # noqa: F811
    _ready_tree(tree)
    _show_record(tree, status="FAIL")
    v = _certify(tree, feature="limb_tracking")
    assert [d for d in v["receipt"].get("known_defects", []) if d["defect"] == "limb_reference:skin_showthrough" and d["state"] == "FAIL" and "crouch_out" in d["why"]]
    assert not [r for r in v["refusals"] if "skin" in r]
    (tree["root"] / "builds" / "_avatar" / "av" / "skin-showthrough.json").unlink()
    v = _certify(tree, feature="limb_tracking")
    assert [r for r in v["refusals"] if "skin through cloth in the chain's dumped poses is UNVERIFIED" in r]


@pytest.mark.real_stance
def test_r1_the_diagnostic_scope_refuses_an_unmeasured_stance_and_discloses_a_measured_failure(tree, monkeypatch):  # noqa: F811
    """Review R1 at f25d0cb1: missing evidence is not a completed diagnostic measurement.  Unreadable model: the limb scope refuses.  Measured FAIL: disclosed as a known
    defect and not refused here (observing a failing limb is what the scope is for); motion still refuses.  Measured PASS: neither."""
    from factory.limbs import reference_pose_audit as RP
    _ready_tree(tree)
    v = _certify(tree, feature="limb_tracking")
    assert [r for r in v["refusals"] if "sideways stance against the model's own bind is UNVERIFIED for this import" in r and "FbxError" in r]
    assert not [d for d in v["receipt"].get("known_defects", []) if d["defect"] == "limb_reference:leg_stance"]
    monkeypatch.setattr(RP, "stance_against_model_file", lambda *a, **k: {"state": "FAIL", "problems": ["the stored reference stands the ankles 29 percent narrower than the model is built"]})
    v = _certify(tree, feature="limb_tracking")
    assert [d for d in v["receipt"]["known_defects"] if d["defect"] == "limb_reference:leg_stance" and d["state"] == "FAIL" and "29 percent narrower" in d["why"]]
    assert not [r for r in v["refusals"] if "stance" in r]
    assert [r for r in _certify(tree, feature="motion")["refusals"] if "does not stand as the model is built" in r]
    monkeypatch.setattr(RP, "stance_against_model_file", lambda *a, **k: {"state": "PASS", "problems": []})
    v = _certify(tree, feature="limb_tracking")
    assert not [r for r in v["refusals"] if "stance" in r] and not [d for d in v["receipt"].get("known_defects", []) if d["defect"] == "limb_reference:leg_stance"]
