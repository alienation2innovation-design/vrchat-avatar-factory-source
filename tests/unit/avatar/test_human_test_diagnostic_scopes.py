"""The separately scoped DIAGNOSTIC runtime features (speech, blink, pants_driver), the declared device, and feature-specific evidence requests."""
import json
from pathlib import Path

import pytest

from factory.avatar import humantest as H

ROOT = Path(__file__).resolve().parents[3]


def _receipt(feature, device=None):
    return {"feature": dict(H.FEATURES[feature], name=feature), "platform": {"build_platform": "pc", "advertised": "Windows"}, "identity": {"environment": H.LOCAL_BUILD_TEST, "blueprint_id": None},
            "candidate": {"bundle_sha256": "x" * 64, "generated_utc": "t", "bound": {}}, "candidate_id": "c", "avatar_id": "a", "avatar_name": "A", "known_defects": [], "device": device}


DESKTOP = {"name": "desktop", "words": H.DEVICES["desktop"], "source": "DECLARED"}


@pytest.mark.parametrize("feature", ["blink", "pants_driver", "clothing_motion", "driver_telemetry", "limb_tracking"])
def test_the_new_scopes_are_diagnostic_and_grant_no_acceptance(feature):
    spec = H.FEATURES[feature]
    assert spec["diagnostic"] is True and spec["requires_runtime"] and spec["requires_motion_green"] is False
    text = H.instruction(_receipt(feature, DESKTOP))
    assert "DIAGNOSTIC" in text["scope"] and "not motion acceptance" in text["scope"] and "release acceptance" in text["scope"] and "publish" in text["scope"]
    assert "says nothing about any other feature" in text["scope"]


@pytest.mark.parametrize("feature", ["speech", "blink", "pants_driver", "clothing_motion", "driver_telemetry"])
def test_evidence_requests_are_feature_specific_with_no_floor_or_horizon(feature):
    text = H.instruction(_receipt(feature, DESKTOP))
    joined = " ".join(text["collect"]).lower()
    assert "floor" not in joined and "horizon" not in joined and "feet" not in joined
    assert "quit vrchat" in joined
    if feature == "driver_telemetry":
        assert "osc" in joined and "telemetry_session" in joined and "reception" in joined and "video" in joined          # no video asked for, and it says so
    elif feature == "clothing_motion":
        assert "banner" in joined and "side" in joined and "osc" in joined and "toggled off" in joined
    elif feature == "pants_driver":
        assert "legs" in joined and "osc" in joined and "toggled off" in joined
    else:
        assert "face" in joined


def test_the_existing_floor_scope_keeps_its_floor_and_horizon_requests():
    joined = " ".join(H.instruction(_receipt("floor", DESKTOP))["collect"]).lower()
    assert "floor" in joined and "horizon" in joined


def test_the_instruction_says_the_declared_device_and_never_substitutes():
    assert H.instruction(_receipt("speech", DESKTOP))["device"] == "Windows desktop mode (no headset)"
    default = {"name": "pcvr_headset", "words": H.DEVICES["pcvr_headset"], "source": "DEFAULT_FOR_PLATFORM (not declared by the caller)"}
    out = H.instruction(_receipt("speech", default))
    assert out["device"] == "PCVR headset" and "DEFAULT_FOR_PLATFORM" in out["device_declared"]


def test_device_records():
    assert H._device_record("desktop", "Windows")["source"] == "DECLARED"
    assert "DEFAULT_FOR_PLATFORM" in H._device_record(None, "Windows")["source"]
    with pytest.raises(H.HumanTestError):
        H._device_record("hovercraft", "Windows")
    with pytest.raises(H.HumanTestError):
        H._device_record("quest_headset", "Windows")


def test_a_diagnostic_scope_without_a_declaration_or_evidence_is_refused(tmp_path):
    manifest = {"avatar": {"id": "synthetic"}, "unity": {"project": str(tmp_path / "unity"), "prefab": "Assets/P.prefab"}, "source_assets": {}}
    out = H._runtime_diagnostic_refusals(tmp_path, manifest, "blink", H.FEATURES["blink"])
    assert out and "no runtime-diagnostics declaration" in out[0]
    d = tmp_path / H.RUNTIME_DIAGNOSTICS_DIR
    d.mkdir(parents=True)
    (d / "synthetic.json").write_text(json.dumps({"diagnostics": {"blink": {"must_contain": {"Assets/Fx.controller": ["AF_Blink"]}}}}), encoding="utf-8")
    out = H._runtime_diagnostic_refusals(tmp_path, manifest, "blink", H.FEATURES["blink"])
    assert out and "does not reference Assets/Fx.controller" in out[0]
    (d / "synthetic.json").write_text(json.dumps({"diagnostics": {"blink": {}}}), encoding="utf-8")
    assert any("names nothing to verify" in r for r in H._runtime_diagnostic_refusals(tmp_path, manifest, "blink", H.FEATURES["blink"]))


def test_the_non_diagnostic_scopes_ask_for_no_runtime_declaration(tmp_path):
    assert H._runtime_diagnostic_refusals(tmp_path, {"avatar": {"id": "x"}}, "speech", H.FEATURES["speech"]) == []


def test_the_real_z2g_scopes_are_separate_receipts_and_refuse_acceptance():
    mp = ROOT / "manifests" / "lord-z-ship-z2g.json"
    if not mp.exists():
        pytest.skip("z2g manifest not present")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if not Path(manifest["unity"]["project"]).is_dir():
        pytest.skip("z2g Unity project not present on this host")
    ids = {}
    for feature in ("speech", "blink", "pants_driver"):
        out = H.certify(ROOT, manifest, "Windows", H.LOCAL_BUILD_TEST, feature, device="desktop")
        if out["result"] != "HUMAN_TEST_READY":
            pytest.skip("no current local bundle on this host: " + "; ".join(out["refusals"])[:200])
        ids[feature] = out["candidate_id"]
        assert out["receipt"]["device"]["name"] == "desktop" and out["test_instruction"]["device"] == "Windows desktop mode (no headset)"
        assert any(r["defect"] == "arm_mechanics" for r in out["known_defects"])
    assert len(set(ids.values())) == 3                       # one receipt per feature: a PASS on one cannot be read as a PASS on another
    for feature in ("release", "motion"):
        out = H.certify(ROOT, manifest, "Windows", H.LOCAL_BUILD_TEST, feature, device="desktop")
        assert out["result"] != "HUMAN_TEST_READY"
    for feature in ("blink", "pants_driver"):
        out = H.certify(ROOT, manifest, "Windows", H.LIVE_SERVER, feature, device="desktop")
        assert out["result"] != "HUMAN_TEST_READY"
