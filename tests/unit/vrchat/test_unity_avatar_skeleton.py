"""R-D1 / R-D2 detectors with real Unity-measured fixtures (ship-r5/r6, 2026-10-21)."""
import json
from pathlib import Path

from tools.phase import avatar_skeleton_check as SK
from tools.phase import roundtrip_gate as RT

FX = Path(__file__).resolve().parents[2] / "fixtures" / "unity_avatar"


def load(n):
    return json.loads((FX / n).read_text(encoding="utf-8"))


def test_a_stale_stored_skeleton_fails_the_2mm_check():
    r = SK.check(load("arm-divergence-stale.json"))
    assert r["result"] == "FAIL"
    assert {m["bone"] for m in r["mismatched"]} >= {"LeftLowerArm", "RightLowerArm", "LeftHand"}
    assert max(m["diff_mm"] for m in r["mismatched"]) > 40


def test_the_rebuilt_skeleton_passes():
    r = SK.check(load("arm-divergence-fresh.json"))
    assert r["result"] == "PASS" and r["compared"] > 50


def test_nothing_compared_is_a_failure_not_a_pass():
    assert SK.check({"skeleton": [], "scene_all": []})["result"] == "FAIL"


def test_tolerance_is_2mm():
    doc = {"skeleton": [{"name": "A", "position": [0, 0.100, 0]}], "scene_all": [{"name": "A", "local": [0, 0.1019, 0]}]}
    assert SK.check(doc)["result"] == "PASS"
    doc["scene_all"][0]["local"] = [0, 0.1031, 0]
    assert SK.check(doc)["result"] == "FAIL"


def test_the_registered_ship_r5_roundtrip_fails_the_divergence_table():
    r = RT.check(load("roundtrip-ship-r5-as-registered.json"))
    assert r["result"] == "FAIL"
    assert any("LowerArm moved 45.00 mm" in p for p in r["problems"])


def test_tpose_reference_without_the_roll_still_fails_on_rotation_only():
    r = RT.check(load("roundtrip-tpose-no-roll.json"))
    assert r["result"] == "FAIL"
    assert all("mm" not in p for p in r["problems"])          # positions are fine; the known-bad roll is the failure
    assert any("UpperArm rotated 18.70" in p for p in r["problems"])


def test_the_corrected_roll_passes():
    r = RT.check(load("roundtrip-ship-r6-reference-and-roll.json"))
    assert r["result"] == "PASS", r["problems"]


def test_missing_case_fails():
    assert RT.check({"rest_matrix": {"cases": []}})["result"] == "FAIL"
