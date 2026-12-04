"""AT-S2 slice 3 — T-pose calibration with the real pinned Blender.

One bounded Blender launch runs the complete qa_tpose harness into a
temp dir. The harness hard-asserts internally: Blender-evaluated
T-pose matches the pure-math reference within f32 tolerance, applying
the pose twice is byte-deterministic, resetting restores the canonical
A-pose within f32 storage noise, re-applying lands on the identical
T-pose, and posing never alters topology. These tests then verify the
produced evidence and that the frozen canonical inputs were untouched.

A skipped test here is never a pass; conftest.py skips the module only
when the pinned Blender executable is absent.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from factory.blender_locator import locate_blender

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
QA_SCRIPT = REPO_ROOT / "blender_scripts" / "authoring" / "qa_tpose.py"
PRODUCTION_BASE = (
    REPO_ROOT / "blender_scripts" / "builder" / "v2" / "data" / "production_base"
)

pytestmark = pytest.mark.blender

FROZEN = ("base_body.json", "symmetry_map.json", "landmarks.json",
          "provenance.json", "weights.json", "weight_overrides.json",
          "weight_provenance.json", "calibration.json")


@pytest.fixture(scope="module")
def qa_run(tmp_path_factory):
    exe = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    out_dir = tmp_path_factory.mktemp("s2-tpose-qa")
    frozen = {name: (PRODUCTION_BASE / name).read_bytes() for name in FROZEN}
    result = subprocess.run(
        [str(exe), "--background", "--factory-startup",
         "--python", str(QA_SCRIPT), "--", "--out", str(out_dir)],
        capture_output=True, text=True, timeout=1800,
    )
    return out_dir, result, frozen


@pytest.fixture(scope="module")
def summary(qa_run):
    out_dir, _, _ = qa_run
    return json.loads((out_dir / "tpose-summary.json").read_text(encoding="utf-8"))


def test_harness_runs_clean(qa_run):
    _, result, _ = qa_run
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "QA TPOSE OK" in result.stdout


def test_canonical_inputs_untouched(qa_run):
    _, _, frozen = qa_run
    for name, before in frozen.items():
        assert (PRODUCTION_BASE / name).read_bytes() == before, name


def test_blender_gates(summary):
    assert summary["blender"]["version"].startswith("4.5.12")
    assert summary["blender_vs_reference_m"] <= 1e-4
    assert summary["repeat_determinism_m"] == 0.0
    assert summary["reset_to_apose_m"] <= 1e-6   # f32 storage noise only
    assert summary["round_trip_retpose_m"] == 0.0
    assert summary["topology_preserved"] is True


def test_summary_pins_the_calibration_and_validation(summary):
    committed = json.loads(
        (PRODUCTION_BASE / "calibration.json").read_text(encoding="utf-8"))
    assert summary["calibration_version"] == committed["version"]
    assert summary["inputs"] == committed["inputs"]
    assert all(v["ok"] for v in summary["validation"].values())


def test_review_pack_images_exist(qa_run, summary):
    out_dir, _, _ = qa_run
    names = set(summary["renders"])
    required = {
        "10_tpose_front.png", "10_tpose_back.png", "10_tpose_side.png",
        "10_tpose_three_quarter.png",
        "20_compare_apose_tpose_front_A.png", "20_compare_apose_tpose_front_T.png",
        "20_compare_apose_tpose_back_A.png", "20_compare_apose_tpose_back_T.png",
        "20_compare_apose_tpose_side_A.png", "20_compare_apose_tpose_side_T.png",
        "20_sequence_00.png", "20_sequence_33.png", "20_sequence_67.png",
        "20_sequence_99.png",
        "30_close_shoulder_arm_L.png", "30_close_shoulder_arm_R.png",
        "30_close_hand_top_L.png", "30_close_hand_top_R.png",
        "30_close_armpit_front_L.png", "30_close_armpit_front_R.png",
        "30_close_armpit_34_L.png",
        "25_before_hand_top.png", "25_after_hand_top.png",
        "25_before_armpit_front.png", "25_after_armpit_front.png",
        "30_close_elbow_wrist_L.png", "30_close_elbow_wrist_R.png",
        "30_close_hand_palm_L.png", "30_close_hand_palm_R.png",
        "30_close_fingers_L.png", "30_close_fingers_R.png",
        "40_close_pelvis_thigh_front.png", "40_close_pelvis_thigh_side.png",
        "40_close_knees_front.png", "40_close_feet_toes.png",
        "50_skeleton_tpose_front.png", "50_skeleton_tpose_three_quarter.png",
        "50_axis_overlay_arms.png",
    }
    missing = sorted(required - names)
    assert missing == [], missing
    for name in required:
        path = out_dir / name
        assert path.is_file() and path.stat().st_size > 0, name


def test_review_guide_written(qa_run):
    out_dir, _, _ = qa_run
    guide = (out_dir / "REVIEW.md").read_text(encoding="utf-8")
    assert "GATE-S2-TPOSE" in guide
    assert "U1 authority" in guide
    assert "tpose-summary.json" in guide
