"""AT-S2 slice 2 — skinned deformation QA with the real pinned Blender.

One bounded Blender launch runs the COMPLETE qa_deform harness into a
temp dir (assembly + full 77-pose matrix + renders + heatmaps +
summary + QA .blend). The harness hard-asserts internally that:
vertex groups reproduce weights.json exactly, every Blender-evaluated
pose matches the pure-math reference within float32 tolerance, and
posing never alters topology. These tests then verify the produced
evidence: the machine summary, its gates, the review images, and that
the frozen canonical inputs were not touched.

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
QA_SCRIPT = REPO_ROOT / "blender_scripts" / "authoring" / "qa_deform.py"
PRODUCTION_BASE = (
    REPO_ROOT / "blender_scripts" / "builder" / "v2" / "data" / "production_base"
)

pytestmark = pytest.mark.blender


@pytest.fixture(scope="module")
def qa_run(tmp_path_factory):
    exe = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    out_dir = tmp_path_factory.mktemp("s2-deform-qa")
    frozen = {
        name: (PRODUCTION_BASE / name).read_bytes()
        for name in (
            "base_body.json", "symmetry_map.json", "landmarks.json",
            "provenance.json", "weights.json", "weight_overrides.json",
            "weight_provenance.json",
        )
    }
    result = subprocess.run(
        [
            str(exe), "--background", "--factory-startup",
            "--python", str(QA_SCRIPT), "--", "--out", str(out_dir),
        ],
        capture_output=True, text=True, timeout=3600,
    )
    return out_dir, result, frozen


@pytest.fixture(scope="module")
def summary(qa_run):
    out_dir, _, _ = qa_run
    return json.loads((out_dir / "deform-summary.json").read_text(encoding="utf-8"))


def test_harness_runs_clean(qa_run):
    _, result, _ = qa_run
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "QA DEFORM OK" in result.stdout


def test_canonical_inputs_untouched_by_the_qa_run(qa_run):
    _, _, frozen = qa_run
    for name, before in frozen.items():
        assert (PRODUCTION_BASE / name).read_bytes() == before, (
            f"{name} changed during the QA run — the harness must never "
            "touch canonical data"
        )


def test_summary_records_the_frozen_input_hashes(summary):
    provenance = json.loads(
        (PRODUCTION_BASE / "provenance.json").read_text(encoding="utf-8")
    )
    weights_prov = json.loads(
        (PRODUCTION_BASE / "weight_provenance.json").read_text(encoding="utf-8")
    )
    inputs = summary["inputs"]
    assert inputs["canonical_mesh_hash"] == provenance["canonical"]["canonical_mesh_hash"]
    assert inputs["symmetry_map_hash"] == provenance["canonical"]["symmetry_map_hash"]
    assert inputs["landmark_hash"] == provenance["canonical"]["landmark_hash"]
    assert inputs["weights_hash"] == weights_prov["outputs"]["weights_hash"]
    assert summary["blender"]["version"].startswith("4.5.12")


def test_fit_revision_is_current_production(summary):
    """R2: the weights are generated against the Gary-approved
    skelfit-2.0.0, so the harness skins against the CURRENT production
    fit and the pack is no longer stale."""
    provenance = json.loads(
        (PRODUCTION_BASE / "provenance.json").read_text(encoding="utf-8")
    )
    revision = summary["skeleton_fit_revision"]
    assert revision["used"] == provenance["skeleton_fit"]["version"]
    assert revision["canonical"] == provenance["skeleton_fit"]["version"]
    assert revision["stale"] is False
    assert summary["inputs"]["skeleton_fit_hash"] \
        == provenance["skeleton_fit"]["fit_hash"]


def test_full_pose_matrix_ran(summary):
    assert summary["pose_count"] == 77
    assert len(summary["poses"]) == 77
    groups = {p["group"] for p in summary["poses"]}
    assert groups == {"shoulders", "elbows", "wrists", "fingers", "spine",
                      "hips", "knees", "feet", "combined"}
    for pose in summary["poses"]:
        assert pose["rotations"], pose["name"]
        assert pose["metrics"]["non_finite_count"] == 0


def test_no_pose_fails_the_frozen_machine_gates(summary):
    """R3 removed the transitional fist exception: the refit fist runs
    against the current production fit, nothing is marked stale, and
    the WHOLE matrix must be FAIL-free under the frozen thresholds."""
    failed = sorted(
        p["name"] for p in summary["poses"]
        if p["classification"]["overall"] == "FAIL"
    )
    assert failed == [], failed
    for p in summary["poses"]:
        assert "stale_pose" not in p, p["name"]
    assert summary["overall_counts"]["FAIL"] == 0
    assert sum(summary["overall_counts"].values()) == 77


def test_blender_matches_the_reference_math(summary):
    assert summary["worst_blender_vs_reference_m"] <= summary["blender_match_tolerance_m"]
    for pose in summary["poses"]:
        assert pose["blender_vs_reference_m"] <= summary["blender_match_tolerance_m"]


def test_repeat_and_reset_identity(summary):
    # Blender stores vertices in float32: reset deviation is bounded by
    # storage quantization (~2e-7 m at body scale), never more.
    assert summary["repeat_determinism"]["verdict"] == "PASS"
    assert summary["repeat_determinism"]["max_deviation_m"] == 0.0
    assert summary["reset_identity"]["verdict"] == "PASS"
    assert summary["reset_identity"]["max_deviation_m"] <= 1e-6
    assert summary["topology_preserved"] is True


def test_mirror_pair_gates_pass(summary):
    # f32-domain gate: quantization allows ~1e-7 m; real asymmetry
    # would be millimetres (the double-precision exactness proof lives
    # in tests/unit/v2/test_deform_checks.py)
    assert len(summary["mirror_pairs"]) >= 30
    for pair in summary["mirror_pairs"]:
        assert pair["verdict"] == "PASS", pair
        assert pair["max_mirror_deviation_m"] <= 1e-6
    for pose in summary["poses"]:
        if pose["symmetric"]:
            assert pose["mirror_check"]["max_mirror_deviation_f32_m"] <= 1e-6


def test_review_pack_images_exist(qa_run, summary):
    out_dir, _, _ = qa_run
    rendered = summary["renders"]
    assert len(rendered) == len(set(rendered))
    for name in rendered:
        path = out_dir / name
        assert path.is_file() and path.stat().st_size > 0, name

    names = set(rendered)
    required = {
        "10_neutral_front.png", "10_neutral_side.png",
        "10_neutral_three_quarter.png", "10_neutral_back.png",
        "20_pose_shoulder_lateral_raise_L.png",
        "20_pose_shoulder_overhead_raise_L.png",
        "20_pose_elbow_bend_strong_L.png", "20_pose_hand_fist_L.png",
        "20_pose_thumb_opposition_L.png", "20_pose_torso_twist_L.png",
        "20_pose_hip_flex_L.png", "20_pose_hip_abduction_L.png",
        "20_pose_knee_bend_strong_L.png", "20_pose_deep_crouch.png",
        "20_pose_ankle_dorsiflex_L.png", "20_pose_toe_bend_L.png",
        "20_pose_arms_overhead_both.png", "20_pose_running_stride_L.png",
        "30_closeup_shoulder_neutral.png",
        "30_closeup_chest_deltoid_neutral.png",
        "40_closeup_shoulder_armpit_overhead.png",
        "40_closeup_shoulder_overhead_34.png",
        "40_closeup_front_axilla_overhead.png",
        "40_closeup_rear_axilla_overhead.png",
        "40_closeup_shoulder_lateral.png",
        "40_closeup_elbow_bend.png",
        "40_closeup_wrist_flex.png",
        "40_closeup_hand_open.png", "40_closeup_hand_half_curl.png",
        "40_closeup_hand_fist.png", "40_closeup_fist_palm.png",
        "40_closeup_fist_back.png", "40_closeup_fist_34.png",
        "40_closeup_fist_knuckles.png", "40_closeup_fist_thumb.png",
        "40_closeup_fist_side.png", "40_closeup_fist_contact.png",
        "40_closeup_fist_index_middle.png", "40_closeup_fist_ring_little.png",
        "45_fistseq_000_open.png", "45_fistseq_025.png",
        "45_fistseq_050_half.png", "45_fistseq_075.png",
        "45_fistseq_100_fist.png", "40_closeup_knee_moderate.png",
        "40_closeup_pelvis_hip_flex.png", "40_closeup_crotch_abduction.png",
        "40_closeup_knee_bend.png", "40_closeup_ankle_plantarflex.png",
        "40_closeup_toe_bend.png",
        "20_pose_hand_open_L.png", "20_pose_hand_half_curl_L.png",
        "60_heat_UpperChest.png", "60_heat_Hips.png",
        "60_heat_posed_armpit_overhead_shoulder.png",
        "70_segmentation_front.png", "70_segmentation_back.png",
        "70_segmentation_shoulder_closeup.png",
    }
    for side in ("L", "R"):
        required |= {
            f"60_heat_Shoulder_{side}.png", f"60_heat_UpperArm_{side}.png",
            f"60_heat_LowerArm_{side}.png", f"60_heat_Hand_{side}.png",
            f"60_heat_UpperLeg_{side}.png", f"60_heat_LowerLeg_{side}.png",
            f"60_heat_Foot_{side}.png", f"60_heat_Toe_{side}.png",
        }
        for family in ("thumb", "index", "middle", "ring", "little"):
            required.add(f"60_heat_family_{family}_{side}.png")
    required |= {
        "60_heat_close_clavicle_shoulder.png", "60_heat_close_armpit_upperarm.png",
        "60_heat_close_armpit_upperchest.png", "60_heat_close_elbow.png",
        "60_heat_close_wrist_hand.png", "60_heat_close_pelvis_hips.png",
        "60_heat_close_hip_upperleg.png", "60_heat_close_crotch.png",
        "60_heat_close_knee.png", "60_heat_close_ankle_foot.png",
        "60_heat_close_toes.png",
        "60_heat_posed_armpit_overhead_upperarm.png",
        "60_heat_posed_armpit_overhead_upperchest.png",
        "60_heat_posed_hip_flex_upperleg.png",
        "60_heat_posed_crouch_hips.png",
    }
    missing = sorted(required - names)
    assert missing == [], f"review pack is missing renders: {missing}"


def test_qa_blend_saved(qa_run):
    out_dir, _, _ = qa_run
    blend = out_dir / "qa_skinned.blend"
    assert blend.is_file() and blend.stat().st_size > 0


def test_review_guide_written(qa_run):
    out_dir, _, _ = qa_run
    guide = (out_dir / "REVIEW.md").read_text(encoding="utf-8")
    assert "GATE-R3" in guide
    assert "Fist-specific review" in guide
    assert "r6 knee regression" in guide
    assert "Whole-body regression" in guide
    assert "WARN poses" in guide
    assert "deform-summary.json" in guide
    assert "PRE-SKELFIT-2" not in guide  # nothing stale remains


def test_first_class_regions_have_warn_at_most(summary):
    """The extreme shoulder/hip poses may WARN (flagged for Gary's
    visual review) but a FAIL is a regression stop."""
    first_class = [
        p for p in summary["poses"]
        if p["group"] in ("shoulders", "hips") or p["name"] == "deep_crouch"
    ]
    assert len(first_class) >= 17
    for pose in first_class:
        assert pose["classification"]["overall"] in ("PASS", "WARN"), pose["name"]
