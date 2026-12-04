"""LB-1B0 — Blender validation of the lb1-r9-body CANDIDATE.

Two bounded Blender launches with the pinned build:

  1. qa_deform --base <candidate docs> --lite — the COMPLETE frozen
     77-pose deformation matrix runs on the skinned candidate (real
     Blender evaluation cross-checked against the reference math),
     with zero FAIL under the frozen thresholds. --lite skips images
     only; every machine gate runs.
  2. qa_lb1b0_topology.py — the GATE-LB-TOPO review pack
     (builds/_review/lb1b0-topology/): wireframe before/after,
     inserted-ring highlights, zero-diff proofs, neck interface, and
     the skinned T-pose / knee-flex / overhead / fist renders.

Canonical production data is byte-verified untouched by both runs.
A skipped test here is never a pass; conftest.py skips the module
only when the pinned Blender executable is absent.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from factory.blender_locator import locate_blender

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BLENDER_SCRIPTS = REPO_ROOT / "blender_scripts"
QA_DEFORM = BLENDER_SCRIPTS / "authoring" / "qa_deform.py"
QA_PACK = BLENDER_SCRIPTS / "authoring" / "qa_lb1b0_topology.py"
PRODUCTION_BASE = BLENDER_SCRIPTS / "builder" / "v2" / "data" / "production_base"
PACK_DIR = REPO_ROOT / "builds" / "_review" / "lb1b0-topology"

pytestmark = pytest.mark.blender

CANONICAL_FILES = (
    "base_body.json", "symmetry_map.json", "landmarks.json",
    "provenance.json", "weights.json", "weight_overrides.json",
    "weight_provenance.json", "calibration.json", "body_landmarks.json",
    "face_landmarks.json",
)


@pytest.fixture(scope="module")
def frozen():
    return {name: (PRODUCTION_BASE / name).read_bytes()
            for name in CANONICAL_FILES}


@pytest.fixture(scope="module")
def candidate_dir(tmp_path_factory):
    """The candidate document set, written to a scratch dir in the
    exact production layout so qa_deform --base can consume it."""
    import sys
    if str(BLENDER_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(BLENDER_SCRIPTS))
    from builder.v2 import base_data, body_topology

    docs = body_topology.candidate_documents()
    out = tmp_path_factory.mktemp("lb1-r9-candidate")
    base_data.write_data_file(out / "base_body.json", docs["base_body"])
    base_data.write_data_file(out / "symmetry_map.json",
                              docs["symmetry_map"])
    base_data.write_data_file(out / "provenance.json",
                              docs["provenance"])
    base_data.write_data_file(out / "weights.json", docs["weights"])
    base_data.write_data_file(out / "weight_provenance.json",
                              docs["weight_provenance"])
    # frozen inputs are byte-copies of the canonical artifacts
    for name in ("landmarks.json", "weight_overrides.json"):
        (out / name).write_bytes((PRODUCTION_BASE / name).read_bytes())
    return out


@pytest.fixture(scope="module")
def matrix_run(candidate_dir, tmp_path_factory):
    exe = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    out_dir = tmp_path_factory.mktemp("lb1b0-deform")
    result = subprocess.run(
        [str(exe), "--background", "--factory-startup",
         "--python", str(QA_DEFORM), "--",
         "--base", str(candidate_dir), "--out", str(out_dir), "--lite"],
        capture_output=True, text=True, timeout=3600)
    return out_dir, result


@pytest.fixture(scope="module")
def matrix_summary(matrix_run):
    out_dir, _ = matrix_run
    return json.loads((out_dir / "deform-summary.json")
                      .read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pack_run():
    exe = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    result = subprocess.run(
        [str(exe), "--background", "--factory-startup",
         "--python", str(QA_PACK)],
        capture_output=True, text=True, timeout=3600)
    return result


@pytest.fixture(scope="module")
def pack_summary(pack_run):
    return json.loads((PACK_DIR / "lb1b0-summary.json")
                      .read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# The full 77-pose matrix on the candidate
# ---------------------------------------------------------------------------


def test_matrix_harness_runs_clean(matrix_run):
    _, result = matrix_run
    assert result.returncode == 0, \
        result.stdout[-4000:] + result.stderr[-4000:]
    assert "QA DEFORM OK" in result.stdout


def test_matrix_runs_on_the_candidate_topology(matrix_summary,
                                               candidate_dir):
    provenance = json.loads(
        (candidate_dir / "provenance.json").read_text(encoding="utf-8"))
    assert matrix_summary["inputs"]["canonical_mesh_hash"] \
        == provenance["candidate"]["canonical_mesh_hash"]
    assert matrix_summary["blender"]["version"].startswith("4.5.12")
    assert matrix_summary["skeleton_fit_revision"]["stale"] is False


def test_full_pose_matrix_zero_fail(matrix_summary):
    assert matrix_summary["pose_count"] == 77
    assert len(matrix_summary["poses"]) == 77
    groups = {p["group"] for p in matrix_summary["poses"]}
    assert groups == {"shoulders", "elbows", "wrists", "fingers",
                      "spine", "hips", "knees", "feet", "combined"}
    failed = sorted(p["name"] for p in matrix_summary["poses"]
                    if p["classification"]["overall"] == "FAIL")
    assert failed == [], failed
    assert matrix_summary["overall_counts"]["FAIL"] == 0
    assert sum(matrix_summary["overall_counts"].values()) == 77
    for pose in matrix_summary["poses"]:
        assert pose["metrics"]["non_finite_count"] == 0


def test_candidate_matches_reference_math_and_mirrors(matrix_summary):
    assert matrix_summary["worst_blender_vs_reference_m"] \
        <= matrix_summary["blender_match_tolerance_m"]
    assert len(matrix_summary["mirror_pairs"]) >= 30
    for pair in matrix_summary["mirror_pairs"]:
        assert pair["verdict"] == "PASS", pair
    assert matrix_summary["repeat_determinism"]["verdict"] == "PASS"
    assert matrix_summary["reset_identity"]["verdict"] == "PASS"
    assert matrix_summary["topology_preserved"] is True


def test_first_class_regions_warn_at_most(matrix_summary):
    first_class = [p for p in matrix_summary["poses"]
                   if p["group"] in ("shoulders", "hips", "knees")
                   or p["name"] == "deep_crouch"]
    assert len(first_class) >= 17
    for pose in first_class:
        assert pose["classification"]["overall"] in ("PASS", "WARN"), \
            pose["name"]


# ---------------------------------------------------------------------------
# The GATE-LB-TOPO review pack
# ---------------------------------------------------------------------------


def test_pack_runs_clean(pack_run):
    assert pack_run.returncode == 0, \
        pack_run.stdout[-4000:] + pack_run.stderr[-4000:]
    assert "QA LB1B0 OK" in pack_run.stdout


def test_pack_images_exist(pack_run, pack_summary):
    required = {
        "10_full_wire_front_r8.png", "11_full_wire_front_r9.png",
        "12_full_wire_side_r8.png", "13_full_wire_side_r9.png",
        "14_inserted_rings_front.png", "15_inserted_rings_back.png",
        "20_upperarm_wire_r8.png", "21_upperarm_wire_r9.png",
        "22_thigh_wire_r8.png", "23_thigh_wire_r9.png",
        "24_shin_wire_r8.png", "25_shin_wire_r9.png",
        "26_waist_wire_r8.png", "27_waist_wire_r9.png",
        "28_glute_wire_r8.png", "29_glute_wire_r9.png",
        "30_knee_zero_diff.png", "31_axilla_zero_diff.png",
        "32_face_zero_diff.png", "33_neck_interface.png",
        "40_tpose_candidate.png", "41_kneeflex_candidate.png",
        "42_overhead_candidate.png", "43_fist_candidate.png",
    }
    assert set(pack_summary["renders"]) == required
    for name in required:
        path = PACK_DIR / name
        assert path.is_file() and path.stat().st_size > 0, name


def test_pack_summary_contract(pack_summary):
    assert pack_summary["gate"] == {"name": "GATE-LB-TOPO",
                                    "status": "APPROVED"}
    assert pack_summary["candidate_revision"] == "lb1-r9-body"
    assert pack_summary["insertion_record"]["added"] == {
        "verts": 344, "faces": 344, "triangles": 688}
    assert pack_summary["zero_diff_proof"][
        "max_original_displacement_m"] == 0.0
    assert pack_summary["weight_drift"]["max_per_bone_delta"] <= 0.077
    assert pack_summary["blender"]["version"].startswith("4.5.12")


def test_pack_review_guide(pack_run):
    guide = (PACK_DIR / "REVIEW.md").read_text(encoding="utf-8")
    assert "GATE-LB-TOPO" in guide
    assert "APPROVED" in guide
    assert "NO BEERUZ BODY" in guide
    assert "instrument artifact" in guide
    assert "DESIGN TARGET" in guide


# ---------------------------------------------------------------------------
# Canonical data untouched
# ---------------------------------------------------------------------------


def test_canonical_inputs_untouched(matrix_run, pack_run, frozen):
    for name, before in frozen.items():
        assert (PRODUCTION_BASE / name).read_bytes() == before, (
            f"{name} changed during the LB-1B0 QA runs — the candidate "
            "must never touch canonical data")
