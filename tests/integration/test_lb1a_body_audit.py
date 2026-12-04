"""LB-1A integration: the body-audit review pack builds end-to-end
against the real pinned Blender; the body-landmark artifact
regenerates byte-identically; canonical data untouched."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

from factory.blender_locator import locate_blender  # noqa: E402
from builder.v2 import base_data  # noqa: E402

QA_SCRIPT = (REPO_ROOT / "blender_scripts" / "authoring"
             / "qa_body_audit.py")
WRITER = (REPO_ROOT / "blender_scripts" / "authoring"
          / "propose_body_landmarks.py")

pytestmark = pytest.mark.blender

EXPECTED_RENDERS = 11


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    check = subprocess.run(
        [sys.executable, str(WRITER), "--check"],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=600)
    assert check.returncode == 0, check.stdout + check.stderr
    out = tmp_path_factory.mktemp("lb1a") / "pack"
    host = subprocess.run(
        [sys.executable, str(QA_SCRIPT), "prepare", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=900)
    assert host.returncode == 0, host.stdout + host.stderr
    exe = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    render = subprocess.run(
        [str(exe), "--background", "--factory-startup", "--python",
         str(QA_SCRIPT), "--", "render", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=1800)
    assert render.returncode == 0, \
        render.stdout[-2000:] + render.stderr[-2000:]
    return out


def test_pack_contents(pack):
    renders = sorted(p.name for p in pack.glob("*.png"))
    assert len(renders) == EXPECTED_RENDERS, renders
    for required in ("10_measure_front.png", "11_measure_side.png",
                     "12_measure_back.png", "20_skeleton_joints.png",
                     "21_body_landmarks.png", "30_arm_segments.png",
                     "31_leg_segments.png", "32_knee_protection.png",
                     "33_axilla_protection.png",
                     "40_torso_mass_regions.png",
                     "41_neck_interface.png"):
        assert required in renders, required
    review = (pack / "REVIEW.md").read_text(encoding="utf-8")
    assert "STATURE VERDICT" in review
    assert "OVERALL_SCALE" in review


def test_summary_values(pack):
    s = json.loads((pack / "lb1a-summary.json").read_text())
    assert s["audit_version"] == "body-audit-1.0.0"
    assert s["descriptor_version"] == "body-descriptors-1.0.0"
    assert s["measurements"]["global"]["standing_height_m"] == 1.639285
    assert s["muscularity"]["verdict"].startswith("C:")
    assert len(s["neck_interface_spec"]["ring_indices"]) == 54
    assert "META" in s["stature_evidence"]["recommendation"]


def test_canonical_untouched(pack):
    # the pack replays the ARCHIVED r8 stage; both the archive and
    # the promoted canonical stay self-consistent after the run
    prov8 = base_data.load_provenance(base_data.R8_STAGE_DIR)
    assert prov8["geometry_revision"] == "m1b-r8-face"
    stage8 = base_data.load_base_body(base_data.R8_STAGE_DIR)
    assert (base_data.canonical_mesh_hash(stage8)
            == prov8["canonical"]["canonical_mesh_hash"])
    prov = base_data.load_provenance()
    assert prov["geometry_revision"] == "lb1-r9-body"
    base = base_data.load_base_body()
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
    assert base_data.uv_hash(base) == prov["canonical"]["uv_hash"]
