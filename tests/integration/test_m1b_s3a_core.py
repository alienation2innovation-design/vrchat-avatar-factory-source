"""M1B-S3-A integration: the morphology engine core review pack
builds end-to-end against the real pinned Blender; the sweep battery
is green, the neutral vector is byte-identical, and canonical data is
untouched."""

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
             / "qa_face_morphology.py")

pytestmark = pytest.mark.blender

EXPECTED_RENDERS = 52


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    out = tmp_path_factory.mktemp("m1b_s3a") / "pack"
    host = subprocess.run(
        [sys.executable, str(QA_SCRIPT), "prepare", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=1800)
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
    for required in ("00_neutral_front.png", "01_neutral_wire.png",
                     "02_neutral_landmarks.png",
                     "10_chin_projection_neg_side.png",
                     "13_jaw_width_pos_front.png",
                     "14_lip_fullness_pos_front.png",
                     "15_nose_width_neg_front.png",
                     "90_stress_front.png", "92_stress_landmarks.png",
                     "95_mandible_stress.png",
                     "97_neck_interface_stress.png",
                     "98_symmetry_stress.png"):
        assert required in renders, required
    assert (pack / "REVIEW.md").exists()


def test_summary_values(pack):
    s = json.loads((pack / "s3a-summary.json").read_text())
    # the pack reports the CURRENT engine version; the S3-A slice's
    # geometry itself is byte-pinned to 1.0.0 in the unit battery
    assert s["version"] == "face-morphology-1.1.0"
    assert s["canonical_revision"] == "lb1-r9-body"
    assert s["neutral_byte_identical"] is True
    assert sorted(s["fields"]) == [
        "chin_projection", "head_height", "head_width", "jaw_width",
        "lip_fullness", "nose_width"]
    assert len(s["vectors"]) == 14
    assert all(v["ok"] for v in s["vectors"].values())
    assert s["vectors"]["neutral"]["moved_verts"] == 0
    assert s["vectors"]["stress"]["moved_verts"] > 500
    # each field's descriptor table records real BEFORE->AFTER change
    for vec in ("head_width_pos", "jaw_width_pos", "nose_width_pos"):
        assert s["vectors"][vec]["descriptor_delta"]["raw"]


def test_canonical_untouched(pack):
    prov = base_data.load_provenance()
    assert prov["geometry_revision"] == "lb1-r9-body"
    base = base_data.load_base_body()
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
    assert base_data.uv_hash(base) == prov["canonical"]["uv_hash"]
