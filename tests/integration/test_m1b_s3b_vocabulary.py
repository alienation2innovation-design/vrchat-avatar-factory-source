"""M1B-S3-B integration: the 28-field vocabulary review pack builds
end-to-end against the real pinned Blender; the 79-vector matrix is
green, the neutral vector is byte-identical, and canonical data is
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
             / "qa_face_s3b.py")

pytestmark = pytest.mark.blender

EXPECTED_RENDERS = 45


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    out = tmp_path_factory.mktemp("m1b_s3b") / "pack"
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
    for required in ("00_neutral_front.png",
                     "24_jaw_angle_34.png",
                     "13_cheek_fullness_34.png",
                     "60_grp_brows_side.png",
                     "70_eyes_close_grp_neg.png",
                     "72_mouth_close_grp_neg.png",
                     "90_s3b_stress_front.png",
                     "92_s3b_stress_landmarks.png",
                     "95_mandible_stress.png",
                     "97_neck_interface_stress.png",
                     "98_symmetry_stress.png"):
        assert required in renders, required
    assert (pack / "REVIEW.md").exists()


def test_summary_values(pack):
    s = json.loads((pack / "s3b-summary.json").read_text())
    assert s["version"] == "face-morphology-1.1.0"
    assert s["canonical_revision"] == "lb1-r9-body"
    assert s["neutral_byte_identical"] is True
    assert s["field_count"] == 28
    assert len(s["matrix_vectors"]) == 79
    assert all(v["ok"] for v in s["matrix_vectors"].values())
    assert s["matrix_vectors"]["neutral"]["moved_verts"] == 0
    assert s["matrix_vectors"]["s3b_stress"]["moved_verts"] > 3000
    cov = s["descriptor_coverage"]
    assert cov["jaw_angle"]["raw"]
    assert cov["eye_spacing"]["raw"]
    assert "beyond_envelope_probe" in s


def test_canonical_untouched(pack):
    prov = base_data.load_provenance()
    assert prov["geometry_revision"] == "lb1-r9-body"
    base = base_data.load_base_body()
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
    assert base_data.uv_hash(base) == prov["canonical"]["uv_hash"]
