"""M1B-S3-C integration: the nine-candidate anchor review pack
builds end-to-end against the real pinned Blender; every candidate
passes the full battery, all nine remain PENDING-GATE, and canonical
data is untouched."""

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
             / "qa_face_anchors.py")

pytestmark = pytest.mark.blender

EXPECTED_RENDERS = 96


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    out = tmp_path_factory.mktemp("m1b_s3c") / "pack"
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
    for required in ("00_canonical_front.png",
                     "10_fem_a_front.png", "14_masc_b_side.png",
                     "18_andro_c_34.png",
                     "20_fem_a_profile.png",
                     "34_masc_b_wire.png",
                     "45_masc_c_landmarks.png",
                     "58_andro_c_mandible.png",
                     "60_fem_a_eye.png", "77_andro_b_mouth.png",
                     "80_family_androgynous_front.png",
                     "83_family_feminine_front.png",
                     "86_family_masculine_front.png",
                     "90_PROVISIONAL_four_head_front.png"):
        assert required in renders, required
    assert (pack / "REVIEW.md").exists()
    review = (pack / "REVIEW.md").read_text(encoding="utf-8")
    assert "PROVISIONAL" in review
    assert "NOT biological classifiers" in review


def test_summary_values(pack):
    s = json.loads((pack / "anchors-summary.json").read_text())
    assert s["version"] == "face-presets-1.0.0"
    assert s["engine"] == "face-morphology-1.1.0"
    assert s["canonical_revision"] == "lb1-r9-body"
    # post-gate: the regenerated summary carries the approved status
    assert "GATE-M1B-ANCHORS" in s["selection_status"]
    assert len(s["candidates"]) == 9
    assert all(c["safety"] == "PASS" for c in s["candidates"].values())
    assert s["machine_eliminated"] == {}
    assert len(s["separation"]["matrix"]) == 45
    assert s["separation"]["floors"]["status"].startswith("PROPOSED")
    assert len(s["profiles"]) == 10
    assert "NOT a finalist selection" in s["provisional_macros"]["note"]


def test_canonical_untouched(pack):
    prov = base_data.load_provenance()
    assert prov["geometry_revision"] == "lb1-r9-body"
    base = base_data.load_base_body()
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
    assert base_data.uv_hash(base) == prov["canonical"]["uv_hash"]
