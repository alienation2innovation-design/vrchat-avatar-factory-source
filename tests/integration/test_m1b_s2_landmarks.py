"""M1B-S2 integration: the landmarks-2.0.0 review pack builds
end-to-end against the real pinned Blender; canonical data untouched
except the additive face_landmarks.json artifact."""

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
             / "qa_face_landmarks.py")
WRITER = (REPO_ROOT / "blender_scripts" / "authoring"
          / "propose_face_landmarks.py")

pytestmark = pytest.mark.blender

EXPECTED_RENDERS = 16


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    check = subprocess.run(
        [sys.executable, str(WRITER), "--check"],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=600)
    assert check.returncode == 0, check.stdout + check.stderr
    out = tmp_path_factory.mktemp("m1b_s2") / "pack"
    host = subprocess.run(
        [sys.executable, str(QA_SCRIPT), "prepare", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=600)
    assert host.returncode == 0, host.stdout + host.stderr
    exe = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    render = subprocess.run(
        [str(exe), "--background", "--factory-startup", "--python",
         str(QA_SCRIPT), "--", "render", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=900)
    assert render.returncode == 0, \
        render.stdout[-2000:] + render.stderr[-2000:]
    return out


def test_pack_contents(pack):
    renders = sorted(p.name for p in pack.glob("*.png"))
    assert len(renders) == EXPECTED_RENDERS, renders
    for required in ("10_landmarks_front.png", "13_landmarks_wire.png",
                     "20_eyes_L.png", "21_eyes_R.png", "23_nose.png",
                     "24_mouth.png", "26_jaw_hinge_axis.png",
                     "27_ears_L.png", "28_facial_midline.png",
                     "30_symmetry_pairs.png", "31_lower_jaw_region.png"):
        assert required in renders, required
    assert (pack / "REVIEW.md").exists()


def test_summary_values(pack):
    s = json.loads((pack / "landmarks-summary.json").read_text())
    # 2.0.1 = the lb1-r9 promotion re-issue (sets byte-identical to
    # the archived 2.0.0; input pins only)
    assert s["version"] == "landmarks-2.0.1"
    assert s["v1_sets"] == 67
    assert s["new_sets"] == 55
    assert s["battery"] == "all pass"
    fr = s["mandible_frame"]
    assert fr["hinge_l"][0] == -fr["hinge_r"][0]
    assert fr["axis"] == [1.0, 0.0, 0.0]


def test_canonical_untouched_and_v1_frozen(pack):
    prov = base_data.load_provenance()
    assert prov["geometry_revision"] == "lb1-r9-body"
    base = base_data.load_base_body()
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
    landmarks_v1 = base_data.load_landmarks()
    assert len(landmarks_v1["sets"]) == 67
    assert (base_data.landmark_hash(landmarks_v1)
            == prov["canonical"]["landmark_hash"])
