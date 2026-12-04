"""M1B-S1 integration: the GATE-M1B-TOPO review pack builds
end-to-end against the real pinned Blender, deterministically, without
touching canonical data."""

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

QA_SCRIPT = REPO_ROOT / "blender_scripts" / "authoring" / "qa_face_r8.py"

pytestmark = pytest.mark.blender

EXPECTED_RENDERS = 43


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    out = tmp_path_factory.mktemp("m1b_r8") / "pack"
    host = subprocess.run(
        [sys.executable, str(QA_SCRIPT), "prepare", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=1800)
    assert host.returncode == 0, host.stdout[-2000:] + host.stderr[-2000:]
    first = (out / "r8-summary.json").read_bytes()
    host2 = subprocess.run(
        [sys.executable, str(QA_SCRIPT), "prepare", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=1800)
    assert host2.returncode == 0, host2.stderr[-2000:]
    assert (out / "r8-summary.json").read_bytes() == first, \
        "r8-summary.json must regenerate byte-identically"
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
    for required in ("10_before_neutral_face.png",
                     "11_after_neutral_face.png",
                     "20_before_wire_face.png",
                     "21_after_wire_face.png",
                     "30_before_defects.png", "31_after_defects.png",
                     "40_before_probe_jaw_open_20.png",
                     "40_after_probe_jaw_open_20.png",
                     "41_before_probe_pucker.png",
                     "41_after_probe_pucker.png",
                     "46_before_oral_cavity.png",
                     "46_after_oral_cavity.png"):
        assert required in renders, required
    assert (pack / "REVIEW.md").exists()


def test_summary_evidence(pack):
    s = json.loads((pack / "r8-summary.json").read_text())
    ba = s["before_after"]
    assert ba["deform_zone_triangles"] == [14, 0]
    assert ba["corner_poles_8mm_max"][1] <= 2
    assert ba["failed_standards"][1] == []
    assert ba["oral_cavity_verts"][1] >= 150
    assert s["weights_identity"]["ok"] is True
    assert s["weights_identity"]["protected_region_identical"] is True
    assert s["weights_identity"]["battery_failures"] == []
    assert s["weights_identity"]["halo_max_delta"] <= 0.010
    assert all(g["ok"] for g in s["gates"])
    assert s["topology_ops"]["new_verts"] <= 150


def test_canonical_chain_records_the_r8_promotion(pack):
    # the canonical has moved on to lb1-r9-body (GATE-LB-TOPO); the
    # r8 face promotion remains recorded in its provenance chain and
    # the r8 stage itself is archived byte-exact
    prov = base_data.load_provenance()
    assert prov["geometry_revision"] == "lb1-r9-body"
    base = base_data.load_base_body()
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
    assert prov["face_promotion"]["approval"]["gate"] == "GATE-M1B-TOPO"
    prov8 = base_data.load_provenance(base_data.R8_STAGE_DIR)
    assert prov8["geometry_revision"] == "m1b-r8-face"
