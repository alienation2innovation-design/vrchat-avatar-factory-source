"""M1B-S0 integration: the head-audit review pack builds end-to-end
against the real pinned Blender, deterministically, without touching
canonical data."""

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
             / "qa_head_audit.py")

pytestmark = pytest.mark.blender

EXPECTED_RENDERS = 36


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    out = tmp_path_factory.mktemp("m1b_s0") / "pack"
    host = subprocess.run(
        [sys.executable, str(QA_SCRIPT), "prepare", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO_ROOT)
    assert host.returncode == 0, host.stderr
    first = (out / "head-audit.json").read_bytes()
    host2 = subprocess.run(
        [sys.executable, str(QA_SCRIPT), "prepare", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO_ROOT)
    assert host2.returncode == 0, host2.stderr
    assert (out / "head-audit.json").read_bytes() == first, \
        "head-audit.json must regenerate byte-identically"
    exe = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    render = subprocess.run(
        [str(exe), "--background", "--factory-startup", "--python",
         str(QA_SCRIPT), "--", "render", "--out", str(out)],
        capture_output=True, text=True, cwd=REPO_ROOT, timeout=900)
    assert render.returncode == 0, render.stdout[-2000:] + render.stderr[-2000:]
    return out


def test_pack_contents(pack):
    renders = sorted(p.name for p in pack.glob("*.png"))
    assert len(renders) == EXPECTED_RENDERS
    for required in ("20_wire_face_close.png", "22_wire_eye_close.png",
                     "23_wire_mouth_close.png", "30_overlay_rings_front.png",
                     "31_overlay_defects_front.png",
                     "40_probe_jaw_open_20.png", "41_probe_pucker.png",
                     "50_symmetry_overlay_front.png"):
        assert required in renders
    assert (pack / "REVIEW.md").exists()


def test_report_values(pack):
    rep = json.loads((pack / "head-audit.json").read_text())
    # The audit runs against the CANONICAL body — lb1-r9-body since
    # the GATE-LB-TOPO promotion (the face is byte-untouched by the
    # body reinforcement, so all 19 ratified standards still pass;
    # the historical records live in the STALE-marked packs and
    # briefs/m1b-face.md).
    assert rep["audit_version"] == "face-audit-1.2.0"
    assert rep["canonical_revision"] == "lb1-r9-body"
    assert rep["head"]["vert_count"] == 3591
    assert rep["failed_standards"] == []
    assert rep["probes"]["verdict"]["mouth_bag_needed_in_r8"] is False
    assert rep["probes"]["verdict"]["corner_requad_needed_in_r8"] is False


def test_eye_suitability(pack):
    suit = json.loads((pack / "eye-suitability.json").read_text())
    assert suit["verdict"]["suitable_for_coupled_eye_architecture"] is True
    assert len(suit["eyes"]) == 2
    for entry in suit["eyes"].values():
        assert entry["topology_hash_matches_provenance"] is True


def test_canonical_data_consistent(pack):
    prov = base_data.load_provenance()
    assert prov["geometry_revision"] == "lb1-r9-body"
    base = base_data.load_base_body()
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
