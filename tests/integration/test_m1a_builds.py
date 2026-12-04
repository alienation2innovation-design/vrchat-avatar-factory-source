"""AT-M1A — real headless Blender builds of the v0.2.0 pipeline.

Launches are bounded by module-scoped fixtures:
feminine x2 (reproducibility), masculine x1, androgynous x1,
robot-buddy x1 (v0.1.0 regression), reopen inspection x1.

A skipped test here is never a pass; conftest.py skips the module only
when the pinned Blender executable is absent.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from factory.blender_locator import locate_blender
from factory.build import run_build
from factory.manifest import sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SPEC_DIR = REPO_ROOT / "specs" / "internal"
V1_GOLDEN = REPO_ROOT / "specs" / "examples" / "robot-buddy.json"
INSPECT_SCRIPT = REPO_ROOT / "blender_scripts" / "inspect_scene.py"

sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
from builder.v2.skeleton2 import BONE_NAMES_V2, BONE_PARENTS_V2  # noqa: E402

pytestmark = pytest.mark.blender

PREVIEWS = {
    "preview_front.png",
    "preview_side.png",
    "preview_threequarter.png",
    "preview_close.png",
    "preview_pose.png",
}
CORE_ARTIFACTS = {"spec.json", "avatar.blend", "report.json", "manifest.json", "build.log"}
PRESETS = ("base-feminine", "base-masculine", "base-androgynous")


def load(build_dir, name: str) -> dict:
    return json.loads((Path(build_dir) / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def builds_root(tmp_path_factory):
    return tmp_path_factory.mktemp("m1a-builds")


@pytest.fixture(scope="module")
def feminine_first(builds_root):
    return run_build(SPEC_DIR / "base-feminine.json", builds_root=builds_root)


@pytest.fixture(scope="module")
def feminine_first_hashes(feminine_first):
    build_dir = Path(feminine_first["build_dir"])
    return {p.name: sha256_file(p) for p in build_dir.iterdir()}


@pytest.fixture(scope="module")
def feminine_second(builds_root, feminine_first_hashes):
    # Depends on the hash snapshot so immutability is provable (AT-6 style).
    return run_build(SPEC_DIR / "base-feminine.json", builds_root=builds_root)


@pytest.fixture(scope="module")
def masculine_build(builds_root):
    return run_build(SPEC_DIR / "base-masculine.json", builds_root=builds_root)


@pytest.fixture(scope="module")
def androgynous_build(builds_root):
    return run_build(SPEC_DIR / "base-androgynous.json", builds_root=builds_root)


@pytest.fixture(scope="module")
def all_preset_builds(feminine_first, masculine_build, androgynous_build):
    return {
        "base-feminine": feminine_first,
        "base-masculine": masculine_build,
        "base-androgynous": androgynous_build,
    }


@pytest.fixture(scope="module")
def v1_regression_build(builds_root):
    return run_build(V1_GOLDEN, builds_root=builds_root)


def test_at_m1a_all_three_presets_build_pass(all_preset_builds):
    for preset, result in all_preset_builds.items():
        assert result["status"] == "pass", (preset, result)
        build_dir = Path(result["build_dir"])
        assert {p.name for p in build_dir.iterdir()} == CORE_ARTIFACTS | PREVIEWS, preset
        spec_path = SPEC_DIR / f"{preset}.json"
        assert (build_dir / "spec.json").read_bytes() == spec_path.read_bytes()
        assert load(build_dir, "manifest.json")["status"] == "PASS"


def test_at_m1a_previews_exist_for_every_preset(all_preset_builds):
    for preset, result in all_preset_builds.items():
        build_dir = Path(result["build_dir"])
        report = load(build_dir, "report.json")
        assert sorted(report["preview_files"]) == sorted(PREVIEWS), preset
        for name in PREVIEWS:
            preview = build_dir / name
            assert preview.stat().st_size > 0, (preset, name)
            assert preview.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n", (preset, name)


def test_at_m1a_report_proves_welded_topology_and_weights(all_preset_builds):
    required_checks = {
        "bones_exact_set_54",
        "bone_hierarchy_exact",
        "eye_bone_axes_convention:Eye.L",
        "eye_bone_axes_convention:Eye.R",
        "exactly_one_body_mesh",
        "vertex_count_matches_expected",
        "topology_hash_matches_expected",
        "vertex_positions_match_expected",
        "body_single_connected_component",
        "body_declared_boundary_edges",
        "body_manifold_edges",
        "body_consistent_winding",
        "body_no_duplicate_vertices",
        "body_no_zero_area_faces",
        "body_positive_signed_volume",
        "body_max_dihedral_within_bound",
        "weights_normalized",
        "weights_max_influences",
        "weights_non_negative",
        "weights_only_known_bones",
        "finger_bones_unweighted",
        "weights_match_expected_bones",
        "weights_match_expected_values",
        "face_part_materials",
        "body_height_exact",
        "soles_on_ground_plane",
        "triangle_budget",
    }
    for preset, result in all_preset_builds.items():
        report = load(Path(result["build_dir"]), "report.json")
        assert report["status"] == "pass"
        names = {c["name"] for c in report["checks"]}
        missing = required_checks - names
        assert not missing, (preset, missing)
        failed = [c["name"] for c in report["checks"] if not c["ok"]]
        assert failed == [], (preset, failed)
        assert report["fingerprint_version"] == 2
        assert report["weighting_mode"] == "smooth-cage-subdiv"
        assert report["fingers_weighted"] is False
        assert report["toes_weighted"] is True
        assert report["subdivision_levels"] == 2
        assert 0 < report["triangle_count"] < 70000


def test_at_m1a_pose_checks_recorded_and_passing(all_preset_builds):
    for preset, result in all_preset_builds.items():
        report = load(Path(result["build_dir"]), "report.json")
        pose = report["pose_checks"]
        assert pose["status"] == "pass", preset
        assert set(pose["poses"]) == {
            "shoulders_down", "elbows_bend", "hips_flex", "knees_bend",
        }
        for name, metrics in pose["poses"].items():
            assert metrics["ok"], (preset, name, metrics)
            assert metrics["max_edge_stretch"] <= pose["thresholds"]["max_edge_stretch"]


def test_at_m1a_reproducibility(feminine_first, feminine_second):
    assert feminine_first["build_dir"] != feminine_second["build_dir"]
    fp1 = load(Path(feminine_first["build_dir"]), "report.json")["structural_fingerprint"]
    fp2 = load(Path(feminine_second["build_dir"]), "report.json")["structural_fingerprint"]
    assert fp1 == fp2
    m1 = load(Path(feminine_first["build_dir"]), "manifest.json")
    m2 = load(Path(feminine_second["build_dir"]), "manifest.json")
    assert m1["spec_sha256"] == m2["spec_sha256"]
    assert m1["blender"] == m2["blender"]
    assert m1["structural_fingerprint"] == m2["structural_fingerprint"] == fp1


def test_at_m1a_first_build_untouched_by_second(feminine_first, feminine_first_hashes, feminine_second):
    build_dir = Path(feminine_first["build_dir"])
    after = {p.name: sha256_file(p) for p in build_dir.iterdir()}
    assert after == feminine_first_hashes
    assert set(after) == CORE_ARTIFACTS | PREVIEWS


def test_at_m1a_reopen_reproduces_fingerprint_without_extras(feminine_first, tmp_path):
    build_dir = Path(feminine_first["build_dir"])
    out = tmp_path / "reopen-report.json"
    blender = locate_blender()
    cmd = [
        str(blender.exe),
        "--background",
        "--factory-startup",
        "--python",
        str(INSPECT_SCRIPT),
        "--",
        "--blend", str(build_dir / "avatar.blend"),
        "--spec", str(build_dir / "spec.json"),
        "--out", str(out),
    ]
    completed = subprocess.run(cmd, capture_output=True, timeout=600)
    assert completed.returncode == 0, completed.stdout.decode(errors="replace")
    reopened = json.loads(out.read_text(encoding="utf-8"))
    assert reopened["status"] == "pass"
    assert (
        reopened["structural_fingerprint"]
        == load(build_dir, "report.json")["structural_fingerprint"]
    )
    assert reopened["fingerprint_version"] == 2
    # Extras are build-time provenance, absent on reopen by design.
    assert "pose_checks" not in reopened
    # The eye-axis convention must hold after reopen too.
    eye_checks = [
        c for c in reopened["checks"] if c["name"].startswith("eye_bone_axes_convention:")
    ]
    assert len(eye_checks) == 2 and all(c["ok"] for c in eye_checks)


def test_at_m1a_scene_bone_contract(all_preset_builds):
    for result in all_preset_builds.values():
        report = load(Path(result["build_dir"]), "report.json")
        checks = {c["name"]: c for c in report["checks"]}
        assert (checks["bones_exact_set_matches_contract"]["actual"]
                == len(BONE_NAMES_V2))
        assert checks["bone_hierarchy_exact"]["actual"] == {}
        assert BONE_PARENTS_V2["Neck"] == "UpperChest"  # frozen contract guard


def test_at_m1a_v010_regression_pipeline_untouched(v1_regression_build):
    assert v1_regression_build["status"] == "pass"
    build_dir = Path(v1_regression_build["build_dir"])
    # v1 artifacts: no previews, v1 report shape, rigid weighting.
    assert {p.name for p in build_dir.iterdir()} == CORE_ARTIFACTS
    report = load(build_dir, "report.json")
    assert "fingerprint_version" not in report
    assert "preview_files" not in report
    assert report["weighting_mode"] == "rigid-per-segment"
    checks = {c["name"]: c for c in report["checks"]}
    assert len(checks["bones_exact_set"]["actual"]) == 19
