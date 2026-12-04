"""AT-3 … AT-7 plus the live half of AT-8: real headless Blender builds.

Every test here launches (or depends on a fixture that launched) the
actual pinned Blender executable. conftest.py skips the whole module
only when that executable is absent — a skip is never counted as a
pass, and while the pin exists these tests all run for real.

Real launches are kept bounded by module-scoped fixtures:
robot-buddy x2 (reproducibility), feature-full x1, CLI build x1,
reopen inspection x1, injected failure x1 — plus the wrong-pin AT-8
probe (one --version launch).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from factory.blender_locator import BlenderLocatorError, load_blender_config, locate_blender
from factory.build import INJECT_FAULT_ENV, BuildRefused, run_build
from factory.cli import main
from factory.manifest import sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GOLDEN_SPEC = REPO_ROOT / "specs" / "examples" / "robot-buddy.json"
FULL_SPEC = REPO_ROOT / "specs" / "examples" / "feature-full.json"
INSPECT_SCRIPT = REPO_ROOT / "blender_scripts" / "inspect_scene.py"

sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))
from builder.skeleton import BONE_NAMES, PART_BONES  # noqa: E402

pytestmark = pytest.mark.blender

ARTIFACTS = {"spec.json", "avatar.blend", "report.json", "manifest.json", "build.log"}


def load(build_dir: Path, name: str) -> dict:
    return json.loads((Path(build_dir) / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def builds_root(tmp_path_factory):
    return tmp_path_factory.mktemp("builds")


@pytest.fixture(scope="module")
def first_build(builds_root):
    return run_build(GOLDEN_SPEC, builds_root=builds_root)


@pytest.fixture(scope="module")
def first_build_hashes(first_build):
    build_dir = Path(first_build["build_dir"])
    return {p.name: sha256_file(p) for p in build_dir.iterdir()}


@pytest.fixture(scope="module")
def second_build(builds_root, first_build_hashes):
    # Depends on first_build_hashes so the first build is snapshotted
    # before this one runs (AT-6 ordering).
    return run_build(GOLDEN_SPEC, builds_root=builds_root)


@pytest.fixture(scope="module")
def full_build(builds_root):
    return run_build(FULL_SPEC, builds_root=builds_root)


def test_at3_cli_end_to_end_build(tmp_path, capsys):
    exit_code = main(["build", str(GOLDEN_SPEC), "--builds-root", str(tmp_path)])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["status"] == "pass"
    build_dir = Path(output["build_dir"])
    assert build_dir.parent == tmp_path / "robot-buddy"
    assert {p.name for p in build_dir.iterdir()} == ARTIFACTS
    assert (build_dir / "spec.json").read_bytes() == GOLDEN_SPEC.read_bytes()
    assert (build_dir / "avatar.blend").stat().st_size > 0
    assert load(build_dir, "report.json")["status"] == "pass"
    assert load(build_dir, "manifest.json")["status"] == "PASS"

    report_exit = main(["report", str(build_dir)])
    report_out = json.loads(capsys.readouterr().out)
    assert report_exit == 0
    assert report_out["status"] == "PASS"
    assert report_out["report"]["structural_fingerprint"] == output["structural_fingerprint"]


def test_at4_report_correctness(first_build, full_build):
    for result, spec_path in ((first_build, GOLDEN_SPEC), (full_build, FULL_SPEC)):
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        report = load(Path(result["build_dir"]), "report.json")
        checks = {c["name"]: c for c in report["checks"]}

        assert report["status"] == "pass"
        failed = [c["name"] for c in report["checks"] if not c["ok"]]
        assert failed == []

        assert checks["bones_exact_set"]["actual"] == sorted(BONE_NAMES)
        assert checks["exactly_one_armature"]["actual"] == 1
        assert checks["armature_at_world_origin"]["ok"]
        assert checks["armature_scale_identity"]["ok"]
        assert checks["armature_rotation_identity"]["ok"]
        assert checks["at_least_one_mesh"]["actual"] >= 1
        assert checks["meshes_parented_to_armature"]["actual"] == []
        assert checks["meshes_have_armature_modifier"]["actual"] == []
        assert checks["meshes_weighted_to_bones"]["actual"] == []
        assert checks["mesh_transforms_applied"]["actual"] == []
        assert 0 < report["triangle_count"] < 70000
        for material in spec["materials"]:
            assert checks[f"material_values:{material['name']}"]["ok"]
        for part in PART_BONES:
            assert checks[f"part_material:{part}"]["ok"]
        for index, feature in enumerate(spec["features"]):
            name = f"feature_material:Feature{index:02d}_{feature['type']}"
            assert checks[name]["ok"]
        height = spec["body"]["height_m"]
        assert abs(report["height_m_body_measured"] - height) <= 0.02 * height
        assert report["weighting_mode"] == "rigid-per-segment"
        assert len(report["structural_fingerprint"]) == 64


def test_at5_reproducibility(first_build, second_build):
    assert first_build["build_dir"] != second_build["build_dir"]
    fp1 = load(Path(first_build["build_dir"]), "report.json")["structural_fingerprint"]
    fp2 = load(Path(second_build["build_dir"]), "report.json")["structural_fingerprint"]
    assert fp1 == fp2
    m1 = load(Path(first_build["build_dir"]), "manifest.json")
    m2 = load(Path(second_build["build_dir"]), "manifest.json")
    assert m1["spec_sha256"] == m2["spec_sha256"]
    assert m1["blender"] == m2["blender"]
    assert m1["structural_fingerprint"] == m2["structural_fingerprint"] == fp1


def test_at6_first_build_untouched_by_second(first_build, first_build_hashes, second_build):
    build_dir = Path(first_build["build_dir"])
    after = {p.name: sha256_file(p) for p in build_dir.iterdir()}
    assert after == first_build_hashes
    assert set(after) == ARTIFACTS


def test_at6_existing_build_dir_is_refused(first_build, builds_root):
    from datetime import datetime

    existing = Path(first_build["build_dir"])
    stamp = existing.name.rsplit("-", 1)[0]
    frozen = datetime.strptime(stamp, "%Y%m%dT%H%M%S.%fZ")
    with pytest.raises(BuildRefused, match="never overwritten"):
        run_build(GOLDEN_SPEC, builds_root=builds_root, now=lambda: frozen)
    assert {p.name for p in existing.iterdir()} == ARTIFACTS


def test_at7a_reopen_reproduces_the_fingerprint(first_build, tmp_path):
    build_dir = Path(first_build["build_dir"])
    out = tmp_path / "reopen-report.json"
    blender = locate_blender()
    cmd = [
        str(blender.exe),
        "--background",
        "--factory-startup",
        "--python",
        str(INSPECT_SCRIPT),
        "--",
        "--blend",
        str(build_dir / "avatar.blend"),
        "--spec",
        str(build_dir / "spec.json"),
        "--out",
        str(out),
    ]
    completed = subprocess.run(cmd, capture_output=True, timeout=600)
    assert completed.returncode == 0, completed.stdout.decode(errors="replace")
    reopened = json.loads(out.read_text(encoding="utf-8"))
    assert reopened["status"] == "pass"
    assert (
        reopened["structural_fingerprint"]
        == load(build_dir, "report.json")["structural_fingerprint"]
    )


def test_at7b_injected_failure_is_explicit(builds_root, monkeypatch):
    monkeypatch.setenv(INJECT_FAULT_ENV, "features")
    result = run_build(GOLDEN_SPEC, builds_root=builds_root)
    assert result["status"] == "failed"
    build_dir = Path(result["build_dir"])
    assert {p.name for p in build_dir.iterdir()} == {"spec.json", "error.json", "manifest.json", "build.log"}
    error = load(build_dir, "error.json")
    assert error["stage"] == "features"
    assert error["injected"] is True
    assert error["error_type"] == "InjectedFault"
    assert load(build_dir, "manifest.json")["status"] == "FAILED"
    assert not (build_dir / "report.json").exists()
    assert not (build_dir / "avatar.blend").exists()


def test_at8_live_pin_verifies_the_real_executable():
    info = locate_blender()
    assert info.version == "4.5.12"
    assert info.exe.is_file()
    assert info.build_hash == "84afd5f785f7"


def test_at8_wrong_required_version_fails_against_the_real_executable(tmp_path):
    real_exe, _ = load_blender_config()
    config = tmp_path / "factory.toml"
    config.write_text(
        f'[blender]\nexe = {str(real_exe)!r}\nrequired_version = "4.5.13"\n',
        encoding="utf-8",
    )
    with pytest.raises(BlenderLocatorError) as excinfo:
        locate_blender(config)
    message = str(excinfo.value)
    assert "4.5.13" in message and "4.5.12" in message
