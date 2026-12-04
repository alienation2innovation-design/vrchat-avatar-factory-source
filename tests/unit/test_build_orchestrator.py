"""Build orchestrator contracts, with the Blender subprocess mocked.

Real-Blender behavior is covered by the blender-marked integration
suite; here every gate, refusal, artifact, and failure path is proven
without launching anything.
"""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

import factory.build as build_module
from factory.blender_locator import BlenderInfo, BlenderLocatorError
from factory.build import BuildRefused, run_build

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GOLDEN_SPEC = REPO_ROOT / "specs" / "examples" / "robot-buddy.json"

BLENDER = BlenderInfo(exe=Path("C:/fake/blender.exe"), version="4.5.12", build_hash="84afd5f785f7")
FIXED_NOW = lambda: datetime(2026, 8, 25, 12, 0, 0, 123456, tzinfo=timezone.utc)  # noqa: E731


def fake_locate(config_path=None, **kwargs):
    return BLENDER


def _out_dir_from_cmd(cmd: list[str]) -> Path:
    return Path(cmd[cmd.index("--out") + 1])


def passing_runner(cmd, env=None):
    """Simulates a successful entry.py run: writes blend + pass report."""
    out = _out_dir_from_cmd(cmd)
    (out / "avatar.blend").write_bytes(b"BLENDER-fake")
    (out / "report.json").write_text(
        json.dumps({"status": "pass", "structural_fingerprint": "f" * 64}), encoding="utf-8"
    )
    return subprocess.CompletedProcess(cmd, 0, stdout=b"built ok\n", stderr=b"")


def crashing_runner(cmd, env=None):
    """Simulates Blender dying before writing anything."""
    return subprocess.CompletedProcess(cmd, 11, stdout=b"", stderr=b"segfault-ish\n")


def test_successful_build_produces_exactly_the_five_artifacts(tmp_path):
    result = run_build(
        GOLDEN_SPEC, builds_root=tmp_path, runner=passing_runner, locate=fake_locate, now=FIXED_NOW
    )
    assert result["status"] == "pass"
    build_dir = Path(result["build_dir"])
    assert build_dir.parent.name == "robot-buddy"
    assert {p.name for p in build_dir.iterdir()} == {
        "spec.json", "avatar.blend", "report.json", "manifest.json", "build.log"
    }
    assert (build_dir / "spec.json").read_bytes() == GOLDEN_SPEC.read_bytes()
    manifest = json.loads((build_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "PASS"
    assert manifest["spec_sha256"] == result["spec_sha256"]
    assert manifest["blender"]["version"] == "4.5.12"
    assert manifest["structural_fingerprint"] == "f" * 64
    assert set(manifest["files"]) == {"spec.json", "avatar.blend", "report.json", "build.log"}
    assert len(manifest["factory_git"]["commit"]) == 40


def test_invalid_spec_is_refused_before_any_blender_launch(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"spec_version": "9.9.9"}', encoding="utf-8")
    launched = []

    def spy_runner(cmd, env=None):
        launched.append(cmd)
        return passing_runner(cmd)

    with pytest.raises(BuildRefused) as excinfo:
        run_build(bad, builds_root=tmp_path / "builds", runner=spy_runner, locate=fake_locate)
    assert launched == []
    assert not (tmp_path / "builds").exists()
    assert any("9.9.9" in e["message"] or "spec_version" in e["path"] for e in excinfo.value.errors)


def test_licensing_gate_is_wired_before_blender(tmp_path, monkeypatch):
    monkeypatch.setattr(build_module, "_asset_references", lambda spec: ["contraband-mesh"])
    launched = []

    def spy_runner(cmd, env=None):
        launched.append(cmd)
        return passing_runner(cmd)

    with pytest.raises(BuildRefused) as excinfo:
        run_build(GOLDEN_SPEC, builds_root=tmp_path, runner=spy_runner, locate=fake_locate)
    assert launched == []
    assert any("contraband-mesh" in e["message"] for e in excinfo.value.errors)
    assert any("REGISTRY.json" in e["message"] for e in excinfo.value.errors)


def test_pin_failure_refuses_the_build(tmp_path):
    def failing_locate(config_path=None, **kwargs):
        raise BlenderLocatorError("required exactly 4.5.12, found 4.4.0")

    with pytest.raises(BuildRefused, match="4.4.0"):
        run_build(GOLDEN_SPEC, builds_root=tmp_path, runner=passing_runner, locate=failing_locate)
    assert not (tmp_path / "robot-buddy").exists()


def test_existing_build_dir_is_refused_and_untouched(tmp_path):
    first = run_build(
        GOLDEN_SPEC, builds_root=tmp_path, runner=passing_runner, locate=fake_locate, now=FIXED_NOW
    )
    build_dir = Path(first["build_dir"])
    before = {p.name: p.read_bytes() for p in build_dir.iterdir()}
    with pytest.raises(BuildRefused, match="never overwritten"):
        run_build(
            GOLDEN_SPEC, builds_root=tmp_path, runner=passing_runner, locate=fake_locate, now=FIXED_NOW
        )
    after = {p.name: p.read_bytes() for p in build_dir.iterdir()}
    assert after == before


def test_crash_without_error_json_yields_explicit_failure_artifacts(tmp_path):
    result = run_build(
        GOLDEN_SPEC, builds_root=tmp_path, runner=crashing_runner, locate=fake_locate, now=FIXED_NOW
    )
    assert result["status"] == "failed"
    build_dir = Path(result["build_dir"])
    assert {p.name for p in build_dir.iterdir()} == {"spec.json", "error.json", "manifest.json", "build.log"}
    error = json.loads((build_dir / "error.json").read_text(encoding="utf-8"))
    assert error["stage"] == "subprocess"
    assert error["injected"] is False
    assert "11" in error["message"]
    manifest = json.loads((build_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "FAILED"
    assert manifest["structural_fingerprint"] is None
    assert b"segfault-ish" in (build_dir / "build.log").read_bytes()


def test_nonpass_report_is_a_failed_build(tmp_path):
    def lying_runner(cmd, env=None):
        out = _out_dir_from_cmd(cmd)
        (out / "report.json").write_text(json.dumps({"status": "fail"}), encoding="utf-8")
        (out / "error.json").write_text(
            json.dumps({"stage": "inspect", "error_type": "CheckFailure", "message": "x", "injected": False}),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"")

    result = run_build(
        GOLDEN_SPEC, builds_root=tmp_path, runner=lying_runner, locate=fake_locate, now=FIXED_NOW
    )
    assert result["status"] == "failed"
    manifest = json.loads((Path(result["build_dir"]) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "FAILED"


def test_inject_fault_env_is_forwarded_and_inert_by_default(tmp_path, monkeypatch):
    seen = []

    def spy_runner(cmd, env=None):
        seen.append(list(cmd))
        return passing_runner(cmd)

    monkeypatch.delenv(build_module.INJECT_FAULT_ENV, raising=False)
    run_build(GOLDEN_SPEC, builds_root=tmp_path / "a", runner=spy_runner, locate=fake_locate)
    assert "--inject-fault" not in seen[0]

    monkeypatch.setenv(build_module.INJECT_FAULT_ENV, "features")
    run_build(GOLDEN_SPEC, builds_root=tmp_path / "b", runner=spy_runner, locate=fake_locate)
    assert seen[1][seen[1].index("--inject-fault") + 1] == "features"


def test_subprocess_command_shape_is_the_approved_invocation(tmp_path):
    seen = []

    def spy_runner(cmd, env=None):
        seen.append(list(cmd))
        return passing_runner(cmd)

    run_build(GOLDEN_SPEC, builds_root=tmp_path, runner=spy_runner, locate=fake_locate)
    cmd = seen[0]
    assert cmd[0] == str(BLENDER.exe)
    assert cmd[1:5] == ["--background", "--factory-startup", "--python", str(build_module.ENTRY_SCRIPT)]
    assert cmd[5] == "--"
