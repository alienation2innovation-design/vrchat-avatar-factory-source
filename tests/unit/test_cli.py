"""CLI contract: machine-readable output and honest exit codes for
validate, build, and report."""

from __future__ import annotations

import json

import pytest

from factory.cli import main


def test_validate_missing_file_is_a_usage_error(tmp_path, capsys):
    exit_code = main(["validate", str(tmp_path / "does-not-exist.json")])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert output["status"] == "error"


def test_build_missing_file_is_a_usage_error(tmp_path, capsys):
    exit_code = main(["build", str(tmp_path / "does-not-exist.json")])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert output["status"] == "error"


def test_build_invalid_spec_is_refused_with_errors(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"spec_version": "9.9.9"}', encoding="utf-8")
    exit_code = main(["build", str(bad), "--builds-root", str(tmp_path / "builds")])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert output["status"] == "refused"
    assert output["errors"]
    assert not (tmp_path / "builds").exists()


def test_report_on_a_non_build_dir_is_a_usage_error(tmp_path, capsys):
    exit_code = main(["report", str(tmp_path / "some-build")])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 2
    assert output["status"] == "error"


def test_report_prints_manifest_and_report_of_a_finished_build(tmp_path, capsys):
    (tmp_path / "manifest.json").write_text(
        json.dumps({"status": "PASS", "avatar_id": "x", "structural_fingerprint": "abc"}),
        encoding="utf-8",
    )
    (tmp_path / "report.json").write_text(json.dumps({"status": "pass"}), encoding="utf-8")
    exit_code = main(["report", str(tmp_path)])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["status"] == "PASS"
    assert output["report"]["status"] == "pass"


def test_report_on_a_failed_build_never_claims_pass(tmp_path, capsys):
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "FAILED"}), encoding="utf-8")
    (tmp_path / "error.json").write_text(
        json.dumps({"stage": "features", "message": "boom", "injected": False}), encoding="utf-8"
    )
    exit_code = main(["report", str(tmp_path)])
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert output["status"] == "FAILED"
    assert output["error"]["message"] == "boom"
    assert "report" not in output


def test_no_command_is_a_usage_error():
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2
