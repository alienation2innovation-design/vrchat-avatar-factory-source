# -*- coding: utf-8 -*-
"""A zero exit that produced nothing is not a pass.

MEASURED, NOT SUPPOSED. `blender --background --python X` exits 0 when X
raises an uncaught exception — verified on the pinned 4.5.12 with a script
whose entire body is `raise TypeError(...)`. tools/af/runner.py therefore
recorded a probe that crashed and wrote nothing as exit_code 0, PASSED. The
runner was correct; the status it was handed was a lie.
"""

import sys
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.af import runner as R                              # noqa: E402


def test_a_zero_exit_that_wrote_nothing_is_failed(tmp_path):
    record = R.run(
        [sys.executable, "-c", "raise SystemExit(0)"],
        log_path=tmp_path / "run.log",
        repo_root=tmp_path,
        expect_output=["never_written.json"])
    assert record["exit_code"] == 0
    assert record["outcome"] == R.FAILED, (
        "a producer that exits 0 without writing its declared output "
        "must not be recorded as a pass")
    assert record["missing_expected_output"] == ["never_written.json"]
    assert "did not write" in record["outcome_why"]


def test_a_zero_exit_that_wrote_its_output_still_passes(tmp_path):
    target = tmp_path / "made.json"
    record = R.run(
        [sys.executable, "-c",
         f"open({str(target)!r}, 'w').write('{{}}')"],
        log_path=tmp_path / "run.log",
        repo_root=tmp_path,
        expect_output=["made.json"])
    assert record["exit_code"] == 0
    assert record["outcome"] == R.PASSED
    assert record["missing_expected_output"] == []


def test_without_declared_outputs_nothing_changes(tmp_path):
    """The guard is opt-in. A caller that declares nothing is unaffected."""
    record = R.run(
        [sys.executable, "-c", "print('fine')"],
        log_path=tmp_path / "run.log",
        repo_root=tmp_path)
    assert record["outcome"] == R.PASSED
    assert "expected_output" not in record
    assert "missing_expected_output" not in record


def test_a_real_nonzero_exit_is_still_failed_and_not_masked(tmp_path):
    """The guard must not become the only reason a run fails."""
    record = R.run(
        [sys.executable, "-c", "raise SystemExit(3)"],
        log_path=tmp_path / "run.log",
        repo_root=tmp_path,
        expect_output=["never_written.json"])
    assert record["exit_code"] == 3
    assert record["outcome"] == R.FAILED
    # outcome_why is only set when a PASS was demoted, so a genuine
    # non-zero exit is not relabelled as a missing-output failure.
    assert "outcome_why" not in record


def test_an_absolute_expected_path_is_honoured(tmp_path):
    target = tmp_path / "abs.json"
    target.write_text("{}", encoding="utf-8")
    record = R.run(
        [sys.executable, "-c", "print('ok')"],
        log_path=tmp_path / "run.log",
        repo_root=REPO,
        expect_output=[str(target)])
    assert record["outcome"] == R.PASSED
    assert record["missing_expected_output"] == []
