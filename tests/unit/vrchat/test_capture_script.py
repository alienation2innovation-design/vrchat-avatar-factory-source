"""The elevated shell's inner script, run for real.

WHY THESE RUN POWERSHELL INSTEAD OF ASSERTING ON A STRING

The whole vrchat suite passed -- 291 green -- while the live repair
exited **0 without running Unity at all**. Every test asserted on the
script's *text*, and the text looked right. What was wrong was what
PowerShell did with it: the redirection target's directory did not
exist, `1> '<missing>\\f.out'` raised an error record, the native
command never ran, `$LASTEXITCODE` was never set, and `exit $null`
exits **zero**. The bootstrap only diagnoses failures, so a repair that
never started was recorded as a success with empty output.

A string assertion cannot catch that. These run the script.
"""
import pathlib
import subprocess
import sys

import pytest

from factory.vrchat import unitycli

pytestmark = pytest.mark.skipif(sys.platform != "win32",
                                reason="PowerShell redirection semantics")


def run_script(script: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command",
         script],
        capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120)


def test_a_command_that_never_ran_does_not_report_success(tmp_path):
    """The live defect: exit 0 for a repair that never started."""
    missing = tmp_path / "does" / "not" / "exist"
    script = unitycli.capture_script(
        sys.executable, ["-c", "raise SystemExit(6)"],
        missing / "s.out", missing / "s.err")

    done = run_script(script)

    assert done.returncode != 0, (
        "a command that could not even be launched reported success")


def test_the_directory_is_made_so_the_command_can_run(tmp_path):
    """And having made it, the real exit code comes back."""
    missing = tmp_path / "not" / "yet" / "there"
    script = unitycli.capture_script(
        sys.executable, ["-c", "raise SystemExit(6)"],
        missing / "s.out", missing / "s.err")

    done = run_script(script)

    # 6 is Unity's code for the licence refusal. It must survive the
    # two shells between it and the bootstrap.
    assert done.returncode == 6
    assert missing.is_dir()


def test_both_streams_reach_their_files(tmp_path):
    script = unitycli.capture_script(
        sys.executable,
        ["-c", "import sys; print('to stdout'); "
               "print('to stderr', file=sys.stderr); raise SystemExit(3)"],
        tmp_path / "e" / "s.out", tmp_path / "e" / "s.err")

    done = run_script(script)

    assert done.returncode == 3
    assert "to stdout" in unitycli.read_captured(tmp_path / "e" / "s.out")
    assert "to stderr" in unitycli.read_captured(tmp_path / "e" / "s.err")


def test_success_is_still_zero(tmp_path):
    """The guard must not turn a genuine success into a failure."""
    script = unitycli.capture_script(
        sys.executable, ["-c", "print('fine')"],
        tmp_path / "e" / "s.out", tmp_path / "e" / "s.err")

    assert run_script(script).returncode == 0


def test_an_executable_that_does_not_exist_says_so(tmp_path):
    """Not zero, and the reason is written down rather than lost."""
    script = unitycli.capture_script(
        str(tmp_path / "no-such-program.exe"), ["--version"],
        tmp_path / "e" / "s.out", tmp_path / "e" / "s.err")

    done = run_script(script)

    assert done.returncode == unitycli.DID_NOT_RUN
    captured = unitycli.read_captured(tmp_path / "e" / "s.err")
    assert captured.strip(), "the failure reason was not recorded"


def test_a_path_with_an_apostrophe_survives_quoting(tmp_path):
    """Nested single-quoting is doubled twice; prove it functionally."""
    odd = tmp_path / "gary's evidence"
    script = unitycli.capture_script(
        sys.executable, ["-c", "print('ok')"],
        odd / "s.out", odd / "s.err")

    assert run_script(script).returncode == 0
    assert "ok" in unitycli.read_captured(odd / "s.out")


def test_the_bootstrap_makes_the_directory_before_running(tmp_path):
    """Belt and braces: the unelevated side creates it too, so the
    evidence files belong to Gary and not to Administrator."""
    from factory.vrchat import bootstrap

    target = tmp_path / "builds" / "_vrchat-env" / "elevated"

    class Step:
        detail = {"captured_stdout": str(target / "r.out"),
                  "captured_stderr": str(target / "r.err")}

    assert not target.exists()
    bootstrap._prepare_capture(Step())
    assert target.is_dir()


def test_elevated_argv_uses_the_guarded_script():
    """The wrapper must not carry its own unguarded copy."""
    argv = unitycli.elevated_argv(
        r"C:\unity.exe", ["install"],
        stdout_path=r"C:\e\s.out", stderr_path=r"C:\e\s.err")
    command = " ".join(argv)

    assert "$null -eq $LASTEXITCODE" in command
    assert "New-Item -ItemType Directory" in command
    assert str(unitycli.DID_NOT_RUN) in command
    # And still elevates.
    assert "-Verb Run" + "As" in command


def test_a_path_with_an_apostrophe_is_not_a_second_command(tmp_path):
    """Quoting is a correctness property, not a cosmetic one."""
    marker = tmp_path / "pwned.txt"
    odd = tmp_path / f"x'; New-Item -Path '{marker}'; '"
    script = unitycli.capture_script(
        sys.executable, ["-c", "print('ok')"],
        pathlib.Path(str(odd)) / "s.out",
        pathlib.Path(str(odd)) / "s.err")

    run_script(script)

    assert not marker.exists(), "the path escaped its quoting"
