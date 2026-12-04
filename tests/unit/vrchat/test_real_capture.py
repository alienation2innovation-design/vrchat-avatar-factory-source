"""The bytes the elevated repair actually wrote, on Gary's machine.

`fixtures/elevated-repair-rc6.{out,err}` are copied verbatim from
`builds/_vrchat-env/elevated/` after the 2026-08-31T12:12Z run that
returned rc 6. They are the real thing, wrap and PowerShell decoration
and all, and they exist because two rounds of this were lost to tests
that asserted on text somebody wrote *expecting* to be right.
"""
import pathlib

import pytest

from factory.vrchat import report as reporting, unitycli

FIXTURES = pathlib.Path(__file__).parent / "fixtures"

#: What Unity actually says, in full. Anything shorter is a truncation
#: of the only licence wording Unity gives us.
FULL = ("One or more modules require license acceptance. Pass "
        "--accept-eula to accept all module license terms and proceed.")


@pytest.fixture
def captured_stderr() -> str:
    return unitycli.read_captured(FIXTURES / "elevated-repair-rc6.err")


@pytest.fixture
def captured_stdout() -> str:
    return unitycli.read_captured(FIXTURES / "elevated-repair-rc6.out")


def test_the_capture_is_wrapped_mid_sentence(captured_stderr):
    """The property that broke it, asserted so it stays visible."""
    lines = captured_stderr.splitlines()
    assert lines[0].rstrip().endswith("all module license")
    assert lines[1].strip() == "terms and proceed."


def test_the_quoted_sentence_is_complete(captured_stderr):
    """It was quoted to Gary truncated at '...all module license'."""
    assert unitycli.eula_message(captured_stderr) == FULL


def test_the_refusal_is_recognised_through_the_wrap(captured_stderr):
    assert unitycli.needs_module_eula(captured_stderr) is True


def test_powershell_decoration_is_not_quoted_back(captured_stderr):
    """PowerShell adds its own error record around native stderr."""
    message = unitycli.eula_message(captured_stderr)
    for noise in ("unity.exe :", "At line:", "CategoryInfo",
                  "FullyQualifiedErrorId", "NativeCommandError", "+ ..."):
        assert noise not in message


def test_the_gate_reads_the_same_from_any_stream(captured_stderr,
                                                 captured_stdout):
    """stdout carried the dependency expansion, stderr the refusal."""
    assert unitycli.eula_message(captured_stdout, captured_stderr) == FULL
    # And stdout alone is not mistaken for a refusal.
    assert unitycli.needs_module_eula(captured_stdout) is False


def test_stdout_recorded_the_dependency_expansion(captured_stdout):
    """Evidence that the repair really ran, not merely that it failed."""
    assert "android-ndk-r23b" in captured_stdout
    assert "as dependency of" in captured_stdout


def test_what_gary_is_shown_ends_in_a_full_stop(captured_stderr):
    record = {"module_eula_required": {
        "message": unitycli.eula_message(captured_stderr),
        "subject": unitycli.eula_subject(None)}}
    shown = "\n".join(reporting.module_eula_lines(record))

    assert FULL in shown
    assert "all module license\"" not in shown


def test_a_record_stored_truncated_is_repaired_at_render_time():
    """Gary's state.json holds the half sentence the old code wrote.

    Completing a PREFIX of Unity's own sentence recognises a truncation
    of a known verbatim string; it does not compose legal text.
    """
    stale = ("One or more modules require license acceptance. Pass "
             "--accept-eula to accept all module license")
    assert unitycli.eula_message(stale) == FULL

    record = {"module_eula_required": {
        "message": stale, "subject": unitycli.eula_subject(None)}}
    assert FULL in "\n".join(reporting.module_eula_lines(record))


def test_text_that_is_not_unitys_sentence_is_left_alone():
    """The completion must never rewrite wording we did not measure."""
    other = ("One or more modules require license acceptance for "
             "something else entirely")
    assert unitycli.eula_message(other) == other
