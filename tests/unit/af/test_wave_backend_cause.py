"""A lane killed by the provider must not read as a lane that failed its work.

2026-09-04, measured: four lane workers died on an Anthropic session-limit 429.
`af-wave` recorded every one as `status: FAILED`, exit 1 -- character for
character what a lane whose tests went red would show. A Lead reading the board
goes hunting for a bug in a brief that was fine, and the standing rule that an
idle slot classify as exactly one of NO_SAFE_WORK / RESOURCE_BLOCKED /
BACKEND_UNAVAILABLE / HUMAN_BOUNDARY cannot be honoured, because the board
cannot tell which it was.

It is the false-green disease with its sign flipped, and a false RED costs the
same: it throws away good work and points the reader somewhere else.

THE SECOND HALF OF THE LESSON IS IN HERE TOO. The Lead's own monitor filtered on
`rate_limit_event` and declared a live, working lane dead -- it was on turn 19
and went on to turn 31. A transient throttle is not a death, and the classifier
must look only at the TERMINAL `result` line. `test_a_transient_throttle_before_a_clean_finish_is_not_a_backend_fault`
is that mistake, kept executable.
"""
from __future__ import annotations

import json

import pytest

from tools.af import wave


def _log(tmp_path, *lines, name="lane.stdout.log"):
    p = tmp_path / name
    p.write_text("\n".join(json.dumps(l) if isinstance(l, dict) else l
                           for l in lines) + "\n", encoding="utf-8")
    return str(p)


def _result(**kw):
    row = {"type": "result", "is_error": False, "subtype": "success"}
    row.update(kw)
    return row


def _throttle():
    return {"type": "rate_limit_event",
            "message": {"content": [{"type": "text", "text": "throttled"}]}}


def _assistant(text="working"):
    return {"type": "assistant",
            "message": {"content": [{"type": "text", "text": text}]}}


# --- the defect, as it actually happened -----------------------------

def test_a_session_limit_is_a_backend_fault_and_not_a_failure(tmp_path):
    log = _log(tmp_path, _assistant(), _result(
        is_error=True, api_error_status=429,
        result="You've hit your session limit · resets 9:10am"))
    cause, detail = wave.terminal_cause(log)
    assert cause == "BACKEND_LIMIT", cause
    assert "session limit" in detail


def test_the_real_dead_log_classifies(tmp_path):
    """Not a synthetic. The log from the lane that actually died.

    A hand-built fixture can pass while the real stream-json shape has
    moved; this reads the artefact the incident left behind.
    """
    import pathlib
    real = (pathlib.Path(__file__).resolve().parents[3] / "builds" / "_agents"
            / "_waves" / "af-r14-flesh" / "20260904T124541Z"
            / "z12-thumb-flesh.stdout.log")
    if not real.is_file():
        pytest.skip("builds/ is gitignored; the incident log is not in a "
                    "fresh clone")
    cause, detail = wave.terminal_cause(str(real))
    assert cause == "BACKEND_LIMIT", (cause, detail)


def test_a_529_is_overload_and_is_told_apart_from_a_limit(tmp_path):
    """Two different provider faults, two different reasons. An overload
    is worth retrying shortly; a session limit has a reset time."""
    log = _log(tmp_path, _result(is_error=True, api_error_status=529,
                                 result="overloaded_error"))
    assert wave.terminal_cause(log)[0] == "BACKEND_OVERLOADED"


# --- the mistake the Lead made reading it ----------------------------

def test_a_transient_throttle_before_a_clean_finish_is_not_a_backend_fault(
        tmp_path):
    """THE FALSE POSITIVE, kept executable.

    The Lead's monitor grepped for `rate_limit_event` and reported a
    live lane dead -- it was on turn 19 and ran to turn 31. A throttle
    the worker recovers from says nothing about how the lane ENDED.
    """
    log = _log(tmp_path, _throttle(), _assistant(), _throttle(),
               _assistant(), _result(is_error=False))
    assert wave.terminal_cause(log) == (None, None)


def test_a_throttle_with_no_terminal_line_at_all_is_not_a_verdict(tmp_path):
    """A lane still running has thrown no terminal line. It must not be
    classified as anything, least of all as dead."""
    log = _log(tmp_path, _throttle(), _assistant())
    assert wave.terminal_cause(log) == (None, None)


# --- absence is not a classification ---------------------------------

def test_an_unreadable_log_keeps_the_verdict_the_exit_code_earned(tmp_path):
    """A lane whose log is missing does NOT get a provider excuse.

    Guessing here is how a genuinely broken lane hides behind a
    backend fault, which is the same shape as every false green this
    campaign has chased.
    """
    assert wave.terminal_cause(str(tmp_path / "nope.log")) == (None, None)
    assert wave.terminal_cause(None) == (None, None)
    assert wave.terminal_cause("") == (None, None)


def test_a_genuinely_failed_lane_is_still_FAILED(tmp_path):
    """THE CONTROL. Without it, this file proves only that nothing is
    ever classified."""
    log = _log(tmp_path, _assistant(), _result(
        is_error=True, result="2 tests failed"))
    assert wave.terminal_cause(log) == (None, None), (
        "a lane that failed its own work must not be excused as a "
        "provider fault")


# --- shape of the classifier itself ----------------------------------

def test_the_signatures_are_data_so_a_new_provider_fault_is_one_line():
    assert isinstance(wave.BACKEND_SIGNATURES, tuple)
    causes = {cause for _, cause in wave.BACKEND_SIGNATURES}
    assert causes == {"BACKEND_LIMIT", "BACKEND_OVERLOADED"}, causes


def test_only_the_last_terminal_line_decides(tmp_path):
    """A log carrying an earlier resumed session's terminal line must
    not have that line answer for this run."""
    log = _log(tmp_path,
               _result(is_error=True, api_error_status=429,
                       result="You've hit your session limit"),
               _assistant(),
               _result(is_error=False, result="done"))
    assert wave.terminal_cause(log) == (None, None)


def test_the_tail_read_is_bounded(tmp_path):
    """These logs run to hundreds of kilobytes and a board renders every
    lane, so the classifier reads a bounded tail rather than the file."""
    assert wave._TERMINAL_TAIL_BYTES <= 1 << 20
    padding = _assistant("x" * 400)
    log = _log(tmp_path, *([padding] * 400),
               _result(is_error=True, api_error_status=429,
                       result="You've hit your session limit"))
    import pathlib
    assert pathlib.Path(log).stat().st_size > wave._TERMINAL_TAIL_BYTES
    assert wave.terminal_cause(log)[0] == "BACKEND_LIMIT", (
        "the terminal line is at the END, so a bounded tail must still "
        "find it")


# --- the board must SHOW the classification --------------------------

def _rows(status, detail=None, label="Z12 FLESH"):
    return [{"task_id": "z12-thumb-flesh",
             "label": label, "status": status, "elapsed": "05:06",
             "handshakes": 3, "commit": None, "backend_detail": detail,
             "started_utc": None, "ended_utc": None}]


def _board(rows):
    wave_doc = {"milestone": "AF-R14", "wave_id": "af-r14-flesh"}
    return wave.render_board(wave_doc, rows, None, "20260904T124541Z")


def test_the_board_prints_the_provider_reason(tmp_path):
    """A CLASSIFICATION NOBODY READS IS NOT A CLASSIFICATION.

    Telling a provider fault apart from a work failure is only worth
    anything if the reader is shown WHY, so the provider's own words go
    on the board and not merely into the JSON beside it.
    """
    out = _board(_rows("BACKEND_LIMIT",
                       "You've hit your session limit - resets 9:10am"))
    assert "BACKEND_LIMIT" in out
    assert "session limit" in out, out


def test_a_long_status_does_not_break_the_column_alignment():
    """`BACKEND_LIMIT` is 13 characters against a column hard-coded to 8,
    so it used to shove every following field out of line -- on exactly
    the runs where the board most needed to be readable."""
    long_out = _board(_rows("BACKEND_LIMIT"))
    short_out = _board(_rows("PASS"))

    def elapsed_col(text):
        line = next(l for l in text.splitlines() if "05:06" in l)
        return line.index("05:06")

    assert elapsed_col(long_out) > elapsed_col(short_out), (
        "the status column must widen to fit its longest value")
    for text in (long_out, short_out):
        line = next(l for l in text.splitlines() if "05:06" in l)
        assert "  05:06" in line, line


def test_a_lane_with_no_provider_fault_gets_no_extra_line():
    """The reason line appears only when there IS a reason. A board that
    grows a blank continuation for every healthy lane is noise."""
    out = _board(_rows("RUNNING"))
    assert "->" not in out, out
    assert len([l for l in out.splitlines() if "05:06" in l]) == 1
