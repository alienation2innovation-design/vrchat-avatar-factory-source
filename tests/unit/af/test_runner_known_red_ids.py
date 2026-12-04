"""The runner's known-red matching must see EVERY failed node id, including parametrize ids with spaces.

2026-10-17: `_SUMMARY_RE` ended a node id at the first whitespace, so any `FAILED path::test[a b] - reason` line did
not match at all. 22 `test_must_fail__*` failures were silently absent from the observed set, so the triage could
not classify them (12 stayed unproven). A node that is skipped by the matcher is a node nobody is looking at.
"""
from pathlib import Path

import pytest

from tools.af.runner import diff_known_red, parse_pytest_failures

ROOT = Path(__file__).resolve().parents[3]


def parse(tmp_path, *lines):
    log = tmp_path / "pytest.log"
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return parse_pytest_failures(log)


def test_a_plain_node_id_still_parses_with_and_without_a_reason(tmp_path):
    found = parse(tmp_path,
                  "FAILED tests/unit/a.py::test_one - AssertionError: boom",
                  "FAILED tests/unit/a.py::test_two",
                  "ERROR tests/unit/b.py - ImportError: nope")
    assert found == {"tests/unit/a.py::test_one": "FAILED", "tests/unit/a.py::test_two": "FAILED",
                     "tests/unit/b.py": "ERROR"}


def test_a_parametrize_id_with_spaces_is_one_node_not_dropped(tmp_path):
    found = parse(tmp_path,
                  "FAILED tests/unit/qa/t.py::test_must_fail__x[over0-not ok] - assert 1 == 2",
                  "FAILED tests/unit/qa/t.py::test_must_fail__x[over3-not bound to this candidate]",
                  "ERROR tests/unit/qa/t.py::test_must_fail__y[a b c] - RuntimeError: x")
    assert set(found) == {"tests/unit/qa/t.py::test_must_fail__x[over0-not ok]",
                          "tests/unit/qa/t.py::test_must_fail__x[over3-not bound to this candidate]",
                          "tests/unit/qa/t.py::test_must_fail__y[a b c]"}
    assert found["tests/unit/qa/t.py::test_must_fail__y[a b c]"] == "ERROR"


def test_a_dash_inside_the_brackets_does_not_cut_the_id_but_the_first_one_outside_does(tmp_path):
    found = parse(tmp_path, "FAILED t.py::test_x[a - b] - AssertionError: [1] - [2]")
    assert list(found) == ["t.py::test_x[a - b]"]


@pytest.mark.parametrize("line", ["PASSED t.py::test_x", "t.py::test_x FAILED", "= 3 failed in 1s =", "FAILED"])
def test_lines_that_are_not_summary_failures_are_ignored(tmp_path, line):
    assert parse(tmp_path, line) == {}


def test_backslashes_are_normalised_so_windows_and_posix_logs_match(tmp_path):
    assert list(parse(tmp_path, "FAILED tests\\unit\\a.py::test_x[a b] - boom")) == ["tests/unit/a.py::test_x[a b]"]


def test_a_space_node_that_is_not_pinned_is_a_regression_and_one_that_is_pinned_is_not(tmp_path):
    node = "t.py::test_must_fail__x[over0-not ok]"
    observed = parse(tmp_path, f"FAILED {node} - boom")
    assert diff_known_red(observed, {"nodes": []})["regression"] is True
    assert diff_known_red(observed, {"nodes": [{"nodeid": node}]})["regression"] is False


def test_every_summary_line_of_the_committed_triage_log_is_parsed():
    """The 2026-10-17 log has 362 distinct FAILED/ERROR summary nodes; 22 of them contain a space."""
    log = ROOT / "audit" / "runs" / "2026-10-17-triage.log"
    if not log.is_file():
        pytest.skip("triage log not present")
    parsed = parse_pytest_failures(log)
    assert len(parsed) == 362
    assert sum(1 for n in parsed if " " in n) == 22
