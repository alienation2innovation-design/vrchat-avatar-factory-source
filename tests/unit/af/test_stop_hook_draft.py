"""The hook may be a switch. It may not become a second scheduler.

`tools/af/stop_gate.py` is the entire body of a future managed Stop
hook. The architectural rule it exists under is that the REPOSITORY is
the source of truth and the hook only invokes the canonical entrypoint
and enforces its verdict. Two orchestration policies drift -- that is
the failure this whole lane corrects -- so "it contains no policy" is
asserted here rather than left to a reviewer's eye.

It is also DRAFT: nothing installs it, and a test asserts that too.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from tools.af import stop_gate

REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE = REPO_ROOT / "tools" / "af" / "stop_gate.py"
DRAFT_DOC = REPO_ROOT / "docs" / "MANAGED-STOP-HOOK-DRAFT.md"


# ---------------------------------------------------------------------
# it delegates, and carries no policy of its own
# ---------------------------------------------------------------------

def test_it_invokes_the_canonical_entrypoint():
    src = SOURCE.read_text(encoding="utf-8")
    assert "tools.af.lead" in src, "the hook must call af-lead"


def _code_only(path: Path) -> str:
    """The module's CODE, with docstrings and comments stripped.

    THE FIRST VERSION OF THIS TEST SCANNED THE WHOLE FILE and failed on
    stop_gate.py's own docstring -- the paragraph explaining which words
    must not appear contained them. That is precisely the substring-over-
    prose mistake this repository has now made three times
    (`_mentions_mutation`, the stage-report census, and here), so the
    check is done against parsed code instead of text.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if (isinstance(node, (ast.Module, ast.FunctionDef,
                              ast.AsyncFunctionDef, ast.ClassDef))
                and ast.get_docstring(node) is not None):
            node.body = node.body[1:]
    return ast.unparse(tree)


def test_it_contains_no_orchestration_policy():
    """No second definition of READY, capacity, or a lane reason.

    A threshold here would drift from the repository's, and the drift
    would be invisible until the two disagreed about whether to stop.
    """
    code = _code_only(SOURCE)
    for banned in ("startable_now", "refillable", "host_capacity",
                   "RESOURCE_BLOCKED", "NO_SAFE_WORK", "HUMAN_BOUNDARY",
                   # `verdict.decide(`, not a bare `decide(`: the hook
                   # has its own decide() that maps an exit code to
                   # allow/block, which is switch logic and not policy.
                   # Re-implementing the REPOSITORY's decision is what
                   # must never appear here.
                   "frontier", "verdict.decide(", "V.decide("):
        assert banned not in code, (
            f"{banned!r} in stop_gate.py CODE -- the hook is growing a "
            f"policy of its own instead of asking the repository")


def test_it_does_not_reimplement_the_verdict_vocabulary():
    code = _code_only(SOURCE)
    for verdict in ("CONTINUE", "READY_FOR_GARY", "NEEDS_GARY",
                    "EXTERNAL_BLOCKER"):
        assert verdict not in code, (
            f"{verdict!r} is the repository's vocabulary; the hook reads "
            f"an exit code, not a verdict name")


def test_the_only_allowing_exit_code_is_zero():
    assert stop_gate.ALLOW_STOP == 0


# ---------------------------------------------------------------------
# FAIL CLOSED -- every unreachable path refuses the stop
# ---------------------------------------------------------------------

def test_an_unreachable_af_lead_refuses_the_stop():
    call = stop_gate.decide({"reachable": False, "why": "boom"})
    assert call["allow"] is False
    assert call["failed_closed"] is True


def test_a_missing_exit_code_refuses_the_stop():
    call = stop_gate.decide({"reachable": True, "exit_code": None})
    assert call["allow"] is False
    assert call["failed_closed"] is True


def test_exit_zero_with_no_verdict_refuses_the_stop():
    """Ambiguity resolves against stopping.

    A 0 that names no verdict is not a terminal answer; it is an
    unreadable one, and the two must never be conflated.
    """
    call = stop_gate.decide({"reachable": True, "exit_code": 0,
                             "verdict": None})
    assert call["allow"] is False
    assert call["failed_closed"] is True


@pytest.mark.parametrize("code", [3, 4, 1, 70, 255])
def test_every_nonzero_exit_refuses_the_stop(code):
    call = stop_gate.decide({"reachable": True, "exit_code": code,
                             "verdict": "CONTINUE"})
    assert call["allow"] is False


def test_only_a_terminal_verdict_allows_the_stop():
    call = stop_gate.decide({"reachable": True, "exit_code": 0,
                             "verdict": "READY_FOR_GARY"})
    assert call["allow"] is True
    assert call["failed_closed"] is False


def test_the_harness_payload_blocks_on_refusal(capsys):
    stop_gate.main(["--repo-root", str(REPO_ROOT / "no-such-dir")])
    payload = json.loads(capsys.readouterr().out)
    assert payload["decision"] == "block"
    assert payload["reason"]


# ---------------------------------------------------------------------
# it is a DRAFT and installs nothing
# ---------------------------------------------------------------------

def test_nothing_here_writes_to_program_files():
    code = _code_only(SOURCE)
    assert "write_text" not in code, "the draft must not write anything"
    assert "Program Files" not in code or "read_text" in code, (
        "the draft may only READ the managed settings, never write them")


def test_the_draft_is_documented_as_not_installed():
    doc = DRAFT_DOC.read_text(encoding="utf-8")
    assert "DRAFT" in doc
    assert "Not installed" in doc or "not installed" in doc
    for required in ("Install destination", "Rollback", "Fail closed",
                     "elevation"):
        assert required in doc, f"the draft does not cover {required!r}"


def test_the_self_test_installs_nothing(capsys):
    stop_gate._self_test(REPO_ROOT)
    payload = json.loads(capsys.readouterr().out)
    assert payload["note"].startswith("self-test only")
    assert "hook_installed_in_managed_settings" in payload


# ---------------------------------------------------------------------
# a self-test may not write production history
# ---------------------------------------------------------------------
#
# FOUND BY READING THE LOG, not by a failing assertion. The suite above
# passed while `_self_test(REPO_ROOT)` ran `af-lead --json --record`
# against the live repository and appended a real
# `orchestration_assessment` to chronicle/lord-zyvrax/events.jsonl --
# seq 378, timestamped inside the gate that was running at the time. A
# test that writes the factory's evidence of record is changing the
# thing it measures.

CHRONICLE = REPO_ROOT / "chronicle" / "lord-zyvrax" / "events.jsonl"


def test_the_self_test_appends_no_chronicle_row():
    before = CHRONICLE.read_bytes() if CHRONICLE.is_file() else b""
    stop_gate._self_test(REPO_ROOT)
    after = CHRONICLE.read_bytes() if CHRONICLE.is_file() else b""
    assert after == before, (
        "the self-test appended to the production chronicle; it must "
        "ask af-lead WITHOUT --record")


def test_the_self_test_says_it_recorded_nothing(capsys):
    stop_gate._self_test(REPO_ROOT)
    payload = json.loads(capsys.readouterr().out)
    assert payload["recorded_a_chronicle_row"] is False


def test_the_real_hook_path_still_records():
    """The parameter is a scope, not an escape hatch.

    When the hook decides an actual stop, the assessment must be
    durable -- that is the whole reason `af-lead` has `--record`. Only
    the self-test opts out.
    """
    seen = {}

    def fake_run(command, **kwargs):
        seen["command"] = command
        raise OSError("not actually running af-lead")

    real = stop_gate.subprocess.run
    stop_gate.subprocess.run = fake_run
    try:
        stop_gate.ask_the_repository(REPO_ROOT)
    finally:
        stop_gate.subprocess.run = real
    assert "--record" in seen["command"]

    stop_gate.subprocess.run = fake_run
    try:
        stop_gate.ask_the_repository(REPO_ROOT, record=False)
    finally:
        stop_gate.subprocess.run = real
    assert "--record" not in seen["command"]
