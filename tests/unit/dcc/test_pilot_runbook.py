"""The pilot runbook, as a contract rather than prose.

A RUNBOOK IS AN INSTRUCTION TO A HUMAN, which is exactly the kind of
document that drifts away from the thing it describes without anything
noticing. These tests bind it: every command it prints must be a verb
the CLI actually dispatches, and every boundary it claims must be one
the code actually enforces.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from factory.dcc import cli as dcc_cli

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNBOOK = REPO_ROOT / "docs" / "PROFESSIONAL-DCC-PILOT.md"
GATE = REPO_ROOT / "docs" / "PRE-HUMAN-TEST-GATE.md"

#: WHITESPACE-NORMALISED. Markdown wraps, and an earlier version of
#: this file asserted a two-word phrase against a document that had
#: wrapped it across a newline. The test was measuring line breaks while
#: claiming to measure content -- the recurring defect in this tree,
#: arriving in a test about not letting documents drift.
RAW = RUNBOOK.read_text(encoding="utf-8")
TEXT = re.sub(r"\s+", " ", RAW)


def test_runbook_contains_every_boundary():
    for required in (
        "factory dcc status",
        "factory dcc prepare wrap",
        "factory dcc seal-return",
        "factory dcc prepare zbrush",
        "factory dcc verify-return",
        "VISUAL_REVIEW_REQUIRED",
        "af-avatar.cmd human-test",
        "does not authorize a purchase",
        "does not approve appearance",
    ):
        assert required in TEXT, required


def test_every_command_it_prints_is_a_verb_the_cli_dispatches():
    """A runbook naming a verb the CLI does not have is a dead end."""
    named = {verb for verb in dcc_cli.command_names()
             if f"factory.cli dcc {verb}" in TEXT or
             f"factory dcc {verb}" in TEXT}
    assert named >= {"status", "prepare", "seal-return", "verify-return"}
    for token in ("dcc approve", "dcc shown", "dcc publish", "dcc upload"):
        assert token not in TEXT, token


def test_it_invents_no_executable_path_or_version_for_the_dcc_tools():
    """The pin file ships unconfigured on purpose."""
    for invented in ("ZBrush.exe", "Wrap.exe", "Program Files\\Maxon",
                     "Program Files\\Faceform"):
        assert invented not in TEXT, invented


def test_it_names_the_pinned_blender_and_only_that_one():
    assert "C:\\Tools\\Blender\\4.5.12\\blender.exe" in TEXT
    assert "blender.exe" not in TEXT.replace(
        "C:\\Tools\\Blender\\4.5.12\\blender.exe", "")


def test_it_says_exit_one_is_the_correct_answer_today():
    assert "Exit 1 from `dcc status` is the expected answer" in TEXT
    assert "not a failure to fix" in TEXT


def test_it_carries_the_evaluation_boundary_verbatim():
    assert "EVALUATION_ONLY" in TEXT
    for forbidden in ("unity", "publish", "human_test"):
        assert forbidden in TEXT


def test_it_does_not_claim_repository_authority_is_resolved():
    assert "FAIL" in TEXT
    assert "2 of 55" in TEXT
    assert "does not resolve it" in TEXT


def test_it_records_the_open_ruling_rather_than_picking_one():
    assert "DECLARED_REPLACEMENT" in TEXT
    assert "quarantine/unratified-wrap-topology-convention" in TEXT
    assert "refuse a replacement until it is ruled" in TEXT


def test_it_records_the_obj_importer_limitation():
    """A limitation recorded is a limitation that cannot be forgotten."""
    assert "renumbers vertices by first-use order" in TEXT
    assert "lives host-side" in TEXT


def test_the_human_test_gate_is_the_only_headset_route():
    assert "HUMAN_TEST_READY" in TEXT
    assert "PRE-HUMAN-TEST-GATE.md" in TEXT
    assert GATE.is_file(), "the runbook cites a policy that must exist"


def test_it_never_says_gary_saw_or_approved_anything():
    lowered = TEXT.lower()
    for claim in ("gary approved", "gary has approved", "gary saw",
                  "shown_to_gary", "gary signed off"):
        assert claim not in lowered, claim


@pytest.mark.parametrize("tool", ["Faceform Wrap", "ZBrush"])
def test_it_states_plainly_that_neither_tool_is_installed(tool):
    assert tool in TEXT
    assert "not installed" in TEXT or "absent" in TEXT.lower()
