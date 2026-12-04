"""`factory dcc` -- read-only where it can be, and no approval verb.

THE EXIT CODE IS A STATE, NOT A CRASH. `status` exits 1 on this machine
and that is the correct answer: neither Faceform Wrap nor ZBrush is
installed, neither is configured in the pin file, and the registry caps
both at RESEARCH because nobody has read their licences. A CLI that
exited 0 here would be reporting readiness it cannot have.
"""
from __future__ import annotations

import json

import pytest

from factory.cli import main
from factory.dcc import cli as dcc_cli


def test_status_is_read_only_and_reports_both_core_tools(capsys):
    code = main(["dcc", "status", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert {row["capability"] for row in payload["tools"]} == {
        "faceform-wrap", "zbrush"}
    assert payload["changes_made"] is False
    assert payload["ready_count"] == 0


def test_status_says_what_it_did_not_do(capsys):
    main(["dcc", "status", "--json"])
    payload = json.loads(capsys.readouterr().out)
    did_not = payload["what_this_probe_did_not_do"]
    for phrase in ("start any program", "install", "accept any terms",
                   "sign into", "spend"):
        assert phrase in did_not


def test_prepare_refuses_until_tool_is_ready(capsys):
    code = main(["dcc", "prepare", "wrap", "exchange.json",
                 "--attempt", "attempt-001"])
    out = capsys.readouterr().out
    assert code == 1
    # THE PLAN EXPECTED `LICENSE_ACTION_REQUIRED` here. The measured
    # state is ABSENT, which is stricter and arrives EARLIER: the probe
    # never reaches the licence question because the tool is not
    # configured at all. Asserting the plan's word would have required
    # inventing a pin, so this asserts the state the machine is in.
    assert "ABSENT" in out or "LICENSE_ACTION_REQUIRED" in out
    assert "not configured" in out or "licence" in out.lower()


def test_prepare_does_not_write_a_packet_when_it_refuses(tmp_path, capsys):
    code = main(["dcc", "prepare", "zbrush", str(tmp_path / "nope.json"),
                 "--attempt", "zb-001", "--defect", "the collar"])
    capsys.readouterr()
    assert code == 1
    assert list(tmp_path.iterdir()) == []


def test_cli_has_no_visual_approve_verb():
    """Not omitted for later. A CLI that can record an approval is a CLI
    through which an AGENT can record one."""
    names = dcc_cli.command_names()
    assert "approve" not in names
    assert "shown" not in names
    for name in names:
        assert "approv" not in name
        assert "shown" not in name


def test_the_verb_list_is_exactly_what_the_parser_offers():
    """A closed list that drifts from the parser proves nothing."""
    parser = dcc_cli.build_parser()
    actions = [a for a in parser._actions if hasattr(a, "choices")
               and a.choices and a.dest == "command"]
    assert actions, "no subparsers found"
    assert set(actions[0].choices) == set(dcc_cli.command_names())


def test_pilot_status_never_claims_repository_authority(capsys):
    code = main(["dcc", "pilot-status", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code in (0, 1)
    assert payload["repository_workflow_authority"] == "UNRESOLVED"
    assert payload["changes_made"] is False
    assert "Gary judges appearance" in payload["visual_approval"]


def test_no_subcommand_is_a_usage_error(capsys):
    assert main(["dcc"]) == 2
    capsys.readouterr()


def test_exit_codes_are_the_three_declared(capsys):
    assert (dcc_cli.OK, dcc_cli.REFUSED, dcc_cli.USAGE) == (0, 1, 2)


@pytest.mark.parametrize("verb", ["status", "prepare", "seal-return",
                                  "verify-return", "pilot-status"])
def test_every_declared_verb_is_dispatchable(verb):
    assert verb in dcc_cli.command_names()
