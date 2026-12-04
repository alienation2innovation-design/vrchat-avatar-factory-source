"""`af-avatar verify` exit status.

The verify verb reports VERIFIED / MISMATCH (the server read-back), never
PASS, so the generic `== "PASS"` exit test returned 1 for a verified avatar.
Behavioural: the bridge is stubbed with the records it really returns; no
Unity is launched.
"""
import json

import pytest

from factory.avatar import bridge as bridge_mod
from factory.avatar import cli


def _run(monkeypatch, capsys, verb, record):
    monkeypatch.setattr(cli, "_load", lambda root, avatar_id: {
        "avatar": {"id": avatar_id}, "_path": "stub"})
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(kwargs.get("verb"))
        return dict(record)

    monkeypatch.setattr(bridge_mod, "run", fake_run)
    code = cli.main(["--repo-root", ".", verb, "stub-avatar", "--json"])
    assert calls == [verb]
    out = capsys.readouterr().out
    return code, json.loads(out[:out.rindex("}") + 1])


def _rec(verb, result, returncode=0):
    return {"verb": verb, "result": result, "returncode": returncode,
            "report": {"result": result}}


def test_verified_with_a_successful_subprocess_exits_zero(monkeypatch, capsys):
    code, printed = _run(monkeypatch, capsys, "verify",
                         _rec("verify", "VERIFIED"))
    assert code == 0
    assert printed["result"] == "VERIFIED"      # the record is not rewritten


@pytest.mark.parametrize("record", [
    _rec("verify", "MISMATCH"),
    _rec("verify", "UNKNOWN"),
    _rec("verify", "NO_REPORT"),
    _rec("verify", "BLOCKED"),
    _rec("verify", "VERIFIED", returncode=1),
    _rec("verify", "VERIFIED", returncode=None),
    {"verb": "verify", "result": "VERIFIED"},            # no status at all
    _rec("verify", "PASSED"),
    _rec("verify", "verified"),
])
def test_everything_else_for_verify_stays_a_failure(monkeypatch, capsys,
                                                    record):
    code, _ = _run(monkeypatch, capsys, "verify", record)
    assert code == 1


def test_pass_still_succeeds_for_verify_and_other_verbs(monkeypatch, capsys):
    assert _run(monkeypatch, capsys, "verify", _rec("verify", "PASS"))[0] == 0
    assert _run(monkeypatch, capsys, "build",
                _rec("build", "PASS"))[0] == 0


@pytest.mark.parametrize("verb,result", [
    ("build", "VERIFIED"), ("test", "VERIFIED"), ("build", "FAIL"),
    ("test", "MISMATCH"), ("inspect", "VERIFIED"),
])
def test_other_verbs_do_not_inherit_the_verified_exemption(
        monkeypatch, capsys, verb, result):
    code, _ = _run(monkeypatch, capsys, verb, _rec(verb, result))
    assert code == 1
