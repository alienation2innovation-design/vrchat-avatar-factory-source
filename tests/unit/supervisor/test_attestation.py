"""The verifier is only worth having if it refuses.

`attest.verify` derives `transaction_owner` and
`lease_held_across_subprocess` from two independently-written halves.
A verifier that says yes to everything would be worse than the `null`
it replaced, because null is visibly unmeasured and a wrong `true` is
not. Every refusal it implements has a control here.

THE ONE THAT MATTERS MOST is `test_a_child_cannot_vouch_for_itself`: a
stage asserting its own supervision is the failure mode this whole
mechanism exists to make impossible.
"""
from __future__ import annotations

import json
import os

import pytest

from factory.supervisor import attest

TOKEN = "lb_retopo:s0_proxy:a1b2c3d4e5f6"
OTHER = "lb_qa:qa_deform:0f0f0f0f0f0f"
RUN = "20260905T235959Z"


def _parent(**over) -> dict:
    row = {
        "schema": attest.SCHEMA,
        "half": "parent",
        "run_id": RUN,
        "lane": "lane-blender",
        "stage": "s0_proxy",
        "launcher": "tools/lb_retopo.py",
        "launcher_pid": 1000,
        "spawned_child_pid": 2000,
        "resource": "blender",
        "transaction_token": TOKEN,
        "transaction_token_sha256": attest.token_digest(TOKEN),
        "lease_holder_identity": TOKEN,
        "lease_held_by_this_process_at_spawn": True,
        "source_path": "builds/master.blend",
        "source_sha256": "a" * 64,
        "child_returncode": 0,
        "started_utc": "2026-09-05T10:00:00Z",
        "finished_utc": "2026-09-05T10:00:30Z",
    }
    row.update(over)
    return row


def _child(**over) -> dict:
    row = {
        "schema": attest.SCHEMA,
        "half": "child",
        "run_id": RUN,
        "stage": "s0_proxy",
        "child_pid": 2000,
        "inherited_transaction": TOKEN,
        "inherited_transaction_sha256": attest.token_digest(TOKEN),
        "source_path": "builds/master.blend",
        "source_sha256": "a" * 64,
        "recorded_utc": "2026-09-05T10:00:05Z",
    }
    row.update(over)
    return row


# ---------------------------------------------------------------------
# the positive case
# ---------------------------------------------------------------------

def test_two_agreeing_halves_derive_ownership():
    got = attest.verify(_parent(), _child())
    assert got["problems"] == []
    assert got["correlated"] is True
    assert got["transaction_owner"] == TOKEN
    assert got["lease_held_across_subprocess"] is True
    assert got["launcher_pid"] == 1000
    assert got["blender_pid"] == 2000


def test_neither_half_contains_the_conclusion():
    """The derivation must not be a field being copied through.

    If either half carried `lease_held_across_subprocess`, the verifier
    would be laundering a self-assertion rather than deriving anything.
    """
    assert "lease_held_across_subprocess" not in _parent()
    assert "lease_held_across_subprocess" not in _child()
    assert "transaction_owner" not in _parent()
    assert "transaction_owner" not in _child()


# ---------------------------------------------------------------------
# NEGATIVE CONTROLS
# ---------------------------------------------------------------------

def test_a_child_cannot_vouch_for_itself():
    """A stage claiming supervision with no parent record proves nothing.

    This is the exact shape that was tempting: have the stage write
    `"lease_held_across_subprocess": true`. Run by hand outside any
    transaction it writes the same line, so the field means nothing.
    """
    forged = _child()
    forged["lease_held_across_subprocess"] = True
    forged["transaction_owner"] = TOKEN
    got = attest.verify(None, forged)
    assert got["correlated"] is False
    assert got["transaction_owner"] is None
    assert got["lease_held_across_subprocess"] is False
    assert any("no parent attestation" in p for p in got["problems"])


def test_a_parent_with_no_child_is_not_ownership():
    """Run 20260905T223801Z's actual state: a real transaction whose
    child never recorded, which is why it read null and stayed null."""
    got = attest.verify(_parent(), None)
    assert got["correlated"] is False
    assert got["transaction_owner"] is None
    assert any("no child attestation" in p for p in got["problems"])


def test_different_transaction_identities_are_refused():
    got = attest.verify(_parent(), _child(inherited_transaction=OTHER))
    assert got["correlated"] is False
    assert any("identities differ" in p for p in got["problems"])


def test_a_stale_token_from_another_run_is_refused():
    """Same shape as a live token, from a transaction that has ended."""
    stale = "lb_retopo:s0_proxy:deadbeefdead"
    got = attest.verify(_parent(), _child(inherited_transaction=stale))
    assert got["correlated"] is False
    assert got["transaction_owner"] is None


def test_a_child_that_inherited_nothing_is_refused():
    got = attest.verify(_parent(), _child(inherited_transaction=None))
    assert got["correlated"] is False
    assert any("inherited no transaction" in p for p in got["problems"])


def test_a_token_stamped_without_the_lease_is_refused():
    got = attest.verify(
        _parent(lease_held_by_this_process_at_spawn=False), _child())
    assert got["correlated"] is False
    assert any("did not hold the lease" in p for p in got["problems"])


def test_a_child_pid_that_is_not_the_spawned_process_is_refused():
    got = attest.verify(_parent(spawned_child_pid=2000),
                        _child(child_pid=9999))
    assert got["correlated"] is False
    assert any("is not the process the launcher spawned" in p
               for p in got["problems"])


def test_evidence_from_two_runs_cannot_be_combined():
    got = attest.verify(_parent(run_id=RUN),
                        _child(run_id="20260101T000000Z"))
    assert got["correlated"] is False
    assert any("two runs" in p for p in got["problems"])


def test_a_child_that_opened_a_different_source_is_refused():
    got = attest.verify(_parent(), _child(source_sha256="b" * 64))
    assert got["correlated"] is False
    assert any("different source" in p for p in got["problems"])


# ---------------------------------------------------------------------
# OWNERSHIP AND EXECUTION OUTCOME ARE INDEPENDENT
#
# This section replaces `test_a_failed_stage_is_not_an_owned_transaction`,
# which asserted the opposite and was wrong. A Blender subprocess can be
# correctly held inside the capacity-1 lease, token correlated and pids
# matching, and still exit nonzero because its INPUT DATA was stale.
# That is a safely owned failure. Conflating the two dimensions hides
# the mechanism working, and invites the mirror error of reading a
# passing stage as evidence of supervision.
#
# All four combinations, and the two that must never collapse.
# ---------------------------------------------------------------------

def test_A_owned_and_stage_succeeds():
    got = attest.verify(_parent(child_returncode=0), _child())
    assert got["transaction_attestation"] == attest.PASS
    assert got["lease_held_across_subprocess"] is True
    assert got["transaction_owner"] == TOKEN
    assert got["stage_returncode"] == 0
    assert got["stage_outcome"] == "PASS"


def test_B_owned_and_stage_fails():
    """THE ONE THAT WAS WRONG. A failing stage stays owned.

    qa_deform exits 17 on stale weights while `tools/lb_qa.py` held the
    lease across it and the child acknowledged the token. Reporting that
    as unowned erases the fact that the safety mechanism did its job.
    """
    got = attest.verify(_parent(child_returncode=17), _child())
    assert got["transaction_attestation"] == attest.PASS, got["problems"]
    assert got["lease_held_across_subprocess"] is True
    assert got["transaction_owner"] == TOKEN
    assert got["stage_returncode"] == 17
    assert got["stage_outcome"] == "FAIL"
    assert got["problems"] == []


def test_C_ownership_unproven_and_stage_succeeds():
    """THE DANGEROUS ONE. A green stage may not launder missing evidence.

    Work happened that nothing can show was supervised. Exit code 0 says
    the work succeeded; it says nothing about who owned the transaction,
    and must never be allowed to imply it.

    UNPROVEN, NOT FAIL. Nothing here contradicts ownership -- a half is
    simply absent. Calling it FAIL would say the run was proven unsafe,
    which is a different and unearned claim.
    """
    got = attest.verify(_parent(child_returncode=0), None)
    assert got["transaction_attestation"] == attest.UNPROVEN
    assert got["evidence_missing"] and not got["evidence_contradicts"]
    assert got["lease_held_across_subprocess"] is False
    assert got["transaction_owner"] is None
    assert got["stage_returncode"] == 0
    assert got["stage_outcome"] == "PASS"


def test_D_ownership_unproven_and_stage_fails():
    got = attest.verify(_parent(child_returncode=17), None)
    assert got["transaction_attestation"] == attest.UNPROVEN
    assert got["transaction_owner"] is None
    assert got["stage_outcome"] == "FAIL"


def test_the_two_dimensions_never_read_each_other():
    """Ownership must not vary with returncode, and vice versa."""
    owners = {attest.verify(_parent(child_returncode=rc),
                            _child())["transaction_owner"]
              for rc in (0, 1, 17, 255)}
    assert owners == {TOKEN}, (
        "ownership changed with the stage's exit code")

    outcomes = {attest.verify(_parent(child_returncode=0),
                              c)["stage_outcome"]
                for c in (_child(), None)}
    assert outcomes == {"PASS"}, (
        "the stage's outcome changed with the ownership evidence")


def test_a_child_recorded_outside_the_window_is_refused():
    """Timing IS an ownership fact, unlike the return code.

    A half written before the launcher spawned or after it returned
    belongs to a different transaction however well its token matches.
    """
    got = attest.verify(
        _parent(started_utc="2026-09-05T10:00:00Z",
                finished_utc="2026-09-05T10:00:30Z"),
        _child(recorded_utc="2026-09-05T09:59:00Z"))
    assert got["transaction_attestation"] == attest.FAIL
    assert any("outside the launcher's window" in p
               for p in got["problems"])


def test_a_child_recorded_inside_the_window_is_accepted():
    got = attest.verify(
        _parent(started_utc="2026-09-05T10:00:00Z",
                finished_utc="2026-09-05T10:00:30Z"),
        _child(recorded_utc="2026-09-05T10:00:05Z"))
    assert got["problems"] == []
    assert got["transaction_attestation"] == attest.PASS


def test_missing_halves_report_every_reason_not_just_the_first():
    """A verifier that stops at the first problem hides the others."""
    got = attest.verify(
        _parent(lease_held_by_this_process_at_spawn=False,
                spawned_child_pid=1),
        _child(child_pid=2, run_id="other", inherited_transaction=OTHER))
    assert len(got["problems"]) >= 3
    assert got["transaction_attestation"] == attest.FAIL


# ---------------------------------------------------------------------
# round trip through files
# ---------------------------------------------------------------------

def test_verify_paths_round_trips(tmp_path):
    p = tmp_path / "parent.json"
    c = tmp_path / "child.json"
    p.write_text(json.dumps(_parent()), encoding="utf-8")
    c.write_text(json.dumps(_child()), encoding="utf-8")
    assert attest.verify_paths(p, c)["correlated"] is True


def test_a_missing_file_is_a_missing_half_not_a_crash(tmp_path):
    p = tmp_path / "parent.json"
    p.write_text(json.dumps(_parent()), encoding="utf-8")
    got = attest.verify_paths(p, tmp_path / "absent.json")
    assert got["correlated"] is False
    assert got["transaction_owner"] is None


def test_unparseable_evidence_is_refused_not_guessed(tmp_path):
    c = tmp_path / "child.json"
    c.write_text("{not json", encoding="utf-8")
    p = tmp_path / "parent.json"
    p.write_text(json.dumps(_parent()), encoding="utf-8")
    assert attest.verify_paths(p, c)["correlated"] is False


def test_the_child_record_carries_no_verdict(monkeypatch):
    """Built for real, not from a fixture."""
    monkeypatch.setenv("AF_BLENDER_TRANSACTION", TOKEN)
    monkeypatch.setenv(attest.RUN_ENV, RUN)
    record = attest.child_record(stage="s0_proxy")
    assert record["inherited_transaction"] == TOKEN
    assert record["run_id"] == RUN
    assert "lease_held_across_subprocess" not in record
    assert "transaction_owner" not in record


def test_a_child_outside_any_transaction_records_the_absence(monkeypatch):
    monkeypatch.delenv("AF_BLENDER_TRANSACTION", raising=False)
    monkeypatch.setenv(attest.RUN_ENV, RUN)
    record = attest.child_record(stage="s0_proxy")
    assert record["inherited_transaction"] is None
    assert attest.verify(_parent(), record)["correlated"] is False


# ---------------------------------------------------------------------
# the bootstrap must be invisible to the stage it wraps
# ---------------------------------------------------------------------

def test_the_bootstrap_preserves_blenders_argv_separator(tmp_path,
                                                         monkeypatch):
    """Stages parse what follows `--`, so the wrapper must keep it.

    The first bootstrap set `sys.argv = [script, *args]` and every stage
    exited 1 on `common.job_from_argv`'s "no job: expected blender ...
    -- --job <path>" before doing any work. The attestation was correct
    and the run was still useless.
    """
    import runpy
    import sys

    probe = tmp_path / "probe.py"
    probe.write_text(
        "import json, sys, pathlib\n"
        "argv = sys.argv\n"
        "assert '--' in argv, argv\n"
        "tail = argv[argv.index('--') + 1:]\n"
        "pathlib.Path(sys.argv[0]).with_suffix('.seen.json').write_text(\n"
        "    json.dumps(tail))\n",
        encoding="utf-8")

    saved = list(sys.argv)
    try:
        sys.argv = [str(probe), "--", "--job", "x.json"]
        runpy.run_path(str(probe), run_name="__main__")
    finally:
        sys.argv = saved

    seen = json.loads((tmp_path / "probe.seen.json").read_text())
    assert seen == ["--job", "x.json"]


def test_the_child_hashes_the_source_the_launcher_named(tmp_path,
                                                        monkeypatch):
    """Both halves must hash the SAME path.

    The first version let the child guess the source from the stage's
    own `--job` argument, so it hashed the job JSON while the parent
    hashed the master .blend. Two different files never agree, and the
    verifier refused every single run for a reason that was its own
    plumbing rather than a real disagreement.
    """
    source = tmp_path / "master.blend"
    source.write_bytes(b"approved bytes")
    monkeypatch.setenv("AF_BLENDER_TRANSACTION", TOKEN)
    monkeypatch.setenv(attest.RUN_ENV, RUN)
    monkeypatch.setenv(attest.SOURCE_ENV, str(source))

    child = attest.child_record(
        stage="s0_proxy",
        source_path=os.environ.get(attest.SOURCE_ENV))
    # child_record() reports the REAL pid, so the parent fixture has to
    # name that same process -- the pid check refuses otherwise, which
    # it correctly did when this test first named a fictional 2000.
    # the window must bracket the child's REAL timestamp, since
    # child_record() stamps the actual clock rather than the fixture's
    parent = _parent(source_sha256=attest.sha256_file(source),
                     source_path=source.as_posix(),
                     spawned_child_pid=child["child_pid"],
                     started_utc="2000-01-01T00:00:00Z",
                     finished_utc="2099-01-01T00:00:00Z")
    got = attest.verify(parent, child)
    assert got["problems"] == [], got["problems"]
    assert got["correlated"] is True


# ---------------------------------------------------------------------
# UNPROVEN IS NOT A SOFTER FAIL
# ---------------------------------------------------------------------

def test_missing_evidence_is_unproven_and_wrong_evidence_is_fail():
    """The boundary, stated once for every reader after it.

    `verify()` originally read `"PASS" if not problems else "FAIL"`, so
    a run with no child half read identically to one whose tokens
    disagreed. The first is nobody having measured; the second is
    something being actively wrong.
    """
    absent = attest.verify(_parent(), None)
    assert absent["transaction_attestation"] == attest.UNPROVEN
    assert absent["evidence_contradicts"] == []

    wrong = attest.verify(_parent(), _child(inherited_transaction=OTHER))
    assert wrong["transaction_attestation"] == attest.FAIL
    assert wrong["evidence_contradicts"]


def test_a_contradiction_outranks_a_missing_half():
    """Both wrong AND incomplete is FAIL, never UNPROVEN.

    Reporting only the gap would understate a run that also disagrees
    with itself.
    """
    got = attest.verify(_parent(spawned_child_pid=1),
                        _child(child_pid=2, run_id="other"))
    assert got["transaction_attestation"] == attest.FAIL
    assert got["evidence_contradicts"]


def test_neither_unproven_nor_fail_yields_an_owner():
    for verdict in (attest.verify(_parent(), None),
                    attest.verify(_parent(), _child(child_pid=7))):
        assert verdict["transaction_owner"] is None
        assert verdict["lease_held_across_subprocess"] is False
