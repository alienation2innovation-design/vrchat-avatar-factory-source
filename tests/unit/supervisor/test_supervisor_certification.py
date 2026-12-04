"""The Supervisor is not certified, and the reason must be specific.

`tools/af/schedule.py::cycle()` -- the continuous loop -- has NEVER RUN
IN PRODUCTION. Two independent sources record zero fleet snapshots. It
is written, documented, unit-tested and unproven, and certifying it on
that basis would be certifying an untested path.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from factory.supervisor import certification as C

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def test_the_live_supervisor_certification_names_all_three():
    """All three requirements, each by name, and NOT a bare verdict.

    On 2026-09-05 this file said the Supervisor was not certified, and
    it was right twice over: the loop had never run, and 29 of 73
    sanctioned Blender writers ran outside any owned transaction. Both
    closed in one session, so the assertion has to change -- and the
    way it changes matters. Asserting `verdict == CERTIFIED` alone
    would go green again the day someone deletes a requirement, which
    is the cheapest way to certify anything.

    So each requirement is resolved BY NAME and each must PASS. A
    fourth requirement appearing here fails this test until a human has
    looked at it, which is the intent.
    """
    report = C.certify(REPO_ROOT)
    by_name = {row["requirement"]: row["status"]
               for row in report["requirements"]}
    assert by_name == {
        # UNMEASURED, not PASS, and REVERTED FROM PASS on the same day it
        # flipped. The static census is clean; it is a reachability
        # argument over a source scan and a contract file, and no
        # chronicle event records a production Blender transaction
        # running inside an owned lease. A derived count is not
        # evidence.
        "BLENDER_TRANSACTIONS_OWNED": C.UNMEASURED,
        # FAIL, and reverted from PASS the same day it was kept. The
        # ten REQUIRED_REHEARSAL_FACTS still hold; ruling sec 5 asks a
        # different question in six parts, and three of them have no
        # witnessing event.
        "LOOP_PRODUCTION_PROVEN": C.FAIL,
        "ORCHESTRATION_INVARIANTS": C.PASS,
    }
    assert report["blocking"] == ["BLENDER_TRANSACTIONS_OWNED",
                                  "LOOP_PRODUCTION_PROVEN"]
    assert report["verdict"] == C.NOT_CERTIFIED


def test_certification_grants_authoring_and_nothing_else():
    """What CERTIFIED now means, spelled out where it can be read.

    It permits the Supervisor to take the capacity-1 lease and author
    CANDIDATE geometry unattended. It is not promotion, not publishing,
    not Gary's visual approval, and not physical QA -- four boundaries
    that stay four.
    """
    meaning = C.certify(REPO_ROOT)["what_certification_would_mean"]
    assert "candidate geometry unattended" in meaning
    for never in ("promote", "publish", "approval", "weaken",
                  "licensing"):
        assert never in meaning.lower(), never


def test_every_sanctioned_writer_is_covered_and_none_went_missing():
    """The coverage half, measured rather than taken from the verdict.

    `uncovered == 0` is only meaningful if the POPULATION is honest, so
    the live census and the committed contract are compared directly:
    a writer that vanished from the contract would drop out of
    `uncovered` and look exactly like progress.

    THE POPULATION IS THE UNLEASED ONE. This read
    `set(census.blend_writers(REPO_ROOT)) == contract` -- every writer,
    leased or not. That was true on 2026-09-05 only because no tracked
    writer took the lease yet, so the two sets coincided by accident.
    The contract's own `what` is "every tracked module that mutates
    Blender and DOES NOT take the capacity-1 writer lease", and
    `test_the_contract_does_not_list_already_protected_modules` fails
    any entry that takes it ("delete these lines; they take the lease
    now"). From 2026-09-11 the Lord Z stages assert the inherited
    transaction in their own bodies, and the old form made this test
    and that one contradict each other: no contract could satisfy both.
    `lease.unleased_blend_writers` is the population the contract
    records, the one `test_A_detector_population_equals_contract_accounted`
    binds, and the one whose disappearance would look like progress.
    """
    from factory.supervisor import census, lease

    live = set(lease.unleased_blend_writers(REPO_ROOT))
    contract = {p["path"] for p in
                census.write_path_classifications(REPO_ROOT)["paths"]}
    assert live == contract, sorted(live ^ contract)

    coverage = census.launcher_coverage(REPO_ROOT)
    assert coverage["uncovered"] == []

    # DERIVED, not pinned. This read `== 73` while the contract listed
    # 77 paths, 73 of them sanctioned -- a number that had to be edited
    # by hand every time a classification changed, and which failed on
    # the removal of 27 entries that were never Blender writers at all.
    # `launcher_coverage` takes its population from the SANCTIONED rows
    # of the contract, so that is what it is compared against.
    sanctioned = [p for p in
                  census.write_path_classifications(REPO_ROOT)["paths"]
                  if p["classification"] == "SANCTIONED_WRITER_NEEDS_LEASE"]
    assert coverage["writers"] == len(sanctioned)
    assert coverage["writers"] > 0, "an empty population covers nothing"


def test_the_census_is_not_its_own_launcher():
    """Widening the launcher glob to `factory/` matched census.py
    itself, which contains `lb_unity.run_stage` and `blender_job`
    because it SEARCHES for them. It launches nothing, and it was being
    reported as a delegating launcher that owns its transaction."""
    from factory.supervisor import census

    owning = [row["launcher"] for row in census.launchers(REPO_ROOT)]
    assert not [name for name in owning
                if name.startswith("factory/supervisor/")], owning
    assert "factory/build.py" in owning


def test_the_loop_ran_and_three_of_six_conditions_still_have_no_witness():
    """The rehearsal is real. It is not the same as the ruling.

    THIS TEST USED TO ASSERT PASS. It was not relaxed -- the check above
    it was TIGHTENED, and this is what the tighter check reports. The
    receipt exists and every one of the ten `REQUIRED_REHEARSAL_FACTS`
    re-derives from the chronicle, which is exactly what the previous
    version measured and is still true.

    What no one had checked is that those ten facts are not the six
    conditions in ruling sec 5. Conditions 1 and 2 -- the implementation
    is complete, its tests pass -- are properties of a tree and of a
    pytest exit code, and no chronicle event cites either. Condition 5
    is worse than unwitnessed: the event that claims it is contradicted
    by the run it describes.

    The honest way out is still the one the old docstring named: RUN THE
    REHEARSAL AGAIN -- `python tools/af/run_rehearsal.py` -- with a
    supervisor that actually dies, and emit an event citing a
    `tools/af/runner.py` record for conditions 1 and 2. Not to relax
    this.
    """
    row = C.loop_production_proven(REPO_ROOT)
    assert row["status"] == C.FAIL, row["why"]
    unwitnessed = {c["condition"] for c in row["unwitnessed_conditions"]}
    assert unwitnessed == {"1_implementation_complete",
                           "2_tests_pass",
                           "5_restart_recovery_exercised"}, unwitnessed

    # the ten derived facts have NOT regressed -- that work stands
    derived, why = C._rederive(REPO_ROOT, "lord-zyvrax")
    assert derived is not None, why
    assert derived["events_considered"] >= 10
    assert all(derived[fact] for fact in C.REQUIRED_REHEARSAL_FACTS)


def test_the_missing_rehearsal_is_named_as_the_blocker(tmp_path):
    row = C.loop_production_proven(tmp_path)
    assert row["status"] == C.FAIL
    assert "never run in production" in row["why"]
    assert len(row["what_a_rehearsal_must_show"]) == 10


def test_a_rehearsal_with_one_lane_proves_nothing(tmp_path):
    _write(tmp_path, lanes_launched=1)
    row = C.loop_production_proven(tmp_path)
    assert row["status"] == C.FAIL
    assert "fewer than two lanes" in row["why"]


def test_a_rehearsal_where_nothing_failed_is_a_demo(tmp_path):
    _write(tmp_path, backend_failure_injected=False)
    row = C.loop_production_proven(tmp_path)
    assert row["status"] == C.FAIL
    assert "a demo" in row["why"]


def test_a_loop_reporting_its_own_success_is_refused(tmp_path):
    """The loop is the thing being tested; it cannot be the witness."""
    _write(tmp_path, read_back_from_chronicle=False)
    row = C.loop_production_proven(tmp_path)
    assert row["status"] == C.FAIL
    assert "the thing being tested" in row["why"]


def test_an_incomplete_receipt_names_what_is_missing(tmp_path):
    _write(tmp_path, drop=("frontier_refilled", "worktree_preserved"))
    row = C.loop_production_proven(tmp_path)
    assert row["status"] == C.FAIL
    assert set(row["missing"]) == {"frontier_refilled",
                                   "worktree_preserved"}


def test_ten_derived_facts_are_not_the_six_ruling_conditions(tmp_path):
    """A receipt that answers everything asked of it, and still FAILs.

    This is the whole point of the ruling gate. `_write(corroborate=True)`
    satisfies all ten `REQUIRED_REHEARSAL_FACTS` and they re-derive
    cleanly -- and the flag is still FAIL, because a chronicle cannot
    witness "the implementation is complete" or "its tests pass". Those
    two need a committed run record. Until one is cited, this gate is
    unsatisfiable BY DESIGN, and that is the measurement, not a bug.
    """
    _write(tmp_path, corroborate=True)
    row = C.loop_production_proven(tmp_path)
    assert row["status"] == C.FAIL
    unwitnessed = {c["condition"] for c in row["unwitnessed_conditions"]}
    assert {"1_implementation_complete", "2_tests_pass"} <= unwitnessed


def test_certification_fails_on_transactions_and_on_the_loop(tmp_path):
    """Two blockers now, not one.

    The old name said "the other two" because the loop was assumed
    settled. It is not: a corroborated receipt still leaves ruling
    conditions 1 and 2 unwitnessed, so the loop blocks alongside the
    unowned Blender transactions.
    """
    _write(tmp_path, corroborate=True)
    report = C.certify(tmp_path)
    assert report["verdict"] == C.NOT_CERTIFIED
    assert "BLENDER_TRANSACTIONS_OWNED" in report["blocking"]
    assert "LOOP_PRODUCTION_PROVEN" in report["blocking"]


def test_unmeasured_is_not_a_pass(tmp_path):
    """This used to pin ORCHESTRATION_INVARIANTS as permanently
    blocking, which was true only while its tests did not exist. The
    principle is what must hold: any requirement that cannot be measured
    blocks, and none of them may quietly become a pass by default."""
    report = C.certify(tmp_path)
    unmeasured = [r["requirement"] for r in report["requirements"]
                  if r["status"] == C.UNMEASURED]
    assert unmeasured, "an empty tree measured everything successfully"
    for requirement in unmeasured:
        assert requirement in report["blocking"]
    assert report["verdict"] == C.NOT_CERTIFIED
    assert "UNMEASURED is not a pass" in report["why_fail_closed"]


def test_certification_does_not_widen_into_promotion():
    report = C.certify(REPO_ROOT)
    meaning = report["what_certification_would_mean"]
    for never in ("promote", "publish", "approval", "weaken"):
        assert never in meaning.lower()


def _write(root, drop=(), corroborate=False, **over):
    """Hand-author a receipt.

    `corroborate=False` by default ON PURPOSE: most of these cases are
    about a receipt that fails its own shape checks, and those must fail
    before the chronicle is ever consulted. The cases that expect a PASS
    have to seed the log too, because a receipt on its own is no longer
    evidence of anything -- see
    `test_a_receipt_nothing_corroborates_certifies_nothing`.
    """
    if corroborate:
        from rehearsal_fixture import seed
        from factory.supervisor import rehearsal as R

        _, derived = R.write_receipt(seed(root), root)
        facts = dict(derived)
    else:
        facts = {k: True for k in C.REQUIRED_REHEARSAL_FACTS}
        facts.update({"schema": C.REHEARSAL_SCHEMA, "lanes_launched": 2,
                      "consolidated_reports": 1})
    facts.update(over)
    for key in drop:
        facts.pop(key, None)
    path = C.rehearsal_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(facts, indent=2), encoding="utf-8")


def test_a_receipt_nothing_corroborates_certifies_nothing(tmp_path):
    """THE FALSE GREEN THIS MODULE USED TO CONTAIN.

    Every fact in the receipt says True and no chronicle event exists.
    Before the re-derivation, writing this one JSON file was enough to
    certify that the continuous loop had run in production.
    """
    _write(tmp_path)
    row = C.loop_production_proven(tmp_path)
    assert row["status"] == C.FAIL
    assert "not corroborated by a single chronicle event" in row["why"]


def test_an_edited_receipt_does_not_survive_re_derivation(tmp_path):
    """The log said the lane was killed; the receipt says it was not.
    The log wins, and the disagreement is named rather than averaged."""
    _write(tmp_path, corroborate=True, worktree_preserved=False)
    row = C.loop_production_proven(tmp_path)
    assert row["status"] == C.FAIL
    assert "do not survive re-derivation" in row["why"]
    assert "worktree_preserved" in row["disagreements"]


def test_a_receipt_matching_a_failing_log_still_fails(tmp_path):
    """A receipt can be perfectly honest about a rehearsal that did not
    pass. Agreement is necessary and it is not sufficient."""
    from rehearsal_fixture import seed
    from factory.supervisor import rehearsal as R

    R.write_receipt(seed(tmp_path, inject_failure=False), tmp_path)
    row = C.loop_production_proven(tmp_path)
    assert row["status"] == C.FAIL


# the invariant requirement must be able to say NO --------------------

def test_a_lost_invariant_fails_the_requirement(tmp_path):
    """Not 'the suite is green'. A green suite that lost invariant 3 in
    a refactor is still green, and the requirement it stopped checking
    is the one that lets two Blender lanes corrupt each other."""
    from factory.supervisor import certification as C

    suite = tmp_path / C.INVARIANT_SUITE
    suite.parent.mkdir(parents=True, exist_ok=True)
    source = (pathlib.Path(C.INVARIANT_SUITE).read_text(encoding="utf-8")
              .replace(f"def {C.INVARIANT_NODES[3]}(",
                       "def _retired_during_a_refactor("))
    suite.write_text(source, encoding="utf-8")

    row = C.orchestration_invariants(tmp_path)
    assert row["status"] == C.FAIL
    assert "3" in row["missing"]
    assert "paragraph" in row["why"]


def test_all_fourteen_are_present_today():
    from factory.supervisor import certification as C
    row = C.orchestration_invariants(".")
    assert row["status"] == C.PASS
    assert row["covered"] == 14


def test_a_missing_suite_is_unmeasured_not_passed(tmp_path):
    from factory.supervisor import certification as C
    assert C.orchestration_invariants(tmp_path)["status"] == C.UNMEASURED
