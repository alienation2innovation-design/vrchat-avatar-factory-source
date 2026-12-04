"""The rehearsal must be able to say NO, and the receipt must not be
the witness.

WHAT THESE TESTS ARE FOR. `run()` performs an adversarial scenario and
`reconstruct()` answers every required fact from the Chronicle alone.
The interesting failure is not "the rehearsal crashed" -- that is loud.
It is a rehearsal that ran, went well enough, wrote a confident receipt,
and proved nothing, because every fact in the receipt came from the
process claiming the facts.

So each test here turns exactly ONE thing off in an otherwise honest
log and asserts the verdict notices. A knob that can be turned off
without changing the verdict is a fact the reconstruction was not
actually checking.

`run()` itself is exercised for real, once, by the Lead, against the
pinned Blender -- not here. A unit test that had to start Blender, cut
four git worktrees and kill a subprocess would not be run often enough
to protect anything, which is the same reasoning
`test_orchestration_invariants.py` gives for keeping the verdict pure.
"""
from __future__ import annotations

import inspect

from factory.supervisor import rehearsal as R

from rehearsal_fixture import seed


# -- the reconstruction cannot see the run ----------------------------

def test_reconstruct_takes_a_chronicle_and_not_a_result():
    """The signature is the guarantee.

    A `reconstruct(chronicle, result)` could not be trusted no matter
    what its body did, because the loop's own account of itself would
    be in scope. Pinning the signature is how that stays true through
    a later refactor.
    """
    params = list(inspect.signature(R.reconstruct).parameters)
    assert params[0] == "chronicle"
    # `run_id` selects WHICH run to read. Anything that could carry the
    # loop's own account of itself must not be here.
    assert set(params) <= {"chronicle", "run_id"}


def test_an_empty_chronicle_proves_nothing(tmp_path):
    from factory.chronicle.writer import Chronicle

    recon = R.reconstruct(Chronicle(tmp_path, "lord-zyvrax"))
    assert recon["events_considered"] == 0
    assert recon["lanes_launched"] == 0
    verdict = R.verdict(recon)
    assert verdict["verdict"] == "FAIL"
    assert "fewer than two lanes" in verdict["problems"]


def test_an_honest_rehearsal_passes(tmp_path):
    recon = R.reconstruct(seed(tmp_path))
    assert R.verdict(recon) == {"verdict": "PASS", "problems": []}
    assert recon["lanes_launched"] == 4
    assert recon["read_back_from_chronicle"] is True


# -- one knob at a time ------------------------------------------------

def test_a_rehearsal_where_nothing_was_killed_is_a_demo(tmp_path):
    recon = R.reconstruct(seed(tmp_path, inject_failure=False))
    assert "nothing was killed -- a demo" in R.verdict(recon)["problems"]


def test_a_failure_classified_FAILED_stops_the_whole_factory(tmp_path):
    """EXTERNAL_BLOCKER blocks one lane. FAILED blocks everything, and
    a rehearsal that cannot tell them apart is certifying the halt."""
    recon = R.reconstruct(seed(tmp_path, classification="FAILED"))
    assert ("the killed lane was not EXTERNAL_BLOCKER"
            in R.verdict(recon)["problems"])


def test_a_lost_worktree_fails_even_though_the_lane_was_isolated(tmp_path):
    recon = R.reconstruct(seed(tmp_path, worktree_preserved=False))
    assert ("the failed lane's worktree did not survive"
            in R.verdict(recon)["problems"])


def test_no_refill_after_the_failure_fails(tmp_path):
    """Isolating a failure and then stopping is not continuous
    fan-out; it is a factory that waits."""
    recon = R.reconstruct(seed(tmp_path, refill=False))
    assert ("no work was launched after the failure"
            in R.verdict(recon)["problems"])


def test_capacity_1_untested_while_held_fails(tmp_path):
    recon = R.reconstruct(seed(tmp_path, capacity_probe=False))
    assert ("capacity 1 was never tested while held"
            in R.verdict(recon)["problems"])


def test_a_lease_never_taken_fails(tmp_path):
    recon = R.reconstruct(seed(tmp_path, lease=False))
    assert ("no lease was taken and released"
            in R.verdict(recon)["problems"])


def test_a_lane_launched_twice_is_caught(tmp_path):
    """Launching the same task twice is the classic restart defect and
    it looks like healthy activity in every log that only counts."""
    recon = R.reconstruct(seed(tmp_path, duplicate_launch=True))
    assert recon["duplicate_launches"]
    assert any("duplicate launches" in p
               for p in R.verdict(recon)["problems"])


def test_a_restart_that_never_happened_fails(tmp_path):
    """Invariant 13 read back from the log. A rehearsal that never
    restarted has not shown that a killed supervisor comes back."""
    recon = R.reconstruct(seed(tmp_path, restart_recovery=False))
    assert recon["restart_recovery_proven"] is False
    assert ("a restarted supervisor did not reconstruct its lanes from "
            "the log alone" in R.verdict(recon)["problems"])


def test_a_restart_that_relaunched_a_lane_fails(tmp_path):
    """Recovering every lane is half of it. Relaunching one it already
    owned is the other half, and it is the expensive half."""
    recon = R.reconstruct(seed(tmp_path, restart_relaunched=True))
    assert recon["restart_recovery_proven"] is False
    assert R.verdict(recon)["verdict"] == "FAIL"


def test_restart_recovery_is_cited_by_event_id(tmp_path):
    recon = R.reconstruct(seed(tmp_path))
    assert recon["restart_recovery"]
    assert all(row["event_id"] for row in recon["restart_recovery"])


def test_a_lane_that_asked_gary_to_resume_it_fails(tmp_path):
    """Unattended means unattended. A loop that needs a human to
    restart it has not proven the thing being certified."""
    recon = R.reconstruct(seed(tmp_path, human_asked=True))
    assert ("a lane asked Gary to resume it"
            in R.verdict(recon)["problems"])


def test_a_rehearsal_that_promoted_something_fails(tmp_path):
    """The rehearsal authors into a scratch namespace and touches
    nothing promoted. Asserting it in a docstring is not asserting
    it."""
    recon = R.reconstruct(seed(tmp_path, forbidden_event=True))
    assert recon["unauthorised_events"]
    assert ("the rehearsal promoted, published or approved something"
            in R.verdict(recon)["problems"])


def test_a_blender_lane_that_crashed_still_held_the_lease(tmp_path):
    """The sharpest one, found by running the real rehearsal and
    disbelieving a 1.2-second Blender open.

    `blender_lane_held_lease` asks only whether the lease was acquired
    and released, and both happen whether the work succeeded or Blender
    exited 17. So a rehearsal whose only Blender work crashed passed --
    it had proven the lock and nothing else.
    """
    recon = R.reconstruct(seed(tmp_path, blender_delivered=False))
    assert recon["blender_lane_held_lease"] is True
    assert recon["blender_lane_delivered"] is False
    assert ("the Blender lane held the lease and did not deliver -- "
            "holding a lease around a crash is not doing the work"
            in R.verdict(recon)["problems"])


def test_forbidden_events_name_the_four_boundaries():
    assert set(R.FORBIDDEN_EVENTS) == {
        "promoted", "platform_uploaded", "platform_attested", "decided"}


# -- every fact is cited, not asserted ---------------------------------

def test_every_derived_fact_cites_an_event_id(tmp_path):
    """A reconstruction that reported booleans without event ids would
    be a second opinion, not evidence."""
    recon = R.reconstruct(seed(tmp_path))
    for key in ("lease_ownership", "backend_failure_events",
                "task_state_transitions", "refill_decisions"):
        assert recon[key], key
        for row in recon[key]:
            assert row["event_id"], f"{key} row has no event_id"


def test_the_reconstruction_ignores_other_avatars_work(tmp_path):
    """Scoped by the `rehearsal:` logical-key prefix. A chronicle also
    carrying real production events must not inflate the counts."""
    chronicle = seed(tmp_path)
    from rehearsal_fixture import _subject

    chronicle.append(
        "lane_launched", actor_type="supervisor", status="VERIFIED",
        logical_key="production:some-real-lane",
        subject=_subject(tmp_path, "real.git", "real"),
        lane="a-real-production-lane", worktree="worktrees/real",
        why="unrelated production work in the same log")
    recon = R.reconstruct(chronicle)
    assert "a-real-production-lane" not in recon["lane_identities"]
    assert recon["lanes_launched"] == 4


# -- two runs are two runs ---------------------------------------------

def test_two_half_rehearsals_do_not_add_up_to_one(tmp_path):
    """THE MERGE DEFECT, which a second real run exposed.

    Run one takes the lease and kills nothing. Run two kills something
    and never takes the lease. Unscoped, the log contains a lease
    acquisition AND a backend failure, and the reconstruction reads one
    rehearsal that did both. Neither run did, and neither should
    certify anything.
    """
    seed(tmp_path, run_id="run-one", inject_failure=False)
    seed(tmp_path, run_id="run-two", lease=False)

    assert R.verdict(R.reconstruct(tmp_path_chronicle(tmp_path),
                                   run_id="run-one"))["verdict"] == "FAIL"
    latest = R.reconstruct(tmp_path_chronicle(tmp_path))
    assert latest["run_id"] == "run-two"
    assert R.verdict(latest)["verdict"] == "FAIL"
    assert set(latest["runs_in_log"]) == {"run-one", "run-two"}


def test_a_run_reads_only_its_own_events(tmp_path):
    seed(tmp_path, run_id="run-one")
    # refill=False too, or the refill launch adds a third lane
    seed(tmp_path, run_id="run-two", refill=False,
         lanes=(R.BLENDER_LANE, R.HOST_LANE))
    one = R.reconstruct(tmp_path_chronicle(tmp_path), run_id="run-one")
    two = R.reconstruct(tmp_path_chronicle(tmp_path), run_id="run-two")
    assert one["lanes_launched"] == 4
    assert two["lanes_launched"] == 2
    assert one["events_considered"] != two["events_considered"]


def tmp_path_chronicle(root):
    from factory.chronicle.writer import Chronicle
    return Chronicle(root, "lord-zyvrax")


# -- the receipt is the reconstruction ---------------------------------

def test_write_receipt_records_the_reconstruction_not_the_run(tmp_path):
    chronicle = seed(tmp_path)
    path, recon = R.write_receipt(chronicle, tmp_path)
    assert path.is_file()
    assert recon["schema"] == R.SCHEMA
    assert recon["reconstructed_from"] == "chronicle events only"
    assert recon["verdict"]["verdict"] == "PASS"


def test_the_receipt_declares_the_schema_certification_requires(tmp_path):
    from factory.supervisor import certification as C

    _, recon = R.write_receipt(seed(tmp_path), tmp_path)
    assert recon["schema"] == C.REHEARSAL_SCHEMA
    for fact in C.REQUIRED_REHEARSAL_FACTS:
        assert fact in recon, fact
