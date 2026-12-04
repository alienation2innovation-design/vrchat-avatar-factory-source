"""AF-C1 lane F acceptance: the money path, attacked from outside.

    SUBMIT COUNT == NUMBER OF UNIQUE AUTHORIZED CANDIDATE SLOTS.
    NEVER HIGHER.

Under every hostile condition this lane can construct. The count is
taken from the chaos server's REQUEST TRANSCRIPT, never from the
client's own record of what it did: a client that double-submitted
because it lost track of its state is exactly the client whose ledger
cannot be trusted to report it.

WHAT THESE TESTS GRADE. ``factory/generation/ledger.py`` belongs to a
sibling lane and does not exist at this lane's base commit, so the
subject is ``tools.af.chaos.ReferenceLedger`` — a durable ledger built
only from the frozen seam. Every verdict here is a verdict about the
reference subject. At integration the Lead binds the real ledger behind
``tools.af.chaos.LedgerLike`` and re-runs these unchanged.
"""

from __future__ import annotations

import json

import pytest

from factory.generation import netguard
from factory.generation.remote_contract import RemoteState
from tools.af import chaos


# =====================================================================
# 1. every fault, one at a time, with the invariant asserted for each
# =====================================================================


@pytest.mark.parametrize("fault", chaos.SUBMIT_FAULT_POOL)
def test_one_post_per_slot_under_each_submit_fault(tmp_path, fault):
    """A histogram over random draws is not coverage: a fault that never
    came up is a fault nobody tested. So each one gets its own run."""
    run = chaos.run_chaos_campaign(
        tmp_path / fault.lower(), seed=9000, rate=0.0, slots=2,
        scripted={"submit": [fault, fault]})
    posts = run["submit_posts_by_fingerprint"]
    assert posts, "the campaign never reached the submit path"
    assert max(posts.values()) == 1, f"{fault} caused a duplicate POST"
    assert run["submit_posts_total"] <= run["unique_authorized_slots"]
    assert run["invariants"]["violations"] == []


@pytest.mark.parametrize("fault", chaos.SUBMIT_FAULT_POOL)
def test_a_second_full_pass_over_the_same_slots_costs_nothing(tmp_path,
                                                              fault):
    """The 'somebody ran the command again' case, which is how a
    duplicate payment actually happens in practice."""
    run = chaos.run_chaos_campaign(
        tmp_path / fault.lower(), seed=9000, rate=0.0, slots=2,
        scripted={"submit": [fault, fault]})
    assert max(run["submit_posts_by_fingerprint"].values()) == 1
    assert len(run["second_pass"]) == 2


@pytest.mark.parametrize("seed,rate", [(11, 0.0), (22, 0.3), (33, 0.6),
                                       (44, 0.9), (55, 1.0)])
def test_one_post_per_slot_under_seeded_random_failure(tmp_path, seed, rate):
    run = chaos.run_chaos_campaign(tmp_path / f"s{seed}", seed=seed,
                                   rate=rate, slots=3)
    posts = run["submit_posts_by_fingerprint"]
    assert max(posts.values(), default=0) <= 1
    assert run["invariant_holds"] is True, run["invariants"]["violations"]


def test_the_transcript_records_every_request_it_received(tmp_path):
    run = chaos.run_chaos_campaign(tmp_path / "t", seed=7, rate=0.4,
                                   slots=3)
    assert run["requests_total"] == len(run["transcript"])
    assert run["requests_total"] > 0
    phases = {row["phase"] for row in run["transcript"]}
    assert "submit" in phases


def test_the_server_would_happily_have_taken_a_second_post(tmp_path):
    """The refusal has to come from the LEDGER. A test that proves only
    that the server rejected a duplicate has tested the mock."""
    probe = chaos._double_submit_probe(tmp_path / "double")
    assert probe["ledger_refused"] is True
    assert probe["second_post_reached_the_server"] is False
    assert max(probe["submit_posts_by_fingerprint"].values()) == 1
    assert any("MUST NEVER EXCEED 1" in r for r in probe["refusal_reasons"])


# =====================================================================
# 2. the fail-closed state has no automatic exit
# =====================================================================


def test_reconciliation_is_the_only_way_out_of_outcome_unknown(tmp_path):
    probes = chaos._reconciliation_probes(tmp_path / "recon")
    assert probes["all_stayed_fail_closed"] is True
    assert probes["populated_list_resolved"] is True
    assert probes["no_slot_posted_twice"] is True
    by_name = {p["probe"]: p for p in probes["probes"]}
    assert by_name["list_empty_200"]["final_state"] == \
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
    assert by_name["list_unavailable_501"]["final_state"] == \
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value


def test_create_then_die_leaves_a_task_the_client_never_saw(tmp_path):
    """The case the whole design turns on, end to end: the vendor has a
    task, the client has nothing, and the machine still pays once."""
    run = chaos.run_chaos_campaign(
        tmp_path / "ctd", seed=5, rate=0.0, slots=2,
        scripted={"submit": [chaos.Fault.CREATE_THEN_DIE] * 2},
        reconcile=False)
    posts = run["submit_posts_by_fingerprint"]
    creations = run["server_side_task_creations"]
    assert max(posts.values()) == 1
    assert creations == {fp: 1 for fp in posts}
    assert all(o["final_state"] ==
               RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
               for o in run["outcomes"])


# =====================================================================
# 3. kill and resume — seven checkpoints, real forced termination
# =====================================================================


@pytest.fixture(scope="module")
def killresume(tmp_path_factory):
    """One run, shared: it spawns fourteen real processes and kills
    seven of them, so running it per-assertion would be wasteful without
    being more convincing."""
    return chaos.run_kill_resume(tmp_path_factory.mktemp("killresume"))


def test_all_seven_checkpoints_were_actually_reached(killresume):
    assert [c["checkpoint"] for c in killresume["cases"]] == \
        list(chaos.CHECKPOINTS)
    for case in killresume["cases"]:
        assert case["checkpoint_reached"] is True, case["checkpoint"]


def test_every_kill_was_a_kill_and_not_a_request_to_stop(killresume):
    """'We killed it' and 'we asked it to stop' are different
    experiments. No checkpoint may have been reached by a clean exit."""
    for case in killresume["cases"]:
        assert case["kill"]["method"] in ("popen_kill", "taskkill")
        assert case["kill"]["exit_code"] != 0
    dangerous = [c for c in killresume["cases"]
                 if c["checkpoint"] == "during_post"][0]
    assert dangerous["kill"]["method"] == "taskkill"
    assert dangerous["kill"]["returncode"] == 0


def test_exactly_one_post_survives_every_checkpoint(killresume):
    for case in killresume["cases"]:
        posts = case["submit_posts_by_fingerprint"]
        assert case["post_count_max"] <= 1, case["checkpoint"]
        assert case["invariant_holds"] is True, case["checkpoint"]
        for fingerprint, count in posts.items():
            assert count == 1, (case["checkpoint"], fingerprint)


def test_the_record_on_disk_is_valid_immediately_after_a_kill(killresume):
    """Atomic writes, asserted where it counts: the process was
    destroyed mid-flight and the record is still a whole record."""
    for case in killresume["cases"]:
        assert case["record_valid_immediately_after_kill"] is True, \
            (case["checkpoint"], case["schema_violations_after_kill"])


def test_a_kill_during_the_post_lands_in_the_fail_closed_state(killresume):
    case = [c for c in killresume["cases"]
            if c["checkpoint"] == "during_post"][0]
    assert case["state_after_kill"]["slot-0"] == \
        RemoteState.SUBMITTING.value
    # the vendor DID create the task; the client never learned so
    assert sum(case["server_side_task_creations"].values()) == 1
    # and it took an explicit reconciliation to leave
    assert case["reconcile_run"] is not None
    assert case["state_after_resume"]["slot-0"] == \
        RemoteState.TECHNICAL_PASS.value


def test_every_resume_reaches_a_terminal_or_fail_closed_state(killresume):
    for case in killresume["cases"]:
        assert case["terminal_or_fail_closed"] is True, case["checkpoint"]
        assert case["resume"]["returncode"] == 0, case["checkpoint"]


def test_a_kill_after_vaulting_still_finishes_the_free_local_tail(
        killresume):
    """A crash one step short of the verdict must not strand the slot
    there forever."""
    case = [c for c in killresume["cases"]
            if c["checkpoint"] == "after_vaulted"][0]
    assert case["state_after_kill"]["slot-0"] == RemoteState.VAULTED.value
    assert case["state_after_resume"]["slot-0"] == \
        RemoteState.TECHNICAL_PASS.value
    assert case["post_count_max"] == 1


def test_the_kill_methods_are_named_in_the_report(killresume):
    assert "TerminateProcess" in killresume["kill_methods"]["popen_kill"]
    assert "taskkill /F" in killresume["kill_methods"]["taskkill"]
    assert killresume["verdict"] == "HOLDS"


# =====================================================================
# 3b. two processes, one slot — the finding, and its remedy
# =====================================================================


@pytest.fixture(scope="module")
def concurrency(tmp_path_factory):
    """Sixteen child processes across two arms; run once."""
    return chaos.concurrency_finding(tmp_path_factory.mktemp("conc"),
                                     rounds=8)


def test_the_mitigation_always_holds(concurrency):
    """This assertion is absolute. The lock is the thing standing
    between the wave's central invariant and a second terminal
    window."""
    locked = concurrency["with_lock"]
    assert locked["worst_post_count_for_one_slot"] <= 1, locked["cases"]
    assert locked["rounds_that_paid_twice"] == 0
    assert locked["verdict"] == "HOLDS"


def test_the_locked_arm_does_not_crash_its_children(concurrency):
    """Without the lock, the loser of the race dies on AUTHORIZED ->
    AUTHORIZED or on a Windows os.replace against a file the winner
    holds open. With it, both children exit 0."""
    assert concurrency["with_lock"]["children_that_crashed"] == 0


def test_the_unlocked_arm_is_reported_whether_or_not_it_reproduced(
        concurrency):
    """The reproduction is a RACE, so it is not asserted: a run that
    happens to serialise is a run that did not reproduce, never evidence
    that the defect is absent. What IS asserted is that both arms were
    measured and both are in the report."""
    assert concurrency["without_lock"]["rounds"] == 8
    assert concurrency["verdict"] in ("REPRODUCED_AND_MITIGATED",
                                      "INCONCLUSIVE")
    assert concurrency["finding"]
    assert concurrency["for_the_lead"]


def test_the_frozen_seam_alone_does_not_prevent_the_double_payment():
    """Stated as assertions so the finding cannot quietly become false.

    The frozen contract exports no mutual-exclusion primitive, and its
    one gate is explicitly a pure function that touches no disk. Both
    are correct decisions in themselves — a lock is not an identity, and
    the fingerprint is — but together they mean the guarantee the gate
    is credited with cannot be delivered by the gate.
    """
    import inspect

    from factory.generation import remote_contract

    exported = set(remote_contract.__all__)
    assert not [name for name in exported
                if any(word in name.lower()
                       for word in ("lock", "mutex", "guard", "exclusive"))]
    assert not [name for name in dir(remote_contract)
                if not name.startswith("_")
                and any(word in name.lower()
                        for word in ("lock", "mutex", "flock"))]

    def flat(text: str) -> str:
        return " ".join((text or "").split())

    doc = flat(inspect.getdoc(remote_contract.submit_refusals))
    assert "it is a pure function on purpose" in doc
    assert "touches no disk, opens no socket and has no clock" in doc

    # And the contract's own words on why a lock is not the IDENTITY
    # mechanism -- true, and about a different problem than this one.
    slot_doc = flat(inspect.getdoc(remote_contract.CandidateSlot))
    assert "rather than from a lock a crashed process was holding" \
        in slot_doc


# =====================================================================
# 4. property campaign
# =====================================================================


def test_the_property_campaign_holds_over_ten_seeds():
    campaign = chaos.run_property_campaign(
        [1, 2, 3, 5, 8, 13, 21, 34, 55, 89], slots=3, steps=80)
    assert campaign["counterexamples"] == []
    assert campaign["verdict"] == "HOLDS"
    assert campaign["total_invariant_checks"] > 1000
    assert campaign["invariant_selftest"]["all_invariants_can_fail"] is True


# =====================================================================
# 5. the secret sweep, over real produced bytes
# =====================================================================


@pytest.fixture(scope="module")
def sweep(tmp_path_factory):
    return chaos.build_secret_sweep(tmp_path_factory.mktemp("sweep"))


def test_the_sweep_walked_something(sweep):
    """Wave N1's rule: a scan that silently walked nothing passes every
    assertion."""
    assert sweep["produced_tree"]["scanned_files"] > 0
    assert sweep["produced_tree"]["scanned_bytes"] > 0
    assert sweep["positive_control"]["control_passed"] is True


def test_partial_downloads_were_produced_and_swept(sweep):
    """`.part` leftovers are exactly where a careless implementation
    parks a signed URL, so the sweep must have some to look at."""
    assert sweep["part_files_count"] > 0
    assert ".part" in sweep["produced_tree"]["scanned_extensions"]


def test_no_canary_reached_any_produced_byte(sweep):
    assert sweep["produced_tree_hits"] == []
    assert sweep["temp_tree_hits"] == []
    assert sweep["verdict"] == "CLEAN"


def test_the_reveal_count_is_one_per_transport(sweep):
    assert sweep["chaos_secret_reveal_sites"] == 1
    assert sweep["chaos_url_reveal_sites"] == 1


def test_the_traceback_probes_are_clean_and_capable(sweep):
    assert sweep["traceback_probe"]["clean"] is True
    assert sweep["traceback_probe"]["probe_is_capable"] is True
    assert sweep["transport_traceback_probe"]["clean"] is True


# =====================================================================
# 6. the guard, as committed evidence
# =====================================================================


def test_this_lane_cannot_reach_a_live_provider():
    report = netguard.guard_report("api.example-provider.invalid",
                                   allowed_hosts=("api.example-provider."
                                                  "invalid",))
    assert report["allowed"] is False
    # NOT `in_worktree is True`: that was this lane's own location and
    # is false now the code is in the main repo. The property is that
    # the call is refused with reasons -- and the worker-lane refusal
    # itself is pinned, injected, in tests/unit/generation_chaos/
    # test_guard_provenance.py so it means the same thing everywhere.
    assert report["refusals"], "the guard must say why"
    assert report["under_pytest"] is True
    assert len(report["refusals"]) >= 2


def test_the_mock_server_is_still_permitted():
    """A guard that broke the loopback tests would be switched off
    within the hour."""
    assert netguard.guard_report("127.0.0.1")["allowed"] is True


def test_every_report_says_what_it_was_run_against(tmp_path):
    subject = chaos.subject_under_test()
    assert "ReferenceLedger" in subject["ledger_implementation"]
    assert "afgen-c1-ledger" in subject["why_not_the_real_ledger"]
    assert len(subject["frozen_seam"]["remote_contract_sha256"]) == 64
    assert len(subject["frozen_seam"]["ledger_schema_sha256"]) == 64
    assert json.dumps(subject)          # serialisable, for the reports
