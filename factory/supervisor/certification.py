"""Is the Supervisor allowed to run the factory unattended? Not yet.

THE FINDING THAT MADE THIS A GATE RATHER THAN A NOTE. A reachability
audit established, from two independent sources, that
`tools/af/schedule.py::cycle()` -- the continuous probe / reconcile /
compute-frontier / fan-out / verify / refill loop -- **HAD NEVER RUN IN
PRODUCTION.** Zero fleet snapshots existed. The real launch path is
`wave.launch()`, and exactly one gate inside it covers every worker
spawn in practice.

Certifying autonomy on that basis would have been certifying an
untested path, which is precisely the false-green class this factory
exists to refuse. `docs/PRE-HUMAN-TEST-GATE.md` was written because a
person wore a build that every local report called green; this is the
same mistake with a robot in the chair instead.

**2026-09-05: requirement 2 is now MET, and it is the only one that
moved.** `factory/supervisor/rehearsal.py` ran the adversarial scenario
against the pinned Blender on the promoted master -- four lanes in four
real worktrees, one holding the capacity-1 lease while a second process
was refused it, one killed mid-run, a cold restart reconstructing every
lane from the log alone, and the frontier refilled while the failure
still stood. Requirements 1 and 3 are unchanged, and 1 still blocks.

THREE REQUIREMENTS, and all three must hold:

  1. BLENDER TRANSACTIONS OWNED -- every reachable production mutation
     path participates in the capacity-1 lease or is proven isolated.
  2. THE LOOP HAS ACTUALLY RUN -- an end-to-end production rehearsal,
     with a receipt naming what it launched, what failed, and what it
     recovered from, AND every fact in that receipt independently
     RE-DERIVED from the chronicle. The receipt is a convenience; the
     log is the evidence. A receipt believed on its own word would mean
     anything able to write one path could certify the loop.
  3. THE ORCHESTRATION INVARIANTS PASS -- the fourteen acceptance tests
     that say two independent lanes launch without a human, a backend
     failure on one lane does not halt the others, and a PARTIAL result
     cannot be integrated because the worker said PASS.

WHAT THE REHEARSAL MUST SHOW, and why each: two lanes, one holding the
Blender lease and one host-side; the host-side lane's backend killed
mid-run; and then, read back FROM THE CHRONICLE ALONE, that the Blender
lane continued, the killed lane was classified EXTERNAL_BLOCKER with its
worktree preserved, the frontier refilled with no human input, and
exactly one consolidated report was produced. Reading it from the
chronicle rather than from the loop's own stdout is the point: a loop
that reports its own success is the thing being tested.

This module REPORTS. It does not run a rehearsal, launch a worker, or
grant itself anything.
"""
from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "af-supervisor-certification/1"
REHEARSAL_NAME = "supervisor-rehearsal.json"
REHEARSAL_SCHEMA = "af-supervisor-rehearsal/1"

CERTIFIED = "SUPERVISOR_AUTONOMY_CERTIFIED"
NOT_CERTIFIED = "NOT_CERTIFIED"

PASS = "PASS"
FAIL = "FAIL"
UNMEASURED = "UNMEASURED"

#: What a rehearsal receipt must be able to answer. Each one is a
#: separate way the loop could look fine and not be.
REQUIRED_REHEARSAL_FACTS = (
    "lanes_launched",              # more than one, without a human
    "blender_lane_held_lease",     # the capacity-1 resource was taken
    "backend_failure_injected",    # something was actually killed
    "unaffected_lane_continued",   # the failure was isolated
    "blocked_lane_classified",     # EXTERNAL_BLOCKER, not FAILED
    "worktree_preserved",          # state survived the kill
    "frontier_refilled",           # capacity was reused with no human
    "consolidated_reports",        # exactly one, not one per worker
    "read_back_from_chronicle",    # not from the loop's own stdout
    "restart_recovery_proven",     # a cold read found every lane, twice-launched none
)


def _row(name, status, why, **detail):
    out = {"requirement": name, "status": status, "why": why}
    out.update(detail)
    return out


def rehearsal_path(repo_root, avatar_id="lord-zyvrax") -> Path:
    from factory.chronicle.writer import CHRONICLE_DIR
    return Path(repo_root) / CHRONICLE_DIR / avatar_id / REHEARSAL_NAME


def loop_production_proven(repo_root, avatar_id="lord-zyvrax") -> dict:
    """Has the continuous loop ever actually run, end to end?"""
    path = rehearsal_path(repo_root, avatar_id)
    if not path.is_file():
        return _row(
            "LOOP_PRODUCTION_PROVEN", FAIL,
            "no rehearsal receipt exists. `tools/af/schedule.py::cycle()` "
            "has never run in production -- zero fleet snapshots -- so "
            "the continuous loop is written, documented, unit-tested and "
            "UNPROVEN",
            expected_at=str(path),
            what_a_rehearsal_must_show=list(REQUIRED_REHEARSAL_FACTS))

    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("schema") != REHEARSAL_SCHEMA:
        return _row("LOOP_PRODUCTION_PROVEN", FAIL,
                    f"receipt declares schema {receipt.get('schema')!r}, "
                    f"not {REHEARSAL_SCHEMA!r}")

    missing = [fact for fact in REQUIRED_REHEARSAL_FACTS
               if fact not in receipt]
    if missing:
        return _row(
            "LOOP_PRODUCTION_PROVEN", FAIL,
            f"the receipt does not answer {len(missing)} of the "
            f"{len(REQUIRED_REHEARSAL_FACTS)} facts a rehearsal exists to "
            f"establish", missing=missing)

    if receipt.get("lanes_launched", 0) < 2:
        return _row("LOOP_PRODUCTION_PROVEN", FAIL,
                    "a rehearsal with fewer than two lanes proves nothing "
                    "about isolation or refill")
    if not receipt.get("backend_failure_injected"):
        return _row("LOOP_PRODUCTION_PROVEN", FAIL,
                    "no failure was injected, so lane isolation was never "
                    "exercised -- a rehearsal where nothing goes wrong is "
                    "a demo")
    if not receipt.get("read_back_from_chronicle"):
        return _row("LOOP_PRODUCTION_PROVEN", FAIL,
                    "the outcome was not read back from the chronicle. A "
                    "loop that reports its own success is the thing being "
                    "tested")

    # THE RECEIPT IS NOT THE WITNESS. Everything above reads a JSON file
    # and believes it, which means `echo '{"backend_failure_injected":
    # true, ...}' > chronicle/<avatar>/supervisor-rehearsal.json`
    # certified the loop. That is the false-green class this module was
    # written to refuse, sitting inside the module. So the facts are
    # RE-DERIVED from the chronicle and the receipt has to agree with
    # the derivation before any of it counts.
    derived, why = _rederive(repo_root, avatar_id)
    if derived is None:
        return _row("LOOP_PRODUCTION_PROVEN", UNMEASURED,
                    f"the receipt could not be checked against the "
                    f"chronicle: {why}", receipt=str(path))
    if not derived.get("events_considered"):
        return _row(
            "LOOP_PRODUCTION_PROVEN", FAIL,
            "the receipt is not corroborated by a single chronicle "
            "event. A file asserting that a rehearsal went well is not "
            "a rehearsal having gone well -- anything that can write "
            "this path could certify the loop.",
            receipt=str(path), events_considered=0)

    disagreements = {
        fact: {"receipt": receipt.get(fact), "derived": derived.get(fact)}
        for fact in REQUIRED_REHEARSAL_FACTS
        if receipt.get(fact) != derived.get(fact)}
    if disagreements:
        return _row(
            "LOOP_PRODUCTION_PROVEN", FAIL,
            f"{len(disagreements)} of the {len(REQUIRED_REHEARSAL_FACTS)} "
            f"required facts do not survive re-derivation from the "
            f"chronicle. The receipt was edited, is stale, or describes "
            f"a run this log does not contain.",
            disagreements=disagreements, receipt=str(path))

    from factory.supervisor import rehearsal

    verdict = rehearsal.verdict(derived)
    if verdict["verdict"] != PASS:
        return _row("LOOP_PRODUCTION_PROVEN", FAIL,
                    "re-derived from the chronicle, the rehearsal does "
                    "not pass its own verdict",
                    problems=verdict["problems"], receipt=str(path))

    # THE TEN DERIVED FACTS ARE NOT GARY'S SIX CONDITIONS, and until
    # now nothing mapped one onto the other. Ruling sec 5 of
    # docs/r14/LIVE-ARCHITECTURE-RECONCILIATION.md requires: (1) the
    # implementation is complete; (2) its tests pass; (3) it runs; (4)
    # the adversarial two-lane scenario occurs; (5) restart recovery is
    # exercised; (6) the result is reconstructed from Chronicle
    # evidence. `REQUIRED_REHEARSAL_FACTS` answers 3, 4 and 6 and does
    # not answer 1, 2 or 5 -- so every fact above could hold while
    # three of the six conditions had no witness at all.
    #
    # Condition 5 is the one that was actually claimed and is actually
    # absent. `rehearsal._restart_recovery` builds a fresh `Chronicle`
    # OBJECT inside the running process; its own docstring says "The
    # failure this exercises is not a crash." No supervisor process
    # ends and none starts. The only `killed_pid` in the run is the
    # lane-c WORKER, which is the lane the rehearsal was designed to
    # kill. And `relaunched_nothing` is derived from
    # `duplicate_launches`, which counts repeated `logical_key`s --
    # a key that carries a per-purpose suffix, so ONE lane launched
    # twice under two purposes never collides. Run 20260905T141512Z
    # launches `lane-d-refill` twice, at seq 280 `:worktree` and seq
    # 286 `:refill`, and reports `relaunched_nothing: true`.
    #
    # So the fact cannot observe the failure it is named after, and
    # this gate refuses to let it stand in for the condition.
    unwitnessed = _unwitnessed_ruling_conditions(repo_root, avatar_id)
    if unwitnessed:
        return _row(
            "LOOP_PRODUCTION_PROVEN", FAIL,
            f"{len(unwitnessed)} of the 6 conditions in ruling sec 5 are "
            f"witnessed by no event of this run. The ten derived facts "
            f"all hold; they are not the same list.",
            unwitnessed_conditions=unwitnessed,
            receipt=str(path))

    return _row("LOOP_PRODUCTION_PROVEN", PASS,
                "an end-to-end rehearsal ran, injected a real failure, "
                "survived a restart, and every required fact was "
                "RE-DERIVED from the chronicle rather than read out of "
                "its own receipt",
                receipt=str(path),
                events_considered=derived["events_considered"])



#: Ruling sec 5's six conditions, and what in the chronicle could
#: witness each. A condition mapped to `None` is one no chronicle event
#: can answer: the log records what a run DID, and neither "the
#: implementation is complete" nor "its tests pass" is a thing a run
#: does. They are properties of the tree and of a pytest exit code, and
#: they need a committed run record to be witnessed -- which is exactly
#: what `tools/af/runner.py` produces and what nothing yet cites here.
RULING_CONDITIONS = {
    "1_implementation_complete": None,
    "2_tests_pass": None,
    "3_it_runs": ("lane_launched", "lane_collected"),
    "4_adversarial_two_lane": ("backend_unavailable",),
    "5_restart_recovery_exercised": ("note",),
    "6_reconstructed_from_chronicle": ("note",),
}


def _unwitnessed_ruling_conditions(repo_root, avatar_id) -> list:
    """Which of the six conditions no event of the latest run witnesses.

    Returns a list of `{condition, why}`. Empty means all six are
    witnessed, which no run in this repository has yet achieved.
    """
    out = [
        {"condition": "1_implementation_complete",
         "why": "no chronicle event attests that the implementation is "
                "complete; a log records what a run did, not what a tree "
                "contains. A committed run record naming the tree would "
                "witness it."},
        {"condition": "2_tests_pass",
         "why": "no chronicle event of any run cites a pytest exit code "
                "or a tools/af/runner.py run record, so a passing suite "
                "is claimed nowhere the chronicle can see."},
    ]

    try:
        from factory.chronicle.writer import Chronicle
        from factory.supervisor import rehearsal

        chronicle = Chronicle(repo_root, avatar_id)
        run_id = rehearsal.latest_run(chronicle)
        events = rehearsal.runs_in(chronicle).get(run_id, [])
    except Exception as exc:                       # noqa: BLE001
        out.append({"condition": "5_restart_recovery_exercised",
                    "why": f"the chronicle could not be read: "
                           f"{type(exc).__name__}: {exc}"})
        return out

    restarted = any(
        e.get("supervisor_restarted") or e.get("supervisor_pid_before")
        or e.get("event_type") in ("supervisor_started", "supervisor_exited")
        for e in events)
    if not restarted:
        killed = [f"{e.get('killed_pid')} on lane {e.get('lane')}"
                  for e in events if e.get("killed_pid")]
        why = ("no event records a supervisor process ending or starting. "
               "The recovery runs in-process against a fresh Chronicle "
               "object, which is a read, not a restart")
        if killed:
            why += (f"; the only killed pid is {', '.join(killed)}, a "
                    f"worker the rehearsal designed to kill")
        out.append({"condition": "5_restart_recovery_exercised",
                    "why": why})

    launched = [e for e in events
                if e.get("event_type") == "lane_launched"]
    per_lane = {}
    for e in launched:
        per_lane.setdefault(e.get("lane"), []).append(e.get("logical_key"))
    relaunched = {k: v for k, v in per_lane.items() if len(v) > 1}
    keys = [e.get("logical_key") for e in launched]
    detected = [k for k in set(keys) if keys.count(k) > 1]
    if relaunched and not detected:
        out.append({
            "condition": "5_restart_recovery_exercised",
            "why": "`relaunched_nothing` is true while "
                   + "; ".join(f"{lane} was launched {len(v)} times"
                               for lane, v in relaunched.items())
                   + ". duplicate_launches counts repeated logical_keys, "
                     "and logical_key carries a per-purpose suffix, so a "
                     "relaunched LANE is invisible to it",
            "relaunched_lanes": relaunched})

    return out


def _rederive(repo_root, avatar_id):
    """Rebuild the rehearsal's facts from the log. `(facts, why)`.

    Returns `(None, why)` rather than raising: a chronicle this process
    cannot read is UNMEASURED, and UNMEASURED blocks certification
    exactly as FAIL does.
    """
    try:
        from factory.chronicle.writer import Chronicle
        from factory.supervisor import rehearsal

        return rehearsal.reconstruct(Chronicle(repo_root, avatar_id)), None
    except Exception as exc:                       # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def blender_transactions_owned(repo_root) -> dict:
    from factory.supervisor import lease

    try:
        report = lease.autonomy_report(repo_root)
    except Exception as exc:
        # A tree git cannot read is not a tree we can clear. Fail
        # closed rather than crash: UNMEASURED blocks certification
        # exactly as FAIL does.
        return _row("BLENDER_TRANSACTIONS_OWNED", UNMEASURED,
                    f"the writer census could not run here: {exc}")
    # OWNERSHIP IS AT THE LAUNCHER, NOT IN THE SCRIPT. The writers run
    # inside `blender --background --python`, and Blender opens the
    # .blend before the script's first line and flushes after its last,
    # so a per-script lease would protect the middle of the transaction
    # and leave both ends open. The measured question is therefore how
    # many writers can only be reached through a launcher that holds
    # the lease across the whole subprocess.
    from factory.supervisor import census

    coverage = census.launcher_coverage(repo_root)
    uncovered = coverage["uncovered"]
    owning = [row["launcher"] for row in coverage["launchers"]
              if row["owns_transaction"]]

    if uncovered:
        return _row(
            "BLENDER_TRANSACTIONS_OWNED", FAIL,
            f"{len(coverage['covered'])} of {coverage['writers']} "
            f"sanctioned writers can only be reached through a launcher "
            f"that owns the transaction; {len(uncovered)} still cannot "
            f"be proven to run inside one. Until that reaches 0 a "
            f"module can mutate a .blend with no owner, so two writers "
            f"remain possible and unattended authoring is NOT "
            f"trustworthy.",
            writers=coverage["writers"],
            covered=len(coverage["covered"]),
            uncovered=len(uncovered),
            uncovered_paths=uncovered[:40],
            broker_manifest_only=len(coverage["run_under_broker_manifest"]),
            owning_launchers=owning,
            legacy_prose_debt=len(report["open_debt"]))

    # A CLEAN CENSUS IS NOT A PASS, and this returned one for part of
    # 2026-09-05 before the flip was reverted. Everything above is
    # STATIC: `uncovered` is computed from a source scan for
    # `WriterLease(` and `transaction_env(`, over a writer population
    # read out of a contract FILE. Nothing here observed a transaction.
    #
    # Three specific reasons that is not evidence, all measured:
    #
    #   1. NO CHRONICLE EVENT BACKS IT. 290 events in
    #      `chronicle/lord-zyvrax/`, zero mentioning writer coverage or
    #      transaction ownership. `LOOP_PRODUCTION_PROVEN` can cite
    #      event ids for every fact it asserts; this cannot cite one.
    #   2. THE POPULATION IS DISPUTED RIGHT NOW. `launcher_coverage`
    #      takes its writers from
    #      `contracts/pipeline/blend-write-paths.json` (77 paths), and
    #      the live census disagrees: `_mentions_mutation` matches a
    #      SUBSTRING of an `ast.dump`, so keyword-argument names and
    #      docstrings count as mutations. Corrected it reads 50. See
    #      the held branch `agents/z32-mutation-detector`.
    #   3. `owns_transaction` IS ITSELF A SOURCE SCAN. It asks whether
    #      the two names appear in a launcher's text. It happens to be
    #      right about all eight owning launchers today -- that was
    #      measured -- and being right today is not the same as being
    #      evidence.
    #
    # WHAT WOULD EARN PASS: the clean census AND a chronicle record that
    # a real production Blender mutation ran inside a lease held by the
    # launcher that ran it -- `lease_acquired` and `lease_released`
    # around a `lane_collected` naming the writer, re-derived the way
    # `loop_production_proven` re-derives its facts. Until then this is
    # UNMEASURED, and UNMEASURED blocks certification exactly as FAIL
    # does.
    return _row(
        "BLENDER_TRANSACTIONS_OWNED", UNMEASURED,
        f"the static census is clean -- {len(coverage['covered'])} of "
        f"{coverage['writers']} sanctioned writers are reachable only "
        f"through a launcher that holds the lease and stamps the token, "
        f"and 0 are not -- but a clean census is a REACHABILITY "
        f"argument, not an observation. No chronicle event records a "
        f"production Blender transaction actually running inside an "
        f"owned lease, so this requirement is unmeasured and blocks.",
        covered=len(coverage["covered"]),
        writers=coverage["writers"],
        uncovered=0,
        owning_launchers=owning,
        broker_manifest_only=len(coverage["run_under_broker_manifest"]),
        legacy_prose_debt=len(report["open_debt"]),
        what_would_earn_pass=(
            "a chronicle lease_acquired/lease_released pair around a "
            "lane_collected naming a sanctioned writer, re-derived from "
            "the log the way loop_production_proven re-derives its "
            "facts"),
        why_not_pass_on_the_count=(
            "the population comes from a contract file the live census "
            "disagrees with (77 vs 50 under the corrected detector), and "
            "owns_transaction is a source scan for two identifiers"))


#: The fourteen invariants of �18b, each bound to the test node that
#: proves it. A requirement that merely counted tests would go green on
#: fourteen tests of the same thing.
INVARIANT_NODES = {
    1: "test_1_two_independent_ready_tasks_both_launch",
    2: "test_2_finishing_one_task_makes_the_next_eligible_automatically",
    3: "test_3_a_second_PROCESS_cannot_take_the_held_lease",
    4: "test_4_blender_capacity_never_exceeds_one_writer",
    5: "test_5_blender_occupancy_does_not_prevent_host_fan_out",
    6: "test_6_a_backend_failure_on_one_lane_does_not_halt_ready_work",
    7: "test_7_worker_prose_cannot_integrate_a_failed_result",
    8: "test_8_duplicate_tasks_are_not_launched_twice",
    9: "test_9_a_human_boundary_does_not_block_safe_unrelated_work",
    10: "test_10_verdict_is_continue_while_useful_safe_work_remains",
    11: "test_11_ready_for_gary_only_when_the_decision_is_genuinely_his",
    12: "test_12_orchestrator_defect_fails_closed",
    13: "test_13_restart_reconstructs_state_without_losing_ownership",
    14: "test_14_gary_receives_one_consolidated_verdict_not_one_per_worker",
}

INVARIANT_SUITE = "tests/unit/supervisor/test_orchestration_invariants.py"


def orchestration_invariants(repo_root=".") -> dict:
    """Every invariant must name a test node that EXISTS.

    Deliberately not "the suite is green": a green suite that lost
    invariant 3 in a refactor is still green, and the requirement it
    stopped checking is the one that lets two Blender lanes corrupt each
    other. So each of the fourteen is resolved by name.
    """
    path = Path(repo_root) / INVARIANT_SUITE
    if not path.exists():
        return _row("ORCHESTRATION_INVARIANTS", UNMEASURED,
                    f"{INVARIANT_SUITE} does not exist; nothing has "
                    f"checked that two independent lanes launch without "
                    f"a human", suite=INVARIANT_SUITE)

    source = path.read_text(encoding="utf-8", errors="replace")
    missing = {n: node for n, node in INVARIANT_NODES.items()
               if f"def {node}(" not in source}
    if missing:
        return _row("ORCHESTRATION_INVARIANTS", FAIL,
                    f"{len(missing)} of 14 invariants have no test node: "
                    f"{sorted(missing)}. An invariant nobody tests is a "
                    f"paragraph.",
                    missing={str(k): v for k, v in missing.items()},
                    suite=INVARIANT_SUITE)

    return _row("ORCHESTRATION_INVARIANTS", PASS,
                "all fourteen orchestration invariants resolve to a test "
                "node by name. Invariant 3 is proven ACROSS PROCESSES -- "
                "an in-process reentrancy check would have passed while "
                "two Blender lanes could still corrupt each other.",
                covered=14, suite=INVARIANT_SUITE)



def blender_transaction_attestation_proven(repo_root=".",
                                           avatar_id="lord-zyvrax") -> dict:
    """Has the ownership protocol worked in a REAL production execution?

    SCOPED, AND THE SCOPE IS THE POINT. This answers "the shared
    transaction/attestation protocol has worked once, for real" -- not
    "every reachable production transaction participates in it". Those
    are different claims and conflating them is how a single green run
    becomes a fleet-wide licence. `BLENDER_TRANSACTIONS_OWNED` asks the
    second question and is unaffected by anything here.

    DERIVED, NOT WRITTEN DOWN. Nothing sets this flag by hand. The
    chronicle is scanned for execproof runs, the attestation halves are
    located from the parent record's own `child_record_path`, and
    `attest.verify` correlates them. A run whose evidence is missing or
    disagrees is not a run that counts, and the reasons are reported
    rather than summarised away.
    """
    from factory.supervisor import attest

    repo_root = Path(repo_root)
    try:
        from factory.chronicle.writer import Chronicle
        chronicle = Chronicle(repo_root, avatar_id)
        rows = [json.loads(line) for line
                in chronicle.path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    except Exception as exc:                       # noqa: BLE001
        return _row("BLENDER_TRANSACTION_ATTESTATION_PROVEN", UNMEASURED,
                    f"the chronicle could not be read: "
                    f"{type(exc).__name__}: {exc}")

    runs = {}
    for row in rows:
        if row.get("execproof_run"):
            runs.setdefault(row["execproof_run"], []).append(row)
    if not runs:
        return _row(
            "BLENDER_TRANSACTION_ATTESTATION_PROVEN", FAIL,
            "no execution-proof run exists in the chronicle. The "
            "protocol is implemented and unproven, which is the state "
            "every mechanism starts in.")

    considered, passing = {}, {}
    for run_id, events in sorted(runs.items()):
        verdict = _attested_run(repo_root, run_id, events, attest)
        considered[run_id] = verdict
        if verdict["proven"]:
            passing[run_id] = verdict

    if not passing:
        return _row(
            "BLENDER_TRANSACTION_ATTESTATION_PROVEN", FAIL,
            f"{len(considered)} execution-proof run(s) exist and none "
            f"carries a correlated attestation",
            runs=considered)

    best = sorted(passing)[-1]
    return _row(
        "BLENDER_TRANSACTION_ATTESTATION_PROVEN", PASS,
        "the shared transaction/attestation protocol worked in a real "
        "production Blender execution: a launcher held the capacity-1 "
        "lease across a real subprocess, the child acknowledged the same "
        "transaction identity from inside Blender, a second writer was "
        "refused inside the live window, and neither half asserted the "
        "conclusion -- it was derived.",
        scoped_to=passing[best],
        scope_warning=(
            "SCOPED TO THIS RUN. It does not certify that the reachable "
            "production transaction population participates in the "
            "protocol -- that is BLENDER_TRANSACTIONS_OWNED, and it is "
            "not moved by this."),
        runs_considered=sorted(considered))


def _attested_run(repo_root, run_id, events, attest) -> dict:
    """One run, judged on evidence found from the log rather than guessed."""
    problems = []
    by_kind = {}
    for row in events:
        key = row.get("proof_event") or row["event_type"]
        by_kind.setdefault(key, []).append(row)

    # the attestation halves, located through the parent record itself
    ns = repo_root / "builds" / "_proof" / run_id
    parents = sorted(ns.glob("**/*.parent-attestation.json"))
    verdict, parent_path = None, None
    for candidate in parents:
        parent = attest.load(candidate)
        if not parent:
            continue
        child = attest.load(parent.get("child_record_path") or "")
        got = attest.verify(parent, child)
        if got["correlated"]:
            verdict, parent_path = got, candidate
            break
        verdict = verdict or got
    if verdict is None:
        problems.append("no attestation halves were written for this run")
    elif not verdict["correlated"]:
        problems.extend(verdict["problems"])

    if not by_kind.get("lease_acquired"):
        problems.append("no lease_acquired event")
    if not by_kind.get("lease_released"):
        problems.append("no lease_released event")
    if not by_kind.get("lane_collected"):
        problems.append("no lane_collected event")

    refused = [r for r in by_kind.get("second_writer_probe", [])
               if r.get("refused_inside_transaction_window")]
    if not refused:
        problems.append(
            "no second writer was refused inside the transaction window; "
            "a refusal from another window is another window's evidence")

    return {
        "run_id": run_id,
        "proven": not problems,
        "problems": problems,
        "transaction_owner": (verdict or {}).get("transaction_owner"),
        "lease_held_across_subprocess":
            (verdict or {}).get("lease_held_across_subprocess", False),
        "launcher_pid": (verdict or {}).get("launcher_pid"),
        "blender_pid": (verdict or {}).get("blender_pid"),
        "source_sha256": (verdict or {}).get("source_sha256"),
        "parent_attestation": parent_path.as_posix() if parent_path else None,
        "second_writer_refused_utc": (refused[0].get("probe_utc")
                                      if refused else None),
        "supervisor_killed": bool(by_kind.get("supervisor_killed")),
    }



#: How many assessments make a loop "running" rather than "demonstrated
#: once". Two, because one proves the entrypoint executes and says
#: nothing about whether it is being USED -- and being used is the whole
#: claim. Deliberately low: this is a liveness floor, not a productivity
#: target, and raising it toward some expected cadence would make an
#: honest quiet period look like a defect.
ASSESSMENTS_FOR_A_RUNNING_LOOP = 2

ASSESSMENT_EVENT = "orchestration_assessment"


def orchestration_loop_runs(repo_root=".", avatar_id="lord-zyvrax") -> dict:
    """Is the orchestration loop INVOKED, or merely implemented?

    THE GAP THIS FILLS, and it is one this module already had.
    `orchestration_invariants()` above resolves fourteen invariant names
    against a test file and reports PASS when they exist. That is a real
    check and it is the wrong question on its own: it proves the
    invariants are WRITTEN. For a long time `verdict.decide()` -- the
    decision procedure all fourteen describe -- had ZERO production
    callers, and `tools/af/schedule.py::cycle()` had never run in
    production. Every invariant was green and none was obeyed, because
    the Lead judged its own stopping point and nothing recorded that it
    had.

    So this asks the other half: has `tools/af/lead.py` actually
    assessed, repeatedly, and left the evidence in the chronicle. A Lead
    that ignores `af-lead` becomes visibly non-certified here rather
    than silently compliant there.

    Reported BESIDE the requirements, not among them -- the same
    treatment as BLENDER_TRANSACTION_ATTESTATION_PROVEN. A loop that
    runs does not certify autonomy; it makes the absence measurable.
    """
    try:
        from factory.chronicle.writer import Chronicle
        chronicle = Chronicle(repo_root, avatar_id)
        rows = [json.loads(line) for line
                in chronicle.path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    except Exception as exc:                       # noqa: BLE001
        return _row("ORCHESTRATION_LOOP_RUNS", UNMEASURED,
                    f"the chronicle could not be read: "
                    f"{type(exc).__name__}: {exc}")

    assessments = [r for r in rows
                   if r.get("proof_event") == ASSESSMENT_EVENT]
    if not assessments:
        return _row(
            "ORCHESTRATION_LOOP_RUNS", FAIL,
            "no orchestration assessment exists. `tools/af/lead.py` has "
            "never run, so the stop decision is still the Lead's "
            "judgement and nothing records when it went idle beside "
            "ready work.",
            how_to_earn="python -m tools.af.lead --record")

    if len(assessments) < ASSESSMENTS_FOR_A_RUNNING_LOOP:
        return _row(
            "ORCHESTRATION_LOOP_RUNS", FAIL,
            f"{len(assessments)} assessment exists. One proves the "
            f"entrypoint executes; it does not show the loop is being "
            f"used, which is the claim.",
            assessments=len(assessments),
            needed=ASSESSMENTS_FOR_A_RUNNING_LOOP)

    defects = [r for r in assessments if r.get("orchestrator_defect")]
    latest = sorted(assessments, key=lambda r: r.get("seq", 0))[-1]
    return _row(
        "ORCHESTRATION_LOOP_RUNS", PASS,
        "the orchestration loop is invoked and its assessments are in "
        "the chronicle: the stop decision is computed by "
        "verdict.decide() rather than judged, and an idle Lead beside "
        "ready work is a recorded defect rather than an unobserved one.",
        assessments=len(assessments),
        defects_recorded=len(defects),
        latest_verdict=latest.get("verdict"),
        latest_event_id=latest.get("event_id"),
        cited_event_ids=[r.get("event_id") for r in assessments[-5:]])


def certify(repo_root=".", avatar_id="lord-zyvrax") -> dict:
    """Fail-closed. UNMEASURED is not a pass."""
    rows = [
        blender_transactions_owned(repo_root),
        loop_production_proven(repo_root, avatar_id),
        orchestration_invariants(repo_root),
    ]
    # REPORTED BESIDE THE REQUIREMENTS, NOT AMONG THEM. The attestation
    # protocol working once is real evidence and is not a requirement
    # for certification -- adding it to `rows` would let one green run
    # reduce the blocking set, which is the exact conflation the scope
    # warning exists to prevent. It is carried so a reader sees the
    # progress without the verdict moving.
    attestation = blender_transaction_attestation_proven(
        repo_root, avatar_id)
    loop = orchestration_loop_runs(repo_root, avatar_id)
    blocking = [r["requirement"] for r in rows if r["status"] != PASS]
    return {
        "schema": SCHEMA,
        "verdict": CERTIFIED if not blocking else NOT_CERTIFIED,
        "blocking": blocking,
        "requirements": rows,
        "scoped_evidence": [attestation, loop],
        "what_certification_would_mean": (
            "the Supervisor may acquire the capacity-1 Blender lease and "
            "author candidate geometry unattended. It would still never "
            "promote, publish, record Gary's approval, weaken a gate, or "
            "cross a licensing or credential boundary."),
        "why_fail_closed": (
            "UNMEASURED is not a pass. A loop that has never run is not "
            "a loop that works, and certifying it would be the "
            "false-green pattern this factory exists to refuse."),
    }
