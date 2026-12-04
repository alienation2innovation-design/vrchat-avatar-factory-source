"""Map ONE rehearsal run to the six LOOP_PRODUCTION_PROVEN conditions.

Gary's ruling (docs/r14/LIVE-ARCHITECTURE-RECONCILIATION.md sec 5) lists six
conditions. `REQUIRED_REHEARSAL_FACTS` in certification.py lists ten
derived facts. The two are NOT the same list, and nothing in the tree
mapped one onto the other. This does, by EVENT DIGEST: every condition
must name at least one chronicle event of this run that witnesses it,
identified by its provenance_digest. A condition with no event is FALSE,
and one FALSE condition makes the flag FALSE.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

RUN = sys.argv[1] if len(sys.argv) > 1 else "20260905T141512Z"
ROOT = Path(__file__).resolve().parent.parent
AVATAR = "lord-zyvrax"

events = []
for line in (ROOT / "chronicle" / AVATAR / "events.jsonl").read_text(
        encoding="utf-8").splitlines():
    line = line.strip()
    if line:
        events.append(json.loads(line))
run = [e for e in events if e.get("rehearsal_run") == RUN]
run.sort(key=lambda e: e.get("seq", 0))


def digests(pred, why):
    hits = [e for e in run if pred(e)]
    return {
        "witnessed": bool(hits),
        "event_count": len(hits),
        "events": [{"seq": e["seq"], "event_type": e["event_type"],
                    "logical_key": e.get("logical_key"),
                    "event_id": e["event_id"],
                    "provenance_digest": e["provenance_digest"]}
                   for e in hits],
        "why": why,
    }


def _restart_condition():
    """Condition 5 measured against the requirement, not the event."""
    restart = [e for e in run if tag(e, "restart-recovery")]
    kills = [e for e in run if e.get("killed_pid")]
    launched = [e for e in run if e["event_type"] == "lane_launched"]

    lanes = {}
    for e in launched:
        lanes.setdefault(e.get("lane"), []).append(e)
    relaunched = {lane: [x["logical_key"] for x in rows]
                  for lane, rows in lanes.items() if len(rows) > 1}

    keys = [e["logical_key"] for e in launched]
    detected = [k for k in set(keys) if keys.count(k) > 1]

    supervisor_restarted = any(
        e.get("supervisor_pid_before") or e.get("supervisor_restarted")
        or e["event_type"] in ("supervisor_started", "supervisor_exited")
        for e in run)

    failures = []
    if not supervisor_restarted:
        failures.append(
            "no event records a supervisor process ending or starting; "
            "_restart_recovery builds a fresh Chronicle OBJECT in the "
            "same process and its docstring says so")
    if kills and not supervisor_restarted:
        failures.append(
            "the only killed_pid in the run is "
            + ", ".join(f"{e['killed_pid']} on lane {e.get('lane')}"
                        for e in kills)
            + " -- a killed WORKER, which is the lane the rehearsal "
              "designed to die, not a killed supervisor")
    if relaunched and not detected:
        failures.append(
            "relaunched_nothing is true while "
            + "; ".join(f"{lane} was launched {len(k)} times as {k}"
                        for lane, k in relaunched.items())
            + " -- duplicate_launches keys on logical_key, which is "
              "unique per purpose, so a relaunched LANE is invisible to it")

    return {
        "witnessed": bool(restart) and not failures,
        "event_count": len(restart),
        "events": [{"seq": e["seq"], "event_type": e["event_type"],
                    "logical_key": e.get("logical_key"),
                    "event_id": e["event_id"],
                    "provenance_digest": e["provenance_digest"]}
                   for e in restart],
        "requirement_failures": failures,
        "relaunched_lanes": relaunched,
        "duplicate_launches_as_detected": detected,
        "why": ("an event exists and its digest is authentic, but it does "
                "not witness a kill-restart-reconstruct cycle"
                if failures else
                "a supervisor died and reconstructed its lanes from the log"),
    }


def tag(e, t):
    return str(e.get("logical_key", "")).rsplit(":", 1)[-1] == t


CONDITIONS = {
    "1_implementation_complete": digests(
        lambda e: False,
        "a chronicle event records what a run DID. No event in this or any "
        "run attests that factory/supervisor/rehearsal.py is complete; "
        "completeness is a property of the tree, not of the log. The "
        "condition is real but this run cannot witness it."),
    "2_tests_pass": digests(
        lambda e: False,
        "no event of this run cites a test run, a pytest exit code or a "
        "run record. tests/unit/supervisor/test_rehearsal.py passing is "
        "not written to the chronicle by anything."),
    "3_it_runs": digests(
        lambda e: e["event_type"] in ("lane_launched", "lane_collected"),
        "lanes were launched and collected under a supervisor actor"),
    "4_adversarial_two_lane": digests(
        lambda e: e["event_type"] == "backend_unavailable"
        or tag(e, "capacity-probe"),
        "a worker was killed and a second lease holder was refused while "
        "lane A held the capacity-1 lease"),
    # THE EVENT EXISTS. THE REQUIREMENT IS NOT THAT AN EVENT EXISTS.
    # Ruling sec 5 condition 5 is "restart recovery is exercised", and the
    # handoff spells it "a kill-mid-rehearsal -> restart -> reconstruct
    # cycle". So the witness must show a SUPERVISOR that died and came
    # back, not a reader that never left. Three facts are checked against
    # the log, and every one of them refuses this run:
    #
    #   (a) `_restart_recovery` builds a fresh `Chronicle` OBJECT in the
    #       SAME process. Its own docstring says "The failure this
    #       exercises is not a crash." No supervisor process ended.
    #   (b) the only kill in the run is `killed_pid` on the lane-c WORKER
    #       (backend_unavailable). A killed worker is not a killed
    #       supervisor, and lane-c is the lane the rehearsal designed to
    #       die.
    #   (c) `relaunched_nothing` is computed from `duplicate_launches`,
    #       which counts repeated `logical_key`s. logical_key carries a
    #       per-purpose suffix, so two launches of ONE lane never collide.
    #       This run launches lane-d-refill twice -- seq 280
    #       ":lane-d-refill:worktree" and seq 286 ":lane-d-refill:refill"
    #       -- and `relaunched_nothing` is still true. The fact cannot
    #       observe the failure it is named after.
    "5_restart_recovery_exercised": _restart_condition(),
    "6_reconstructed_from_chronicle": digests(
        lambda e: tag(e, "restart-recovery"),
        "the only event of this run whose subject is the chronicle itself"),
}

report = {
    "run_id": RUN,
    "events_in_run": len(run),
    "conditions": CONDITIONS,
    "unwitnessed": sorted(k for k, v in CONDITIONS.items()
                          if not v["witnessed"]),
}
report["flag"] = ("FALSE" if report["unwitnessed"] else "PASS")
report["verdict_why"] = (
    f"{len(report['unwitnessed'])} of 6 ruling conditions are witnessed by "
    f"no event of run {RUN}: {', '.join(report['unwitnessed'])}"
    if report["unwitnessed"] else
    f"all six ruling conditions are witnessed by events of run {RUN}")

out = ROOT / "audit" / f"loop-condition-map-{RUN}.json"
out.write_text(json.dumps(report, indent=2) + "\n",
               encoding="utf-8", newline="\n")
print(json.dumps(report, indent=2))
print(f"\nwrote {out}")
sys.exit(1 if report["unwitnessed"] else 0)
