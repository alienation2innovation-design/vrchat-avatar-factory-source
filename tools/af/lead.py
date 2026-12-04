"""af-lead -- the stop decision, computed instead of judged.

    python -m tools.af.lead
    python -m tools.af.lead --json
    python -m tools.af.lead --record        # append the assessment

WHY THIS EXISTS. Gary has had to tell the Lead to fan out work more than
once, and he is right that repeating it is an orchestrator defect rather
than a coaching moment. The machinery to prevent it was already here and
unused. `tools/af/frontier.py` computes the READY frontier and already
encodes the rule:

    if READY_WORK > 0 and SAFE_CAPACITY > 0:  ORCHESTRATOR_DEFECT

while `factory/supervisor/verdict.py` implements the whole stop-decision
ladder, with fourteen invariants tested by name. Neither had a production
caller. The rule lived in code, the decision lived in the Lead's
judgement, and only the judgement ever ran.

So the Lead does not decide it is finished any more. It asks, and the
EXIT CODE is the answer:

    0   a legitimate terminal, non-defect result -- READY_FOR_GARY,
        NEEDS_GARY or EXTERNAL_BLOCKER, each of which already carries
        verdict.py's and-nothing-else-useful-remains clause
    3   CONTINUE, or an ORCHESTRATOR_DEFECT: you are not done. This
        matches the exit-3 convention frontier.main already uses rather
        than inventing a second one
    4   FAILED -- a factory defect. Kept apart from 3 so a defect can
        never be read as "still working", and never as a terminal answer

NO NEW SCHEDULER. Everything here delegates: frontier.evaluate for READY,
board.assess for the board, verdict.decide for the verdict,
refill.pending_refills for outstanding refills, and the chronicle for
telemetry. This file contributes an entrypoint and an exit code.

FAIL CLOSED. If the frontier cannot be evaluated this reports FAILED and
exits 4. An orchestrator that cannot measure its own state must not
answer "nothing to do" -- that reading is indistinguishable from a
finished factory right up until you look at the avatar.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.supervisor import board as B          # noqa: E402
from factory.supervisor import verdict as V        # noqa: E402

#: Exit 0 only for a terminal, non-defect answer.
TERMINAL_VERDICTS = (V.READY_FOR_GARY, V.NEEDS_GARY, V.EXTERNAL_BLOCKER)

EXIT_TERMINAL = 0
EXIT_CONTINUE = 3
EXIT_FAILED = 4

#: Work remains and the MACHINE cannot host it.
#:
#: It needed its own code because every existing one says something
#: false about it. 0 is "finished", and fourteen nodes waiting on RAM
#: are not finished. 4 is a DEFECT, and the board is working correctly.
#: 3 is "keep going", which would spin a caller against a machine that
#: has no room. Falling through to 4 -- which is what happened -- filed
#: a correct measurement as a bug in the supervisor.
EXIT_RESOURCE_BLOCKED = 5

ASSESSMENT_EVENT = "orchestration_assessment"


def exit_code_for(assessment: dict) -> int:
    """The status the Lead must exit with. Never invent a zero."""
    verdict = assessment.get("verdict")
    # ORCHESTRATOR_DEFECT IS CHECKED FIRST, AND DELIBERATELY MAPS TO 3.
    # `verdict.decide()` classifies a defect as FAILED because FAILED
    # outranks CONTINUE -- correct for the verdict ladder, where the
    # danger is a defect reporting itself as "no work remaining". But
    # the EXIT CODE answers a different question: "may the Lead stop?"
    # A defect is the canonical you-are-not-done case, so it gets 3
    # alongside CONTINUE, and 4 is reserved for a FAILED that is not a
    # defect. Both are non-zero; neither can be read as terminal.
    if assessment.get("board", {}).get("orchestrator_defect"):
        return EXIT_CONTINUE
    if verdict == V.FAILED:
        return EXIT_FAILED
    if verdict == V.CONTINUE:
        return EXIT_CONTINUE
    # UNDERSTOOD, NOT UNKNOWN. Before this, RESOURCE_BLOCKED matched
    # nothing and fell through to 4, filing a correct measurement as a
    # supervisor defect. It is not finished, not a defect, and not a
    # request for Gary -- so it gets its own code and the fallthrough
    # keeps meaning what it says.
    if verdict == V.RESOURCE_BLOCKED:
        return EXIT_RESOURCE_BLOCKED
    if verdict in TERMINAL_VERDICTS:
        return EXIT_TERMINAL
    return EXIT_FAILED       # an unknown verdict is a defect, not a pass


def record(assessment: dict, repo_root=REPO_ROOT,
           avatar_id="lord-zyvrax"):
    """Append the assessment, so an idle Lead is answerable afterwards.

    A `note` carrying `proof_event`, NOT a new event type: widening
    chronicle.event.EVENT_TYPES is release authority, and proofworker.py
    already established this shape.
    """
    try:
        import hashlib
        from factory.chronicle.writer import Chronicle

        ns = Path(repo_root) / "builds" / "_orchestration"
        ns.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        receipt = ns / ("assessment-" + stamp + ".json")
        receipt.write_text(
            json.dumps(assessment, indent=2, sort_keys=True) + "\n",
            encoding="utf-8", newline="\n")
        digest = hashlib.sha256(receipt.read_bytes()).hexdigest()

        chronicle = Chronicle(repo_root, avatar_id)
        event, _created = chronicle.append(
            "note", actor_type="supervisor", status="VERIFIED",
            logical_key="orchestration:" + stamp + ":assessment",
            subject={"path": receipt.as_posix(), "sha256": digest},
            proof_event=ASSESSMENT_EVENT,
            milestone=assessment.get("milestone"),
            verdict=assessment.get("verdict"),
            counts=assessment.get("counts"),
            capacity=assessment.get("capacity"),
            orchestrator_defect=assessment["board"]["orchestrator_defect"],
            lane_reasons=assessment["verdict_row"].get("lane_reasons"),
            assessed_utc=stamp,
            why=("the stop decision was computed by verdict.decide() "
                 "rather than judged"))
        return event.get("event_id")
    except Exception as exc:                             # noqa: BLE001
        assessment["record_error"] = type(exc).__name__ + ": " + str(exc)
        return None


# --- Lord Z planning authority ----------------------------------------
#
# Kept in its own functions so the rest of this file is untouched. A
# Lord Z assessment may still be READ without authority, and says so; a
# RECORD (the one action here that writes) fails closed without it.

#: Lord Z planning/recording refused: no live, bound plan iteration.
EXIT_AUTHORITY_MISSING = 6


def lord_z_authority(repo_root, avatar_id) -> dict:
    """PRESENT / MISSING / NOT_APPLICABLE, derived now.

    Applies when `avatar_id` resolves to product lord-z by any of its
    names. PRESENT only for an OPEN, intact plan iteration still bound
    to the live mission, lineage, final target and lesson set
    (`iteration.require_open(kind="plan")`); anything else -- no plan, a
    closed or tampered one, a stale lesson digest, an unresolvable
    name -- is MISSING, with the refusal as the reason.
    """
    from factory.chronicle import iteration as IT
    from factory.chronicle import lessons as LL
    try:
        product = LL.product_scope(repo_root, avatar_id)["product"]
    except Exception as exc:                             # noqa: BLE001
        # An id that cannot be resolved cannot be shown NOT to be Lord Z.
        return {"state": "MISSING", "product": None,
                "why": f"{type(exc).__name__}: {exc}"}
    if product != "lord-z":
        return {"state": "NOT_APPLICABLE", "product": product, "why": None}
    try:
        doc = IT.require_open(repo_root, "lord-z", kind="plan")
    except Exception as exc:                             # noqa: BLE001
        return {"state": "MISSING", "product": product,
                "why": f"{type(exc).__name__}: {exc}"}
    return {"state": "PRESENT", "product": product, "why": None,
            "plan_iteration_id": doc["iteration_id"],
            **{k: doc.get(k) for k in IT.AUTHORITY_FIELDS}}


def authority_line(authority: dict) -> str:
    if authority["state"] == "PRESENT":
        return ("AUTHORITY: PRESENT plan " + authority["plan_iteration_id"]
                + " (" + str(authority.get("mission")) + ", "
                + str(authority.get("lineage_id")) + ")")
    if authority["state"] == "MISSING":
        return "AUTHORITY: MISSING -- " + str(authority["why"])
    return "AUTHORITY: NOT_APPLICABLE"


def refuse_without_authority(authority: dict, as_json: bool) -> int:
    payload = {"schema": "af-orchestration-assessment/1",
               "verdict": "REFUSED", "authority": authority,
               "why": "Lord Z planning, launch and record actions need a "
                      "live plan iteration; nothing was assessed or "
                      "recorded"}
    payload["authority_line"] = authority_line(authority)
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(payload["authority_line"])
        print("REFUSED: " + payload["why"])
    return EXIT_AUTHORITY_MISSING


def render(assessment: dict) -> str:
    board = assessment["board"]
    row = assessment["verdict_row"]
    cap = assessment["capacity"]
    out = ["verdict   " + str(assessment["verdict"]),
           "why       " + str(row.get("why", "")),
           "milestone " + str(assessment["milestone"]),
           "capacity  host {}/{} free | live workers {} | blender busy {}"
           .format(cap.get("host_free"), cap.get("host_capacity"),
                   cap.get("live_workers"), cap.get("blender_busy"))]
    direct = assessment.get("direct_mission")
    if direct:
        out.append("mission   " + str(direct.get("product_state")) + ": "
                   + str(direct.get("why")))
    if assessment.get("authority") or direct:
        out.append("scheduler " + str(((direct or {}).get("scheduler") or {})
                                      .get("authority")
                                      or assessment.get("authority"))
                   + " -- a report, not authority: an empty scheduler says "
                   "nothing about completion")
    for key in ("startable_now", "running", "refillable"):
        if board[key]:
            names = ", ".join(str(t) for t in board[key][:8])
            out.append("{:<9} {}: {}".format(key, len(board[key]), names))
    # EVERY IDLE SLOT NAMES ITS REASON. A withheld lane that is merely
    # counted is the shape this entrypoint exists to refuse.
    for reason, tasks in (row.get("lane_reasons") or {}).items():
        out.append("  " + reason + ": "
                   + ", ".join(str(t) for t in tasks))
    if board["orchestrator_defect"]:
        out.append("  *** ORCHESTRATOR_DEFECT: ready work beside a free "
                   "slot. This is not a terminal state.")
    return "\n".join(out)


def main(argv=None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "workers":                      # `af-lead workers --live` / `--check`
        from tools.af import workers as _workers
        return _workers.main(raw[1:])
    parser = argparse.ArgumentParser(
        prog="af-lead", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--milestone", default="af-r14")
    parser.add_argument("--avatar-id", default="lord-zyvrax")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--record", action="store_true",
                        help="append the assessment to the chronicle")
    args = parser.parse_args(argv)

    authority = lord_z_authority(args.repo_root, args.avatar_id)
    if args.record and authority["state"] == "MISSING":
        return refuse_without_authority(authority, args.json)

    try:
        assessment = B.assess(args.repo_root, args.milestone, args.avatar_id)
        # Completion is DERIVED from the direct mission's evidence, never
        # read off an empty scheduler (deferred_board_reads_as_finished).
        assessment = B.with_direct_mission(
            assessment, args.repo_root, args.milestone)
    except Exception as exc:                             # noqa: BLE001
        # FAIL CLOSED. Not measurable is not "nothing to do".
        why = ("the frontier could not be evaluated: "
               + type(exc).__name__ + ": " + str(exc))
        payload = {"schema": "af-orchestration-assessment/1",
                   "verdict": V.FAILED, "why": why,
                   "board": {"orchestrator_defect": True}}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("verdict   " + V.FAILED + "\nwhy       " + why)
        return EXIT_FAILED

    assessment["authority"] = dict(authority,
                                   line=authority_line(authority))
    if args.record:
        assessment["chronicle_event_id"] = record(
            assessment, args.repo_root, args.avatar_id)

    if args.json:
        print(json.dumps(assessment, indent=2, sort_keys=True))
    else:
        print(render(assessment))
        print(authority_line(authority))
    return exit_code_for(assessment)


if __name__ == "__main__":
    raise SystemExit(main())
