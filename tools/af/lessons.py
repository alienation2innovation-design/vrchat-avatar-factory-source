"""Product-scoped lessons and the iteration protocol, from the shell.

    python -m tools.af.lessons brief   --avatar lord-z [--hook] [--json]
    python -m tools.af.lessons open    --avatar lord-z --kind plan --subject "..."
        --scope "..." --source-sha256 <sha256|NONE>
    python -m tools.af.lessons open    --avatar lord-z --kind writer --parent <plan-id> --subject "..."
    python -m tools.af.lessons require-open --avatar lord-z [--kind writer]
                                       [--source-sha256 S] [--lineage-id L]
                                       [--target-sha256 T] [--product P]
                                       [--lesson-digest D]
    python -m tools.af.lessons status  --avatar lord-z
    python -m tools.af.lessons scan    --avatar lord-z --iteration <id>
    python -m tools.af.lessons close   --avatar lord-z --iteration <id> --declare close.json
    python -m tools.af.lessons admit   --avatar lord-z --proposal proposed-lessons.json
    python -m tools.af.lessons verify  --avatar lord-z --lesson <event_id>
        --run <receipt.json> --candidate-sha256 <sha> --pytest-junit <junit.xml>
        (the check's result is read ONLY from the receipt's check_results[])
    python -m tools.af.lessons enforcement-status --avatar lord-z
                                       [--candidate-sha256 <sha>] [--json]

`enforcement-status` DERIVES the ladder RECORDED / IMPLEMENTED /
VERIFIED_ON_PRODUCTION_PATH per lesson (factory/chronicle/enforcement.py);
it writes nothing. `verify` appends one verification `note` row
(`note_kind: lesson_verification`), and
only when the run's receipt binds the exact candidate and the check's
PASS, and junit shows each negative regression EXECUTED and passed.

Exit 0 ok / 1 refused / 2 usage. `brief --hook` always exits 0: it is
the SessionStart hook, and a hook that fails must still tell the session
WHY rather than vanish. It is read-only -- the enforcement is the writer
gate and `close`, not the hook.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.chronicle import enforcement as EN  # noqa: E402
from factory.chronicle import iteration as IT  # noqa: E402
from factory.chronicle import lessons as L  # noqa: E402
from factory.chronicle.review_queue import QueueError as Q_ERR  # noqa: E402


def _print(doc, as_json=True):
    if as_json:
        print(json.dumps(doc, indent=2, ensure_ascii=False, default=str))
    else:
        print(doc)


def cmd_brief(args):
    try:
        result = L.retrieve(args.repo, args.avatar)
        if args.json:
            _print({k: v for k, v in result.items() if k != "lessons"}
                   | {"lessons": [{k: v for k, v in l.items() if k != "event"}
                                  for l in result["lessons"]]})
            return 0
        # cross-avatar principles + this avatar's own history, from the
        # classification overlay (factory.chronicle.retrieval). Called here,
        # never inside L.retrieve(): retrieve_for itself calls L.retrieve.
        from factory.chronicle import retrieval as TR
        task = TR.retrieve_for(args.repo, args.avatar, region=args.region,
                               stage=args.stage)
        text = "\n".join(TR.brief_lines(task))
        state = IT.status(args.repo, args.avatar)
        lines = [text, "", "ITERATIONS"]
        if not state["open"]:
            lines.append(f"  none open. Before planning {args.avatar} work: "
                         "`python -m tools.af.lessons open --avatar "
                         f"{args.avatar} --kind plan --subject ... "
                         "--scope ... --source-sha256 <sha256|NONE>`")
        for row in state.get("tampered") or []:
            lines.append(f"  TAMPERED {row['iteration_id']}: {row['why']} "
                         f"-- every {args.avatar} launch refuses until a person "
                         f"removes it")
        for row in state["open"]:
            lines.append(
                f"  OPEN {row['kind']} {row['iteration_id']}: "
                f"{row['subject']}; scope={row.get('scope')!r}; "
                f"source={str(row.get('source_sha256'))[:12]}; "
                f"stale={row['stale']}; "
                f"correction-shaped changes since open="
                f"{row['scan_hits_since_open']} (must be disposed of at "
                f"close)")
        from tools.af import programs as PG
        lines.append(PG.brief(" ".join(str(x) for x in (args.region, args.stage, args.avatar) if x)))
        from tools.phase import gary_ledger as GL
        lines.append(GL.brief())
        lines.append(GL.standard_line())
        lines.append("Lessons are PRODUCT-scoped; verdicts stay "
                     "LINEAGE-scoped. Nothing here is a Gary verdict.")
        print("\n".join(lines))
        return 0
    except Exception as exc:  # noqa: BLE001 -- the hook must speak, not vanish
        print(f"LESSON RETRIEVAL FAILED for {args.avatar!r}: "
              f"{type(exc).__name__}: {exc}\nTreat every Lord Z writer as "
              f"blocked until this is fixed.")
        return 0 if args.hook else 1


def _load_invocations(paths):
    if not paths:
        return None
    return [json.loads(Path(p).read_text("utf-8")) for p in paths]


def cmd_open(args):
    receipt = IT.open_iteration(args.repo, args.avatar, kind=args.kind,
                                subject=args.subject, parent=args.parent,
                                scope=args.scope,
                                source_sha256=args.source_sha256,
                                mission=args.mission,
                                actions=args.action or None,
                                regions=args.region or None,
                                acknowledge_gaps=args.acknowledge_recipe_gap or None,
                                invocations=_load_invocations(args.invocation))
    print(receipt["brief"])
    print(receipt.get("recipe_brief") or "")
    from tools.af import programs as PG
    print(PG.brief(" ".join(str(x) for x in ((args.region or []) + [args.subject, args.scope]) if x)))
    from tools.phase import gary_ledger as GL
    print(GL.brief())
    print(GL.standard_line())
    _print({k: v for k, v in receipt.items()
            if k not in ("brief", "recipe_brief", "dirty_baseline")})
    return 0


def cmd_require_open(args):
    expect = {"source_sha256": args.source_sha256,
              "lineage_id": args.lineage_id,
              "target_sha256": args.target_sha256,
              "product": args.product,
              "lesson_set_digest": args.lesson_digest}
    doc = IT.require_open(args.repo, args.avatar, kind=args.kind,
                          expect={k: v for k, v in expect.items()
                                  if v is not None})
    _print({"ok": True, "iteration_id": doc["iteration_id"],
            "parent": doc.get("parent")}
           | {k: doc.get(k) for k in IT.AUTHORITY_FIELDS})
    return 0


def cmd_queue(args):
    from factory.chronicle import review_queue as Q
    if args.resolve:
        if not args.disposition:
            print("REFUSED: --resolve needs --disposition", file=sys.stderr)
            return 1
        _print(Q.resolve(args.repo, L.product_scope(args.repo, args.avatar)["product"], args.resolve,
                         args.disposition))
        return 0
    product = L.product_scope(args.repo, args.avatar)["product"]
    _print([{k: e.get(k) for k in ("entry_id", "state", "event_type", "headline", "queued_utc", "resolution")}
            for e in Q.entries(args.repo, product)])
    return 0


def cmd_coverage(args):
    from factory.recipes import coverage as CV
    try:
        _print(CV.audit(args.repo, L.product_scope(args.repo, args.avatar)["product"]))
    except CV.CoverageRefused as exc:
        raise IT.IterationError(str(exc))
    return 0


def cmd_status(args):
    _print(IT.status(args.repo, args.avatar))
    return 0


def cmd_scan(args):
    opened = IT._find(args.repo, args.avatar, args.iteration)
    _print(IT.omission_scan(args.repo, opened["head_sha"],
                            opened.get("dirty_baseline")))
    return 0


def cmd_close(args):
    declaration = json.loads(Path(args.declare).read_text(encoding="utf-8"))
    receipt = IT.close_iteration(args.repo, args.avatar, args.iteration,
                                 declaration)
    _print({"closed": receipt["iteration_id"],
            "scan_hits": len(receipt["scan_hits"])})
    return 0


def cmd_admit(args):
    doc = json.loads(Path(args.proposal).read_text(encoding="utf-8"))
    out = []
    for proposal in doc.get("lessons") or []:
        event, created = L.admit_lesson(args.repo, args.avatar, proposal)
        out.append({"logical_key": event["logical_key"],
                    "event_id": event["event_id"], "seq": event["seq"],
                    "status": event["status"], "created": created})
    _print({"admitted": out,
            "lesson_set_digest":
                L.retrieve(args.repo, args.avatar)["lesson_set_digest"]})
    return 0


def cmd_verify(args):
    event, created = EN.record_verification(
        args.repo, args.avatar, args.lesson, receipt_path=args.run,
        candidate_sha256=args.candidate_sha256, junit_path=args.pytest_junit,
        )
    _print({"verification": event["event_id"], "seq": event["seq"],
            "created": created, "lesson": event["lesson_event_id"],
            "candidate_sha256": event["candidate_sha256"],
            "operation_id": event["operation_id"],
            "entries": [{"check": e["check"],
                         "check_revision": e["check_revision"],
                         "check_result": e["check_result"],
                         "negative_regression": e["negative_regression"],
                         "regression_result": e["regression_result"]}
                        for e in event["entries"]]})
    return 0


def cmd_enforcement_status(args):
    table = EN.status_table(args.repo, args.avatar,
                            candidate_sha256=args.candidate_sha256)
    if args.json:
        _print(table)
        return 0
    lines = [f"ENFORCEMENT LADDER for {table['product']} "
             f"(candidate {str(table['candidate_sha256'] or 'NOT QUERIED')[:12]}"
             f"; {table['verification_rows']} verification rows)",
             "  counts: " + ", ".join(f"{k} {v}"
                                      for k, v in table["counts"].items())]
    for row in table["lessons"]:
        hist = "; ".join(f"HISTORICAL {str(h['candidate_sha256'])[:12]} "
                         f"{h['operation_id']}"
                         + ("" if h["current_now"] else " (stale)")
                         for h in row["historical"])
        lines.append(f"  {row['origin']:<18} {row['status']:<27} "
                     f"verification={row['verification']:<16} "
                     f"{'legacy ' if row['legacy'] else ''}"
                     f"{row['logical_key']}")
        for why in row["why"][:3]:
            lines.append(f"      - {why}")
        if hist:
            lines.append(f"      {hist}")
    lines.append("RECORDED means only that the row exists. Nothing here is "
                 "a Gary verdict.")
    print(chr(10).join(lines))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tools.af.lessons")
    parser.add_argument("--repo", default=str(REPO_ROOT))
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, fn):
        p = sub.add_parser(name)
        p.add_argument("--avatar", required=True)
        p.set_defaults(fn=fn)
        return p

    p = add("brief", cmd_brief)
    p.add_argument("--hook", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--region", help="narrow the cross-avatar principles to a region")
    p.add_argument("--stage", help="narrow the cross-avatar principles to a production stage")
    p = add("open", cmd_open)
    p.add_argument("--kind", required=True, choices=IT.KINDS)
    p.add_argument("--subject", required=True)
    p.add_argument("--parent")
    p.add_argument("--scope", help="plan only: the work it authorises")
    p.add_argument("--source-sha256",
                   help="plan only: the source candidate's full sha256, "
                        f"or {IT.NONE_SOURCE}")
    p.add_argument("--mission", help="plan only: must equal the "
                                     "product's derived mission")
    p.add_argument("--region", action="append", dest="region",
                   help="plan only, repeatable: a declared region the plan works on (recipe coverage is "
                        "fail-closed: every region must be declared in contracts/coverage/recipe-coverage.json)")
    p.add_argument("--invocation", action="append", metavar="FILE",
                   help="plan only, repeatable: a structured authorised-invocation JSON "
                        "(factory/iterate/invocation.py): exactly what one authoring CLI may be asked to do")
    p.add_argument("--acknowledge-recipe-gap", action="append", metavar="CATEGORY",
                   help="plan only, repeatable: name a recipe GAP category the plan knowingly works without")
    p.add_argument("--action", action="append",
                   help="plan only, repeatable: a stage action the plan "
                        "authorises; its region, derivation, construction "
                        "source (path + sha256) and objects are DERIVED from "
                        "the project package and bound, never typed")
    p = add("require-open", cmd_require_open)
    p.add_argument("--kind", default="writer", choices=IT.KINDS)
    p.add_argument("--source-sha256")
    p.add_argument("--lineage-id")
    p.add_argument("--target-sha256")
    p.add_argument("--product")
    p.add_argument("--lesson-digest")
    add("status", cmd_status)
    p = add("queue", cmd_queue)
    p.add_argument("--resolve", metavar="ENTRY_ID")
    p.add_argument("--disposition", help="ADMITTED:<event_id> | UPDATED_RECIPE:<id>@<sha> | REJECTED:<why> | NON_TRANSFERABLE:<why>")
    add("coverage", cmd_coverage)
    p = add("scan", cmd_scan)
    p.add_argument("--iteration", required=True)
    p = add("close", cmd_close)
    p.add_argument("--iteration", required=True)
    p.add_argument("--declare", required=True)
    p = add("admit", cmd_admit)
    p.add_argument("--proposal", required=True)
    p = add("verify", cmd_verify)
    p.add_argument("--lesson", required=True,
                   help="the lesson_retained event_id")
    p.add_argument("--run", required=True, help="the run's receipt.json")
    p.add_argument("--candidate-sha256", required=True)
    p.add_argument("--pytest-junit", required=True,
                   help="junit XML of the run that EXECUTED the negative "
                        "regressions")
    p = add("enforcement-status", cmd_enforcement_status)
    p.add_argument("--candidate-sha256")
    p.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    if not hasattr(args, "hook"):
        args.hook = False
    try:
        return args.fn(args)
    except (IT.IterationError, L.LessonError, EN.EnforcementError, Q_ERR) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
