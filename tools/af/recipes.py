"""Production recipes: resolve, show and validate (factory/recipes).

    python -m tools.af.recipes resolve --avatar kairo --region hands-digits
    python -m tools.af.recipes resolve --avatar kairo --text "rebuild the hands"
    python -m tools.af.recipes show hand-production
    python -m tools.af.recipes validate

Any avatar, any session. A recipe is METHOD: what it cites as approved or
passed is bound to the exact candidate it was given on, and every value it
marks candidate-specific must be measured again on your own geometry. Plans
opened with `python -m tools.af.lessons open` resolve and record the same
recipes automatically; this command is the read-only view of that.

Exit 0 ok / 1 invalid or nothing resolved when --require is given / 2 usage.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory import recipes as R  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=str(REPO_ROOT))
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("resolve")
    p.add_argument("--avatar", required=True,
                   help="recorded only: a recipe never depends on who asks")
    p.add_argument("--region", action="append", default=[])
    p.add_argument("--text", default="")
    p.add_argument("--require", action="store_true",
                   help="exit 1 when no recipe applies")
    s = sub.add_parser("show")
    s.add_argument("recipe_id")
    s.add_argument("--json", action="store_true")
    sub.add_parser("validate")
    w = sub.add_parser("software", help="software capability table: intake, version check, qualification (factory/recipes/learning.py)")
    w.add_argument("action", choices=("status", "ingest", "check", "qualify", "mark-copy"))
    w.add_argument("entry", nargs="?")
    w.add_argument("--component")
    w.add_argument("--version")
    w.add_argument("--fixture", help="qualify: the pytest target of an offline fixture trial")
    w.add_argument("--claim", action="append", default=[])
    w.add_argument("--dir", help="mark-copy: the isolated copy a trial will run on")
    dp = sub.add_parser("disposition", help="record the Lead's technical disposition of an imported successor (retained | rejected) in its ship pointer; a retained one advances cache retirement (manifest only) and may close the job's storage reservation")
    dp.add_argument("--product", required=True)
    dp.add_argument("--tag", required=True)
    dp.add_argument("--state", required=True, choices=("retained", "rejected"))
    dp.add_argument("--by", required=True)
    dp.add_argument("--reason", required=True)
    dp.add_argument("--retained-instead", help="rejected: the tag that stays the last verified candidate")
    dp.add_argument("--storage-key", help="the repair job's operation id: its storage reservation is closed with this outcome and the observed before / lowest / after is printed")
    args = parser.parse_args(argv)
    if args.cmd == "software":
        return _software(args)
    if args.cmd == "disposition":
        return _disposition(args)
    try:
        if args.cmd == "validate":
            docs = R.load_all(args.repo)
            print(json.dumps([{"recipe_id": d["recipe_id"], "version": d["version"],
                               "sha256": d["_sha256"], "path": d["_path"]} for d in docs],
                             indent=2))
            return 0
        if args.cmd == "show":
            if args.json:
                doc = next(d for d in R.load_all(args.repo) if d["recipe_id"] == args.recipe_id)
                print(json.dumps(doc, indent=1, ensure_ascii=False))
            else:
                print(R.summary(args.repo, args.recipe_id))
            return 0
        binding = R.recipe_set(args.repo, regions=args.region, text=args.text)
        print(json.dumps({"avatar": args.avatar, **binding}, indent=2))
        for r in binding["recipes"]:
            print()
            print(R.summary(args.repo, r["recipe_id"]))
        return 1 if (args.require and not binding["recipes"]) else 0
    except (R.RecipeError, StopIteration) as exc:
        print(f"REFUSED: {exc or 'no such recipe'}", file=sys.stderr)
        return 1


def _disposition(args) -> int:
    from factory import storage as ST
    from factory.recipes import learning as LN
    from tools.phase import ship_finish_chain as SFC
    state = LN.RETAINED if args.state == "retained" else LN.NOT_RETAINED
    keep = None
    if args.retained_instead:
        k = LN.disposition(args.repo, args.product, args.retained_instead)
        keep = {"tag": args.retained_instead, "sha256": (k or {}).get("sha256")}
    got = LN.record_disposition(args.repo, args.product, args.tag, state, by=args.by, reason=args.reason, retained_instead=keep)
    out = {"disposition": got}
    if got.get("ok"):
        out["retirement"] = SFC.retire_after_disposition(args.product, args.tag, repo=args.repo, log=lambda m: print(m, file=sys.stderr))
        if args.storage_key:
            out["storage"] = ST.close_lifecycle(args.repo, args.storage_key, args.state) or ST.lifecycle_report(args.repo, args.storage_key) or {"note": "no storage lifecycle is recorded for %s" % args.storage_key}
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))
    return 0 if got.get("ok") else 1


def _software(args) -> int:
    from factory.recipes import learning as LN
    repo = args.repo
    if args.action == "ingest":
        print(json.dumps(LN.ingest(repo), indent=1))
        return 0
    if args.action == "check":
        probs = LN.upgrade_problems(repo, args.component, args.version)
        print(json.dumps({"component": args.component, "version": args.version, "baseline": LN.baseline(repo).get(args.component), "allowed": not probs, "refusals": probs}, indent=1))
        return 1 if probs else 0
    if args.action == "qualify":
        if not args.entry or not args.fixture:
            print("REFUSED: qualify needs an entry id and --fixture <pytest target>; a trial that needs an application runs through the launchers with AF_QUALIFICATION on a marked copy", file=sys.stderr)
            return 2
        got = LN.qualify_fixture(repo, args.entry, args.fixture, claims=args.claim)
        print(json.dumps(got, indent=1))
        return 1 if got.get("refused") or got.get("result") != "PASS" else 0
    if args.action == "mark-copy":
        entry = next((e for e in LN.load(repo).get("entries") or [] if e.get("id") == args.entry), None)
        if entry is None or not args.dir:
            print("REFUSED: mark-copy needs an existing entry id and --dir", file=sys.stderr)
            return 2
        comp, ver = (args.component, args.version) if args.component else LN.subject_of(entry)
        print(json.dumps(LN.mark_qualification_copy(args.dir, args.entry, comp, ver), indent=1))
        return 0
    table = LN.load(repo)
    rows = []
    for e in table.get("entries") or []:
        row = {"id": e.get("id"), "disposition": e.get("disposition"), "evidence_level": e.get("evidence_level")}
        if e.get("disposition") == "adopted_with_evidence":
            row["adoption_problems"] = LN.adoption_problems(repo, e)
        rows.append(row)
    inbox = LN.read_inbox((table.get("inbox") or {}).get("path")) if table.get("inbox") else {"readable": False, "unknown_sources": ["<no inbox configured>"]}
    print(json.dumps({"baseline": LN.baseline(repo), "pin_files": LN.pins(repo), "table_problems": LN.problems(table), "entries": rows, "inbox_readable": inbox["readable"],
                      "unknown_sources": inbox["unknown_sources"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
