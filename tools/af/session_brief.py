"""SessionStart brief for the ACTIVE avatar project -- no default product.

    python tools/af/session_brief.py --hook [--avatar X] [--region R] [--stage S]

Resolves the active project (`factory.chronicle.active_project`): explicit
`--avatar`, else AF_ACTIVE_AVATAR, else the sole `avatar-projects/*/PROJECT.json`.
Several projects and no choice is a REFUSAL, printed with every candidate and
how to choose -- never a silent pick, never a merged brief.

Then prints the task-scoped brief (`factory.chronicle.retrieval`): general
principles from other products first, then the active product's own history.

`--hook` always exits 0: a SessionStart hook must tell the session WHY,
never block it. Without `--hook` a refusal exits 1. Read-only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.chronicle import active_project as AP  # noqa: E402
from factory.chronicle import retrieval as R  # noqa: E402


def build_parser():
    p = argparse.ArgumentParser(prog="session_brief", description=__doc__)
    p.add_argument("--hook", action="store_true",
                   help="SessionStart mode: always exit 0")
    p.add_argument("--avatar", default=None,
                   help=f"the active product (else {AP.ENV_VAR}, else the "
                        f"sole project package)")
    p.add_argument("--region", default=None)
    p.add_argument("--stage", default=None)
    p.add_argument("--json", action="store_true")
    p.add_argument("--finish", action="store_true", help="include current candidate, actionable finish work and runtime history (read-only)")
    p.add_argument("--repo", default=str(REPO_ROOT), help=argparse.SUPPRESS)
    return p


def main(argv=None, *, env=None, out=None) -> int:
    args = build_parser().parse_args(argv)
    if out is None:
        out = sys.stdout
        try:                      # a Windows console must not kill the hook
            out.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    repo = Path(args.repo)
    fail = 0 if args.hook else 1
    mission = None
    errors = []

    def problem(message):
        errors.append(message)
        if args.json:
            print(json.dumps({"mission": mission, "errors": errors}, ensure_ascii=True), file=out)
        else:
            print(message, file=out)
    # THE ACTIVE MISSION FIRST: the last AUTHORIZED mission (open, live plan), never the newest file, a branch name or a worktree name.
    try:
        from factory.avatar import active_mission as AM
        mission = AM.derive(repo, product=args.avatar)
        if not args.json:
            print(AM.render(mission) + "\n", file=out)
    except Exception as exc:  # noqa: BLE001 -- the hook must speak, not vanish
        errors.append(f"ACTIVE MISSION COULD NOT BE DERIVED: {type(exc).__name__}: {exc}")
        if not args.json:
            print(errors[-1] + "\nTreat avatar authoring as blocked until it can.\n", file=out)
    try:
        active = AP.resolve_active(repo, explicit=args.avatar,
                                   env=os.environ if env is None else env,
                                   cwd=Path.cwd())
    except AP.ActiveProjectError as exc:
        lines = [f"ACTIVE PROJECT NOT RESOLVED: {exc}"]
        if exc.candidates:
            lines.append("  candidates: " + ", ".join(exc.candidates))
        lines.append(f"  choose: --avatar <id>, or set {AP.ENV_VAR}=<id>. "
                     f"No lessons were loaded and no project's authority "
                     f"applies until one is chosen.")
        problem("\n".join(lines))
        return fail
    try:
        result = R.retrieve_for(repo, active["product"], region=args.region,
                                stage=args.stage)
    except Exception as exc:  # noqa: BLE001 -- the hook must speak, not vanish
        problem(f"LESSON RETRIEVAL FAILED for {active['product']!r}: "
              f"{type(exc).__name__}: {exc}\nTreat this product's writers as "
              f"blocked until this is fixed.")
        return fail
    if args.json:
        doc = dict(result)
        doc["own"] = [{k: v for k, v in o.items() if k != "event"}
                      for o in result["own"]]
        doc["active"] = active
        doc["mission"] = mission
        doc["errors"] = errors
        from factory.recipes import learning as LN
        doc.update(current_candidate=None, retained=None)
        try:
            cur = LN.current_candidate(repo, active["product"], mission=mission)
            doc["current_candidate"] = cur
            doc["retained"] = LN.retrieve(repo, active["product"], source_sha256=(cur or {}).get("sha256"))
        except Exception as exc:  # Same resilience as text mode; an error is never an empty successful memory.
            errors.append("RETAINED PARTS / PROVEN METHODS unavailable: %s: %s" % (type(exc).__name__, str(exc)[:200]))
        if args.finish:
            from tools.af import continuation
            doc["continuation"] = continuation.snapshot(repo, active["product"], mission=mission)
        print(json.dumps(doc, indent=2, ensure_ascii=False, default=str),
              file=out)
        return fail if errors else 0
    head = (f"ACTIVE PROJECT {active['product']} ({active['how']}"
            + (f", asked as {active['requested']!r}"
               if active.get("requested") not in (None, active["product"])
               else "") + ")")
    print("\n".join([head, *R.brief_lines(result),
                     "Lessons carry method; verdicts stay with their lineage. "
                     "Nothing here is a human verdict."]), file=out)
    try:                                                          # what a new session retrieves before it authors anything: retained parts, proven methods, rejected attempts, pending qualifications
        from factory.recipes import learning as LN
        cur = LN.current_candidate(repo, active["product"], mission=mission)
        if cur is None:
            print("RETAINED PARTS: no open plan names a candidate, so no per-part checklist is retrieved (nothing is assumed).", file=out)
        print(LN.brief(repo, active["product"], source_sha256=(cur or {}).get("sha256"), how=(cur or {}).get("how")), file=out)
    except Exception as exc:  # noqa: BLE001 -- the hook must speak, not vanish
        print("RETAINED PARTS / PROVEN METHODS: retrieval unavailable (%s)" % str(exc)[:200], file=out)
    if args.finish:
        from tools.af import continuation
        print(json.dumps(continuation.snapshot(repo, active["product"], mission=mission), indent=2, ensure_ascii=True), file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
