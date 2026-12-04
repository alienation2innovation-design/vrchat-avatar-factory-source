"""The runnable recipe.

    python -m factory.visualqa check
    python -m factory.visualqa plan    --out <ABSOLUTE dir>
    python -m factory.visualqa boards  --out <ABSOLUTE dir> [--limit N]
    python -m factory.visualqa packet  --out <ABSOLUTE dir> [--limit N]
    python -m factory.visualqa extract --manifest <ABSOLUTE path>

Exit codes follow the project's CLI: 0 ok, 1 refused-or-failed, 2 usage.

`--out` is absolute on purpose and the parser refuses a relative path
rather than resolving it against the cwd. The bug this package is
routing around — a board written with `out.parent.parent` and indexed
with `out.parent` — is exactly what a resolved-against-cwd relative path
produces the first time somebody runs the tool from a different
directory.

Nothing here opens Blender. `boards` composes from PNGs that exist and
draws a labelled placeholder for every panel that does not.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from factory.visualqa import boards, cameraplan, gaps, legs, packet, plan
from factory.visualqa.contracts import VisualQAError


def _absolute(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError(
            f"{value!r} is relative. Pass an absolute path.")
    return path


def _emit(payload) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="factory.visualqa",
        description="AF-R14 matched visual QA — build the picture packet")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="verify the committed camera plan, the "
                                 "region map and the reference gaps")
    for name in ("plan", "boards", "packet"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=_absolute,
                       required=name != "plan")
        p.add_argument("--repo-root", type=_absolute, default=None)
        if name != "plan":
            p.add_argument("--limit", type=int, default=None,
                           help="compose only the first N boards")
    extract = sub.add_parser("extract")
    extract.add_argument("--manifest", type=_absolute, default=None)

    args = parser.parse_args(argv)

    try:
        if args.command == "check":
            report = {
                "camera_plan": cameraplan.verify_against_live(),
                "subject_attachment": cameraplan.assert_subject_attached(),
                "legs": legs.legs_digest(),
                "reference_gaps": gaps.gaps_block()["arithmetic"],
                "no_silent_upgrade": gaps.assert_no_silent_upgrade(),
                "plan_digest": plan.plan_digest(),
            }
            _emit(report)
            return 0

        if args.command == "plan":
            body = plan.build()
            if args.out is not None:
                args.out.mkdir(parents=True, exist_ok=True)
                (args.out / "render-plan.json").write_text(
                    json.dumps(body, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")
            _emit({"plan_digest": body["plan_digest"],
                   "counts": body["counts"]})
            return 0

        if args.command == "boards":
            body = plan.build()
            index = boards.compose_all(body, args.out,
                                       repo_root=args.repo_root,
                                       limit=args.limit)
            _emit({"board_count": index["board_count"],
                   "index_digest": index["index_digest"]})
            return 0

        if args.command == "packet":
            body = packet.build(args.out, repo_root=args.repo_root,
                                limit=args.limit)
            _emit(packet.summary(body))
            return 0

        if args.command == "extract":
            body = cameraplan.extract(args.manifest)
            _emit({"plan_digest": body["plan_digest"],
                   "frames": len(body["frames"]),
                   "written": str(cameraplan.PLAN_PATH)})
            return 0

    except VisualQAError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1

    parser.error(f"unhandled command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
