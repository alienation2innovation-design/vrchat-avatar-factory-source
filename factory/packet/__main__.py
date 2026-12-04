"""    python -m factory.packet <verb>

    matrix    Gary's sixteen tokens decomposed, and the thirty cells
    cameras   the world-lock audit and every transfer cost, re-derived
    routing   which rejected artefact belongs in which cell, and why
    packet    the whole ninety-panel document, validated, to stdout
    dry-run   compose the thirty boards against placeholders

Exit codes: 0 the verb succeeded, 1 a refusal this package is supposed
to make, 2 a usage error. Nothing here opens Blender.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from factory.packet import cameras, driver, dryrun
from factory.packet.contracts import PacketDriverError, canonical_json
from factory.visualqa.contracts import VisualQAError


def _emit(body) -> int:
    sys.stdout.write(canonical_json(body) + "\n")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m factory.packet",
        description="the ninety-panel review compositor; renders nothing")
    sub = parser.add_subparsers(dest="verb", required=True)

    sub.add_parser("matrix", help="the thirty cells and the sixteen tokens")
    sub.add_parser("cameras", help="the world-lock audit, re-derived")
    sub.add_parser("routing", help="the rejected-artefact routing audit")

    for name in ("packet", "dry-run"):
        node = sub.add_parser(name)
        node.add_argument(
            "--region",
            help="narrow every cell to one of the brief's regions. "
                 "Without it, body cells refuse with "
                 "AMBIGUOUS_REJECTED_ROUTE, because the body spans two "
                 "rejected artefacts.")
        if name == "dry-run":
            node.add_argument(
                "--out", required=True,
                help="ABSOLUTE output directory. A relative path is "
                     "refused.")
            node.add_argument("--limit", type=int, default=None)
            node.add_argument(
                "--quiet", action="store_true",
                help="write the artefacts and print the summary only")

    args = parser.parse_args(argv)

    try:
        if args.verb == "matrix":
            from factory.motion import deformharness as dh
            return _emit({
                "review_matrix": dh.decompose_review_tokens(),
                "counts": dh.cell_count(),
                "cells": [
                    {"cell_id": driver.cell_id(c.subject, c.view, c.pose),
                     "board_region": driver.board_region(c.subject, c.view),
                     "subject": c.subject, "view": c.view, "pose": c.pose,
                     "caption": c.caption}
                    for c in driver.cells()],
            })
        if args.verb == "cameras":
            return _emit(cameras.camera_document())
        if args.verb == "routing":
            from factory.packet import routing
            return _emit(routing.route_audit())
        if args.verb == "packet":
            return _emit(driver.packet(region_focus=args.region))
        if args.verb == "dry-run":
            out = Path(args.out)
            if not out.is_absolute():
                parser.error(f"--out must be ABSOLUTE; got {out!r}")
            index = dryrun.write(out, region_focus=args.region,
                                 limit=args.limit)
            if args.quiet:
                sys.stdout.write(dryrun.summary(index) + "\n")
                return 0
            return _emit(index)
    except (PacketDriverError, VisualQAError) as exc:
        sys.stderr.write(f"REFUSED: {exc}\n")
        return 1

    parser.error(f"unknown verb {args.verb!r}")
    return 2


if __name__ == "__main__":                        # pragma: no cover
    raise SystemExit(main())
