"""Per-segment forearm twist of a Unity pose-transforms dump.

    python -m tools.af.seg_twist <pose-transforms.json | verify-dir> [--out FILE]
        [--table] [--poses a,b,c] [--helper-pattern Z{side}LowerArmTwist] [--right-handed]

A verify dir is read at `<dir>/unity-parity/play-probe-report-pose-transforms.json`.
Reads, never modifies, its input. Writes the full `af-seg-twist/1` record to
--out (never over an existing file) or to stdout; --table prints the compact
table instead (to stdout, and beside --out). See factory/limbs/segtwist.py
for every definition, sign and validity rule.

Exit: 0 written, 2 usage or unreadable input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.limbs import segtwist as T  # noqa: E402

DUMP_REL = Path("unity-parity") / "play-probe-report-pose-transforms.json"
DEFAULT_POSES = ("unity.rest", "arm.pronation", "arm.supination", "angle.pronate_90", "angle.supinate_90",
                 "angle.elbow_90+pronate_90", "angle.elbow_90+supinate_90", "angle.elbow_120",
                 "elbow_120+twist_0", "hand.fist")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="seg_twist", description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("--out")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--poses", help="comma-separated labels for --table (default: the B10 set)")
    ap.add_argument("--helper-pattern", default=T.HELPER_PATTERN)
    ap.add_argument("--right-handed", action="store_true")
    a = ap.parse_args(argv)
    p = Path(a.src)
    if p.is_dir():
        p = p / DUMP_REL
    try:
        raw = p.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
        res = T.seg_twist(doc, left_handed=not a.right_handed, helper_pattern=a.helper_pattern)
    except (OSError, ValueError) as e:
        print("seg_twist: %s" % e, file=sys.stderr)
        return 2
    res["input"] = {"path": p.as_posix(), "sha256": hashlib.sha256(raw).hexdigest()}
    labels = [s for s in a.poses.split(",")] if a.poses else list(DEFAULT_POSES)
    table = T.format_table(T.table_rows(res, labels))
    if a.out:
        out = Path(a.out)
        if out.exists():
            print("seg_twist: %s exists; never overwritten" % out, file=sys.stderr)
            return 2
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
        if a.table:
            out.with_suffix(".table.txt").write_text(table + "\n", encoding="utf-8", newline="\n")
    if a.table:
        print(table)
    elif not a.out:
        print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
