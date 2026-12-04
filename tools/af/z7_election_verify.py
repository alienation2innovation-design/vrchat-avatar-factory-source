"""Measure the reference rows again, under the DERIVED closing-axis election.

WHY. `factory/motion/digit_axis.py` replaces `hand_sweep.measure_bend`'s
six-cardinal search with a derivation from bone heads and tails. That
election is upstream of every hand measurement the factory makes, so a
rewiring of it can move every number without any gate noticing. Lane
Z4B-A INFERRED that its election keeps the repaired master at zero
crossings, from a <=2.1 degree per-finger axis agreement. Inference is
not the standard here: its FIRST derivation was also plausible, was the
exact optimum of the objective the old search scored, and scored the
repaired master 44 crossings against its own 0.

So this re-measures the three rows the bisection and the like-for-like
chain published, with the same instrument
(`blender_scripts/authoring/motion/integrity_probe.py`) and the same
axis probe (`c23_bend_axis_probe`), through the real pinned Blender,
against the NEW election:

  * the repaired master `b8f1ac698a6b` -- must stay dx 0 / gate PASS
  * the promoted, rolled-back build `9fae9b36c7b0` -- must stay bad
  * the c12 output of the roll-carrying lane -- must stay dx 0 / PASS

Every `.blend` is hashed before its verdict is believed. Nothing is
piped; each Blender invocation's output goes to a file and its own
returncode is recorded.

    python tools/af/z7_election_verify.py --out <fresh empty dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.af import chain_likeforlike as chain  # noqa: E402


def measure_one(label: str, blend: Path, out_root: Path,
                expected_sha: str | None = None) -> dict:
    """Hash, probe and read the elected axes off ONE blend."""
    blend = Path(blend)
    row = {"label": label, "blend": blend.as_posix()}
    if not blend.is_file():
        row["outcome"] = "MISSING"
        return row
    measured = chain.sha256(blend)
    row["sha256"] = measured
    if expected_sha is not None and measured != expected_sha:
        row["outcome"] = "HASH_MISMATCH"
        row["expected_sha256"] = expected_sha
        return row
    lane_dir = out_root / label
    lane_dir.mkdir(parents=True, exist_ok=True)
    result = chain.measure(blend, lane_dir, label)
    row["integrity_exit_code"] = result.get("integrity_exit_code")
    row["axes_exit_code"] = result.get("axes_exit_code")
    if "integrity" in result:
        row["row"] = chain.row_of(result["integrity"])
    if "axes" in result:
        row["axes"] = result["axes"]
    # The full per-digit election, not only the reported cardinal.
    axes_path = lane_dir / f"_axes_{label}" / f"axes_{label}.json"
    if axes_path.is_file():
        row["axes_full"] = json.loads(axes_path.read_text("utf-8"))["sides"]
    row["outcome"] = ("OK" if row.get("integrity_exit_code") == 0
                      and row.get("axes_exit_code") == 0 else "FAILED")
    return row


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="z7_election_verify")
    parser.add_argument("--out", required=True, help="a FRESH, EMPTY directory")
    parser.add_argument("--blend", action="append", default=[],
                        metavar="LABEL=PATH",
                        help="an extra blend to measure, repeatable")
    args = parser.parse_args(argv)

    out_root = Path(args.out).resolve()
    if out_root.exists() and any(out_root.iterdir()):
        raise SystemExit(f"REFUSED: {out_root} is not empty.")
    out_root.mkdir(parents=True, exist_ok=True)

    targets = [("master", chain.MASTER, chain.MASTER_SHA),
               ("promoted", chain.PROMOTED, chain.PROMOTED_SHA)]
    for spec in args.blend:
        label, _, path = spec.partition("=")
        targets.append((label, Path(path), None))

    rows = []
    for label, blend, expected in targets:
        print(f"== {label} ==")
        row = measure_one(label, blend, out_root, expected)
        rows.append(row)
        print(f"  {label}: {row.get('outcome')} "
              f"{json.dumps(row.get('row', {}), sort_keys=True)}")
        print(f"  axes: {json.dumps(row.get('axes', {}), sort_keys=True)}")

    result = {"tool": "z7_election_verify",
              "election": "factory.motion.digit_axis.elect_closing_axis",
              "instrument": chain.PROBE.as_posix(),
              "axis_instrument": chain.AXES.as_posix(),
              "rows": rows}
    (out_root / "z7_election_verify.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nwrote {out_root / 'z7_election_verify.json'}")
    return 0 if all(r.get("outcome") == "OK" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
