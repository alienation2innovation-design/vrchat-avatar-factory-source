"""LB-CORRECT1 driver -- correct Lord Zyvrax at SOURCE.

Three defects were measured on the published avatar and all three live
in the PC master, not in the Quest derivatives (`q10_hand_forensics`,
`RigPose.cs`):

  * the rig ships a modelled A-pose, and Unity's neutral for it puts
    the upper arm 57.194 degrees from horizontal
  * digit 1 is 0.027 degrees from parallel with the other three, yet
    occupies Unity's Thumb slot
  * a sheet of geometry bridges Middle and Little from 0.224 to 0.428
    of the way up both digits

Gary's instruction was to fix at source and unfreeze the PC master.

WHAT "UNFREEZE" MEANS HERE. The frozen directories are NOT edited in
place and this driver still re-hashes all eight artefacts before and
after every stage. Overwriting them would destroy the only record of
what was published and worn -- the evidence that these defects were
real. Instead the corrected master is written as a SUCCESSOR beside
them, and it is the successor that downstream stages consume. The old
master stops being current; it does not stop existing.

    python tools/lb_correct.py <stage> [--out-dir ...] [--set k=v ...]

Stages are the ``cN_*.py`` modules in
``blender_scripts/authoring/lb_correct``.

The frozen guard and the Blender invocation are IMPORTED from
``tools/lb_unity.py`` rather than copied. Two copies of a guard is one
guard and one thing that looks like a guard.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from tools import lb_unity  # noqa: E402

STAGE_DIR = REPO_ROOT / "blender_scripts" / "authoring" / "lb_correct"
WORK = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
DEFAULT_OUT = WORK / "0.9.0-pc-corrected"


def run_stage(stage: str, out_dir: Path, overrides: dict, timeout: int,
              quiet: bool) -> dict:
    """One correction stage, guarded by the same eight frozen hashes."""
    saved_dir, saved_out = lb_unity.STAGE_DIR, lb_unity.DEFAULT_OUT
    lb_unity.STAGE_DIR = STAGE_DIR
    lb_unity.DEFAULT_OUT = DEFAULT_OUT
    try:
        return lb_unity.run_stage(stage, out_dir, overrides, timeout,
                                  quiet)
    finally:
        lb_unity.STAGE_DIR, lb_unity.DEFAULT_OUT = saved_dir, saved_out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--set", action="append", default=[],
                        metavar="KEY=VALUE")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    overrides = {}
    for item in args.set:
        key, _, value = item.partition("=")
        overrides[key] = lb_unity.coerce(value)

    result = run_stage(args.stage, Path(args.out_dir), overrides,
                       args.timeout, args.quiet)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] and result["frozen_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
