"""LB-QUEST1 driver -- build the Android/Quest derivative of Lord Zyvrax.

Outside Blender. Guards everything upstream exactly as LB-UNITY1 does:
the approved 0.1.0 master, the five LB-PC1 frozen files, the LB-RIG1 rig
and the LB-FACE1 facial avatar -- eight artefacts, re-hashed before AND
after every stage.

    python tools/lb_quest.py <stage> [--out-dir ...] [--set k=v ...]

Stages are the ``qN_*.py`` modules in
``blender_scripts/authoring/lb_quest``.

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

STAGE_DIR = REPO_ROOT / "blender_scripts" / "authoring" / "lb_quest"
WORK = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
DEFAULT_OUT = WORK / "0.6.0-quest"


def run_stage(stage: str, out_dir: Path, overrides: dict, timeout: int,
              quiet: bool) -> dict:
    """One Quest stage, guarded by the same eight frozen hashes."""
    # lb_unity.run_stage resolves its script against its OWN stage dir,
    # so the module constant is redirected for the call rather than the
    # function being duplicated here.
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
