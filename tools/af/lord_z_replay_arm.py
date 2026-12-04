"""Replay R1, family `limbs`: a thin adapter over the GENERIC family runner.

    python -m tools.af.lord_z_replay_arm run --source <source id> [--timeout S]

Everything is `tools/af/region_family.py`: identity resolution, the project
package's writer and source, the staging root, the writer-iteration gate, the
receipt and the RECIPE_REPLAY postflight. This file only names the product
EXPLICITLY (`--avatar lord-z`, never an implicit default) and the action.

The writer `replay-r1-limbs` is not registered in
`avatar-projects/lord-z/PROJECT.json` yet, so today this refuses with
`region_family.NotAWriter` before anything is created. Registering the
writer (its recipe families, stages and source) is the package's decision,
never this file's.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.af import region_family as RF  # noqa: E402

AVATAR = "lord-z"
ACTION = "replay-r1-limbs"


def run(*, source_id, timeout=7200, repo_root=REPO_ROOT) -> dict:
    return RF.run(avatar=AVATAR, action=ACTION, source_id=source_id,
                  timeout=timeout, repo_root=repo_root)


def main(argv=None, *, repo_root=REPO_ROOT) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--source", required=True,
                   help="a source id declared in the lord-z project package")
    p.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args(argv)
    return RF.main(["run", "--avatar", AVATAR, "--action", ACTION, "--source", a.source,
                    "--timeout", str(a.timeout)], repo_root=repo_root)


if __name__ == "__main__":
    raise SystemExit(main())
