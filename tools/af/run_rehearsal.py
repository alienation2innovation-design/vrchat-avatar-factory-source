"""Run the adversarial Supervisor rehearsal once, for real.

    python tools/af/run_rehearsal.py

THE LAUNCHER OWNS THE TRANSACTION, and this file is the launcher. It
resolves the pinned Blender, resolves the current PC master to open
READ-ONLY, hands both to `rehearsal.run()`, and then throws the run's
own summary away: certification reads `reconstruct()`, which sees only
the Chronicle.

It refuses to run from a linked worktree, because canonical chronicle
history is written from the coordinating checkout only -- the same rule
`chronicle.writer.assert_canonical_checkout` enforces, stated here so
the refusal arrives before four worktrees and a Blender process exist
rather than after.
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from factory.chronicle.writer import Chronicle, is_linked_worktree  # noqa: E402
from factory.supervisor import certification as C  # noqa: E402
from factory.supervisor import rehearsal as R  # noqa: E402

MASTER_POINTER = (Path("builds") / "_work" / "lord-beeruz"
                  / "CURRENT-PC-MASTER.json")


def pinned_blender(repo_root: Path) -> Path:
    config = tomllib.loads(
        (repo_root / "config" / "factory.toml").read_text(encoding="utf-8"))
    exe = Path(config["blender"]["exe"])
    if not exe.is_file():
        raise SystemExit(f"the pinned Blender is not at {exe}")
    return exe


def current_master(repo_root: Path) -> Path:
    """The promoted master, opened read-only and never saved back.

    Resolved through the pointer rather than hardcoded: a rehearsal that
    named a candidate path would rot the first time one was promoted,
    and would then be exercising a file nothing else uses.
    """
    pointer = json.loads(
        (repo_root / MASTER_POINTER).read_text(encoding="utf-8"))
    blend = repo_root / pointer["current"]
    if not blend.is_file():
        raise SystemExit(f"the current master is not on disk: {blend}")
    return blend


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avatar-id", default="lord-zyvrax")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()

    if is_linked_worktree(repo_root):
        raise SystemExit(
            f"{repo_root} is a linked worktree. The rehearsal appends "
            f"canonical history and takes the capacity-1 lease; both "
            f"belong to the coordinating checkout.")

    blender = pinned_blender(repo_root)
    master = current_master(repo_root)
    chronicle = Chronicle(repo_root, args.avatar_id)

    print(f"[rehearsal] blender {blender}")
    print(f"[rehearsal] source  {master.relative_to(repo_root).as_posix()}")
    print(f"[rehearsal] log     {chronicle.path}")

    summary = R.run(chronicle, repo_root=repo_root, blender_exe=blender,
                    source_blend=master)
    print(f"[rehearsal] ran {summary['started_utc']} -> "
          f"{summary['ended_utc']} ({summary['note']})")

    # From here nothing looks at `summary`. The receipt IS the
    # reconstruction, and the certification re-derives it again.
    path, recon = R.write_receipt(chronicle, repo_root, args.avatar_id)
    print(f"[rehearsal] receipt {path}")
    print(json.dumps(recon["verdict"], indent=1))

    row = C.loop_production_proven(repo_root, args.avatar_id)
    print(json.dumps({k: v for k, v in row.items()
                      if k != "what_a_rehearsal_must_show"}, indent=1))
    return 0 if recon["verdict"]["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
