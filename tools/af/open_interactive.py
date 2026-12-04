"""Open an interactive checkpoint in the Blender program, under the factory lease.

    python -m tools.af.open_interactive <checkpoint.blend> [--view front|right|left|back] [--dry-run]

WHAT IT GUARANTEES (Gary: inspect the exact model, interactively):
  * the capacity-one Blender WriterLease is held for the whole session, so no
    factory writer can be running on the same file while a person navigates it;
  * the checkpoint's sha256 is recorded before launch and again after Blender
    closes, and the record says whether the file changed (an inspection must
    not save; if the person saves, the record says so and names the hash);
  * the pinned Blender (config/factory.toml) is used;
  * one JSON line per session is appended beside the checkpoint
    (`<checkpoint>.inspections.jsonl`): start/end UTC, view, exit code, hashes.

It refuses a checkpoint that lacks its sidecar `.checkpoint.json` (so an
arbitrary blend is not opened as if it were a verified checkpoint) or whose
recorded output hash no longer matches the file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_checkpoint(blend: Path) -> dict:
    """The sidecar record, after proving the file is the one it describes."""
    side = blend.with_suffix(".checkpoint.json")
    if not side.is_file():
        raise SystemExit("REFUSED: %s has no sidecar %s: not a verified checkpoint" % (blend.name, side.name))
    rec = json.loads(side.read_text(encoding="utf-8"))
    want = (rec.get("output") or {}).get("sha256")
    have = _sha(blend)
    if want != have:
        raise SystemExit("REFUSED: %s sha256 %s does not match its checkpoint record %s"
                         % (blend.name, have[:12], str(want)[:12]))
    if rec.get("refusals"):
        raise SystemExit("REFUSED: the checkpoint record carries refusals: %s" % rec["refusals"])
    return rec


def command(blend: Path, view: str) -> list:
    from tools.lb_retopo import blender_exe
    return [blender_exe(), str(blend), "--python", str(REPO / "blender_scripts" / "qa" / "interactive_view.py"),
            "--", "--view", view]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("blend")
    ap.add_argument("--view", default="front", choices=("front", "right", "left", "back"))
    ap.add_argument("--dry-run", action="store_true", help="verify the checkpoint and print the command; launch nothing")
    a = ap.parse_args(argv)
    blend = Path(a.blend).resolve()
    rec = check_checkpoint(blend)
    cmd = command(blend, a.view)
    print("checkpoint: %s" % blend)
    print("  candidate sha256 %s" % rec["candidate"]["sha256"][:16])
    print("  frames %s, scrub worst %s mm, forward axis %s" % (rec.get("output_frames"), rec.get("scrub_worst_mm"),
                                                             rec.get("forward_world")))
    print("  command: %s" % " ".join('"%s"' % c if " " in c else c for c in cmd))
    if a.dry_run:
        return 0
    from factory.supervisor.lease import WriterLease
    log = blend.with_suffix(".inspections.jsonl")
    before = _sha(blend)
    with WriterLease(REPO, holder="interactive_inspection:" + blend.name):
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        print("lease held; opening Blender (close it to release the lease and finish the record)")
        proc = subprocess.run(cmd)
        ended = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    after = _sha(blend)
    entry = {"checkpoint": blend.name, "view": a.view, "started_utc": started, "ended_utc": ended,
             "exit": proc.returncode, "sha256_before": before, "sha256_after": after,
             "modified_by_the_session": before != after}
    with open(log, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(entry) + "\n")
    print("session recorded: %s" % json.dumps(entry))
    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
