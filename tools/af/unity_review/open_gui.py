"""Open the AF Review editor (detached GUI). Holds the Unity lease only for the launch check.

    python -m tools.af.unity_review.open_gui [--identity ASSET_PATH] [--no-play] [--dry-run]

`--help` and `--dry-run` have NO side effects: nothing is imported that touches Unity, no lease is taken, no editor is observed or launched. Unknown arguments are rejected.

`--identity` (or the AF_REVIEW_IDENTITY environment variable; the flag wins) is the asset path of a lineage's identity json - normally the launch_args printed by
`python -m tools.af.unity_review.face_identity <manifest>`. ONE argument: the prefab, FBX, hashes and scene all derive from that file. Unset = the original lord-z-arm-v4 review.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

DETACHED = 0x00000008 | 0x00000200            # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP


def build_command(editor, project, work, *, identity=None, no_play=False):
    """The editor command line. Pure: touches nothing."""
    cmd = [str(editor), "-projectPath", str(project), "-executeMethod", "AFReview.OpenReview.Open", "-logFile", str(Path(work) / "unity-gui.log"),
           "-afBridge", "AvatarFactory.Bridge.AFReview", "-afReviewOut", str(Path(work) / "out")]
    if identity:
        cmd += ["-afReviewIdentity", identity]
    if no_play:
        cmd += ["-afReviewNoPlay"]
    return cmd


def launch(cmd, project, work, repo, *, lease_cls=None, observe=None, popen=None, sleep=time.sleep, max_attempts=None, out=print, preflight=None, watch=None):
    """Take the Unity lease for the launch check, refuse if an editor already holds the project, verify the scripts compile (shared preflight: no Safe Mode dialog for Gary to close), then start the editor detached.
    Returns the pid.  A viewer stays open on purpose: after the launch only a BOUNDED window is watched (a compile error / Safe Mode closes it), then it is never touched.

    Retries while the lease is busy (as before) up to `max_attempts` (None = keep waiting). A held project is a refusal, not a retry.
    """
    if lease_cls is None:
        from factory.supervisor.lease import WriterLease as lease_cls
    if observe is None:
        from factory.avatar import editor_lock
        observe = editor_lock.observe
    if preflight is None:
        from tools.runtime_probe import unity_run

        def preflight(c, p, w):
            return unity_run.preflight(c, p, w, memory_repo=repo) or unity_run.ram_refusal(repo, "unity-viewer", False, p, stage="viewer")
    if watch is None:
        from tools.runtime_probe import unity_run
        watch = unity_run.watch_launch
    popen = popen or subprocess.Popen
    attempts = 0
    while True:
        attempts += 1
        try:
            with lease_cls(repo, resource="unity", holder="unity-review:gui-launch", timeout=60):
                state = observe(project, work)
                if not state.may_launch:
                    raise SystemExit("editor already holds the project: %s" % state.as_dict())
                bad = preflight([cmd[0]], project, work)
                if bad:
                    raise SystemExit("the viewer was NOT opened: %s (%s) %s" % (bad.get("status"), bad.get("message"), "; ".join(map(str, bad.get("errors") or bad.get("evidence") or []))[:600]))
                proc = popen(cmd, creationflags=DETACHED, close_fds=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                out("launched pid %s" % proc.pid)
            stopped = watch(proc.pid, Path(work) / "unity-gui.log")
            if stopped:
                raise SystemExit("the viewer was closed because the Editor reported %s right after opening: %s" % (stopped.get("cause") or stopped.get("status"), "; ".join(stopped.get("errors") or [])[:600]))
            return proc.pid
        except SystemExit:
            raise
        except Exception as exc:                                       # lease busy / transient: wait and retry, bounded when asked
            out("waiting: %s" % str(exc)[:120])
            if max_attempts is not None and attempts >= max_attempts:
                raise
            sleep(20)


def parse(argv):
    ap = argparse.ArgumentParser(prog="open_gui", description=__doc__.split("\n")[0])
    ap.add_argument("--identity", default=None, help="identity json asset path (default: $AF_REVIEW_IDENTITY, else the original lineage)")
    ap.add_argument("--no-play", action="store_true", help="open without entering Play Mode (-afReviewNoPlay)")
    ap.add_argument("--dry-run", action="store_true", help="print the command and launch nothing (no lease, no editor observation)")
    return ap.parse_args(argv)


def main(argv=None, *, env=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    env = os.environ if env is None else env
    identity = a.identity or env.get("AF_REVIEW_IDENTITY") or None
    from tools.af.unity_review.paths import PROJECT, REPO, WORK
    from factory.avatar import bridge
    cmd = build_command(bridge.find_editor(REPO)["path"], PROJECT, WORK, identity=identity, no_play=a.no_play)
    if a.dry_run:
        print(" ".join('"%s"' % c if " " in c else c for c in cmd))
        return 0
    launch(cmd, PROJECT, WORK, REPO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
