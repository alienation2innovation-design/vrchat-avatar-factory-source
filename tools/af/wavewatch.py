"""Emit one event line per meaningful change in a running af-wave.

Designed for a Monitor: stdout is the event stream, one line per thing
worth waking someone for, and it exits once every lane has reached a
terminal state.

COVERAGE IS THE WHOLE POINT. Silence must never be able to look like
success. This emits on every terminal state it can distinguish -- a
lane finishing, a lane going silent with nothing to show, a lane
writing to stderr, a lane's branch gaining commits -- not only on the
happy path. If a worker crashed right now, this would say so rather
than simply going quiet.

It reports MILESTONE completion (artefacts on disk against artefacts
the manifest requires), not effort remaining.

Usage:
    python -m tools.af.wavewatch <wave_id> [--interval 60]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.af import waveprogress as WP            # noqa: E402

TERMINAL = ("DONE", "STALLED")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="wavewatch")
    ap.add_argument("wave_id")
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args(argv)

    seen: dict = {}
    started = time.time()
    print(f"[watch] {a.wave_id}: armed, polling every {a.interval}s",
          flush=True)

    while True:
        try:
            rep = WP.collect(a.wave_id)
        except Exception as exc:                    # never die on a hiccup
            print(f"[watch] poll failed: {exc}", flush=True)
            time.sleep(a.interval)
            continue

        terminal = 0
        for L in rep["lanes"]:
            tid = L["task_id"]
            now = (L["health"], L["percent"], L["commits_above_base"],
                   L["stderr_bytes"] > 0)
            was = seen.get(tid)
            if L["health"] in TERMINAL:
                terminal += 1

            if was == now:
                continue
            seen[tid] = now

            if was is None:
                continue        # first sighting is a baseline, not an event

            health, pct, commits, had_err = now
            mins = round((time.time() - started) / 60)

            if health == "DONE":
                print(f"[DONE] {tid} finished — {pct}% "
                      f"({L['done']}/{L['total']} milestones), "
                      f"{commits} commit(s), {L['tool_calls']} tool calls, "
                      f"{mins}m in", flush=True)
            elif health == "STALLED":
                print(f"[STALLED] {tid} — silent {L['age_s']}s with "
                      f"required outputs MISSING. Not the same as finished: "
                      f"{L['done']}/{L['total']} milestones on disk",
                      flush=True)
            elif had_err and (was and not was[3]):
                print(f"[STDERR] {tid} wrote {L['stderr_bytes']} bytes to "
                      f"stderr — worth a look", flush=True)
            elif was and pct != was[1]:
                print(f"[{pct}%] {tid} — {L['done']}/{L['total']} "
                      f"milestones, {commits} commit(s), {health.lower()}",
                      flush=True)
            elif was and commits != was[2]:
                print(f"[commit] {tid} — {commits} commit(s) above base, "
                      f"{pct}%", flush=True)

        if terminal == len(rep["lanes"]):
            done = sum(1 for L in rep["lanes"] if L["health"] == "DONE")
            print(f"[watch] all {len(rep['lanes'])} lanes terminal "
                  f"({done} done, {len(rep['lanes']) - done} stalled) — "
                  f"watch ending", flush=True)
            return 0

        time.sleep(a.interval)


if __name__ == "__main__":
    raise SystemExit(main())
