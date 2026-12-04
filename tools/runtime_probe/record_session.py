"""Record one runtime test session: the client's OSC output (the real Viseme / Voice / contact-driven AFC_* values) and a video of the VRChat window, side by side in time.

    python tools/runtime_probe/record_session.py OUT_DIR --seconds 120
Writes OUT_DIR/osc.jsonl, OUT_DIR/vrchat.mp4 and OUT_DIR/session.json (start times, ffmpeg and OSC exit status).  Needs ffmpeg on PATH and the VRChat window titled 'VRChat'.
It records; it judges nothing, and a recording the client did not produce (no OSC packets, no window) is reported as such."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--seconds", type=float, default=120.0); ap.add_argument("--fps", type=int, default=15)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent
    started = datetime.now(timezone.utc).isoformat()
    osc = subprocess.Popen([sys.executable, str(here / "osc_listen.py"), str(out / "osc.jsonl"), "--seconds", str(a.seconds + 3)], stdout=open(out / "osc-summary.json", "w"), stderr=subprocess.STDOUT)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "gdigrab", "-framerate", str(a.fps), "-i", "title=VRChat", "-t", str(a.seconds), "-pix_fmt", "yuv420p", str(out / "vrchat.mp4")],
                          stderr=open(out / "ffmpeg.log", "w"))
    ff_rc = ff.wait(); osc_rc = osc.wait()
    lines = sum(1 for _ in open(out / "osc.jsonl", encoding="utf-8"))
    (out / "session.json").write_text(json.dumps({"started_utc": started, "seconds": a.seconds, "ffmpeg_rc": ff_rc, "osc_rc": osc_rc, "osc_packets_recorded": lines,
                                                   "video": str(out / "vrchat.mp4"), "note": "ffmpeg_rc != 0 means the VRChat window was not capturable; osc_packets_recorded == 0 means OSC is not enabled in the client"}, indent=1))
    print(open(out / "session.json").read())


if __name__ == "__main__":
    main()
