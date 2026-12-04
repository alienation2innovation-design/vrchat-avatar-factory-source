"""Bake-at-assembly order R3: re-judge an existing torso job's renders under the geometry-only board.

Re-composes the two-row board (source, candidate geometry) from the job's saved raw renders (no Blender), runs the region prescreen (factory.supervisor.torso_job.prescreen_prompt) through the
claude CLI, and writes the board, the log and a record next to the evidence.  The mesh is never touched.

    python -m tools.c007_geometry_prescreen --job <jobs/v2-c007-seamN> --board-json <a board.json with the view list> --out <dir> [--label seamN]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

KEYS = ["full_front", "full_back", "close_chest", "close_abdomen_navel", "close_obliques_left", "close_tail_socket"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--board-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="candidate")
    a = ap.parse_args(argv)
    from factory.avatar import torso_board
    from factory.supervisor import torso_job
    views = json.loads(Path(a.board_json).read_text("utf-8"))["views"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = torso_board.compose(Path(a.job) / "board_work", views, out / "board", a.label)
    panels = [str(out / "board" / f"{k}.png") for k in KEYS]
    prompt = torso_job.prescreen_prompt(panels)
    r = subprocess.run(["claude", "-p", prompt, "--allowedTools", "Read", "--add-dir", str(out / "board"), "--output-format", "text"], capture_output=True, text=True, timeout=1200, cwd=str(out), stdin=subprocess.DEVNULL)
    text = r.stdout or ""
    (out / "prescreen.log").write_text(text, "utf-8")
    last = [x.strip("` ") for x in text.strip().splitlines() if x.strip()][-1:] or [""]
    verdict = last[0] if last[0] in ("PRESCREEN_PASS", "PRESCREEN_FAIL") else "PRESCREEN_UNAVAILABLE"
    rec = {"schema": "af-geometry-prescreen/1", "label": a.label, "job": str(a.job), "rows": ["source", "cand_geo"], "looked_at": KEYS, "verdict": verdict,
           "board_sha256": files["BOARD.png"]["sha256"], "log_sha256": hashlib.sha256((out / "prescreen.log").read_bytes()).hexdigest(), "mesh_touched": False}
    (out / "prescreen.json").write_text(json.dumps(rec, indent=1), "utf-8")
    print(json.dumps(rec))
    return 0 if verdict != "PRESCREEN_UNAVAILABLE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
