"""ONE COMMAND: labelled captures of every loaded candidate at every matched compare pose/camera/view, plus the record table.

    python builds/_work/arm-v4-lanes/unity-review/record_capture.py --set elbow|fist|gestures|base|all [--views lit,flat] [--w 700 --h 620]

Drives the RUNNING review editor (Play Mode; no new Unity, no lease). For each compare entry (Data/compare.json: the same pose + camera on
every loaded candidate) and each view it renders each candidate alone at a matched camera, then this script burns a label onto every PNG
(candidate, identity, pose, side, camera, view, gesture, drive mode incl. 'PLAY VIA GESTURE LAYER', DIAGNOSTIC banner) and writes:
  out/record/<run>/labelled/<candidate>__<compare-id>__<view>.png   one labelled PNG per candidate/pose/side/view
  out/record/<run>/sheets/<compare-id>__<view>.png                  the candidates side by side for that entry
  out/record/<run>/record_table.md  and  record.json                candidate | pose | side | camera | view | observation (blank: to be filled) | capture
The 'observation' column is left EMPTY on purpose: a capture is evidence, what it shows is written by whoever looked at it.
"""
import argparse
import json
import subprocess
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.af.unity_review.paths import REPO, TOOLS, PROJECT, WORK  # noqa: E402
HERE = WORK
OUT = HERE / "out"


def label(img, lines, diagnostic):
    band = 16 * len(lines) + 8
    canvas = Image.new("RGB", (img.width, img.height + band), (60, 8, 8) if diagnostic else (14, 14, 22))
    canvas.paste(img, (0, band))
    d = ImageDraw.Draw(canvas)
    for i, ln in enumerate(lines):
        d.text((6, 4 + 16 * i), ln[:img.width // 6], fill=(255, 190, 190) if (diagnostic and i == 0) else (235, 235, 235), font=ImageFont.load_default())
    return canvas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", default="all")
    ap.add_argument("--views", default="lit,flat")
    ap.add_argument("--w", type=int, default=700)
    ap.add_argument("--h", type=int, default=620)
    ap.add_argument("--frames", type=int, default=24, help="frames to settle after each pose (Gesture-layer transitions)")
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args(argv)
    ops = json.dumps([{"op": "ui", "value": "panel-off"}, {"op": "record", "name": a.set, "ids": a.views.split(","), "w": a.w, "h": a.h, "frames": a.frames},
                      {"op": "ui", "value": "panel-on"}])
    r = subprocess.run([sys.executable, str(TOOLS / "review_cmd.py"), "--timeout", str(a.timeout), ops], capture_output=True, text=True)
    res = json.loads(r.stdout[r.stdout.index("{"):]) if "{" in r.stdout else {}
    rec = next((f for f in res.get("files", []) if f.endswith("record.json")), None)
    if not rec:
        print(r.stdout, r.stderr)
        return 2
    rec = Path(rec)
    doc = json.loads(rec.read_text(encoding="utf-8"))
    base = rec.parent
    (base / "labelled").mkdir(exist_ok=True)
    (base / "sheets").mkdir(exist_ok=True)
    groups = {}
    for row in doc["rows"]:
        png = Path(row["file"])
        lines = ["%s [%s]  identity %s%s" % (row["label"], row["candidate"], row["identity"], "   UNAPPROVED DIAGNOSTIC - not buildable / not testable / not publishable" if row["diagnostic"] else "   (current assembled candidate; NOT approved)"),
                 "pose %s | side %s | camera %s | view %s | gesture %s" % (row["pose"], row["side"], row["camera"], row["view"], row["gesture"]),
                 "drive: " + row["drive"][:150], "camera clearance: " + row["camera_clearance"][:150], "EDITOR POSE PLAYBACK - NOT VRChat IK   run %s" % doc["run"]]
        out = label(Image.open(png).convert("RGB"), lines, row["diagnostic"])
        target = base / "labelled" / png.name
        out.save(target)
        row["labelled"] = str(target)
        key = "__".join(png.stem.split("__")[1:])
        groups.setdefault(key, []).append(out)
    for key, tiles in groups.items():
        W = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)))
        x = 0
        for t in tiles:
            W.paste(t, (x, 0)); x += t.width
        W.save(base / "sheets" / (key + ".png"))
    (base / "record.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")
    md = ["# Live inspection record %s (editor pose playback, NOT VRChat IK)" % doc["run"], "",
          "| candidate | identity | pose | side | camera | view | drive | observation | capture |", "|---|---|---|---|---|---|---|---|---|"]
    for row in doc["rows"]:
        md.append("| %s | %s | %s | %s | %s | %s | %s |  | %s |" % (row["candidate"], row["identity"], row["pose"], row["side"], row["camera"], row["view"],
                                                                      row["drive"].split(":")[0][:60], Path(row["labelled"]).relative_to(base).as_posix()))
    (base / "record_table.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"run": doc["run"], "rows": len(doc["rows"]), "dir": str(base), "sheets": len(groups)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
