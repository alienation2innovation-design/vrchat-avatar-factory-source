"""Compose a replayed Unity pose run into a short MOTION SEQUENCE.

    python -m tools.af.motion_sequence --replay <unity_pose_replay out dir> --out <dir> \\
        --poses rest,angle.elbow_30,...,unity.rest.after [--candidate <sha8>] [--achieved <achieved.json>] \\
        [--ms 700] [--size 360]

For each pose (in the given order) it reads the renders `unity_pose_replay
--render 1 --bones 1 --frame arm` wrote and lays out one frame:

    Left arm:  front textured | front clay | front x-ray + bones | side textured
    Right arm: the same
    whole character (textured, clay)

captioned with the pose label, the candidate, the achieved joint angles when
an achieved-angle record is supplied, and WHERE THE EVIDENCE COMES FROM:
"Unity 2022.3 runtime transforms replayed in Blender -- not VRChat". The
frames are written as PNGs and as one looping GIF per layout. Nothing is
judged here; the images are for inspection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EVIDENCE = "EVIDENCE: Unity runtime bone transforms (isolated editor probe) replayed on the exact candidate in Blender -- NOT a VRChat client"


def _img(path, size):
    from PIL import Image
    if not Path(path).is_file():
        im = Image.new("RGB", (size, size), (60, 20, 20))
        return im
    return Image.open(path).convert("RGB").resize((size, size))


def frame(replay: Path, pose: str, size: int, caption: list):
    from PIL import Image, ImageDraw
    key = pose.replace(":", "-")
    cells = []
    for side in ("left", "right"):
        cells.append([_img(replay / ("%s_%s_front_%s.png" % (key, side, t)), size) for t in ("textured", "clay", "bones")]
                     + [_img(replay / ("%s_%s_side_textured.png" % (key, side)), size)])
    full = [_img(replay / ("%s_full_%s.png" % (key, t)), size * 2) for t in ("textured", "clay")]
    head = 22 * (len(caption) + 1)
    W, H = size * 4 + size * 4, head + size * 2
    out = Image.new("RGB", (max(W, size * 8), head + size * 2), (28, 28, 30))
    d = ImageDraw.Draw(out)
    for i, line in enumerate(caption):
        d.text((8, 6 + 22 * i), line, fill=(240, 230, 200) if i == 0 else (200, 200, 205))
    for r, row in enumerate(cells):
        for c, im in enumerate(row):
            out.paste(im, (c * size, head + r * size))
        d.text((6, head + r * size + 4), ("LEFT" if r == 0 else "RIGHT") + " arm: textured | clay | x-ray+bones | side",
               fill=(255, 210, 120))
    for k, im in enumerate(full):
        out.paste(im, (size * 4 + k * size * 2, head))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--replay", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--candidate", default="")
    ap.add_argument("--achieved", help="factory.motion.achieved output (per pose per side angles)")
    ap.add_argument("--ms", type=int, default=700)
    ap.add_argument("--size", type=int, default=320)
    a = ap.parse_args(argv)
    replay, out = Path(a.replay), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    achieved = json.loads(Path(a.achieved).read_text(encoding="utf-8")) if a.achieved else {}
    frames = []
    for i, pose in enumerate([p for p in a.poses.split(",") if p]):
        cap = ["%02d  %s    candidate %s" % (i, pose, a.candidate), EVIDENCE]
        ang = (achieved.get("poses") or achieved).get(pose) if achieved else None
        if isinstance(ang, dict):
            for side in ("Left", "Right"):
                s = ang.get(side) or {}
                cap.append("%s achieved: elbow %s  forearm roll %s  upper-arm roll %s  wrist flex %s" % (
                    side, *(("%.0f" % s[k]) if isinstance(s.get(k), (int, float)) else "-"
                            for k in ("elbow_flexion_deg", "forearm_roll_deg", "upperarm_roll_deg", "wrist_flex_deg"))))
        im = frame(replay, pose, a.size, cap)
        p = out / ("frame_%02d_%s.png" % (i, pose.replace(":", "-")))
        im.save(p)
        frames.append(im)
    if frames:
        frames[0].save(out / "sequence.gif", save_all=True, append_images=frames[1:], duration=a.ms, loop=0)
    (out / "sequence.json").write_text(json.dumps({"replay": replay.as_posix(), "poses": a.poses.split(","),
                                                   "candidate": a.candidate, "evidence": EVIDENCE,
                                                   "frames": len(frames)}, indent=1) + "\n", encoding="utf-8")
    print(out / "sequence.gif", len(frames))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
