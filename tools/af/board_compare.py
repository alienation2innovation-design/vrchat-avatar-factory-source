"""Pair two render boards into a before/after sheet, and refuse to if
the two were not actually taken from the same cameras.

WHY A REFUSAL AND NOT A LAYOUT SCRIPT. `wrist_attachment_board` builds
every camera from the SUBJECT'S OWN armature at render time. That is
what makes a view called "palm" face the palm on either hand, and it is
also what makes "before and after, same cameras" a claim rather than a
fact: if the two subjects' bones differ at all, the camera moved, and a
moved camera and a changed shape look exactly alike side by side.
Nothing recorded the cameras, so nothing could tell them apart.

So this reads the `cameras` block both boards now write and compares
it. A view whose camera differs is not laid out as a comparison; it is
listed as unmatched, with the numbers, and it is not quietly dropped
either -- an absence is how a reviewer ends up looking at ten pairs and
believing they saw eleven.

AND PIXELS, NOT DIGESTS. This campaign has already recorded a board
where 7 of 24 frames were pixel-identical while all 120 files differed
by sha256: PNG encoders are not obliged to be deterministic, and a
differing digest is not a differing image. So "did anything change" is
answered by decoding both images and differencing them. A pair that
renders identically is reported as UNCHANGED with a count of zero
differing pixels, which is a real finding about a correction that did
nothing, and it is the finding a digest comparison would have hidden.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

#: Camera fields compared exactly (after rounding, as the board writes
#: them). A tolerance is offered for the float triples because a rebuilt
#: armature can reproduce a bone head to the last bit or to the last
#: micron, and a micron does not move a 1400 px ortho render by a pixel.
CAMERA_VECTORS = ("location", "rotation_euler", "target", "direction")
CAMERA_SCALARS = ("framing", "shading", "ortho_scale", "resolution")

#: Metres. At the widest framing here (0.42 m across 1400 px) one pixel
#: is 300 um, so 1 um cannot move the image and 1 mm certainly can.
POSITION_TOLERANCE = 1e-6


def _load(board_dir: Path) -> dict:
    path = board_dir / "board.json"
    if not path.is_file():
        raise SystemExit("%s carries no board.json" % board_dir)
    return json.loads(path.read_text(encoding="utf-8"))


def compare_cameras(before: dict, after: dict) -> dict:
    """Which views are camera-matched, and exactly how the rest differ."""
    b_cams = before.get("cameras") or {}
    a_cams = after.get("cameras") or {}
    if not b_cams or not a_cams:
        return {"usable": False,
                "why": ("one of the boards predates camera recording, so "
                        "whether the two were taken from the same cameras "
                        "cannot be established from the artifacts. Re-render "
                        "both with the current board."),
                "matched": [], "unmatched": [], "only_in_before": [],
                "only_in_after": []}

    matched, unmatched = [], []
    for name in sorted(set(b_cams) & set(a_cams)):
        b, a = b_cams[name], a_cams[name]
        reasons = []
        for key in CAMERA_SCALARS:
            if b.get(key) != a.get(key):
                reasons.append("%s %r != %r" % (key, b.get(key), a.get(key)))
        for key in CAMERA_VECTORS:
            bv, av = b.get(key) or [], a.get(key) or []
            if len(bv) != len(av):
                reasons.append("%s length %d != %d" % (key, len(bv), len(av)))
                continue
            worst = max((abs(x - y) for x, y in zip(bv, av)), default=0.0)
            if worst > POSITION_TOLERANCE:
                reasons.append("%s differs by %.9f" % (key, worst))
        (matched if not reasons else unmatched).append(
            name if not reasons else {"view": name, "reasons": reasons})
    return {
        "usable": True,
        "matched": matched,
        "unmatched": unmatched,
        "only_in_before": sorted(set(b_cams) - set(a_cams)),
        "only_in_after": sorted(set(a_cams) - set(b_cams)),
    }


def difference(before_png: Path, after_png: Path) -> dict:
    """Decoded-pixel difference. Never a digest comparison."""
    from PIL import Image, ImageChops

    b = Image.open(before_png).convert("RGB")
    a = Image.open(after_png).convert("RGB")
    if b.size != a.size:
        return {"comparable": False,
                "why": "sizes differ: %r vs %r" % (b.size, a.size)}
    diff = ImageChops.difference(b, a)
    bbox = diff.getbbox()
    histogram = diff.convert("L").histogram()
    changed = int(sum(histogram[1:]))
    total = b.size[0] * b.size[1]
    return {
        "comparable": True,
        "changed_pixels": changed,
        "total_pixels": total,
        "changed_fraction": round(changed / total, 9),
        "max_channel_delta": int(max(
            (i for i, n in enumerate(diff.convert("L").histogram()) if n),
            default=0)),
        "changed_bbox": list(bbox) if bbox else None,
        "verdict": "UNCHANGED" if changed == 0 else "CHANGED",
    }


def sheet(before_png: Path, after_png: Path, out_png: Path, label: str,
          before_tag: str, after_tag: str) -> None:
    from PIL import Image, ImageDraw

    b = Image.open(before_png).convert("RGB")
    a = Image.open(after_png).convert("RGB")
    height = max(b.height, a.height)
    band = 44
    canvas = Image.new("RGB", (b.width + a.width, height + band),
                       (24, 24, 24))
    canvas.paste(b, (0, band))
    canvas.paste(a, (b.width, band))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 14), "%s  --  BEFORE  %s" % (label, before_tag),
              fill=(235, 235, 235))
    draw.text((b.width + 12, 14), "AFTER  %s" % after_tag,
              fill=(235, 235, 235))
    draw.line([(b.width, band), (b.width, band + height)],
              fill=(255, 120, 0), width=3)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def build(before_dir: Path, after_dir: Path, out_dir: Path,
          before_tag: str, after_tag: str, views=None) -> dict:
    before, after = _load(before_dir), _load(after_dir)
    cameras = compare_cameras(before, after)

    report = {
        "schema": "af-board-comparison/1",
        "before": {"dir": before_dir.as_posix(),
                   "subject": before.get("subject"), "tag": before_tag},
        "after": {"dir": after_dir.as_posix(),
                  "subject": after.get("subject"), "tag": after_tag},
        "cameras": cameras,
        "pairs": {},
        "refused": [],
    }
    if not cameras["usable"]:
        report["refused"].append(cameras["why"])
        return report

    unmatched_names = {u["view"] for u in cameras["unmatched"]}
    # A VIEW WHOSE CAMERA MOVED IS REFUSED, NEVER OMITTED. Defaulting
    # to the matched list alone drops it, and a sheet that is quietly
    # one pair short is how a reviewer looks at ten and believes they
    # saw eleven.
    wanted = (list(views) if views
              else sorted(set(cameras["matched"]) | unmatched_names))
    for name in wanted:
        if name in unmatched_names:
            report["refused"].append(
                "%s: the two boards did not use the same camera, so a "
                "side-by-side of them would compare the camera as well "
                "as the shape" % name)
            continue
        if name not in cameras["matched"]:
            report["refused"].append(
                "%s: not present with a recorded camera in both boards" % name)
            continue
        b_png, a_png = before_dir / (name + ".png"), after_dir / (name + ".png")
        if not (b_png.is_file() and a_png.is_file()):
            report["refused"].append("%s: an image is missing" % name)
            continue
        out_png = out_dir / (name + "_before_after.png")
        sheet(b_png, a_png, out_png, name, before_tag, after_tag)
        report["pairs"][name] = dict(difference(b_png, a_png),
                                     sheet=out_png.name)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="af-board-compare")
    ap.add_argument("--before", required=True, type=Path)
    ap.add_argument("--after", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--before-tag", default="before")
    ap.add_argument("--after-tag", default="after")
    ap.add_argument("--view", action="append", dest="views")
    ap.add_argument("--report", type=Path)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    report = build(args.before, args.after, args.out,
                   args.before_tag, args.after_tag, args.views)
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    unchanged = [k for k, v in report["pairs"].items()
                 if v.get("verdict") == "UNCHANGED"]
    if report["refused"]:
        return 1
    if not report["pairs"]:
        return 1
    if unchanged:
        # NOT an error. A correction that moved nothing visible is a
        # real result and the reviewer must be told, not shielded.
        print("UNCHANGED views: %s" % ", ".join(unchanged), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
