"""Compose the master-equivalence comparison sheets.

Three columns per row: the APPROVED GLB, the derived .blend proxy, and
an amplified difference. The header names both hashes, because Gary's
ruling is that every board identifies the GLB as the visual authority
and names the proxy beside it.

The difference column is amplified 8x so a real mismatch is visible at
sheet scale; the NUMBER beside it is the unamplified measurement, and
the number is what the verdict used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image, ImageChops, ImageDraw, ImageFont  # noqa: E402

BOLD = "C:/Windows/Fonts/arialbd.ttf"
MONO = "C:/Windows/Fonts/consolab.ttf"

BG = (22, 22, 24)
FG = (243, 243, 245)
DIM = (165, 165, 172)
GREEN = (98, 198, 122)
RED = (232, 96, 96)
AMBER = (236, 176, 60)

CANONICAL = ("front", "three-quarter-front-left", "profile-left",
             "three-quarter-rear-left", "back", "three-quarter-rear-right",
             "profile-right", "three-quarter-front-right")

DIFF_AMPLIFY = 8


def _font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


def _cell(path, size):
    image = Image.open(path).convert("RGB")
    return image.resize((size, size), Image.LANCZOS)


def _diff_cell(left, right, size):
    a = Image.open(left).convert("RGB")
    b = Image.open(right).convert("RGB")
    diff = ImageChops.difference(a, b)
    return diff.point(lambda v: min(255, v * DIFF_AMPLIFY)).resize(
        (size, size), Image.LANCZOS)


def compose(verdict_path, out_path, *, cameras=None, cell=300, title=None):
    doc = json.loads(Path(verdict_path).read_text(encoding="utf-8"))
    glb = doc["boards"]["approved_glb"]
    blend = doc["boards"]["derived_blend"]
    by_view = {v["camera_id"]: v for v in doc["visual"]["views"]}
    names = [c for c in (cameras or CANONICAL) if c in glb and c in blend]

    pad, header, label = 12, 128, 26
    width = pad * 4 + cell * 3
    height = header + len(names) * (cell + label + pad) + pad
    sheet = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(sheet)
    f_title = _font(BOLD, 21)
    f_mono = _font(MONO, 13)
    f_small = _font(MONO, 12)

    authority = doc["approved_visual_authority"]
    proxy = doc["derived_blend"]
    draw.text((pad, 10), title or "MASTER EQUIVALENCE", font=f_title, fill=FG)
    draw.text((pad, 40),
              f"APPROVED VISUAL AUTHORITY  {authority['sha256'][:12]}  "
              f"GATE-LB-VR1-VISUAL  (model.glb)", font=f_mono, fill=GREEN)
    draw.text((pad, 58),
              f"derived working proxy      {proxy['sha256'][:12]}  "
              f"NOT independently approved  (.blend)", font=f_mono, fill=AMBER)
    verdict_colour = GREEN if doc["equivalent"] else RED
    draw.text((pad, 80), f"classification: {doc['classification']}   "
                         f"is NOT: {doc['is_not']}",
              font=f_mono, fill=verdict_colour)
    draw.text((pad, 98),
              f"structural: "
              f"{'EQUIVALENT' if doc['structural']['equivalent'] else 'DIFFERS'}"
              f"   tolerance: {doc['visual']['tolerances']['pixel_fraction']} "
              f"of pixels beyond channel "
              f"{doc['visual']['tolerances']['channel']}",
              font=f_small, fill=DIM)

    heads = ("APPROVED GLB (authority)", "derived .blend (proxy)",
             f"difference x{DIFF_AMPLIFY}")
    y = header
    for row, name in enumerate(names):
        view = by_view.get(name, {})
        ok = view.get("within_tolerance")
        colour = GREEN if ok else RED
        draw.text((pad, y), f"{name}", font=f_mono, fill=FG)
        draw.text((pad + 230, y),
                  f"changed {view.get('changed_fraction', 0):.6f}   "
                  f"max channel {view.get('max_channel_delta', 0)}   "
                  f"{'WITHIN TOLERANCE' if ok else 'MISMATCH'}",
                  font=f_small, fill=colour)
        top = y + label
        images = (_cell(glb[name]["path"], cell),
                  _cell(blend[name]["path"], cell),
                  _diff_cell(glb[name]["path"], blend[name]["path"], cell))
        for col, image in enumerate(images):
            x = pad + col * (cell + pad)
            sheet.paste(image, (x, top))
            if row == 0:
                draw.text((x, header - 16), heads[col], font=f_small,
                          fill=DIM)
        y = top + cell + pad

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="af-equivalence-sheets")
    parser.add_argument("--verdict", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cameras", default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument("--cell", type=int, default=300)
    args = parser.parse_args(argv)
    cameras = ([c.strip() for c in args.cameras.split(",") if c.strip()]
               if args.cameras else None)
    path = compose(args.verdict, args.out, cameras=cameras, cell=args.cell,
                   title=args.title)
    print(json.dumps({"sheet": str(path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
