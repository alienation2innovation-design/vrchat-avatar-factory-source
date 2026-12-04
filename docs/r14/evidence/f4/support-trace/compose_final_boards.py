"""Matched review boards of the finished successor against its prefit and the approved reference (DIAGNOSTIC renders; the boards inherit that label).

python -B docs/r14/evidence/f4/support-trace/compose_final_boards.py <prefit_dir> <final_dir> <out_dir>
  clay_four_views.png   per view: approved reference | prefit clay alone | prefit on the body | FINAL clay alone | FINAL on the body
  clay_closeups.png     waist, crotch, tail opening: prefit alone | FINAL alone | prefit on the body | FINAL on the body"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import coarse_review as CR

pre, fin, out = Path(sys.argv[1]) / "coarse-review", Path(sys.argv[2]) / "final-shape-review", Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)


def tile(path, title, h):
    im = Image.open(path).convert("RGB")
    im = im.resize((max(1, int(im.width * h / im.height)), h))
    t = Image.new("RGB", (im.width, h + 20), (24, 24, 24))
    t.paste(im, (0, 20))
    ImageDraw.Draw(t).text((5, 4), title, fill=(255, 255, 255))
    return t


def board(rows, h, name):
    rows_ = [[tile(p, t, h) for p, t in r] for r in rows]
    W = max(sum(t.width for t in r) for r in rows_)
    sheet = Image.new("RGB", (W, sum(r[0].height for r in rows_)), (24, 24, 24))
    y = 0
    for r in rows_:
        x = 0
        for t in r:
            sheet.paste(t, (x, y))
            x += t.width
        y += r[0].height
    sheet.save(out / name)
    print(out / name, sheet.size)


views = ("front", "side", "back", "threeq")
board([[(str(REPO / CR.REFERENCES[v]), "approved reference " + v), (str(pre / "solo" / ("solo_%s.DIAGNOSTIC.png" % v)), "PREFIT clay alone"), (str(pre / "full" / ("full_%s.DIAGNOSTIC.png" % v)), "PREFIT on the body"),
        (str(fin / "solo" / ("solo_%s.DIAGNOSTIC.png" % v)), "FINAL clay alone"), (str(fin / "full" / ("full_%s.DIAGNOSTIC.png" % v)), "FINAL on the body")] for v in views], 520, "clay_four_views.png")
names = ["waist_front", "waist_back", "crotch_front", "crotch_below", "tail_back", "tail_side", "tail_threeq"]
board([[(str(pre / "close_solo" / ("solo_%s.DIAGNOSTIC.png" % n)), "prefit alone " + n), (str(fin / "close_solo" / ("solo_%s.DIAGNOSTIC.png" % n)), "FINAL alone " + n), (str(pre / "close_full" / ("full_%s.DIAGNOSTIC.png" % n)), "prefit on body"),
        (str(fin / "close_full" / ("full_%s.DIAGNOSTIC.png" % n)), "FINAL on body")] for n in names], 400, "clay_closeups.png")
