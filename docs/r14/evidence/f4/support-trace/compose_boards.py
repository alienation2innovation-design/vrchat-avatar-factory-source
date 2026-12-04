"""Compose the matched review boards of a cycle-3 attempt from its coarse-review renders (DIAGNOSTIC renders; the boards inherit that label).

python -B docs/r14/evidence/f4/support-trace/compose_boards.py <attempt_dir> <out_dir> [<previous_attempt_dir>]
  four_views.png     per view: approved reference | clay alone | clay on the body | Meshy-textured fitted source on the body
  closeups.png       waist, crotch and tail opening, clay alone | clay on the body
  before_after.png   (with a previous attempt) the same four views, previous fitted source vs this one, textured on the body"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import coarse_review as CR

d, out = Path(sys.argv[1]), Path(sys.argv[2])
prev = Path(sys.argv[3]) if len(sys.argv) > 3 else None
out.mkdir(parents=True, exist_ok=True)
R = d / "coarse-review"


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
board([[(str(Path(REPO / CR.REFERENCES[v])), "approved reference " + v), (str(R / "solo" / ("solo_%s.DIAGNOSTIC.png" % v)), "clay alone (a)"), (str(R / "full" / ("full_%s.DIAGNOSTIC.png" % v)), "clay on the body"),
        (str(R / "source_full" / ("srcfull_%s.DIAGNOSTIC.png" % v)), "Meshy-textured fitted source (after source-fit) on the body")] for v in views], 560, "four_views.png")
names = ["waist_front", "waist_back", "crotch_front", "crotch_below", "tail_back", "tail_side", "tail_threeq"]
board([[(str(R / "close_solo" / ("solo_%s.DIAGNOSTIC.png" % n)), n + " clay alone"), (str(R / "close_full" / ("full_%s.DIAGNOSTIC.png" % n)), n + " on the body")] for n in names], 420, "closeups.png")
if prev:
    P = prev / "source-review"
    board([[(str(P / "src_full" / ("full_%s.DIAGNOSTIC.png" % v)), "attempt 1 fitted source (before source-fit) " + v), (str(R / "source_full" / ("srcfull_%s.DIAGNOSTIC.png" % v)), "attempt 2 fitted source " + v)] for v in views], 520, "before_after.png")
