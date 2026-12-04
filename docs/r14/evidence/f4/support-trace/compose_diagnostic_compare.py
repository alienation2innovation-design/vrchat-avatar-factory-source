"""UNQUALIFIED diagnostic comparison boards from existing renders: approved reference | Meshy source (after source-fit, textured) | rejected cycle-3 a3 final | replay m2 (depth smoothing) | replay m3 (depth smoothing + body-aware limit).
All clay/textured as rendered by tools.phase.coarse_review (DIAGNOSTIC).  Not a candidate, not a review verdict.   python -B compose_diagnostic_compare.py SCRATCH_CYCLE3 OUT_DIR"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import coarse_review as CR

S, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
A3 = S / "a3-finish/final-shape-review"
M = {"m3": S / "m3/review", "m9": S / "m9/review"}
X = {"m3": S / "m3/review-extra", "m9": S / "m9/review-extra"}


def tile(path, title, h):
    im = Image.open(path).convert("RGB")
    im = im.resize((max(1, int(im.width * h / im.height)), h))
    t = Image.new("RGB", (im.width, h + 22), (24, 24, 24))
    t.paste(im, (0, 22))
    ImageDraw.Draw(t).text((5, 5), title, fill=(255, 255, 255))
    return t


def board(rows, h, name):
    rows_ = [[tile(p, t, h) for p, t in r if Path(p).is_file()] for r in rows]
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


L = "UNQUALIFIED DIAGNOSTIC "
rows = []
for v in ("front", "side", "back", "threeq"):
    rows.append([(str(REPO / CR.REFERENCES[v]), "approved reference " + v), (str(X["m3"] / "source_full" / ("srcfull_%s.DIAGNOSTIC.png" % v)), "Meshy source (fitted), textured"), (str(A3 / "full" / ("full_%s.DIAGNOSTIC.png" % v)), "a3 REJECTED"),
                 (str(M["m3"] / "full" / ("full_%s.DIAGNOSTIC.png" % v)), "replay m3 (previous)"), (str(M["m9"] / "full" / ("full_%s.DIAGNOSTIC.png" % v)), "replay m9 (+ flap easing, depth slope)")])
board(rows, 520, "compare_four_views.png")
rows = []
for n in ("waist_front", "waist_back", "crotch_front", "crotch_below"):
    rows.append([(str(X["m3"] / "source_full" / "none.png"), ""), (str(A3 / "close_full" / ("full_%s.DIAGNOSTIC.png" % n)), n + " a3 REJECTED"), (str(X["m3"] / "close_full" / ("full_%s.DIAGNOSTIC.png" % n)), n + " m3 (previous)"), (str(X["m9"] / "close_full" / ("full_%s.DIAGNOSTIC.png" % n)), n + " m9")])
board(rows, 420, "compare_hip_crotch.png")
