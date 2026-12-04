"""UNQUALIFIED diagnostic comparison from existing renders: approved reference | Meshy source (fitted, textured) | replay m9 (previous) | replay m14 (exact clearance estimator + crotch apex lift).
python -B compose_m9_m14.py SCRATCH_CYCLE3 OUT_DIR"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import coarse_review as CR

S, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
M = {"m9": S / "m9/review", "m14": S / "m14/review"}
X = {"m9": S / "m9/review-extra", "m14": S / "m14/review-extra"}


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


rows = []
for v in ("front", "side", "back", "threeq"):
    rows.append([(str(REPO / CR.REFERENCES[v]), "approved reference " + v), (str(X["m9"] / "source_full" / ("srcfull_%s.DIAGNOSTIC.png" % v)), "Meshy source (fitted), textured - UNQUALIFIED DIAGNOSTIC"),
                 (str(M["m9"] / "full" / ("full_%s.DIAGNOSTIC.png" % v)), "replay m9 (previous) - UNQUALIFIED DIAGNOSTIC"), (str(M["m14"] / "full" / ("full_%s.DIAGNOSTIC.png" % v)), "replay m14 (exact estimator, apex lift, rim fix) - UNQUALIFIED DIAGNOSTIC")])
board(rows, 520, "compare_m9_m14_four_views.png")
rows = []
for n in ("tail_back", "tail_side", "tail_threeq", "crotch_front", "crotch_below", "waist_back"):
    rows.append([(str(X["m9"] / "source_full" / ("srcfull_%s.DIAGNOSTIC.png" % n)), n + " Meshy source - UNQUALIFIED DIAGNOSTIC"), (str(X["m9"] / "close_full" / ("full_%s.DIAGNOSTIC.png" % n)), n + " m9 (previous)"), (str(X["m14"] / "close_full" / ("full_%s.DIAGNOSTIC.png" % n)), n + " m14")])
board(rows, 420, "compare_m9_m14_hip_crotch.png")
