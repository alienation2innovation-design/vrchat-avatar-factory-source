"""UNQUALIFIED diagnostic boards from the renders of the actual replays: approved reference | Meshy source (fitted, textured) | replay m14 | replay m15 (clay, unbaked).
python -B compose_m14_m15.py SCRATCH_CYCLE3 OUT_DIR"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import coarse_review as CR

S, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)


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


SRC = "Meshy source (fitted, TEXTURED, not the new geometry)"
rows = []
for v in ("front", "side", "back", "threeq"):
    rows.append([(str(REPO / CR.REFERENCES[v]), "approved reference " + v), (str(S / "m15/review-extra/source_full" / ("srcfull_%s.DIAGNOSTIC.png" % v)), SRC),
                 (str(S / "m14/review/full" / ("full_%s.DIAGNOSTIC.png" % v)), "replay m14 clay (unbaked) UNQUALIFIED DIAGNOSTIC"), (str(S / "m15/review/full" / ("full_%s.DIAGNOSTIC.png" % v)), "NEW replay m15 clay (unbaked) DIAGNOSTIC")])
board(rows, 520, "compare_m14_m15_four_views.png")
rows = []
for n in ("hip_front_right", "hip_right_side", "hip_back_right"):
    rows.append([(str(S / "hip/hip_source" / (n + ".DIAGNOSTIC.png")), n + " Meshy source (textured)"), (str(S / "hip/hip_m14" / (n + ".DIAGNOSTIC.png")), n + " m14 clay"), (str(S / "hip/hip_m15" / (n + ".DIAGNOSTIC.png")), n + " NEW m15 clay")])
board(rows, 560, "compare_m14_m15_hip_closeups.png")
rows = []
for n in ("waist_back", "crotch_front", "crotch_below", "tail_back", "tail_side", "tail_threeq"):
    rows.append([(str(S / "m15/review-extra/source_full" / ("srcfull_%s.DIAGNOSTIC.png" % n)), n + " Meshy source (textured)"), (str(S / "m14/review-extra/close_full" / ("full_%s.DIAGNOSTIC.png" % n)), n + " m14 clay"), (str(S / "m15/review-extra/close_full" / ("full_%s.DIAGNOSTIC.png" % n)), n + " NEW m15 clay")])
board(rows, 420, "compare_m14_m15_closeups.png")
