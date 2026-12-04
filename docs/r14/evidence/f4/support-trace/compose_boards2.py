"""Diagnostic boards from the renders of the actual replays: approved reference | Meshy source (fitted, textured; NOT the new geometry) | previous replay clay | new replay clay (unbaked).  Matched cameras (coarse_review views, hip_closeups.py).
python -B compose_boards2.py SCRATCH_CYCLE3 OUT_DIR PREV_TAG NEW_TAG"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import coarse_review as CR     # noqa: E402

S, out, P, N = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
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


SRC = "Meshy source (fitted, TEXTURED; not the new geometry)"
rows = []
for v in ("front", "side", "back", "threeq"):
    rows.append([(str(REPO / CR.REFERENCES[v]), "approved reference " + v), (str(S / N / "review-extra/source_full" / ("srcfull_%s.DIAGNOSTIC.png" % v)), SRC),
                 (str(S / P / "review/full" / ("full_%s.DIAGNOSTIC.png" % v)), P + " clay (unbaked) DIAGNOSTIC"), (str(S / N / "review/full" / ("full_%s.DIAGNOSTIC.png" % v)), "NEW " + N + " clay (unbaked) DIAGNOSTIC")])
board(rows, 520, "compare_%s_%s_four_views.png" % (P, N))
rows = []
for n in ("hip_front_right", "hip_right_side", "hip_back_right"):
    rows.append([(str(S / "hip/hip_source" / (n + ".DIAGNOSTIC.png")), n + " Meshy source (textured)"), (str(S / "hip" / ("hip_" + P) / (n + ".DIAGNOSTIC.png")), n + " " + P + " clay"), (str(S / "hip" / ("hip_" + N) / (n + ".DIAGNOSTIC.png")), n + " NEW " + N + " clay")])
board(rows, 560, "compare_%s_%s_hip_closeups.png" % (P, N))
rows = []
for n in ("waist_back", "waist_front", "crotch_front", "crotch_below", "tail_back", "tail_side", "tail_threeq"):
    rows.append([(str(S / P / "review-extra/close_full" / ("full_%s.DIAGNOSTIC.png" % n)), n + " " + P + " clay"), (str(S / N / "review-extra/close_full" / ("full_%s.DIAGNOSTIC.png" % n)), n + " NEW " + N + " clay")])
board(rows, 420, "compare_%s_%s_closeups.png" % (P, N))
