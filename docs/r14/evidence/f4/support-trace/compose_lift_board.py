"""Matched clay close-ups of the m16 candidate and the two measured placements of the post-retopology apex lift (A: before post-fit, B: on the final bytes).  Diagnostic clay, unbaked; neither lift is a candidate.
python -B compose_lift_board.py SCRATCH_CYCLE3 OUT.png"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

S, out = Path(sys.argv[1]), Path(sys.argv[2])
H = 420


def tile(path, title):
    im = Image.open(path).convert("RGB")
    im = im.resize((max(1, int(im.width * H / im.height)), H))
    t = Image.new("RGB", (im.width, H + 22), (24, 24, 24))
    t.paste(im, (0, 22))
    ImageDraw.Draw(t).text((5, 5), title, fill=(255, 255, 255))
    return t


rows = []
for n in ("crotch_front", "crotch_below", "tail_back", "tail_side", "waist_back"):
    rows.append([tile(S / d / "review-extra/close_full" / ("full_%s.DIAGNOSTIC.png" % n), "%s %s clay DIAGNOSTIC" % (n, lbl)) for d, lbl in (("m16", "m16 (T12 FAIL)"), ("liftA", "lift A (before post-fit)"), ("liftB", "lift B (on final bytes)"))])
W = max(sum(t.width for t in r) for r in rows)
sheet = Image.new("RGB", (W, sum(r[0].height for r in rows)), (24, 24, 24))
y = 0
for r in rows:
    x = 0
    for t in r:
        sheet.paste(t, (x, y))
        x += t.width
    y += r[0].height
sheet.save(out)
print(out, sheet.size)
